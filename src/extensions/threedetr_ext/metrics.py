from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import math
import numpy as np
import torch
from shapely.geometry import Polygon


@dataclass
class ThreeDETRExtMetricsConfig:
    iou_thresholds: List[float] = field(default_factory=lambda: [0.25, 0.5])
    diagnostic_iou_threshold: float = 0.25
    score_threshold: float = 0.20
    nms_iou_threshold: float = 0.25
    max_detections: int = 60
    center_match_radius: Optional[float] = None


def corners_from_params(center: np.ndarray, dims: np.ndarray, theta: float) -> np.ndarray:
    l, w, h = dims
    hl, hw, hh = l * 0.5, w * 0.5, h * 0.5
    local = np.array(
        [
            [-hl, -hw, -hh],
            [hl, -hw, -hh],
            [hl, hw, -hh],
            [-hl, hw, -hh],
            [-hl, -hw, hh],
            [hl, -hw, hh],
            [hl, hw, hh],
            [-hl, hw, hh],
        ],
        dtype=np.float32,
    )
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return local @ rot.T + center


def bev_iou(corners_a: np.ndarray, corners_b: np.ndarray) -> float:
    try:
        pa = Polygon(corners_a[:4, :2])
        pb = Polygon(corners_b[:4, :2])
        if (not pa.is_valid) or (not pb.is_valid):
            return 0.0
        inter = pa.intersection(pb).area
        union = pa.union(pb).area
        return float(inter / (union + 1e-8))
    except Exception:
        return 0.0


def _score_stats(scores: List[float]) -> Dict[str, float]:
    if not scores:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "p90": 0.0}
    arr = np.asarray(scores, dtype=np.float32)
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "p90": float(np.percentile(arr, 90)),
    }


def decode_query_predictions(
    predictions: dict,
    xyz_scale: float,
    dims_ref: float,
    cfg: ThreeDETRExtMetricsConfig,
    return_debug: bool = False,
) -> Union[List[List[dict]], Tuple[List[List[dict]], List[dict]]]:
    pred_logits = predictions["pred_logits"].detach()
    pred_center = predictions["pred_center"].detach()
    pred_size = predictions["pred_size"].detach()
    pred_angle = predictions["pred_angle"].detach()

    bsz, q = pred_logits.shape

    prob = torch.sigmoid(pred_logits)
    center_world = pred_center * float(xyz_scale)
    dims_world = torch.exp(pred_size.clamp(min=-8.0, max=5.0)) * float(dims_ref)
    yaw = torch.atan2(pred_angle[..., 0], pred_angle[..., 1])

    all_dets: List[List[dict]] = []
    all_dbg: List[dict] = []

    for b in range(bsz):
        scores = prob[b].cpu().numpy()
        order = np.argsort(-scores)

        dets = []
        for qi in order:
            s = float(scores[qi])
            if s < cfg.score_threshold:
                continue
            c = center_world[b, qi].cpu().numpy()
            d = np.maximum(dims_world[b, qi].cpu().numpy(), 1e-3)
            t = float(yaw[b, qi].cpu().item())
            corners = corners_from_params(c, d, t)
            dets.append({
                "score": s,
                "center": c,
                "dims": d,
                "theta": t,
                "corners": corners,
            })
            if len(dets) >= cfg.max_detections:
                break

        keep = []
        for det in sorted(dets, key=lambda x: x["score"], reverse=True):
            if any(bev_iou(det["corners"], kd["corners"]) > cfg.nms_iou_threshold for kd in keep):
                continue
            keep.append(det)

        all_dets.append(keep)

        if return_debug:
            kept_scores = [d["score"] for d in keep]
            all_dbg.append(
                {
                    "num_queries": int(q),
                    "num_after_threshold": int(len(dets)),
                    "num_after_nms": int(len(keep)),
                    "kept_score_stats": _score_stats(kept_scores),
                    "obj_max": float(prob[b].max().item()),
                    "obj_mean": float(prob[b].mean().item()),
                }
            )

    if return_debug:
        return all_dets, all_dbg
    return all_dets


class ThreeDETRExtMetrics:
    def __init__(self, cfg: Optional[ThreeDETRExtMetricsConfig] = None, xyz_scale: float = 1.0) -> None:
        self.cfg = cfg if cfg is not None else ThreeDETRExtMetricsConfig()
        self.xyz_scale = xyz_scale
        self.reset()

    def reset(self) -> None:
        self.scores = {thr: [] for thr in self.cfg.iou_thresholds}
        self.tp = {thr: [] for thr in self.cfg.iou_thresholds}
        self.total_gt = 0
        self.err_center: List[np.ndarray] = []
        self.err_size: List[np.ndarray] = []
        self.err_yaw: List[float] = []

    def _center_gate(self, det_center: np.ndarray, gt_center: np.ndarray) -> bool:
        if self.cfg.center_match_radius is None:
            return True
        return np.linalg.norm(det_center - gt_center) <= float(self.cfg.center_match_radius)

    @staticmethod
    def _yaw_error(a: float, b: float) -> float:
        d = abs(a - b) % math.pi
        return min(d, math.pi - d)

    def update(self, detections_batch: List[List[dict]], targets_batch: List[dict]) -> None:
        for dets, tgt in zip(detections_batch, targets_batch):
            gt_c = tgt["centers"].cpu().numpy()
            gt_d = tgt["dims"].cpu().numpy()
            gt_t = tgt["thetas"].cpu().numpy().reshape(-1)
            gt_corners = [corners_from_params(gt_c[i], gt_d[i], float(gt_t[i])) for i in range(gt_c.shape[0])]
            self.total_gt += gt_c.shape[0]

            for thr in self.cfg.iou_thresholds:
                matched = set()
                for det in sorted(dets, key=lambda x: x["score"], reverse=True):
                    best_iou, best_idx = -1.0, -1
                    for gi in range(gt_c.shape[0]):
                        if gi in matched:
                            continue
                        if not self._center_gate(det["center"], gt_c[gi]):
                            continue
                        iou = bev_iou(det["corners"], gt_corners[gi])
                        if iou > best_iou:
                            best_iou, best_idx = iou, gi
                    is_tp = best_iou >= thr
                    self.scores[thr].append(det["score"])
                    self.tp[thr].append(int(is_tp))
                    if is_tp:
                        matched.add(best_idx)

            diag_matched = set()
            for det in sorted(dets, key=lambda x: x["score"], reverse=True):
                best_iou, best_idx = -1.0, -1
                for gi in range(gt_c.shape[0]):
                    if gi in diag_matched:
                        continue
                    if not self._center_gate(det["center"], gt_c[gi]):
                        continue
                    iou = bev_iou(det["corners"], gt_corners[gi])
                    if iou > best_iou:
                        best_iou, best_idx = iou, gi
                if best_iou >= self.cfg.diagnostic_iou_threshold and best_idx >= 0:
                    diag_matched.add(best_idx)
                    self.err_center.append(np.abs(det["center"] - gt_c[best_idx]))
                    self.err_size.append(np.abs(det["dims"] - gt_d[best_idx]))
                    self.err_yaw.append(self._yaw_error(det["theta"], float(gt_t[best_idx])))

    def compute(self) -> Dict[str, float]:
        out: Dict[str, float] = {"total_gt": float(self.total_gt)}

        for thr in self.cfg.iou_thresholds:
            scores = np.asarray(self.scores[thr], dtype=np.float32)
            tp = np.asarray(self.tp[thr], dtype=np.float32)

            if scores.size == 0 or self.total_gt <= 0:
                out[f"3D_AP_{thr}"] = 0.0
                out[f"3D_Rec_{thr}"] = 0.0
                out[f"3D_Prec_{thr}"] = 0.0
                continue

            order = np.argsort(-scores)
            tp = tp[order]
            tp_cum = np.cumsum(tp)
            rec = tp_cum / max(float(self.total_gt), 1.0)
            prec = tp_cum / np.arange(1, len(tp) + 1)

            ap = 0.0
            for r in np.linspace(0.0, 1.0, 11):
                p = prec[rec >= r]
                ap += (np.max(p) if p.size else 0.0) / 11.0

            out[f"3D_AP_{thr}"] = float(np.clip(ap, 0.0, 1.0))
            out[f"3D_Rec_{thr}"] = float(np.clip(rec[-1], 0.0, 1.0))
            out[f"3D_Prec_{thr}"] = float(np.clip(prec[-1], 0.0, 1.0))

        if self.err_center:
            out["Center_MAE_total"] = float(np.asarray(self.err_center).mean())
            out["Size_MAE_total"] = float(np.asarray(self.err_size).mean())
            out["Yaw_MAE_deg"] = float(np.degrees(np.mean(self.err_yaw)))

        return out
