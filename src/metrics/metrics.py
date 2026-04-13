"""
3D Bounding Box Detection — Robust Evaluation Metrics (V2.3).
Upgraded to 11-Point Map Interpolation (PASCAL VOC 2012 style).
Includes Precision/Recall diagnostic reporting.
"""

import torch
import numpy as np
import math
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Union
import torch.nn.functional as F
from shapely.geometry import Polygon


@dataclass
class MetricsConfig:
    iou_thresholds: List[float] = field(default_factory=lambda: [0.25, 0.5])
    diagnostic_iou_threshold: float = 0.25
    score_threshold: float = 0.05
    nms_iou_threshold: float = 0.1
    max_detections: int = 30
    # Legacy flag kept for backward-compatible config parsing.
    # Matching now uses BEV IoU for all thresholds regardless of this value.
    use_bev_for_025: bool = False
    # Optional center-distance gate (meters) to limit candidate GTs for matching.
    # Set None to disable distance gating.
    center_match_radius: Optional[float] = None
    # Optional border crop ratio before peak detection (0.0 disables edge crop).
    edge_crop_ratio: float = 0.10
    # NMS mode for decoded detections.
    # "bev" suppresses duplicates based on XY overlap only (often cleaner for previews).
    # "3d" uses full oriented 3D IoU.
    nms_mode: str = "bev"


def corners_from_params(center: np.ndarray, dims: np.ndarray, theta: float) -> np.ndarray:
    l, w, h = dims
    cos, sin = math.cos(theta), math.sin(theta)
    hl, hw, hh = l / 2.0, w / 2.0, h / 2.0
    local = np.array([
        [-hl, -hw, -hh], [ hl, -hw, -hh], [ hl,  hw, -hh], [-hl,  hw, -hh],
        [-hl, -hw,  hh], [ hl, -hw,  hh], [ hl,  hw,  hh], [-hl,  hw,  hh],
    ])
    R = np.array([[cos, -sin, 0], [sin,  cos, 0], [0, 0, 1]])
    return (local @ R.T) + center


def bev_iou(corners_a: np.ndarray, corners_b: np.ndarray) -> float:
    """Bird's Eye View 2D IoU — ignores Z, just checks XY polygon overlap."""
    try:
        poly_a = Polygon(corners_a[:4, :2])
        poly_b = Polygon(corners_b[:4, :2])
        if not poly_a.is_valid or not poly_b.is_valid:
            return 0.0
        inter = poly_a.intersection(poly_b).area
        union = poly_a.union(poly_b).area
        return float(inter / (union + 1e-8))
    except:
        return 0.0


def oriented_iou_3d(corners_a: np.ndarray, corners_b: np.ndarray) -> float:
    """Full 3D IoU with Z-overlap."""
    z_min_a, z_max_a = corners_a[:, 2].min(), corners_a[:, 2].max()
    z_min_b, z_max_b = corners_b[:, 2].min(), corners_b[:, 2].max()
    z_overlap = max(0.0, min(z_max_a, z_max_b) - max(z_min_a, z_min_b))
    if z_overlap <= 0: return 0.0
    try:
        poly_a, poly_b = Polygon(corners_a[:4, :2]), Polygon(corners_b[:4, :2])
        if not poly_a.is_valid or not poly_b.is_valid: return 0.0
        inter_area = poly_a.intersection(poly_b).area
        if inter_area <= 0: return 0.0
        vol_inter = inter_area * z_overlap
        vol_a = poly_a.area * (z_max_a - z_min_a)
        vol_b = poly_b.area * (z_max_b - z_min_b)
        return float(vol_inter / (vol_a + vol_b - vol_inter + 1e-8))
    except:
        return 0.0


def match_iou(corners_a, corners_b, thr, use_bev_for_025: bool = False):
    """
    Full BEV IoU matching for all thresholds.
    `thr` and `use_bev_for_025` are kept for API compatibility with existing callers.
    """
    _ = thr
    _ = use_bev_for_025
    return bev_iou(corners_a, corners_b)


def angular_error(t1: float, t2: float) -> float:
    diff = abs(t1 - t2) % math.pi
    return min(diff, math.pi - diff)


def _score_stats(scores: List[float]) -> Dict[str, float]:
    if len(scores) == 0:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p99": 0.0,
        }
    arr = np.asarray(scores, dtype=np.float32)
    q = np.percentile(arr, [50, 90, 99])
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "p50": float(q[0]),
        "p90": float(q[1]),
        "p99": float(q[2]),
    }


def decode_predictions(
    predictions: torch.Tensor,
    xyz_scale: float,
    dims_ref: float,
    cfg: MetricsConfig,
    return_debug: bool = False,
) -> Union[List[List[dict]], Tuple[List[List[dict]], List[dict]]]:
    B, _, H, W = predictions.shape
    heatmap = torch.sigmoid(predictions[:, 0:1].float())
    
    # Optional edge crop to suppress border artifacts
    if cfg.edge_crop_ratio > 0:
        crop = min(float(cfg.edge_crop_ratio), 0.49)
        mh = max(1, int(H * crop))
        mw = max(1, int(W * crop))
        heatmap[:, :, :mh, :] = 0
        heatmap[:, :, -mh:, :] = 0
        heatmap[:, :, :, :mw] = 0
        heatmap[:, :, :, -mw:] = 0

    # Local Maxima
    hm_max = F.max_pool2d(heatmap, 3, stride=1, padding=1)
    heatmap = heatmap * (heatmap == hm_max).float()

    all_dets = []
    all_debug = []
    for b in range(B):
        h_flat = heatmap[b, 0].view(-1)
        scores, indices = torch.topk(h_flat, min(cfg.max_detections, H * W))
        scores, indices = scores.cpu(), indices.cpu()
        
        dets = []
        for s, idx in zip(scores, indices):
            if s < cfg.score_threshold: continue 
            iy, ix = idx // W, idx % W
            p = predictions[b, :, iy, ix].detach().cpu().numpy()

            # Keep sub-pixel offsets in a stable range during early training.
            off_x = float(np.clip(p[1], -1.0, 1.0))
            off_y = float(np.clip(p[2], -1.0, 1.0))
            cx = ((ix + off_x) / (W - 1) - 0.5) * 2.0 * xyz_scale
            cy = ((iy + off_y) / (H - 1) - 0.5) * 2.0 * xyz_scale
            cz, theta = p[3], math.atan2(p[7], p[8])
            dims = np.exp(np.clip(p[4:7], -10, 5)) * dims_ref
            dims = np.maximum(dims, 0.03) 
            
            center = np.array([cx, cy, cz])
            corners = corners_from_params(center, dims, theta)
            dets.append({"score": float(s.item()), "center": center, "dims": dims, "theta": theta, "corners": corners})

        keep = []
        nms_fn = bev_iou if cfg.nms_mode.lower() == "bev" else oriented_iou_3d
        for d in sorted(dets, key=lambda x: x["score"], reverse=True):
            if any(nms_fn(d["corners"], k["corners"]) > cfg.nms_iou_threshold for k in keep):
                continue
            keep.append(d)
        all_dets.append(keep)

        if return_debug:
            border = 0
            border_px = 0.1
            for d in keep:
                u = (d["center"][0] / (2.0 * xyz_scale) + 0.5) * (W - 1)
                v = (d["center"][1] / (2.0 * xyz_scale) + 0.5) * (H - 1)
                if (u < border_px * (W - 1)) or (u > (1.0 - border_px) * (W - 1)) or \
                   (v < border_px * (H - 1)) or (v > (1.0 - border_px) * (H - 1)):
                    border += 1

            topk_scores = scores.tolist()
            kept_scores = [d["score"] for d in keep]
            all_debug.append({
                "num_topk": int(len(topk_scores)),
                "num_after_threshold": int(len(dets)),
                "num_after_nms": int(len(keep)),
                "topk_score_stats": _score_stats(topk_scores),
                "kept_score_stats": _score_stats(kept_scores),
                "heatmap_max": float(heatmap[b, 0].max().item()),
                "heatmap_mean": float(heatmap[b, 0].mean().item()),
                "border_fraction": float(border / max(len(keep), 1)),
            })

    if return_debug:
        return all_dets, all_debug
    return all_dets


class BBox3DMetrics:
    def __init__(self, cfg: Optional[MetricsConfig] = None, xyz_scale: float = 1.0):
        self.cfg = cfg if cfg is not None else MetricsConfig()
        self.xyz_scale = xyz_scale
        self.reset()

    def reset(self):
        self.scores = {t: [] for t in self.cfg.iou_thresholds}
        self.tp_3d = {t: [] for t in self.cfg.iou_thresholds}
        self.total_gt = 0
        self.err_center, self.err_size, self.err_yaw = [], [], []

    def _within_center_gate(self, det_center: np.ndarray, gt_center: np.ndarray) -> bool:
        if self.cfg.center_match_radius is None:
            return True
        return np.linalg.norm(det_center - gt_center) <= float(self.cfg.center_match_radius)

    def update(self, detections_batch: List[List[dict]], targets_batch: List[dict]):
        for dets, tgt in zip(detections_batch, targets_batch):
            gt_c, gt_d, gt_t = tgt["centers"].cpu().numpy(), tgt["dims"].cpu().numpy(), tgt["thetas"].cpu().numpy()
            self.total_gt += gt_c.shape[0]
            gt_corn = [corners_from_params(gt_c[i], gt_d[i], gt_t[i, 0]) for i in range(gt_c.shape[0])]

            for thr in self.cfg.iou_thresholds:
                matched_gt = set()
                sorted_dets = sorted(dets, key=lambda x: x["score"], reverse=True)
                for d in sorted_dets:
                    best_iou, best_idx = -1.0, -1
                    for g in range(gt_c.shape[0]):
                        if g in matched_gt: continue
                        if not self._within_center_gate(d["center"], gt_c[g]): continue
                        iou = match_iou(d["corners"], gt_corn[g], thr, self.cfg.use_bev_for_025)
                        if iou > best_iou: best_iou, best_idx = iou, g
                    
                    is_tp = (best_iou >= thr)
                    self.scores[thr].append(d["score"])
                    self.tp_3d[thr].append(int(is_tp))
                    if is_tp: matched_gt.add(best_idx)

            # Regression errors
            matched_diag = set()
            for d in sorted(dets, key=lambda x: x["score"], reverse=True):
                best_iou, best_idx = -1.0, -1
                for g in range(gt_c.shape[0]):
                    if g in matched_diag: continue
                    if not self._within_center_gate(d["center"], gt_c[g]): continue
                    iou = bev_iou(d["corners"], gt_corn[g])
                    if iou > best_iou: best_iou, best_idx = iou, g
                
                if best_iou >= self.cfg.diagnostic_iou_threshold:
                    matched_diag.add(best_idx)
                    self.err_center.append(np.abs(d["center"] - gt_c[best_idx]))
                    self.err_size.append(np.abs(d["dims"] - gt_d[best_idx]))
                    self.err_yaw.append(angular_error(d["theta"], float(gt_t[best_idx, 0])))

    def compute(self) -> Dict[str, float]:
        res = {"total_gt": self.total_gt}
        for thr in self.cfg.iou_thresholds:
            scores, tp = np.array(self.scores[thr]), np.array(self.tp_3d[thr])
            if len(scores) == 0 or self.total_gt <= 0:
                res[f"3D_AP_{thr}"] = 0.0; res[f"3D_Rec_{thr}"] = 0.0; res[f"3D_Prec_{thr}"] = 0.0
                continue
            
            indices = np.argsort(-scores)
            tp = tp[indices]; tp_cum = np.cumsum(tp)
            rec, prec = tp_cum / self.total_gt, tp_cum / np.arange(1, len(tp) + 1)
            
            # PASCAL VOC 11-point interpolation
            ap = 0.0
            for r in np.linspace(0.0, 1.0, 11):
                p_at_r = prec[rec >= r]
                ap += np.max(p_at_r) / 11.0 if len(p_at_r) > 0 else 0.0
            
            res[f"3D_AP_{thr}"] = float(np.clip(ap, 0.0, 1.0))
            res[f"3D_Rec_{thr}"] = float(np.clip(rec[-1], 0.0, 1.0))
            res[f"3D_Prec_{thr}"] = float(np.clip(prec[-1], 0.0, 1.0))

        if self.err_center:
            res["Center_MAE_total"] = float(np.array(self.err_center).mean())
            res["Size_MAE_total"] = float(np.array(self.err_size).mean())
            res["Yaw_MAE_deg"] = float(np.degrees(np.mean(self.err_yaw)))
        return res
