from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon


@dataclass
class ThreeDETRExtLossConfig:
    matcher_cost_objectness: float = 0.5
    matcher_cost_center: float = 2.0
    matcher_cost_size: float = 1.0
    matcher_cost_yaw: float = 0.5
    matcher_cost_bev_iou: float = 2.0

    loss_objectness_weight: float = 1.0
    loss_center_weight: float = 2.0
    loss_size_weight: float = 1.0
    loss_yaw_weight: float = 0.5
    loss_bev_iou_weight: float = 2.0

    size_log_clip_min: float = -8.0
    size_log_clip_max: float = 5.0
    matcher_bev_mode: str = "aabb"  # aabb | polygon
    yaw_symmetry_ratio: float = 1.2  # skip yaw loss for near-square boxes (l/w within this ratio)


def _corners_bev(center: np.ndarray, dims: np.ndarray, theta: float) -> np.ndarray:
    l, w = float(dims[0]), float(dims[1])
    hl, hw = l * 0.5, w * 0.5
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float32)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return local @ rot.T + center[:2]


def _bev_iou_np(corners_a: np.ndarray, corners_b: np.ndarray) -> float:
    try:
        pa = Polygon(corners_a)
        pb = Polygon(corners_b)
        if (not pa.is_valid) or (not pb.is_valid):
            return 0.0
        inter = pa.intersection(pb).area
        union = pa.union(pb).area
        return float(inter / (union + 1e-8))
    except Exception:
        return 0.0


@torch.no_grad()
def _pairwise_bev_iou_match(
    pred_center_norm: torch.Tensor,
    pred_size_log: torch.Tensor,
    pred_angle_vec: torch.Tensor,
    gt_center_world: torch.Tensor,
    gt_size_world: torch.Tensor,
    gt_theta: torch.Tensor,
    xyz_scale: float,
    dims_ref: float,
    log_min: float,
    log_max: float,
) -> torch.Tensor:
    q = pred_center_norm.shape[0]
    g = gt_center_world.shape[0]
    if g == 0:
        return pred_center_norm.new_zeros((q, g))

    pred_center_world = pred_center_norm * float(xyz_scale)
    pred_size_world = torch.exp(pred_size_log.clamp(min=log_min, max=log_max)) * float(dims_ref)
    pred_yaw = torch.atan2(pred_angle_vec[:, 0], pred_angle_vec[:, 1])

    out = pred_center_norm.new_zeros((q, g))

    pc = pred_center_world.detach().cpu().numpy()
    ps = pred_size_world.detach().cpu().numpy()
    pt = pred_yaw.detach().cpu().numpy()
    gc = gt_center_world.detach().cpu().numpy()
    gs = gt_size_world.detach().cpu().numpy()
    gt = gt_theta.detach().cpu().numpy()

    for qi in range(q):
        ca = _corners_bev(pc[qi], ps[qi], float(pt[qi]))
        for gi in range(g):
            cb = _corners_bev(gc[gi], gs[gi], float(gt[gi]))
            out[qi, gi] = _bev_iou_np(ca, cb)
    return out


def _build_padded_targets(targets_list: List[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    counts = [int(t["centers"].shape[0]) for t in targets_list]
    max_n = max(counts) if counts else 0
    b = len(targets_list)

    centers = torch.zeros((b, max_n, 3), dtype=torch.float32, device=device)
    dims = torch.zeros((b, max_n, 3), dtype=torch.float32, device=device)
    theta = torch.zeros((b, max_n), dtype=torch.float32, device=device)

    for bi, tgt in enumerate(targets_list):
        n = counts[bi]
        if n == 0:
            continue
        centers[bi, :n] = tgt["centers"].to(device)
        dims[bi, :n] = tgt["dims"].to(device)
        theta[bi, :n] = tgt["thetas"].to(device).view(-1)
    return centers, dims, theta, counts


def _pairwise_aabb_bev_iou(pred_center_w: torch.Tensor, pred_size_w: torch.Tensor, gt_center_w: torch.Tensor, gt_size_w: torch.Tensor) -> torch.Tensor:
    px1 = pred_center_w[:, 0:1] - pred_size_w[:, 0:1] * 0.5
    py1 = pred_center_w[:, 1:2] - pred_size_w[:, 1:2] * 0.5
    px2 = pred_center_w[:, 0:1] + pred_size_w[:, 0:1] * 0.5
    py2 = pred_center_w[:, 1:2] + pred_size_w[:, 1:2] * 0.5

    gx1 = gt_center_w[:, 0].unsqueeze(0) - gt_size_w[:, 0].unsqueeze(0) * 0.5
    gy1 = gt_center_w[:, 1].unsqueeze(0) - gt_size_w[:, 1].unsqueeze(0) * 0.5
    gx2 = gt_center_w[:, 0].unsqueeze(0) + gt_size_w[:, 0].unsqueeze(0) * 0.5
    gy2 = gt_center_w[:, 1].unsqueeze(0) + gt_size_w[:, 1].unsqueeze(0) * 0.5

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)

    iw = (ix2 - ix1).clamp(min=0.0)
    ih = (iy2 - iy1).clamp(min=0.0)
    inter = iw * ih

    area_p = (px2 - px1).clamp(min=1e-6) * (py2 - py1).clamp(min=1e-6)
    area_g = (gx2 - gx1).clamp(min=1e-6) * (gy2 - gy1).clamp(min=1e-6)
    return inter / (area_p + area_g - inter + 1e-8)


class ThreeDETRExtLossFunction(nn.Module):
    def __init__(self, cfg: ThreeDETRExtLossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else ThreeDETRExtLossConfig()

    @torch.no_grad()
    def _match(
        self,
        pred_logits: torch.Tensor,
        pred_center: torch.Tensor,
        pred_size: torch.Tensor,
        pred_angle: torch.Tensor,
        gt_center_w: torch.Tensor,
        gt_size_w: torch.Tensor,
        gt_theta: torch.Tensor,
        counts: List[int],
        xyz_scale: float,
        dims_ref: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, q = pred_logits.shape
        device = pred_logits.device
        matched_gt_idx = torch.zeros((bsz, q), dtype=torch.long, device=device)
        matched_mask = torch.zeros((bsz, q), dtype=torch.float32, device=device)

        pred_prob = pred_logits.sigmoid()

        for b in range(bsz):
            ng = counts[b]
            if ng <= 0:
                continue

            g_center_norm = gt_center_w[b, :ng] / float(xyz_scale)
            g_size_log = torch.log(gt_size_w[b, :ng].clamp(min=1e-6) / float(dims_ref))
            g_yaw_vec = torch.stack([torch.sin(gt_theta[b, :ng]), torch.cos(gt_theta[b, :ng])], dim=-1)

            center_cost = torch.cdist(pred_center[b], g_center_norm, p=1)
            size_cost = torch.cdist(pred_size[b], g_size_log, p=1)
            obj_cost = -pred_prob[b].unsqueeze(1).expand(q, ng)

            yaw_sim = pred_angle[b] @ g_yaw_vec.transpose(0, 1)
            yaw_cost = 1.0 - yaw_sim

            if self.cfg.matcher_bev_mode == "polygon":
                bev_iou = _pairwise_bev_iou_match(
                    pred_center[b],
                    pred_size[b],
                    pred_angle[b],
                    gt_center_w[b, :ng],
                    gt_size_w[b, :ng],
                    gt_theta[b, :ng],
                    xyz_scale=xyz_scale,
                    dims_ref=dims_ref,
                    log_min=self.cfg.size_log_clip_min,
                    log_max=self.cfg.size_log_clip_max,
                )
            else:
                pred_center_w = pred_center[b] * float(xyz_scale)
                pred_size_w = torch.exp(pred_size[b].clamp(min=self.cfg.size_log_clip_min, max=self.cfg.size_log_clip_max)) * float(dims_ref)
                bev_iou = _pairwise_aabb_bev_iou(
                    pred_center_w,
                    pred_size_w,
                    gt_center_w[b, :ng],
                    gt_size_w[b, :ng],
                )

            total_cost = (
                self.cfg.matcher_cost_objectness * obj_cost
                + self.cfg.matcher_cost_center * center_cost
                + self.cfg.matcher_cost_size * size_cost
                + self.cfg.matcher_cost_yaw * yaw_cost
                + self.cfg.matcher_cost_bev_iou * (1.0 - bev_iou)
            )

            row, col = linear_sum_assignment(total_cost.detach().cpu().numpy())
            row = torch.from_numpy(row).to(device=device, dtype=torch.long)
            col = torch.from_numpy(col).to(device=device, dtype=torch.long)
            matched_gt_idx[b, row] = col
            matched_mask[b, row] = 1.0

        return matched_gt_idx, matched_mask

    @staticmethod
    def _aabb_bev_iou(pred_center_w: torch.Tensor, pred_size_w: torch.Tensor, gt_center_w: torch.Tensor, gt_size_w: torch.Tensor) -> torch.Tensor:
        px1 = pred_center_w[:, 0] - pred_size_w[:, 0] * 0.5
        py1 = pred_center_w[:, 1] - pred_size_w[:, 1] * 0.5
        px2 = pred_center_w[:, 0] + pred_size_w[:, 0] * 0.5
        py2 = pred_center_w[:, 1] + pred_size_w[:, 1] * 0.5

        gx1 = gt_center_w[:, 0] - gt_size_w[:, 0] * 0.5
        gy1 = gt_center_w[:, 1] - gt_size_w[:, 1] * 0.5
        gx2 = gt_center_w[:, 0] + gt_size_w[:, 0] * 0.5
        gy2 = gt_center_w[:, 1] + gt_size_w[:, 1] * 0.5

        ix1 = torch.maximum(px1, gx1)
        iy1 = torch.maximum(py1, gy1)
        ix2 = torch.minimum(px2, gx2)
        iy2 = torch.minimum(py2, gy2)

        iw = (ix2 - ix1).clamp(min=0.0)
        ih = (iy2 - iy1).clamp(min=0.0)
        inter = iw * ih

        area_p = (px2 - px1).clamp(min=1e-6) * (py2 - py1).clamp(min=1e-6)
        area_g = (gx2 - gx1).clamp(min=1e-6) * (gy2 - gy1).clamp(min=1e-6)
        return inter / (area_p + area_g - inter + 1e-8)

    def forward(
        self,
        predictions: dict,
        targets_list: List[dict],
        xyz_scale: float = 1.0,
        dims_ref: float = 0.2,
        epoch: int = 0,
    ) -> dict:
        del epoch

        pred_logits = predictions["pred_logits"].float()
        pred_center = predictions["pred_center"].float()
        if bool(predictions.get("pred_center_world", False)):
            pred_center = pred_center / float(xyz_scale)

        pred_size_raw = predictions["pred_size"].float()
        pred_size_is_log = bool(predictions.get("pred_size_is_log", False))
        pred_size_log_is_abs = bool(predictions.get("pred_size_log_is_abs", False))
        if pred_size_is_log:
            if pred_size_log_is_abs:
                pred_size = pred_size_raw - float(np.log(max(dims_ref, 1e-8)))
                pred_size_w = torch.exp(pred_size_raw.clamp(min=self.cfg.size_log_clip_min, max=self.cfg.size_log_clip_max))
            else:
                pred_size = pred_size_raw
                pred_size_w = torch.exp(pred_size_raw.clamp(min=self.cfg.size_log_clip_min, max=self.cfg.size_log_clip_max)) * float(dims_ref)
        else:
            pred_size_w = pred_size_raw.clamp(min=1e-6)
            pred_size = torch.log(pred_size_w / float(dims_ref))

        pred_angle = F.normalize(predictions["pred_angle"].float(), dim=-1, eps=1e-6)

        gt_center_w, gt_size_w, gt_theta, counts = _build_padded_targets(targets_list, pred_logits.device)

        matched_gt_idx, matched_mask = self._match(
            pred_logits,
            pred_center,
            pred_size,
            pred_angle,
            gt_center_w,
            gt_size_w,
            gt_theta,
            counts,
            xyz_scale=xyz_scale,
            dims_ref=dims_ref,
        )

        gt_center_norm = gt_center_w / float(xyz_scale)
        gt_size_log = torch.log(gt_size_w.clamp(min=1e-6) / float(dims_ref))
        gt_yaw_vec = torch.stack([torch.sin(gt_theta), torch.cos(gt_theta)], dim=-1)

        matched_center = torch.gather(gt_center_norm, 1, matched_gt_idx.unsqueeze(-1).expand(-1, -1, 3))
        matched_size_log = torch.gather(gt_size_log, 1, matched_gt_idx.unsqueeze(-1).expand(-1, -1, 3))
        matched_yaw_vec = torch.gather(gt_yaw_vec, 1, matched_gt_idx.unsqueeze(-1).expand(-1, -1, 2))

        mask3 = matched_mask.unsqueeze(-1)
        num_gt = max(sum(counts), 1)

        l_obj = F.binary_cross_entropy_with_logits(pred_logits, matched_mask)

        l_center = F.l1_loss(pred_center, matched_center, reduction="none")
        l_center = (l_center * mask3).sum() / num_gt

        l_size = F.l1_loss(pred_size, matched_size_log, reduction="none")
        l_size = (l_size * mask3).sum() / num_gt

        yaw_sim = (pred_angle * matched_yaw_vec).sum(dim=-1)
        # Suppress yaw loss on near-symmetric boxes (ambiguous yaw).
        matched_dims = matched_size_w.clamp(min=1e-6)
        lw_ratio = torch.maximum(matched_dims[..., 0] / matched_dims[..., 1],
                                 matched_dims[..., 1] / matched_dims[..., 0])
        yaw_mask = (lw_ratio >= float(self.cfg.yaw_symmetry_ratio)).float()
        l_yaw = ((1.0 - yaw_sim) * matched_mask * yaw_mask).sum() / max((matched_mask * yaw_mask).sum(), 1.0)

        pred_center_w = pred_center * float(xyz_scale)

        matched_center_w = torch.gather(gt_center_w, 1, matched_gt_idx.unsqueeze(-1).expand(-1, -1, 3))
        matched_size_w = torch.gather(gt_size_w, 1, matched_gt_idx.unsqueeze(-1).expand(-1, -1, 3))

        iou_terms = []
        bsz, q = pred_logits.shape
        for b in range(bsz):
            qi = torch.where(matched_mask[b] > 0)[0]
            if qi.numel() == 0:
                continue
            iou_b = self._aabb_bev_iou(
                pred_center_w[b, qi],
                pred_size_w[b, qi],
                matched_center_w[b, qi],
                matched_size_w[b, qi],
            )
            iou_terms.append(iou_b)

        if len(iou_terms) == 0:
            l_iou = pred_logits.new_tensor(0.0)
        else:
            iou_all = torch.cat(iou_terms, dim=0)
            l_iou = (1.0 - iou_all).mean()

        total = (
            self.cfg.loss_objectness_weight * l_obj
            + self.cfg.loss_center_weight * l_center
            + self.cfg.loss_size_weight * l_size
            + self.cfg.loss_yaw_weight * l_yaw
            + self.cfg.loss_bev_iou_weight * l_iou
        )

        return {
            "loss": total,
            "obj": l_obj.detach(),
            "center": l_center.detach(),
            "size": l_size.detach(),
            "yaw": l_yaw.detach(),
            "iou": l_iou.detach(),
        }
