"""
DETR-style set loss adapted for dense 3D heatmap outputs.

This module keeps the 3DETR spirit (Hungarian matching on 3D box geometry)
while supporting the current model output format: (B, 9, H, W).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

@dataclass
class DETR3DLossConfig:
    # Query generation from dense predictions
    num_queries: int = 64
    query_score_floor: float = 0.01

    # Hungarian matching costs
    matcher_cost_giou: float = 2.0
    matcher_cost_box_corners: float = 1.0
    matcher_cost_objectness: float = 0.5

    # Weighted losses
    loss_giou_weight: float = 2.0
    loss_box_corners_weight: float = 1.0
    loss_size_weight: float = 0.5
    loss_size_reg_weight: float = 0.2
    loss_yaw_weight: float = 1.0
    loss_objectness_weight: float = 1.0

    # Progressive GIoU emphasis
    giou_boost_epoch: int = 10
    giou_boost_factor: float = 2.0


# -----------------------------------------------------------------------------
# Geometry utilities
# -----------------------------------------------------------------------------

def corners_from_params(center: torch.Tensor, dims: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Build 8 corners from center + (l,w,h) + yaw."""
    l, w, h = dims[0], dims[1], dims[2]
    hl, hw, hh = l / 2, w / 2, h / 2

    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    zero = torch.zeros_like(cos_t)
    one = torch.ones_like(cos_t)

    local = torch.stack([
        torch.stack([-hl, -hw, -hh]),
        torch.stack([hl, -hw, -hh]),
        torch.stack([hl, hw, -hh]),
        torch.stack([-hl, hw, -hh]),
        torch.stack([-hl, -hw, hh]),
        torch.stack([hl, -hw, hh]),
        torch.stack([hl, hw, hh]),
        torch.stack([-hl, hw, hh]),
    ])
    R = torch.stack([
        torch.stack([cos_t, -sin_t, zero]),
        torch.stack([sin_t, cos_t, zero]),
        torch.stack([zero, zero, one]),
    ])
    return local @ R.T + center


def aabb_iou_3d(corners_a: torch.Tensor, corners_b: torch.Tensor) -> torch.Tensor:
    """Axis-aligned 3D IoU proxy from oriented corners."""
    min_a, _ = corners_a.min(dim=0)
    max_a, _ = corners_a.max(dim=0)
    min_b, _ = corners_b.min(dim=0)
    max_b, _ = corners_b.max(dim=0)

    inter_dims = (torch.min(max_a, max_b) - torch.max(min_a, min_b)).clamp(min=0)
    inter_vol = inter_dims.prod()

    vol_a = (max_a - min_a).clamp(min=1e-6).prod()
    vol_b = (max_b - min_b).clamp(min=1e-6).prod()
    return inter_vol / (vol_a + vol_b - inter_vol + 1e-8)


def pairwise_aabb_iou(pred_corners: torch.Tensor, gt_corners: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU matrix: (Q, G)."""
    q = pred_corners.shape[0]
    g = gt_corners.shape[0]
    out = pred_corners.new_zeros((q, g))
    for qi in range(q):
        for gi in range(g):
            out[qi, gi] = aabb_iou_3d(pred_corners[qi], gt_corners[gi])
    return out


def targets_to_padded_corners(targets_list: List[dict], device: torch.device) -> Tuple[torch.Tensor, List[int]]:
    """Convert variable-length target list to padded (B, Nmax, 8, 3)."""
    batch_size = len(targets_list)
    counts = [int(t["original_corners"].shape[0]) for t in targets_list]
    max_n = max(counts) if counts else 0

    padded = torch.zeros((batch_size, max_n, 8, 3), dtype=torch.float32, device=device)
    for b, tgt in enumerate(targets_list):
        n = counts[b]
        if n > 0:
            padded[b, :n] = tgt["original_corners"].to(device)
    return padded, counts


def targets_to_padded_yaw_unit(targets_list: List[dict], counts: List[int], device: torch.device) -> torch.Tensor:
    """Build padded yaw unit vectors (cos, sin) as (B, Nmax, 2)."""
    batch_size = len(targets_list)
    max_n = max(counts) if counts else 0
    yaw_unit = torch.zeros((batch_size, max_n, 2), dtype=torch.float32, device=device)
    for b, tgt in enumerate(targets_list):
        n = counts[b]
        if n <= 0:
            continue
        theta = tgt.get("thetas", None)
        if isinstance(theta, torch.Tensor) and theta.numel() >= n:
            th = theta[:n].to(device).view(-1)
            yaw_unit[b, :n, 0] = torch.cos(th)
            yaw_unit[b, :n, 1] = torch.sin(th)
    return yaw_unit


# -----------------------------------------------------------------------------
# Dense -> query adapter
# -----------------------------------------------------------------------------

def decode_dense_queries(
    predictions: torch.Tensor,
    xyz_scale: float,
    dims_ref: float,
    num_queries: int,
    query_score_floor: float,
) -> dict:
    """
    Convert dense outputs (B,9,H,W) into fixed query sets for Hungarian matching.
    """
    bsz, _, h, w = predictions.shape
    device = predictions.device

    heatmap = torch.sigmoid(predictions[:, 0:1].float())
    hm_max = F.max_pool2d(heatmap, 3, stride=1, padding=1)
    heatmap = heatmap * (heatmap == hm_max).float()

    q = min(num_queries, h * w)
    box_corners = torch.zeros((bsz, q, 8, 3), dtype=predictions.dtype, device=device)
    size_norm = torch.zeros((bsz, q, 3), dtype=predictions.dtype, device=device)
    yaw_unit = torch.zeros((bsz, q, 2), dtype=predictions.dtype, device=device)
    objectness = torch.zeros((bsz, q), dtype=predictions.dtype, device=device)

    for b in range(bsz):
        flat = heatmap[b, 0].reshape(-1)
        scores, indices = torch.topk(flat, k=q)

        for qi in range(q):
            s = scores[qi]
            idx = indices[qi]
            iy = idx // w
            ix = idx % w
            p = predictions[b, :, iy, ix]

            # Keep sub-pixel offsets bounded for stable matching.
            off_x = torch.clamp(p[1], min=-1.0, max=1.0)
            off_y = torch.clamp(p[2], min=-1.0, max=1.0)
            cx = ((ix + off_x) / (w - 1) - 0.5) * 2.0 * xyz_scale
            cy = ((iy + off_y) / (h - 1) - 0.5) * 2.0 * xyz_scale
            cz = p[3]

            dims = torch.exp(p[4:7].clamp(min=-10.0, max=5.0)) * dims_ref
            dims = torch.clamp(dims, min=0.03)
            theta = torch.atan2(p[7], p[8])
            yaw_vec = p[7:9]
            yaw_vec = yaw_vec / torch.clamp(torch.norm(yaw_vec, p=2), min=1e-6)

            center = torch.stack([cx, cy, cz])
            corners = corners_from_params(center, dims, theta)

            box_corners[b, qi] = corners
            size_norm[b, qi] = dims
            yaw_unit[b, qi] = yaw_vec
            objectness[b, qi] = s if s >= query_score_floor else 0.0

    return {
        "box_corners": box_corners,
        "size_normalized": size_norm,
        "yaw_unit": yaw_unit,
        "objectness_prob": objectness,
    }


# -----------------------------------------------------------------------------
# Matcher + criterion
# -----------------------------------------------------------------------------

class MatcherLoss(nn.Module):
    def __init__(self, cfg: DETR3DLossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    @torch.no_grad()
    def forward(self, outputs: dict, targets: torch.Tensor, gt_counts: List[int], epoch: int) -> dict:
        bsz, q, _, _ = outputs["box_corners"].shape
        device = outputs["box_corners"].device

        per_prop_gt_inds = torch.zeros((bsz, q), dtype=torch.int64, device=device)
        proposal_matched_mask = torch.zeros((bsz, q), dtype=torch.float32, device=device)
        assignments = []

        giou_cost_weight = self.cfg.matcher_cost_giou
        if epoch >= self.cfg.giou_boost_epoch:
            giou_cost_weight *= self.cfg.giou_boost_factor

        for b in range(bsz):
            ng = gt_counts[b]
            if ng <= 0:
                assignments.append([])
                continue

            pred = outputs["box_corners"][b]         # (Q, 8, 3)
            gt = targets[b, :ng]                      # (Ng, 8, 3)

            corner_cost = torch.cdist(pred.view(q, -1), gt.view(ng, -1), p=1)
            giou = pairwise_aabb_iou(pred, gt)
            score_cost = -outputs["objectness_prob"][b].unsqueeze(1).expand(q, ng)

            total_cost = (
                self.cfg.matcher_cost_box_corners * corner_cost
                + giou_cost_weight * (1.0 - giou)
                + self.cfg.matcher_cost_objectness * score_cost
            )

            row, col = linear_sum_assignment(total_cost.detach().cpu().numpy())
            row = torch.from_numpy(row).long().to(device)
            col = torch.from_numpy(col).long().to(device)

            per_prop_gt_inds[b, row] = col
            proposal_matched_mask[b, row] = 1.0
            assignments.append((row, col))

        return {
            "assignments": assignments,
            "per_prop_gt_inds": per_prop_gt_inds,
            "proposal_matched_mask": proposal_matched_mask,
        }


class SetCriterion(nn.Module):
    def __init__(self, cfg: DETR3DLossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.matcher = MatcherLoss(cfg)

    def loss_box_corners(self, outputs: dict, targets: torch.Tensor, counts: List[int], assignments: dict) -> torch.Tensor:
        pred = outputs["box_corners"]
        idx = assignments["per_prop_gt_inds"]
        mask = assignments["proposal_matched_mask"]

        matched_gt = torch.gather(
            targets,
            1,
            idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 3),
        )
        l1 = F.l1_loss(pred, matched_gt, reduction="none").sum(dim=(-1, -2))
        l1 = (l1 * mask).sum()

        denom = max(sum(counts), 1)
        return l1 / denom

    def loss_giou(self, outputs: dict, targets: torch.Tensor, counts: List[int], assignments: dict) -> torch.Tensor:
        pred = outputs["box_corners"]
        idx = assignments["per_prop_gt_inds"]
        mask = assignments["proposal_matched_mask"]

        matched_gt = torch.gather(
            targets,
            1,
            idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 3),
        )

        giou_sum = pred.new_tensor(0.0)
        matched = int(mask.sum().item())
        if matched == 0:
            return giou_sum

        bsz, q, _, _ = pred.shape
        for b in range(bsz):
            q_idx = torch.where(mask[b] > 0)[0]
            for qi in q_idx:
                giou_sum = giou_sum + (1.0 - aabb_iou_3d(pred[b, qi], matched_gt[b, qi]))
        return giou_sum / matched

    def loss_size(self, outputs: dict, targets: torch.Tensor, counts: List[int], assignments: dict) -> torch.Tensor:
        pred_sizes = outputs["size_normalized"]
        idx = assignments["per_prop_gt_inds"]
        mask = assignments["proposal_matched_mask"]

        gt_sizes = targets.max(dim=2)[0] - targets.min(dim=2)[0]  # (B, Ng, 3)
        matched_gt_sizes = torch.gather(
            gt_sizes,
            1,
            idx.unsqueeze(-1).expand(-1, -1, 3),
        )

        l1 = F.l1_loss(
            torch.log(pred_sizes + 1e-6),
            torch.log(matched_gt_sizes + 1e-6),
            reduction="none",
        ).sum(dim=-1)
        l1 = (l1 * mask).sum()
        denom = max(sum(counts), 1)
        return l1 / denom

    def loss_size_regularization(self, outputs: dict, targets: torch.Tensor, counts: List[int], assignments: dict) -> torch.Tensor:
        pred_sizes = outputs["size_normalized"]
        idx = assignments["per_prop_gt_inds"]
        mask = assignments["proposal_matched_mask"]

        gt_sizes = targets.max(dim=2)[0] - targets.min(dim=2)[0]
        matched_gt_sizes = torch.gather(
            gt_sizes,
            1,
            idx.unsqueeze(-1).expand(-1, -1, 3),
        )

        # Symmetric tolerance band around GT to avoid bias toward tiny boxes.
        ratio = pred_sizes / (matched_gt_sizes + 1e-6)
        upper = 1.2
        lower = 1.0 / upper
        penalty = (F.relu(ratio - upper) + F.relu(lower - ratio)).sum(dim=-1)
        penalty = (penalty * mask).sum()
        denom = max(sum(counts), 1)
        return penalty / denom

    def loss_yaw(self, outputs: dict, gt_yaw_unit: torch.Tensor, assignments: dict) -> torch.Tensor:
        pred_yaw = outputs["yaw_unit"]  # (B, Q, 2), normalized in decoder
        idx = assignments["per_prop_gt_inds"]
        mask = assignments["proposal_matched_mask"]

        matched_gt_yaw = torch.gather(
            gt_yaw_unit,
            1,
            idx.unsqueeze(-1).expand(-1, -1, 2),
        )
        has_gt = (matched_gt_yaw.pow(2).sum(dim=-1) > 0).float()
        eff_mask = mask * has_gt

        dot = (pred_yaw * matched_gt_yaw).sum(dim=-1).clamp(min=-1.0, max=1.0).abs()
        # 180-degree ambiguity-safe yaw supervision.
        loss = (1.0 - dot) * eff_mask
        denom = torch.clamp(eff_mask.sum(), min=1.0)
        return loss.sum() / denom

    def loss_objectness(self, outputs: dict, assignments: dict) -> torch.Tensor:
        obj = outputs["objectness_prob"].clamp(1e-6, 1 - 1e-6)
        target_obj = assignments["proposal_matched_mask"]
        return F.binary_cross_entropy(obj, target_obj)

    def forward(
        self,
        outputs: dict,
        targets: torch.Tensor,
        gt_counts: List[int],
        gt_yaw_unit: torch.Tensor,
        epoch: int = 0,
    ) -> tuple[torch.Tensor, dict, dict]:
        assignments = self.matcher(outputs, targets, gt_counts, epoch)

        l_corner = self.loss_box_corners(outputs, targets, gt_counts, assignments)
        l_giou = self.loss_giou(outputs, targets, gt_counts, assignments)
        l_size = self.loss_size(outputs, targets, gt_counts, assignments)
        l_size_reg = self.loss_size_regularization(outputs, targets, gt_counts, assignments)
        l_yaw = self.loss_yaw(outputs, gt_yaw_unit, assignments)
        l_obj = self.loss_objectness(outputs, assignments)

        total = (
            self.cfg.loss_box_corners_weight * l_corner
            + self.cfg.loss_giou_weight * l_giou
            + self.cfg.loss_size_weight * l_size
            + self.cfg.loss_size_reg_weight * l_size_reg
            + self.cfg.loss_yaw_weight * l_yaw
            + self.cfg.loss_objectness_weight * l_obj
        )

        return total, {
            "loss_box_corners": l_corner,
            "loss_giou": l_giou,
            "loss_size": l_size,
            "loss_size_reg": l_size_reg,
            "loss_yaw": l_yaw,
            "loss_objectness": l_obj,
        }, assignments


# -----------------------------------------------------------------------------
# Public wrapper used by train.py
# -----------------------------------------------------------------------------

class LossFunction(nn.Module):
    """Drop-in loss module for train.py when using `loss_backend: center3d_set`."""

    def __init__(self, cfg: Optional[DETR3DLossConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else DETR3DLossConfig()
        self.criterion = SetCriterion(self.cfg)

    def forward(
        self,
        predictions: torch.Tensor,
        targets_list: List[dict],
        xyz_scale: float = 1.0,
        dims_ref: float = 0.2,
        epoch: int = 0,
    ) -> dict:
        targets, counts = targets_to_padded_corners(targets_list, predictions.device)
        gt_yaw_unit = targets_to_padded_yaw_unit(targets_list, counts, predictions.device)
        outputs = decode_dense_queries(
            predictions,
            xyz_scale=xyz_scale,
            dims_ref=dims_ref,
            num_queries=self.cfg.num_queries,
            query_score_floor=self.cfg.query_score_floor,
        )

        total, loss_dict, _ = self.criterion(outputs, targets, counts, gt_yaw_unit, epoch=epoch)

        pred_hm = torch.sigmoid(predictions[:, 0:1]).detach()
        return {
            "loss": total,
            # Preferred logging key for DETR3D objectness branch
            "obj": loss_dict["loss_objectness"].detach(),
            # Backward compatibility with older logging/visualization paths
            "hm": loss_dict["loss_objectness"].detach(),
            "size": loss_dict["loss_size"].detach(),
            "yaw": loss_dict["loss_yaw"].detach(),
            "iou": loss_dict["loss_giou"].detach(),
            "corner": loss_dict["loss_box_corners"].detach(),
            "size_reg": loss_dict["loss_size_reg"].detach(),
            "pred_hm": pred_hm,
        }
