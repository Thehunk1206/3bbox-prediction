import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field


# ─── Configuration ────────────────────────────────────────────────────────────

@dataclass
class LossConfig:
    """Fully configurable loss weights and toggles."""

    # Heatmap / Objectness — Focal Loss
    use_heatmap: bool    = True
    heatmap_weight: float = 1.0
    focal_alpha: float   = 2.0
    focal_gamma: float   = 4.0
    heatmap_sigma: float = 1.0   # Gaussian radius for target heatmap

    # Center Regression — Smooth L1
    use_center: bool     = True
    offset_weight: float = 1.0
    depth_weight: float  = 1.0

    # Size Regression — Smooth L1 in ref-normalised log-space
    use_size: bool       = True
    size_weight: float   = 1.0

    # Yaw — cosine distance on normalised sin/cos vector
    use_yaw: bool        = True
    yaw_weight: float    = 1.0
    yaw_symmetry_pi: bool = True  # treat theta and theta+pi as equivalent

    # Depth-map supervision (auxiliary, uses PC Z channel)
    use_depth_supervision: bool = False
    depth_supervision_weight: float = 0.2

    # AABB-Proxy DIoU (approximate differentiable regulariser)
    use_iou: bool        = True
    iou_weight: float    = 0.5   # kept low — this is an approximation

    # 8-Corner Loss — symmetry-aware SmoothL1
    use_corner: bool     = True
    corner_weight: float = 2.0

    # 3DETR-style Size Regularization
    # Penalizes boxes that are significantly larger than GT
    use_size_reg: bool   = True
    size_reg_weight: float = 1.0

    # Staged warm-up: geometric losses (IoU + corner) ramp from 0 → full weight
    # over `ramp_epochs` epochs.  Set to 0 to disable ramping.
    ramp_epochs: int     = 10
    
    # Progressive matching: increase GIoU influence after epoch N
    giou_boost_epoch: int = 10
    giou_boost_factor: float = 5.0


# ─── Utilities ────────────────────────────────────────────────────────────────

def draw_gaussian(heatmap: torch.Tensor, center_x: float, center_y: float,
                  sigma: float) -> torch.Tensor:
    """
    Renders a 2-D Gaussian onto *heatmap* (1, H, W) in-place via pixel-wise max.

    Uses floor-based centering so the peak lands at int(cx), int(cy).
    """
    _, H, W = heatmap.shape
    device  = heatmap.device

    # Floor assignment — canonical CenterNet convention, offset ∈ [0,1)
    cx_i = int(center_x)   # floor
    cy_i = int(center_y)   # floor

    ys = torch.arange(H, device=device, dtype=torch.float32)
    xs = torch.arange(W, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    dist_sq = (xx - cx_i) ** 2 + (yy - cy_i) ** 2
    gaussian = torch.exp(-dist_sq / (2.0 * sigma ** 2))
    heatmap[0] = torch.max(heatmap[0], gaussian)
    return heatmap


def world_to_grid(cx: torch.Tensor, cy: torch.Tensor,
                  xyz_scale: float, W: int, H: int):
    """Maps centred world XY ∈ [-xyz_scale, xyz_scale] → grid coordinates."""
    gx = (cx / (2.0 * xyz_scale) + 0.5) * (W - 1)
    gy = (cy / (2.0 * xyz_scale) + 0.5) * (H - 1)
    return gx, gy


def corners_from_params(center: torch.Tensor, dims: torch.Tensor,
                        theta: torch.Tensor) -> torch.Tensor:
    """
    Reconstruct (8, 3) oriented corners from center (3,), dims (3,=(l,w,h)),
    and yaw angle theta (scalar, radians).

    Canonical ordering (Bottom-4 CCW then Top-4 CCW):
        0: BFL  1: BFR  2: BBR  3: BBL
        4: TFL  5: TFR  6: TBR  7: TBL
    hh (half-height) maps to ±Z axis.
    """
    l, w, h = dims[0], dims[1], dims[2]
    hl, hw, hh = l / 2, w / 2, h / 2

    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    zero = torch.zeros_like(cos_t)
    one  = torch.ones_like(cos_t)

    local = torch.stack([
        torch.stack([-hl, -hw, -hh]),   # 0: Bottom Front Left
        torch.stack([ hl, -hw, -hh]),   # 1: Bottom Front Right
        torch.stack([ hl,  hw, -hh]),   # 2: Bottom Back Right
        torch.stack([-hl,  hw, -hh]),   # 3: Bottom Back Left
        torch.stack([-hl, -hw,  hh]),   # 4: Top Front Left
        torch.stack([ hl, -hw,  hh]),   # 5: Top Front Right
        torch.stack([ hl,  hw,  hh]),   # 6: Top Back Right
        torch.stack([-hl,  hw,  hh]),   # 7: Top Back Left
    ])  # (8, 3)

    R = torch.stack([
        torch.stack([cos_t, -sin_t, zero]),
        torch.stack([sin_t,  cos_t, zero]),
        torch.stack([zero,   zero,  one ]),
    ])  # (3, 3)

    return local @ R.T + center   # (8, 3) world-frame corners


def aabb_proxy_diou(corners_a: torch.Tensor,
                    corners_b: torch.Tensor) -> torch.Tensor:
    """
    **AABB-Proxy DIoU** (not true oriented 3-D IoU).

    Computes axis-aligned bounding-box overlap from the 8 oriented corners,
    then adds a centre-distance penalty (DIoU term).  Fast and differentiable;
    useful as a geometric regulariser early in training, but overestimates
    overlap for rotated boxes.  Should be replaced with oriented BEV + z-overlap
    for the final production loss.
    """
    min_a, _ = corners_a.min(dim=0)
    max_a, _ = corners_a.max(dim=0)
    min_b, _ = corners_b.min(dim=0)
    max_b, _ = corners_b.max(dim=0)

    inter_dims = (torch.min(max_a, max_b) - torch.max(min_a, min_b)).clamp(min=0)
    inter_vol  = inter_dims.prod()

    vol_a = (max_a - min_a).clamp(min=1e-6).prod()
    vol_b = (max_b - min_b).clamp(min=1e-6).prod()
    iou   = inter_vol / (vol_a + vol_b - inter_vol + 1e-8)

    # DIoU centre-distance penalty
    c_a   = (min_a + max_a) / 2
    c_b   = (min_b + max_b) / 2
    rho2  = ((c_a - c_b) ** 2).sum()
    c2    = ((torch.max(max_a, max_b) - torch.min(min_a, min_b)) ** 2).sum() + 1e-8

    return iou - rho2 / c2


def symmetry_aware_corner_loss(smooth_l1: nn.SmoothL1Loss,
                                pred_corners: torch.Tensor,
                                gt_corners: torch.Tensor) -> torch.Tensor:
    """
    Symmetry-aware 8-corner SmoothL1.

    For boxes that are symmetric under a 180° yaw flip (very common in practice),
    the same physical box can be represented by either θ or θ+π.  Naively, the
    corner loss will penalise a correct prediction if the conventions differ by
    exactly 180°.

    Fix: compute the corner loss for both the original gt ordering and the
    180°-flipped gt (corners[[4,5,6,7,0,1,2,3]] reorders top↔bottom and
    reverses within each face), then take the minimum.
    """
    # Standard ordering
    loss_0 = smooth_l1(pred_corners, gt_corners).sum()

    # 180° flip: swap top ↔ bottom face AND reverse within each face so the
    # spatial correspondence is maintained under a π rotation.
    # Under a π yaw rotation the CCW bottom face [0,1,2,3] maps to [2,3,0,1]
    # and the top face [4,5,6,7] maps to [6,7,4,5].
    gt_flipped = gt_corners[[2, 3, 0, 1, 6, 7, 4, 5]]
    loss_pi   = smooth_l1(pred_corners, gt_flipped).sum()

    return torch.minimum(loss_0, loss_pi)


# ─── Sub-losses ───────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """Modified Focal Loss for dense heatmap prediction (CenterNet-style)."""

    def __init__(self, alpha: float = 2.0, gamma: float = 4.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred:   (B, 1, H, W) — sigmoid-activated heatmap
        target: (B, 1, H, W) — Gaussian ground-truth heatmap ∈ [0, 1]
        """
        pos = target.eq(1).float()
        neg = target.lt(1).float()
        neg_weights = (1 - target).pow(self.gamma)

        pos_loss = torch.log(pred + 1e-12) * (1 - pred).pow(self.alpha) * pos
        neg_loss = torch.log(1 - pred + 1e-12) * pred.pow(self.alpha) * neg_weights * neg

        num_pos = pos.sum().clamp(min=1)
        return -(pos_loss.sum() + neg_loss.sum()) / num_pos


# ─── Combined Loss ────────────────────────────────────────────────────────────

class BBox3DLoss(nn.Module):
    """
    V2 multi-task loss for CenterPoint-style 3-D detection.

    Model output channels (B, 9, H, W):
        0   — heatmap logit
        1-2 — sub-pixel XY offset  (floor-based, target ∈ [0,1))
        3   — depth Z (world space, after re-centring)
        4-6 — log(dims / dims_ref)  for l, w, h
        7-8 — yaw sin, cos (raw, will be normalised inside loss)

    GT targets per batch item (dict):
        centers          (N, 3)   world XYZ after scene re-centring
        dims             (N, 3)   absolute l, w, h in metres
        thetas           (N, 1)   yaw angle in radians
        original_corners (N, 8, 3) canonical 8-corner world coords
    """

    def __init__(self, cfg: LossConfig | None = None):
        super().__init__()
        self.cfg       = cfg if cfg is not None else LossConfig()
        self.focal     = FocalLoss(self.cfg.focal_alpha, self.cfg.focal_gamma)
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none")

    # ── public interface ──────────────────────────────────────────────────────
    def forward(self, predictions: torch.Tensor, targets_list: list,
                xyz_scale: float = 1.0,
                dims_ref: float  = 0.2,
                epoch: int       = 0) -> dict:
        """
        Args:
            predictions  : (B, 9, H, W) raw model outputs
            targets_list : list[dict], one dict per batch item
            xyz_scale    : half-range of XY world coordinates [m]
            dims_ref     : reference dimension for log-space normalisation [m]
            epoch        : current training epoch (used for loss ramping)
        """
        device = predictions.device
        B, C, H, W = predictions.shape
        cfg = self.cfg

        # ── Staged ramp factor for geometric losses ───────────────────────────
        # ── Staged/Progressive Weighting (3DETR style) ───────────────────────
        if cfg.ramp_epochs > 0:
            ramp = min(1.0, epoch / cfg.ramp_epochs)
        else:
            ramp = 1.0
            
        # Progressive geometric emphasis without double-counting cfg.iou_weight
        iou_ramp_factor = ramp
        if epoch >= cfg.giou_boost_epoch:
            iou_ramp_factor *= cfg.giou_boost_factor

        loss_hm       = torch.tensor(0.0, device=device)
        loss_offset   = torch.tensor(0.0, device=device)
        loss_depth    = torch.tensor(0.0, device=device)
        loss_size     = torch.tensor(0.0, device=device)
        loss_size_reg = torch.tensor(0.0, device=device)
        loss_yaw      = torch.tensor(0.0, device=device)
        loss_iou      = torch.tensor(0.0, device=device)
        loss_corner   = torch.tensor(0.0, device=device)

        pred_hm = torch.sigmoid(predictions[:, 0:1])

        # ── 1. Heatmap focal loss (vectorised per batch item) ─────────────────
        if cfg.use_heatmap:
            target_hm = torch.zeros_like(pred_hm)

            for b, tgt in enumerate(targets_list):
                for i in range(tgt["centers"].shape[0]):
                    cx, cy = tgt["centers"][i, 0], tgt["centers"][i, 1]
                    gx, gy = world_to_grid(cx, cy, xyz_scale, W, H)
                    gx_f, gy_f = gx.item(), gy.item()
                    # Only render if the continuous centre lies within the map
                    if 0.0 <= gx_f < W and 0.0 <= gy_f < H:
                        draw_gaussian(target_hm[b], gx_f, gy_f, cfg.heatmap_sigma)

            loss_hm = self.focal(pred_hm, target_hm)

        # ── 2–7. Per-object regression losses ─────────────────────────────────
        obj_count = 0
        for b, tgt in enumerate(targets_list):
            for i in range(tgt["centers"].shape[0]):
                cx, cy, cz = tgt["centers"][i]
                gt_dims    = tgt["dims"][i]                   # (3,)  l, w, h
                gt_theta   = tgt["thetas"][i, 0]              # scalar
                gt_corners = tgt["original_corners"][i]       # (8, 3)

                gx, gy = world_to_grid(cx, cy, xyz_scale, W, H)
                gx_f, gy_f = gx.item(), gy.item()

                # Floor-based cell assignment (offset target ∈ [0, 1))
                ix, iy = int(gx_f), int(gy_f)
                if not (0 <= ix < W and 0 <= iy < H):
                    continue

                obj_count += 1

                # Raw predictions at the object center cell
                p_off   = predictions[b, 1:3, iy, ix]   # (2,) sub-pixel offset
                p_depth = predictions[b,  3,  iy, ix]   # scalar depth
                p_dims  = predictions[b, 4:7, iy, ix]   # (3,) log-dim residuals
                p_yaw   = predictions[b, 7:9, iy, ix]   # (2,) sin, cos (raw)

                # ── XY offset loss ─────────────────────────────────────────
                if cfg.use_center:
                    # floor-based offset: gx - ix ∈ [0, 1)
                    t_off = torch.stack([gx - ix, gy - iy]).to(device)
                    loss_offset = loss_offset + self.smooth_l1(p_off, t_off).sum()

                # ── Depth (Z) loss ─────────────────────────────────────────
                if cfg.use_center:
                    t_depth = cz.to(device)
                    loss_depth = loss_depth + self.smooth_l1(p_depth, t_depth).sum()

                # ── Size loss — ref-normalised log-space ───────────────────
                if cfg.use_size:
                    t_log = torch.log(gt_dims.clamp(min=1e-6) / dims_ref).to(device)
                    loss_size = loss_size + self.smooth_l1(p_dims, t_log).sum()
                    
                # ── Size Regularization (3DETR style) ──────────────────────
                # Penalize boxes that are more than 20% larger than GT
                if cfg.use_size_reg:
                    pred_dims_abs = torch.exp(p_dims.clamp(min=-10.0, max=5.0)) * dims_ref
                    size_ratio = pred_dims_abs / (gt_dims.to(device) + 1e-6)
                    size_penalty = F.relu(size_ratio - 1.2).sum()
                    loss_size_reg = loss_size_reg + size_penalty

                # ── Yaw loss — cosine distance on normalised sin/cos ───────
                if cfg.use_yaw:
                    p_norm = F.normalize(p_yaw, dim=0, eps=1e-6)
                    t_yaw  = torch.stack([
                        torch.sin(gt_theta), torch.cos(gt_theta)
                    ]).to(device)

                    # Cosine distance: 0 when perfect, 2 when flipped 180°
                    cos_sim  = (p_norm * t_yaw).sum()
                    if cfg.yaw_symmetry_pi:
                        loss_yaw = loss_yaw + (1.0 - cos_sim.abs())
                    else:
                        loss_yaw = loss_yaw + (1.0 - cos_sim)

                    # Magnitude penalty: stop model from predicting [0, 0]
                    loss_yaw = loss_yaw + 0.05 * torch.abs((p_yaw ** 2).sum() - 1.0)

                    pred_theta = torch.atan2(p_norm[0], p_norm[1])
                else:
                    pred_theta = torch.tensor(0.0, device=device)

                # ── Reconstruct predicted box (shared for IoU + corner) ────
                pred_center = torch.stack([
                    (ix + p_off[0]) / (W - 1) * 2 * xyz_scale - xyz_scale,
                    (iy + p_off[1]) / (H - 1) * 2 * xyz_scale - xyz_scale,
                    p_depth
                ])
                # exp(p_dims) * dims_ref; clamp prevents log-explosion early
                pred_dims_abs = torch.exp(p_dims.clamp(min=-10.0, max=5.0)) * dims_ref
                pred_corners  = corners_from_params(pred_center, pred_dims_abs,
                                                    pred_theta)

                # Canonical GT corners — reconstructed from GT params so that
                # corner ordering EXACTLY matches pred_corners (both use
                # corners_from_params with the same (l, w, h) + Z-up convention).
                # Raw dataset corners (gt_corners) are kept only for AABB IoU
                # where ordering is irrelevant (we just take min/max over all 8 pts).
                gt_center_dev = torch.stack([cx, cy, cz]).to(device)
                gt_corners_canonical = corners_from_params(
                    gt_center_dev, gt_dims.to(device), gt_theta.to(device)
                )

                # ── AABB-Proxy DIoU (geometric warm-up regulariser) ────────
                if cfg.use_iou:
                    # Raw corners OK here — AABB just needs the 8 world points
                    diou     = aabb_proxy_diou(pred_corners, gt_corners.to(device))
                    loss_iou = loss_iou + iou_ramp_factor * (1.0 - diou)

                # ── Symmetry-aware corner loss (primary geometry signal) ───
                if cfg.use_corner:
                    # Use CANONICAL gt corners so ordering matches prediction
                    loss_corner = loss_corner + ramp * symmetry_aware_corner_loss(
                        self.smooth_l1, pred_corners, gt_corners_canonical
                    )

        # ── Normalise by object count ──────────────────────────────────────────
        n = max(obj_count, 1)
        loss_offset = loss_offset / n
        loss_depth  = loss_depth  / n
        loss_size   = loss_size   / n
        loss_size_reg = loss_size_reg / n
        loss_yaw    = loss_yaw    / n
        loss_iou    = loss_iou    / n
        loss_corner = loss_corner / n

        # ── Weighted sum ───────────────────────────────────────────────────────
        total = (
            cfg.heatmap_weight * loss_hm
            + cfg.offset_weight  * loss_offset
            + cfg.depth_weight   * loss_depth
            + cfg.size_weight    * loss_size
            + cfg.size_reg_weight * loss_size_reg
            + cfg.yaw_weight     * loss_yaw
            + cfg.iou_weight     * loss_iou
            + cfg.corner_weight  * loss_corner
        )

        return {
            "loss":   total,
            "hm":     loss_hm.detach(),
            "center": (loss_offset + loss_depth).detach(),
            "offset": loss_offset.detach(),
            "depth":  loss_depth.detach(),
            "size":   loss_size.detach(),
            "size_reg": loss_size_reg.detach(),
            "yaw":    loss_yaw.detach(),
            "iou":    loss_iou.detach(),
            "corner": loss_corner.detach(),
            "pred_hm": pred_hm.detach(),
        }
