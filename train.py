"""
3D Bounding Box Detection — Training Script.

Architecture:
    Accelerate (multi-GPU / MPS) + MLFlow logging.
    Modular loss (src/losses) and metrics (src/metrics).
    PA-FPN model with configurable scale and depthwise convolutions.

Usage:
    accelerate launch train.py --config configs/train_config.yaml
"""

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__)))

import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from pathlib import Path
from dataclasses import dataclass, field, fields
from typing import Any
from sklearn.model_selection import KFold
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

from src.data.dataset import BoundingBox3DDataset, multi_instance_collate
from src.data.transforms import SceneAugmentations, ModelPreprocessing, AugConfig
from src.models.model import get_model, Center3DDetector
from src.losses import (
    BBox3DLoss,
    LossConfig,
    DETR3DLossFunction,
    DETR3DLossConfig,
)
from src.metrics import BBox3DMetrics, MetricsConfig
from src.metrics.metrics import decode_predictions, corners_from_params, match_iou
from src.utils.visualize import save_bboxes_on_image
from src.extensions.threedetr_ext import (
    ThreeDETRExtDetector,
    ThreeDETRExtModelConfig,
    ThreeDETRExtLossFunction,
    ThreeDETRExtLossConfig,
    ThreeDETRExtMetrics,
    ThreeDETRExtMetricsConfig,
    decode_query_predictions,
)


# ─── Variant → Input Size ─────────────────────────────────────────────────────

VARIANT_INPUT_SIZE = {
    'vit_small': 518, 'vit_base': 518,
    'convnext_tiny': 420, 'convnext_small': 640, 'convnext_base': 640,
}


# ─── Config Dataclasses ───────────────────────────────────────────────────────

@dataclass
class BackboneConfig:
    freeze: bool = False              # Freeze backbone at epoch 0
    freeze_epochs: int = 0           # Unfreeze after N epochs (0 = never unfreeze)

@dataclass
class DataConfig:
    data_dir: str = "dl_challenge"
    xyz_scale: float = 1.5
    dims_ref: float = 0.2
    num_workers: int = 4
    train_split: float = 0.85
    val_split: float = 0.10
    test_split: float = 0.05
    use_kfold: bool = False
    k_folds: int = 5
    fold_index: int = 0

@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 3
    gradient_clip: float = 1.0
    mixed_precision: str = "no"
    log_every_n_steps: int = 10
    save_dir: str = "checkpoints"
    experiment_name: str = "bbox3d_baseline"
    eval_every_n_epochs: int = 5
    loss_backend: str = "center3d_set"  # center3d_dense | center3d_set | threedetr_set


@dataclass
class PointMAEConfig:
    enabled: bool = False
    checkpoint: str = ""
    token_dim: int = 384
    layers: int = 12
    heads: int = 6
    group_size: int = 32


@dataclass
class PointNet2Config:
    enabled: bool = False
    checkpoint: str = ""
    npoints: int = 2048
    pre_sample: int = 8192
    sampling: str = "random"  # random | fps
    radius: float = 0.2
    nsample: int = 64
    feature_dim: int = 256


@dataclass
class ThreeDETRExtConfig:
    model: ThreeDETRExtModelConfig = field(default_factory=ThreeDETRExtModelConfig)
    loss: ThreeDETRExtLossConfig = field(default_factory=ThreeDETRExtLossConfig)
    metrics: ThreeDETRExtMetricsConfig = field(default_factory=ThreeDETRExtMetricsConfig)


@dataclass
class Config:
    model_variant: str = "convnext_small"
    model_scale: str = "base"
    model_depthwise: bool = False
    pretrained: bool = True
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    data: DataConfig = field(default_factory=DataConfig)
    augmentation: AugConfig = field(default_factory=AugConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    detr3d_loss: DETR3DLossConfig = field(default_factory=DETR3DLossConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    pointmae: PointMAEConfig = field(default_factory=PointMAEConfig)
    pointnet2: PointNet2Config = field(default_factory=PointNet2Config)
    threedetr_ext: ThreeDETRExtConfig = field(default_factory=ThreeDETRExtConfig)


def _filter_dataclass_kwargs(dc_cls, raw_dict):
    if raw_dict is None:
        return {}
    allowed = {f.name for f in fields(dc_cls)}
    return {k: v for k, v in raw_dict.items() if k in allowed}


def _backend_name(name: str | None) -> str:
    raw = (name or "center3d_set").strip().lower()
    supported_names = {"center3d_dense", "center3d_set", "threedetr_set"}
    if raw not in supported_names:
        supported = "center3d_dense | center3d_set | threedetr_set"
        raise ValueError(f"Unsupported loss_backend '{name}'. Supported canonical names: {supported}")
    return raw


def load_config(path: str) -> Config:
    """Load and parse YAML config into typed dataclasses."""
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)
    training_cfg = TrainConfig(**_filter_dataclass_kwargs(TrainConfig, raw.get('training', {})))
    if training_cfg.loss_backend is None:
        training_cfg.loss_backend = "center3d_set"
    training_cfg.loss_backend = _backend_name(training_cfg.loss_backend)
    model_scale = raw.get('model_scale', 'base')
    if model_scale == "tiny":
        model_scale = "small"
    dense_loss_raw = raw.get('loss', {})
    detr_loss_raw = raw.get('detr3d_loss', raw.get('loss', {}))
    ext_raw = raw.get('threedetr_ext', {})
    ext_model_raw = ext_raw.get('model', raw.get('threedetr_ext_model', {}))
    ext_loss_raw = ext_raw.get('loss', raw.get('threedetr_ext_loss', {}))
    ext_metrics_raw = ext_raw.get('metrics', raw.get('threedetr_ext_metrics', {}))
    return Config(
        model_variant=raw.get('model_variant', 'convnext_small'),
        model_scale=model_scale,
        model_depthwise=raw.get('model_depthwise', False),
        pretrained=raw.get('pretrained', True),
        backbone=BackboneConfig(**_filter_dataclass_kwargs(BackboneConfig, raw.get('backbone', {}))),
        data=DataConfig(**_filter_dataclass_kwargs(DataConfig, raw.get('data', {}))),
        augmentation=AugConfig(**_filter_dataclass_kwargs(AugConfig, raw.get('augmentation', {}))),
        training=training_cfg,
        loss=LossConfig(**_filter_dataclass_kwargs(LossConfig, dense_loss_raw)),
        detr3d_loss=DETR3DLossConfig(**_filter_dataclass_kwargs(DETR3DLossConfig, detr_loss_raw)),
        metrics=MetricsConfig(**_filter_dataclass_kwargs(MetricsConfig, raw.get('metrics', {}))),
        pointmae=PointMAEConfig(**_filter_dataclass_kwargs(PointMAEConfig, raw.get('pointmae', {}))),
        pointnet2=PointNet2Config(**_filter_dataclass_kwargs(PointNet2Config, raw.get('pointnet2', {}))),
        threedetr_ext=ThreeDETRExtConfig(
            model=ThreeDETRExtModelConfig(**_filter_dataclass_kwargs(ThreeDETRExtModelConfig, ext_model_raw)),
            loss=ThreeDETRExtLossConfig(**_filter_dataclass_kwargs(ThreeDETRExtLossConfig, ext_loss_raw)),
            metrics=ThreeDETRExtMetricsConfig(**_filter_dataclass_kwargs(ThreeDETRExtMetricsConfig, ext_metrics_raw)),
        ),
    )


# ─── Backbone Freezing ────────────────────────────────────────────────────────

def _get_input_conv(model: Center3DDetector):
    """Return backbone input projection conv — keep trainable when backbone is frozen."""
    if model.is_vit:
        return model.backbone.patch_embed.proj
    else:
        return model.backbone.stem_0


def freeze_backbone(model: Center3DDetector, accelerator):
    """Freeze backbone parameters except the input projection conv."""
    input_conv = _get_input_conv(model)
    n_frozen = 0
    for param in model.backbone.parameters():
        param.requires_grad = False
        n_frozen += param.numel()
    # Keep first projection layer trainable for domain adaptation
    for param in input_conv.parameters():
        param.requires_grad = True
    frozen_m = n_frozen // 1_000_000
    accelerator.print(f"  ❄  Backbone frozen ({frozen_m}M params). Input projection stays trainable.")


def unfreeze_backbone(model: Center3DDetector, accelerator):
    """Unfreeze the entire backbone."""
    for param in model.backbone.parameters():
        param.requires_grad = True
    accelerator.print("  🔥 Backbone unfrozen — full fine-tuning active.")


def maybe_unfreeze(model, cfg: Config, epoch: int, accelerator):
    """Unfreeze backbone at the configured epoch threshold."""
    bb = cfg.backbone
    if bb.freeze and bb.freeze_epochs > 0 and epoch == bb.freeze_epochs:
        unwrapped = accelerator.unwrap_model(model)
        if hasattr(unwrapped, "backbone"):
            unfreeze_backbone(unwrapped, accelerator)


# ─── Data Splitting ───────────────────────────────────────────────────────────

def build_dataloaders(cfg: Config, image_size: int):
    """
    Build train/val/test DataLoaders supporting two modes:

    1. Simple split  (use_kfold=False):
         Full dataset → train | val | test  (by configured fractions)

    2. K-Fold cross-validation (use_kfold=True):
         Full dataset → test  (carved out first via test_split)
         Remaining    → K equal folds; fold_index fold = val, rest = train
    """
    full_ds = BoundingBox3DDataset(
        data_dir=cfg.data.data_dir,
        image_size=(image_size, image_size),
    )
    N = len(full_ds)
    d = cfg.data
    t = cfg.training

    loader_kwargs = dict(
        num_workers=d.num_workers,
        collate_fn=multi_instance_collate,
        pin_memory=True,
        persistent_workers=d.num_workers > 0,
        prefetch_factor=None,
    )

    # Always carve out a held-out test set first
    test_n = int(N * d.test_split)
    remain_n = N - test_n
    remain_ds, test_ds = random_split(full_ds, [remain_n, test_n])

    if d.use_kfold:
        indices = list(range(remain_n))
        kf = KFold(n_splits=d.k_folds, shuffle=True, random_state=42)
        splits = list(kf.split(indices))
        train_idx, val_idx = splits[d.fold_index]

        train_ds = Subset(remain_ds, train_idx.tolist())
        val_ds   = Subset(remain_ds, val_idx.tolist())
    else:
        # Proportional split of the remaining data
        total_remain = d.train_split + d.val_split
        train_n = int(remain_n * d.train_split / total_remain)
        val_n   = remain_n - train_n
        train_ds, val_ds = random_split(remain_ds, [train_n, val_n])

    # Remove prefetch_factor if num_workers == 0 (PyTorch disallows it)
    if loader_kwargs["prefetch_factor"] is None:
        loader_kwargs.pop("prefetch_factor", None)

    train_loader = DataLoader(
        train_ds, batch_size=t.batch_size, shuffle=True, drop_last=True, **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds, batch_size=t.batch_size, shuffle=False, **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds, batch_size=t.batch_size, shuffle=False, **loader_kwargs,
    ) if test_n > 0 else None

    return train_loader, val_loader, test_loader


# ─── Model & Optimizer ────────────────────────────────────────────────────────

def build_model(cfg: Config) -> Any:
    """Instantiate the detector from config."""
    if _backend_name(cfg.training.loss_backend) == "threedetr_set":
        return ThreeDETRExtDetector(cfg=cfg.threedetr_ext.model)
    return get_model(
        variant=cfg.model_variant,
        pretrained=cfg.pretrained,
        scale=cfg.model_scale,
        depthwise=cfg.model_depthwise,
        use_pointmae_fusion=cfg.pointmae.enabled,
        pointmae_ckpt=(cfg.pointmae.checkpoint or None),
        pointmae_token_dim=cfg.pointmae.token_dim,
        pointmae_layers=cfg.pointmae.layers,
        pointmae_heads=cfg.pointmae.heads,
        pointmae_group_size=cfg.pointmae.group_size,
        use_pointnet2_fusion=cfg.pointnet2.enabled,
        pointnet2_ckpt=(cfg.pointnet2.checkpoint or None),
        pointnet2_npoints=cfg.pointnet2.npoints,
        pointnet2_pre_sample=cfg.pointnet2.pre_sample,
        pointnet2_sampling=cfg.pointnet2.sampling,
        pointnet2_radius=cfg.pointnet2.radius,
        pointnet2_nsample=cfg.pointnet2.nsample,
        pointnet2_feature_dim=cfg.pointnet2.feature_dim,
        use_depth_supervision=cfg.loss.use_depth_supervision,
    )


def build_optimizer(model, t_cfg: TrainConfig):
    """Create AdamW optimizer and optional LR scheduler."""
    # Only optimise parameters that require gradients (respects freeze state)
    trainable = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(trainable, lr=t_cfg.learning_rate, weight_decay=t_cfg.weight_decay)

    if t_cfg.lr_scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_cfg.epochs - t_cfg.warmup_epochs, eta_min=1e-6,
        )
    elif t_cfg.lr_scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    else:
        scheduler = None

    return optimizer, scheduler


# ─── Train / Validate Epoch ───────────────────────────────────────────────────

def train_one_epoch(
    model, train_loader, loss_fn, augmentor, preprocessor,
    optimizer, accelerator, cfg, t_cfg, epoch, global_step,
):
    """Run one training epoch. Returns (avg_loss, global_step)."""
    model.train()
    epoch_loss = 0.0
    backend = _backend_name(t_cfg.loss_backend)
    if backend == "center3d_set":
        candidate_loss_keys = ["obj", "size", "yaw", "iou", "corner", "size_reg"]
    elif backend == "threedetr_set":
        candidate_loss_keys = ["obj", "center", "size", "yaw", "iou"]
    else:
        candidate_loss_keys = ["hm", "center", "size", "yaw", "iou", "corner", "size_reg", "depth_map"]

    # Linear LR warmup
    if epoch < t_cfg.warmup_epochs:
        warmup_lr = t_cfg.learning_rate * (epoch + 1) / t_cfg.warmup_epochs
        for pg in optimizer.param_groups:
            pg['lr'] = warmup_lr

    for step, (inputs, targets_list) in enumerate(train_loader):
        # Per-sample augmentation on CPU
        aug_inputs, aug_targets = [], []
        for b_i in range(inputs.shape[0]):
            a_in, a_tgt = augmentor(inputs[b_i].cpu(), targets_list[b_i])
            aug_inputs.append(a_in)
            aug_targets.append(a_tgt)
        inputs = torch.stack(aug_inputs)
        inputs, aug_targets = augmentor.apply_batch_mix(inputs, aug_targets)
        inputs = inputs.to(accelerator.device)
        raw_xyz = inputs[:, 3:6].clone() if inputs.shape[1] >= 6 else None
        inputs = preprocessor(inputs)

        with accelerator.accumulate(model):
            predictions = model(inputs)
            pred_tensor = predictions["pred"] if isinstance(predictions, dict) else predictions
            loss_dict = loss_fn(pred_tensor, aug_targets,
                                xyz_scale=cfg.data.xyz_scale,
                                dims_ref=cfg.data.dims_ref,
                                epoch=epoch)
            if cfg.loss.use_depth_supervision and isinstance(predictions, dict) and raw_xyz is not None:
                depth_pred = predictions.get("depth_map", None)
                if depth_pred is not None:
                    z = raw_xyz[:, 2:3]
                    dh, dw = depth_pred.shape[-2:]
                    z_ds = torch.nn.functional.interpolate(z, size=(dh, dw), mode="bilinear", align_corners=False)
                    valid = (z_ds != 0).float()
                    depth_loss = torch.nn.functional.smooth_l1_loss(
                        depth_pred * valid, z_ds, reduction="sum"
                    ) / torch.clamp(valid.sum(), min=1.0)
                    loss_dict["loss"] = loss_dict["loss"] + cfg.loss.depth_supervision_weight * depth_loss
                    loss_dict["depth_map"] = depth_loss.detach()
            accelerator.backward(loss_dict['loss'])
            if t_cfg.gradient_clip > 0:
                accelerator.clip_grad_norm_(model.parameters(), t_cfg.gradient_clip)
            optimizer.step()
            optimizer.zero_grad()

        epoch_loss += loss_dict['loss'].item()
        global_step += 1

        if global_step % t_cfg.log_every_n_steps == 0:
            lr = optimizer.param_groups[0]['lr']
            display_items = []
            for k in candidate_loss_keys:
                if k in loss_dict:
                    display_items.append((k, loss_dict[k]))
                elif k == "obj" and "hm" in loss_dict:
                    display_items.append(("obj", loss_dict["hm"]))
            parts = " ".join(f"{k}:{v:.3f}" for k, v in display_items)
            accelerator.print(
                f"[{epoch+1}/{t_cfg.epochs}] step {step+1}/{len(train_loader)} "
                f"loss={loss_dict['loss'].item():.4f} ({parts}) lr={lr:.2e}"
            )
            log = {"train/loss": loss_dict['loss'].item(), "train/lr": lr}
            for k, v in display_items:
                log[f"train/{k}_loss"] = v.item()
            accelerator.log(log, step=global_step)

    return epoch_loss / max(len(train_loader), 1), global_step


@torch.no_grad()
def validate(model, loader, loss_fn, preprocessor, evaluator, cfg, run_full_eval, 
             epoch=0, exp_dir=None, accelerator=None):
    """Compute validation loss and optionally full metrics."""
    model.eval()
    total_loss = 0.0

    if run_full_eval:
        evaluator.reset()

    for step, (inputs, targets_list) in enumerate(loader):
        # Keep raw inputs for visualization (RGB is channels 0-3)
        raw_rgb = inputs[:, :3].clone()
        raw_xyz = inputs[:, 3:6].clone() if inputs.shape[1] >= 6 else None
        inputs = preprocessor(inputs)
        predictions = model(inputs)
        pred_tensor = predictions["pred"] if isinstance(predictions, dict) else predictions
        loss_dict = loss_fn(pred_tensor, targets_list,
                            xyz_scale=cfg.data.xyz_scale,
                            dims_ref=cfg.data.dims_ref,
                            epoch=epoch)
        if cfg.loss.use_depth_supervision and isinstance(predictions, dict) and raw_xyz is not None:
            depth_pred = predictions.get("depth_map", None)
            if depth_pred is not None:
                z = raw_xyz[:, 2:3]
                dh, dw = depth_pred.shape[-2:]
                z_ds = torch.nn.functional.interpolate(z, size=(dh, dw), mode="bilinear", align_corners=False)
                valid = (z_ds != 0).float()
                depth_loss = torch.nn.functional.smooth_l1_loss(
                    depth_pred * valid, z_ds, reduction="sum"
                ) / torch.clamp(valid.sum(), min=1.0)
                loss_dict["loss"] = loss_dict["loss"] + cfg.loss.depth_supervision_weight * depth_loss
                loss_dict["depth_map"] = depth_loss.detach()
        total_loss += loss_dict['loss'].item()

        if run_full_eval:
            backend = _backend_name(cfg.training.loss_backend)
            metric_cfg = cfg.threedetr_ext.metrics if backend == "threedetr_set" else cfg.metrics
            if backend == "threedetr_set":
                decoded, decoded_debug = decode_query_predictions(
                    predictions,
                    xyz_scale=cfg.data.xyz_scale,
                    dims_ref=cfg.data.dims_ref,
                    cfg=cfg.threedetr_ext.metrics,
                    return_debug=True,
                )
            else:
                decoded, decoded_debug = decode_predictions(
                    pred_tensor,
                    xyz_scale=cfg.data.xyz_scale,
                    dims_ref=cfg.data.dims_ref,
                    cfg=cfg.metrics,
                    return_debug=True,
                )
            # DEBUG: richer diagnostics to explain failure modes
            if len(decoded) > 0 and accelerator is not None and accelerator.is_main_process:
                batch_gt_count = 0
                matched_tp = 0
                det_total = 0
                thr = float(metric_cfg.iou_thresholds[0]) if len(metric_cfg.iou_thresholds) > 0 else 0.25

                for dets, tgt in zip(decoded, targets_list):
                    gt_c = tgt["centers"].cpu().numpy()
                    gt_d = tgt["dims"].cpu().numpy()
                    gt_t = tgt["thetas"].cpu().numpy()
                    gt_corners = [corners_from_params(gt_c[i], gt_d[i], gt_t[i, 0]) for i in range(gt_c.shape[0])]
                    batch_gt_count += gt_c.shape[0]
                    det_total += len(dets)

                    matched_gt = set()
                    for d in sorted(dets, key=lambda x: x["score"], reverse=True):
                        best_iou, best_idx = -1.0, -1
                        for g in range(gt_c.shape[0]):
                            if g in matched_gt:
                                continue
                            if metric_cfg.center_match_radius is not None:
                                dist = float(((d["center"] - gt_c[g]) ** 2).sum() ** 0.5)
                                if dist > float(metric_cfg.center_match_radius):
                                    continue
                            iou = match_iou(d["corners"], gt_corners[g], thr, getattr(metric_cfg, "use_bev_for_025", False))
                            if iou > best_iou:
                                best_iou, best_idx = iou, g
                        if best_iou >= thr and best_idx >= 0:
                            matched_gt.add(best_idx)
                            matched_tp += 1

                if backend == "threedetr_set":
                    topk_total = sum(dbg["num_queries"] for dbg in decoded_debug)
                    thr_total = sum(dbg["num_after_threshold"] for dbg in decoded_debug)
                    nms_total = sum(dbg["num_after_nms"] for dbg in decoded_debug)
                    obj_mean = sum(dbg["obj_mean"] for dbg in decoded_debug) / max(len(decoded_debug), 1)
                    obj_max = max(dbg["obj_max"] for dbg in decoded_debug) if len(decoded_debug) > 0 else 0.0
                    kept_scores = [
                        dbg["kept_score_stats"] for dbg in decoded_debug if dbg["num_after_nms"] > 0
                    ]
                else:
                    topk_total = sum(dbg["num_topk"] for dbg in decoded_debug)
                    thr_total = sum(dbg["num_after_threshold"] for dbg in decoded_debug)
                    nms_total = sum(dbg["num_after_nms"] for dbg in decoded_debug)
                    hm_mean = sum(dbg["heatmap_mean"] for dbg in decoded_debug) / max(len(decoded_debug), 1)
                    hm_max = max(dbg["heatmap_max"] for dbg in decoded_debug) if len(decoded_debug) > 0 else 0.0
                    border_frac = sum(dbg["border_fraction"] for dbg in decoded_debug) / max(len(decoded_debug), 1)
                    kept_scores = [
                        dbg["kept_score_stats"] for dbg in decoded_debug if dbg["num_after_nms"] > 0
                    ]

                if len(kept_scores) > 0:
                    s_max = max(s["max"] for s in kept_scores)
                    s_min = min(s["min"] for s in kept_scores)
                    s_mean = sum(s["mean"] for s in kept_scores) / len(kept_scores)
                    s_p90 = sum(s["p90"] for s in kept_scores) / len(kept_scores)
                else:
                    s_max = s_min = s_mean = s_p90 = 0.0

                prec = matched_tp / max(det_total, 1)
                rec = matched_tp / max(batch_gt_count, 1)

                if backend == "threedetr_set":
                    accelerator.print(
                        "  [Eval Debug] "
                        f"gt={batch_gt_count} queries={topk_total} post_thr={thr_total} post_nms={nms_total} "
                        f"scores(max/min/mean/p90)=({s_max:.4f}/{s_min:.4f}/{s_mean:.4f}/{s_p90:.4f}) "
                        f"obj(max/mean)=({obj_max:.4f}/{obj_mean:.4f}) "
                        f"match@{thr:.2f}(P/R)=({prec:.3f}/{rec:.3f})"
                    )
                else:
                    accelerator.print(
                        "  [Eval Debug] "
                        f"gt={batch_gt_count} topk={topk_total} post_thr={thr_total} post_nms={nms_total} "
                        f"scores(max/min/mean/p90)=({s_max:.4f}/{s_min:.4f}/{s_mean:.4f}/{s_p90:.4f}) "
                        f"hm(max/mean)=({hm_max:.4f}/{hm_mean:.4f}) border_frac={border_frac:.2f} "
                        f"match@{thr:.2f}(P/R)=({prec:.3f}/{rec:.3f})"
                    )
            
            evaluator.update(decoded, targets_list)

        # ── Visualise Samples from First Batch ──
        if step == 0 and run_full_eval and exp_dir and accelerator and accelerator.is_main_process:
            hm_dir = exp_dir / "val_heatmaps"
            num_samples = min(5, inputs.shape[0])
            score_thr = (
                cfg.threedetr_ext.metrics.score_threshold
                if _backend_name(cfg.training.loss_backend) == "threedetr_set"
                else cfg.metrics.score_threshold
            )
            for s_idx in range(num_samples):
                # Show all boxes above very low threshold for visibility
                clean_dets = [d for d in decoded[s_idx] if d["score"] >= score_thr]
                gt_corners = (
                    targets_list[s_idx]["original_corners"].cpu().numpy()
                    if "original_corners" in targets_list[s_idx]
                    else None
                )

                img_path = save_bboxes_on_image(
                    raw_rgb,
                    raw_xyz if raw_xyz is not None else raw_rgb,
                    hm_dir, epoch,
                    batch_idx=s_idx,
                    dets=clean_dets,
                    gt_corners=gt_corners,
                )
                # Log to MLFlow
                try:
                    tracker = accelerator.get_tracker("mlflow", unwrap=True)
                    if tracker:
                        import mlflow
                        mlflow.log_artifact(str(img_path), "heatmaps")
                except:
                    pass

    avg_loss = total_loss / max(len(loader), 1)
    metrics  = evaluator.compute() if run_full_eval else None
    return avg_loss, metrics


def train(config_path: str = "configs/train_config.yaml"):
    cfg   = load_config(config_path)
    t_cfg = cfg.training
    image_size = VARIANT_INPUT_SIZE.get(cfg.model_variant, 224)

    # ── Speed knobs (no config change) ───────────────────────────────────────
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    # ── Setup Experiment Directory ────────────────────────────────────────────
    exp_dir = Path("experiments") / t_cfg.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # We redefine save_dir and log_dir to exist inside the experiment root
    save_dir = exp_dir / t_cfg.save_dir
    log_dir = exp_dir / "logs"

    import shutil
    import dataclasses

    # ── Accelerator ───────────────────────────────────────────────────────────
    accelerator = Accelerator(
        mixed_precision=t_cfg.mixed_precision,
        gradient_accumulation_steps=1,
        project_config=ProjectConfiguration(
            project_dir=str(exp_dir),
            logging_dir=str(log_dir),
        ),
        log_with="mlflow",
    )
    
    if accelerator.is_main_process:
        # Copy config file to experiment folder for record
        shutil.copy(config_path, exp_dir / "train_config.yaml")
        
        # Flatten config for MLFlow logging
        def flatten_dict(d, parent_key='', sep='.'):
            items = []
            for k, v in d.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, dict):
                    items.extend(flatten_dict(v, new_key, sep=sep).items())
                else:
                    items.append((new_key, v))
            return dict(items)
        
        flat_cfg = flatten_dict(dataclasses.asdict(cfg))
        accelerator.init_trackers(t_cfg.experiment_name, config=flat_cfg)
    else:
        # Initialize trackers for non-main processes without config to avoid duplication
        accelerator.init_trackers(t_cfg.experiment_name)

    # ── Build components ──────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = build_dataloaders(cfg, image_size)
    model = build_model(cfg)

    # Apply backbone freeze BEFORE optimizer is created so frozen params
    # are excluded from the parameter groups
    if cfg.backbone.freeze and hasattr(model, "backbone"):
        freeze_backbone(model, accelerator)

    optimizer, scheduler = build_optimizer(model, t_cfg)
    augmentor    = SceneAugmentations(cfg=cfg.augmentation, xyz_scale=cfg.data.xyz_scale)
    backend = _backend_name(t_cfg.loss_backend)
    if backend == "threedetr_set":
        preprocessor = torch.nn.Identity().to(accelerator.device)
    else:
        preprocessor = ModelPreprocessing(cfg.model_variant, cfg.data.xyz_scale).to(accelerator.device)

    if backend == "center3d_set":
        loss_fn = DETR3DLossFunction(cfg=cfg.detr3d_loss)
        evaluator = BBox3DMetrics(cfg=cfg.metrics, xyz_scale=cfg.data.xyz_scale)
    elif backend == "threedetr_set":
        loss_fn = ThreeDETRExtLossFunction(cfg=cfg.threedetr_ext.loss)
        evaluator = ThreeDETRExtMetrics(cfg=cfg.threedetr_ext.metrics, xyz_scale=cfg.data.xyz_scale)
    else:
        loss_fn = BBox3DLoss(cfg=cfg.loss)
        evaluator = BBox3DMetrics(cfg=cfg.metrics, xyz_scale=cfg.data.xyz_scale)

    model, optimizer, train_loader, val_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader,
    )

    # ── Print run summary ─────────────────────────────────────────────────────
    total_p     = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    d = cfg.data
    split_desc = (
        f"K-Fold {d.fold_index+1}/{d.k_folds}" if d.use_kfold
        else f"train={d.train_split:.0%} val={d.val_split:.0%} test={d.test_split:.0%}"
    )

    accelerator.print(f"\n{'='*62}")
    accelerator.print(f"  Experiment  : {t_cfg.experiment_name}")
    if backend == "threedetr_set":
        accelerator.print("  Model       : threedetr_set (3DETR-compatible)")
        accelerator.print(f"  Pretrained  : {cfg.threedetr_ext.model.pretrained_ckpt or 'none'}")
    else:
        accelerator.print(f"  Model       : {cfg.model_variant} | scale={cfg.model_scale} | dw={cfg.model_depthwise}")
    accelerator.print(f"  Input size  : {image_size}×{image_size}")
    accelerator.print(f"  Params      : {total_p:,} total | {trainable_p:,} trainable")
    if hasattr(model, "backbone"):
        accelerator.print(f"  Backbone    : {'frozen for ' + str(cfg.backbone.freeze_epochs) + ' epochs' if cfg.backbone.freeze else 'fully trainable'}")
    else:
        accelerator.print("  Backbone    : n/a (point-cloud transformer path)")
    accelerator.print(f"  Split       : {split_desc}")
    accelerator.print(f"  Training    : {t_cfg.epochs} epochs | bs={t_cfg.batch_size} | {t_cfg.mixed_precision} precision")
    accelerator.print(f"  Loss        : {backend}")
    accelerator.print(f"  PointMAE    : {'enabled' if cfg.pointmae.enabled else 'disabled'}")
    accelerator.print(f"  Devices     : {accelerator.num_processes}")
    accelerator.print(f"{'='*62}\n")

    # ── Epoch loop ────────────────────────────────────────────────────────────
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    global_step   = 0

    # ── Save Example Batch ────────────────────────────────────────────────────
    if accelerator.is_main_process:
        samples_dir = exp_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        try:
            sample_inputs, sample_targets = next(iter(train_loader))
            import torchvision
            # Save the first 3 channels (RGB) for up to 8 images in the batch
            rgb_images = sample_inputs[:8, :3].cpu()
            torchvision.utils.save_image(
                rgb_images, samples_dir / "train_batch_rgb.jpg", 
                normalize=True, nrow=4
            )
            # Save raw targets
            torch.save(sample_targets[:8], samples_dir / "train_batch_targets.pt")
            accelerator.print(f"  Saved batch sample annotations to {samples_dir}")
        except Exception as e:
            accelerator.print(f"  Could not save batch samples: {e}")

    for epoch in range(t_cfg.epochs):
        # Progressive unfreeze check
        maybe_unfreeze(model, cfg, epoch, accelerator)

        # Train
        avg_train, global_step = train_one_epoch(
            model, train_loader, loss_fn, augmentor, preprocessor,
            optimizer, accelerator, cfg, t_cfg, epoch, global_step,
        )
        if scheduler and epoch >= t_cfg.warmup_epochs:
            scheduler.step()

        accelerator.print(f"\n→ Epoch {epoch+1} Train Loss: {avg_train:.4f}")
        accelerator.log({"train/epoch_loss": avg_train}, step=epoch)

        # Validate
        run_eval = (epoch + 1) % t_cfg.eval_every_n_epochs == 0 or epoch == t_cfg.epochs - 1
        avg_val, metrics = validate(
            model, val_loader, loss_fn, preprocessor, evaluator, cfg, 
            run_eval, epoch=epoch+1, exp_dir=exp_dir, accelerator=accelerator
        )
        accelerator.print(f"→ Epoch {epoch+1} Val Loss:   {avg_val:.4f}")
        accelerator.log({"val/epoch_loss": avg_val}, step=epoch)

        if metrics:
            accelerator.print(f"\n{'─'*40}")
            accelerator.print(f"  Eval Metrics @ Epoch {epoch+1}:")
            for k, v in metrics.items():
                accelerator.print(f"    {k:25s}: {v:.4f}")
                accelerator.log({f"val/{k}": v}, step=epoch)
            accelerator.print(f"{'─'*40}\n")

        # Checkpoint
        if accelerator.is_main_process:
            ckpt = {
                'epoch': epoch + 1,
                'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train,
                'val_loss': avg_val,
                'config': {
                    'model_variant': cfg.model_variant,
                    'model_scale': cfg.model_scale,
                    'model_depthwise': cfg.model_depthwise,
                    'xyz_scale': cfg.data.xyz_scale,
                    'image_size': image_size,
                    'loss_backend': t_cfg.loss_backend,
                    'pointmae_enabled': cfg.pointmae.enabled,
                },
            }
            # Save the latest checkpoint (overwrites previous "last.pt")
            torch.save(ckpt, save_dir / "last.pt")
            
            # Save the best checkpoint
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                torch.save(ckpt, save_dir / "best.pt")
                accelerator.print(f"★ New best model (val_loss={avg_val:.4f})")

    # ── Final test evaluation ─────────────────────────────────────────────────
    if test_loader and accelerator.is_main_process:
        accelerator.print("\n── Final Test Evaluation ──")
        test_loader = accelerator.prepare(test_loader)
        avg_test, test_metrics = validate(
            model, test_loader, loss_fn, preprocessor, evaluator, cfg, run_full_eval=True,
        )
        accelerator.print(f"  Test Loss: {avg_test:.4f}")
        if test_metrics:
            for k, v in test_metrics.items():
                accelerator.print(f"    {k:25s}: {v:.4f}")
                accelerator.log({f"test/{k}": v})

    accelerator.end_training()
    accelerator.print("\n✓ Training complete!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    args = parser.parse_args()
    train(args.config)
