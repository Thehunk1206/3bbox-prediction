from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from train import VARIANT_INPUT_SIZE, build_model, load_config
from src.data.transforms import ModelPreprocessing
from src.extensions.threedetr_ext import decode_query_predictions
from src.metrics.metrics import decode_predictions


def backend_name(name: Optional[str]) -> str:
    raw = (name or "center3d_set").strip().lower()
    supported_names = {"center3d_dense", "center3d_set", "threedetr_set"}
    if raw not in supported_names:
        supported = "center3d_dense | center3d_set | threedetr_set"
        raise ValueError(f"Unsupported backend '{name}'. Supported canonical names: {supported}")
    return raw


def to_serializable_det(det: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "score": float(det["score"]),
        "center": np.asarray(det["center"]).astype(float).tolist(),
        "dims": np.asarray(det["dims"]).astype(float).tolist(),
        "theta": float(det["theta"]),
        "corners": np.asarray(det["corners"]).astype(float).tolist(),
    }


def resolve_config_path(experiment_dir: Path, config_path: Optional[Path] = None) -> Path:
    final = config_path if config_path is not None else experiment_dir / "train_config.yaml"
    if not final.exists():
        raise FileNotFoundError(f"Config not found: {final}")
    return final


def resolve_checkpoint_path(
    experiment_dir: Path,
    checkpoint_path: Optional[Path] = None,
    checkpoint_name: str = "auto",
) -> Path:
    if checkpoint_path is not None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        return checkpoint_path

    ckpt_dir = experiment_dir / "checkpoints"
    if checkpoint_name == "best":
        final = ckpt_dir / "best.pt"
    elif checkpoint_name == "last":
        final = ckpt_dir / "last.pt"
    elif checkpoint_name == "auto":
        best = ckpt_dir / "best.pt"
        final = best if best.exists() else (ckpt_dir / "last.pt")
    else:
        raise ValueError(f"Unsupported checkpoint_name: {checkpoint_name}")

    if not final.exists():
        raise FileNotFoundError(f"Checkpoint not found: {final}")
    return final


def load_config_for_experiment(experiment_dir: Path, config_path: Optional[Path] = None):
    cfg_path = resolve_config_path(experiment_dir, config_path)
    cfg = load_config(str(cfg_path))
    image_size = VARIANT_INPUT_SIZE.get(cfg.model_variant, 224)
    backend = backend_name(cfg.training.loss_backend)
    return cfg, cfg_path, backend, image_size


def load_native_model_from_experiment(
    cfg,
    experiment_dir: Path,
    device: torch.device,
    checkpoint_path: Optional[Path] = None,
    checkpoint_name: str = "auto",
) -> Tuple[nn.Module, Path]:
    ckpt_path = resolve_checkpoint_path(experiment_dir, checkpoint_path, checkpoint_name)
    model = build_model(cfg)

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    except Exception as exc:
        can_fallback = checkpoint_path is None and checkpoint_name == "auto"
        fallback_path = experiment_dir / "checkpoints" / "last.pt"
        if can_fallback and fallback_path.exists() and fallback_path != ckpt_path:
            print(
                f"[warn] Failed loading checkpoint '{ckpt_path}': {exc}\n"
                f"[warn] Falling back to '{fallback_path}'."
            )
            ckpt_path = fallback_path
            ckpt = torch.load(ckpt_path, map_location="cpu")
        else:
            raise

    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model, ckpt_path


def build_preprocessor(cfg, backend: str, device: torch.device) -> nn.Module:
    if backend == "threedetr_set":
        return nn.Identity().to(device)
    return ModelPreprocessing(cfg.model_variant, cfg.data.xyz_scale).to(device)


def override_metric_cfg(metric_cfg, score_threshold, nms_iou_threshold, max_detections):
    cfg = copy.deepcopy(metric_cfg)
    if score_threshold is not None:
        cfg.score_threshold = float(score_threshold)
    if nms_iou_threshold is not None:
        cfg.nms_iou_threshold = float(nms_iou_threshold)
    if max_detections is not None:
        cfg.max_detections = int(max_detections)
    return cfg


def prepare_metric_cfg(cfg, backend: str, score_threshold, nms_iou_threshold, max_detections):
    base = cfg.threedetr_ext.metrics if backend == "threedetr_set" else cfg.metrics
    return override_metric_cfg(base, score_threshold, nms_iou_threshold, max_detections)


def _threedetr_predictions_to_dict(predictions: Any) -> Dict[str, torch.Tensor]:
    if isinstance(predictions, dict):
        return predictions
    if isinstance(predictions, (tuple, list)) and len(predictions) >= 4:
        return {
            "pred_logits": predictions[0],
            "pred_center": predictions[1],
            "pred_size": predictions[2],
            "pred_angle": predictions[3],
        }
    raise RuntimeError("Invalid threedetr_set prediction format.")


def decode_predictions_for_backend(backend: str, predictions: Any, cfg, metric_cfg) -> List[List[dict]]:
    if backend == "threedetr_set":
        pred_dict = _threedetr_predictions_to_dict(predictions)
        return decode_query_predictions(
            pred_dict,
            xyz_scale=cfg.data.xyz_scale,
            dims_ref=cfg.data.dims_ref,
            cfg=metric_cfg,
            return_debug=False,
        )

    pred_tensor = predictions["pred"] if isinstance(predictions, dict) else predictions
    return decode_predictions(
        pred_tensor,
        xyz_scale=cfg.data.xyz_scale,
        dims_ref=cfg.data.dims_ref,
        cfg=metric_cfg,
        return_debug=False,
    )


def _record_attr_change(changes: List[tuple], target: Any, name: str, value: Any) -> None:
    had_attr = hasattr(target, name)
    old_value = getattr(target, name) if had_attr else None
    setattr(target, name, value)
    changes.append((target, name, had_attr, old_value))


def _restore_attr_changes(changes: List[tuple]) -> None:
    for target, name, had_attr, old_value in reversed(changes):
        if had_attr:
            setattr(target, name, old_value)
        else:
            delattr(target, name)


def _enable_export_safe_mode(model: nn.Module) -> List[tuple]:
    changes: List[tuple] = []

    if hasattr(model, "point_encoder") and hasattr(model.point_encoder, "sampling"):
        _record_attr_change(changes, model.point_encoder, "sampling", "grid")
    if hasattr(model, "point_encoder") and hasattr(model.point_encoder, "export_safe"):
        _record_attr_change(changes, model.point_encoder, "export_safe", True)
    if hasattr(model, "cfg") and hasattr(model.cfg, "input_sampling"):
        _record_attr_change(changes, model.cfg, "input_sampling", "grid")
    if hasattr(model, "deterministic_query_sampling"):
        _record_attr_change(changes, model, "deterministic_query_sampling", True)

    for module in model.modules():
        if module.__class__.__name__ == "PointnetSAModuleVotes":
            _record_attr_change(changes, module, "deterministic_sampling", True)

    return changes


@contextmanager
def temporary_export_safe_mode(model: nn.Module, enabled: bool):
    changes: List[tuple] = []
    if enabled:
        changes = _enable_export_safe_mode(model)
    try:
        yield
    finally:
        _restore_attr_changes(changes)
