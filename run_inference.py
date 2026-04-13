#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from train import build_dataloaders
from src.inference import (
    backend_name,
    build_preprocessor,
    decode_predictions_for_backend,
    load_config_for_experiment,
    load_native_model_from_experiment,
    prepare_metric_cfg,
    resolve_checkpoint_path,
    to_serializable_det,
)
from src.inference.runners import create_runtime_runner
from src.inference.visualization import save_open3d_render, save_rgb_projection


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference from native model, TorchScript, or ONNX artifact.")
    p.add_argument("--experiment_dir", type=str, required=True)
    p.add_argument("--config_path", type=str, default=None)
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--checkpoint_name", type=str, default="auto", choices=["auto", "best", "last"])

    p.add_argument("--runtime", type=str, default="native", choices=["native", "jit", "onnx"])
    p.add_argument("--artifact_path", type=str, default=None, help="Path to .pt (jit) or .onnx (onnx).")
    p.add_argument("--pointcloud_only", action="store_true", help="Use XYZ-only input (channels 3:6) for inference (threedetr_set only).")

    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--num_samples", type=int, default=8)

    p.add_argument("--score_threshold", type=float, default=None)
    p.add_argument("--nms_iou_threshold", type=float, default=None)
    p.add_argument("--max_detections", type=int, default=None)

    p.add_argument("--out_dir", type=str, default="inference_outputs")
    p.add_argument("--save_gt", action="store_true")
    p.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda")
    p.add_argument("--open3d_width", type=int, default=1280)
    p.add_argument("--open3d_height", type=int, default=960)
    return p.parse_args()


def _select_loader(cfg, image_size: int, split: str):
    loader_train, loader_val, loader_test = build_dataloaders(cfg, image_size)
    mode = split.lower()
    if mode == "train":
        return loader_train
    if mode == "val":
        return loader_val
    if mode == "test":
        if loader_test is None:
            raise RuntimeError("Requested split=test but config produced no test loader.")
        return loader_test
    raise ValueError(f"Unsupported split: {split}")


def main() -> None:
    args = parse_args()

    experiment_dir = Path(args.experiment_dir).resolve()
    cfg, cfg_path, backend, image_size = load_config_for_experiment(
        experiment_dir=experiment_dir,
        config_path=Path(args.config_path).resolve() if args.config_path else None,
    )
    backend = backend_name(backend)
    if args.pointcloud_only and backend != "threedetr_set":
        raise ValueError("--pointcloud_only is currently supported only for threedetr_set backend.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    requested_device = str(device)

    metric_cfg = prepare_metric_cfg(
        cfg=cfg,
        backend=backend,
        score_threshold=args.score_threshold,
        nms_iou_threshold=args.nms_iou_threshold,
        max_detections=args.max_detections,
    )
    loader = _select_loader(cfg, image_size=image_size, split=args.split)

    artifact_path = Path(args.artifact_path).resolve() if args.artifact_path else None
    checkpoint_path = None
    if args.runtime == "native":
        model, checkpoint_path = load_native_model_from_experiment(
            cfg=cfg,
            experiment_dir=experiment_dir,
            device=device,
            checkpoint_path=Path(args.checkpoint_path).resolve() if args.checkpoint_path else None,
            checkpoint_name=args.checkpoint_name,
        )
        preprocessor = build_preprocessor(cfg, backend, device=device)
        runner = create_runtime_runner(
            runtime="native",
            device=device,
            backend=backend,
            model=model,
            preprocessor=preprocessor,
        )
    else:
        if artifact_path is None:
            raise ValueError("--artifact_path is required for runtime=jit or runtime=onnx")
        if not artifact_path.exists():
            raise FileNotFoundError(f"Artifact not found: {artifact_path}")
        runner = create_runtime_runner(
            runtime=args.runtime,
            device=device,
            backend=backend,
            artifact_path=artifact_path,
        )
        if args.checkpoint_path:
            checkpoint_path = Path(args.checkpoint_path).resolve()
        elif args.runtime == "onnx":
            checkpoint_path = resolve_checkpoint_path(experiment_dir, checkpoint_name=args.checkpoint_name)

    out_dir = Path(args.out_dir).resolve()
    vis_rgb_dir = out_dir / "visualizations" / "rgb"
    vis_pc_dir = out_dir / "visualizations" / "open3d"
    pred_json_path = out_dir / "predictions.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    sample_counter = 0

    with torch.no_grad():
        for inputs, targets_list in loader:
            full_inputs = inputs.clone()
            model_inputs_raw = full_inputs[:, 3:6] if args.pointcloud_only else full_inputs
            if args.runtime == "native":
                predictions = runner.predict(model_inputs_raw)
                decoded = decode_predictions_for_backend(backend, predictions, cfg, metric_cfg)
            else:
                # Exported artifacts are generated with batch=1 dummy input by default.
                # Run per-sample for stable behavior across TorchScript/ONNX runtimes.
                decoded = []
                for bi in range(model_inputs_raw.shape[0]):
                    single_pred = runner.predict(model_inputs_raw[bi : bi + 1])
                    single_decoded = decode_predictions_for_backend(backend, single_pred, cfg, metric_cfg)
                    decoded.append(single_decoded[0] if len(single_decoded) > 0 else [])

            bsz = full_inputs.shape[0]
            for bi in range(bsz):
                if sample_counter >= args.num_samples:
                    break

                rgb = full_inputs[bi, :3]
                xyz = full_inputs[bi, 3:6]
                dets = decoded[bi]
                pred_corners = [np.asarray(d["corners"]) for d in dets]

                gt_corners = None
                if args.save_gt and "original_corners" in targets_list[bi]:
                    gt_corners = targets_list[bi]["original_corners"].cpu().numpy()

                sample_id = f"sample_{sample_counter:05d}"
                rgb_path = vis_rgb_dir / f"{sample_id}.png"
                pc_path = vis_pc_dir / f"{sample_id}.png"

                save_rgb_projection(
                    rgb_chw=rgb,
                    xyz_chw=xyz,
                    pred_corners=pred_corners,
                    save_path=rgb_path,
                    gt_corners=gt_corners,
                )
                save_open3d_render(
                    xyz_chw=xyz,
                    rgb_chw=rgb,
                    pred_corners=pred_corners,
                    save_path=pc_path,
                    gt_corners=gt_corners,
                    width=args.open3d_width,
                    height=args.open3d_height,
                )

                records.append(
                    {
                        "sample_id": sample_id,
                        "rgb_path": str(rgb_path),
                        "open3d_path": str(pc_path),
                        "num_predictions": len(dets),
                        "predictions": [to_serializable_det(d) for d in dets],
                        "num_gt": int(gt_corners.shape[0]) if gt_corners is not None else None,
                    }
                )
                sample_counter += 1

            if sample_counter >= args.num_samples:
                break

    runtime_info = runner.get_runtime_info() if hasattr(runner, "get_runtime_info") else {}
    execution_device = runtime_info.get("device")
    if execution_device is None and "session_providers" in runtime_info:
        providers = runtime_info.get("session_providers", [])
        execution_device = "cuda" if any(p == "CUDAExecutionProvider" for p in providers) else "cpu"
    if execution_device is None:
        execution_device = requested_device

    metadata: Dict[str, Any] = {
        "experiment_dir": str(experiment_dir),
        "config_path": str(cfg_path),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "runtime": args.runtime,
        "pointcloud_only": bool(args.pointcloud_only),
        "artifact_path": str(artifact_path) if artifact_path is not None else None,
        "backend": backend,
        "device_requested": requested_device,
        "execution_device": execution_device,
        "image_size": int(image_size),
        "xyz_scale": float(cfg.data.xyz_scale),
        "dims_ref": float(cfg.data.dims_ref),
        "split": args.split.lower(),
        "num_samples": int(sample_counter),
        "metrics_decode_cfg": dataclasses.asdict(metric_cfg),
    }
    if runtime_info:
        metadata["runtime_info"] = runtime_info
    payload = {"metadata": metadata, "results": records}
    pred_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Inference Complete ===")
    print(f"Runtime: {args.runtime}")
    print(f"Predictions JSON: {pred_json_path}")
    print(f"Processed samples: {sample_counter}")


if __name__ == "__main__":
    main()
