#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from src.inference import (
    ExportableDetector,
    backend_name,
    build_preprocessor,
    export_onnx,
    export_tensorrt,
    export_torchscript,
    load_config_for_experiment,
    load_native_model_from_experiment,
    temporary_export_safe_mode,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export model artifacts (TorchScript/ONNX/TensorRT)")
    p.add_argument("--experiment_dir", type=str, required=True)
    p.add_argument("--config_path", type=str, default=None)
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--checkpoint_name", type=str, default="auto", choices=["auto", "best", "last"])

    p.add_argument("--out_dir", type=str, default="inference_outputs/exports")
    p.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda")
    p.add_argument("--pointcloud_only", action="store_true", help="Use XYZ-only 3-channel export input (threedetr_set only).")

    p.add_argument("--export_jit", action="store_true")
    p.add_argument("--jit_export_device", type=str, default="cpu", choices=["auto", "cpu", "cuda"])
    p.add_argument("--export_onnx", action="store_true")
    p.add_argument("--onnx_opset", type=int, default=18)
    p.add_argument("--dynamic_onnx_batch", action="store_true")
    p.add_argument("--onnx_prefer_dynamo", action="store_true")

    p.add_argument("--export_trt", action="store_true")
    p.add_argument("--trt_precision", type=str, default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--trt_workspace_mb", type=int, default=4096)

    p.add_argument("--no_export_safe_mode", dest="export_safe_mode", action="store_false")
    p.set_defaults(export_safe_mode=True)
    p.add_argument("--fail_on_export", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.export_jit and not args.export_onnx and not args.export_trt:
        raise ValueError("Nothing to export. Enable one of: --export_jit, --export_onnx, --export_trt")
    if args.export_trt and not args.export_onnx:
        raise ValueError("--export_trt requires --export_onnx")

    experiment_dir = Path(args.experiment_dir).resolve()
    cfg, cfg_path, backend, image_size = load_config_for_experiment(
        experiment_dir=experiment_dir,
        config_path=Path(args.config_path).resolve() if args.config_path else None,
    )
    backend = backend_name(backend)
    if args.pointcloud_only and backend != "threedetr_set":
        raise ValueError("--pointcloud_only is currently supported only for threedetr_set backend.")
    input_channels = 3 if args.pointcloud_only else 6

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    if args.jit_export_device == "auto":
        jit_export_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        jit_export_device = torch.device(args.jit_export_device)
    model, ckpt_path = load_native_model_from_experiment(
        cfg=cfg,
        experiment_dir=experiment_dir,
        device=device,
        checkpoint_path=Path(args.checkpoint_path).resolve() if args.checkpoint_path else None,
        checkpoint_name=args.checkpoint_name,
    )
    preprocessor = build_preprocessor(cfg, backend, device=device)
    wrapper = ExportableDetector(model=model, preprocessor=preprocessor, backend=backend)

    out_dir = Path(args.out_dir).resolve()
    exports_dir = out_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "experiment_dir": str(experiment_dir),
        "config_path": str(cfg_path),
        "checkpoint_path": str(ckpt_path),
        "backend": backend,
        "input_channels": int(input_channels),
        "device": str(device),
        "jit_export_device": str(jit_export_device),
        "image_size": int(image_size),
        "export_safe_mode": bool(args.export_safe_mode),
    }

    onnx_path = None
    with temporary_export_safe_mode(model, enabled=args.export_safe_mode):
        if args.export_jit:
            jit_path = exports_dir / f"{experiment_dir.name}_inference_jit.pt"
            try:
                # JIT artifact can be device-specific for some traced control-flow/index paths.
                export_torchscript(
                    wrapper=wrapper,
                    image_size=image_size,
                    save_path=jit_path,
                    input_channels=input_channels,
                    export_device=jit_export_device,
                )
                report["jit"] = str(jit_path)
            except Exception as exc:
                report["jit_error"] = str(exc)
                if args.fail_on_export:
                    raise

        if args.export_onnx:
            onnx_path = exports_dir / f"{experiment_dir.name}_inference.onnx"
            try:
                export_onnx(
                    wrapper=wrapper,
                    image_size=image_size,
                    backend=backend,
                    save_path=onnx_path,
                    dynamic_batch=args.dynamic_onnx_batch,
                    opset=args.onnx_opset,
                    input_channels=input_channels,
                    prefer_dynamo=args.onnx_prefer_dynamo,
                    fallback_to_dynamo=True,
                )
                report["onnx"] = str(onnx_path)
            except Exception as exc:
                onnx_path = None
                report["onnx_error"] = str(exc)
                if args.fail_on_export:
                    raise

    if args.export_trt:
        if onnx_path is None:
            raise RuntimeError("TensorRT export requested but ONNX export did not complete successfully.")
        engine_path = exports_dir / f"{experiment_dir.name}_{args.trt_precision}.engine"
        trt_result = export_tensorrt(
            onnx_path=onnx_path,
            engine_path=engine_path,
            precision=args.trt_precision,
            workspace_mb=args.trt_workspace_mb,
        )
        if trt_result.get("ok"):
            trt_result["engine_path"] = str(engine_path)
        report["tensorrt"] = trt_result

    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Export Complete ===")
    print(f"Report: {report_path}")
    for key in ["jit", "onnx", "tensorrt", "jit_error", "onnx_error"]:
        if key in report:
            print(f"{key}: {report[key]}")


if __name__ == "__main__":
    main()
