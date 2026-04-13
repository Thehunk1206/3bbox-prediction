from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn


class ExportableDetector(nn.Module):
    """
    Deployment wrapper:
    - input: raw tensor (B, 6, H, W)
    - applies preprocessing
    - returns deploy-friendly output signatures
    """

    def __init__(self, model: nn.Module, preprocessor: nn.Module, backend: str):
        super().__init__()
        self.model = model
        self.preprocessor = preprocessor
        self.backend = backend

    def forward(self, x: torch.Tensor):
        x = self.preprocessor(x)
        out = self.model(x)

        if self.backend == "threedetr_set":
            if not isinstance(out, dict):
                raise RuntimeError("Expected dict output for threedetr_set backend.")
            return out["pred_logits"], out["pred_center"], out["pred_size"], out["pred_angle"]

        if isinstance(out, dict):
            if "pred" in out:
                return out["pred"]
            first_key = next(iter(out.keys()))
            return out[first_key]
        return out


def export_torchscript(
    wrapper: nn.Module,
    image_size: int,
    save_path: Path,
    input_channels: int = 6,
    export_device: torch.device | str = "cpu",
) -> None:
    export_device = torch.device(export_device)
    wrapper = wrapper.eval().to(export_device)
    dummy = torch.randn(1, int(input_channels), image_size, image_size, device=export_device)
    with torch.no_grad():
        _ = wrapper(dummy)
        traced = torch.jit.trace(wrapper, dummy, strict=False, check_trace=False)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(save_path))


def export_onnx(
    wrapper: nn.Module,
    image_size: int,
    backend: str,
    save_path: Path,
    dynamic_batch: bool,
    opset: int,
    input_channels: int = 6,
    prefer_dynamo: bool = False,
    fallback_to_dynamo: bool = True,
) -> None:
    try:
        import onnx  # noqa: F401
    except Exception as exc:
        raise RuntimeError("ONNX export requested but 'onnx' package is not installed.") from exc

    wrapper = wrapper.eval().cpu()
    dummy = torch.randn(1, int(input_channels), image_size, image_size, device="cpu")

    input_names = ["input"]
    output_names = ["pred_logits", "pred_center", "pred_size", "pred_angle"] if backend == "threedetr_set" else ["pred"]

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

    save_path.parent.mkdir(parents=True, exist_ok=True)
    attempts: List[bool] = [bool(prefer_dynamo)]
    if fallback_to_dynamo and (True not in attempts):
        attempts.append(True)
    if fallback_to_dynamo and (False not in attempts):
        attempts.append(False)

    errors: List[str] = []
    with torch.no_grad():
        for use_dynamo in attempts:
            try:
                torch.onnx.export(
                    wrapper,
                    dummy,
                    str(save_path),
                    export_params=True,
                    opset_version=opset,
                    do_constant_folding=True,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    dynamo=use_dynamo,
                )
                return
            except Exception as exc:
                errors.append(f"dynamo={use_dynamo}: {exc}")
    raise RuntimeError("ONNX export failed. " + " | ".join(errors))


def export_tensorrt(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    workspace_mb: int,
) -> Dict[str, Any]:
    trtexec = shutil.which("trtexec")
    if trtexec is None:
        return {"ok": False, "reason": "trtexec not found in PATH"}

    precision = precision.lower()
    if precision not in {"fp16", "fp32"}:
        return {"ok": False, "reason": f"Unsupported TRT precision: {precision}"}

    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--explicitBatch",
        f"--memPoolSize=workspace:{int(workspace_mb)}",
    ]
    if precision == "fp16":
        cmd.append("--fp16")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "cmd": cmd,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
    }
