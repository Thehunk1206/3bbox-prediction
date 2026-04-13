from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .common import backend_name


class NativeRunner:
    def __init__(self, model: nn.Module, preprocessor: nn.Module, device: torch.device):
        self.model = model.eval().to(device)
        self.preprocessor = preprocessor.eval().to(device)
        self.device = device

    @torch.no_grad()
    def predict(self, raw_inputs: torch.Tensor) -> Any:
        model_inputs = self.preprocessor(raw_inputs.to(self.device))
        return self.model(model_inputs)

    def get_runtime_info(self) -> Dict[str, Any]:
        return {
            "runtime": "native",
            "device": str(self.device),
        }


class JITRunner:
    def __init__(self, jit_path: Path, device: torch.device):
        self.jit_path = jit_path
        self.requested_device = torch.device(device)
        self.device = torch.device(device)
        self.model = torch.jit.load(str(jit_path), map_location=self.device).eval()
        self._fell_back_to_cpu = False

    @torch.no_grad()
    def predict(self, raw_inputs: torch.Tensor) -> Any:
        try:
            return self.model(raw_inputs.to(self.device))
        except RuntimeError as exc:
            # Some traced artifacts are device-specific due indexed constants captured at trace time.
            can_fallback = self.device.type == "cuda" and not self._fell_back_to_cpu
            msg = str(exc).lower()
            device_mismatch = ("same device" in msg) or ("cuda" in msg and "cpu" in msg)
            if can_fallback and device_mismatch:
                print("[warn] JIT artifact appears CPU-traced; falling back to CPU execution.")
                self.device = torch.device("cpu")
                self.model = torch.jit.load(str(self.jit_path), map_location=self.device).eval()
                self._fell_back_to_cpu = True
                return self.model(raw_inputs.to(self.device))
            raise

    def get_runtime_info(self) -> Dict[str, Any]:
        return {
            "runtime": "jit",
            "device": str(self.device),
            "requested_device": str(self.requested_device),
            "fell_back_to_cpu": bool(self._fell_back_to_cpu),
        }


class ONNXRunner:
    def __init__(self, onnx_path: Path, backend: str, device: torch.device):
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise RuntimeError("ONNX runtime requested but 'onnxruntime' is not installed.") from exc

        self.requested_device = str(device)
        self.available_providers = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if device.type == "cuda":
            if "CUDAExecutionProvider" in self.available_providers:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                print("[warn] CUDAExecutionProvider unavailable in onnxruntime; falling back to CPUExecutionProvider.")

        self.backend = backend_name(backend)
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.session_providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

    @torch.no_grad()
    def predict(self, raw_inputs: torch.Tensor) -> Any:
        arr = raw_inputs.detach().cpu().numpy().astype(np.float32)
        outputs = self.session.run(self.output_names, {self.input_name: arr})

        if self.backend == "threedetr_set":
            if len(outputs) < 4:
                raise RuntimeError("ONNX threedetr_set model returned insufficient outputs.")
            return {
                "pred_logits": torch.from_numpy(outputs[0]),
                "pred_center": torch.from_numpy(outputs[1]),
                "pred_size": torch.from_numpy(outputs[2]),
                "pred_angle": torch.from_numpy(outputs[3]),
            }

        if len(outputs) == 0:
            raise RuntimeError("ONNX model returned no outputs.")
        return torch.from_numpy(outputs[0])

    def get_runtime_info(self) -> Dict[str, Any]:
        return {
            "runtime": "onnx",
            "requested_device": self.requested_device,
            "available_providers": self.available_providers,
            "session_providers": self.session_providers,
        }


def create_runtime_runner(
    runtime: str,
    device: torch.device,
    backend: str,
    *,
    model: Optional[nn.Module] = None,
    preprocessor: Optional[nn.Module] = None,
    artifact_path: Optional[Path] = None,
):
    mode = runtime.lower()
    if mode == "native":
        if model is None or preprocessor is None:
            raise ValueError("Native runner requires model and preprocessor.")
        return NativeRunner(model=model, preprocessor=preprocessor, device=device)
    if mode == "jit":
        if artifact_path is None:
            raise ValueError("JIT runner requires --artifact_path.")
        return JITRunner(jit_path=artifact_path, device=device)
    if mode == "onnx":
        if artifact_path is None:
            raise ValueError("ONNX runner requires --artifact_path.")
        return ONNXRunner(onnx_path=artifact_path, backend=backend, device=device)
    raise ValueError(f"Unsupported runtime: {runtime}")
