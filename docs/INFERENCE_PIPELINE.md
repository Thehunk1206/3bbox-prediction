# Modular Inference and Export

Use these two dedicated entry points:

- `export_model.py`: model artifact export only
- `run_inference.py`: inference + decode + visualization only

This keeps responsibilities separated and easier to debug.

## File Layout

- `export_model.py`
- `run_inference.py`
- `src/inference/common.py`
- `src/inference/export_utils.py`
- `src/inference/runners.py`
- `src/inference/visualization.py`

## 1) Export Artifacts

Use `export_model.py` to export TorchScript, ONNX, and optionally TensorRT.

```bash
.venv/bin/python export_model.py \
  --experiment_dir experiments/vit_small_pointnet2_detr3d_yaw_tuned \
  --checkpoint_name auto \
  --out_dir inference_outputs/modular_export_test \
  --export_jit \
  --jit_export_device cpu \
  --export_onnx \
  --onnx_prefer_dynamo
```

Optional TRT:

```bash
.venv/bin/python export_model.py \
  --experiment_dir experiments/vit_small_pointnet2_detr3d_yaw_tuned \
  --out_dir inference_outputs/modular_export_trt \
  --export_onnx \
  --export_trt \
  --trt_precision fp16
```

### Export Output

```text
<out_dir>/
  export_report.json
  exports/
    <experiment>_inference_jit.pt
    <experiment>_inference.onnx
    <experiment>_inference.onnx.data
    <experiment>_<precision>.engine   # only when TRT succeeds
```

## 2) Run Inference

Use `run_inference.py` and choose runtime mode:

- `native`: load config + checkpoint and run PyTorch model directly
- `jit`: run exported TorchScript `.pt`
- `onnx`: run exported ONNX with `onnxruntime`

Pointcloud-only mode (XYZ-only 3ch) is available for `threedetr_set` via:

```bash
--pointcloud_only
```

### Native Runtime

```bash
.venv/bin/python run_inference.py \
  --experiment_dir experiments/vit_small_pointnet2_detr3d_yaw_tuned \
  --runtime native \
  --split val \
  --num_samples 8 \
  --save_gt \
  --out_dir inference_outputs/modular_infer_native
```

### JIT Runtime

```bash
.venv/bin/python run_inference.py \
  --experiment_dir experiments/vit_small_pointnet2_detr3d_yaw_tuned \
  --runtime jit \
  --artifact_path inference_outputs/modular_export_test/exports/vit_small_pointnet2_detr3d_yaw_tuned_inference_jit.pt \
  --split val \
  --num_samples 8 \
  --save_gt \
  --out_dir inference_outputs/modular_infer_jit
```

For JIT on GPU, export JIT with CUDA first:

```bash
.venv/bin/python export_model.py \
  --experiment_dir experiments/vit_small_pointnet2_detr3d_yaw_tuned \
  --out_dir inference_outputs/jit_cuda_export \
  --export_jit \
  --jit_export_device cuda
```

### ONNX Runtime

```bash
.venv/bin/python run_inference.py \
  --experiment_dir experiments/vit_small_pointnet2_detr3d_yaw_tuned \
  --runtime onnx \
  --artifact_path inference_outputs/modular_export_test/exports/vit_small_pointnet2_detr3d_yaw_tuned_inference.onnx \
  --split val \
  --num_samples 8 \
  --save_gt \
  --out_dir inference_outputs/modular_infer_onnx
```

### Pointcloud-Only (`threedetr_set`) Example

Export:

```bash
.venv/bin/python export_model.py \
  --experiment_dir experiments/threedetr_ext \
  --checkpoint_name auto \
  --pointcloud_only \
  --out_dir inference_outputs/threedetr_ext_pc_only_export \
  --export_jit \
  --export_onnx \
  --onnx_prefer_dynamo
```

Inference (native):

```bash
.venv/bin/python run_inference.py \
  --experiment_dir experiments/threedetr_ext \
  --runtime native \
  --pointcloud_only \
  --device cuda \
  --split val \
  --num_samples 8 \
  --save_gt \
  --out_dir inference_outputs/threedetr_ext_pc_only_infer_native
```

## Inference Output

```text
<out_dir>/
  predictions.json
  visualizations/
    rgb/
      sample_00000.png
      ...
    open3d/
      sample_00000.png
      ...
```

- RGB visualization: projected 3D boxes (GT=green, pred=red)
- Open3D visualization: point cloud + 3D wireframe boxes

## Runtime Notes

- `jit` and `onnx` modes run per-sample internally for stability because exported artifacts are generated with batch-1 dummy input by default.
- JIT artifacts can be device-specific:
  - CPU-exported JIT may fallback to CPU if CUDA is requested.
  - For true JIT GPU execution, export with `--jit_export_device cuda`.
- ONNX mode requires `onnxruntime` (CPU) or `onnxruntime-gpu` (CUDA execution provider).

Install ONNX runtime if needed:

```bash
.venv/bin/pip install onnxruntime
# For GPU provider:
.venv/bin/pip install --upgrade onnxruntime-gpu
```

## Export-Safe Mode

By default, export-safe mode is enabled during export. It temporarily uses deterministic sampling in point branches (PointMAE/PointNet2) to improve ONNX conversion stability.

Disable only if you explicitly need original sampling behavior in exported graph:

```bash
--no_export_safe_mode
```

## Troubleshooting

- Checkpoint mismatch or corrupted best checkpoint:
  - use `--checkpoint_name last`
- ONNX export failure:
  - keep export-safe mode enabled (default)
  - try `--onnx_prefer_dynamo`
- TRT export failure due system libs:
  - verify TensorRT + CUDA shared libraries (for example `libcublas.so.12`) are available
  - check `export_report.json` for full stderr

## Verified E2E (Current Repo)

Validated end-to-end on experiment:

- `vit_small_pointnet2_detr3d_yaw_tuned`

Validated paths:
- export: JIT + ONNX
- inference runtime: `native`, `jit`, `onnx`
- saved outputs: JSON + RGB + Open3D images
