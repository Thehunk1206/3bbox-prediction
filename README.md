# 3D Bounding Box Detection Report

## Overview

This repository is my implementation for 3D bounding box detection from aligned `RGB` images and organized `XYZ` point clouds. I approached the assignment as a multimodal 3D perception problem rather than a standard 2D detection task, because the dataset already provides scene geometry in a structured form. In my view, ignoring that geometric signal would make the solution unnecessarily weaker and less stable for estimating object center, scale, and orientation.

The main objective of this work was to build a training and inference pipeline that can:

- learn object semantics from RGB
- predict compact 3D box parameters and decode them into interpretable boxes
- keep inference/export modular for clean deployment

## Environment Setup

I keep setup explicit so training, export, and runtime inference are reproducible across machines.

### 1) Create Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2) ONNX Runtime CPU vs GPU

`requirements.txt` installs `onnxruntime` (CPU).  
If I want ONNX Runtime GPU execution, I switch to:

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

For TensorRT export/runtime, NVIDIA TensorRT system dependencies must also be installed separately.

### 3) Verify Key Modules

```bash
python - <<'PY'
import torch, timm, open3d, onnx, onnxruntime, mlflow, accelerate, yaml, sklearn, PIL, plotly
print("torch:", torch.__version__)
print("onnxruntime providers:", onnxruntime.get_available_providers())
PY
```

### 4) Prepare Accelerate

```bash
accelerate config default --mixed_precision bf16
```

This setup is sufficient for:

- training (`train.py`)
- model export (`export_model.py`)
- inference on native / TorchScript / ONNX runtime (`run_inference.py`)


## Data Preprocessing and Augmentation

The dataset loader in [`src/data/dataset.py`](/disk2/3D/src/data/dataset.py) reads:

- `rgb.jpg`
- `pc.npy`
- `mask.npy`
- `bbox3d.npy`

I keep RGB and XYZ aligned through the full pipeline, then build a single `6-channel` input tensor (`RGB + XYZ`).

Preprocessing is implemented in [`src/data/transforms.py`](/disk2/3D/src/data/transforms.py):

- point-cloud centering per scene before resize (stability for 3D coordinates)
- RGB normalization using the selected backbone stats
- XYZ scaling with `xyz_scale` for numerically stable training

Augmentation is channel-aware (same file), so geometry is not corrupted by image-only transforms:

- shared geometric rotation with consistent target update
- RGB-only photometric transforms (`blur`, `color jitter`)
- XYZ-only geometric transforms (`point dropout`, `coord jitter`)
- optional batch-level mixing (`CutMix3D`, `MixUp3D`)

This is important because the task is multimodal. Treating XYZ like plain image channels would introduce physically inconsistent supervision.

### Augmentation Visuals

| View | Plot |
|---|---|
| 2D RGB+XYZ augmentation projection | ![Augmentation 2D](assets/augmentation_preview_2d.png) |
| 3D augmentation view | ![Augmentation 3D](assets/augmentation_preview_3d.png) |
| Batch mix augmentation preview (`CutMix3D` / `MixUp3D`) | ![Mix Aug Preview](assets/mix_aug_preview.png) |

## Problem Understanding

Each sample in the dataset contains an RGB image, an organized point cloud, segmentation masks, and 3D box corner annotations. From a modeling perspective, this is useful because the task is already grounded in both appearance and geometry. The RGB image contains texture, edges, and semantic information. The point cloud contains depth and spatial layout. Together, they provide a much stronger basis for 3D detection than RGB alone.

Instead of directly regressing the eight box corners, I convert each target box into a structured parameterization: object center, dimensions, and yaw. I chose this representation because it is more compact, easier to supervise, and easier to decode consistently during evaluation and inference. The original corners are still preserved where needed for geometry-aware loss and metric computation.

For the Center3D-style pipeline, I kept the input as a `6-channel` tensor:

- channels `0:3` = RGB
- channels `3:6` = XYZ

This keeps the data flow simple and lets the model treat RGB and geometry as two aligned sources of evidence. The codebase also includes a separate `threedetr_ext` branch, which supports a more detector-style formulation and can be used in pointcloud-driven mode when needed.

## Design Goal

My design goal was not just to produce a trainable model, but to produce a pipeline that is technically consistent from data loading to exported inference. That means:

- the training target should match the decoded inference output
- the model should use the modalities in a way that fits the dataset structure
- the loss should optimize for actual 3D box quality, not only intermediate surrogate values
- the evaluation code should decode predictions in the same form used for final visualization
- the inference/export flow should be separate, testable, and reusable

This is why the repository is configuration-driven and why the export/inference utilities were later separated into dedicated scripts instead of being kept in one monolithic pipeline.

## Architecture Choice

My main design choice was to use a strong pretrained image backbone and fuse geometric features from the point cloud, instead of using a point-only model as the primary solution. I made this choice because the dataset is image-aligned: the RGB image and organized XYZ map already share the same spatial layout. That makes late or mid-level fusion much more practical than trying to redesign the full pipeline around unordered point processing.

The repository supports multiple model directions, and I kept them because each one answers a different modeling question:

`ConvNeXt-based Center3D`
I kept the ConvNeXt path as the CNN-style backbone family. It is useful because convolutional backbones preserve strong local spatial inductive bias, which can help on dense prediction tasks where object localization depends on stable feature maps. It is also a good practical baseline because it is easier to reason about in feature-pyramid style detection setups.

`ViT-based Center3D`
I kept the ViT path because transformer image backbones offer stronger pretrained semantic features and often transfer well when the dataset is not very large. In this repository, the ViT branch is still used inside the same structured Center3D pipeline, so I get stronger image representation without having to redesign the full detection head.

`threedetr_ext`
I kept the `threedetr_ext` module because it represents a different architectural idea: query-based 3D set prediction instead of dense feature-map prediction. It is useful as a detector-style alternative and also gives the repository a second modeling path for comparison, export, and inference. This branch is inspired by Facebook Research 3DETR, and the set-style matching/loss design follows the same high-level philosophy.

Within the Center3D family, the high-level structure is:

- image backbone for semantic feature extraction
- neck for spatial feature aggregation
- optional point feature encoder for XYZ
- fusion module to combine visual and geometric features
- prediction head for structured 3D box outputs

For the main experiment, I chose the `vit_small + PointNet2 fusion + center3d_set loss` setup. My reasoning was the following:

`vit_small`
The ViT backbone gives a strong pretrained representation and is effective when appearance cues matter. Since the dataset is not extremely large, using pretrained visual features is more reliable than training a heavy image encoder from scratch.

`PointNet2 fusion`
The point cloud provides useful geometric context, but I did not want geometry to dominate the entire design. PointNet2-style encoding offers a practical way to summarize local spatial structure from XYZ and inject it into the image feature stream. This helps the model refine center and dimension estimation using geometry rather than forcing the RGB branch to infer depth implicitly.

`Center3D-style head`
I preferred a structured prediction head that outputs interpretable box parameters. This makes the model easier to train, easier to decode, and easier to inspect during debugging.


### Architecture (High Level)

![Architecture Block Diagram](assets/architecture_block_diagram.svg)

### End-to-End Pipeline (Train to Runtime)

![Pipeline Block Diagram](assets/pipeline_block_diagram.svg)

## External References and Pretrained Weights

### Implementation References

- 3DETR (architecture inspiration for `threedetr_ext` module and set-style loss flow):  
  Reference: <https://github.com/facebookresearch/3detr/tree/main>  
  Local implementation: [`src/extensions/threedetr_ext/model.py`](/disk2/3D/src/extensions/threedetr_ext/model.py), [`src/extensions/threedetr_ext/loss.py`](/disk2/3D/src/extensions/threedetr_ext/loss.py)
- PointNet2 (encoder usage and pretrained checkpoint loading path):  
  Reference context from 3DETR ecosystem: <https://github.com/facebookresearch/3detr/tree/main>  
  Local implementation: [`src/extensions/threedetr_ext/pointnet2.py`](/disk2/3D/src/extensions/threedetr_ext/pointnet2.py), [`src/models/model.py`](/disk2/3D/src/models/model.py)
- Point-MAE (point encoder inspiration for PointMAE branch):  
  Reference: <https://github.com/Pang-Yatian/Point-MAE/blob/main/models/Point_MAE.py>  
  Local implementation: [`src/models/model.py`](/disk2/3D/src/models/model.py)

### Pretrained Weight Download Steps

3DETR pretrained weights (used for PointNet2 / 3DETR-ext initialization):

```bash
.venv/bin/python src/extensions/threedetr_ext/tools/download_3detr_weights.py \
  --dataset scannet \
  --encoder _masked \
  --epoch 1080 \
  --out_dir weights/3detr
```

This creates:

- `weights/3detr/scannet_masked_ep1080.pth`
- `weights/3detr/scannet_masked_ep1080_metrics.pkl`

Point-MAE pretrained weights:

```bash
mkdir -p ~/.cache/pointmae
.venv/bin/python - <<'PY'
from src.models.model import _resolve_ckpt_path
url = "https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth"
print(_resolve_ckpt_path(url))
PY
```

The checkpoint is cached at:

- `~/.cache/pointmae/pretrain.pth`

## Target Representation

The code converts each object from corner annotations into:

- center `(x, y, z)`
- dimensions `(l, w, h)`
- yaw angle `theta`

I chose this representation because it is compact and physically meaningful. It is also a good fit for both dense-style prediction and query-based(3detr) prediction. During decoding, the predicted parameters are transformed back into 3D corners and box geometry, which makes downstream metric computation and visualization straightforward.

This representation also keeps the training and inference code consistent. The model predicts the same geometric quantities that the evaluation code expects to decode.

## Loss Function Choice

I treat 3D box prediction as a multi-objective problem, not a single regression task. A useful box must get center, size, yaw, and overlap right together, so the loss is split into clear backend options.

The repository supports three loss backends:

- `center3d_dense`: anchor-free dense map loss for Center3D.  
  Supervises heatmap/objectness, XY offset, depth, size, yaw, plus geometric regularizers (IoU/corner/size-reg).  
  This is the most direct and interpretable baseline.  
  Implementation: [`src/losses/losses.py`](/disk2/3D/src/losses/losses.py)

- `center3d_set`: set-matching loss on top of Center3D predictions (my main choice).  
  Converts dense outputs to query candidates, matches predictions to GT, then optimizes objectness, size, yaw, GIoU/corner, and size-reg.  
  This reduces duplicate ambiguity and gives cleaner one-to-one supervision.  
  Implementation: [`src/losses/detr3d_loss.py`](/disk2/3D/src/losses/detr3d_loss.py)

- `threedetr_set`: native query-set loss for the 3DETR-style branch.  
  Uses matching cost (objectness, center, size, yaw, BEV IoU), then optimizes BCE objectness + L1 center/size + yaw similarity + BEV IoU consistency.  
  Kept separate because this branch has a different prediction format.  
  Implementation: [`src/extensions/threedetr_ext/loss.py`](/disk2/3D/src/extensions/threedetr_ext/loss.py)

Overall, all backends optimize the same goal: reliable 3D boxes with good localization, geometry, and overlap quality.

## Model Output Decoding (Postprocessing Pipeline)

Raw model outputs are converted into final 3D detections through backend-specific decoding and shared filtering logic.

Decode entry point during inference:

- [`src/inference/common.py`](/disk2/3D/src/inference/common.py) (`decode_predictions_for_backend`, `prepare_metric_cfg`)

For `center3d_dense` and `center3d_set`, decoding is implemented in:

- [`src/metrics/metrics.py`](/disk2/3D/src/metrics/metrics.py) (`decode_predictions`)

Pipeline summary:

1. Apply sigmoid to heatmap/objectness map.
2. Keep local maxima (peak extraction).
3. Select top candidates (`max_detections`) and apply `score_threshold`.
4. Decode center, depth, size, and yaw into 3D boxes/corners.
5. Apply NMS using configured mode and `nms_iou_threshold`.

For `threedetr_set`, decoding is implemented in:

- [`src/extensions/threedetr_ext/metrics.py`](/disk2/3D/src/extensions/threedetr_ext/metrics.py) (`decode_query_predictions`)

Pipeline summary:

1. Convert query logits to scores (sigmoid).
2. Filter queries by `score_threshold` and `max_detections`.
3. Decode query center/size/angle to world-space 3D boxes.
4. Apply BEV NMS with `nms_iou_threshold`.

Final detections are then used for:

- metric computation in the metrics modules
- visualization/export in [`run_inference.py`](/disk2/3D/run_inference.py)

## Metric Choice

For evaluation, I decode predictions into explicit 3D boxes and then score them with IoU-based metrics, thresholding, and non-maximum suppression. I chose this approach because it reflects the final task directly: the model is not just predicting internal tensors, it is predicting 3D boxes that should correspond to physical objects in the scene.

The metric pipeline therefore focuses on:

- decoding predictions into valid 3D boxes
- filtering predictions by confidence
- resolving duplicates with NMS
- computing overlap-based detection quality

This gives a more interpretable validation loop. It also makes debugging easier, because I can inspect decoded boxes in both RGB and point-cloud visualizations instead of relying only on aggregate scalar losses.

## How the Training Code Works

The main training entry point is [`train.py`](/disk2/3D/train.py). It is responsible for:

- loading the YAML configuration
- building the selected model
- constructing dataloaders
- selecting the loss backend
- running training and validation
- saving checkpoints and experiment outputs

The code is configuration-driven, which I intentionally used to keep experiments reproducible and easy to modify. Instead of editing training logic for every variant, I can switch backbone type, loss backend, thresholds, and optimization settings directly from config.

The main config files are:

- [`configs/train_config.yaml`](/disk2/3D/configs/train_config.yaml)
- [`configs/train_config_threedetr_ext.yaml`](/disk2/3D/configs/train_config_threedetr_ext.yaml)

This separation keeps the default Center3D-style setup and the `threedetr_ext` setup logically distinct.

## Training (Accelerate + Multi-GPU)

Training is built around Hugging Face `accelerate` in [`train.py`](/disk2/3D/train.py).  
I use `Accelerator(...)` for process orchestration, mixed precision, distributed dataloader/model wrapping, and synchronized logging/checkpoint behavior across devices.

Supported training backends (set in `training.loss_backend`):

- `center3d_dense`
- `center3d_set`
- `threedetr_set`

### 1) Prepare Accelerate

Create a default accelerate config (non-interactive):

```bash
.venv/bin/accelerate config default --mixed_precision bf16
```

You can change `bf16` to `fp16` or `no` based on hardware.

### 2) Train on Single GPU (or CPU fallback)

```bash
.venv/bin/accelerate launch --num_processes 1 \
  train.py --config configs/train_config.yaml
```

For the 3DETR-style branch:

```bash
.venv/bin/accelerate launch --num_processes 1 \
  train.py --config configs/train_config_threedetr_ext.yaml
```

### 3) Train on Multi-GPU (Single Node)

Example for 4 GPUs:

```bash
.venv/bin/accelerate launch --multi_gpu --num_processes 4 \
  train.py --config configs/train_config.yaml
```

For the 3DETR-style branch:

```bash
.venv/bin/accelerate launch --multi_gpu --num_processes 4 \
  train.py --config configs/train_config_threedetr_ext.yaml
```

### 4) Where Outputs Are Saved

Outputs are written under `experiments/<experiment_name>/` from config:

- copied config (`train_config.yaml`)
- checkpoints (`checkpoints/best.pt`, `checkpoints/last.pt`)
- logs and artifacts

## Repository Structure

The repository is organized into a few main parts:

- [`src/data`](/disk2/3D/src/data) handles dataset loading, preprocessing, and augmentation
- [`src/models`](/disk2/3D/src/models) contains the Center3D-family model code
- [`src/losses`](/disk2/3D/src/losses) contains dense and set-based training objectives
- [`src/metrics`](/disk2/3D/src/metrics) contains decoding, matching, and evaluation logic
- [`src/extensions/threedetr_ext`](/disk2/3D/src/extensions/threedetr_ext) contains the 3DETR-style extension
- [`train.py`](/disk2/3D/train.py) is the main training entry point
- [`src/inference`](/disk2/3D/src/inference) contains the modular inference/export support code

This structure reflects how I thought about the problem: data preparation, model prediction, loss supervision, metric decoding, and deployment should be separate responsibilities.

## Inference and Export

I documented the inference and export flow separately in [docs/INFERENCE_PIPELINE.md](/disk2/3D/docs/INFERENCE_PIPELINE.md).

That document explains the deployment side of the project in a modular way:

- [`export_model.py`](/disk2/3D/export_model.py) rebuilds the trained model from the saved experiment config and checkpoint, then exports TorchScript, ONNX, and optional TensorRT artifacts
- [`run_inference.py`](/disk2/3D/run_inference.py) runs inference using native PyTorch, exported TorchScript, or ONNX Runtime
- the pipeline saves decoded predictions and visualization outputs on both RGB images and point clouds

The inference pipeline also supports Open3D-based visualization so predicted 3D boxes can be inspected directly on the point cloud. That is important for this assignment because geometric correctness should be visible, not only measured through internal tensors.

## Test Set Visuals (Qualitative)

The examples below are from a dedicated `test` split inference run using the main experiment (`runtime: native`, `backend: center3d_set`, `num_samples: 4`), generated under:

`inference_outputs/readme_testset_native`

Left is RGB projection with predicted/GT boxes; right is the matching Open3D point-cloud render.

| Sample | RGB View | Open3D View |
|---|---|---|
| `sample_00000` | ![Test RGB 01](assets/test_rgb_01.png) | ![Test Open3D 01](assets/test_open3d_01.png) |
| `sample_00002` | ![Test RGB 02](assets/test_rgb_02.png) | ![Test Open3D 02](assets/test_open3d_02.png) |

## Results

### 1) `detr_ext_experiment` Validation Inference (Latest Run)

I ran inference on validation split for:

- experiment: `experiments/detr_ext_experiment`
- runtime: `native`
- backend: `threedetr_set`
- mode: `pointcloud_only=true`
- output: `inference_outputs/readme_detr_ext_val`

Command used:

```bash
.venv/bin/python run_inference.py \
  --experiment_dir experiments/detr_ext_experiment \
  --runtime native \
  --pointcloud_only \
  --split val \
  --num_samples 4 \
  --save_gt \
  --out_dir inference_outputs/readme_detr_ext_val
```

Sample visualization from that run:

| Sample | RGB View | Open3D View |
|---|---|---|
| `sample_00000` | ![detr_ext val rgb sample 00000](assets/detr_ext_val_rgb_sample_00000.png) | ![detr_ext val open3d sample 00000](assets/detr_ext_val_open3d_sample_00000.png) |
| `sample_00001` | ![detr_ext val rgb sample 00001](assets/detr_ext_val_rgb_sample_00001.png) | ![detr_ext val open3d sample 00001](assets/detr_ext_val_open3d_sample_00001.png) |
| `sample_00002` | ![detr_ext val rgb sample 00002](assets/detr_ext_val_rgb_sample_00002.png) | ![detr_ext val open3d sample 00002](assets/detr_ext_val_open3d_sample_00002.png) |
| `sample_00003` | ![detr_ext val rgb sample 00003](assets/detr_ext_val_rgb_sample_00003.png) | ![detr_ext val open3d sample 00003](assets/detr_ext_val_open3d_sample_00003.png) |

### 2) MLflow Training/Validation Logs

Training and validation screenshots added from MLflow:

| Log Type | Screenshot |
|---|---|
| Training log 1 | ![detr ext training log 1](assets/detr_ext_training_log1.png) |
| Training log 2 | ![detr ext training log 2](assets/detr_ext_training_log2.png) |
| Validation log | ![detr ext validation log](assets/detr_ext_validation_log.png) |

## Current Status

Current model quality is below the final target, but the implementation is complete and usable for iteration.

- End-to-end pipeline is in place (data, training, validation, decoding, inference, visualization).
- Multiple architecture and loss paths are implemented (`center3d_*` and `threedetr_set`) for controlled comparison.
- Export and runtime inference are modular (native, TorchScript, ONNX Runtime).
- Experiments are reproducible through configs, checkpoints, and MLflow logs.
- Current performance is also affected by dataset complexity and limited data volume, which makes generalization harder.

This provides a solid baseline for improving accuracy in the next training/tuning cycle.


## LLM / AI Usage Disclosure

I used LLM/AI assistance as a development aid, mainly for speed and code hygiene.

- AI was used for utility/boilerplate code, repetitive refactors, and parts of reference-style reimplementation scaffolding.
- AI was also used for README polishing (rephrasing, reframing, and improving clarity), not for inventing experimental claims.
- Core implementation decisions were made manually: architecture selection, loss/backend design choices, training/inference flow, debugging, and integration across modules.
- All critical paths were validated through manual review and end-to-end execution in this repository.


## Final Note

This repository represents my implementation strategy for solving the assignment with a practical multimodal 3D detection pipeline. The central idea was to use pretrained visual features for semantics, geometric features for spatial reasoning, structured losses for 3D box quality, and a modular code layout so the same experiment can move cleanly from training to exported inference.
