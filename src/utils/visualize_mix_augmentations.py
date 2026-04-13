import argparse
import os
import sys
from pathlib import Path
import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from train import VARIANT_INPUT_SIZE, load_config  # noqa: E402
from src.data.dataset import BoundingBox3DDataset, multi_instance_collate  # noqa: E402
from src.data.transforms import SceneAugmentations  # noqa: E402


EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def build_xyz_projector(xyz_chw: torch.Tensor):
    xyz = xyz_chw.permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
    h, w = xyz.shape[:2]
    pts = xyz.reshape(-1, 3)
    uv = np.stack(np.meshgrid(np.arange(w), np.arange(h), indexing="xy"), axis=-1).reshape(-1, 2)
    valid = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > 1e-8)
    if valid.sum() == 0:
        return None, None
    tree = cKDTree(pts[valid])
    return tree, uv[valid]


def draw_boxes_projected(ax, corners, tree, uv_valid, color):
    if corners is None or corners.numel() == 0 or tree is None:
        return
    for c in corners:
        pts = c.cpu().numpy()
        _, nn = tree.query(pts, k=1)
        uv = uv_valid[nn]
        u = uv[:, 0]
        v = uv[:, 1]
        for i, j in EDGES:
            ax.plot([u[i], u[j]], [v[i], v[j]], color=color, linewidth=1.2, alpha=0.9)


def to_img(x):
    img = x[:3].permute(1, 2, 0).cpu().numpy()
    return img.clip(0.0, 1.0)


def to_pc_vis(x):
    z = x[5].cpu().numpy()
    finite = np.isfinite(z)
    if finite.any():
        zmin = np.percentile(z[finite], 1)
        zmax = np.percentile(z[finite], 99)
        z = (z - zmin) / max(zmax - zmin, 1e-6)
    return np.clip(z, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/train_config.yaml")
    ap.add_argument("--num_samples", type=int, default=4)
    ap.add_argument("--out_dir", type=str, default="experiments/augmentation_debug")
    ap.add_argument("--force", action="store_true", help="Force CutMix/MixUp to apply for visualization.")
    ap.add_argument("--vis_mixup_alpha", type=float, default=1.0, help="MixUp alpha used only for visualization.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    image_size = VARIANT_INPUT_SIZE.get(cfg.model_variant, 224)
    ds = BoundingBox3DDataset(cfg.data.data_dir, image_size=(image_size, image_size))
    bs = max(2, args.num_samples)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=multi_instance_collate)
    inputs, targets = next(iter(loader))

    aug = SceneAugmentations(cfg=cfg.augmentation, xyz_scale=cfg.data.xyz_scale)

    single_aug_inputs = []
    single_aug_targets = []
    for i in range(inputs.shape[0]):
        a_in, a_t = aug(inputs[i], targets[i])
        single_aug_inputs.append(a_in)
        single_aug_targets.append(a_t)
    single_aug_inputs = torch.stack(single_aug_inputs, dim=0)

    # Build dedicated visual branches to prove each operation.
    cut_cfg = copy.deepcopy(cfg.augmentation)
    cut_cfg.use_cutmix3d = True
    cut_cfg.use_mixup3d = False
    mix_cfg = copy.deepcopy(cfg.augmentation)
    mix_cfg.use_cutmix3d = False
    mix_cfg.use_mixup3d = True
    if args.force:
        cut_cfg.cutmix_prob = 1.0
        mix_cfg.mixup_prob = 1.0
    mix_cfg.mixup_alpha = float(args.vis_mixup_alpha)
    # For visualization we want geometry-consistent MixUp, not RGB-only blending.
    mix_cfg.mixup_rgb_only = False

    cut_aug = SceneAugmentations(cfg=cut_cfg, xyz_scale=cfg.data.xyz_scale)
    mix_aug = SceneAugmentations(cfg=mix_cfg, xyz_scale=cfg.data.xyz_scale)

    cut_inputs, cut_targets = cut_aug.apply_batch_mix(single_aug_inputs.clone(), single_aug_targets)
    mix_inputs, mix_targets = mix_aug.apply_batch_mix(single_aug_inputs.clone(), single_aug_targets)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = min(args.num_samples, inputs.shape[0])
    fig, axes = plt.subplots(n, 6, figsize=(24, 4 * n))
    if n == 1:
        axes = [axes]

    for i in range(n):
        raw_rgb_ax = axes[i][0]
        raw_pc_ax = axes[i][1]
        cut_rgb_ax = axes[i][2]
        cut_pc_ax = axes[i][3]
        mix_rgb_ax = axes[i][4]
        mix_pc_ax = axes[i][5]

        raw_img = to_img(single_aug_inputs[i])
        raw_pc = to_pc_vis(single_aug_inputs[i])
        cut_img = to_img(cut_inputs[i])
        cut_pc = to_pc_vis(cut_inputs[i])
        mix_img = to_img(mix_inputs[i])
        mix_pc = to_pc_vis(mix_inputs[i])

        raw_rgb_ax.imshow(raw_img)
        raw_pc_ax.imshow(raw_pc, cmap="viridis")
        cut_rgb_ax.imshow(cut_img)
        cut_pc_ax.imshow(cut_pc, cmap="viridis")
        mix_rgb_ax.imshow(mix_img)
        mix_pc_ax.imshow(mix_pc, cmap="viridis")

        raw_c = single_aug_targets[i].get("original_corners", torch.zeros(0, 8, 3))
        cut_c = cut_targets[i].get("original_corners", torch.zeros(0, 8, 3))
        mix_c = mix_targets[i].get("original_corners", torch.zeros(0, 8, 3))

        raw_tree, raw_uv = build_xyz_projector(single_aug_inputs[i][3:6])
        cut_tree, cut_uv = build_xyz_projector(cut_inputs[i][3:6])
        mix_tree, mix_uv = build_xyz_projector(mix_inputs[i][3:6])

        draw_boxes_projected(raw_rgb_ax, raw_c, raw_tree, raw_uv, "lime")
        draw_boxes_projected(raw_pc_ax, raw_c, raw_tree, raw_uv, "lime")
        draw_boxes_projected(cut_rgb_ax, cut_c, cut_tree, cut_uv, "orange")
        draw_boxes_projected(cut_pc_ax, cut_c, cut_tree, cut_uv, "orange")
        draw_boxes_projected(mix_rgb_ax, mix_c, mix_tree, mix_uv, "red")
        draw_boxes_projected(mix_pc_ax, mix_c, mix_tree, mix_uv, "red")

        cut_mad = float(torch.mean(torch.abs(cut_inputs[i, :3] - single_aug_inputs[i, :3])).item())
        mix_mad = float(torch.mean(torch.abs(mix_inputs[i, :3] - single_aug_inputs[i, :3])).item())
        cut_xyz_mad = float(torch.mean(torch.abs(cut_inputs[i, 3:6] - single_aug_inputs[i, 3:6])).item())
        mix_xyz_mad = float(torch.mean(torch.abs(mix_inputs[i, 3:6] - single_aug_inputs[i, 3:6])).item())

        raw_rgb_ax.set_title(f"Sample {i} | Base RGB | Boxes={raw_c.shape[0]}")
        raw_pc_ax.set_title(f"Sample {i} | Base PC-Z")
        cut_rgb_ax.set_title(f"Sample {i} | CutMix RGB | B={cut_c.shape[0]} | RGB-MAD={cut_mad:.3f}")
        cut_pc_ax.set_title(f"Sample {i} | CutMix PC-Z | XYZ-MAD={cut_xyz_mad:.3f}")
        mix_rgb_ax.set_title(f"Sample {i} | MixUp RGB | B={mix_c.shape[0]} | RGB-MAD={mix_mad:.3f}")
        mix_pc_ax.set_title(f"Sample {i} | MixUp PC-Z | XYZ-MAD={mix_xyz_mad:.3f}")

        raw_rgb_ax.axis("off")
        raw_pc_ax.axis("off")
        cut_rgb_ax.axis("off")
        cut_pc_ax.axis("off")
        mix_rgb_ax.axis("off")
        mix_pc_ax.axis("off")

    out = out_dir / "mix_aug_preview.png"
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
