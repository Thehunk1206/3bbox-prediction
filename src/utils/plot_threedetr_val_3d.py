import argparse
from pathlib import Path
import sys
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from train import load_config, build_dataloaders, build_model, VARIANT_INPUT_SIZE, _backend_name  # noqa: E402
from src.data.transforms import ModelPreprocessing  # noqa: E402
from src.extensions.threedetr_ext import decode_query_predictions  # noqa: E402


EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def draw_box(ax, corners: np.ndarray, color: str, lw: float = 1.8, alpha: float = 0.95):
    for i, j in EDGES:
        ax.plot(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color=color,
            linewidth=lw,
            alpha=alpha,
        )


def plot_sample_3d(
    xyz_map: torch.Tensor,
    gt_corners: np.ndarray,
    pred_dets: list,
    save_path: Path,
    max_points: int = 35000,
):
    pts = xyz_map.detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 3)
    valid = np.linalg.norm(pts, axis=1) > 1e-6
    pts = pts[valid]
    if pts.shape[0] > max_points:
        idx = np.random.choice(pts.shape[0], max_points, replace=False)
        pts = pts[idx]

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection='3d')

    if pts.shape[0] > 0:
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.25, c=pts[:, 2], cmap='viridis', alpha=0.35)

    for c in gt_corners:
        draw_box(ax, c, color='lime', lw=2.2, alpha=0.95)

    for d in pred_dets:
        draw_box(ax, d['corners'], color='red', lw=1.6, alpha=0.9)

    all_xyz = []
    if pts.shape[0] > 0:
        all_xyz.append(pts)
    if gt_corners.shape[0] > 0:
        all_xyz.append(gt_corners.reshape(-1, 3))
    if len(pred_dets) > 0:
        all_xyz.append(np.concatenate([d['corners'] for d in pred_dets], axis=0))

    if len(all_xyz) > 0:
        xyz = np.concatenate(all_xyz, axis=0)
        mn = xyz.min(axis=0)
        mx = xyz.max(axis=0)
        ctr = (mn + mx) * 0.5
        span = (mx - mn).max() * 0.55 + 1e-6
        ax.set_xlim(ctr[0] - span, ctr[0] + span)
        ax.set_ylim(ctr[1] - span, ctr[1] + span)
        ax.set_zlim(ctr[2] - span, ctr[2] + span)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=28, azim=-58)
    ax.set_title('3D GT vs Pred (GT=Green, Pred=Red)')

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default='configs/train_config_threedetr_ext.yaml')
    ap.add_argument('--checkpoint', type=str, default='experiments/threedetr_ext/checkpoints/last.pt')
    ap.add_argument('--out_dir', type=str, default='experiments/threedetr_ext/val_3d_bbox')
    ap.add_argument('--num_samples', type=int, default=5)
    ap.add_argument('--batch_index', type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    image_size = VARIANT_INPUT_SIZE.get(cfg.model_variant, 224)

    _, val_loader, _ = build_dataloaders(cfg, image_size)
    model = build_model(cfg)

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'], strict=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()

    if _backend_name(cfg.training.loss_backend) == 'threedetr_set':
        pre = torch.nn.Identity()
        dec_cfg = cfg.threedetr_ext.metrics
    else:
        pre = ModelPreprocessing(cfg.model_variant, cfg.data.xyz_scale)
        dec_cfg = cfg.metrics

    inputs, targets = next(iter(val_loader))
    raw_inputs = inputs.clone()

    with torch.no_grad():
        pred = model(pre(inputs.to(device)))

    decoded = decode_query_predictions(
        pred,
        xyz_scale=cfg.data.xyz_scale,
        dims_ref=cfg.data.dims_ref,
        cfg=dec_cfg,
        return_debug=False,
    )

    out_dir = Path(args.out_dir)
    n = min(args.num_samples, raw_inputs.shape[0])

    for s in range(n):
        gt = targets[s]['original_corners'].cpu().numpy() if 'original_corners' in targets[s] else np.zeros((0, 8, 3), dtype=np.float32)
        dets = decoded[s]
        save_path = out_dir / f'gt_pred_3d_batch{args.batch_index:02d}_s{s}.png'
        plot_sample_3d(raw_inputs[s, 3:6], gt, dets, save_path)
        print(save_path)


if __name__ == '__main__':
    main()
