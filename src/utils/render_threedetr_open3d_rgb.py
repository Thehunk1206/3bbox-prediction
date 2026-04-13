import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from train import VARIANT_INPUT_SIZE, build_dataloaders, build_model, load_config, _backend_name  # noqa: E402
from src.data.transforms import ModelPreprocessing  # noqa: E402
from src.extensions.threedetr_ext import decode_query_predictions  # noqa: E402

EDGES = np.array(
    [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ],
    dtype=np.int32,
)


def _build_lineset(corners: np.ndarray, color: np.ndarray) -> o3d.geometry.LineSet:
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners.astype(np.float64)),
        lines=o3d.utility.Vector2iVector(EDGES),
    )
    ls.colors = o3d.utility.Vector3dVector(np.tile(color[None, :], (EDGES.shape[0], 1)))
    return ls


def _render_open3d_scene(
    xyz_map: torch.Tensor,
    rgb_map: torch.Tensor,
    gt_corners: np.ndarray,
    pred_corners: list,
    save_path: Path,
    width: int = 1280,
    height: int = 960,
):
    pts = xyz_map.detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 3)
    rgb = rgb_map.detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 3)
    rgb = np.clip(rgb, 0.0, 1.0)

    valid = np.linalg.norm(pts, axis=1) > 1e-6
    pts = pts[valid]
    rgb = rgb[valid]

    if pts.shape[0] > 120000:
        idx = np.random.choice(pts.shape[0], 120000, replace=False)
        pts = pts[idx]
        rgb = rgb[idx]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])

    mat_p = o3d.visualization.rendering.MaterialRecord()
    mat_p.shader = 'defaultUnlit'
    mat_p.point_size = 2.0
    renderer.scene.add_geometry('pcd', pcd, mat_p)

    mat_gt = o3d.visualization.rendering.MaterialRecord()
    mat_gt.shader = 'unlitLine'
    mat_gt.line_width = 3.0

    mat_pr = o3d.visualization.rendering.MaterialRecord()
    mat_pr.shader = 'unlitLine'
    mat_pr.line_width = 2.0

    for i, c in enumerate(gt_corners):
        renderer.scene.add_geometry(f'gt_{i}', _build_lineset(c, np.array([0.0, 0.9, 0.0])), mat_gt)

    for i, c in enumerate(pred_corners):
        renderer.scene.add_geometry(f'pr_{i}', _build_lineset(c, np.array([0.95, 0.1, 0.1])), mat_pr)

    all_xyz = []
    if pts.shape[0] > 0:
        all_xyz.append(pts)
    if gt_corners.shape[0] > 0:
        all_xyz.append(gt_corners.reshape(-1, 3))
    if len(pred_corners) > 0:
        all_xyz.append(np.concatenate(pred_corners, axis=0))

    if len(all_xyz) > 0:
        arr = np.concatenate(all_xyz, axis=0)
        mn = arr.min(axis=0)
        mx = arr.max(axis=0)
        ctr = (mn + mx) * 0.5
        span = max(float((mx - mn).max()), 1e-3)
    else:
        ctr = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        span = 1.0

    eye = ctr + np.array([1.3 * span, 1.1 * span, 0.9 * span], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    renderer.scene.camera.look_at(ctr.astype(np.float64), eye, up)

    img = renderer.render_to_image()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_image(str(save_path), img)

    del renderer


def _draw_overlay(rgb_map: torch.Tensor, xyz_map: torch.Tensor, gt_corners: np.ndarray, pred_corners: list, save_path: Path):
    img = rgb_map.detach().cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img, 0.0, 1.0)
    h, w = img.shape[:2]

    xyz = xyz_map.detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 3)
    xy = xyz[:, :2]
    valid = np.isfinite(xy).all(axis=1) & (np.linalg.norm(xy, axis=1) > 1e-8)
    if valid.any():
        from scipy.spatial import cKDTree
        pts = xy[valid]
        idx_map = np.flatnonzero(valid)
        kdt = cKDTree(pts)
    else:
        kdt = None
        idx_map = None

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img)

    def _project(corners):
        if kdt is None:
            return None
        _, nn = kdt.query(corners[:, :2], k=1)
        flat_idx = idx_map[nn]
        v = (flat_idx // w).astype(np.float32)
        u = (flat_idx % w).astype(np.float32)
        return u, v

    def _plot_box(corners, color, lw):
        proj = _project(corners)
        if proj is None:
            return
        u, v = proj
        for i, j in EDGES:
            ax.plot([u[i], u[j]], [v[i], v[j]], color=color, linewidth=lw, alpha=0.95)

    for c in gt_corners:
        _plot_box(c, color='lime', lw=2.1)
    for c in pred_corners:
        _plot_box(c, color='red', lw=1.7)

    ax.set_title('RGB Projection: GT=Green, Pred=Red')
    ax.axis('off')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/train_config_threedetr_ext.yaml')
    p.add_argument('--checkpoint', type=str, default='experiments/threedetr_ext/checkpoints/last.pt')
    p.add_argument('--out_dir', type=str, default='experiments/threedetr_ext/val_open3d_rgb')
    p.add_argument('--num_samples', type=int, default=5)
    p.add_argument('--batch_index', type=int, default=0)
    args = p.parse_args()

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

    out_root = Path(args.out_dir)
    out_o3d = out_root / 'open3d_3d'
    out_rgb = out_root / 'rgb_overlay'

    n = min(args.num_samples, raw_inputs.shape[0])
    for s in range(n):
        gt = targets[s]['original_corners'].cpu().numpy() if 'original_corners' in targets[s] else np.zeros((0, 8, 3), dtype=np.float32)
        pred_c = [d['corners'] for d in decoded[s]]

        p3d = out_o3d / f'batch{args.batch_index:02d}_s{s}.png'
        prgb = out_rgb / f'batch{args.batch_index:02d}_s{s}.png'

        _render_open3d_scene(raw_inputs[s, 3:6], raw_inputs[s, :3], gt, pred_c, p3d)
        _draw_overlay(raw_inputs[s, :3], raw_inputs[s, 3:6], gt, pred_c, prgb)

        print(p3d)
        print(prgb)


if __name__ == '__main__':
    main()
