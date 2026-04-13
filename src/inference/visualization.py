from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch


EDGES = np.array(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ],
    dtype=np.int32,
)


def _build_xyz_projector(xyz_chw: torch.Tensor):
    from scipy.spatial import cKDTree

    xyz = xyz_chw.detach().cpu().numpy().transpose(1, 2, 0)
    h, w = xyz.shape[:2]
    pts = xyz.reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > 1e-8)
    if valid.sum() == 0:
        return None, None, h, w
    tree = cKDTree(pts[valid])
    idx_map = np.flatnonzero(valid)
    return tree, idx_map, h, w


def _draw_projected_box(ax, corners: np.ndarray, tree, idx_map, width: int):
    if tree is None or corners.shape[0] != 8:
        return
    _, nn = tree.query(corners, k=1)
    flat_idx = idx_map[nn]
    v = (flat_idx // width).astype(np.float32)
    u = (flat_idx % width).astype(np.float32)
    for i, j in EDGES:
        ax.plot([u[i], u[j]], [v[i], v[j]], linewidth=1.6, alpha=0.95)


def save_rgb_projection(
    rgb_chw: torch.Tensor,
    xyz_chw: torch.Tensor,
    pred_corners: List[np.ndarray],
    save_path: Path,
    gt_corners: Optional[np.ndarray] = None,
) -> None:
    import matplotlib.pyplot as plt

    img = rgb_chw.detach().cpu().float().permute(1, 2, 0).numpy()
    img = np.clip(img, 0.0, 1.0)

    tree, idx_map, _, w = _build_xyz_projector(xyz_chw)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img)

    if gt_corners is not None and len(gt_corners) > 0:
        for corners in gt_corners:
            _draw_projected_box(ax, corners, tree, idx_map, w)
            for line in ax.lines[-len(EDGES) :]:
                line.set_color("lime")
                line.set_linewidth(2.0)

    for corners in pred_corners:
        _draw_projected_box(ax, corners, tree, idx_map, w)
        for line in ax.lines[-len(EDGES) :]:
            line.set_color("red")
            line.set_linewidth(1.5)

    ax.set_title("RGB Projection | GT=Green Pred=Red")
    ax.axis("off")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _build_lineset(corners: np.ndarray, color: np.ndarray):
    import open3d as o3d

    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners.astype(np.float64)),
        lines=o3d.utility.Vector2iVector(EDGES),
    )
    ls.colors = o3d.utility.Vector3dVector(np.tile(color[None, :], (EDGES.shape[0], 1)))
    return ls


def save_open3d_render(
    xyz_chw: torch.Tensor,
    rgb_chw: torch.Tensor,
    pred_corners: List[np.ndarray],
    save_path: Path,
    gt_corners: Optional[np.ndarray] = None,
    width: int = 1280,
    height: int = 960,
) -> None:
    import open3d as o3d

    pts = xyz_chw.detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 3)
    rgb = rgb_chw.detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 3)
    rgb = np.clip(rgb, 0.0, 1.0)

    valid = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > 1e-6)
    pts = pts[valid]
    rgb = rgb[valid]

    if pts.shape[0] > 140000:
        idx = np.random.choice(pts.shape[0], 140000, replace=False)
        pts = pts[idx]
        rgb = rgb[idx]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])

    mat_pts = o3d.visualization.rendering.MaterialRecord()
    mat_pts.shader = "defaultUnlit"
    mat_pts.point_size = 2.0
    renderer.scene.add_geometry("points", pcd, mat_pts)

    mat_gt = o3d.visualization.rendering.MaterialRecord()
    mat_gt.shader = "unlitLine"
    mat_gt.line_width = 3.0

    mat_pred = o3d.visualization.rendering.MaterialRecord()
    mat_pred.shader = "unlitLine"
    mat_pred.line_width = 2.0

    if gt_corners is not None and len(gt_corners) > 0:
        for i, corners in enumerate(gt_corners):
            renderer.scene.add_geometry(f"gt_{i}", _build_lineset(corners, np.array([0.0, 0.9, 0.0])), mat_gt)

    for i, corners in enumerate(pred_corners):
        renderer.scene.add_geometry(f"pred_{i}", _build_lineset(corners, np.array([0.95, 0.1, 0.1])), mat_pred)

    # Robust camera framing: percentile bounds avoid tiny renders caused by
    # sparse far-out outlier points in the organized point cloud.
    extras = []
    if gt_corners is not None and len(gt_corners) > 0:
        extras.append(np.asarray(gt_corners).reshape(-1, 3))
    if len(pred_corners) > 0:
        extras.append(np.asarray(pred_corners).reshape(-1, 3))

    if len(extras) > 0:
        # Focus camera around predicted/GT boxes with context margin.
        ext = np.concatenate(extras, axis=0)
        mn = ext.min(axis=0)
        mx = ext.max(axis=0)
        ctr = (mn + mx) * 0.5
        span = max(float((mx - mn).max()), 1e-3) * 3.0
    else:
        # Fallback to robust scene framing when no boxes are available.
        if pts.shape[0] > 0:
            mn = np.percentile(pts, 2.0, axis=0)
            mx = np.percentile(pts, 98.0, axis=0)
        else:
            mn = np.array([-0.5, -0.5, -0.5], dtype=np.float64)
            mx = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        ctr = (mn + mx) * 0.5
        span = max(float((mx - mn).max()), 1e-3)

    eye = ctr + np.array([0.75 * span, 0.62 * span, 0.54 * span], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    renderer.scene.camera.look_at(ctr.astype(np.float64), eye, up)

    img = renderer.render_to_image()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_image(str(save_path), img)
    del renderer
