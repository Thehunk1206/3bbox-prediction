import numpy as np
import os
from pathlib import Path
import argparse
from typing import List
import torch
import matplotlib.pyplot as plt
import torchvision.transforms.functional as F
from torchvision.io import read_image
from torchvision.utils import draw_segmentation_masks, draw_bounding_boxes
from torchvision.ops import masks_to_boxes

def show_image_with_mask_and_bbox(image_path: str, mask_path: str) -> None:
    # Read image and mask 
    image = read_image(image_path)
    masks = np.load(mask_path).astype(np.int8)
    masks = torch.from_numpy(masks)
    
    # Convert mask to 2D bounding box
    boxes_2d = masks_to_boxes(masks)
    # Ensure they are ints and within bounds
    boxes_2d = boxes_2d.to(dtype=torch.int)
    
    # Draw mask on image 
    image_with_masks = draw_segmentation_masks(image, masks.bool(), alpha=0.5, colors="blue")
    
    # Draw bounding boxes on image 
    image_with_masks_and_boxes = draw_bounding_boxes(image_with_masks, boxes_2d, colors="red", width=2)
    
    # Convert tensor to PIL image
    img_pil = F.to_pil_image(image_with_masks_and_boxes)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(np.asarray(img_pil))
    plt.axis("off")
    plt.title("2D Image with Instance Masks and Bounding Boxes")
    plt.show()

def visualize_point_cloud_channels(point_cloud: np.ndarray, bboxes: np.ndarray = []):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    channels = ['X', 'Y', 'Z']
    
    projected_boxes = []
    if len(bboxes) > 0:
        H, W = point_cloud.shape[1], point_cloud.shape[2]
        pc_flat = point_cloud.reshape(3, -1).T # (H*W, 3)
        
        for bbox in bboxes:
            box_2d_points = []
            for corner in bbox:
                # Find nearest neighbor in PC to get pixel coords
                dists = np.sum((pc_flat - corner)**2, axis=1)
                idx = np.argmin(dists)
                v, u = divmod(idx, W)
                box_2d_points.append((u, v))
            projected_boxes.append(box_2d_points)

    for i, (ax, channel) in enumerate(zip(axes, channels)):
        if len(point_cloud.shape) == 3 and point_cloud.shape[0] == 3:
            channel_data = point_cloud[i, :, :]
        else:
            channel_data = point_cloud[:, :, i]

        im = ax.imshow(channel_data, cmap="jet", aspect='auto')
        ax.set_title(f'{channel} Channel', fontsize=12)
        fig.colorbar(im, ax=ax, shrink=0.8)

        for box_pts in projected_boxes:
            lines_connection = [
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7]
            ]
            for src, dst in lines_connection:
                p1, p2 = box_pts[src], box_pts[dst]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color='red', linewidth=1)
    
    plt.tight_layout()
    plt.suptitle("Point Cloud Channels with Projected 3D Bounding Boxes", y=1.05)
    plt.show()

def visualize_3d_matplotlib(points: np.ndarray, bboxes: np.ndarray = []):
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    if len(points.shape) == 3 and points.shape[0] == 3:
        points = points.transpose(1, 2, 0).reshape(-1, 3)
    elif len(points.shape) == 3 and points.shape[2] == 3:
        points = points.reshape(-1, 3)
        
    # Subsample points for matplotlib performance (10k points)
    if len(points) > 10000:
        idx = np.random.choice(len(points), 10000, replace=False)
        pts_subset = points[idx]
    else:
        pts_subset = points
        
    ax.scatter(pts_subset[:, 0], pts_subset[:, 1], pts_subset[:, 2], s=0.5, c=pts_subset[:, 2], cmap='viridis', alpha=0.6)
    
    for bbox in bboxes:
        lines_connection = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # Top
            [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical
        ]
        for src, dst in lines_connection:
            ax.plot([bbox[src, 0], bbox[dst, 0]], 
                    [bbox[src, 1], bbox[dst, 1]], 
                    [bbox[src, 2], bbox[dst, 2]], color='red', linewidth=1.5)
                    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Depth (Z)')
    plt.title("3D Point Cloud and Bounding Boxes (Matplotlib)")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Unified 3D/2D Visualization Toolkit")
    parser.add_argument("--sample", type=str, required=True, help="Path to a sample data directory")
    parser.add_argument("--mode", type=str, choices=["2d_mask", "2d_pc", "3d"], default="3d", help="Visualization mode to run")
    args = parser.parse_args()

    sample_dir = Path(args.sample)
    if not sample_dir.exists():
        raise FileNotFoundError(f"Sample directory '{sample_dir}' does not exist.")

    print(f"\n--- Sample Info: {sample_dir.name} ---")

    if args.mode == "2d_mask":
        image_path = sample_dir / "rgb.jpg"
        mask_path = sample_dir / "mask.npy"
        
        image = read_image(str(image_path))
        masks = np.load(mask_path)
        
        print(f"RGB Image: Shape={image.shape}, Type={image.dtype}, Range=[{image.min()}, {image.max()}]")
        print(f"Masks: Shape={masks.shape}, Type={masks.dtype}, Unique values={np.unique(masks)}")
        
        show_image_with_mask_and_bbox(str(image_path), str(mask_path))
        
    elif args.mode == "2d_pc":
        pc_path = sample_dir / "pc.npy"
        bbox_path = sample_dir / "bbox3d.npy"
        pc = np.load(pc_path)
        bboxes = np.load(bbox_path) if bbox_path.exists() else []
        
        print(f"Point Cloud: Shape={pc.shape}, Type={pc.dtype}")
        print(f"  X Range: [{pc[0].min():.2f}, {pc[0].max():.2f}]")
        print(f"  Y Range: [{pc[1].min():.2f}, {pc[1].max():.2f}]")
        print(f"  Z Range: [{pc[2].min():.2f}, {pc[2].max():.2f}]")
        if len(bboxes) > 0:
            print(f"3D Bboxes: Count={len(bboxes)}, Shape={bboxes.shape}")
            
        visualize_point_cloud_channels(pc, bboxes)
        
    elif args.mode == "3d":
        pc_path = sample_dir / "pc.npy"
        bbox_path = sample_dir / "bbox3d.npy"
        
        points = np.load(pc_path)
        bboxes = np.load(bbox_path) if bbox_path.exists() else []
        
        print(f"Point Cloud: Shape={points.shape}, Total Points={points.size//3}")
        if len(bboxes) > 0:
            print(f"3D Bboxes: Count={len(bboxes)}")
            
        visualize_3d_matplotlib(points, bboxes)

def save_bboxes_on_image(image_tensor: torch.Tensor, xyz_tensor: torch.Tensor,
                         save_path: Path, epoch: int, batch_idx: int = 0,
                         dets: List[dict] = [], gt_corners: np.ndarray | None = None):
    """Overlay predicted + GT 3D boxes on RGB using nearest-neighbor XYZ projection."""
    save_path.mkdir(parents=True, exist_ok=True)

    img = image_tensor[batch_idx].cpu().float()
    if img.max() > 1.0:
        img /= 255.0
    img = img.permute(1, 2, 0).numpy()
    H, W = img.shape[:2]

    xyz = xyz_tensor[batch_idx].detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 3)
    valid = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 1e-6)
    if valid.any():
        from scipy.spatial import cKDTree
        pts = xyz[valid]
        idx_map = np.flatnonzero(valid)
        kdt = cKDTree(pts)
    else:
        kdt = None
        idx_map = None

    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]

    def _project(corners):
        if kdt is None:
            return None
        _, nn = kdt.query(corners, k=1)
        flat_idx = idx_map[nn]
        v = (flat_idx // W).astype(np.float32)
        u = (flat_idx % W).astype(np.float32)
        return u, v

    def _plot(corners, color, lw):
        proj = _project(corners)
        if proj is None:
            return
        u, v = proj
        for i, j in lines:
            plt.plot([u[i], u[j]], [v[i], v[j]], color=color, linewidth=lw, alpha=0.95)

    plt.figure(figsize=(10, 10))
    plt.imshow(img)

    if gt_corners is not None and len(gt_corners) > 0:
        for c in gt_corners:
            _plot(c, color='lime', lw=2.1)

    for det in dets:
        _plot(det["corners"], color='red', lw=1.7)

    plt.title(f"Epoch {epoch} | Sample {batch_idx} | GT=Green, Pred=Red")
    plt.axis("off")
    plt_path = save_path / f"bbox_epoch_{epoch:03d}_s{batch_idx}.png"
    plt.savefig(plt_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return plt_path

if __name__ == "__main__":
    main()
