import sys
import os
sys.path.append(os.getcwd())

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from src.data.dataset import BoundingBox3DDataset, multi_instance_collate
from src.data.transforms import SceneAugmentations, ModelPreprocessing, AugConfig
from torch.utils.data import DataLoader

DATA_DIR  = "dl_challenge"
IMAGE_SIZE = 224

def project_bboxes(pc, corners_3d, xyz_scale=1.0):
    """
    Projects 3D corners to 2D pixel coordinates using the organized point cloud.
    Searches only on the XY channels — X and Y are uniquely discriminative per
    pixel, while Z (depth) is ambiguous across many pixels in flat scenes.
    pc: (3, H, W)
    corners_3d: (N, 8, 3)
    """
    scaled_corners = corners_3d / xyz_scale
    H, W = pc.shape[1], pc.shape[2]
    # Only use X, Y channels for spatial matching
    pc_xy = pc[:2].reshape(2, -1).T.float()  # (H*W, 2)
    
    projected = []
    for bbox in scaled_corners:
        box_2d = []
        for corner in bbox:
            corner_xy = corner[:2].float()
            dists = torch.sum((pc_xy - corner_xy) ** 2, dim=1)
            idx = torch.argmin(dists)
            v, u = divmod(idx.item(), W)
            box_2d.append((u, v))
        projected.append(box_2d)
    return projected

def draw_bboxes(ax, projected_boxes, color='red'):
    """Draws wireframe for each box on the axis."""
    connections = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom
        [4, 5], [5, 6], [6, 7], [7, 4],  # Top
        [0, 4], [1, 5], [2, 6], [3, 7]   # Verticals
    ]
    for box in projected_boxes:
        for start, end in connections:
            p1, p2 = box[start], box[end]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=1.5, alpha=0.9)

def show_sample(ax_row, tensor, targets, title_prefix, preprocessed=False, xyz_scale=1.5):
    """Visualizes one 6-channel tensor sample into a row of 4 axes."""
    rgb_disp = tensor[:3].permute(1, 2, 0).cpu().numpy()
    if preprocessed:
        rgb_disp = (rgb_disp - rgb_disp.min()) / (rgb_disp.max() - rgb_disp.min() + 1e-6)
    rgb_disp = rgb_disp.clip(0, 1)

    xyz = tensor[3:].cpu()
    
    # Project boxes for visualization
    # We must account for the xyz_scale if the tensor is preprocessed
    current_scale = xyz_scale if preprocessed else 1.0
    projected = []
    if 'original_corners' in targets:
        projected = project_bboxes(xyz, targets['original_corners'], current_scale)
    
    # 1. RGB
    ax_row[0].imshow(rgb_disp)
    ax_row[0].set_title(f"{title_prefix}\nRGB")
    draw_bboxes(ax_row[0], projected, color='cyan' if preprocessed else 'red')
    
    # 2. X
    ax_row[1].imshow(xyz[0].numpy(), cmap='jet')
    ax_row[1].set_title(f"{title_prefix}\nX Channel")
    draw_bboxes(ax_row[1], projected)
    
    # 3. Y
    ax_row[2].imshow(xyz[1].numpy(), cmap='jet')
    ax_row[2].set_title(f"{title_prefix}\nY Channel")
    draw_bboxes(ax_row[2], projected)
    
    # 4. Z
    ax_row[3].imshow(xyz[2].numpy(), cmap='jet')
    ax_row[3].set_title(f"{title_prefix}\nZ Channel")
    draw_bboxes(ax_row[3], projected)
    
    for ax in ax_row:
        ax.axis('off')
    
    # Print target stats
    n_obj = targets['centers'].shape[0]
    ax_row[0].set_xlabel(f"{n_obj} objects", fontsize=8)


def show_sample_3d(ax, tensor, targets, title_prefix, preprocessed=False, xyz_scale=1.5):
    """Visualizes one 6-channel tensor sample in a 3D Matplotlib axis."""
    xyz = tensor[3:].cpu().numpy() # (3, H, W)
    points = xyz.transpose(1, 2, 0).reshape(-1, 3) # (H*W, 3)
    
    # Subsample points for performance
    if len(points) > 10000:
        idx = np.random.choice(len(points), 10000, replace=False)
        pts_subset = points[idx]
    else:
        pts_subset = points
        
    # Ignore absolute zeros (usually background/out of bounds)
    mask = np.linalg.norm(pts_subset, axis=1) > 0.01
    pts_valid = pts_subset[mask]
        
    ax.scatter(pts_valid[:, 0], pts_valid[:, 1], pts_valid[:, 2], 
               s=1.0, c=pts_valid[:, 2], cmap='viridis', alpha=0.5)
    
    current_scale = xyz_scale if preprocessed else 1.0
    color = 'cyan' if preprocessed else 'red'
    
    if 'original_corners' in targets:
        bboxes = targets['original_corners'].cpu().numpy()
        scaled_bboxes = bboxes / current_scale
        
        connections = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # Top
            [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical
        ]
        
        for bbox in scaled_bboxes:
            for src, dst in connections:
                ax.plot([bbox[src, 0], bbox[dst, 0]], 
                        [bbox[src, 1], bbox[dst, 1]], 
                        [bbox[src, 2], bbox[dst, 2]], color=color, linewidth=1.5)
                        
    ax.set_title(title_prefix, fontsize=10)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z (Depth)')
    
    # Set equal aspect ratio if possible
    try:
        ax.set_box_aspect((1, 1, 1))
    except:
        pass


def run_pipeline_test():
    print("Loading dataset...")
    dataset = BoundingBox3DDataset(data_dir=DATA_DIR, image_size=(IMAGE_SIZE, IMAGE_SIZE))
    loader  = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=multi_instance_collate)
    
    aug_cfg = AugConfig(
        use_rotation=True,
        use_blur=True,        blur_prob=1.0,        # Force all aug on
        use_point_dropout=True, point_dropout_prob=1.0,
        use_color_jitter=True, jitter_prob=1.0,
        use_coord_jitter=True, coord_jitter_prob=1.0,
    )
    augmentor    = SceneAugmentations(cfg=aug_cfg)
    preprocessor = ModelPreprocessing(model_variant='convnext_small', xyz_scale=1.5)
    
    # Pull one batch
    inputs, targets_list = next(iter(loader))
    raw_tensor = inputs[0]           # (6, H, W) - one scene
    raw_targets = targets_list[0]
    
    # 1. Augment
    # Clone targets explicitly to ensure 'raw_targets' stays as the baseline for the printout
    raw_targets_orig = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in raw_targets.items()}
    aug_tensor, aug_targets = augmentor(raw_tensor.clone(), raw_targets_orig)
    
    # 2. Preprocess
    pre_tensor = preprocessor(aug_tensor.unsqueeze(0))[0]
    
    # ── Print Stats ─────────────────────────────────────────────────────────
    print("\n--- Pipeline Stats ---")
    print(f"Scene dir: {dataset.samples[0]['sample_path'].name}")
    print(f"Instances:  {raw_targets['centers'].shape[0]} objects")
    
    print(f"\n[Raw]")
    print(f"  RGB  range: [{raw_tensor[:3].min():.3f}, {raw_tensor[:3].max():.3f}]")
    print(f"  XYZ  range: [{raw_tensor[3:].min():.3f}, {raw_tensor[3:].max():.3f}]")
    
    print(f"\n[After Augmentation]")
    print(f"  RGB  range: [{aug_tensor[:3].min():.3f}, {aug_tensor[:3].max():.3f}]")
    print(f"  XYZ  range: [{aug_tensor[3:].min():.3f}, {aug_tensor[3:].max():.3f}]")
    print(f"  Centers pre-aug:  {raw_targets['centers'][0].numpy().round(4)}")
    print(f"  Centers post-aug: {aug_targets['centers'][0].numpy().round(4)}")
    
    print(f"\n[After Preprocessing (model normalization)]")
    print(f"  RGB  mean: {pre_tensor[:3].mean():.3f}  std: {pre_tensor[:3].std():.3f}")
    print(f"  XYZ  range: [{pre_tensor[3:].min():.3f}, {pre_tensor[3:].max():.3f}]")
    
    # ── Visualize 2D ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    
    show_sample(axes[0], raw_tensor,    raw_targets, "1. Raw from Dataloader")
    show_sample(axes[1], aug_tensor,    aug_targets, "2. After Augmentation")
    show_sample(axes[2], pre_tensor,    aug_targets, "3. After Model Preprocessing", preprocessed=True)
    
    plt.suptitle("Augmentation Pipeline Verification (2D Projections)", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig("augmentation_test_2d.png", dpi=120, bbox_inches='tight')
    print("\n2D Visualization saved to: augmentation_test_2d.png")
    
    # ── Visualize 3D ────────────────────────────────────────────────────────
    fig_3d = plt.figure(figsize=(24, 8))
    
    ax1 = fig_3d.add_subplot(131, projection='3d')
    show_sample_3d(ax1, raw_tensor, raw_targets, "1. Raw from Dataloader")
    
    ax2 = fig_3d.add_subplot(132, projection='3d')
    show_sample_3d(ax2, aug_tensor, aug_targets, "2. After Augmentation")
    
    ax3 = fig_3d.add_subplot(133, projection='3d')
    show_sample_3d(ax3, pre_tensor, aug_targets, "3. After Model Preprocessing", preprocessed=True)
    
    plt.suptitle("Augmentation Pipeline Verification (True 3D Space)", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig("augmentation_test_3d.png", dpi=120, bbox_inches='tight')
    print("3D Visualization saved to: augmentation_test_3d.png")
    
    plt.show()


if __name__ == "__main__":
    run_pipeline_test()
