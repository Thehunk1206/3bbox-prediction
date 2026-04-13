import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from pathlib import Path
from torchvision.io import read_image
from torchvision.ops import masks_to_boxes
import torchvision.transforms.functional as F
import argparse

class BoundingBox3DDataset(Dataset):
    def __init__(self, data_dir: str, image_size=(224, 224)):
        """
        3D Dataset for Full-Scene (multi-instance) training.
        
        Args:
            data_dir: Path to dataset
            image_size: Target size to resize/crop to.
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        
        # Discover all valid sample directories
        self.sample_dirs = [d for d in self.data_dir.iterdir() if d.is_dir() and d.name != ".ipynb_checkpoints"]
        
        self.samples = []
        # Each entry is a full image directory
        for sample_path in self.sample_dirs:
            self.samples.append({
                "sample_path": sample_path
            })
                
    def get_anchor_free_targets(self, corners: np.ndarray) -> tuple:
        """
        Converts 8 corners (8, 3) into an anchor-free target format:
        Center (x,y,z), Dimensions (l,w,h) and Yaw (theta).
        """
        center = np.mean(corners, axis=0) # (3,)
        
        # 1. Identify which edge is vertical (Height)
        # We check edges originating from corner 0
        v01 = corners[1] - corners[0]
        v03 = corners[3] - corners[0]
        v04 = corners[4] - corners[0]
        
        edges = [
            (v01, np.linalg.norm(v01)),
            (v03, np.linalg.norm(v03)),
            (v04, np.linalg.norm(v04))
        ]
        
        # Sort by verticality (absolute Z component)
        edges.sort(key=lambda x: abs(x[0][2]), reverse=True)
        
        h_vec, h = edges[0] # The most vertical edge
        horiz_edges = edges[1:] # The two horizontal edges
        
        # 2. Assign L and W (L is the longer horizontal edge to reduce 90-deg ambiguity)
        horiz_edges.sort(key=lambda x: x[1], reverse=True)
        l_vec, l = horiz_edges[0]
        w_vec, w = horiz_edges[1]
        
        # 3. Calculate Yaw (theta) from the L axis vector projected to XY plane
        theta = np.arctan2(l_vec[1], l_vec[0])
        
        dims = np.array([l, w, h])
        return center, dims, theta

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        sample_path = sample["sample_path"]
        
        # Load raw sample data
        rgb = read_image(str(sample_path / "rgb.jpg")).float() / 255.0  # (3, H, W)
        masks = np.load(sample_path / "mask.npy")      # (N, H, W)
        pc = np.load(sample_path / "pc.npy")           # (3, H, W)
        bboxes3d = np.load(sample_path / "bbox3d.npy") # (N, 8, 3)
        
        pc_tensor = torch.from_numpy(pc).float()
        
        # Center the Point Cloud to improve numerics (Data Scale & Stability)
        valid_mask = pc_tensor[2] > 0
        if valid_mask.any():
            scene_mean = pc_tensor[:, valid_mask].mean(dim=1).view(3, 1, 1)
        else:
            scene_mean = torch.zeros((3, 1, 1))
            
        pc_tensor -= scene_mean
        
        # Resize full image to uniform size
        rgb_resized = F.resize(rgb, self.image_size, antialias=True)
        # Use NEAREST interpolation for PCs to avoid "ghost points" between disparate depth edges
        pc_resized = F.resize(pc_tensor, self.image_size, interpolation=F.InterpolationMode.NEAREST)
        
        input_tensor = torch.cat([rgb_resized, pc_resized], dim=0) # (6, H_new, W_new)
        
        # Prepare grouped target lists for all instances in this image
        all_centers = []
        all_dims = []
        all_thetas = []
        all_corners = []
        
        num_instances = bboxes3d.shape[0]
        mean_offset = scene_mean.view(3).numpy()
        
        for i in range(num_instances):
            # Shift the ground truth 3D boxes by the same mean offset applied to the PC
            bbox3d = bboxes3d[i] - mean_offset
            c, d, t = self.get_anchor_free_targets(bbox3d)
            all_centers.append(c)
            all_dims.append(d)
            all_thetas.append([t])
            all_corners.append(bbox3d)
            
        targets = {
            "centers": torch.tensor(np.array(all_centers)).float(), # (N, 3)
            "dims": torch.tensor(np.array(all_dims)).float(),       # (N, 3)
            "thetas": torch.tensor(np.array(all_thetas)).float(),   # (N, 1)
            "original_corners": torch.tensor(np.array(all_corners)).float(), # (N, 8, 3)
            "masks": torch.from_numpy(masks) # Include full masks for segmentation losses if needed
        }
        
        return input_tensor, targets


# Custom Collate Function for Full Scene DataLoader
# Required because num_instances (targets) varies per image.
def multi_instance_collate(batch):
    inputs = torch.stack([item[0] for item in batch])
    targets_list_of_dicts = [item[1] for item in batch]
    return inputs, targets_list_of_dicts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test 3D Dataloader")
    parser.add_argument("--data_dir", type=str, default="dl_challenge")
    args = parser.parse_args()
    
    data_dir = args.data_dir
    if not Path(data_dir).exists():
        data_dir = "/Users/tauhidkhan/Desktop/projects/3DbboxChallenge/dl_challenge"
        if not Path(data_dir).exists():
            print(f"Error: Could not find datadir at {data_dir}")
            exit(1)

    dataset = BoundingBox3DDataset(data_dir=data_dir, image_size=(224, 224))
    
    print(f"\nDiscovered {len(dataset)} full scene images.")
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=multi_instance_collate)
    
    # Try fetching one batch
    try:
        inputs, targets_list = next(iter(dataloader))
        print("\n--- Full Scene (Multi-Instance) Mode Shapes ---")
        print(f"Inputs Shape (Batched): {inputs.shape}")
        for b_idx, t in enumerate(targets_list):
            print(f"  Batch item {b_idx} instance count: {t['centers'].shape[0]}")
            print(f"    - Centers shape: {t['centers'].shape}")
            print(f"    - Masks shape: {t['masks'].shape}")
    except Exception as e:
        print(f"Error during dataloading test: {e}")
