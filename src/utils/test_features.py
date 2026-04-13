import sys
import os
import math
sys.path.append(os.getcwd())

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torchvision.io import read_image
import torchvision.transforms.functional as F
from src.models.model import get_model

def visualize_features_direct(sample_path: str, variant: str = 'convnext_small', rgb_only: bool = True):
    """
    Loads RGB and PC directly from files, bypasses the Dataloader,
    and visualizes backbone feature maps.
    If rgb_only=True, sets point cloud channels to zero to see pure RGB pretrained features.
    """
    model = get_model(variant=variant, pretrained=True)
    input_size = model.input_size
    print(f"Model input size={input_size}")
    
    sample_dir = Path(sample_path)
    rgb_path = sample_dir / "rgb.jpg"
    pc_path = sample_dir / "pc.npy"
    
    # 1. Load data directly
    rgb = read_image(str(rgb_path)).float() / 255.0
    
    # 2. Basic processing (Resize Only)
    rgb_resized = F.resize(rgb, (input_size, input_size), antialias=True)
    
    if rgb_only:
        pc_resized = torch.zeros_like(rgb_resized)
    else:
        pc = np.load(pc_path)
        pc_tensor = torch.from_numpy(pc).float()
        pc_resized = F.resize(pc_tensor, (input_size, input_size), interpolation=F.InterpolationMode.NEAREST)
    
    # Combine into 6-channel input
    input_tensor = torch.cat([rgb_resized, pc_resized], dim=0) # (6, H, W)
    input_batch = input_tensor.unsqueeze(0)

    # 3. Forward pass - Extract 4 different resolutions
    with torch.no_grad():
        stages = []
        if model.is_vit:
            # Robust way to get intermediate ViT features: PyTorch Forward Hooks!
            def hook_fn(module, input, output):
                # output shape: (B, N, C)
                num_prefix = getattr(model.backbone, 'num_prefix_tokens', 1)
                feat = output[:, num_prefix:] # remove CLS token
                b, n, c = feat.shape
                grid = int(math.sqrt(n))
                # reshape back to spatial (B, C, H, W)
                stages.append(feat.transpose(1, 2).reshape(b, c, grid, grid))
            
            # Register hooks to blocks 0, 3, 7, 11
            handles = []
            for i in [0, 3, 7, 11]:
                if i < len(model.backbone.blocks):
                    handles.append(model.backbone.blocks[i].register_forward_hook(hook_fn))
                    
            # Run the normal, safe forward pass
            _ = model.backbone.forward_features(input_batch)
            
            # Clean up hooks
            for h in handles:
                h.remove()
        else:
            # ConvNeXt stages 0, 1, 2, 3 provide resolutions /4, /8, /16, /32
            x = model.backbone.stem(input_batch)
            for i in range(4):
                x = model.backbone.stages[i](x)
                stages.append(x)
    
    # 4. Visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, feat in enumerate(stages):
        feat_np = feat[0].detach().cpu().numpy()
        # Show the first channel of each stage
        axes[i].imshow(feat_np[0], cmap='magma')
        axes[i].set_title(f"Stage {i} Resolution\nShape: {feat_np.shape[1:]} | Channels: {feat_np.shape[0]}")

    plt.suptitle(f"Multi-Resolution Feature Cascade ({variant})", fontsize=16)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    sample = "/Users/tauhidkhan/Desktop/projects/3DbboxChallenge/dl_challenge/8b061a8b-9915-11ee-9103-bbb8eae05561"
    visualize_features_direct(sample, variant='convnext_small', rgb_only=False)
