import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import timm
import random
import math
import numpy as np
from dataclasses import dataclass


@dataclass
class AugConfig:
    """Controls which augmentations are active and their intensities."""
    
    # Z-axis rotation (applied to RGB + XYZ + BBox targets)
    use_rotation: bool = True
    rotation_max_deg: float = 180.0
    
    # Gaussian Blur — RGB only
    use_blur: bool = True
    blur_kernel_size: int = 5
    blur_sigma: tuple = (0.1, 2.0)
    blur_prob: float = 0.3
    
    # Missing Point Clusters — XYZ only
    use_point_dropout: bool = True
    point_dropout_num_clusters: int = 5
    point_dropout_cluster_radius: int = 15
    point_dropout_prob: float = 0.4
    
    # Brightness/Color Jitter — RGB only
    use_color_jitter: bool = True
    jitter_brightness: float = 0.3
    jitter_contrast: float = 0.2
    jitter_saturation: float = 0.2
    jitter_prob: float = 0.5
    
    # Coordinate Jitter — XYZ only
    use_coord_jitter: bool = True
    coord_jitter_sigma: float = 0.003  # meters (≈3mm noise)
    coord_jitter_prob: float = 0.5

    # Batch-level CutMix for RGB+XYZ with bbox-consistent target merge
    use_cutmix3d: bool = False
    cutmix_prob: float = 0.20
    cutmix_min_ratio: float = 0.25
    cutmix_max_ratio: float = 0.50

    # Batch-level MixUp (defaults to RGB-only to keep XYZ/box geometry valid)
    use_mixup3d: bool = False
    mixup_prob: float = 0.20
    mixup_alpha: float = 0.2
    mixup_rgb_only: bool = True

    
class SceneAugmentations(nn.Module):
    """
    Differentiable, channel-aware augmentations for 6-channel (RGB+XYZ) input.
    All augmentations operate directly on the 6-channel tensor and keep
    BBox targets consistent.
    Assumes input tensor shape: (6, H, W).
    Channels: 0-2 = RGB, 3-5 = XYZ
    """
    
    def __init__(self, cfg: AugConfig = AugConfig(), xyz_scale: float = 1.0):
        super().__init__()
        self.cfg = cfg
        self.xyz_scale = float(xyz_scale)
    
    def forward(self, tensor: torch.Tensor, targets: dict) -> tuple[torch.Tensor, dict]:
        """
        Args:
            tensor: (6, H, W) float tensor
            targets: dict with 'centers' (N,3), 'dims' (N,3), 'thetas' (N,1), 'original_corners' (N,8,3)
        Returns:
            Augmented tensor and updated targets.
        """
        rgb = tensor[:3]   # (3, H, W)
        xyz = tensor[3:]   # (3, H, W)
        
        # 1. Z-Axis Rotation
        if self.cfg.use_rotation:
            rgb, xyz, targets = self._apply_rotation(rgb, xyz, targets)
        
        # 2. Gaussian Blur (RGB only)
        if self.cfg.use_blur and random.random() < self.cfg.blur_prob:
            rgb = self._apply_blur(rgb)
        
        # 3. Missing Point Clusters (XYZ only)
        if self.cfg.use_point_dropout and random.random() < self.cfg.point_dropout_prob:
            xyz = self._apply_point_dropout(xyz)
        
        # 4. Color Jitter (RGB only)
        if self.cfg.use_color_jitter and random.random() < self.cfg.jitter_prob:
            rgb = self._apply_color_jitter(rgb)
        
        # 5. Coordinate Jitter (XYZ only)
        if self.cfg.use_coord_jitter and random.random() < self.cfg.coord_jitter_prob:
            xyz = self._apply_coord_jitter(xyz)
        
        return torch.cat([rgb, xyz], dim=0), targets

    def _clone_targets(self, targets: dict) -> dict:
        out = {}
        for k, v in targets.items():
            out[k] = v.clone() if isinstance(v, torch.Tensor) else v
        return out

    @staticmethod
    def _cat_instance_fields(base: dict, donor: dict) -> dict:
        out = {}
        instance_keys = {"centers", "dims", "thetas", "original_corners", "masks"}
        for k, v in base.items():
            if (
                k in instance_keys and
                k in donor and
                isinstance(v, torch.Tensor) and
                isinstance(donor[k], torch.Tensor) and
                v.dim() > 0 and donor[k].dim() > 0 and
                v.shape[1:] == donor[k].shape[1:]
            ):
                out[k] = torch.cat([v, donor[k]], dim=0)
            else:
                out[k] = v.clone() if isinstance(v, torch.Tensor) else v
        return out

    def _subset_by_patch(self, targets: dict, x1: int, y1: int, x2: int, y2: int,
                         h: int, w: int, keep_inside: bool) -> dict:
        out = self._clone_targets(targets)
        if "centers" not in targets:
            return out
        n = int(targets["centers"].shape[0])
        if n == 0:
            return out

        c = targets["centers"]
        u = (c[:, 0] / (2.0 * self.xyz_scale) + 0.5) * (w - 1)
        v = (c[:, 1] / (2.0 * self.xyz_scale) + 0.5) * (h - 1)
        inside = (u >= x1) & (u < x2) & (v >= y1) & (v < y2)
        keep = inside if keep_inside else (~inside)

        for k in ("centers", "dims", "thetas", "original_corners", "masks"):
            if k in out and isinstance(out[k], torch.Tensor) and out[k].dim() > 0 and out[k].shape[0] == n:
                out[k] = out[k][keep]
        return out

    def _apply_cutmix3d(self, inputs: torch.Tensor, targets_list: list[dict]) -> tuple[torch.Tensor, list[dict]]:
        b, _, h, w = inputs.shape
        if b < 2:
            return inputs, targets_list

        mixed = inputs.clone()
        src = inputs.clone()
        out_targets = [self._clone_targets(t) for t in targets_list]
        perm = torch.randperm(b)
        if torch.any(perm == torch.arange(b)):
            perm = torch.roll(torch.arange(b), shifts=1)
        min_r = max(0.05, float(self.cfg.cutmix_min_ratio))
        max_r = min(0.95, float(self.cfg.cutmix_max_ratio))

        for i in range(b):
            if random.random() >= self.cfg.cutmix_prob:
                continue
            j = int(perm[i].item())
            ratio = random.uniform(min_r, max_r)
            cut_w = max(1, int(w * ratio))
            cut_h = max(1, int(h * ratio))
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            x1 = max(cx - cut_w // 2, 0)
            y1 = max(cy - cut_h // 2, 0)
            x2 = min(x1 + cut_w, w)
            y2 = min(y1 + cut_h, h)
            if x2 <= x1 or y2 <= y1:
                continue

            mixed[i, :, y1:y2, x1:x2] = src[j, :, y1:y2, x1:x2]
            base = self._subset_by_patch(targets_list[i], x1, y1, x2, y2, h, w, keep_inside=False)
            donor = self._subset_by_patch(targets_list[j], x1, y1, x2, y2, h, w, keep_inside=True)
            out_targets[i] = self._cat_instance_fields(base, donor)
        return mixed, out_targets

    def _apply_mixup3d(self, inputs: torch.Tensor, targets_list: list[dict]) -> tuple[torch.Tensor, list[dict]]:
        b = inputs.shape[0]
        if b < 2 or self.cfg.mixup_alpha <= 0:
            return inputs, targets_list
        mixed = inputs.clone()
        src = inputs.clone()
        out_targets = [self._clone_targets(t) for t in targets_list]
        perm = torch.randperm(b)
        if torch.any(perm == torch.arange(b)):
            perm = torch.roll(torch.arange(b), shifts=1)

        for i in range(b):
            if random.random() >= self.cfg.mixup_prob:
                continue
            j = int(perm[i].item())
            lam = float(np.random.beta(self.cfg.mixup_alpha, self.cfg.mixup_alpha))
            if self.cfg.mixup_rgb_only:
                mixed[i, :3] = lam * src[i, :3] + (1.0 - lam) * src[j, :3]
            else:
                mixed[i] = lam * src[i] + (1.0 - lam) * src[j]
                out_targets[i] = self._cat_instance_fields(out_targets[i], targets_list[j])
        return mixed, out_targets

    def apply_batch_mix(self, inputs: torch.Tensor, targets_list: list[dict]) -> tuple[torch.Tensor, list[dict]]:
        """
        Batch-level mixing augmentations.
        Existing per-sample augmentations in `forward` are untouched.
        """
        out_inputs = inputs
        out_targets = [self._clone_targets(t) for t in targets_list]
        if self.cfg.use_cutmix3d and self.cfg.cutmix_prob > 0:
            out_inputs, out_targets = self._apply_cutmix3d(out_inputs, out_targets)
        if self.cfg.use_mixup3d and self.cfg.mixup_prob > 0:
            out_inputs, out_targets = self._apply_mixup3d(out_inputs, out_targets)
        return out_inputs, out_targets
    
    def _apply_rotation(self, rgb, xyz, targets):
        """Rotates RGB and XYZ spatially, and also rotates the 3D vectors in XYZ and BBox targets."""
        angle_deg = random.uniform(-self.cfg.rotation_max_deg, self.cfg.rotation_max_deg)
        angle_rad = math.radians(angle_deg)
        device = rgb.device
        
        # 1. Rotate spatial layout (how pixels are arranged)
        # torchvision rotate is counter-clockwise
        rgb = TF.rotate(rgb, angle_deg)
        xyz = TF.rotate(xyz, angle_deg)
        
        # 2. Rotate the 3D coordinate VALUES themselves
        # For a Z-axis rotation by angle_rad (CCW):
        # x' = x*cos - y*sin
        # y' = x*sin + y*cos
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        R_xyz = torch.tensor([
            [ cos_a, -sin_a, 0],
            [ sin_a,  cos_a, 0],
            [ 0,      0,     1]
        ], dtype=torch.float32, device=xyz.device)
        
        # Rotate XYZ values: (3, H, W) -> use einsum for (3,3) @ (3, H, W)
        xyz = torch.einsum('ij,jhw->ihw', R_xyz, xyz)
        
        # 3. Apply the same rotation to all bbox targets
        new_targets = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in targets.items()}
        
        if 'centers' in new_targets:
            c = new_targets['centers']
            R_tgt = torch.tensor([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], 
                                 dtype=torch.float32, device=c.device)
            new_targets['centers'] = c @ R_tgt.T
        
        if 'original_corners' in new_targets:
            corners = new_targets['original_corners']  # (N, 8, 3)
            R_tgt = torch.tensor([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], 
                                 dtype=torch.float32, device=corners.device)
            new_targets['original_corners'] = corners @ R_tgt.T
            
        if 'thetas' in new_targets:
            new_targets['thetas'] = new_targets['thetas'] + angle_rad
        
        return rgb, xyz, new_targets
    
    def _apply_blur(self, rgb):
        """Gaussian blur on RGB channels only."""
        k = self.cfg.blur_kernel_size
        sigma = random.uniform(*self.cfg.blur_sigma)
        return TF.gaussian_blur(rgb, kernel_size=[k, k], sigma=sigma)
    
    def _apply_point_dropout(self, xyz):
        """Drops random circular clusters of points to simulate reflective or dark surfaces."""
        _, H, W = xyz.shape
        xyz = xyz.clone()
        for _ in range(self.cfg.point_dropout_num_clusters):
            cx = random.randint(0, W - 1)
            cy = random.randint(0, H - 1)
            r = self.cfg.point_dropout_cluster_radius
            
            y_grid, x_grid = torch.meshgrid(
                torch.arange(H), torch.arange(W), indexing='ij'
            )
            mask = ((x_grid - cx)**2 + (y_grid - cy)**2) < r**2
            xyz[:, mask] = 0.0
        return xyz
    
    def _apply_color_jitter(self, rgb):
        """Color jitter on RGB channels only."""
        rgb = TF.adjust_brightness(rgb, 1.0 + random.uniform(-self.cfg.jitter_brightness, self.cfg.jitter_brightness))
        rgb = TF.adjust_contrast(rgb, 1.0 + random.uniform(-self.cfg.jitter_contrast, self.cfg.jitter_contrast))
        rgb = TF.adjust_saturation(rgb, 1.0 + random.uniform(-self.cfg.jitter_saturation, self.cfg.jitter_saturation))
        return rgb.clamp(0.0, 1.0)
    
    def _apply_coord_jitter(self, xyz):
        """Adds small Gaussian noise to XYZ channels to simulate calibration error."""
        noise = torch.randn_like(xyz) * self.cfg.coord_jitter_sigma
        return xyz + noise
    
    

class ModelPreprocessing(nn.Module):
    """
    Applies model-specific preprocessing (normalization) using the 
    exact mean and std from the timm model card.
    Only normalizes the RGB channels (0:3). 
    XYZ channels are normalized to [-1, 1] by dividing by a scene_scale.
    """
    
    def __init__(self, model_variant: str = 'convnext_small', xyz_scale: float = 1.0):
        """
        Args:
            model_variant: timm model name string (used to derive mean/std)
            xyz_scale: Max expected XYZ range in meters. Used to normalize XYZ to [-1, 1].
        """
        super().__init__()
        
        # Fetch preprocessing config from timm
        variants = {
            'vit_small': 'vit_small_patch14_dinov2.lvd142m',
            'vit_base': 'vit_base_patch14_dinov2.lvd142m',
            'convnext_tiny': 'convnext_tiny.dinov3_lvd1689m',
            'convnext_small': 'convnext_small.dinov3_lvd1689m',
            'convnext_base': 'convnext_base.dinov3_lvd1689m',
        }
        timm_name = variants.get(model_variant, model_variant)
        timm_model = timm.create_model(timm_name, pretrained=False, num_classes=0)
        data_config = timm.data.resolve_data_config(timm_model.default_cfg)
        
        # Store as buffers for device compatibility (moved with .to(device))
        mean = torch.tensor(data_config['mean']).view(3, 1, 1)
        std = torch.tensor(data_config['std']).view(3, 1, 1)
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)
        self.xyz_scale = xyz_scale
        
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tensor: (B, 6, H, W) or (6, H, W) float tensor
        Returns:
            Preprocessed tensor with RGB normalized and XYZ scaled.
        """
        tensor = tensor.clone()
        
        # Normalize RGB (channels 0:3) using model's mean and std
        tensor[..., :3, :, :] = (tensor[..., :3, :, :] - self.mean) / self.std
        
        # Scale XYZ (channels 3:6) to roughly [-1, 1] range
        tensor[..., 3:, :, :] = tensor[..., 3:, :, :] / self.xyz_scale
        
        return tensor


if __name__ == "__main__":
    import numpy as np
    
    # Quick smoke test
    cfg = AugConfig()
    aug = SceneAugmentations(cfg)
    preprocessor = ModelPreprocessing(model_variant='convnext_small', xyz_scale=1.5)
    
    tensor = torch.rand(6, 224, 224)
    targets = {
        'centers': torch.rand(5, 3),
        'dims': torch.rand(5, 3),
        'thetas': torch.rand(5, 1),
        'original_corners': torch.rand(5, 8, 3),
    }
    
    tensor_aug, targets_aug = aug(tensor, targets)
    print(f"Input shape:  {tensor.shape}")
    print(f"Output shape: {tensor_aug.shape}")
    print(f"Centers pre-aug:  {targets['centers'][0].numpy().round(3)}")
    print(f"Centers post-aug: {targets_aug['centers'][0].numpy().round(3)}")
    
    # Test preprocessing
    batch = tensor_aug.unsqueeze(0)
    batch_preprocessed = preprocessor(batch)
    print(f"\nRGB mean before preprocess: {batch[0, :3].mean():.3f}")
    print(f"RGB mean after preprocess:  {batch_preprocessed[0, :3].mean():.3f}")
    print(f"XYZ max after scaling:      {batch_preprocessed[0, 3:].abs().max():.3f}")
