import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.data.dataset import BoundingBox3DDataset
from src.models.model import PointMAEFeatureEncoder


def to_rgb_image(t: torch.Tensor) -> torch.Tensor:
    x = t.detach().cpu().clamp(0.0, 1.0)
    return x.permute(1, 2, 0)


def normalize_map(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().cpu().float()
    mn = x.min()
    mx = x.max()
    if (mx - mn) < 1e-8:
        return torch.zeros_like(x)
    return (x - mn) / (mx - mn)


def pca_feature_rgb(feat_chw: torch.Tensor) -> torch.Tensor:
    """
    Project CxHxW feature map to pseudo-RGB using PCA.
    Returns HxWx3 in [0, 1].
    """
    c, h, w = feat_chw.shape
    x = feat_chw.permute(1, 2, 0).reshape(-1, c).float()
    x = x - x.mean(dim=0, keepdim=True)

    if c < 3:
        pad = torch.zeros((x.shape[0], 3 - c), dtype=x.dtype)
        x3 = torch.cat([x, pad], dim=1)
    else:
        _, _, v = torch.pca_lowrank(x, q=3, center=False)
        x3 = x @ v[:, :3]

    for i in range(3):
        ch = x3[:, i]
        mn = ch.min()
        mx = ch.max()
        if (mx - mn) > 1e-8:
            x3[:, i] = (ch - mn) / (mx - mn)
        else:
            x3[:, i] = 0.0

    return x3.reshape(h, w, 3).clamp(0.0, 1.0)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Visualize Point-MAE encoder features")
    parser.add_argument("--data_dir", type=str, default="dl_challenge")
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=420)
    parser.add_argument("--xyz_scale", type=float, default=0.5)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth",
    )
    parser.add_argument("--token_dim", type=int, default=384)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--token_grid", type=int, default=16)
    parser.add_argument("--out_ch", type=int, default=128)
    parser.add_argument("--feature_stage", type=str, default="encoder", choices=["encoder", "out_proj"])
    parser.add_argument("--out_dir", type=str, default="experiments/pointmae_feature_vis")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = BoundingBox3DDataset(args.data_dir, image_size=(args.image_size, args.image_size))
    if len(ds) == 0:
        raise RuntimeError(f"Dataset is empty: {args.data_dir}")
    idx = max(0, min(args.sample_idx, len(ds) - 1))
    sample, _ = ds[idx]  # (6, H, W)

    rgb = sample[:3]
    xyz = sample[3:6] / args.xyz_scale
    xyz_b = xyz.unsqueeze(0)

    encoder = PointMAEFeatureEncoder(
        out_ch=args.out_ch,
        trans_dim=args.token_dim,
        depth=args.layers,
        num_heads=args.heads,
        token_grid=args.token_grid,
        group_size=args.group_size,
    ).eval()

    loaded, total = encoder.load_pretrained(args.checkpoint)
    target_hw = (args.image_size // 4, args.image_size // 4)

    xyz_normed = encoder._normalize_xyz_unit_sphere(xyz_b)
    neigh, center = encoder._group_from_organized_pc(xyz_normed)  # (1, G, M, 3), (1, G, 3)
    tok0 = encoder.MAE_encoder.encoder(neigh)                # (1, G, C)
    pos = encoder.MAE_encoder.pos_embed(center)              # (1, G, C)
    tok = encoder.MAE_encoder.blocks(tok0, pos)              # (1, G, C)
    tok = encoder.MAE_encoder.norm(tok)                      # (1, G, C)

    token_norm = tok.norm(dim=-1).reshape(args.token_grid, args.token_grid).cpu()
    feat_16 = tok.transpose(1, 2).reshape(1, args.token_dim, args.token_grid, args.token_grid)
    feat_up = F.interpolate(feat_16, size=target_hw, mode="bilinear", align_corners=False)
    feat_encoder = feat_up.squeeze(0).cpu()                  # (C_token, H/4, W/4)
    feat_out_proj = encoder.out_proj(feat_up).squeeze(0).cpu()  # (C_out, H/4, W/4)

    if args.feature_stage == "encoder":
        feat_map = feat_encoder
    else:
        feat_map = feat_out_proj

    mean_map = feat_map.mean(dim=0)
    std_map = feat_map.std(dim=0)
    pca_rgb = pca_feature_rgb(feat_map)

    xyz_norm = torch.linalg.norm(xyz, dim=0)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.reshape(2, 3)

    axes[0, 0].imshow(to_rgb_image(rgb))
    axes[0, 0].set_title("RGB Input")
    axes[0, 0].axis("off")

    im = axes[0, 1].imshow(normalize_map(xyz_norm), cmap="viridis")
    axes[0, 1].set_title("XYZ Norm Map")
    axes[0, 1].axis("off")
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im = axes[0, 2].imshow(normalize_map(token_norm), cmap="magma")
    axes[0, 2].set_title(f"Token Norm ({args.token_grid}x{args.token_grid})")
    axes[0, 2].axis("off")
    fig.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im = axes[1, 0].imshow(normalize_map(mean_map), cmap="inferno")
    axes[1, 0].set_title(f"Feature Mean Map ({args.feature_stage})")
    axes[1, 0].axis("off")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im = axes[1, 1].imshow(normalize_map(std_map), cmap="plasma")
    axes[1, 1].set_title(f"Feature Std Map ({args.feature_stage})")
    axes[1, 1].axis("off")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    axes[1, 2].imshow(pca_rgb)
    axes[1, 2].set_title(f"Feature PCA RGB ({args.feature_stage})")
    axes[1, 2].axis("off")

    fig.suptitle(
        f"Point-MAE Feature Visualization | sample={idx} | stage={args.feature_stage} | loaded={loaded}/{total}",
        fontsize=12,
    )
    fig.tight_layout()

    plot_path = out_dir / f"pointmae_features_{args.feature_stage}_sample_{idx}.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    tensor_dump_path = out_dir / f"pointmae_features_{args.feature_stage}_sample_{idx}.pt"
    torch.save(
        {
            "token_norm": token_norm,
            "feature_map": feat_map,
            "feature_encoder": feat_encoder,
            "feature_out_proj": feat_out_proj,
            "feature_stage": args.feature_stage,
            "mean_map": mean_map,
            "std_map": std_map,
            "pca_rgb": pca_rgb,
            "loaded_tensors": loaded,
            "total_tensors": total,
            "target_hw": target_hw,
        },
        tensor_dump_path,
    )

    print(f"[PointMAE Vis] Saved plot: {plot_path}")
    print(f"[PointMAE Vis] Saved tensors: {tensor_dump_path}")
    print(f"[PointMAE Vis] Checkpoint load: {loaded}/{total}")
    print(f"[PointMAE Vis] Input xyz: {tuple(xyz_b.shape)} | {args.feature_stage} feature: {tuple(feat_map.shape)}")


if __name__ == "__main__":
    main()
