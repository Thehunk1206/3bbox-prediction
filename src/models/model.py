import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math
import argparse
from pathlib import Path
from typing import Optional
import urllib.request
from src.extensions.threedetr_ext.pointnet2 import PointnetSAModuleVotes, points_from_organized_xyz


# ─── Building Blocks ──────────────────────────────────────────────────────────

def make_conv(in_ch: int, out_ch: int, k: int = 1, s: int = 1, p: int = None,
              depthwise: bool = False) -> nn.Module:
    """
    Factory that returns either:
      - Standard Conv2d (depthwise=False)
      - Depthwise Separable Conv (depthwise=True):
            depthwise 3x3 (groups=in_ch) → pointwise 1x1
          ~8-9× fewer parameters than a standard 3x3 conv.

    Note: For 1x1 convolutions (k=1), depthwise mode falls back to standard
    conv automatically since a 1x1 depthwise has no benefit.
    """
    if p is None:
        p = k // 2
    if depthwise and k > 1:
        return nn.Sequential(
            # Depthwise: each input channel convolved independently
            nn.Conv2d(in_ch, in_ch, k, s, p, groups=in_ch, bias=False),
            # Pointwise: mix information across channels
            nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
        )
    return nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)


def _num_groups(ch: int) -> int:
    """Return a valid GroupNorm group count (max 32, must divide ch evenly)."""
    g = min(32, ch)
    while ch % g != 0 and g > 1:
        g -= 1
    return g


def _resolve_ckpt_path(path_or_url: str) -> Path:
    """Resolve local path, downloading URL checkpoints into ~/.cache/pointmae."""
    p = Path(path_or_url)
    if p.exists():
        return p
    if path_or_url.startswith(("http://", "https://")):
        cache_dir = Path.home() / ".cache" / "pointmae"
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_path = cache_dir / Path(path_or_url).name
        if not local_path.exists():
            urllib.request.urlretrieve(path_or_url, local_path)
        return local_path
    raise FileNotFoundError(f"PointMAE checkpoint not found: {path_or_url}")


class ConvBnAct(nn.Module):
    """
    Conv (or DepthwiseSep) → GroupNorm → SiLU block.

    Args:
        in_ch, out_ch : channel dimensions
        k             : kernel size (default 1)
        s             : stride (default 1)
        depthwise     : use depthwise-separable conv for k>1 (default False)
    """
    def __init__(self, in_ch: int, out_ch: int, k: int = 1, s: int = 1,
                 depthwise: bool = False):
        super().__init__()
        self.block = nn.Sequential(
            make_conv(in_ch, out_ch, k=k, s=s, depthwise=depthwise),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Bottleneck(nn.Module):
    """
    1×1 → 3×3 bottleneck with optional residual.
    The 3×3 conv respects the `depthwise` flag.
    """
    def __init__(self, in_ch: int, out_ch: int, shortcut: bool = True,
                 depthwise: bool = False):
        super().__init__()
        self.cv1 = ConvBnAct(in_ch, out_ch, k=1)
        self.cv2 = ConvBnAct(out_ch, out_ch, k=3, depthwise=depthwise)
        self.shortcut = shortcut and (in_ch == out_ch)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.shortcut else y


class C2f(nn.Module):
    """
    YOLOv11-style C2f (Cross Stage Partial with 2 convolutions).

    Splits input into two streams:
      - Passthrough stream  (mid channels)
      - Processing stream   (mid channels → n Bottleneck blocks)
    Concatenates all intermediate outputs for rich gradient flow.

    Channel accounting:
        cv1:    in_ch → out_ch
        split:  out_ch → [mid, mid]  where mid = out_ch // 2
        concat: passthrough(mid) + n × bottleneck_out(mid) = mid*(n+1)
        cv2:    mid*(n+1) → out_ch

    Args:
        depthwise: propagated into every Bottleneck block's 3×3 conv
    """
    def __init__(self, in_ch: int, out_ch: int, n: int = 1,
                 shortcut: bool = True, depthwise: bool = False):
        super().__init__()
        self.mid = out_ch // 2
        self.cv1 = ConvBnAct(in_ch, out_ch, k=1)
        self.cv2 = ConvBnAct(self.mid * (n + 1), out_ch, k=1)
        self.bottlenecks = nn.ModuleList(
            [Bottleneck(self.mid, self.mid, shortcut, depthwise) for _ in range(n)]
        )

    def forward(self, x):
        passthrough, stream = self.cv1(x).chunk(2, dim=1)
        outputs = [passthrough]
        for bn in self.bottlenecks:
            stream = bn(stream)
            outputs.append(stream)
        return self.cv2(torch.cat(outputs, dim=1))


# ─── PA-FPN Neck ──────────────────────────────────────────────────────────────

class PAFPN(nn.Module):
    """
    Path Aggregation Feature Pyramid Network — YOLOv11 style.

    Takes 4-scale backbone features [C2, C3, C4, C5] and produces a single
    high-resolution fused map N2 at 1/4 of the input resolution.

    Top-down (FPN):
        P5 = lateral(C5)
        P4 = C2f(lateral(C4) + upsample(P5))
        P3 = C2f(lateral(C3) + upsample(P4))
        P2 = C2f(lateral(C2) + upsample(P3))   ← finest (e.g. 56×56)

    Bottom-up (PAN):
        N2 = P2
        N3 = C2f(P3 + downsample(N2))
        N4 = C2f(P4 + downsample(N3))

    Output: N2 — finest level, enriched by both paths.

    Args:
        in_channels_list : [C2_ch, C3_ch, C4_ch, C5_ch]
        out_ch           : unified channel width (controlled by scale)
        n_blocks         : C2f bottleneck depth (controlled by scale)
        depthwise        : use depthwise-separable convs in C2f blocks
    """
    def __init__(self, in_channels_list: list, out_ch: int = 256,
                 n_blocks: int = 2, depthwise: bool = False):
        super().__init__()
        c2_ch, c3_ch, c4_ch, c5_ch = in_channels_list
        dw = depthwise

        # ── Lateral projections (1×1, no depthwise benefit here) ─────────────
        self.lat5 = ConvBnAct(c5_ch, out_ch, k=1)
        self.lat4 = ConvBnAct(c4_ch, out_ch, k=1)
        self.lat3 = ConvBnAct(c3_ch, out_ch, k=1)
        self.lat2 = ConvBnAct(c2_ch, out_ch, k=1)

        # ── Top-down fusion ───────────────────────────────────────────────────
        self.td_c2f_4 = C2f(out_ch * 2, out_ch, n=n_blocks, depthwise=dw)
        self.td_c2f_3 = C2f(out_ch * 2, out_ch, n=n_blocks, depthwise=dw)
        self.td_c2f_2 = C2f(out_ch * 2, out_ch, n=n_blocks, depthwise=dw)

        # ── Bottom-up (PAN) fusion ────────────────────────────────────────────
        # Stride-2 downsampling respects depthwise flag
        self.down3  = ConvBnAct(out_ch, out_ch, k=3, s=2, depthwise=dw)
        self.bu_c2f_3 = C2f(out_ch * 2, out_ch, n=n_blocks, depthwise=dw)
        self.down4  = ConvBnAct(out_ch, out_ch, k=3, s=2, depthwise=dw)
        self.bu_c2f_4 = C2f(out_ch * 2, out_ch, n=n_blocks, depthwise=dw)

    def forward(self, features: list) -> torch.Tensor:
        c2, c3, c4, c5 = features

        # Top-down
        p5 = self.lat5(c5)
        p4 = self.td_c2f_4(torch.cat([self.lat4(c4),
                                       F.interpolate(p5, size=c4.shape[-2:], mode='nearest')], dim=1))
        p3 = self.td_c2f_3(torch.cat([self.lat3(c3),
                                       F.interpolate(p4, size=c3.shape[-2:], mode='nearest')], dim=1))
        p2 = self.td_c2f_2(torch.cat([self.lat2(c2),
                                       F.interpolate(p3, size=c2.shape[-2:], mode='nearest')], dim=1))

        # Bottom-up (PAN)
        n2 = p2
        d3 = self.down3(n2)
        if d3.shape[-2:] != p3.shape[-2:]:
            d3 = F.interpolate(d3, size=p3.shape[-2:], mode='nearest')
        n3 = self.bu_c2f_3(torch.cat([d3, p3], dim=1))

        d4 = self.down4(n3)
        if d4.shape[-2:] != p4.shape[-2:]:
            d4 = F.interpolate(d4, size=p4.shape[-2:], mode='nearest')
        n4 = self.bu_c2f_4(torch.cat([d4, p4], dim=1))  # noqa: F841

        return n2   # finest fused feature at 1/4 resolution


# ─── ViT Upsampling Neck ──────────────────────────────────────────────────────

class ViTUpsampleNeck(nn.Module):
    """
    Simple neck for ViT (DINOv2) backbones which produce a single-scale grid.
    Uses Transposed Convolutions to reach 1/4 input resolution.

    Args:
        depthwise: use depthwise-separable convs in the refinement step
    """
    def __init__(self, in_ch: int, out_ch: int, num_upsample: int = 1,
                 depthwise: bool = False):
        super().__init__()
        layers = []
        curr_ch = in_ch
        for _ in range(num_upsample):
            next_ch = max(curr_ch // 2, out_ch)
            layers.extend([
                nn.ConvTranspose2d(curr_ch, next_ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.GroupNorm(_num_groups(next_ch), next_ch),
                nn.SiLU(inplace=True),
            ])
            curr_ch = next_ch

        # Final channel projection + optional depthwise refinement
        if curr_ch != out_ch:
            layers.append(ConvBnAct(curr_ch, out_ch, k=1))
        # One extra 3×3 refinement conv respecting depthwise flag
        layers.append(ConvBnAct(out_ch, out_ch, k=3, depthwise=depthwise))

        self.neck = nn.Sequential(*layers)

    def forward(self, x):
        return self.neck(x)


class PointMAEEncoder(nn.Module):
    """Point-MAE Encoder module (copied architecture from Point-MAE code)."""

    def __init__(self, encoder_channel: int):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1),
        )

    def forward(self, point_groups: torch.Tensor) -> torch.Tensor:
        # point_groups: (B, G, N, 3)
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        feature = self.first_conv(point_groups.transpose(2, 1))
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
        feature = self.second_conv(feature)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]
        return feature_global.reshape(bs, g, self.encoder_channel)


class PointMAEMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PointMAEAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj_drop(self.proj(x))
        return x


class PointMAEBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_scale=None, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PointMAEAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = PointMAEMlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PointMAETransformerEncoder(nn.Module):
    def __init__(self, embed_dim=384, depth=12, num_heads=6):
        super().__init__()
        self.blocks = nn.ModuleList([
            PointMAEBlock(dim=embed_dim, num_heads=num_heads) for _ in range(depth)
        ])

    def forward(self, x, pos):
        for block in self.blocks:
            x = block(x + pos)
        return x


class PointMAEFeatureEncoder(nn.Module):
    """
    Point-MAE branch used for fusion:
    MAE_encoder = Encoder + pos_embed + TransformerEncoder + norm
    """

    def __init__(
        self,
        out_ch: int,
        trans_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        token_grid: int = 16,
        group_size: int = 32,
    ):
        super().__init__()
        self.token_grid = token_grid
        self.group_size = max(1, int(group_size))
        self.group_side = max(1, int(math.ceil(self.group_size ** 0.5)))
        self.export_safe = False
        self.MAE_encoder = nn.Module()
        self.MAE_encoder.encoder = PointMAEEncoder(encoder_channel=trans_dim)
        self.MAE_encoder.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, trans_dim),
        )
        self.MAE_encoder.blocks = PointMAETransformerEncoder(
            embed_dim=trans_dim, depth=depth, num_heads=num_heads
        )
        self.MAE_encoder.norm = nn.LayerNorm(trans_dim)
        self.out_proj = nn.Sequential(
            nn.Conv2d(trans_dim, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    @staticmethod
    def _normalize_xyz_unit_sphere(xyz: torch.Tensor) -> torch.Tensor:
        """
        Point-MAE style point-cloud normalization:
        1) subtract centroid
        2) divide by max radial distance
        """
        b, _, h, w = xyz.shape
        pts = xyz.flatten(2).transpose(1, 2)  # (B, N, 3)
        centroid = pts.mean(dim=1, keepdim=True)
        pts = pts - centroid
        radius = torch.linalg.norm(pts, dim=-1).amax(dim=1, keepdim=True).clamp(min=1e-6)
        pts = pts / radius.unsqueeze(-1)
        return pts.transpose(1, 2).reshape(b, 3, h, w)

    def _group_from_organized_pc(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build Point-MAE style local groups from organized point cloud without KNN-CUDA.
        We pool to a fine grid and fold local cells into per-token neighborhoods.
        """
        b, _, _, _ = xyz.shape
        fine_h = self.token_grid * self.group_side
        fine_w = self.token_grid * self.group_side

        if self.export_safe:
            # Export-safe downsample path for ONNX/TensorRT conversion.
            pooled = F.interpolate(xyz, size=(fine_h, fine_w), mode="bilinear", align_corners=False)
        else:
            pooled = F.adaptive_avg_pool2d(xyz, (fine_h, fine_w))
        pooled = pooled.view(
            b, 3,
            self.token_grid, self.group_side,
            self.token_grid, self.group_side
        )
        pooled = pooled.permute(0, 2, 4, 3, 5, 1).contiguous()
        neighborhood = pooled.view(b, self.token_grid * self.token_grid, -1, 3)

        if neighborhood.shape[2] > self.group_size:
            neighborhood = neighborhood[:, :, :self.group_size, :]

        center = neighborhood.mean(dim=2)
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center

    def forward(self, xyz: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        b, _, _, _ = xyz.shape
        xyz = self._normalize_xyz_unit_sphere(xyz)
        neigh, center = self._group_from_organized_pc(xyz)
        tok = self.MAE_encoder.encoder(neigh)
        pos = self.MAE_encoder.pos_embed(center)
        tok = self.MAE_encoder.blocks(tok, pos)
        tok = self.MAE_encoder.norm(tok)

        feat = tok.transpose(1, 2).reshape(b, -1, self.token_grid, self.token_grid)
        feat = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
        return self.out_proj(feat)

    def load_pretrained(self, path_or_url: str) -> tuple[int, int]:
        """Load official Point-MAE checkpoint weights into MAE_encoder.*."""
        ckpt_path = _resolve_ckpt_path(path_or_url)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "base_model" not in ckpt:
            raise RuntimeError("Unsupported Point-MAE checkpoint format.")

        state = ckpt["base_model"]
        own = self.state_dict()
        filtered = {}
        for k, v in state.items():
            key = k.replace("module.", "")
            if key in own and own[key].shape == v.shape:
                filtered[key] = v
        self.load_state_dict(filtered, strict=False)
        return len(filtered), len(own)


class PointImageFusion(nn.Module):
    """Late fusion block for image neck features and PointMAE features."""

    def __init__(self, ch: int, depthwise: bool = False):
        super().__init__()
        self.fuse = nn.Sequential(
            ConvBnAct(ch * 2, ch, k=1),
            ConvBnAct(ch, ch, k=3, depthwise=depthwise),
        )

    def forward(self, image_feat: torch.Tensor, point_feat: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([image_feat, point_feat], dim=1))


class PointNet2FeatureEncoder(nn.Module):
    """PointNet2-based feature extractor for organized point clouds."""

    def __init__(
        self,
        out_ch: int,
        npoints: int = 2048,
        pre_sample: int = 8192,
        sampling: str = "random",
        radius: float = 0.2,
        nsample: int = 64,
        feature_dim: int = 256,
    ):
        super().__init__()
        self.npoints = int(npoints)
        self.pre_sample = int(pre_sample)
        self.sampling = sampling
        self.sa = PointnetSAModuleVotes(
            mlp=[0, 64, 128, feature_dim],
            npoint=self.npoints,
            radius=radius,
            nsample=nsample,
            normalize_xyz=True,
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(feature_dim, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def load_pretrained_3detr(self, ckpt_path: str) -> tuple[int, int]:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = None
        if isinstance(ckpt, dict):
            for k in ["model", "model_state_dict", "state_dict", "net"]:
                if k in ckpt and isinstance(ckpt[k], dict):
                    state = ckpt[k]
                    break
        if state is None:
            state = ckpt if isinstance(ckpt, dict) else {}

        own = self.state_dict()
        filtered = {}
        for k, v in state.items():
            key = k[7:] if k.startswith("module.") else k
            if not key.startswith("pre_encoder."):
                continue
            mapped = key.replace("pre_encoder.", "sa.")
            if mapped in own and own[mapped].shape == v.shape:
                filtered[mapped] = v
        self.load_state_dict(filtered, strict=False)
        return len(filtered), len(own)

    def _assign_to_grid(self, query_xyz: torch.Tensor, src_xyz: torch.Tensor, src_feat: torch.Tensor) -> torch.Tensor:
        # query_xyz: (B, Q, 3), src_xyz: (B, N, 3), src_feat: (B, N, C)
        b, q, _ = query_xyz.shape
        c = src_feat.shape[-1]
        out = []
        chunk = 2048
        for bi in range(b):
            qxyz = query_xyz[bi]
            sxyz = src_xyz[bi]
            sfeat = src_feat[bi]
            feat_q = torch.empty((q, c), device=qxyz.device, dtype=sfeat.dtype)
            for start in range(0, q, chunk):
                end = min(start + chunk, q)
                dist = torch.cdist(qxyz[start:end], sxyz, p=2)
                nn_idx = dist.argmin(dim=1)
                feat_q[start:end] = sfeat[nn_idx]
            out.append(feat_q)
        return torch.stack(out, dim=0)

    def forward(self, xyz: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        b, _, _, _ = xyz.shape
        points = points_from_organized_xyz(
            xyz,
            npoints=self.npoints,
            pre_sample=self.pre_sample,
            sampling=self.sampling,
        )
        src_xyz, src_feat, _ = self.sa(points, features=None)
        src_feat = src_feat.transpose(1, 2).contiguous()  # (B, N, C)

        query = F.adaptive_avg_pool2d(xyz, target_hw).permute(0, 2, 3, 1).reshape(b, -1, 3)
        feat_q = self._assign_to_grid(query, src_xyz, src_feat)  # (B, Q, C)
        feat_map = feat_q.transpose(1, 2).reshape(b, -1, target_hw[0], target_hw[1])
        return self.out_proj(feat_map)


# ─── Detection Head ───────────────────────────────────────────────────────────

class Center3DHead(nn.Module):
    """
    3×3 + 1×1 detection head, always at 1/4 input resolution.

    Output channels (9):
        0   — heatmap logit        (sigmoid → objectness score)
        1-2 — sub-pixel XY offset  (fractional grid-cell correction)
        3   — depth Z              (world-space, centred)
        4-6 — log-space dims       (log l, log w, log h)
        7-8 — orientation          (sin θ, cos θ)

    Args:
        depthwise: use depthwise-separable conv for the 3×3 layer
    """
    def __init__(self, in_ch: int, mid_ch: int = 128, depthwise: bool = False):
        super().__init__()
        self.head = nn.Sequential(
            ConvBnAct(in_ch, mid_ch, k=3, depthwise=depthwise),
            nn.Conv2d(mid_ch, 9, kernel_size=1),   # final 1×1 is always standard
        )

    def forward(self, x):
        return self.head(x)


# ─── Model Scaling Configuration ─────────────────────────────────────────────

SCALING_CONFIG = {
    #         fpn_ch   n_blocks   head_mid
    'small':  {'fpn_channels': 128,  'n_blocks': 1, 'head_mid_ch': 64},
    'base':   {'fpn_channels': 256,  'n_blocks': 2, 'head_mid_ch': 128},
    'large':  {'fpn_channels': 512,  'n_blocks': 3, 'head_mid_ch': 256},
}


# ─── Full Detector ────────────────────────────────────────────────────────────

class Center3DDetector(nn.Module):
    """
    Multi-modal 3D Detector: RGB image backbone + Point-MAE point branch fusion.

    ConvNeXt path:
        features_only → [C2, C3, C4, C5] → PAFPN → N2 (1/4 res) → head

    ViT (DINOv2) path:
        forward_features → reshape → ViTUpsampleNeck → (1/4 res) → head

    Args:
        model_name  : timm model string
        pretrained  : load pretrained backbone weights
        input_size  : spatial resolution fed to the backbone
        scale       : 'small' | 'base' | 'large'  — controls neck/head width & depth
        depthwise   : use depthwise-separable convs in neck & head (saves params/FLOPs)
    """
    def __init__(self, model_name: str, pretrained: bool = True,
                 input_size: int = 224, scale: str = 'base',
                 depthwise: bool = False,
                 use_pointmae_fusion: bool = False,
                 pointmae_ckpt: Optional[str] = None,
                 pointmae_token_dim: int = 384,
                 pointmae_layers: int = 12,
                 pointmae_heads: int = 6,
                 pointmae_group_size: int = 32,
                 use_pointnet2_fusion: bool = False,
                 pointnet2_ckpt: Optional[str] = None,
                 pointnet2_npoints: int = 2048,
                 pointnet2_pre_sample: int = 8192,
                 pointnet2_sampling: str = "random",
                 pointnet2_radius: float = 0.2,
                 pointnet2_nsample: int = 64,
                 pointnet2_feature_dim: int = 256,
                 use_depth_supervision: bool = False):
        super().__init__()
        self.model_name  = model_name
        self.is_vit      = 'vit' in model_name
        self.input_size  = input_size
        self.depthwise   = depthwise
        self.use_pointmae_fusion = use_pointmae_fusion
        self.use_pointnet2_fusion = use_pointnet2_fusion
        self.use_depth_supervision = use_depth_supervision

        # Resolve scale params
        s = SCALING_CONFIG.get(scale, SCALING_CONFIG['base'])
        self.fpn_channels = s['fpn_channels']
        self.n_blocks     = s['n_blocks']
        self.head_mid_ch  = s['head_mid_ch']

        if self.is_vit:
            self._build_vit(model_name, pretrained)
        else:
            self._build_convnext(model_name, pretrained)

        if self.use_pointnet2_fusion:
            self.point_encoder = PointNet2FeatureEncoder(
                out_ch=self.fpn_channels,
                npoints=pointnet2_npoints,
                pre_sample=pointnet2_pre_sample,
                sampling=pointnet2_sampling,
                radius=pointnet2_radius,
                nsample=pointnet2_nsample,
                feature_dim=pointnet2_feature_dim,
            )
            self.fusion = PointImageFusion(self.fpn_channels, depthwise=depthwise)
            if pointnet2_ckpt:
                try:
                    loaded, total = self.point_encoder.load_pretrained_3detr(pointnet2_ckpt)
                    print(f"[PointNet2] Loaded {loaded}/{total} tensors from {pointnet2_ckpt}")
                except Exception as exc:
                    print(f"[PointNet2] Could not load checkpoint '{pointnet2_ckpt}': {exc}")
        elif self.use_pointmae_fusion:
            self.point_encoder = PointMAEFeatureEncoder(
                out_ch=self.fpn_channels,
                trans_dim=pointmae_token_dim,
                depth=pointmae_layers,
                num_heads=pointmae_heads,
                group_size=pointmae_group_size,
            )
            self.fusion = PointImageFusion(self.fpn_channels, depthwise=depthwise)
            if pointmae_ckpt:
                try:
                    loaded, total = self.point_encoder.load_pretrained(pointmae_ckpt)
                    print(f"[PointMAE] Loaded {loaded}/{total} compatible tensors from {pointmae_ckpt}")
                except Exception as exc:
                    print(f"[PointMAE] Could not load checkpoint '{pointmae_ckpt}': {exc}")

        self.head = Center3DHead(self.fpn_channels,
                                 mid_ch=self.head_mid_ch,
                                 depthwise=depthwise)
        if self.use_depth_supervision:
            self.depth_head = nn.Sequential(
                ConvBnAct(self.fpn_channels, self.head_mid_ch, k=3, depthwise=depthwise),
                nn.Conv2d(self.head_mid_ch, 1, kernel_size=1),
            )

    # ── ConvNeXt ──────────────────────────────────────────────────────────────

    def _build_convnext(self, model_name, pretrained):
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained,
            features_only=True, out_indices=(0, 1, 2, 3),
        )
        with torch.no_grad():
            feats = self.backbone(torch.zeros(1, 3, self.input_size, self.input_size))
            ch_list = [f.shape[1] for f in feats]
        self.neck = PAFPN(ch_list, out_ch=self.fpn_channels,
                          n_blocks=self.n_blocks, depthwise=self.depthwise)

    @staticmethod
    def _split_rgb_xyz(x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if x.shape[1] >= 6:
            return x[:, :3], x[:, 3:6]
        if x.shape[1] == 3:
            return x, None
        raise ValueError(f"Expected 3 or 6 channels, got {x.shape[1]}.")

    def _forward_convnext(self, x):
        rgb, xyz = self._split_rgb_xyz(x)
        feat = self.neck(self.backbone(rgb))
        if (self.use_pointnet2_fusion or self.use_pointmae_fusion) and xyz is not None:
            point_feat = self.point_encoder(xyz, feat.shape[-2:])
            feat = self.fusion(feat, point_feat)
        pred = self.head(feat)
        if self.use_depth_supervision:
            depth = self.depth_head(feat)
            return {"pred": pred, "depth_map": depth}
        return pred

    # ── ViT ───────────────────────────────────────────────────────────────────

    def _build_vit(self, model_name, pretrained):
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained,
            num_classes=0, dynamic_img_size=True,
        )
        with torch.no_grad():
            feat = self._vit_spatial(torch.zeros(1, 3, self.input_size, self.input_size))
            vit_ch, vit_sz = feat.shape[1], feat.shape[-1]
        target_sz    = self.input_size // 4
        num_upsample = max(0, round(math.log2(target_sz / vit_sz)))
        self.neck = ViTUpsampleNeck(vit_ch, self.fpn_channels,
                                    num_upsample, depthwise=self.depthwise)

    def _vit_spatial(self, x) -> torch.Tensor:
        """forward_features → drop prefix tokens → reshape to (B, C, H, W)."""
        feat = self.backbone.forward_features(x)
        n_prefix = getattr(self.backbone, 'num_prefix_tokens', 1)
        feat = feat[:, n_prefix:]
        b, n, c = feat.shape
        g = int(math.sqrt(n))
        return feat.transpose(1, 2).reshape(b, c, g, g)

    def _forward_vit(self, x):
        rgb, xyz = self._split_rgb_xyz(x)
        feat = self.neck(self._vit_spatial(rgb))
        if (self.use_pointnet2_fusion or self.use_pointmae_fusion) and xyz is not None:
            point_feat = self.point_encoder(xyz, feat.shape[-2:])
            feat = self.fusion(feat, point_feat)
        pred = self.head(feat)
        if self.use_depth_supervision:
            depth = self.depth_head(feat)
            return {"pred": pred, "depth_map": depth}
        return pred

    # ── Unified forward ───────────────────────────────────────────────────────

    def forward(self, x):
        return self._forward_vit(x) if self.is_vit else self._forward_convnext(x)


# ─── Factory ──────────────────────────────────────────────────────────────────

def get_model(variant: str = 'convnext_small', pretrained: bool = True,
              scale: str = 'base', depthwise: bool = False,
              use_pointmae_fusion: bool = False,
              pointmae_ckpt: Optional[str] = None,
              pointmae_token_dim: int = 384,
              pointmae_layers: int = 12,
              pointmae_heads: int = 6,
              pointmae_group_size: int = 32,
              use_pointnet2_fusion: bool = False,
              pointnet2_ckpt: Optional[str] = None,
              pointnet2_npoints: int = 2048,
              pointnet2_pre_sample: int = 8192,
              pointnet2_sampling: str = "random",
              pointnet2_radius: float = 0.2,
              pointnet2_nsample: int = 64,
              pointnet2_feature_dim: int = 256,
              use_depth_supervision: bool = False) -> Center3DDetector:
    """
    Factory for Center3DDetector.

    Args:
        variant   : backbone — 'convnext_small' | 'convnext_base' | 'vit_small' | 'vit_base'
        pretrained: load backbone pretrained weights
        scale     : neck/head size — 'small' | 'base' | 'large'
        depthwise : use depthwise-separable convs in neck & head

    Scaling table:
        scale    fpn_channels  n_blocks  head_mid_ch
        ───────  ────────────  ────────  ───────────
        small         128         1          64
        base          256         2         128      ← default
        large         512         3         256

    Returns:
        Center3DDetector
    """
    backbones = {
        'vit_small':      {'name': 'vit_small_patch14_dinov2.lvd142m', 'size': 518},
        'vit_base':       {'name': 'vit_base_patch14_dinov2.lvd142m',  'size': 518},
        'convnext_small': {'name': 'convnext_small.dinov3_lvd1689m',   'size': 640},
        'convnext_base':  {'name': 'convnext_base.dinov3_lvd1689m',    'size': 640},
        'convnext_tiny':  {'name': 'convnext_tiny.dinov3_lvd1689m',    'size': 420}
    }
    cfg = backbones[variant]
    return Center3DDetector(
        cfg['name'], pretrained=pretrained,
        input_size=cfg['size'], scale=scale, depthwise=depthwise,
        use_pointmae_fusion=use_pointmae_fusion,
        pointmae_ckpt=pointmae_ckpt,
        pointmae_token_dim=pointmae_token_dim,
        pointmae_layers=pointmae_layers,
        pointmae_heads=pointmae_heads,
        pointmae_group_size=pointmae_group_size,
        use_pointnet2_fusion=use_pointnet2_fusion,
        pointnet2_ckpt=pointnet2_ckpt,
        pointnet2_npoints=pointnet2_npoints,
        pointnet2_pre_sample=pointnet2_pre_sample,
        pointnet2_sampling=pointnet2_sampling,
        pointnet2_radius=pointnet2_radius,
        pointnet2_nsample=pointnet2_nsample,
        pointnet2_feature_dim=pointnet2_feature_dim,
        use_depth_supervision=use_depth_supervision,
    )


# ─── Self-test ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant',   choices=['convnext_tiny', 'convnext_small', 'convnext_base', 'vit_small', 'vit_base'],
                        default='convnext_small')
    parser.add_argument('--scale',     choices=['small', 'base', 'large'], default='base')
    parser.add_argument('--depthwise', action='store_true', help='Use depthwise-separable convs in neck/head')
    parser.add_argument('--pretrained', action='store_true')
    parser.add_argument('--pointmae', action='store_true', help='Enable PointMAE-style point-cloud fusion')
    parser.add_argument('--pointmae_ckpt', type=str, default='', help='Local path or URL to PointMAE checkpoint')
    parser.add_argument('--pointmae_group_size', type=int, default=32, help='PointMAE local group size')
    args = parser.parse_args()

    print(f"\n{'='*58}")
    print(f"  Variant:   {args.variant}")
    print(f"  Scale:     {args.scale}")
    print(f"  Depthwise: {args.depthwise}")
    print(f"  Pretrained:{args.pretrained}")
    print(f"{'='*58}\n")

    model = get_model(
        variant=args.variant,
        pretrained=args.pretrained,
        scale=args.scale,
        depthwise=args.depthwise,
        use_pointmae_fusion=args.pointmae,
        pointmae_ckpt=(args.pointmae_ckpt or None),
        pointmae_group_size=args.pointmae_group_size,
    )

    def count(m): return sum(p.numel() for p in m.parameters())

    total     = count(model)
    neck_p    = count(model.neck)
    head_p    = count(model.head)
    backbone_p= count(model.backbone)

    print(f"{'Backbone params:':25s} {backbone_p:>12,}")
    print(f"{'Neck params:':25s} {neck_p:>12,}")
    print(f"{'Head params:':25s} {head_p:>12,}")
    print(f"{'─'*38}")
    print(f"{'Total params:':25s} {total:>12,}")

    x   = torch.randn(2, 6, model.input_size, model.input_size)
    out = model(x)
    stride = model.input_size // out.shape[-1]
    print(f"\nInput : {tuple(x.shape)}")
    print(f"Output: {tuple(out.shape)}  (stride 1/{stride})")
    assert out.shape[1] == 9, "Head must output 9 channels"
    print("\nSelf-test passed ✓")
