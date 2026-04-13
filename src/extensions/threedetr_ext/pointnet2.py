from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _evenly_spaced_indices(length: int, target: int, device: torch.device) -> torch.Tensor:
    if length <= 0:
        raise ValueError("length must be > 0")
    if target <= 0:
        raise ValueError("target must be > 0")
    if length >= target:
        idx = torch.linspace(0, length - 1, steps=target, device=device)
        return torch.round(idx).long()
    reps = (target + length - 1) // length
    return torch.arange(length, device=device, dtype=torch.long).repeat(reps)[:target]


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    return torch.sum((src[:, :, None, :] - dst[:, None, :, :]) ** 2, dim=-1)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    b = points.shape[0]
    view_shape = [b] + [1] * (idx.dim() - 1)
    batch_idx = torch.arange(b, device=points.device).view(*view_shape).expand_as(idx)
    return points[batch_idx, idx]


@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    b, n, _ = xyz.shape
    npoint = min(npoint, n)
    centroids = torch.zeros((b, npoint), dtype=torch.long, device=xyz.device)
    distance = torch.full((b, n), 1e10, device=xyz.device)
    farthest = torch.randint(0, n, (b,), dtype=torch.long, device=xyz.device)
    batch_idx = torch.arange(b, dtype=torch.long, device=xyz.device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


furthest_point_sample = farthest_point_sample


def gather_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # features: (B, C, N), idx: (B, S) -> (B, C, S)
    idx_expand = idx.unsqueeze(1).expand(-1, features.shape[1], -1)
    return torch.gather(features, dim=2, index=idx_expand)


def grouping_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # features: (B, C, N), idx: (B, S, K) -> (B, C, S, K)
    b, c, _ = features.shape
    s, k = idx.shape[1], idx.shape[2]
    idx_expand = idx.unsqueeze(1).expand(b, c, s, k)
    feat_expand = features.unsqueeze(2).expand(b, c, s, features.shape[2])
    return torch.gather(feat_expand, dim=3, index=idx_expand)


@torch.no_grad()
def ball_query(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    # xyz: (B, N, 3), new_xyz: (B, S, 3) -> idx: (B, S, K)
    dist2 = square_distance(new_xyz, xyz)
    k = min(nsample, xyz.shape[1])

    sorted_idx = torch.argsort(dist2, dim=-1)
    idx = sorted_idx[:, :, :k]
    picked = torch.gather(dist2, 2, idx)

    first = idx[:, :, 0:1].expand(-1, -1, k)
    invalid = picked > (radius * radius)
    idx = torch.where(invalid, first, idx)

    if k < nsample:
        pad = idx[:, :, -1:].expand(-1, -1, nsample - k)
        idx = torch.cat([idx, pad], dim=-1)

    return idx


class Conv2d(nn.Sequential):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        *,
        kernel_size: Tuple[int, int] = (1, 1),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        activation=nn.ReLU(inplace=False),
        bn: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        use_bias = bias and (not bn)
        self.add_module("conv", nn.Conv2d(in_size, out_size, kernel_size=kernel_size, stride=stride, padding=padding, bias=use_bias))
        if bn:
            bn_mod = nn.Sequential()
            bn_mod.add_module("bn", nn.BatchNorm2d(out_size))
            self.add_module("bn", bn_mod)
        if activation is not None:
            self.add_module("activation", activation)


class SharedMLP(nn.Sequential):
    def __init__(
        self,
        args: List[int],
        *,
        bn: bool = False,
        activation=nn.ReLU(inplace=False),
    ):
        super().__init__()
        for i in range(len(args) - 1):
            self.add_module(
                f"layer{i}",
                Conv2d(
                    args[i],
                    args[i + 1],
                    bn=bn,
                    activation=activation,
                ),
            )


class QueryAndGroup(nn.Module):
    def __init__(
        self,
        radius: float,
        nsample: int,
        use_xyz: bool = True,
        ret_grouped_xyz: bool = False,
        normalize_xyz: bool = False,
        sample_uniformly: bool = False,
        ret_unique_cnt: bool = False,
    ):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        self.use_xyz = use_xyz
        self.ret_grouped_xyz = ret_grouped_xyz
        self.normalize_xyz = normalize_xyz
        self.sample_uniformly = sample_uniformly
        self.ret_unique_cnt = ret_unique_cnt

    def forward(self, xyz: torch.Tensor, new_xyz: torch.Tensor, features: torch.Tensor | None = None):
        idx = ball_query(self.radius, self.nsample, xyz, new_xyz)

        unique_cnt = None
        if self.sample_uniformly:
            unique_cnt = torch.zeros((idx.shape[0], idx.shape[1]), device=idx.device)
            for bi in range(idx.shape[0]):
                for ri in range(idx.shape[1]):
                    u = torch.unique(idx[bi, ri])
                    nu = int(u.shape[0])
                    unique_cnt[bi, ri] = nu
                    if nu < self.nsample:
                        rep = torch.randint(0, nu, (self.nsample - nu,), device=idx.device)
                        idx[bi, ri] = torch.cat([u, u[rep]], dim=0)

        xyz_trans = xyz.transpose(1, 2).contiguous()
        grouped_xyz = grouping_operation(xyz_trans, idx)
        grouped_xyz = grouped_xyz - new_xyz.transpose(1, 2).unsqueeze(-1)
        if self.normalize_xyz:
            grouped_xyz = grouped_xyz / max(self.radius, 1e-6)

        if features is not None:
            grouped_features = grouping_operation(features, idx)
            if self.use_xyz:
                new_features = torch.cat([grouped_xyz, grouped_features], dim=1)
            else:
                new_features = grouped_features
        else:
            if not self.use_xyz:
                raise ValueError("Cannot disable use_xyz when features is None.")
            new_features = grouped_xyz

        ret = [new_features]
        if self.ret_grouped_xyz:
            ret.append(grouped_xyz)
        if self.ret_unique_cnt:
            ret.append(unique_cnt if unique_cnt is not None else torch.zeros((idx.shape[0], idx.shape[1]), device=idx.device))
        return ret[0] if len(ret) == 1 else tuple(ret)


class GroupAll(nn.Module):
    def __init__(self, use_xyz: bool = True, ret_grouped_xyz: bool = False):
        super().__init__()
        self.use_xyz = use_xyz
        self.ret_grouped_xyz = ret_grouped_xyz

    def forward(self, xyz: torch.Tensor, new_xyz: torch.Tensor, features: torch.Tensor | None = None):
        del new_xyz
        grouped_xyz = xyz.transpose(1, 2).unsqueeze(2)
        if features is not None:
            grouped_features = features.unsqueeze(2)
            if self.use_xyz:
                new_features = torch.cat([grouped_xyz, grouped_features], dim=1)
            else:
                new_features = grouped_features
        else:
            new_features = grouped_xyz

        if self.ret_grouped_xyz:
            return new_features, grouped_xyz
        return new_features


class PointnetSAModuleVotes(nn.Module):
    def __init__(
        self,
        *,
        mlp: List[int],
        npoint: int | None = None,
        radius: float | None = None,
        nsample: int | None = None,
        bn: bool = True,
        use_xyz: bool = True,
        pooling: str = "max",
        sigma: float | None = None,
        normalize_xyz: bool = False,
        sample_uniformly: bool = False,
        ret_unique_cnt: bool = False,
    ):
        super().__init__()
        self.npoint = npoint
        self.deterministic_sampling = False
        self.radius = radius
        self.nsample = nsample
        self.pooling = pooling
        self.use_xyz = use_xyz
        self.normalize_xyz = normalize_xyz
        self.ret_unique_cnt = ret_unique_cnt
        self.sigma = sigma if sigma is not None else (radius / 2 if radius is not None else 1.0)

        if npoint is not None:
            self.grouper = QueryAndGroup(
                radius=radius,
                nsample=nsample,
                use_xyz=use_xyz,
                ret_grouped_xyz=True,
                normalize_xyz=normalize_xyz,
                sample_uniformly=sample_uniformly,
                ret_unique_cnt=ret_unique_cnt,
            )
        else:
            self.grouper = GroupAll(use_xyz=use_xyz, ret_grouped_xyz=True)

        mlp_spec = list(mlp)
        if use_xyz and len(mlp_spec) > 0:
            mlp_spec[0] += 3
        self.mlp_module = SharedMLP(mlp_spec, bn=bn)

    def forward(
        self,
        xyz: torch.Tensor,
        features: torch.Tensor | None = None,
        inds: torch.Tensor | None = None,
    ):
        xyz_flipped = xyz.transpose(1, 2).contiguous()
        if inds is None:
            if self.npoint is None:
                raise ValueError("inds must be provided when npoint is None.")
            n = xyz.shape[1]
            if self.deterministic_sampling:
                base = _evenly_spaced_indices(n, self.npoint, xyz.device)
                inds = base.unsqueeze(0).expand(xyz.shape[0], -1)
            elif self.npoint is not None and n == self.npoint:
                inds = torch.arange(self.npoint, device=xyz.device, dtype=torch.long).unsqueeze(0).expand(xyz.shape[0], -1)
            else:
                inds = farthest_point_sample(xyz, self.npoint)
        else:
            if self.npoint is not None and inds.shape[1] != self.npoint:
                raise ValueError("Provided inds does not match npoint.")

        new_xyz = gather_operation(xyz_flipped, inds).transpose(1, 2).contiguous() if self.npoint is not None else None

        if not self.ret_unique_cnt:
            grouped_features, grouped_xyz = self.grouper(xyz, new_xyz, features)
            unique_cnt = None
        else:
            grouped_features, grouped_xyz, unique_cnt = self.grouper(xyz, new_xyz, features)

        new_features = self.mlp_module(grouped_features)
        if self.pooling == "max":
            new_features = F.max_pool2d(new_features, kernel_size=[1, new_features.size(3)])
        elif self.pooling == "avg":
            new_features = F.avg_pool2d(new_features, kernel_size=[1, new_features.size(3)])
        elif self.pooling == "rbf":
            rbf = torch.exp(-grouped_xyz.pow(2).sum(1, keepdim=False) / (self.sigma ** 2) / 2)
            new_features = torch.sum(new_features * rbf.unsqueeze(1), -1, keepdim=True) / float(self.nsample)
        else:
            raise ValueError(f"Unsupported pooling mode: {self.pooling}")
        new_features = new_features.squeeze(-1)

        if not self.ret_unique_cnt:
            return new_xyz, new_features, inds
        return new_xyz, new_features, inds, unique_cnt


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint: int, nsample: int, in_channels: int, mlp: List[int]):
        super().__init__()
        self.sa = PointnetSAModuleVotes(
            mlp=[in_channels] + list(mlp),
            npoint=npoint,
            radius=0.2,
            nsample=nsample,
            bn=True,
            use_xyz=True,
            pooling="max",
            normalize_xyz=True,
        )
        self.out_channels = mlp[-1]

    def forward(self, xyz: torch.Tensor, features: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if features is not None:
            features = features.transpose(1, 2).contiguous()
        new_xyz, new_feat, _ = self.sa(xyz, features)
        return new_xyz, new_feat.transpose(1, 2).contiguous()


def points_from_organized_xyz(
    xyz: torch.Tensor,
    npoints: int,
    pre_sample: int,
    sampling: str = "random",
) -> torch.Tensor:
    b, _, h, w = xyz.shape
    pts = xyz.flatten(2).transpose(1, 2).contiguous()
    total = h * w

    if sampling not in {"random", "fps", "grid"}:
        raise ValueError(f"Unsupported sampling mode: {sampling}")

    if sampling == "grid":
        idx = _evenly_spaced_indices(total, npoints, xyz.device)
        idx = idx.view(1, -1, 1).expand(b, -1, 3)
        return torch.gather(pts, dim=1, index=idx)

    mag = torch.linalg.norm(pts, dim=-1)
    out = []
    target_pre = min(pre_sample, total)

    for bi in range(b):
        p = pts[bi]
        valid = p[mag[bi] > 1e-6]
        if valid.shape[0] < 16:
            valid = p

        n_valid = valid.shape[0]
        if n_valid >= npoints:
            if sampling == "random":
                idx = torch.randint(0, n_valid, (npoints,), device=valid.device)
                sampled = valid[idx]
            else:
                pool = valid
                if n_valid > target_pre:
                    idx = torch.randint(0, n_valid, (target_pre,), device=valid.device)
                    pool = valid[idx]
                if pool.shape[0] >= npoints:
                    fps_idx = farthest_point_sample(pool.unsqueeze(0), npoints)[0]
                    sampled = pool[fps_idx]
                else:
                    extra = npoints - pool.shape[0]
                    rep_idx = torch.randint(0, pool.shape[0], (extra,), device=pool.device)
                    sampled = torch.cat([pool, pool[rep_idx]], dim=0)
        else:
            extra = npoints - n_valid
            rep_idx = torch.randint(0, n_valid, (extra,), device=valid.device)
            sampled = torch.cat([valid, valid[rep_idx]], dim=0)
        out.append(sampled.unsqueeze(0))

    return torch.cat(out, dim=0)
