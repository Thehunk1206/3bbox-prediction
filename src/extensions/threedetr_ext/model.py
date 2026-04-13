from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
import torch.nn as nn

from .compat_helpers import GenericMLP
from .compat_pc_util import scale_points, shift_scale_points
from .compat_position_embedding import PositionEmbeddingCoordsSine
from .compat_transformer import (
    MaskedTransformerEncoder,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from .pointnet2 import PointnetSAModuleVotes, furthest_point_sample, points_from_organized_xyz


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


@dataclass
class ThreeDETRExtModelConfig:
    enc_type: str = "masked"
    preenc_npoints: int = 2048
    nqueries: int = 256
    use_color: bool = False

    enc_dim: int = 256
    enc_nhead: int = 4
    enc_ffn_dim: int = 128
    enc_dropout: float = 0.1
    enc_activation: str = "relu"
    enc_nlayers: int = 3

    dec_dim: int = 256
    dec_nhead: int = 4
    dec_ffn_dim: int = 256
    dec_dropout: float = 0.1
    dec_nlayers: int = 8

    mlp_dropout: float = 0.3
    pos_embed: str = "fourier"

    num_semcls: int = 18
    num_angle_bin: int = 1

    input_points: int = 8192
    input_pre_sample: int = 20000
    input_sampling: str = "random"  # random | fps

    pretrained_ckpt: str = ""


class _CompatDatasetConfig:
    def __init__(self, num_semcls: int, num_angle_bin: int):
        self.num_semcls = int(num_semcls)
        self.num_angle_bin = int(num_angle_bin)

    @staticmethod
    def box_parametrization_to_corners(box_center_unnorm, box_size_unnorm, box_angle):
        b, q, _ = box_center_unnorm.shape
        l = box_size_unnorm[..., 0:1]
        w = box_size_unnorm[..., 1:2]
        h = box_size_unnorm[..., 2:3]

        hl, hw, hh = l * 0.5, w * 0.5, h * 0.5

        local = box_center_unnorm.new_tensor(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        ).view(1, 1, 8, 3)
        scales = torch.cat([hl, hw, hh], dim=-1).unsqueeze(2)
        corners_local = local * scales

        theta = box_angle.view(b, q)
        c = torch.cos(theta)
        s = torch.sin(theta)

        rot = box_center_unnorm.new_zeros((b, q, 3, 3))
        rot[..., 0, 0] = c
        rot[..., 0, 1] = -s
        rot[..., 1, 0] = s
        rot[..., 1, 1] = c
        rot[..., 2, 2] = 1.0

        corners = torch.matmul(corners_local, rot.transpose(-1, -2)) + box_center_unnorm.unsqueeze(2)
        return corners


class BoxProcessor:
    def __init__(self, dataset_config):
        self.dataset_config = dataset_config

    def compute_predicted_center(self, center_offset, query_xyz, point_cloud_dims):
        center_unnormalized = query_xyz + center_offset
        center_normalized = shift_scale_points(center_unnormalized, src_range=point_cloud_dims)
        return center_normalized, center_unnormalized

    def compute_predicted_size(self, size_normalized, point_cloud_dims):
        scene_scale = point_cloud_dims[1] - point_cloud_dims[0]
        scene_scale = torch.clamp(scene_scale, min=1e-1)
        return scale_points(size_normalized, mult_factor=scene_scale)

    def compute_predicted_angle(self, angle_logits, angle_residual):
        if angle_logits.shape[-1] == 1:
            # Single-bin setup: use residual directly (keeps checkpoint shape compatibility)
            return angle_residual.squeeze(-1).clamp(min=-np.pi, max=np.pi)

        angle_per_cls = 2 * np.pi / self.dataset_config.num_angle_bin
        pred_angle_class = angle_logits.argmax(dim=-1).detach()
        angle_center = angle_per_cls * pred_angle_class
        angle = angle_center + angle_residual.gather(2, pred_angle_class.unsqueeze(-1)).squeeze(-1)
        mask = angle > np.pi
        angle[mask] = angle[mask] - 2 * np.pi
        return angle

    def compute_objectness_and_cls_prob(self, cls_logits):
        cls_prob = torch.softmax(cls_logits, dim=-1)
        objectness_prob = 1 - cls_prob[..., -1]
        return cls_prob[..., :-1], objectness_prob

    def box_parametrization_to_corners(self, box_center_unnorm, box_size_unnorm, box_angle):
        return self.dataset_config.box_parametrization_to_corners(box_center_unnorm, box_size_unnorm, box_angle)


def build_preencoder(cfg: ThreeDETRExtModelConfig):
    mlp_dims = [3 * int(cfg.use_color), 64, 128, cfg.enc_dim]
    return PointnetSAModuleVotes(
        radius=0.2,
        nsample=64,
        npoint=cfg.preenc_npoints,
        mlp=mlp_dims,
        normalize_xyz=True,
    )


def build_encoder(cfg: ThreeDETRExtModelConfig):
    encoder_layer = TransformerEncoderLayer(
        d_model=cfg.enc_dim,
        nhead=cfg.enc_nhead,
        dim_feedforward=cfg.enc_ffn_dim,
        dropout=cfg.enc_dropout,
        activation=cfg.enc_activation,
    )

    if cfg.enc_type == "vanilla":
        return TransformerEncoder(encoder_layer=encoder_layer, num_layers=cfg.enc_nlayers)

    if cfg.enc_type == "masked":
        interim_downsampling = PointnetSAModuleVotes(
            radius=0.4,
            nsample=32,
            npoint=cfg.preenc_npoints // 2,
            mlp=[cfg.enc_dim, 256, 256, cfg.enc_dim],
            normalize_xyz=True,
        )
        masking_radius = [math.pow(x, 2) for x in [0.4, 0.8, 1.2]]
        return MaskedTransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=3,
            interim_downsampling=interim_downsampling,
            masking_radius=masking_radius,
        )

    raise ValueError(f"Unknown encoder type {cfg.enc_type}")


def build_decoder(cfg: ThreeDETRExtModelConfig):
    decoder_layer = TransformerDecoderLayer(
        d_model=cfg.dec_dim,
        nhead=cfg.dec_nhead,
        dim_feedforward=cfg.dec_ffn_dim,
        dropout=cfg.dec_dropout,
    )
    return TransformerDecoder(decoder_layer, num_layers=cfg.dec_nlayers, return_intermediate=True)


class ThreeDETRExtDetector(nn.Module):
    def __init__(self, cfg: ThreeDETRExtModelConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else ThreeDETRExtModelConfig()
        self.deterministic_query_sampling = False

        self.dataset_config = _CompatDatasetConfig(
            num_semcls=self.cfg.num_semcls,
            num_angle_bin=self.cfg.num_angle_bin,
        )

        self.pre_encoder = build_preencoder(self.cfg)
        self.encoder = build_encoder(self.cfg)
        self.decoder = build_decoder(self.cfg)

        if hasattr(self.encoder, "masking_radius"):
            hidden_dims = [self.cfg.enc_dim]
        else:
            hidden_dims = [self.cfg.enc_dim, self.cfg.enc_dim]

        self.encoder_to_decoder_projection = GenericMLP(
            input_dim=self.cfg.enc_dim,
            hidden_dims=hidden_dims,
            output_dim=self.cfg.dec_dim,
            norm_fn_name="bn1d",
            activation="relu",
            use_conv=True,
            output_use_activation=True,
            output_use_norm=True,
            output_use_bias=False,
        )

        self.pos_embedding = PositionEmbeddingCoordsSine(
            d_pos=self.cfg.dec_dim,
            pos_type=self.cfg.pos_embed,
            normalize=True,
        )

        self.query_projection = GenericMLP(
            input_dim=self.cfg.dec_dim,
            hidden_dims=[self.cfg.dec_dim],
            output_dim=self.cfg.dec_dim,
            use_conv=True,
            output_use_activation=True,
            hidden_use_bias=True,
        )

        self.num_queries = self.cfg.nqueries
        self.box_processor = BoxProcessor(self.dataset_config)
        self.build_mlp_heads()

        if self.cfg.pretrained_ckpt:
            stats = self.load_pretrained_3detr(self.cfg.pretrained_ckpt)
            print(f"[3DETR-Ext] checkpoint load stats: {stats}")

    def build_mlp_heads(self):
        mlp_func = partial(
            GenericMLP,
            norm_fn_name="bn1d",
            activation="relu",
            use_conv=True,
            hidden_dims=[self.cfg.dec_dim, self.cfg.dec_dim],
            dropout=self.cfg.mlp_dropout,
            input_dim=self.cfg.dec_dim,
        )

        semcls_head = mlp_func(output_dim=self.dataset_config.num_semcls + 1)
        center_head = mlp_func(output_dim=3)
        size_head = mlp_func(output_dim=3)
        angle_cls_head = mlp_func(output_dim=self.dataset_config.num_angle_bin)
        angle_reg_head = mlp_func(output_dim=self.dataset_config.num_angle_bin)

        self.mlp_heads = nn.ModuleDict(
            [
                ("sem_cls_head", semcls_head),
                ("center_head", center_head),
                ("size_head", size_head),
                ("angle_cls_head", angle_cls_head),
                ("angle_residual_head", angle_reg_head),
            ]
        )

    @staticmethod
    def _extract_xyz(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] >= 6:
            return x[:, 3:6]
        if x.shape[1] == 3:
            return x
        raise ValueError(f"Expected input with 3 or >=6 channels, got {x.shape[1]}.")

    def get_query_embeddings(self, encoder_xyz, point_cloud_dims):
        if self.deterministic_query_sampling:
            n = encoder_xyz.shape[1]
            base = _evenly_spaced_indices(n, self.num_queries, encoder_xyz.device)
            query_inds = base.unsqueeze(0).expand(encoder_xyz.shape[0], -1)
        else:
            query_inds = furthest_point_sample(encoder_xyz, self.num_queries).long()
        query_xyz = [torch.gather(encoder_xyz[..., i], 1, query_inds) for i in range(3)]
        query_xyz = torch.stack(query_xyz).permute(1, 2, 0)

        pos_embed = self.pos_embedding(query_xyz, input_range=point_cloud_dims)
        query_embed = self.query_projection(pos_embed)
        return query_xyz, query_embed

    def run_encoder(self, point_clouds):
        xyz = point_clouds[..., 0:3].contiguous()
        features = point_clouds[..., 3:].transpose(1, 2).contiguous() if point_clouds.size(-1) > 3 else None

        pre_enc_xyz, pre_enc_features, pre_enc_inds = self.pre_encoder(xyz, features)
        pre_enc_features = pre_enc_features.permute(2, 0, 1)

        enc_xyz, enc_features, enc_inds = self.encoder(pre_enc_features, xyz=pre_enc_xyz)
        if enc_inds is None:
            enc_inds = pre_enc_inds
        else:
            enc_inds = torch.gather(pre_enc_inds, 1, enc_inds.type(torch.int64))
        return enc_xyz, enc_features, enc_inds

    def get_box_predictions(self, query_xyz, point_cloud_dims, box_features):
        box_features = box_features.permute(0, 2, 3, 1)
        num_layers, batch, channel, num_queries = box_features.shape
        box_features = box_features.reshape(num_layers * batch, channel, num_queries)

        cls_logits = self.mlp_heads["sem_cls_head"](box_features).transpose(1, 2)
        center_offset = self.mlp_heads["center_head"](box_features).sigmoid().transpose(1, 2) - 0.5
        size_normalized = self.mlp_heads["size_head"](box_features).sigmoid().transpose(1, 2)
        angle_logits = self.mlp_heads["angle_cls_head"](box_features).transpose(1, 2)
        angle_residual_normalized = self.mlp_heads["angle_residual_head"](box_features).transpose(1, 2)

        cls_logits = cls_logits.reshape(num_layers, batch, num_queries, -1)
        center_offset = center_offset.reshape(num_layers, batch, num_queries, -1)
        size_normalized = size_normalized.reshape(num_layers, batch, num_queries, -1)
        angle_logits = angle_logits.reshape(num_layers, batch, num_queries, -1)
        angle_residual_normalized = angle_residual_normalized.reshape(num_layers, batch, num_queries, -1)
        angle_residual = angle_residual_normalized * (np.pi / angle_residual_normalized.shape[-1])

        outputs = []
        for l in range(num_layers):
            center_normalized, center_unnormalized = self.box_processor.compute_predicted_center(
                center_offset[l], query_xyz, point_cloud_dims
            )
            angle_continuous = self.box_processor.compute_predicted_angle(angle_logits[l], angle_residual[l])
            size_unnormalized = self.box_processor.compute_predicted_size(size_normalized[l], point_cloud_dims)
            box_corners = self.box_processor.box_parametrization_to_corners(
                center_unnormalized, size_unnormalized, angle_continuous
            )

            with torch.no_grad():
                semcls_prob, objectness_prob = self.box_processor.compute_objectness_and_cls_prob(cls_logits[l])

            outputs.append(
                {
                    "sem_cls_logits": cls_logits[l],
                    "center_normalized": center_normalized.contiguous(),
                    "center_unnormalized": center_unnormalized,
                    "size_normalized": size_normalized[l],
                    "size_unnormalized": size_unnormalized,
                    "angle_logits": angle_logits[l],
                    "angle_residual": angle_residual[l],
                    "angle_residual_normalized": angle_residual_normalized[l],
                    "angle_continuous": angle_continuous,
                    "objectness_prob": objectness_prob,
                    "sem_cls_prob": semcls_prob,
                    "box_corners": box_corners,
                }
            )

        aux_outputs = outputs[:-1]
        final = outputs[-1]
        return {"outputs": final, "aux_outputs": aux_outputs}

    def forward(self, x: torch.Tensor):
        xyz_map = self._extract_xyz(x)
        point_clouds = points_from_organized_xyz(
            xyz_map,
            npoints=self.cfg.input_points,
            pre_sample=self.cfg.input_pre_sample,
            sampling=self.cfg.input_sampling,
        )

        point_cloud_dims = [
            point_clouds.min(dim=1)[0],
            point_clouds.max(dim=1)[0],
        ]

        enc_xyz, enc_features, _ = self.run_encoder(point_clouds)
        enc_features = self.encoder_to_decoder_projection(enc_features.permute(1, 2, 0)).permute(2, 0, 1)

        query_xyz, query_embed = self.get_query_embeddings(enc_xyz, point_cloud_dims)
        enc_pos = self.pos_embedding(enc_xyz, input_range=point_cloud_dims)

        enc_pos = enc_pos.permute(2, 0, 1)
        query_embed = query_embed.permute(2, 0, 1)
        tgt = torch.zeros_like(query_embed)
        box_features = self.decoder(tgt, enc_features, query_pos=query_embed, pos=enc_pos)[0]

        box_predictions = self.get_box_predictions(query_xyz, point_cloud_dims, box_features)
        out = box_predictions["outputs"]

        obj_prob = out["objectness_prob"].clamp(min=1e-6, max=1 - 1e-6)
        pred_logits = torch.log(obj_prob / (1 - obj_prob))
        pred_center = out["center_unnormalized"]
        pred_size = out["size_unnormalized"]
        pred_angle = torch.stack([torch.sin(out["angle_continuous"]), torch.cos(out["angle_continuous"])], dim=-1)

        return {
            "pred_logits": pred_logits,
            "pred_center": pred_center,
            "pred_size": pred_size,
            "pred_angle": pred_angle,
            "pred_center_world": True,
            "pred_size_is_log": False,
            "raw_3detr": box_predictions,
        }

    def load_pretrained_3detr(self, ckpt_path: str) -> dict[str, int]:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = None
        if isinstance(ckpt, dict):
            for k in ["model", "model_state_dict", "state_dict", "net"]:
                if k in ckpt and isinstance(ckpt[k], dict):
                    state = ckpt[k]
                    break
        if state is None:
            if isinstance(ckpt, dict):
                state = ckpt
            else:
                raise RuntimeError(f"Unsupported checkpoint format: {type(ckpt)}")

        own = self.state_dict()
        filtered = {}
        missing_in_model = 0
        shape_mismatch = 0

        for k, v in state.items():
            key = k[7:] if k.startswith("module.") else k
            if key not in own:
                missing_in_model += 1
                continue
            if own[key].shape != v.shape:
                shape_mismatch += 1
                continue
            filtered[key] = v

        res = self.load_state_dict(filtered, strict=False)
        return {
            "ckpt_tensors": len(state),
            "model_tensors": len(own),
            "matched_tensors": len(filtered),
            "missing_in_model": missing_in_model,
            "shape_mismatch": shape_mismatch,
            "missing_after_load": len(res.missing_keys),
            "unexpected_after_load": len(res.unexpected_keys),
        }
