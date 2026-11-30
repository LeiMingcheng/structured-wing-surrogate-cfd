"""Hierarchical whole-case global FNO for fixed multi-block 3D grids."""

from __future__ import annotations

from math import ceil, prod
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from surrogate3d.data.schema import (
    CST7_GEOMETRY_DIM,
    CST7_MACRO_FIELDS,
    CST7_PROFILE_POINTS,
    CST7_PROFILE_SIDES,
    CST7_SECTION_ROLES,
)
from surrogate3d.models.base import BaseWholeCaseDirectModel
from surrogate3d.models.fsb_conditioning import (
    AdaLNSpectralBlock3d, ConditionedPatchHead, TimestepEmbedding,
)
from surrogate3d.models.patching import PatchSize3D, patchify3d, unpatchify3d, validate_patch_size
from surrogate3d.models.spectral3d import SpectralBlock3d


def _block_shape_from_catalog(item: Mapping[str, Any]) -> tuple[int, int, int]:
    shape = item.get("cell_shape_ijk")
    if shape is None:
        raise KeyError("block_catalog items must include cell_shape_ijk")
    return tuple(int(v) for v in shape)


def _choose_attention_heads(width: int) -> int:
    for candidate in (8, 4, 2):
        if int(width) % candidate == 0 and int(width) >= candidate:
            return candidate
    return 1


def _window_grid_shape(
    patch_grid_shape: tuple[int, int, int],
    window_size: tuple[int, int, int],
) -> tuple[int, int, int]:
    return tuple(
        int(ceil(extent / window))
        for extent, window in zip(patch_grid_shape, window_size)
    )


def _coarse_grid_positions(
    patch_grid_shape: tuple[int, int, int],
    window_size: tuple[int, int, int],
    valid_patch_extent: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    grid_shape = _window_grid_shape(patch_grid_shape, window_size)
    axes = []
    for extent, window, count in zip(valid_patch_extent or patch_grid_shape, window_size, grid_shape):
        starts = torch.arange(count, dtype=torch.float32) * int(window)
        ends = torch.clamp(starts + int(window), max=float(extent))
        axes.append(0.5 * (starts + ends) / float(extent))
    mesh = torch.meshgrid(*axes, indexing="ij")
    return torch.stack(mesh, dim=-1).reshape(-1, 3)


class ResidualPatchStem3d(nn.Module):
    """Map one flattened coordinate patch to the common latent width."""

    def __init__(self, input_dim: int, width: int) -> None:
        super().__init__()
        self.skip = nn.Linear(int(input_dim), int(width))
        self.branch = nn.Sequential(
            nn.Linear(int(input_dim), int(width) * 4),
            nn.GELU(),
            nn.Linear(int(width) * 4, int(width)),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.skip(patches) + self.branch(patches)


class PhysicalGeometryConditionEncoder(nn.Module):
    """Encode planform, absolute twist, and seven physical section profiles."""

    def __init__(self, geometry_dim: int, embedding_dim: int) -> None:
        super().__init__()
        if int(geometry_dim) != CST7_GEOMETRY_DIM:
            raise ValueError(
                f"Physical geometry contract requires geometry_dim={CST7_GEOMETRY_DIM}, "
                f"got {geometry_dim}"
            )
        self.geometry_dim = int(geometry_dim)
        self.embedding_dim = int(embedding_dim)
        self.macro_dim = len(CST7_MACRO_FIELDS)
        self.section_count = len(CST7_SECTION_ROLES)
        self.side_count = len(CST7_PROFILE_SIDES)
        self.profile_points = int(CST7_PROFILE_POINTS)

        macro_scale = [45.0, 10.0, 10.0, 12.0, 1.0, 1.0, 1.0] + [10.0] * 7
        self.register_buffer("macro_scale", torch.tensor(macro_scale, dtype=torch.float32))
        self.planform_encoder = nn.Sequential(
            nn.Linear(self.macro_dim, self.embedding_dim * 2),
            nn.SiLU(),
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
        )
        self.section_encoder = nn.Sequential(
            nn.Conv1d(4, self.embedding_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(self.embedding_dim, self.embedding_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.section_output = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.section_position = nn.Sequential(
            nn.Linear(1, self.embedding_dim),
            nn.SiLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim),
        )
        self.section_twist = nn.Sequential(
            nn.Linear(1, self.embedding_dim),
            nn.SiLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim),
        )
        section_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=_choose_attention_heads(self.embedding_dim),
            dim_feedforward=self.embedding_dim * 2,
            batch_first=True,
            activation="gelu",
        )
        self.section_mixer = nn.TransformerEncoder(section_layer, num_layers=1)
        self.output = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim * 2),
            nn.SiLU(),
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
        )

    @staticmethod
    def _section_etas(kink: torch.Tensor) -> torch.Tensor:
        cabin = torch.full_like(kink, 0.1)
        return torch.stack(
            [
                cabin,
                0.5 * (cabin + kink),
                kink,
                kink + 0.25 * (1.0 - kink),
                kink + 0.50 * (1.0 - kink),
                kink + 0.75 * (1.0 - kink),
                torch.ones_like(kink),
            ],
            dim=1,
        )

    def forward(self, geometry: torch.Tensor) -> torch.Tensor:
        if geometry.ndim != 2 or int(geometry.shape[1]) != self.geometry_dim:
            raise ValueError(
                f"Expected geometry shape (B,{self.geometry_dim}), got {tuple(geometry.shape)}"
            )
        macro = geometry[:, : self.macro_dim]
        macro_normalized = macro / self.macro_scale.to(device=macro.device, dtype=macro.dtype)
        planform = self.planform_encoder(macro_normalized)

        profiles = geometry[:, self.macro_dim :].reshape(
            geometry.shape[0],
            self.section_count,
            self.side_count,
            self.profile_points,
            2,
        )
        section_input = torch.cat(
            [
                profiles[:, :, 0].permute(0, 1, 3, 2),
                profiles[:, :, 1].permute(0, 1, 3, 2),
            ],
            dim=2,
        ).reshape(geometry.shape[0] * self.section_count, 4, self.profile_points)
        section_features = self.section_encoder(section_input)
        section_features = torch.cat(
            [section_features.mean(dim=-1), section_features.amax(dim=-1)],
            dim=1,
        )
        section_tokens = self.section_output(section_features).reshape(
            geometry.shape[0], self.section_count, self.embedding_dim
        )

        section_etas = self._section_etas(macro[:, 5])
        section_tokens = section_tokens + self.section_position(section_etas.unsqueeze(-1))
        absolute_twists = macro_normalized[:, 7:]
        section_tokens = section_tokens + self.section_twist(absolute_twists.unsqueeze(-1))
        section_summary = self.section_mixer(section_tokens).mean(dim=1)
        return self.output(torch.cat([planform, section_summary], dim=1))


class MultimodalConditionFusion(nn.Module):
    """Fuse separately encoded geometry and flow tokens into one condition."""

    def __init__(self, embedding_dim: int, condition_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(embedding_dim))
        self.attn = nn.MultiheadAttention(
            embed_dim=int(embedding_dim),
            num_heads=_choose_attention_heads(int(embedding_dim)),
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.Linear(int(embedding_dim), int(condition_dim)),
            nn.SiLU(),
            nn.Linear(int(condition_dim), int(condition_dim)),
        )

    def forward(self, geometry: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([geometry, flow], dim=1)
        normalized = self.norm(tokens)
        mixed, _ = self.attn(normalized, normalized, normalized, need_weights=False)
        return self.output((tokens + mixed).mean(dim=1))


class WindowAttentionTokenizer(nn.Module):
    """Pool fixed spatial windows with one condition-aware attention query."""

    def __init__(self, width: int, condition_dim: int, window_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.width = int(width)
        self.window_size = tuple(int(v) for v in window_size)
        self.pool_query = nn.Parameter(torch.randn(1, 1, self.width) * (self.width ** -0.5))
        self.condition_query = nn.Linear(int(condition_dim), self.width)
        self.local_position = nn.Sequential(
            nn.Linear(3, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )
        self.key_norm = nn.LayerNorm(self.width)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.width,
            num_heads=_choose_attention_heads(self.width),
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(self.width),
            nn.Linear(self.width, self.width * 2),
            nn.GELU(),
            nn.Linear(self.width * 2, self.width),
        )
        axes = [
            torch.linspace(-1.0, 1.0, steps=size, dtype=torch.float32)
            if size > 1
            else torch.zeros(1, dtype=torch.float32)
            for size in self.window_size
        ]
        local_mesh = torch.meshgrid(*axes, indexing="ij")
        self.register_buffer(
            "local_offsets",
            torch.stack(local_mesh, dim=-1).reshape(-1, 3),
            persistent=False,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        condition: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        batch, width, ni, nj, nk = hidden.shape
        si, sj, sk = self.window_size
        grid_shape = _window_grid_shape((ni, nj, nk), self.window_size)
        gi, gj, gk = grid_shape
        pad_i, pad_j, pad_k = gi * si - ni, gj * sj - nj, gk * sk - nk
        padded = F.pad(hidden, (0, pad_k, 0, pad_j, 0, pad_i))
        windows = padded.reshape(batch, width, gi, si, gj, sj, gk, sk)
        windows = windows.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
            batch * gi * gj * gk, si * sj * sk, width
        )

        valid = hidden.new_ones((1, 1, ni, nj, nk))
        valid = F.pad(valid, (0, pad_k, 0, pad_j, 0, pad_i), value=0.0)
        valid = valid.reshape(1, 1, gi, si, gj, sj, gk, sk)
        valid = valid.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(gi * gj * gk, -1)
        invalid = ~valid.bool().repeat(batch, 1)

        local_position = self.local_position(
            self.local_offsets.to(device=hidden.device, dtype=hidden.dtype)
        )
        keys = self.key_norm(windows + local_position.unsqueeze(0))
        queries = self.pool_query.expand(batch, gi * gj * gk, self.width)
        queries = queries + self.condition_query(condition).unsqueeze(1)
        queries = queries.reshape(batch * gi * gj * gk, 1, self.width)
        tokens, _ = self.attn(
            queries,
            keys,
            keys,
            key_padding_mask=invalid,
            need_weights=False,
        )
        tokens = tokens.squeeze(1).reshape(batch, gi * gj * gk, self.width)
        return tokens + self.output(tokens), grid_shape


class ConditionedGlobalBlock(nn.Module):
    """Transformer block with condition-driven scale, shift, and residual gates."""

    def __init__(self, width: int, condition_dim: int) -> None:
        super().__init__()
        self.norm_attn = nn.LayerNorm(int(width), elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(int(width), elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            embed_dim=int(width),
            num_heads=_choose_attention_heads(int(width)),
            batch_first=True,
        )
        self.mlp = nn.Sequential(
            nn.Linear(int(width), int(width) * 4),
            nn.GELU(),
            nn.Linear(int(width) * 4, int(width)),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(int(condition_dim), int(width) * 6),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale_attn, shift_attn, gate_attn, scale_mlp, shift_mlp, gate_mlp = (
            self.modulation(condition).chunk(6, dim=1)
        )
        attn_input = self.norm_attn(tokens)
        attn_input = (
            attn_input * (1.0 + scale_attn.unsqueeze(1)) + shift_attn.unsqueeze(1)
        )
        attn_output, _ = self.attn(
            attn_input,
            attn_input,
            attn_input,
            need_weights=False,
        )
        tokens = tokens + gate_attn.unsqueeze(1) * attn_output
        mlp_input = self.norm_mlp(tokens)
        mlp_input = mlp_input * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        return tokens + gate_mlp.unsqueeze(1) * self.mlp(mlp_input)


class GlobalPatchReadout(nn.Module):
    """Let all high-resolution patches read one shared global token memory."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = int(width)
        self.query_norm = nn.LayerNorm(self.width)
        self.memory_norm = nn.LayerNorm(self.width)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.width,
            num_heads=_choose_attention_heads(self.width),
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(self.width),
            nn.Linear(self.width, self.width * 2),
            nn.GELU(),
            nn.Linear(self.width * 2, self.width),
        )

    def forward(
        self,
        hidden_by_block: Mapping[int, torch.Tensor],
        block_indices: Sequence[int],
        block_embeddings: torch.Tensor,
        global_tokens: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        query_parts = []
        slices: dict[int, tuple[int, int]] = {}
        shapes: dict[int, tuple[int, int, int]] = {}
        cursor = 0
        for position, block_index in enumerate(block_indices):
            hidden = hidden_by_block[int(block_index)]
            batch, width, ni, nj, nk = hidden.shape
            queries = hidden.permute(0, 2, 3, 4, 1).reshape(batch, ni * nj * nk, width)
            queries = queries + block_embeddings[position].view(1, 1, width)
            query_parts.append(queries)
            slices[int(block_index)] = (cursor, cursor + ni * nj * nk)
            shapes[int(block_index)] = (ni, nj, nk)
            cursor += ni * nj * nk

        queries = torch.cat(query_parts, dim=1)
        normalized_memory = self.memory_norm(global_tokens)
        mixed, _ = self.attn(
            self.query_norm(queries),
            normalized_memory,
            normalized_memory,
            need_weights=False,
        )
        mixed = mixed + self.output(mixed)

        outputs = {}
        for block_index in block_indices:
            hidden = hidden_by_block[int(block_index)]
            start, stop = slices[int(block_index)]
            ni, nj, nk = shapes[int(block_index)]
            block_mixed = mixed[:, start:stop].reshape(
                hidden.shape[0], ni, nj, nk, self.width
            )
            block_mixed = block_mixed.permute(0, 4, 1, 2, 3).contiguous()
            outputs[int(block_index)] = hidden + block_mixed
        return outputs


class HierarchicalGlobalFNO3D(BaseWholeCaseDirectModel):
    """Whole-case local FNO with dynamic global tokens and shared readout."""

    def __init__(
        self,
        *,
        block_catalog: Sequence[Mapping[str, Any]],
        geometry_dim: int = CST7_GEOMETRY_DIM,
        flow_condition_dim: int = 3,
        coord_channels: int = 6,
        out_channels: int = 6,
        patch_size: PatchSize3D = (8, 4, 8),
        block_patch_sizes: Mapping[str, Sequence[int]] | None = None,
        width: int = 64,
        modes: tuple[int, int, int] = (8, 4, 4),
        n_layers: int = 2,
        condition_dim: int = 128,
        global_layers: int = 1,
        input_state_channels: int = 0,
        post_global_layers: int = 2,
        pooling_window: tuple[int, int, int] = (4, 4, 4),
        activation_checkpointing: bool = False,
        fsb_conditioning: bool = False,
    ) -> None:
        super().__init__(
            geometry_dim=geometry_dim,
            flow_condition_dim=flow_condition_dim,
            coord_channels=coord_channels,
            out_channels=out_channels,
            patch_size=patch_size,
            width=width,
            modes=modes,
            n_layers=n_layers,
            condition_dim=condition_dim,
            global_layers=global_layers,
            input_state_channels=input_state_channels,
            post_global_layers=post_global_layers,
            pooling_window=pooling_window,
        )
        if int(condition_dim) % 2 != 0:
            raise ValueError("condition_dim must be even for geometry/flow attention fusion")
        self.block_catalog = sorted(
            [dict(item) for item in block_catalog],
            key=lambda item: int(item["block_index"]),
        )
        self.block_indices = [int(item["block_index"]) for item in self.block_catalog]
        self.patch_size = tuple(int(v) for v in patch_size)
        patch_config = dict(block_patch_sizes or {})
        block_names = {str(item["block_name"]) for item in self.block_catalog}
        if patch_config.keys() - block_names:
            raise ValueError("block_patch_sizes contains unknown block names")
        self.block_patch_sizes = {
            int(item["block_index"]): tuple(int(v) for v in patch_config.get(
                str(item["block_name"]), self.patch_size
            ))
            for item in self.block_catalog
        }
        self.pooling_window = tuple(int(v) for v in pooling_window)
        self.width = int(width)
        self.condition_dim = int(condition_dim)
        self.input_state_channels = int(input_state_channels)
        self.input_channels = int(coord_channels) + self.input_state_channels
        self.post_global_layers = int(post_global_layers)
        self.activation_checkpointing = bool(activation_checkpointing)
        self.fsb_conditioning = bool(fsb_conditioning)
        if self.fsb_conditioning and self.input_state_channels != self.out_channels:
            raise ValueError("FSB requires one input state channel per output channel")
        spectral_block = AdaLNSpectralBlock3d if self.fsb_conditioning else SpectralBlock3d
        if self.fsb_conditioning:
            self.time_encoder = TimestepEmbedding(self.condition_dim)

        condition_embedding_dim = self.condition_dim // 2
        self.geometry_encoder = PhysicalGeometryConditionEncoder(
            geometry_dim=int(geometry_dim),
            embedding_dim=condition_embedding_dim,
        )
        self.flow_encoder = nn.Sequential(
            nn.Linear(int(flow_condition_dim), condition_embedding_dim),
            nn.SiLU(),
            nn.Linear(condition_embedding_dim, condition_embedding_dim),
        )
        self.condition_fusion = MultimodalConditionFusion(
            embedding_dim=condition_embedding_dim,
            condition_dim=self.condition_dim,
        )

        self.stems = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.post_global_blocks = nn.ModuleDict()
        self.block_patch_grid_shapes: dict[int, tuple[int, int, int]] = {}
        self.block_token_grid_shapes: dict[int, tuple[int, int, int]] = {}

        for item in self.block_catalog:
            block_index = int(item["block_index"])
            shape = _block_shape_from_catalog(item)
            patch = self.block_patch_sizes[block_index]
            validate_patch_size(patch, patch)
            patch_volume = prod(patch)
            patch_grid_shape = tuple(ceil(a / b) for a, b in zip(shape, patch))
            token_grid_shape = _window_grid_shape(patch_grid_shape, self.pooling_window)
            self.block_patch_grid_shapes[block_index] = patch_grid_shape
            self.block_token_grid_shapes[block_index] = token_grid_shape
            self.register_buffer(
                f"token_positions_{block_index}",
                _coarse_grid_positions(
                    patch_grid_shape, self.pooling_window,
                    tuple(a / b for a, b in zip(shape, patch)),
                ),
                persistent=False,
            )

            patch_dim_in = self.input_channels * patch_volume
            patch_dim_out = int(out_channels) * patch_volume
            key = str(block_index)
            self.stems[key] = ResidualPatchStem3d(patch_dim_in, self.width)
            self.post_global_blocks[key] = nn.ModuleList(
                [
                    spectral_block(self.width, modes, condition_dim=self.condition_dim)
                    for _ in range(self.post_global_layers)
                ]
            )
            self.heads[key] = ConditionedPatchHead(
                self.width, patch_dim_out, self.condition_dim
            ) if self.fsb_conditioning else nn.Sequential(
                nn.LayerNorm(self.width),
                nn.Linear(self.width, self.width * 2),
                nn.GELU(),
                nn.Linear(self.width * 2, patch_dim_out),
            )

        self.local_layers = nn.ModuleList(
            [
                spectral_block(self.width, modes, condition_dim=self.condition_dim)
                for _ in range(int(n_layers))
            ]
        )
        self.tokenizer = WindowAttentionTokenizer(
            self.width,
            self.condition_dim,
            self.pooling_window,
        )
        self.global_position = nn.Sequential(
            nn.Linear(3, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )
        self.block_embeddings = nn.Embedding(len(self.block_indices), self.width)
        self.global_mixer = nn.ModuleList(
            [
                ConditionedGlobalBlock(self.width, self.condition_dim)
                for _ in range(int(global_layers))
            ]
        )
        self.global_readout = GlobalPatchReadout(self.width)

    def _condition(self, geometry: torch.Tensor, flow_conditions: torch.Tensor,
                   timesteps: torch.Tensor | None = None) -> torch.Tensor:
        flow_processed = self.preprocess_flow_conditions(flow_conditions)
        geometry_embedding = self.geometry_encoder(geometry)
        flow_embedding = self.flow_encoder(flow_processed)
        condition = self.condition_fusion(geometry_embedding, flow_embedding)
        if self.fsb_conditioning:
            if timesteps is None:
                raise ValueError("FSB requires timesteps")
            condition = condition + self.time_encoder(timesteps)
        return condition

    def _stem_block(
        self,
        block_index: int,
        block: Mapping[str, torch.Tensor],
        initial_field: Optional[Mapping[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        inputs = [block["coords"]]
        if self.input_state_channels > 0:
            if initial_field is None or block_index not in initial_field:
                raise ValueError(
                    "initial_field dictionary is required when input_state_channels > 0"
                )
            inputs.append(initial_field[block_index])
        inputs = torch.cat(inputs, dim=1)
        patch = self.block_patch_sizes[block_index]
        padding = [(-size) % step for size, step in zip(inputs.shape[-3:], patch)]
        inputs = F.pad(inputs, (0, padding[2], 0, padding[1], 0, padding[0]), mode="replicate")
        patches = patchify3d(inputs, patch)
        hidden = self.stems[str(block_index)](patches)
        return hidden.permute(0, 4, 1, 2, 3).contiguous()

    def forward(
        self,
        geometry: torch.Tensor,
        flow_conditions: torch.Tensor,
        blocks: Mapping[int, Mapping[str, torch.Tensor]],
        initial_field: Optional[Mapping[int, torch.Tensor]] = None,
        timesteps: torch.Tensor | None = None,
    ) -> Dict[int, torch.Tensor]:
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(
                self._forward, geometry, flow_conditions, blocks, initial_field, timesteps,
                use_reentrant=False,
            )
        return self._forward(geometry, flow_conditions, blocks, initial_field, timesteps)

    def _forward(
        self,
        geometry: torch.Tensor,
        flow_conditions: torch.Tensor,
        blocks: Mapping[int, Mapping[str, torch.Tensor]],
        initial_field: Optional[Mapping[int, torch.Tensor]] = None,
        timesteps: torch.Tensor | None = None,
    ) -> Dict[int, torch.Tensor]:
        condition = self._condition(geometry, flow_conditions, timesteps)

        hidden_by_block: Dict[int, torch.Tensor] = {}
        block_tokens = []
        for position, block_index in enumerate(self.block_indices):
            if block_index not in blocks:
                raise KeyError(f"Missing block {block_index} in whole-case batch")
            hidden = self._stem_block(block_index, blocks[block_index], initial_field)
            for layer in self.local_layers:
                hidden = layer(hidden, condition)
            tokens, token_grid_shape = self.tokenizer(hidden, condition)
            expected_grid_shape = self.block_token_grid_shapes[block_index]
            if token_grid_shape != expected_grid_shape:
                raise RuntimeError(
                    f"Block {block_index} token grid {token_grid_shape} does not match "
                    f"configured {expected_grid_shape}"
                )
            positions = getattr(self, f"token_positions_{block_index}")
            tokens = tokens + self.block_embeddings.weight[position].view(1, 1, self.width)
            tokens = tokens + self.global_position(
                positions.to(device=tokens.device, dtype=tokens.dtype)
            ).unsqueeze(0)
            hidden_by_block[block_index] = hidden
            block_tokens.append(tokens)

        mixed_tokens = torch.cat(block_tokens, dim=1)
        for layer in self.global_mixer:
            mixed_tokens = layer(mixed_tokens, condition)

        hidden_by_block = self.global_readout(
            hidden_by_block,
            self.block_indices,
            self.block_embeddings.weight,
            mixed_tokens,
        )

        outputs: Dict[int, torch.Tensor] = {}
        for block_index in self.block_indices:
            hidden = hidden_by_block[block_index]
            for layer in self.post_global_blocks[str(block_index)]:
                hidden = layer(hidden, condition)
            patches = hidden.permute(0, 2, 3, 4, 1).contiguous()
            head = self.heads[str(block_index)]
            pred_patches = head(patches, condition) if self.fsb_conditioning else head(patches)
            ni, nj, nk = blocks[block_index]["coords"].shape[-3:]
            outputs[block_index] = unpatchify3d(
                pred_patches,
                channels=self.out_channels,
                patch_size=self.block_patch_sizes[block_index],
            )[:, :, :ni, :nj, :nk]
        return outputs

    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update(
            {
                "block_indices": list(self.block_indices),
                "patch_size": list(self.patch_size),
                "block_patch_sizes": {
                    str(item["block_name"]): list(self.block_patch_sizes[int(item["block_index"])])
                    for item in self.block_catalog
                },
                "spectral_weight_layout": "signed_frequency_negative_nearest_first",
                "pooling_window": list(self.pooling_window),
                "width": self.width,
                "condition_dim": self.condition_dim,
                "fsb_conditioning": self.fsb_conditioning,
                "post_global_layers": self.post_global_layers,
                "geometry_condition": "planform_absolute_twist_physical_sections",
                "condition_fusion": "geometry_flow_attention",
                "global_tokenizer": "conditioned_window_attention",
                "global_readout": "shared_all_token_cross_attention",
                "n_high_resolution_patches": sum(
                    int(prod(shape))
                    for shape in self.block_patch_grid_shapes.values()
                ),
                "n_global_tokens": sum(
                    int(prod(shape))
                    for shape in self.block_token_grid_shapes.values()
                ),
                "block_patch_grid_shapes": {
                    str(k): list(v) for k, v in self.block_patch_grid_shapes.items()
                },
                "block_token_grid_shapes": {
                    str(k): list(v) for k, v in self.block_token_grid_shapes.items()
                },
            }
        )
        return info


__all__ = [
    "ConditionedGlobalBlock",
    "GlobalPatchReadout",
    "HierarchicalGlobalFNO3D",
    "MultimodalConditionFusion",
    "PhysicalGeometryConditionEncoder",
    "ResidualPatchStem3d",
    "WindowAttentionTokenizer",
]
