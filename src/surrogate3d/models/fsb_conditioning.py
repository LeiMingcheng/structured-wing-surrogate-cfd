"""DiT-style conditioning for the whole-case flow-state bridge."""

import math

import torch
from torch import nn

from surrogate3d.models.spectral3d import FourierSpectralConv3d


class TimestepEmbedding(nn.Module):
    def __init__(self, condition_dim: int) -> None:
        super().__init__()
        self.register_buffer(
            "frequencies", torch.exp(-math.log(10000) * torch.arange(128) / 128),
            persistent=False,
        )
        self.mlp = nn.Sequential(nn.Linear(256, condition_dim), nn.SiLU(),
                                 nn.Linear(condition_dim, condition_dim))

    def forward(self, timesteps):
        phase = timesteps.float()[:, None] * self.frequencies[None]
        return self.mlp(torch.cat([phase.cos(), phase.sin()], dim=-1))


class AdaLNSpectralBlock3d(nn.Module):
    """Tokenwise pre-normalization and separate gated spectral/MLP updates."""

    def __init__(self, width, modes, condition_dim):
        super().__init__()
        self.norm_mix = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.norm_mlp = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.spectral = FourierSpectralConv3d(width, width, modes)
        self.local = nn.Conv3d(width, width, 3, padding=1)
        self.mlp = nn.Sequential(nn.Conv3d(width, width * 4, 1), nn.GELU(),
                                 nn.Conv3d(width * 4, width, 1))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, width * 6))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    @staticmethod
    def normalize(x, norm, scale, shift):
        x = norm(x.movedim(1, -1)).movedim(-1, 1)
        # LayerNorm leaves channel-last strides. Restore NCDHW before cuDNN:
        # small 3D blocks otherwise select a very slow weight-gradient kernel.
        return (x * (1 + scale) + shift).contiguous()

    def forward(self, x, condition):
        values = self.modulation(condition)[:, :, None, None, None].chunk(6, dim=1)
        scale_mix, shift_mix, gate_mix, scale_mlp, shift_mlp, gate_mlp = values
        h = self.normalize(x, self.norm_mix, scale_mix, shift_mix)
        x = x + gate_mix * (self.spectral(h) + self.local(h))
        h = self.normalize(x, self.norm_mlp, scale_mlp, shift_mlp)
        return x + gate_mlp * self.mlp(h)


class ConditionedPatchHead(nn.Module):
    def __init__(self, width, output_dim, condition_dim):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, 2 * width))
        self.output = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(),
                                    nn.Linear(width * 2, output_dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, patches, condition):
        scale, shift = self.modulation(condition)[:, None, None, None, :].chunk(2, dim=-1)
        return self.output(self.norm(patches) * (1 + scale) + shift)
