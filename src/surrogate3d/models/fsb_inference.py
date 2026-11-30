"""Load the FP32 FSB–HM-FNO inference shards and run the deterministic bridge."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from surrogate.fsb.scheduler import I2SBScheduler
from surrogate3d.data.cabin_frame import original_frame_fields
from surrogate3d.data.normalizers import create_normalizer_from_metadata
from surrogate3d.models.fsb_conditioning import TimestepEmbedding
from surrogate3d.models.hierarchical_global_fno import (
    HierarchicalGlobalFNO3D,
    WindowAttentionTokenizer,
    _coarse_grid_positions,
)
from surrogate3d.models.spectral3d import FourierSpectralConv3d


class PackedSpectrum(nn.Module):
    """Mode-major spectral weights with flipped negative-frequency corners."""

    def __init__(self, source: FourierSpectralConv3d):
        super().__init__()
        self.in_channels = source.in_channels
        self.out_channels = source.out_channels
        self.modes = source.modes
        shape = (4 * self.modes[0], *self.modes[1:], self.in_channels, self.out_channels, 2)
        self.weight_real = nn.Parameter(source.weights.real.new_empty(shape), requires_grad=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, ni, nj, nk = values.shape
        spectrum = torch.fft.rfftn(values.float(), dim=(-3, -2, -1))
        output = spectrum.new_zeros((batch, self.out_channels, ni, nj, nk // 2 + 1))
        mi = min(self.modes[0], max(1, ni // 2))
        mj = min(self.modes[1], max(1, nj // 2))
        mk = min(self.modes[2], nk // 2 + 1)
        islices = [slice(0, mi)] + ([slice(-mi, None)] if ni > 1 else [])
        jslices = [slice(0, mj)] + ([slice(-mj, None)] if nj > 1 else [])
        corners = []
        for i, islice in enumerate(islices):
            for j, jslice in enumerate(jslices):
                corner = spectrum[:, :, islice, jslice, :mk]
                if i:
                    corner = corner.flip(-3)
                if j:
                    corner = corner.flip(-2)
                corners.append(corner.permute(2, 3, 4, 0, 1))
        vectors = torch.stack(corners).reshape(-1, batch, self.in_channels)
        packed = self.weight_real.view(2, 2, *self.modes, self.in_channels, self.out_channels, 2)
        weights = torch.view_as_complex(packed)[:len(islices), :len(jslices), :mi, :mj, :mk]
        matrices = weights.reshape(-1, self.in_channels, self.out_channels)
        mixed = torch.bmm(vectors, matrices).view(
            len(islices), len(jslices), mi, mj, mk, batch, self.out_channels
        )
        for i, islice in enumerate(islices):
            for j, jslice in enumerate(jslices):
                corner = mixed[i, j].permute(3, 4, 0, 1, 2)
                if i:
                    corner = corner.flip(-3)
                if j:
                    corner = corner.flip(-2)
                output[:, :, islice, jslice, :mk] = corner
        return torch.fft.irfftn(output, s=(ni, nj, nk), dim=(-3, -2, -1))


def _pack_spectral_layers(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, FourierSpectralConv3d):
            setattr(module, name, PackedSpectrum(child))
        else:
            _pack_spectral_layers(child)


def _build_model(config: dict, catalog: list[dict], geometry_dim: int) -> nn.Module:
    options = dict(config["model"])
    if options.pop("architecture") != "hgfno_fsb":
        raise ValueError("Expected an hgfno_fsb inference checkpoint")
    with torch.device("meta"):
        model = HierarchicalGlobalFNO3D(
            block_catalog=catalog, geometry_dim=geometry_dim, fsb_conditioning=True, **options
        )
        _pack_spectral_layers(model)

    buffers = {}
    shapes = {int(block["block_index"]): block["cell_shape_ijk"] for block in catalog}
    for prefix, module in model.named_modules():
        for name in module._non_persistent_buffers_set:
            key = f"{prefix}.{name}" if prefix else name
            if isinstance(module, TimestepEmbedding) and name == "frequencies":
                value = TimestepEmbedding(1).frequencies
            elif isinstance(module, WindowAttentionTokenizer) and name == "local_offsets":
                value = WindowAttentionTokenizer(1, 1, module.window_size).local_offsets
            elif module is model and name.startswith("token_positions_"):
                index = int(name.removeprefix("token_positions_"))
                value = _coarse_grid_positions(
                    model.block_patch_grid_shapes[index], model.pooling_window,
                    tuple(n / p for n, p in zip(shapes[index], model.block_patch_sizes[index])),
                )
            else:
                raise ValueError(f"Unknown nonpersistent buffer {key}")
            expected = module._buffers[name]
            if value.shape != expected.shape or value.dtype != expected.dtype:
                raise ValueError(f"Buffer shape or dtype differs for {key}")
            buffers[prefix, name] = value
    model.to_empty(device="cpu")
    for (prefix, name), value in buffers.items():
        model.get_submodule(prefix)._buffers[name] = value
    return model.eval().requires_grad_(False)


@torch.no_grad()
def load_wing_model(checkpoint: Path, catalog: list[dict], geometry_dim: int):
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    manifest = json.loads((checkpoint / "complete.json").read_text())
    keys = ("completed_epochs", "global_step", "world_size", "block_owners")
    identity = {key: manifest[key] for key in keys}
    owners = {
        block: rank for rank, blocks in enumerate(identity["block_owners"]) for block in blocks
    }
    expected_blocks = {int(block["block_index"]) for block in catalog}
    if set(owners) != expected_blocks:
        raise ValueError("Checkpoint block owners do not match the input block catalog")
    shards = []
    for rank in range(identity["world_size"]):
        path = checkpoint / f"rank-{rank}.pt"
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if set(saved) != {*keys, "model"} or any(saved[key] != identity[key] for key in keys):
            raise ValueError(f"Invalid inference shard {path.name}")
        shards.append(saved["model"])
    model = _build_model(config, catalog, geometry_dim)
    tensors = model.state_dict()
    if set(tensors) != set().union(*(set(shard) for shard in shards)):
        raise ValueError("Checkpoint tensor names do not match the model")
    for name, value in tensors.items():
        sources = {rank: shard[name] for rank, shard in enumerate(shards) if name in shard}
        if name.startswith(("stems.", "post_global_blocks.", "heads.")):
            owner = owners[int(name.split(".")[1])]
            if set(sources) != {owner} or sources[owner].shape != value.shape:
                raise ValueError(f"Invalid block-owned tensor {name}")
        elif len(sources) != len(shards):
            raise ValueError(f"Global tensor missing from one or more shards: {name}")
        parts = list(sources.values())
        if not all(part.dtype == value.dtype for part in parts):
            raise ValueError(f"Tensor dtype differs for {name}")
        if all(part.shape == value.shape for part in parts):
            if not all(torch.equal(parts[0], part) for part in parts[1:]):
                raise ValueError(f"Replicated tensor values differ for {name}")
            value.copy_(parts[0])
        else:
            if (any(part.shape[1:] != value.shape[1:] for part in parts)
                    or sum(part.shape[0] for part in parts) != value.shape[0]):
                raise ValueError(f"Invalid tensor partition for {name}")
            for destination, part in zip(value.split([part.shape[0] for part in parts]), parts):
                destination.copy_(part)
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor {name}")
    normalization = dict(config["normalization"])
    normalization["turbulent_stats_path"] = checkpoint / normalization["turbulent_stats_path"]
    normalizer = create_normalizer_from_metadata(config_path, **normalization)
    return model, normalizer, config["fsb"]


def _freestream_state(flow: torch.Tensor) -> torch.Tensor:
    """ADflow primitive reference state for liftIndex=2 and unit reference length."""
    cv1, eddy_vis_inf_ratio = 7.1, 0.009
    lower, upper = 0.0, cv1 + eddy_vis_inf_ratio + 1.0
    for _ in range(60):
        chi = (lower + upper) * 0.5
        if chi**4 / (chi**3 + cv1**3) < eddy_vis_inf_ratio:
            lower = chi
        else:
            upper = chi
    mach, alpha, reynolds = flow.unbind(dim=1)
    speed = mach * 1.4**0.5
    angle = torch.deg2rad(alpha)
    nu = ((lower + upper) * 0.5) * (speed / reynolds)
    return torch.stack((torch.ones_like(nu), speed * angle.cos(), speed * angle.sin(),
                        torch.zeros_like(nu), torch.ones_like(nu), nu), dim=1)


@torch.inference_mode()
def predict_wing(model, normalizer, fsb: dict, batch: dict, frame: dict):
    """Return nondimensional primitive fields in the original wing frame."""
    flow = batch["flow_conditions"]
    device = flow.device
    bridge = I2SBScheduler(
        num_timesteps=fsb["num_timesteps"], beta_max=fsb["beta_max"],
        beta_schedule="symmetric_sine", prediction_type="x0", clip_sample=False,
    ).to(device)
    nodes = fsb["inference_timesteps"]
    if nodes[0] != bridge.num_timesteps - 1 or nodes[-1] != 0 or any(
        current <= following for current, following in zip(nodes, nodes[1:])
    ):
        raise ValueError("FSB nodes must descend strictly from T-1 to zero")
    state = normalizer.transform(_freestream_state(flow)[:, :, None, None, None])
    blocks = batch["blocks"]
    initial = {b: state.expand(-1, -1, *block["coords"].shape[-3:]) for b, block in blocks.items()}
    current = initial
    for time, following in zip(nodes, nodes[1:]):
        timesteps = torch.full((len(flow),), time, device=device, dtype=torch.long)
        predicted = model(batch["geometry"], flow, blocks, initial_field=current, timesteps=timesteps)
        current = predicted if following == 0 else {
            b: bridge.w0[following] * field + bridge.w1[following] * initial[b]
            for b, field in predicted.items()
        }
    return original_frame_fields(normalizer.inverse_transform_blocks(current), [frame])
