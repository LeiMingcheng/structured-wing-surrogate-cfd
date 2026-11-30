"""Cabin rigid-frame inputs; field units and physical evaluation stay unchanged."""
import torch


def rotate_channels(values, angle_deg):
    """Rotate vector channels in XY by +angle; preserve the spanwise component."""
    angle = torch.deg2rad(angle_deg.to(device=values.device, dtype=values.dtype))
    shape = (values.shape[0],) + (1,) * (values.ndim - 2)
    c, s = angle.cos().reshape(shape), angle.sin().reshape(shape)
    result = values.clone()
    result[:, 0] = c * values[:, 0] - s * values[:, 1]
    result[:, 1] = s * values[:, 0] + c * values[:, 1]
    return result


def transform_model_batch(batch, frames, *, chord_scale=False):
    """Transform only model coordinates, velocity labels, AoA and absolute twist.

    IJK, physical cell volumes and force references are retained. The first
    seven geometry entries remain the original generating-planform descriptors;
    no approximate refit of the rotated curved leading-edge line is performed.
    Section-local x/c,y/c profiles are intrinsic and stay unchanged.
    """
    first = next(iter(batch['blocks'].values()))['coords']
    theta = first.new_tensor([frame['cabin_twist_deg'] for frame in frames])
    origin = first.new_tensor([frame['cabin_le'] for frame in frames])[:, :, None, None, None]
    scale = first.new_tensor([frame['cabin_chord'] if chord_scale else 1. for frame in frames])[:, None, None, None, None]
    out = dict(batch)
    geometry = batch['geometry'].clone()
    geometry[:, 7:14] -= theta[:, None]
    geometry[:, 7] = 0.
    out['geometry'] = geometry
    flow = batch['flow_conditions'].clone()
    flow[:, 1] += theta
    out['flow_conditions'] = flow
    out['blocks'] = {}
    for b, block in batch['blocks'].items():
        coords = block['coords'].clone()
        coords[:, :3] = rotate_channels(coords[:, :3]-origin, theta)/scale
        out['blocks'][b] = {**block, 'coords': coords}
        if 'target' in block:
            target = block['target'].clone()
            target[:, 1:4] = rotate_channels(target[:, 1:4], theta)
            out['blocks'][b]['target'] = target
    return out


def original_frame_fields(fields, frames):
    """Inverse-rotate physical predictions, after the field inverse normalizer."""
    result = {}
    for b, values in fields.items():
        theta = values.new_tensor([-frame['cabin_twist_deg'] for frame in frames])
        out = values.clone()
        out[:, 1:4] = rotate_channels(values[:, 1:4], theta)
        result[b] = out
    return result
