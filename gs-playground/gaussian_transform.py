"""Rigid transforms for named Gaussian objects already loaded by GS-Playground."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _quaternion_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply WXYZ quaternions with broadcasting."""
    w1, x1, y1, z1 = left.unbind(-1)
    w2, x2, y2, z2 = right.unbind(-1)
    return torch.stack((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dim=-1)


def _rotate(quaternion: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    xyz = quaternion[1:].expand_as(points)
    uv = torch.linalg.cross(xyz, points, dim=-1)
    uuv = torch.linalg.cross(xyz, uv, dim=-1)
    return points + 2.0 * (quaternion[0] * uv + uuv)


@torch.no_grad()
def transform_gaussian_object(
    renderer,
    object_name: str,
    position: Sequence[float],
    quaternion_wxyz: Sequence[float],
    scale: float = 1.0,
) -> None:
    """Apply one world transform to one Gaussian object in a loaded renderer."""
    if object_name not in renderer.gaussian_start_indices:
        raise KeyError(f"Gaussian object {object_name!r} is not loaded")
    if len(position) != 3 or len(quaternion_wxyz) != 4:
        raise ValueError("Gaussian position must have 3 and quaternion must have 4 values")
    if not float(scale) > 0.0:
        raise ValueError("Gaussian scale must be positive")

    start = int(renderer.gaussian_start_indices[object_name])
    end = int(renderer.gaussian_end_indices[object_name])
    gaussians = renderer.gaussians
    device, dtype = gaussians.xyz.device, gaussians.xyz.dtype
    translation = torch.as_tensor(position, dtype=dtype, device=device)
    quaternion = torch.as_tensor(quaternion_wxyz, dtype=dtype, device=device)
    norm = torch.linalg.vector_norm(quaternion)
    if not torch.isfinite(norm) or float(norm) < 1e-8:
        raise ValueError("Gaussian quaternion must be finite and non-zero")
    quaternion = quaternion / norm

    original_xyz = gaussians.xyz[start:end].clone()
    original_rot = gaussians.rot[start:end].clone()
    transformed_xyz = _rotate(quaternion, original_xyz * float(scale)) + translation
    transformed_rot = _quaternion_multiply(quaternion.expand_as(original_rot), original_rot)
    gaussians.xyz[start:end].copy_(transformed_xyz)
    gaussians.rot[start:end].copy_(transformed_rot)
    gaussians.scale[start:end].mul_(float(scale))

