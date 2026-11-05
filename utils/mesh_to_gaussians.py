"""Create a degree-zero 3D Gaussian surface model from a triangle mesh."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


SH_C0 = 0.28209479177387814


@dataclass(frozen=True)
class GaussianSurface:
    xyz: np.ndarray
    rotation_wxyz: np.ndarray
    scale: np.ndarray
    opacity: np.ndarray
    sh_dc: np.ndarray

    def __len__(self) -> int:
        return self.xyz.shape[0]


def load_triangle_mesh(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(Path(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry()
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"No triangles found in mesh: {path}")
    return loaded


def _surface_samples(
    mesh: trimesh.Trimesh, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = double_area > 1e-14
    if not np.any(valid):
        raise ValueError("Mesh contains no non-degenerate triangles")
    triangles = triangles[valid]
    cross = cross[valid]
    double_area = double_area[valid]

    face_ids = rng.choice(len(triangles), size=count, p=double_area / double_area.sum())
    selected = triangles[face_ids]
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    points = (
        (1.0 - u)[:, None] * selected[:, 0]
        + (u * (1.0 - v))[:, None] * selected[:, 1]
        + (u * v)[:, None] * selected[:, 2]
    )
    normals = cross[face_ids] / double_area[face_ids, None]
    return points.astype(np.float32), normals.astype(np.float32)


def _normal_frames_wxyz(normals: np.ndarray) -> np.ndarray:
    """Return rotations whose local Z axes coincide with surface normals."""

    helper = np.zeros_like(normals)
    use_x = np.abs(normals[:, 0]) < 0.9
    helper[use_x, 0] = 1.0
    helper[~use_x, 1] = 1.0
    tangent = np.cross(helper, normals)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    bitangent = np.cross(normals, tangent)
    frames = np.stack((tangent, bitangent, normals), axis=-1)
    quat_xyzw = Rotation.from_matrix(frames).as_quat().astype(np.float32)
    return quat_xyzw[:, [3, 0, 1, 2]]


def mesh_to_gaussian_surface(
    mesh: trimesh.Trimesh,
    count: int,
    *,
    color: tuple[float, float, float] = (0.02, 0.02, 0.02),
    opacity: float = 0.95,
    tangent_scale: float = 0.70,
    normal_scale: float = 0.18,
    seed: int = 0,
) -> GaussianSurface:
    if count <= 0:
        raise ValueError("count must be positive")
    if not all(0.0 <= value <= 1.0 for value in color):
        raise ValueError("color components must be in [0, 1]")
    if not 0.0 < opacity < 1.0:
        raise ValueError("opacity must be strictly between 0 and 1")
    if tangent_scale <= 0.0 or normal_scale <= 0.0:
        raise ValueError("Gaussian scale multipliers must be positive")

    points, normals = _surface_samples(mesh, count, np.random.default_rng(seed))
    rotations = _normal_frames_wxyz(normals)
    spacing = np.sqrt(float(mesh.area) / count)
    scales = np.empty((count, 3), dtype=np.float32)
    scales[:, :2] = max(spacing * tangent_scale, 1e-5)
    scales[:, 2] = max(spacing * normal_scale, 1e-5)
    rgb = np.asarray(color, dtype=np.float32)
    sh_dc = np.broadcast_to((rgb - 0.5) / SH_C0, (count, 3)).copy()
    return GaussianSurface(
        xyz=points,
        rotation_wxyz=rotations,
        scale=scales,
        opacity=np.full(count, opacity, dtype=np.float32),
        sh_dc=sh_dc,
    )


def write_3dgs_ply(surface: GaussianSurface, path: str | Path) -> None:
    """Write the subset of the standard 3DGS PLY format used by GS-Playground."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "x", "y", "z", "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    )
    vertices = np.empty(len(surface), dtype=np.dtype([(name, "<f4") for name in fields]))
    for axis, name in enumerate(("x", "y", "z")):
        vertices[name] = surface.xyz[:, axis]
    for name in ("nx", "ny", "nz"):
        vertices[name] = 0.0
    for axis, name in enumerate(("f_dc_0", "f_dc_1", "f_dc_2")):
        vertices[name] = surface.sh_dc[:, axis]
    clipped_opacity = np.clip(surface.opacity, 1e-6, 1.0 - 1e-6)
    vertices["opacity"] = np.log(clipped_opacity / (1.0 - clipped_opacity))
    for axis, name in enumerate(("scale_0", "scale_1", "scale_2")):
        vertices[name] = np.log(np.maximum(surface.scale[:, axis], 1e-8))
    for axis, name in enumerate(("rot_0", "rot_1", "rot_2", "rot_3")):
        vertices[name] = surface.rotation_wxyz[:, axis]

    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(surface)}"]
    header.extend(f"property float {name}" for name in fields)
    header.extend(("end_header", ""))
    with output.open("wb") as ply_file:
        ply_file.write("\n".join(header).encode("ascii"))
        vertices.tofile(ply_file)
