"""GPU-resident Gaussian cameras for batches of Genesis environments."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, isqrt, radians, tan
import os
from pathlib import Path
import sys

import torch

from core.camera import MountedCameraConfig
from utils.gaussians import collect_upstream_g1_gaussians
from .gaussian_scene import cuda_toolkit, gaussian_scene
from .pose_bridge import camera_matrix


def prepare_cuda_backend(scenario, settings):
    toolkit = cuda_toolkit(scenario, settings.get("cuda_home"))
    if toolkit is not None:
        nvcc = toolkit / "bin/nvcc"
        if not nvcc.is_file():
            raise FileNotFoundError(f"CUDA compiler not found: {nvcc}")
        os.environ["CUDA_HOME"] = str(toolkit)
        os.environ.setdefault("PYTORCH_NVCC", str(nvcc.resolve()))
    os.environ.setdefault("MAX_JOBS", str(settings.get("compile_jobs", 2)))
    # Genesis dependencies can select stdlib distutils through pip before
    # PyTorch's extension loader first imports setuptools, on Python <= 3.11.
    distutils_key = "SETUPTOOLS_USE_DISTUTILS"
    use_stdlib = sys.version_info < (3, 12) and "pip" in sys.modules and "setuptools" not in sys.modules
    previous = os.environ.get(distutils_key)
    if use_stdlib:
        os.environ[distutils_key] = "stdlib"
    try:
        from torch.utils import cpp_extension
        if toolkit is not None:
            cpp_extension.CUDA_HOME = str(toolkit)
        from gaussian_renderer import load_ply
        from gsplat.cuda import _backend, _wrapper
    except ImportError as exc:
        raise RuntimeError("Install requirements-gs.txt in the Genesis Python environment") from exc
    finally:
        if use_stdlib:
            if previous is None:
                del os.environ[distutils_key]
            else:
                os.environ[distutils_key] = previous
    if _backend._C is None:
        raise RuntimeError(
            "gsplat CUDA extension is unavailable. Load a CUDA toolkit with nvcc "
            f"compatible with this PyTorch build (CUDA {torch.version.cuda}). "
            "Set CUDA_HOME, student.gs.cuda_home or video.gs.cuda_home to the toolkit directory containing bin/nvcc."
        )
    return load_ply, _wrapper


def _rotation(quaternion):
    """Convert unit WXYZ quaternions to active rotation matrices."""
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), dim=-1).unflatten(-1, (3, 3))


@dataclass(slots=True)
class _Layer:
    means: torch.Tensor
    covariances: torch.Tensor
    opacity: torch.Tensor
    colors: torch.Tensor
    degree: int


class CUDAPoseBridge:
    """Render one camera per selected environment on its physics device.

    PLY resources are loaded/uploaded once. Each render reads a SceneState and
    returns [N, H, W, 3] CUDA RGB in the selected order, float32 in [0, 1] or uint8.
    """

    @torch.no_grad()
    def __init__(self, scenario, camera, state, *, settings=None, dtype=torch.float32):
        settings = settings or {}
        self.batch_size = settings.get("batch_size", 4)
        self.radius_clip = settings.get("radius_clip", 0.0)
        sh_degree = settings.get("sh_degree")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("GS batch_size must be a positive integer")
        if not isfinite(self.radius_clip) or self.radius_clip < 0:
            raise ValueError("GS radius_clip must be finite and non-negative")
        if sh_degree is not None and (type(sh_degree) is not int or not 0 <= sh_degree <= 3):
            raise ValueError("GS sh_degree must be null or an integer from 0 to 3")
        if dtype not in (torch.float32, torch.uint8):
            raise ValueError("GS output dtype must be float32 or uint8")
        self.device = state.robot.links.position.device
        if self.device.type != "cuda":
            raise ValueError("The in-process GS bridge requires Genesis tensors on CUDA")
        load_ply, self._kernels = prepare_cuda_backend(scenario, settings)
        self.dtype = dtype
        self.shape = (camera.height, camera.width, 3)
        self._link_names = state.robot.links.names
        self._mounted_index = self._link_names.index(camera.link) if isinstance(camera, MountedCameraConfig) else None
        with torch.cuda.device(self.device):
            self._camera_origin = torch.tensor(camera.position, device=self.device, dtype=torch.float32)
            # GS-Playground uses this same camera basis, with Y and Z flipped for gsplat.
            basis = camera_matrix(camera.position, camera.look_at, camera.up)
            self._camera_axes = torch.as_tensor(basis, device=self.device) * self._camera_origin.new_tensor((1, -1, -1))
            focal = camera.height / (2 * tan(radians(camera.fov) / 2))
            self._intrinsics = self._camera_origin.new_tensor(
                ((focal, 0, camera.width/2), (0, focal, camera.height/2), (0, 0, 1)))
            self._homogeneous = self._camera_origin.new_tensor((0, 0, 0, 1))

            cfg = gaussian_scene(scenario, settings)
            files, robot_links = collect_upstream_g1_gaussians(
                None, cfg["robot"]["gaussian_dir"], self._link_names)
            self._robot_indices = torch.tensor([self._link_names.index(robot_links[name]) for name in files],
                                               device=self.device, dtype=torch.long)
            self._asset_indices = tuple(
                (name, state.assets[name].links.names.index(spec["pose_link"])) for name, spec in cfg["assets"].items())
            layers = [(path, {}) for path in files.values()]
            layers.extend((spec["gaussian_file"], spec) for spec in cfg["assets"].values())
            room = cfg["room"]
            self._room_pose = None
            self._use_room_state = False
            if room["enabled"]:
                self._room_pose = (self._camera_origin.new_tensor(room["position"]),
                                   self._camera_origin.new_tensor(room["quaternion"]))
                self._use_room_state = "room" not in settings and state.room is not None
                layers.append((room["gaussian_file"], {"scale": room["scale"]}))
            self._layer_count = len(layers)
            self._groups = self._load_groups(load_ply, layers, sh_degree)

    def _load_groups(self, load_ply, specs, sh_degree):
        # Similar-sized parts can share a projection launch. Bucket sizes bound
        # padding while the large chair and room remain individually shared.
        buckets = defaultdict(list)
        for index, (path, transform) in enumerate(specs):
            layer = self._load_layer(load_ply, path, transform, sh_degree)
            buckets[layer.degree, (len(layer.means)-1).bit_length()].append((index, layer))
        groups = []
        for (degree, _), entries in buckets.items():
            indices, layers = zip(*entries)
            max_points = max(len(layer.means) for layer in layers)
            tensors = []
            for field in ("means", "covariances", "opacity", "colors"):
                values = [getattr(layer, field) for layer in layers]
                if len(values) == 1:
                    packed = values[0].unsqueeze(0)
                else:
                    # Opacity zero prevents padding from reaching the tile sort.
                    packed = values[0].new_zeros((len(layers), max_points, *values[0].shape[1:]))
                    for target, value in zip(packed, values):
                        target[:len(value)].copy_(value)
                tensors.append(packed)
            groups.append((torch.tensor(indices, device=self.device, dtype=torch.long), _Layer(*tensors, degree)))
        return tuple(groups)

    def _load_layer(self, load_ply, path, transform, sh_degree):
        try:
            data = load_ply(Path(path))
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"Cannot load Gaussian PLY {path}: {exc}") from exc
        xyz, quaternion, scale, opacity, sh = (
            torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for value in (data.xyz, data.rot, data.scale, data.opacity, data.sh))
        scale.mul_(transform.get("scale", 1.0))
        xyz.mul_(transform.get("scale", 1.0))
        covariance, _ = self._kernels.quat_scale_to_covar_preci(quaternion, scale, compute_preci=False, triu=True)
        if "quaternion" in transform:
            rotation = _rotation(torch.nn.functional.normalize(xyz.new_tensor(transform["quaternion"]), dim=0))
            xyz = xyz @ rotation.T
            i, j = torch.triu_indices(3, 3, device=self.device)
            matrices = torch.empty((xyz.shape[0], 3, 3), dtype=xyz.dtype, device=self.device)
            matrices[:, i, j] = covariance
            matrices[:, j, i] = covariance
            covariance = (rotation @ matrices @ rotation.T)[:, i, j].contiguous()
        if "position" in transform:
            xyz.add_(xyz.new_tensor(transform["position"]))
        colors = sh.reshape(len(xyz), -1, 3)
        degree = isqrt(colors.shape[1]) - 1
        if sh_degree is not None:
            degree = min(degree, sh_degree)
        colors = ((colors[:, 0] * 0.28209479177387814 + 0.5).clamp_min_(0) if degree == 0 else
                  colors[:, :(degree+1)**2].contiguous())
        return _Layer(xyz, covariance, opacity, colors, degree)

    def _views(self, state, selection):
        links = state.robot.links
        robot_pos, robot_quat = links.position[selection], links.quaternion[selection]
        batch = len(robot_pos)
        camera_pos = self._camera_origin.expand(batch, -1)
        camera_axes = self._camera_axes.expand(batch, -1, -1)
        if self._mounted_index is not None:
            axes = _rotation(robot_quat[:, self._mounted_index])
            camera_pos = robot_pos[:, self._mounted_index] + (axes @ camera_pos[..., None]).squeeze(-1)
            camera_axes = axes @ camera_axes

        positions = [robot_pos.index_select(1, self._robot_indices)]
        quaternions = [robot_quat.index_select(1, self._robot_indices)]
        for name, index in self._asset_indices:
            asset = state.assets[name].links
            positions.append(asset.position[selection, index:index+1])
            quaternions.append(asset.quaternion[selection, index:index+1])
        if self._room_pose is not None:
            if self._use_room_state:
                positions.append(state.room.position[selection, None])
                quaternions.append(state.room.quaternion[selection, None])
            else:
                position, quaternion = self._room_pose
                positions.append(position.expand(batch, 1, -1))
                quaternions.append(quaternion.expand(batch, 1, -1))
        local_axes = _rotation(torch.cat(quaternions, dim=1))
        camera_delta = camera_pos[:, None] - torch.cat(positions, dim=1)
        world_to_camera = camera_axes.transpose(-1, -2)[:, None]
        rotation = world_to_camera @ local_axes
        translation = -(world_to_camera @ camera_delta[..., None])
        bottom = self._homogeneous.expand(batch, self._layer_count, 1, -1)
        views = torch.cat((torch.cat((rotation, translation), dim=-1), bottom), dim=-2)
        return views.transpose(0, 1).contiguous(), local_axes.transpose(0, 1), camera_delta.transpose(0, 1)

    def _render_batch(self, state, selection):
        views, axes, camera_delta = self._views(state, selection)
        batch = views.shape[1]
        height, width, _ = self.shape
        projected = []
        for group_indices, group in self._groups:
            intrinsics = self._intrinsics.expand(len(group_indices), batch, -1, -1)
            parts, images, ids, radii, points, depths, conics, _ = self._kernels.fully_fused_projection(
                group.means, group.covariances, None, None, views.index_select(0, group_indices), intrinsics, width, height,
                packed=True, radius_clip=self.radius_clip, opacities=group.opacity)
            colors = group.colors[parts, ids]
            if group.degree:
                # Match GS-Playground's SH evaluation in environment axes.
                scene_parts = group_indices.index_select(0, parts)
                direction = (axes[scene_parts, images] @ group.means[parts, ids, :, None]).squeeze(-1)
                direction.sub_(camera_delta[scene_parts, images])
                colors = (self._kernels.spherical_harmonics(group.degree, direction, colors) + 0.5).clamp_min_(0)
            projected.append((images, ids, radii, points, depths, conics, colors, group.opacity[parts, ids]))
        # A single depth sort and alpha composite also handles occlusion across layers.
        images, ids, radii, points, depths, conics, colors, opacity = (torch.cat(part) for part in zip(*projected))
        tile = 16
        tiles_x, tiles_y = (width+tile-1)//tile, (height+tile-1)//tile
        _, intersections, flattened = self._kernels.isect_tiles(
            points, radii, depths, tile, tiles_x, tiles_y, packed=True,
            n_images=batch, image_ids=images, gaussian_ids=ids)
        offsets = self._kernels.isect_offset_encode(intersections, batch, tiles_x, tiles_y)
        rgb, _ = self._kernels.rasterize_to_pixels(
            points, conics, colors, opacity, width, height, tile, offsets, flattened, packed=True)
        return rgb

    @torch.no_grad()
    def render(self, state, env_ids=None, *, out=None):
        """Render all worlds or select worlds with a slice or a CUDA int64 index tensor."""
        links = state.robot.links
        if links.position.device != self.device or links.names != self._link_names:
            raise ValueError("SceneState does not match the GS bridge's device or robot topology")
        if env_ids is None or isinstance(env_ids, slice):
            selected = range(state.num_envs)[env_ids if env_ids is not None else slice(None)]
            if selected.step != 1:
                raise ValueError("Use a CUDA index tensor for a strided GS selection")
        elif isinstance(env_ids, torch.Tensor) and env_ids.device == self.device and env_ids.ndim == 1 and env_ids.dtype == torch.long:
            selected = env_ids
        else:
            raise ValueError("GS env_ids must be a slice or a CUDA int64 vector on the scene device")
        output_shape = (len(selected), *self.shape)
        if out is not None and (out.shape != output_shape or out.device != self.device or out.dtype != self.dtype):
            raise ValueError("GS output buffer must match the requested shape, device and dtype")
        with torch.cuda.device(self.device):
            if out is None and 0 < len(selected) <= self.batch_size:
                indices = slice(selected.start, selected.stop) if isinstance(selected, range) else selected
                rgb = self._render_batch(state, indices).clamp_(0, 1)
                return rgb if self.dtype == torch.float32 else rgb.mul_(255).round_().to(torch.uint8)
            output = torch.empty(output_shape, device=self.device, dtype=self.dtype) if out is None else out
            for start in range(0, len(selected), self.batch_size):
                end = min(start+self.batch_size, len(selected))
                selection = (slice(selected.start+start, selected.start+end) if isinstance(selected, range) else
                             selected[start:end])
                rgb = self._render_batch(state, selection).clamp_(0, 1)
                if self.dtype == torch.uint8:
                    rgb.mul_(255).round_()
                output[start:end].copy_(rgb)
        return output
