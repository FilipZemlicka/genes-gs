"""Config-driven loading and resetting of extra Genesis scene entities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(slots=True)
class ManagedAsset:
    name: str
    cfg: Any
    entity: Any
    default_position: torch.Tensor | None = None
    default_quaternion: torch.Tensor | None = None
    default_internal_q: torch.Tensor | None = None
    internal_dof_indices: tuple[int, ...] = ()


class SceneAssetManager:
    """Create configured assets and own their vectorized reset state."""

    SUPPORTED_TYPES = {"urdf", "mjcf", "mesh", "box", "sphere", "cylinder"}

    def __init__(self, cfg: Any, project_root: Path):
        self.cfg = cfg
        self.project_root = project_root.resolve()
        self.assets: dict[str, ManagedAsset] = {}
        self.device: torch.device | None = None
        self.num_envs = 0

    def add_to_scene(self, scene: Any, gs: Any) -> None:
        for name, asset_cfg in getattr(self.cfg, "entities", {}).items():
            if not bool(asset_cfg.get("enabled", True)):
                continue
            if name in self.assets:
                raise ValueError(f"Duplicate scene asset name: {name}")
            kind = str(asset_cfg.type).lower()
            if kind not in self.SUPPORTED_TYPES:
                supported = ", ".join(sorted(self.SUPPORTED_TYPES))
                raise ValueError(f"Asset {name!r} has unsupported type {kind!r}; expected one of {supported}")
            entity = scene.add_entity(self._make_morph(str(name), kind, asset_cfg, gs), name=str(name))
            self.assets[str(name)] = ManagedAsset(str(name), asset_cfg, entity)

    def _make_morph(self, name: str, kind: str, cfg: Any, gs: Any) -> Any:
        pose, options = cfg.get("pose", {}), cfg.get("options", {})
        common = {
            "pos": tuple(pose.get("position", (0.0, 0.0, 0.0))),
            "quat": tuple(pose.get("quaternion", (1.0, 0.0, 0.0, 0.0))),
            "visualization": bool(options.get("visualization", True)),
            "collision": bool(options.get("collision", True)),
        }
        if kind in {"urdf", "mjcf", "mesh"}:
            if "file" not in cfg:
                raise ValueError(f"Asset {name!r} of type {kind!r} requires 'file'")
            path = (self.project_root / str(cfg.file)).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Scene asset {name!r} was not found: {path}")
            common.update(file=str(path), scale=options.get("scale", 1.0))
        if kind == "urdf":
            return gs.morphs.URDF(
                **common, fixed=bool(options.get("fixed", False)),
                merge_fixed_links=bool(options.get("merge_fixed_links", False)),
                batch_fixed_verts=bool(options.get("batch_fixed_verts", False)),
            )
        if kind == "mjcf":
            return gs.morphs.MJCF(
                **common, batch_fixed_verts=bool(options.get("batch_fixed_verts", False))
            )
        if kind == "mesh":
            return gs.morphs.Mesh(
                **common, fixed=bool(options.get("fixed", False)),
                batch_fixed_verts=bool(options.get("batch_fixed_verts", False)),
            )
        if kind == "box":
            return gs.morphs.Box(**common, size=tuple(cfg.size), fixed=bool(options.get("fixed", False)))
        if kind == "sphere":
            return gs.morphs.Sphere(
                **common, radius=float(cfg.radius), fixed=bool(options.get("fixed", False))
            )
        return gs.morphs.Cylinder(
            **common, radius=float(cfg.radius), height=float(cfg.height),
            fixed=bool(options.get("fixed", False)),
        )

    @torch.no_grad()
    def finalize_after_build(self, device: torch.device, num_envs: int) -> None:
        self.device, self.num_envs = torch.device(device), int(num_envs)
        for asset in self.assets.values():
            entity = asset.entity
            asset.default_position = entity.get_pos(relative=True)[0].detach().clone()
            asset.default_quaternion = entity.get_quat(relative=True)[0].detach().clone()
            # A free root is reset via set_pos/set_quat. Capture only internal joints.
            indices: list[int] = []
            for joint in entity.joints:
                if int(joint.link.parent_idx) != -1:
                    indices.extend(int(i) for i in joint.dofs_idx_local)
            asset.internal_dof_indices = tuple(indices)
            if indices:
                asset.default_internal_q = entity.get_dofs_position(indices)[0].detach().clone()

    def get(self, name: str) -> Any:
        try:
            return self.assets[name].entity
        except KeyError as exc:
            available = ", ".join(self.assets) or "<none>"
            raise KeyError(f"Unknown scene asset {name!r}; available: {available}") from exc

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.assets)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        if self.device is None:
            raise RuntimeError("Asset manager was not finalized after scene.build()")
        ids = env_ids.to(device=self.device, dtype=torch.long)
        for asset in self.assets.values():
            self._reset_one(asset, ids)

    def _sample_root_pose(self, asset: ManagedAsset, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.device is not None
        assert asset.default_position is not None and asset.default_quaternion is not None
        reset_cfg = asset.cfg.get("reset", {})
        mode = str(reset_cfg.get("mode", "default")).lower()
        position = asset.default_position.expand(count, -1).clone()
        quaternion = asset.default_quaternion.expand(count, -1).clone()
        if mode == "default":
            return position, quaternion
        if mode != "uniform":
            raise ValueError(f"Asset {asset.name!r} reset.mode must be 'default' or 'uniform', got {mode!r}")
        if "position_range" in reset_cfg:
            limits = reset_cfg.position_range
            low = torch.tensor(limits.low, dtype=torch.float32, device=self.device)
            high = torch.tensor(limits.high, dtype=torch.float32, device=self.device)
            if low.shape != (3,) or high.shape != (3,) or bool((low > high).any()):
                raise ValueError(f"Asset {asset.name!r} requires valid 3D position_range low/high")
            position = low + torch.rand(count, 3, device=self.device) * (high - low)
        if "yaw_range" in reset_cfg:
            low, high = (float(x) for x in reset_cfg.yaw_range)
            if low > high:
                raise ValueError(f"Asset {asset.name!r} yaw_range low must not exceed high")
            yaw = low + torch.rand(count, device=self.device) * (high - low)
            half, zero = 0.5 * yaw, torch.zeros_like(yaw)
            yaw_q = torch.stack((torch.cos(half), zero, zero, torch.sin(half)), 1)
            quaternion = self._quat_multiply(yaw_q, quaternion)
        return position, quaternion

    @staticmethod
    def _quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        aw, ax, ay, az = a.unbind(1); bw, bx, by, bz = b.unbind(1)
        return torch.stack((
            aw*bw - ax*bx - ay*by - az*bz,
            aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
        ), 1)

    @torch.no_grad()
    def _reset_one(self, asset: ManagedAsset, ids: torch.Tensor) -> None:
        entity = asset.entity
        position, quaternion = self._sample_root_pose(asset, ids.numel())
        entity.set_pos(position, envs_idx=ids, zero_velocity=False, relative=True)
        entity.set_quat(quaternion, envs_idx=ids, zero_velocity=False, relative=True)
        if asset.internal_dof_indices:
            assert asset.default_internal_q is not None
            entity.set_dofs_position(
                asset.default_internal_q.expand(ids.numel(), -1),
                list(asset.internal_dof_indices), envs_idx=ids, zero_velocity=False,
            )
        if entity.n_dofs:
            entity.set_dofs_velocity(
                torch.zeros(ids.numel(), entity.n_dofs, device=self.device),
                list(range(entity.n_dofs)), envs_idx=ids,
            )
