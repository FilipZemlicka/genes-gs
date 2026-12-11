"""Small physics interface driven solely by a typed Scenario.

    from core import Scenario, RobotConfig
    from utils.modules import integration

    Genesis = integration("genesis/genesis.py").Genesis
    with Genesis(Scenario(robot=RobotConfig(name="robot", file="robot.urdf"))) as sim:
        state = sim.get_state()
        sim.set_targets(state.robot.joints.position)
        sim.step()  # exactly one Scenario.dt physics step

Loading through integration() avoids shadowing the installed `genesis` package.
This module has no task, reward, policy, curriculum or YAML dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, sleep
import torch

from core.assets import AssetConfig
from core.camera import MountedCameraConfig
from core.robot import RobotConfig
from core.scenario import Scenario
from core.state import AssetState, CameraState, ContactState, JointState, LinkState, RobotState, RoomState, SceneState


@dataclass(slots=True)
class _EntityLayout:
    joint_names: tuple[str, ...]
    dof_indices: list[int]
    link_names: tuple[str, ...]
    parent_names: tuple[str | None, ...]
    child_link_names: tuple[str, ...]
    child_link_indices: torch.Tensor
    root_index: int


class Genesis:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.step_count = 0
        self._next_step_time = None
        self._closed = False
        self._state_cache = None
        self._camera_cache = {}
        self._state_layouts = {}
        self._validate_files()
        import genesis as gs

        if not getattr(gs, "_initialized", False):
            if scenario.backend == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("Scenario requests CUDA, but CUDA is unavailable")
            gs.init(backend=gs.gpu if scenario.backend == "cuda" else gs.cpu,
                    seed=scenario.seed, logging_level="warning")
        self.device = torch.device(gs.device)
        self._link_com_frame = getattr(getattr(gs, "link_ref_frame", None), "link_COM", None)
        self.stage = torch.zeros(scenario.num_envs, dtype=torch.long, device=self.device)
        self._stage_physics_steps = torch.zeros_like(self.stage)
        self._joint_targets = None
        self._joint_lower_limits = None
        self._joint_upper_limits = None
        self._joint_velocity_limit = None
        if self.device.type != scenario.backend:
            raise RuntimeError("Genesis is already initialized on a different backend")
        self.scene = gs.Scene(
            show_viewer=not scenario.headless,
            viewer_options=gs.options.ViewerOptions(realtime_factor=None),
            sim_options=gs.options.SimOptions(dt=scenario.dt, gravity=scenario.gravity),
            rigid_options=gs.options.RigidOptions(
                enable_collision=scenario.collision,
                enable_self_collision=scenario.self_collision,
                enable_adjacent_collision=scenario.adjacent_collision,
                enable_neutral_collision=scenario.neutral_collision,
            ),
        )
        try:
            if scenario.ground:
                self.scene.add_entity(gs.morphs.Plane(), name="ground")
            self.robot = self._spawn(gs, scenario.robot)
            self.assets = {asset.name: self._spawn(gs, asset) for asset in scenario.assets}
            self.room = self._spawn(gs, scenario.room) if scenario.room and scenario.room.file else None
            self.cameras = {
                camera.name: self.scene.add_camera(
                    res=(camera.width, camera.height), pos=camera.position,
                    lookat=camera.look_at, up=camera.up, fov=camera.fov,
                    env_idx=camera.env_index, GUI=False,
                ) for camera in scenario.cameras
            }
            self.scene.build(n_envs=scenario.num_envs, env_spacing=scenario.env_spacing)
            self.joint_names, self._joint_indices = self._joints(self.robot, scenario.robot.joint_names)
            self._configure_robot()
            self._room_position = torch.tensor(scenario.room.pose.position, dtype=torch.float32, device=self.device).expand(scenario.num_envs, -1).clone() if scenario.room else None
            self._room_quaternion = torch.tensor(scenario.room.pose.quaternion, dtype=torch.float32, device=self.device).expand(scenario.num_envs, -1).clone() if scenario.room else None
            self._initial_state = self.get_state()
            # Keep the initial reset template separate from user-visible cache.
            self.invalidate_state_cache()
        except BaseException:
            self.close()
            raise

    def _validate_files(self):
        s = self.scenario
        for entity in (s.robot, *s.assets, *((s.room,) if s.room else ())):
            if entity.file is not None and not s.resolve_path(entity.file).is_file():
                raise FileNotFoundError(s.resolve_path(entity.file))
        if s.room and s.room.gaussian_file and not s.resolve_path(s.room.gaussian_file).is_file():
            raise FileNotFoundError(s.resolve_path(s.room.gaussian_file))
        if s.robot.gaussian_dir is not None and not s.resolve_path(s.robot.gaussian_dir).is_dir():
            raise FileNotFoundError(s.resolve_path(s.robot.gaussian_dir))
        for path in s.robot.gaussian_files.values():
            if not s.resolve_path(path).is_file():
                raise FileNotFoundError(s.resolve_path(path))

    def _spawn(self, gs, config: AssetConfig):
        options = dict(file=str(self.scenario.resolve_path(config.file)),
                       pos=config.pose.position, quat=config.pose.quaternion,
                       fixed=config.fixed, scale=config.scale,
                       collision=config.collision, visualization=config.visualization)
        material = None
        if isinstance(config, RobotConfig):
            if config.convexify is not None:
                options["convexify"] = config.convexify
            options["recompute_inertia"] = config.recompute_inertia
            if config.morph == "urdf":
                if getattr(self, "_link_com_frame", None) is None:
                    options["requires_jac_and_IK"] = config.requires_jac_and_IK
                options["links_to_keep"] = tuple(dict.fromkeys((
                    *config.links_to_keep, *config.link_names, *config.gaussian_files,
                    *((config.base_link_name,) if config.base_link_name else ()),
                )))
            material = gs.materials.Rigid(
                friction=config.friction, rho=config.density,
                gravity_compensation=config.gravity_compensation,
            )
        if config.morph == "urdf":
            morph = gs.morphs.URDF(**options, merge_fixed_links=config.merge_fixed_links)
        else:
            morph = gs.morphs.Mesh(**options)
        return self.scene.add_entity(morph, name=config.name, **({"material": material} if material is not None else {}))

    @staticmethod
    def _joints(entity, names=()):
        joints = [entity.get_joint(name) for name in names] if names else [
            joint for joint in entity.joints if len(joint.dofs_idx_local) == 1
        ]
        if any(len(joint.dofs_idx_local) != 1 for joint in joints):
            raise ValueError("Named controlled joints must each have exactly one DOF")
        return tuple(joint.name for joint in joints), [int(joint.dofs_idx_local[0]) for joint in joints]

    def _joint_vector(self, value, name):
        values = RobotConfig.joint_values(value, self.joint_names, name)
        result = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if result.shape != (len(self.joint_names),) or not torch.isfinite(result).all():
            raise ValueError(f"{name} needs one finite value or {len(self.joint_names)} values")
        return result

    def _configure_robot(self):
        cfg = self.scenario.robot
        available_links = {link.name for link in self.robot.links}
        required_links = set(cfg.link_names) | set(cfg.links_to_keep) | set(cfg.gaussian_files)
        if cfg.base_link_name is not None and cfg.base_link_name != self.robot.base_link.name:
            raise ValueError(f"Robot base_link_name does not match {self.robot.base_link.name!r}")
        if missing := required_links - available_links:
            raise ValueError(f"Robot model is missing links: {sorted(missing)}")
        if not self.joint_names:
            if cfg.initial_joint_positions or any(getattr(cfg, name) is not None for name in (
                "stiffness", "damping", "armature", "frictionloss", "force_limit",
                "velocity_limit", "joint_lower_limits", "joint_upper_limits",
            )):
                raise ValueError("Robot has no scalar joints for configured joint parameters")
            return
        kp, kd = self._joint_vector(cfg.kp, "kp"), self._joint_vector(cfg.kd, "kd")
        if (kp < 0).any() or (kd < 0).any():
            raise ValueError("Robot gains must be non-negative")
        self.robot.set_dofs_kp(kp, dofs_idx_local=self._joint_indices)
        self.robot.set_dofs_kv(kd, dofs_idx_local=self._joint_indices)
        for name in ("stiffness", "damping", "armature", "frictionloss"):
            if (value := getattr(cfg, name)) is not None:
                getattr(self.robot, "set_dofs_" + name)(
                    self._joint_vector(value, name), dofs_idx_local=self._joint_indices)
        if cfg.force_limit is not None:
            limit = self._joint_vector(cfg.force_limit, "force_limit")
            if (limit <= 0).any():
                raise ValueError("Robot force_limit must be positive")
            self.robot.set_dofs_force_range(-limit, limit, dofs_idx_local=self._joint_indices)
        if cfg.joint_lower_limits is not None:
            lower = self._joint_vector(cfg.joint_lower_limits, "joint_lower_limits")
            upper = self._joint_vector(cfg.joint_upper_limits, "joint_upper_limits")
            if (lower >= upper).any():
                raise ValueError("Robot joint lower limits must be below upper limits")
            if getattr(self, "_link_com_frame", None) is not None:
                self.robot.set_dofs_limit(lower, upper, dofs_idx_local=self._joint_indices)
            else:
                global_indices = [self.robot.get_joint(name).dofs_idx[0] for name in self.joint_names]
                self.scene.sim.rigid_solver.set_dofs_limit(lower, upper, dofs_idx=global_indices)
            self._joint_lower_limits, self._joint_upper_limits = lower, upper
        if cfg.velocity_limit is not None:
            self._joint_velocity_limit = self._joint_vector(cfg.velocity_limit, "velocity_limit")
        if cfg.initial_joint_positions:
            initial = self._joint_vector(cfg.initial_joint_positions, "initial_joint_positions")
            if self._joint_lower_limits is not None and ((initial < self._joint_lower_limits) | (initial > self._joint_upper_limits)).any():
                raise ValueError("Robot initial_joint_positions exceed configured joint limits")
            initial = initial.expand(self.scenario.num_envs, -1).clone()
            self.robot.set_dofs_position(initial, self._joint_indices, zero_velocity=True)
        self.set_targets(self.robot.get_dofs_position(self._joint_indices))

    @torch.no_grad()
    def set_targets(self, targets: torch.Tensor) -> None:
        """Set joint position targets [num_envs, J], in joint_names order.

        Targets are physical joint angles, not normalized policy actions.
        This does not advance physics or teleport the robot.
        """
        self._ensure_open()
        targets = torch.as_tensor(targets, dtype=torch.float32, device=self.device)
        expected = (self.scenario.num_envs, len(self.joint_names))
        if targets.shape != expected or not torch.isfinite(targets).all():
            raise ValueError(f"targets must be finite with shape {expected}")
        if getattr(self, "_joint_lower_limits", None) is not None:
            targets = targets.clamp(self._joint_lower_limits, self._joint_upper_limits)
        if self._joint_targets is None:
            self._joint_targets = targets.detach().clone()
        else:
            self._joint_targets.copy_(targets)
        self._apply_joint_targets()

    def _apply_joint_targets(self):
        if not self.joint_names or self._joint_targets is None:
            return
        targets = self._joint_targets
        if getattr(self, "_joint_velocity_limit", None) is not None:
            current = self.robot.get_dofs_position(self._joint_indices)
            delta = self._joint_velocity_limit * self.scenario.dt
            targets = current + (targets-current).clamp(-delta, delta)
            if self._joint_lower_limits is not None:
                targets = targets.clamp(self._joint_lower_limits, self._joint_upper_limits)
        self.robot.control_dofs_position(targets, dofs_idx_local=self._joint_indices)

    def get_robot_gaussian_files(self) -> dict[str, Path]:
        """Resolved link -> PLY paths for an external renderer; does not render.

        Directory entries use exact link names. Explicit mappings override them.
        No fuzzy matching is used for differently named model parts.
        """
        self._ensure_open()
        cfg = self.scenario.robot
        files = {}
        if cfg.gaussian_dir is not None:
            directory = self.scenario.resolve_path(cfg.gaussian_dir)
            files = {link.name: directory / f"{link.name}.ply" for link in self.robot.links
                     if (directory / f"{link.name}.ply").is_file()}
        files.update({name: self.scenario.resolve_path(path) for name, path in cfg.gaussian_files.items()})
        return files

    def step(self) -> None:
        """Advance all parallel environments by exactly one physics step."""
        self._ensure_open()
        if self.scenario.real_time:
            now = perf_counter()
            if self._next_step_time is None:
                self._next_step_time = now
            self._next_step_time += self.scenario.dt
        self.invalidate_state_cache()
        if getattr(self, "_joint_velocity_limit", None) is not None:
            self._apply_joint_targets()
        self.scene.step()
        self.step_count += 1
        self._stage_physics_steps += 1
        if self.scenario.real_time:
            remaining = self._next_step_time - perf_counter()
            if remaining > 0:
                sleep(remaining)

    @torch.no_grad()
    def reset(self, scene: SceneState | None = None, *, env_ids=None, return_state=True) -> SceneState | None:
        """Set root poses and joint positions, with zero velocities.

        Edit a deepcopy of SceneState from get_state() and pass it here. Link poses are
        derived by physics; source velocities, RGB and timestamps are ignored.
        reset() restores the original setup. env_ids selects parallel worlds;
        input tensors still have the full [num_envs, ...] batch shape.
        The existing robot/assets/cameras are repositioned, never rebuilt.
        """
        self._ensure_open()
        source = self._initial_state if scene is None else scene
        n = self.scenario.num_envs
        ids = torch.arange(n, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)) or ids.unique().numel() != ids.numel() or ((ids < 0) | (ids >= n)).any():
            raise ValueError("env_ids must contain unique valid integer indices")
        ids = ids.long()
        plan, camera_poses = self._prepare_reset(source)
        if not ids.numel():
            return self.get_state() if return_state else None

        # Clear solver/contact/control state for only the selected worlds.
        self.invalidate_state_cache()
        self.scene.reset(envs_idx=ids)
        for entity, position, quaternion, joint_position, indices in plan:
            entity.set_pos(position[ids], envs_idx=ids, zero_velocity=True, relative=True)
            entity.set_quat(quaternion[ids], envs_idx=ids, zero_velocity=True, relative=True)
            if indices:
                entity.set_dofs_position(joint_position[ids], indices, envs_idx=ids, zero_velocity=True)
            if entity.n_dofs:
                entity.set_dofs_velocity(envs_idx=ids)
            if entity is self.robot and indices:
                entity.control_dofs_position(joint_position[ids], indices, envs_idx=ids)
                self._joint_targets[ids] = joint_position[ids]

        selected = set(ids.cpu().tolist()) if self.cameras else ()
        for name, env_index, position, look_at, up in camera_poses:
            if env_index in selected:
                # Camera getters expose world coordinates, while set_pose()
                # takes coordinates local to the camera's parallel world.
                origin = torch.as_tensor(self.scene.envs_offset[env_index], device=self.device)
                self.cameras[name].set_pose(pos=position-origin, lookat=look_at-origin, up=up)
        if source.room is not None:
            self._room_position[ids] = self._reset_tensor(source.room.position, (n, 3), "room.position")[ids]
            self._room_quaternion[ids] = self._reset_tensor(source.room.quaternion, (n, 4), "room.quaternion")[ids]
        if ids.numel() == n:
            self.step_count = 0
        self._next_step_time = None
        self.set_stage(ids, 0)
        return self.get_state() if return_state else None

    def set_stage(self, env_ids, stage: int) -> None:
        """Change task metadata without resetting or stepping physics."""
        self._ensure_open()
        if not 0 <= stage < self.scenario.num_stages:
            raise ValueError("Stage index is outside scenario.stage_time_limits")
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.stage[ids] = stage
        self._stage_physics_steps[ids] = 0
        if self._state_cache is not None:
            self._state_cache = replace(self._state_cache, stage=self.stage.clone(),
                                       stage_elapsed=self._stage_physics_steps.double()*self.scenario.dt)

    def _snapshot_entities(self):
        return {"robot": self.robot, **{"asset/"+name: entity for name,entity in self.assets.items()},
                **({"room": self.room} if self.room is not None else {})}

    @torch.no_grad()
    def capture_snapshot(self, env_ids) -> dict[str, torch.Tensor]:
        """Compact physical state for selected worlds, including all DOF velocities.

        No link tensors or RGB are stored. qpos uses Genesis physics coordinates;
        visualization env_spacing offsets are not part of these coordinates.
        """
        self._ensure_open()
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        state = self.get_state()
        states = {"robot": state.robot, **{"asset/"+n: s for n,s in state.assets.items()}}
        if self.room is not None:
            states["room"] = state.room.geometry
        result = {}
        for name, entity in self._snapshot_entities().items():
            result[name+"/position"] = states[name].position[ids].clone()
            result[name+"/quaternion"] = states[name].quaternion[ids].clone()
            if entity.n_qs:
                result[name+"/qpos"] = entity.get_qpos(envs_idx=ids).detach().clone()
            if entity.n_dofs:
                result[name+"/velocity"] = entity.get_dofs_velocity(envs_idx=ids).detach().clone()
        if self._joint_targets is not None:
            result["targets"] = self._joint_targets[ids].clone()
        if state.room is not None:
            result["room_position"] = state.room.position[ids].clone()
            result["room_quaternion"] = state.room.quaternion[ids].clone()
        for cfg in self.scenario.cameras:
            camera = state.cameras[cfg.name]
            origin = torch.as_tensor(self.scene.envs_offset[cfg.env_index], device=self.device)
            result["camera/"+cfg.name+"/position"] = (camera.position-origin).expand(len(ids),-1).clone()
            result["camera/"+cfg.name+"/look_at"] = (camera.look_at-origin).expand(len(ids),-1).clone()
            result["camera/"+cfg.name+"/up"] = camera.up.expand(len(ids),-1).clone()
        return result

    @torch.no_grad()
    def restore_snapshot(self, snapshot: dict[str, torch.Tensor], env_ids) -> None:
        """Restore poses and velocities; stage/elapsed are set by the curriculum.

        Reconstructs physical state, not the solver's internal contact warm-start
        cache. Only selected worlds are reset; no simulation step is performed.
        """
        self._ensure_open()
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if not ids.numel():
            return
        self.invalidate_state_cache()
        self.scene.reset(envs_idx=ids)
        for name, entity in self._snapshot_entities().items():
            entity.set_pos(snapshot[name+"/position"], envs_idx=ids, zero_velocity=False, relative=True)
            entity.set_quat(snapshot[name+"/quaternion"], envs_idx=ids, zero_velocity=False, relative=True)
            if entity.n_qs:
                entity.set_qpos(snapshot[name+"/qpos"], envs_idx=ids, zero_velocity=False)
            if entity.n_dofs:
                entity.set_dofs_velocity(snapshot[name+"/velocity"], envs_idx=ids)
        if self.joint_names:
            self.robot.control_dofs_position(snapshot["targets"], self._joint_indices, envs_idx=ids)
            self._joint_targets[ids] = snapshot["targets"]
        if self.scenario.room is not None:
            self._room_position[ids] = snapshot["room_position"]
            self._room_quaternion[ids] = snapshot["room_quaternion"]
        for cfg in self.scenario.cameras:
            rows = (ids == cfg.env_index).nonzero().flatten()
            if rows.numel():
                prefix = "camera/"+cfg.name
                self.cameras[cfg.name].set_pose(pos=snapshot[prefix+"/position"][rows[0]],
                    lookat=snapshot[prefix+"/look_at"][rows[0]], up=snapshot[prefix+"/up"][rows[0]])
        self._next_step_time = None

    def _reset_tensor(self, value, shape, name):
        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device).detach().clone()
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
        return tensor

    def _prepare_reset(self, source):
        """Validate the complete request before mutating the scene."""
        n = self.scenario.num_envs
        if not isinstance(source, SceneState):
            raise TypeError("reset(scene) expects a SceneState from get_state()")
        if source.num_envs != n or source.robot.name != self.scenario.robot.name:
            raise ValueError("Reset state has a different robot or environment count")
        if set(source.assets) != set(self.assets) or set(source.cameras) != set(self.cameras):
            raise ValueError("Reset state must describe the existing assets and cameras")
        if (source.room is None) != (self.scenario.room is None):
            raise ValueError("Reset cannot add or remove a room")
        entities = [(self.robot, source.robot)]
        entities += [(self.assets[name], state) for name, state in source.assets.items()]
        if source.room is not None:
            room = source.room
            if room.name != self.scenario.room.name:
                raise ValueError("Reset state has a different room")
            self._reset_tensor(room.position, (n, 3), "room.position")
            self._unit_quaternion(room.quaternion, n, "room.quaternion")
            if (room.geometry is None) != (self.room is None):
                raise ValueError("Reset cannot change the room geometry")
            if self.room is not None:
                entities.append((self.room, replace(room.geometry, position=room.position, quaternion=room.quaternion)))
        plan = []
        for entity, state in entities:
            names, indices = self._joints(entity, self.joint_names if entity is self.robot else ())
            if state.name != entity.name or state.joints.names != names:
                raise ValueError("Reset entity or joint names do not match the scene")
            position = self._reset_tensor(state.position, (n, 3), f"{state.name}.position")
            quaternion = self._unit_quaternion(state.quaternion, n, f"{state.name}.quaternion")
            joints = self._reset_tensor(state.joints.position, (n, len(names)), f"{state.name}.joints.position")
            plan.append((entity, position, quaternion, joints, indices))
        cameras = []
        for cfg in self.scenario.cameras:
            camera = source.cameras[cfg.name]
            if (camera.name, camera.env_index, camera.width, camera.height, camera.fov) != (cfg.name, cfg.env_index, cfg.width, cfg.height, cfg.fov):
                raise ValueError("Reset can change camera pose, not its identity or intrinsics")
            position = self._reset_tensor(camera.position, (3,), "camera.position")
            look_at = self._reset_tensor(camera.look_at, (3,), "camera.look_at")
            up = self._reset_tensor(camera.up, (3,), "camera.up")
            if torch.linalg.cross(look_at-position, up).norm() < 1e-6:
                raise ValueError("Camera view direction and up must be nonzero and nonparallel")
            cameras.append((cfg.name, cfg.env_index, position, look_at, up))
        return plan, cameras

    def _unit_quaternion(self, value, n, name):
        quaternion = self._reset_tensor(value, (n, 4), name)
        if not torch.allclose(quaternion.norm(dim=-1), torch.ones(n, device=self.device), atol=1e-5, rtol=1e-5):
            raise ValueError(f"{name} must contain unit WXYZ quaternions")
        return quaternion

    def _copy(self, value):
        return torch.as_tensor(value, device=self.device).detach().clone()

    def _entity_layout(self, entity, config):
        if config.name not in self._state_layouts:
            names, indices = self._joints(entity, self.joint_names if entity is self.robot else ())
            children = [entity.get_joint(name).link for name in names]
            link_names_by_index = {link.idx: link.name for link in entity.links}
            self._state_layouts[config.name] = _EntityLayout(
                joint_names=names, dof_indices=indices,
                link_names=tuple(link.name for link in entity.links),
                parent_names=tuple(link_names_by_index.get(link.parent_idx) for link in entity.links),
                child_link_names=tuple(link.name for link in children),
                child_link_indices=torch.tensor([link.idx_local for link in children], dtype=torch.long, device=self.device),
                root_index=entity.base_link.idx_local,
            )
        return self._state_layouts[config.name]

    def _entity_state(self, entity, config, state_type=AssetState):
        layout = self._entity_layout(entity, config)
        indices = layout.dof_indices
        position = self._copy(entity.get_links_pos(relative=True))
        quaternion = self._copy(entity.get_links_quat(relative=True))
        angular_velocity = self._copy(entity.get_links_ang())
        if self._link_com_frame is not None:
            linear_velocity = self._copy(entity.get_links_vel(relative=True))
        else:
            # Older Genesis reports velocity at the solver's link origin.
            solver_position = entity.get_links_pos(relative=False)
            linear_velocity = self._copy(entity.get_links_vel())
            linear_velocity.add_(torch.linalg.cross(angular_velocity, position-solver_position, dim=-1))
        links = LinkState(layout.link_names, position, quaternion, linear_velocity, angular_velocity,
                          parent_names=layout.parent_names)
        empty = lambda: torch.empty((self.scenario.num_envs, 0), device=self.device)
        joints = JointState(
            names=layout.joint_names,
            position=self._copy(entity.get_dofs_position(indices)) if indices else empty(),
            velocity=self._copy(entity.get_dofs_velocity(indices)) if indices else empty(),
            child_link_names=layout.child_link_names,
            _child_link_indices=layout.child_link_indices,
            _links=links,
        )
        return state_type(
            name=config.name,
            position=links.position[:, layout.root_index],
            quaternion=links.quaternion[:, layout.root_index],
            linear_velocity=links.linear_velocity[:, layout.root_index],
            angular_velocity=links.angular_velocity[:, layout.root_index],
            joints=joints,
            links=links,
        )

    @torch.no_grad()
    def get_state(self, *, render_cameras: bool = False, include_contacts: bool = False,
                  include_link_inertials: bool = False) -> SceneState:
        """Read a typed snapshot; optionally include camera RGB frames.

        Repeated reads return the SAME object until step/reset. Treat it as
        read-only; deepcopy it before editing reset targets. RGB is added lazily.
        This never advances physics. By default only camera poses are read.
        """
        self._ensure_open()
        if self._state_cache is not None:
            if include_contacts and self._state_cache.robot.contacts is None:
                self._state_cache.robot.contacts = self._read_contacts()
            if include_link_inertials and self._state_cache.robot.links.center_of_mass is None:
                self._read_robot_link_inertials(self._state_cache.robot.links)
            if render_cameras:
                for name in self.cameras:
                    self._state_cache.cameras[name] = self.get_camera_state(name, render=True)
            return self._state_cache
        s = self.scenario
        room_state = None
        if s.room:
            geometry = self._entity_state(self.room, s.room) if self.room is not None else None
            room_state = RoomState(
                name=s.room.name,
                position=geometry.position if geometry else self._room_position.clone(),
                quaternion=geometry.quaternion if geometry else self._room_quaternion.clone(),
                geometry=geometry,
                gaussian_file=s.resolve_path(s.room.gaussian_file) if s.room.gaussian_file else None,
            )
        robot = self._entity_state(self.robot, s.robot, RobotState)
        self._state_cache = SceneState(
            robot=robot,
            assets={cfg.name: self._entity_state(self.assets[cfg.name], cfg) for cfg in s.assets},
            cameras={cfg.name: self.get_camera_state(cfg.name, render=render_cameras, _robot=robot)
                     for cfg in s.cameras},
            room=room_state,
            num_envs=s.num_envs,
            env_origins=self._copy(self.scene.envs_offset),
            step_count=self.step_count,
            simulation_time=self.step_count * s.dt,
            stage=self.stage.clone(),
            stage_elapsed=self._stage_physics_steps.double()*s.dt,
        )
        if include_contacts:
            self._state_cache.robot.contacts = self._read_contacts()
        if include_link_inertials:
            self._read_robot_link_inertials(self._state_cache.robot.links)
        return self._state_cache

    def _read_robot_link_inertials(self, links):
        """Capture solver COM positions and effective masses before any auto-reset.

        Read once per requested snapshot, including runtime mass changes.
        """
        frame = getattr(self, "_link_com_frame", None)
        if frame is not None:
            center_of_mass = self._copy(self.robot.get_links_pos(ref=frame))
            mass = self._copy(self.robot.get_links_mass())
        else:
            center_of_mass = self._copy(self.robot.get_links_pos(ref="link_com"))
            model_mass = self.robot.get_links_inertial_mass()
            mass_shift = self.scene.sim.rigid_solver.get_links_mass_shift(
                links_idx=list(range(self.robot.link_start, self.robot.link_end)))
            mass = self._copy(model_mass + mass_shift)
        links.center_of_mass, links.mass = center_of_mass, mass

    def _read_contacts(self):
        if "chair" not in self.assets:
            raise ValueError("Robot/chair contacts require a chair asset")
        chair = self.assets["chair"]
        if getattr(self,"_contacts_need_int64",False):
            from utils.genesis_contacts import read_contact_pairs_int64
            data = read_contact_pairs_int64(self.robot,chair)
        else:
            try:
                data = self.robot.get_contacts(with_entity=chair)
            except RuntimeError as exc:
                if "Expected dtype int64 for index" not in str(exc):
                    raise
                from utils.genesis_contacts import read_contact_pairs_int64
                self._contacts_need_int64 = True
                data = read_contact_pairs_int64(self.robot,chair)
        a,b,force = (self._copy(data[key]) for key in ("link_a","link_b","force_b"))
        valid = self._copy(data.get("valid_mask",torch.ones_like(a,dtype=torch.bool))).bool()
        if a.ndim == 1:
            a,b,force,valid = a[None],b[None],force[None],valid[None]
        return ContactState(a,b,force,valid,tuple(link.name for link in self.robot.links),
                            tuple(link.idx for link in self.robot.links),tuple(link.idx for link in chair.links))

    @torch.no_grad()
    def get_camera_state(self, name: str, *, render: bool = False, _robot=None) -> CameraState:
        """Read camera pose; optionally include its current RGB frame.

        Rendering does not advance physics. Regular get_state() leaves rgb=None.
        The rendered frame is a detached CPU uint8 tensor ready for video export.
        """
        self._ensure_open()
        if name not in self.cameras:
            raise KeyError(f"Unknown camera {name!r}; available: {tuple(self.cameras)}")
        cached = self._camera_cache.get(name)
        if cached is not None and (not render or cached.rgb is not None):
            return cached
        camera = self.cameras[name]
        config = next(cfg for cfg in self.scenario.cameras if cfg.name == name)
        if cached is None and isinstance(config, MountedCameraConfig):
            if _robot is None:
                _robot = self._state_cache.robot if self._state_cache is not None else self._entity_state(
                    self.robot, self.scenario.robot, RobotState)
            pos, lookat, up = config.scene_pose(_robot.links)
            camera.set_pose(pos=pos, lookat=lookat, up=up)
        image = None
        if render:
            rgb, *_ = camera.render(rgb=True, depth=False, segmentation=False, normal=False)
            # Rasterizer output can be a vertically flipped NumPy view with
            # negative strides, which torch.as_tensor cannot wrap directly.
            if not isinstance(rgb, torch.Tensor):
                rgb = rgb.copy()
            image = torch.as_tensor(rgb, device="cpu").detach()
            if image.shape != (config.height, config.width, 3):
                raise RuntimeError(f"Unexpected RGB image shape: {tuple(image.shape)}")
            if image.dtype != torch.uint8:
                if not torch.isfinite(image).all():
                    raise RuntimeError("Camera returned a non-finite RGB image")
                image = image * 255 if image.max() <= 1 else image
                image = image.clamp(0, 255).to(torch.uint8)
            image = image.clone()
        result = replace(cached, rgb=image) if cached is not None else CameraState(
            name=name, env_index=config.env_index,
            position=self._copy(camera.get_pos()),
            quaternion=self._copy(camera.get_quat()),
            look_at=self._copy(camera.get_lookat()), up=self._copy(camera.get_up()),
            width=config.width, height=config.height, fov=config.fov, rgb=image,
        )
        self._camera_cache[name] = result
        if self._state_cache is not None:
            self._state_cache.cameras[name] = result
        return result

    def invalidate_state_cache(self) -> None:
        """Also call after direct mutations through raw Genesis handles."""
        self._state_cache = None
        self._camera_cache.clear()

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("Genesis scene is closed")

    def close(self):
        if not self._closed:
            self._closed = True
            self.invalidate_state_cache()
            self.scene.destroy()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
