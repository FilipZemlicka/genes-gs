"""Preparation of stage-0 reset targets, without simulator access.

StageResetCurriculum calls init_stage0() when selecting stage 0.

Capture initial_state once after setting up the desired robot, joint and asset
poses. init_stage0(initial_state) creates writable reset fields; subsequent
init_stage0(initial_state, out=targets) reuses those buffers on the same device.

Only root poses, joint positions and zero velocities are copied/initialized.
Link poses and env_origins are shared read-only: they are derived feedback,
not reset inputs. Cameras' RGB frames are omitted. After applying reset targets,
read fresh simulator state before evaluating geometric checkers.
"""
from dataclasses import replace
import torch
from core.state import AssetState, SceneState

def _allocate_entity(source: AssetState):
    return replace(
        source,
        position=torch.empty_like(source.position),
        quaternion=torch.empty_like(source.quaternion),
        linear_velocity=torch.empty_like(source.linear_velocity),
        angular_velocity=torch.empty_like(source.angular_velocity),
        joints=replace(source.joints, position=torch.empty_like(source.joints.position),
                       velocity=torch.empty_like(source.joints.velocity)),
    )


def _allocate_targets(source: SceneState) -> SceneState:
    room = None
    if source.room is not None:
        geometry = _allocate_entity(source.room.geometry) if source.room.geometry is not None else None
        room = replace(
            source.room, geometry=geometry,
            position=geometry.position if geometry is not None else torch.empty_like(source.room.position),
            quaternion=geometry.quaternion if geometry is not None else torch.empty_like(source.room.quaternion),
        )
    cameras = {name: replace(
        camera, position=torch.empty_like(camera.position),
        quaternion=torch.empty_like(camera.quaternion), look_at=torch.empty_like(camera.look_at),
        up=torch.empty_like(camera.up), rgb=None,
    ) for name, camera in source.cameras.items()}
    return replace(
        source, robot=_allocate_entity(source.robot),
        assets={name: _allocate_entity(asset) for name, asset in source.assets.items()},
        room=room, cameras=cameras, step_count=0, simulation_time=0.0,
        stage=torch.empty_like(source.stage), stage_elapsed=torch.empty_like(source.stage_elapsed),
    )


def _copy_tensor(source, target):
    # Shape/device/dtype checks inspect metadata only; no GPU values are read.
    if source.shape != target.shape or source.device != target.device or source.dtype != target.dtype:
        raise ValueError("out must have the same shapes, devices and dtypes as initial_state")
    if source.numel() and source.data_ptr() == target.data_ptr():
        raise ValueError("Reset output buffers must not alias initial_state reset fields")
    target.copy_(source)


def _copy_entity(source, target):
    if source.name != target.name or source.joints.names != target.joints.names:
        raise ValueError("out must describe the same entities and joints as initial_state")
    _copy_tensor(source.position, target.position)
    _copy_tensor(source.quaternion, target.quaternion)
    _copy_tensor(source.joints.position, target.joints.position)
    target.linear_velocity.zero_()
    target.angular_velocity.zero_()
    target.joints.velocity.zero_()


STAGE0_ROBOT_X_RANGE = (-4.0, -2.0)
STAGE0_ROBOT_Y_RANGE = (-1.2, 1.2)
STAGE0_CHAIR_X_RANGE = (0.5, 1.0)
STAGE0_CHAIR_Y_RANGE = (-0.2, 0.2)
STAGE0_CHAIR_ROT_RANGE = (1.27, 1.87)


@torch.no_grad()
def init_stage0(initial_state: SceneState, *, out: SceneState | None = None) -> SceneState:
    """Return stage-0 target poses for the whole parallel batch.

    Robot/chair XY positions and chair yaw are sampled from STAGE0_* ranges;
    other poses/joints start from the supplied template, with zero velocities.
    No simulator calls, per-env loops or CPU transfers.
    Objects/asset types may be iterated over; each tensor operation covers all N
    environments. Passing out avoids allocating reset tensors on repeated calls.

    Customize stage-0 poses/randomization in the marked block below. Any future
    tensor randomization should run on out.robot.position.device.
    """
    if not isinstance(initial_state, SceneState):
        raise TypeError("initial_state must be a SceneState")
    targets = _allocate_targets(initial_state) if out is None else out
    if targets is initial_state:
        raise ValueError("out must be separate from initial_state")
    if targets.num_envs != initial_state.num_envs or targets.assets.keys() != initial_state.assets.keys() or targets.cameras.keys() != initial_state.cameras.keys():
        raise ValueError("out must describe the same parallel scene as initial_state")
    if (targets.room is None) != (initial_state.room is None):
        raise ValueError("out must have the same room as initial_state")

    _copy_entity(initial_state.robot, targets.robot)
    for name, asset in initial_state.assets.items():
        _copy_entity(asset, targets.assets[name])
    if initial_state.room is not None:
        source, room = initial_state.room, targets.room
        if source.name != room.name or (source.geometry is None) != (room.geometry is None):
            raise ValueError("out must have the same room geometry as initial_state")
        if source.geometry is not None:
            _copy_entity(source.geometry, room.geometry)
        _copy_tensor(source.position, room.position)
        _copy_tensor(source.quaternion, room.quaternion)
    for name, camera in initial_state.cameras.items():
        target = targets.cameras[name]
        _copy_tensor(camera.position, target.position)
        _copy_tensor(camera.quaternion, target.quaternion)
        _copy_tensor(camera.look_at, target.look_at)
        _copy_tensor(camera.up, target.up)
        target.rgb = None

    # Stage-0 pose/randomization definitions go here, using batched tensors:
    # targets.robot.position[:, 2] = 0.8
    # targets.assets["chair"].position[:, 0] = 0.9
    # targets.robot.position[:, 0].uniform_(-0.1, 0.1)  # example future randomization
    # targets.robot.joints.position[:, joint_index] = desired_joint_angle
    # if targets.room is not None: targets.room.position[:, 0] = room_x

    chair = targets.assets["chair"]
    chair.position[:, 0].uniform_(*STAGE0_CHAIR_X_RANGE)
    chair.position[:, 1].uniform_(*STAGE0_CHAIR_Y_RANGE)
    chair.position[:, 2] = 0.0
    # Rotation around Z in radians -> normalized WXYZ quaternion. Use the W
    # buffer as temporary storage to avoid allocating another [num_envs] tensor.
    chair.quaternion.zero_()
    half_yaw = chair.quaternion[:, 0]
    half_yaw.uniform_(*STAGE0_CHAIR_ROT_RANGE).mul_(0.5)
    torch.sin(half_yaw, out=chair.quaternion[:, 3])
    half_yaw.cos_()

    targets.robot.position[:, 0].uniform_(*STAGE0_ROBOT_X_RANGE)
    targets.robot.position[:, 1].uniform_(*STAGE0_ROBOT_Y_RANGE)
    targets.robot.position[:, 2] = 0.8

    targets.step_count = 0
    targets.simulation_time = 0.0
    targets.stage.zero_()
    targets.stage_elapsed.zero_()
    return targets


