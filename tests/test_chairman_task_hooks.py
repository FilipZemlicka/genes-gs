from dataclasses import replace
from pathlib import Path
import pytest
import torch

from core import AssetState, CameraState, JointState, LinkState, RobotState, RoomState, SceneState
from task.chairman import checker
from task.chairman.reset import init_stage0
from task.chairman import reset as task_reset
from configs.g1 import G1_JOINT_NAMES


def initial_scene(n=3, device="cpu"):
    def entity(name, state_type, joints, links):
        position = torch.tensor([0.,0.,.8],device=device).expand(n,3).clone()
        quaternion = torch.tensor([1.,0.,0.,0.],device=device).expand(n,4).clone()
        return state_type(
            name=name, position=position, quaternion=quaternion,
            linear_velocity=torch.ones(n,3,device=device), angular_velocity=torch.ones(n,3,device=device),
            joints=JointState(tuple(f"joint{i}" for i in range(joints)),
                              torch.full((n,joints),.2,device=device),torch.ones(n,joints,device=device)),
            links=LinkState(tuple(f"link{i}" for i in range(links)),
                            torch.zeros(n,links,3,device=device),
                            quaternion[:,None].expand(n,links,4).clone()),
        )
    robot = entity("g1",RobotState,43,50)
    robot.joints.names = G1_JOINT_NAMES
    required = ("pelvis", "left_shoulder_roll_link", "right_shoulder_roll_link",
                "endeffector", "left_endeffector")
    robot.links.names = required + robot.links.names[len(required):]
    robot.links.position[:, 1:3, 2] = 1.2
    robot.links.position[:, 3:5, 2] = 1.0
    chair = entity("chair",AssetState,3,8)
    chair.links.names = ("base_link", "target_hand_right", "target_hand_left") + chair.links.names[3:]
    chair.links.position[:, 0] = chair.position.new_tensor([.75,0.,.1])
    chair.links.position[:, 1] = chair.position.new_tensor([.75,-.3,.8])
    chair.links.position[:, 2] = chair.position.new_tensor([.75,.3,.8])
    chair.position[:] = chair.position.new_tensor([.9,0.,.03])
    room_geometry = entity("room",AssetState,0,1)
    room = RoomState("room",room_geometry.position,room_geometry.quaternion,room_geometry,None)
    camera = CameraState(
        "overview",0,torch.tensor([2.,-2.,1.5],device=device),robot.quaternion[0].clone(),
        torch.zeros(3,device=device),torch.tensor([0.,0.,1.],device=device),32,32,50.,
        torch.ones(32,32,3,dtype=torch.uint8,device="cpu"),
    )
    return SceneState(robot,{"chair":chair},{"overview":camera},room,n,
                      torch.zeros(n,3,device=device),10,.05)


def test_non_goal_typed_checkers_return_independent_masks_without_state_mutation():
    state = initial_scene()
    before = state.robot.position.clone()
    for function in [getattr(checker,f"check_stage{i}") for i in range(6)]:
        success, term = function(state)
        for mask in (success, term):
            assert mask.shape == (3,) and mask.dtype == torch.bool
            assert mask.device == state.robot.position.device and not mask.any()
        success[0] = True
        assert not term.any()
    assert not checker.check_termination(state).any()
    assert torch.equal(before,state.robot.position)


def assert_stage0_distribution(state):
    chair = state.assets["chair"]
    for values, bounds in (
        (state.robot.position[:, 0], task_reset.STAGE0_ROBOT_X_RANGE),
        (state.robot.position[:, 1], task_reset.STAGE0_ROBOT_Y_RANGE),
        (chair.position[:, 0], task_reset.STAGE0_CHAIR_X_RANGE),
        (chair.position[:, 1], task_reset.STAGE0_CHAIR_Y_RANGE),
        (2 * torch.atan2(chair.quaternion[:, 3], chair.quaternion[:, 0]), task_reset.STAGE0_CHAIR_ROT_RANGE),
    ):
        assert ((values >= bounds[0]) & (values <= bounds[1])).all()
    assert state.robot.position[:, 2].eq(.8).all()
    assert chair.position[:, 2].eq(0.).all()
    assert chair.quaternion[:, 1:3].eq(0).all()
    torch.testing.assert_close(chair.quaternion.norm(dim=-1), torch.ones_like(chair.quaternion[:, 0]))


def test_stage0_targets_randomize_poses_zero_velocities_and_do_not_copy_links():
    source = initial_scene()
    result = init_stage0(source)
    assert isinstance(result.robot,RobotState)
    assert result is not source and result.robot is not source.robot
    assert_stage0_distribution(result)
    assert torch.equal(result.robot.quaternion,source.robot.quaternion)
    assert torch.equal(result.robot.joints.position,source.robot.joints.position)
    assert torch.equal(result.assets["chair"].joints.position,source.assets["chair"].joints.position)
    assert result.robot.linear_velocity.eq(0).all() and result.robot.angular_velocity.eq(0).all()
    assert result.robot.joints.velocity.eq(0).all()
    assert result.assets["chair"].joints.velocity.eq(0).all()
    assert source.robot.joints.velocity.eq(1).all()
    assert result.robot.links is source.robot.links
    assert result.env_origins is source.env_origins
    assert result.cameras["overview"].rgb is None
    assert source.cameras["overview"].rgb is not None
    assert result.room.position is result.room.geometry.position
    result.robot.position[0,0] = 123
    result.assets["chair"].joints.position[0,0] = 123
    result.cameras["overview"].position[0] = 123
    assert source.robot.position[0,0] == 0
    assert source.assets["chair"].joints.position[0,0].item() == pytest.approx(.2)
    assert source.cameras["overview"].position[0] == 2
    assert result.step_count == 0 and result.simulation_time == 0


def test_reusable_output_buffers_and_visual_only_room():
    source = initial_scene()
    source.room = replace(source.room,geometry=None,gaussian_file=Path("room.ply"))
    result = init_stage0(source)
    pointers = (result.robot.position.data_ptr(),result.robot.joints.position.data_ptr(),
                result.assets["chair"].position.data_ptr(),result.room.position.data_ptr())
    result.robot.position.fill_(99)
    result.robot.joints.position.fill_(99)
    result.room.position.fill_(99)
    assert init_stage0(source,out=result) is result
    assert pointers == (result.robot.position.data_ptr(),result.robot.joints.position.data_ptr(),
                        result.assets["chair"].position.data_ptr(),result.room.position.data_ptr())
    assert_stage0_distribution(result)
    assert torch.equal(result.room.position,source.room.position)
    assert result.room.geometry is None and result.room.gaussian_file == Path("room.ply")
    with pytest.raises(ValueError,match="separate"):
        init_stage0(source,out=source)
    with pytest.raises(ValueError,match="parallel scene"):
        init_stage0(source,out=init_stage0(initial_scene(n=2)))


def test_10000_environment_batch_is_tensorized_and_has_no_simulator_dependency():
    source = initial_scene(n=10_000)
    targets = init_stage0(source)
    assert targets.robot.joints.position.shape == (10_000,43)
    assert targets.assets["chair"].position.shape == (10_000,3)
    assert init_stage0(source,out=targets) is targets
    success, term = checker.check_stage0(source)
    assert success.shape == term.shape == (10_000,)
    assert not success.any() and not term.any()
    assert checker.check_termination(source).eq(False).all()


def test_scene_without_room_or_cameras():
    source = initial_scene()
    source.room = None
    source.cameras = {}
    result = init_stage0(source)
    assert result.room is None and result.cameras == {}


def test_randomization_is_per_world_seeded_and_keeps_source_unchanged():
    source = initial_scene(n=128)
    robot_position = source.robot.position.clone()
    chair_position = source.assets['chair'].position.clone()
    chair_quaternion = source.assets['chair'].quaternion.clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        first = init_stage0(source)
        torch.manual_seed(17)
        repeated = init_stage0(source)
        fresh = init_stage0(source)
    assert_stage0_distribution(first)
    torch.testing.assert_close(first.robot.position, repeated.robot.position)
    torch.testing.assert_close(first.assets['chair'].position, repeated.assets['chair'].position)
    torch.testing.assert_close(first.assets['chair'].quaternion, repeated.assets['chair'].quaternion)
    assert not torch.equal(first.robot.position, fresh.robot.position)
    assert first.robot.position[:, 0].unique().numel() > 1
    assert first.assets['chair'].quaternion[:, 3].unique().numel() > 1
    torch.testing.assert_close(source.robot.position, robot_position)
    torch.testing.assert_close(source.assets['chair'].position, chair_position)
    torch.testing.assert_close(source.assets['chair'].quaternion, chair_quaternion)
    assert first.robot.position.device == source.robot.position.device
    assert first.assets['chair'].quaternion.dtype == source.assets['chair'].quaternion.dtype
