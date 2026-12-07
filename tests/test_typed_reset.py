"""Reset integration checks; opt in to real physics with --run-genesis."""
from dataclasses import replace
from copy import deepcopy
import pytest
import torch
from core import AssetConfig, CameraConfig, Pose, RobotConfig, RoomConfig, Scenario
from utils.modules import integration


def test_headless_and_real_time_are_explicit_scenario_options():
    cfg = Scenario(robot=RobotConfig(name="robot", file="robot.urdf"))
    assert cfg.headless is True and cfg.real_time is False
    visible = replace(cfg, headless=False, real_time=True)
    assert visible.headless is False and visible.real_time is True


def test_reset_poses_joints_velocities_cameras_and_selected_worlds(request, tmp_path):
    if not request.config.getoption("--run-genesis"):
        pytest.skip("Use --run-genesis to run the physical reset integration test")
    import genesis as gs

    backend = torch.device(gs.device).type if getattr(gs, "_initialized", False) else (
        "cuda" if torch.cuda.is_available() else "cpu")
    model = tmp_path / "hinge.urdf"
    model.write_text('''<robot name="hinge">
      <link name="base"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
      <link name="arm"><inertial><origin xyz="0 0 0.15"/><mass value="0.1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial><visual><origin xyz="0 0 0.15"/><geometry><box size="0.05 0.05 0.3"/></geometry></visual></link>
      <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10" velocity="3"/></joint>
    </robot>''')
    cfg = Scenario(
        robot=RobotConfig(name="robot", file=model, pose=Pose(position=(0.,0.,1.)),
                          joint_names=("hinge",), initial_joint_positions=(0.1,)),
        assets=(AssetConfig(name="chair", file=model, fixed=True, pose=Pose(position=(1.,0.,0.))),),
        cameras=(CameraConfig(name="overview", env_index=1, width=32, height=32),),
        room=RoomConfig(pose=Pose(position=(0, 0, 0))),
        num_envs=2, backend=backend,
        headless=True, collision=False, ground=False,
    )
    Genesis = integration("genesis/genesis.py").Genesis
    with Genesis(cfg) as sim:
        initial = deepcopy(sim.get_state())
        edited = sim.get_state()
        edited.robot.position[:,0] = .4
        sim.reset(edited)
        assert torch.allclose(sim.reset().robot.position,initial.robot.position,atol=1e-5)
        sim.set_targets(torch.full((2,1), 0.6, device=sim.device))
        for _ in range(3):
            sim.step()
        before = sim.get_state()
        custom = deepcopy(sim.get_state())
        custom.robot.position[:] = torch.tensor([[0.2,0.,1.2], [0.6,0.,1.4]], device=sim.device)
        custom.robot.joints.position[:] = 0.3
        custom.assets["chair"].position[:, 0] = 1.5
        custom.assets["chair"].joints.position[:] = 0.2
        custom.room.position[:, 0] = 0.7
        custom.cameras["overview"].position[0] += 0.3
        result = sim.reset(custom, env_ids=[1])
        assert torch.allclose(result.robot.position[1], custom.robot.position[1], atol=1e-5)
        assert torch.allclose(result.robot.joints.position[1], custom.robot.joints.position[1], atol=1e-5)
        assert torch.allclose(result.assets["chair"].position[1], custom.assets["chair"].position[1], atol=1e-5)
        assert torch.allclose(result.assets["chair"].joints.position[1], custom.assets["chair"].joints.position[1], atol=1e-5)
        assert result.robot.linear_velocity[1].abs().max() < 1e-6
        assert result.robot.angular_velocity[1].abs().max() < 1e-6
        assert result.robot.joints.velocity[1].abs().max() < 1e-6
        assert torch.equal(result.robot.position[0], before.robot.position[0])
        assert torch.equal(result.robot.joints.velocity[0], before.robot.joints.velocity[0])
        assert torch.allclose(result.cameras["overview"].position, custom.cameras["overview"].position, atol=1e-5)
        assert result.room.position[1, 0].item() == pytest.approx(0.7)
        assert result.step_count == before.step_count
        restored = sim.reset()
        assert torch.allclose(restored.robot.position, initial.robot.position, atol=1e-5)
        assert torch.allclose(restored.robot.joints.position, initial.robot.joints.position, atol=1e-5)
        assert torch.allclose(restored.assets["chair"].position, initial.assets["chair"].position, atol=1e-5)
        assert restored.step_count == 0 and restored.simulation_time == 0
        assert torch.equal(restored.room.position, initial.room.position)
        assert sim.reset(custom).step_count == 0
        bad = deepcopy(sim.get_state())
        bad.robot.position[0, 0] = float("nan")
        state_before_error = sim.get_state()
        with pytest.raises(ValueError, match="finite"):
            sim.reset(bad)
        assert torch.equal(sim.get_state().robot.position, state_before_error.robot.position)
        assert sim.reset(env_ids=[]).step_count == 0
