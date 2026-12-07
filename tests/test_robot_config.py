from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from core import RobotConfig, Scenario
from utils.modules import integration


NAMES = ("elbow", "wrist")


def config(**kwargs):
    return RobotConfig(name="robot", file="robot.urdf", joint_names=NAMES, **kwargs)


def simulation(cfg, tmp_path):
    Genesis = integration("genesis/genesis.py").Genesis
    sim = Genesis.__new__(Genesis)
    sim.device = torch.device("cpu")
    sim.scenario = Scenario(robot=cfg, num_envs=2, project_root=tmp_path)
    sim.joint_names = NAMES
    sim._joint_indices = [7, 9]
    sim._joint_targets = None
    sim._joint_lower_limits = None
    sim._joint_upper_limits = None
    sim._joint_velocity_limit = None
    sim._closed = False
    sim._next_step_time = None
    sim.step_count = 0
    sim._stage_physics_steps = torch.zeros(2, dtype=torch.long)
    sim._state_cache = None
    sim._camera_cache = {}
    sim.robot = Mock()
    sim.robot.links = [SimpleNamespace(name=name) for name in ("base", "arm", "hand")]
    sim.robot.base_link = sim.robot.links[0]
    sim.robot.get_joint.side_effect = lambda name: SimpleNamespace(dofs_idx=[NAMES.index(name) + 20])
    sim.robot.get_dofs_position.return_value = torch.zeros(2, 2)
    sim.scene = Mock()
    return sim


def test_urdf_path_alias_and_old_constructor_are_supported():
    robot = RobotConfig(name="robot", urdf_file=Path("robot.urdf"))
    assert robot.file == Path("robot.urdf")
    assert RobotConfig(name="robot", file="old.urdf").file == "old.urdf"
    assert replace(robot, kp=20).file == robot.file
    with pytest.raises(ValueError, match="same model"):
        RobotConfig(name="robot", file="a.urdf", urdf_file="b.urdf")
    with pytest.raises(ValueError, match="requires morph"):
        RobotConfig(name="robot", morph="mesh", urdf_file="a.urdf")


@pytest.mark.parametrize("kwargs", [
    {"damping": -1}, {"stiffness": float("nan")}, {"armature": -1},
    {"frictionloss": -1}, {"velocity_limit": 0}, {"force_limit": (1, -2)},
    {"kp": {"elbow": 1}}, {"kd": (1, 2, 3)}, {"kp": True},
    {"joint_lower_limits": -1},
    {"joint_lower_limits": (1, -1), "joint_upper_limits": (0, 1)},
    {"joint_lower_limits": -1, "joint_upper_limits": 1, "initial_joint_positions": (2, 0)},
    {"link_names": ("arm", "arm")}, {"gaussian_files": {"": "a.ply"}},
    {"gaussian_dir": " "}, {"friction": 0}, {"density": -1},
])
def test_invalid_robot_settings_fail_before_loading_simulator(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)


def test_parameters_bind_to_controlled_dofs_in_joint_name_order(tmp_path):
    cfg = config(kp={"wrist": 30, "elbow": 10}, kd=2,
                 stiffness=(3, 4), damping=5, armature=.1, frictionloss=.2,
                 force_limit=(20, 8), initial_joint_positions=(.2, -.2),
                 joint_lower_limits=(-.5, -1), joint_upper_limits=(.5, 1),
                 link_names=("hand",), base_link_name="base")
    sim = simulation(cfg, tmp_path)
    sim._configure_robot()
    for method, expected in (
        ("set_dofs_kp", [10, 30]), ("set_dofs_kv", [2, 2]),
        ("set_dofs_stiffness", [3, 4]), ("set_dofs_damping", [5, 5]),
        ("set_dofs_armature", [.1, .1]), ("set_dofs_frictionloss", [.2, .2]),
    ):
        call = getattr(sim.robot, method).call_args
        torch.testing.assert_close(call.args[0], torch.tensor(expected, dtype=torch.float32))
        assert call.kwargs["dofs_idx_local"] == [7, 9]
    force = sim.robot.set_dofs_force_range.call_args
    torch.testing.assert_close(force.args[0], torch.tensor([-20., -8.]))
    torch.testing.assert_close(force.args[1], torch.tensor([20., 8.]))
    limits = sim.scene.sim.rigid_solver.set_dofs_limit.call_args
    assert limits.kwargs["dofs_idx"] == [20, 21]  # global indices, not local ones
    torch.testing.assert_close(limits.args[0], torch.tensor([-.5, -1.]))
    initial = sim.robot.set_dofs_position.call_args.args[0]
    torch.testing.assert_close(initial, torch.tensor([[.2, -.2], [.2, -.2]]))
    sim.set_targets(torch.tensor([[10., -10.], [-10., 10.]]))
    torch.testing.assert_close(sim._joint_targets, torch.tensor([[.5, -1.], [-.5, 1.]]))


def test_automatic_joint_discovery_validates_mappings_and_links(tmp_path):
    sim = simulation(RobotConfig(name="r", file="r.urdf", kp={"missing": 2}), tmp_path)
    with pytest.raises(ValueError, match="keys must match"):
        sim._configure_robot()
    sim = simulation(config(link_names=("missing",)), tmp_path)
    with pytest.raises(ValueError, match="missing links"):
        sim._configure_robot()
    sim = simulation(config(base_link_name="wrong"), tmp_path)
    with pytest.raises(ValueError, match="base_link_name"):
        sim._configure_robot()


def test_velocity_governor_runs_each_physics_step_for_each_world(tmp_path):
    sim = simulation(config(velocity_limit=(2, 4)), tmp_path)
    sim._configure_robot()
    sim.set_targets(torch.tensor([[1., -1.], [-1., 1.]]))
    first = sim.robot.control_dofs_position.call_args.args[0]
    torch.testing.assert_close(first, torch.tensor([[.01, -.02], [-.01, .02]]))
    # Another physics substep needs fresh feedback even without a new set_targets.
    sim.robot.get_dofs_position.return_value = first.clone()
    sim.step()
    second = sim.robot.control_dofs_position.call_args.args[0]
    torch.testing.assert_close(second, first * 2)
    torch.testing.assert_close(sim._joint_targets, torch.tensor([[1., -1.], [-1., 1.]]))
    sim.scene.step.assert_called_once()


def test_gaussian_resources_resolve_and_explicit_files_override_directory(tmp_path):
    directory = tmp_path / "splats"
    directory.mkdir()
    (directory / "arm.ply").touch()
    (directory / "hand.ply").touch()
    (tmp_path / "custom.ply").touch()
    (tmp_path / "robot.urdf").touch()
    sim = simulation(config(gaussian_dir="splats", gaussian_files={"hand": "custom.ply"}), tmp_path)
    sim._validate_files()
    assert sim.get_robot_gaussian_files() == {
        "arm": directory / "arm.ply", "hand": tmp_path / "custom.ply"}
    (tmp_path / "custom.ply").unlink()
    with pytest.raises(FileNotFoundError):
        sim._validate_files()


def test_spawn_preserves_named_links_and_passes_physical_options(tmp_path):
    cfg = config(merge_fixed_links=True, link_names=("hand",), links_to_keep=("arm",),
                 gaussian_files={"hand": "hand.ply"}, convexify=False,
                 recompute_inertia=True, friction=.7, density=1000, gravity_compensation=.5)
    sim = simulation(cfg, tmp_path)
    gs = Mock()
    sim._spawn(gs, cfg)
    options = gs.morphs.URDF.call_args.kwargs
    assert options["file"] == str(tmp_path / "robot.urdf")
    assert options["links_to_keep"] == ("arm", "hand")
    assert options["merge_fixed_links"] is True
    assert options["convexify"] is False and options["recompute_inertia"] is True
    gs.materials.Rigid.assert_called_once_with(friction=.7, rho=1000, gravity_compensation=.5)
    assert sim.scene.add_entity.call_args.kwargs["material"] is gs.materials.Rigid.return_value


def test_physical_robot_configuration(request, tmp_path):
    if not request.config.getoption("--run-genesis"):
        pytest.skip("Use --run-genesis to check settings with real CPU physics")
    import genesis as gs
    backend = torch.device(gs.device).type if getattr(gs, "_initialized", False) else "cpu"
    model = tmp_path / "hinge.urdf"
    model.write_text('''<robot name="hinge_robot">
      <link name="base"><inertial><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>
      <link name="arm"><inertial><origin xyz="0 0 .1"/><mass value=".1"/><inertia ixx=".002" iyy=".002" izz=".002" ixy="0" ixz="0" iyz="0"/></inertial><visual><origin xyz="0 0 .1"/><geometry><box size=".04 .04 .2"/></geometry></visual></link>
      <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10" velocity="10"/></joint>
    </robot>''')
    scenario = Scenario(
        robot=RobotConfig(name="robot", urdf_file=model, fixed=True,
                          joint_names=("hinge",), link_names=("arm",), base_link_name="base",
                          initial_joint_positions=(0.,), kp=10., kd=1.,
                          stiffness=.25, damping=.15, armature=.02, frictionloss=.01,
                          force_limit=4., velocity_limit=.5,
                          joint_lower_limits=-.2, joint_upper_limits=.3, friction=.7),
        backend=backend, num_envs=2, headless=True, ground=False,
        collision=False, gravity=(0., 0., 0.),
    )
    Genesis = integration("genesis/genesis.py").Genesis
    with Genesis(scenario) as sim:
        idx = sim._joint_indices
        lower, upper = sim.robot.get_dofs_limit(idx)
        torch.testing.assert_close(lower, torch.full_like(lower, -.2))
        torch.testing.assert_close(upper, torch.full_like(upper, .3))
        for name, value in (("stiffness", .25), ("damping", .15), ("armature", .02), ("frictionloss", .01)):
            actual = getattr(sim.robot, "get_dofs_" + name)(idx)
            torch.testing.assert_close(actual, torch.full_like(actual, value))
        sim.set_targets(torch.tensor([[1.], [-1.]]))
        torch.testing.assert_close(sim._joint_targets, torch.tensor([[.3], [-.2]], device=sim.device))
        sim.step()
        assert torch.isfinite(sim.get_state().robot.joints.position).all()
