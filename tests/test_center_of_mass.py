from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from core import LinkState, RobotConfig, Scenario
from task.chairman.rewards import CenteredUpperBodyCOMReward, UpperBodyCenterOfMassPenalty
from utils.modules import integration
from utils.rewards import RewardContext, RewardManager
from test_chairman_checkers import valid_state
from test_multi_ppo import make_env


def com_context(masses=None):
    state = valid_state(0, n=2)
    names = ('pelvis', 'torso_link', 'arm', 'leg')
    position = torch.zeros(2, 4, 3)
    quaternion = torch.zeros(2, 4, 4)
    quaternion[..., 0] = 1.
    centers = position.clone()
    centers[:, 2, 0] = 2.
    centers[:, 3, 0] = 100.  # a very heavy leg must not enter upper-body COM
    state.robot.links = LinkState(
        names, position, quaternion,
        parent_names=(None, 'pelvis', 'torso_link', 'pelvis'),
        center_of_mass=centers,
        mass=torch.tensor([[10., 1., 3., 1000.], [10., 1., 1., 1000.]]) if masses is None else masses,
    )
    actions = torch.zeros(2, 34)
    return RewardContext(state, actions, actions, {})


def test_reward_uses_solver_com_and_per_world_masses_for_only_the_subtree():
    ctx = com_context()
    reward = CenteredUpperBodyCOMReward(sigma=.5)
    com = reward.center_of_mass(ctx)
    torch.testing.assert_close(com, torch.tensor([[1.5, 0., 0.], [1., 0., 0.]]))
    expected = torch.exp(-.5 * com[:, 0].square() / .5**2)
    torch.testing.assert_close(reward(ctx), expected)
    penalty = UpperBodyCenterOfMassPenalty()
    penalty(ctx)
    assert penalty.center_of_mass(ctx) is com  # one reduction per root per completed step
    # Model-space link origins do not substitute for the solver's actual COM.
    assert ctx.state.robot.links.position.eq(0).all()


def test_shared_masses_and_custom_root_are_supported_without_urdf():
    ctx = com_context(torch.tensor([10., 1., 3., 1000.]))
    reward = CenteredUpperBodyCOMReward(root_link='arm')
    torch.testing.assert_close(reward.center_of_mass(ctx), torch.tensor([[2., 0., 0.], [2., 0., 0.]]))
    assert reward.requires_link_inertials
    # No file path or URDF metadata is supplied to the reward.
    assert not ctx.checks


def test_missing_inertial_data_and_topology_fail_clearly():
    ctx = com_context()
    ctx.state.robot.links.center_of_mass = None
    with pytest.raises(ValueError, match='include_link_inertials'):
        CenteredUpperBodyCOMReward()(ctx)
    ctx = com_context()
    ctx.state.robot.links.parent_names = ()
    with pytest.raises(ValueError, match='topology'):
        CenteredUpperBodyCOMReward()(ctx)


def test_manager_requests_inertials_only_for_enabled_com_rewards():
    from policy.ppo.multi_ppo import load_policy_config
    cfg = load_policy_config()
    for settings in cfg['policies'].values():
        settings['rewards'] = {}
    cfg['policies']['waist']['rewards'] = {'TerminationCfg': 1.}
    from task.chairman import rewards
    assert not RewardManager(cfg, 6, 'cpu', task_module=rewards).requires_link_inertials
    cfg['policies']['waist']['rewards'] = {'CenteredUpperBodyCOMReward': 1.}
    assert RewardManager(cfg, 6, 'cpu', task_module=rewards).requires_link_inertials
    cfg['reward_terms']['CenteredUpperBodyCOMReward'] = {'stages': []}
    assert not RewardManager(cfg, 6, 'cpu', task_module=rewards).requires_link_inertials


def test_inertial_snapshot_is_lazy_cached_and_copies_effective_mass():
    from test_state_cache import simulation
    sim, _ = simulation()
    links = com_context().state.robot.links
    links.center_of_mass = links.mass = None
    sim._state_cache = SimpleNamespace(robot=SimpleNamespace(links=links))
    sim.robot = Mock(link_start=5, link_end=9)
    centers = torch.arange(24).reshape(2, 4, 3).float()
    sim.robot.get_links_pos.return_value = centers
    sim.robot.get_links_inertial_mass.return_value = torch.tensor([1., 2., 3., 4.])
    sim.scene.sim = Mock()
    shift = torch.tensor([[0., 1., 0., 0.], [0., 0., 2., 0.]])
    sim.scene.sim.rigid_solver.get_links_mass_shift.return_value = shift
    snapshot = sim.get_state()
    sim.robot.get_links_pos.assert_not_called()
    assert sim.get_state(include_link_inertials=True) is snapshot
    assert sim.get_state(include_link_inertials=True) is snapshot
    sim.robot.get_links_pos.assert_called_once_with(ref='link_com')
    sim.robot.get_links_inertial_mass.assert_called_once()
    sim.scene.sim.rigid_solver.get_links_mass_shift.assert_called_once_with(links_idx=[5, 6, 7, 8])
    torch.testing.assert_close(links.mass, torch.tensor([[1., 3., 3., 4.], [1., 2., 5., 4.]]))
    centers.fill_(100.)
    shift.fill_(100.)
    assert not links.center_of_mass.eq(100.).all()
    assert links.mass.max() == 5.


def test_completed_step_retains_inertials_across_auto_reset(monkeypatch):
    # Use a deterministic reset template; this test concerns snapshot lifetime,
    # independent of task-specific stage-0 randomization.
    from task.chairman import reset as task_reset
    monkeypatch.setattr(task_reset, 'init_stage0', lambda initial, *, out=None: deepcopy(initial))
    from policy.ppo.multi_ppo import MultiPPO
    env, cfg = make_env()
    policy = MultiPPO(env, cfg)
    assert env.include_link_inertials
    env.checker.limits.fill_(.019)
    env.step(torch.zeros(2, 34))
    completed = env.last_step_info['reward_state']
    assert completed.robot.links.center_of_mass is not None
    assert env.last_step_info['done'].all()
    # The reset snapshot does not retroactively replace the completed-step data.
    assert env.state is not completed
    assert env.state.robot.links.center_of_mass is None
    result = env.reward_manager(env)
    assert all(torch.isfinite(value).all() for value in result.values())


@pytest.mark.parametrize('merge_fixed_links', [False, True])
def test_physical_genesis_com_matches_analytic_mass_average(request, tmp_path, merge_fixed_links):
    if not request.config.getoption('--run-genesis'):
        pytest.skip('Use --run-genesis for solver COM and merged-link verification')
    import genesis as gs
    backend = torch.device(gs.device).type if getattr(gs, '_initialized', False) else 'cpu'
    model = tmp_path / 'upper_body.urdf'
    model.write_text('''<robot name="upper_body">
      <link name="pelvis"><inertial><mass value="10"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>
      <link name="torso_link"><inertial><origin xyz=".1 0 0"/><mass value="2"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>
      <joint name="waist" type="revolute"><parent link="pelvis"/><child link="torso_link"/><origin xyz="0 0 .5"/><axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="10" velocity="10"/></joint>
      <link name="hand"><inertial><origin xyz=".2 0 0"/><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>
      <joint name="arm" type="fixed"><parent link="torso_link"/><child link="hand"/><origin xyz=".5 0 0"/></joint>
    </robot>''')
    scenario = Scenario(
        robot=RobotConfig(name='robot', urdf_file=model, fixed=True, joint_names=('waist',),
                          merge_fixed_links=merge_fixed_links, initial_joint_positions=(0.,)),
        backend=backend, num_envs=2, ground=False, collision=False, gravity=(0., 0., 0.),
    )
    Genesis = integration('genesis/genesis.py').Genesis
    with Genesis(scenario) as sim:
        reward = CenteredUpperBodyCOMReward(sigma=.5)
        state = sim.get_state(include_link_inertials=True)
        actions = torch.zeros(2, 1, device=sim.device)
        ctx = RewardContext(state, actions, actions, {})
        expected = torch.tensor([.3, 0., .5], device=sim.device).expand(2, -1)
        torch.testing.assert_close(reward.center_of_mass(ctx), expected, atol=1.e-5, rtol=1.e-5)
        assert ('hand' not in state.robot.links.names) == merge_fixed_links
        # Read the current solver mass after a runtime change.
        torso = state.robot.links.names.index('torso_link')
        if getattr(getattr(gs, "link_ref_frame", None), "link_COM", None) is not None:
            shift = torch.ones_like(state.robot.links.mass[..., torso])
            sim.robot.set_links_mass(state.robot.links.mass[..., torso:torso+1] + shift[..., None],
                                     links_idx_local=[torso])
        else:
            shift = torch.tensor([1., 2.], device=sim.device)
            sim.robot.set_mass_shift(shift[:, None], links_idx_local=[torso])
        sim.step()
        updated = sim.get_state(include_link_inertials=True)
        torch.testing.assert_close((updated.robot.links.mass - state.robot.links.mass)[..., torso], shift)
        # Snapshot COM is independent of subsequent resets and solver updates.
        saved = state.robot.links.center_of_mass.clone()
        reset = sim.get_state()
        reset = deepcopy(reset)
        reset.robot.joints.position[:] = .5
        sim.reset(reset)
        moved = sim.get_state(include_link_inertials=True)
        assert not torch.allclose(moved.robot.links.center_of_mass, saved)
        torch.testing.assert_close(state.robot.links.center_of_mass, saved)
