from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from policy.ppo.multi_ppo import MultiPPO
from task.chairman import rewards
from utils.rewards import RewardContext, RewardManager, RewardTerm, StatefulRewardTerm
from test_multi_ppo import make_env


def test_stage_masks_weights_and_one_shared_evaluation(monkeypatch):
    env, cfg = make_env()
    calls = []

    class Sample(RewardTerm):
        def __init__(self, *, stages=(1,), offset=0.):
            super().__init__(stages=stages)
            self.offset = offset

        def __call__(self, ctx):
            calls.append(ctx.state.stage.clone())
            return ctx.state.robot.position[:, 2] + self.offset

    monkeypatch.setattr(rewards, 'Sample', Sample, raising=False)
    cfg['reward_terms'] = {'custom': {'class': 'Sample', 'params': {'offset': 2.}},
                           'all': {'class': 'Sample', 'stages': None},
                           'disabled': {'class': 'Sample', 'stages': []}}
    for name, item in cfg['policies'].items():
        item['rewards'] = {'custom': 2., 'all': -1., 'disabled': 5.} if name == 'waist' else {}
    cfg['policies']['right_arm']['rewards'] = {'custom': .5}
    ctx = RewardContext(env.state, env.previous_action, env.previous_action, {})
    ctx.state.stage[:] = torch.tensor([0, 1], device=env.device)
    manager = RewardManager(cfg, 6, env.device, task_module=rewards)
    result = manager.compute(ctx)
    assert torch.allclose(result['waist'], torch.tensor([-.8, 4.8], device=env.device))
    assert torch.allclose(result['right_arm'], torch.tensor([0., 1.4], device=env.device))
    assert result['left_arm'].eq(0).all()
    assert len(calls) == 2  # Shared across policies; stages=[] is never evaluated.
    assert isinstance(manager.terms['custom'], Sample)
    assert manager.compute(ctx) is result and len(calls) == 2


def test_rewards_use_pre_reset_state_actions_and_stage():
    env, cfg = make_env()

    class Sample(RewardTerm):
        def __init__(self, *, stages=None):
            super().__init__(stages=stages)

        def __call__(self, ctx):
            return ctx.state.stage.float()+ctx.state.stage_elapsed.float()+ctx.actions[:, 0]+ctx.previous_actions[:, 0]

    cfg['reward_terms'] = {'Sample': {'stages': [1]}}
    for item in cfg['policies'].values():
        item['rewards'] = {'Sample': 1.}
    manager = RewardManager(cfg, 6, env.device, task_module=SimpleNamespace(Sample=Sample))
    env.sim.set_stage(torch.tensor([0], device=env.device), 1)
    env.checker.limits.fill_(.019)
    env.previous_action[:, 0] = .1
    action = torch.zeros(2, 34, device=env.device)
    action[:, 0] = .2
    env.step(action)
    assert env.last_step_info['done'].all() and env.state.stage.eq(0).all()
    assert env.last_step_info['reward_state'].stage.tolist() == [1, 0]
    result = manager(env)
    assert torch.allclose(result['waist'], torch.tensor([1.32, 0.], device=env.device))
    assert env.previous_action.eq(0).all()
    env.reset()
    with pytest.raises(RuntimeError, match='after'):
        manager(env)


def test_stage_transition_uses_completed_stage_for_rewards():
    env, cfg = make_env()

    class One(RewardTerm):
        def __init__(self, *, stages=(0,)):
            super().__init__(stages=stages)

        def __call__(self, ctx):
            return ctx.zeros() + 1

    cfg['reward_terms'] = {'One': {}}
    for item in cfg['policies'].values():
        item['rewards'] = {'One': 1.}
    env.scenario = replace(env.scenario, snapshot_probability=0.)
    env.checker.scenario = env.scenario
    env.checker.functions[0] = lambda state, _: (torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
    env.step(torch.zeros(2, 34))
    assert env.state.stage.eq(1).all()
    assert RewardManager(cfg, 6, env.device, task_module=SimpleNamespace(One=One))(env)['waist'].eq(1).all()


def test_default_rewards_and_ppo_collect_update():
    env, cfg = make_env()
    policy = MultiPPO(env, cfg)
    rollout = policy.collect(env, rollout_steps=2)
    for batch in rollout.values():
        assert batch['reward'].shape == (2, 2) and torch.isfinite(batch['reward']).all()
    assert any(batch['reward'].abs().sum() > 0 for batch in rollout.values())
    metrics = policy.update(rollout)
    assert len(metrics) == 6 and all(torch.isfinite(torch.tensor(item['loss'])) for item in metrics.values())


def test_invalid_reward_configuration_and_output(monkeypatch):
    env, cfg = make_env()
    for changes in ({'class': 'missing'}, {'stages': [6]}, {'stages': [-1]},
                    {'stages': [True]}, {'params': []}, {'params': {'missing': 1}},
                    {'params': {'sigma': 0}}, {'params': {'stages': [0]}}):
        invalid = deepcopy(cfg)
        invalid['reward_terms']['CenteredUpperBodyCOMReward'] = changes
        with pytest.raises(ValueError):
            RewardManager(invalid, 6, env.device, task_module=rewards)
    for weights in ({'missing': 1.}, {'CenteredUpperBodyCOMReward': float('nan')}, {'CenteredUpperBodyCOMReward': True}):
        invalid = deepcopy(cfg)
        invalid['policies']['waist']['rewards'] = weights
        with pytest.raises(ValueError):
            RewardManager(invalid, 6, env.device, task_module=rewards)

    class Invalid(rewards.CenteredUpperBodyCOMReward):
        def __call__(self, ctx):
            return ctx.zeros()[:, None]

    monkeypatch.setattr(rewards, 'CenteredUpperBodyCOMReward', Invalid)
    manager = RewardManager(cfg, 6, env.device, task_module=rewards)
    env.step(torch.zeros(2, 34, device=env.device))
    with pytest.raises(ValueError, match='finite floating'):
        manager(env)


def test_task_weights_work_without_yaml_duplication_and_can_be_overridden():
    env, cfg = make_env()

    class RightReach(RewardTerm):
        def __init__(self, *, stages=(0,)):
            super().__init__(stages=stages, weights={'right_arm': 3.})

        def __call__(self, ctx):
            return ctx.zeros() + 1.

    module = SimpleNamespace(RightReach=RightReach)
    env.step(torch.zeros(2, 34, device=env.device))
    assert RewardManager(cfg, 6, env.device, task_module=module)(env)['right_arm'].eq(3.).all()
    override = deepcopy(cfg)
    override['policies']['right_arm']['rewards'] = {'RightReach': 7.}
    assert RewardManager(override, 6, env.device, task_module=module)(env)['right_arm'].eq(7.).all()
    override['reward_terms']['RightReach'] = {'stages': [1]}
    assert RewardManager(override, 6, env.device, task_module=module)(env)['right_arm'].eq(0.).all()
    override['policies']['right_arm']['rewards'] = {}
    assert RewardManager(override, 6, env.device, task_module=module)(env)['right_arm'].eq(0.).all()


def test_task_class_discovery_has_no_shared_registry():
    class First(RewardTerm):
        def __init__(self, *, stages=None):
            super().__init__(stages=stages, weights={'waist': 1.})

    class Second(RewardTerm):
        def __init__(self, *, stages=None):
            super().__init__(stages=stages, weights={'waist': 2.})

    cfg = {'policies': {'waist': {}}}
    a = RewardManager(cfg, 6, 'cpu', task_module=SimpleNamespace(Sample=First))
    b = RewardManager(cfg, 6, 'cpu', task_module=SimpleNamespace(Sample=Second))
    assert a.weights == {'waist': {'Sample': 1.}}
    assert b.weights == {'waist': {'Sample': 2.}}


def test_all_task_rewards_have_explicit_constructors_and_calls():
    classes = [cls for cls in vars(rewards).values()
               if isinstance(cls, type) and cls.__module__ == rewards.__name__
               and issubclass(cls, RewardTerm)]
    assert len(classes) == 70
    for cls in classes:
        assert '__init__' in cls.__dict__ and '__call__' in cls.__dict__
        term = cls()
        assert term.stages is None or isinstance(term.stages, tuple)
        if isinstance(term, StatefulRewardTerm):
            assert callable(term.reset)


def test_stateful_instances_are_independent_and_support_partial_and_full_reset():
    from test_chairman_checkers import valid_state
    state = valid_state(3, n=2)
    chair = state.assets['chair'].links
    chair.position[:, 0] = torch.tensor([.25, 0., .1])
    chair.linear_velocity[:, 0] = torch.tensor([-.35, 0., 0.])
    action = torch.zeros(2, 34)
    first, independent = rewards.PullChairReward(), rewards.PullChairReward()

    def context():
        return RewardContext(state, action, action, {})

    baseline = first(context())
    state = replace(state, stage_elapsed=state.stage_elapsed + .02)
    chair.position[:, 0, 0] -= .004
    progress = first(context())
    assert (progress > baseline + .5).all()
    torch.testing.assert_close(independent(context()), baseline)
    first.reset(torch.tensor([0]))
    state = replace(state, stage_elapsed=state.stage_elapsed + .02)
    chair.position[:, 0, 0] -= .004
    partial = first(context())
    torch.testing.assert_close(partial[0], baseline[0])
    assert partial[1] > partial[0] + .5
    first.reset()
    assert not first.memory.values
    torch.testing.assert_close(first(context()), baseline)


def test_stage3_training_rewards_brake_before_success_and_peak_at_rest_inside():
    from policy.skrl.run import load_config
    from test_chairman_checkers import tick, valid_state

    cfg = load_config('chairman_skrl/train')['policy']
    big_cfg = load_config('chairman_skrl/big_train')['policy']
    terms = {'PullChairReward', 'Stage3ReverseVelocityReward'}
    for name in terms:
        assert cfg['reward_terms'][name]['params']['stop_inside_goal'] is True
        assert big_cfg['reward_terms'][name] == cfg['reward_terms'][name]
    cfg['reward_weights'] = {
        policy: {name: weight for name, weight in weights.items() if name in terms}
        for policy, weights in cfg['reward_weights'].items()
    }

    # Compare approach, overspeed and the reference speed at the checker boundary,
    # rest at the boundary, and movement versus rest 10 cm inside it.
    x = torch.tensor([.30, .15, .15, .15, .05, .05, -.249, -.25])
    speed = torch.tensor([.35, .35, .1232, 0., .20, 0., 0., 0.])
    state = valid_state(3, n=x.numel())
    chair = state.assets['chair'].links
    chair.position[:, 0, 0] = x + .02 * speed
    chair.linear_velocity[:, 0, 0] = -speed
    robot = state.robot.links
    robot.linear_velocity[:, robot.names.index('pelvis'), 0] = -speed
    actions = torch.zeros(x.numel(), 34)
    manager = RewardManager(cfg, 6, 'cpu', task_module=rewards)
    manager.compute(RewardContext(state, actions, actions, {}))
    state = tick(state)
    chair.position[:, 0, 0] = x
    totals = manager.compute(RewardContext(state, actions, actions, {}))
    pull = manager.last_components['PullChairReward']
    reverse = manager.last_components['Stage3ReverseVelocityReward']

    assert pull[0].item() == pytest.approx(.75)
    assert reverse[2].item() == pytest.approx(1.)
    assert reverse[1] < reverse[2]
    assert totals['walking'][1] < totals['walking'][2]
    assert pull[4] < pull[5]
    assert totals['walking'][3] > 1.5
    assert (totals['walking'][:5] < totals['walking'][5]).all()
    torch.testing.assert_close(pull[5:], torch.ones(3))
    torch.testing.assert_close(totals['walking'][5:], torch.full((3,), 3.25))
    torch.testing.assert_close(totals['left_arm'], .25 * pull)


def test_manager_owns_distinct_alias_instances_and_resets_only_selected_rows():
    from test_chairman_checkers import valid_state
    state = valid_state(3, n=2)
    state.assets['chair'].links.position[:, 0] = torch.tensor([.25, 0., .1])
    state.assets['chair'].links.linear_velocity[:, 0] = torch.tensor([-.35, 0., 0.])
    cfg = {'reward_terms': {'Alias': {'class': 'PullChairReward'}},
           'policies': {name: {'rewards': {}} for name in (
               'waist', 'left_arm', 'right_arm', 'walking', 'left_fingers', 'right_fingers')}}
    cfg['policies']['waist']['rewards'] = {'PullChairReward': 1., 'Alias': 1.}
    manager = RewardManager(cfg, 6, 'cpu', task_module=rewards)
    assert manager.terms['Alias'] is not manager.terms['PullChairReward']
    actions = torch.zeros(2, 34)
    manager.compute(RewardContext(state, actions, actions, {}))
    for term in manager.terms.values():
        assert term.memory.values
    manager.reset(torch.tensor([True, False]))
    assert manager._last_context is None
    for term in manager.terms.values():
        for value in term.memory.values.values():
            assert torch.isnan(value[0]).all() and torch.isfinite(value[1]).all()
    manager.reset()
    assert all(not term.memory.values for term in manager.terms.values())


def test_class_override_without_params_uses_selected_class():
    class First(RewardTerm):
        def __init__(self, *, stages=None):
            super().__init__(stages=stages, weights={'waist': 1.})

    class Second(RewardTerm):
        def __init__(self, *, stages=None):
            super().__init__(stages=stages)

    cfg = {'reward_terms': {'First': {'class': 'Second'}}, 'policies': {'waist': {}}}
    manager = RewardManager(cfg, 6, 'cpu', task_module=SimpleNamespace(First=First, Second=Second))
    assert isinstance(manager.terms['First'], Second)


@pytest.mark.parametrize('bad_value', [float('nan'), float('inf')])
def test_nonfinite_reward_outputs_are_rejected(bad_value):
    class Bad(RewardTerm):
        def __init__(self, *, stages=None):
            super().__init__(stages=stages, weights={'waist': 1.})

        def __call__(self, ctx):
            return ctx.zeros() + bad_value

    env, _ = make_env()
    manager = RewardManager({'policies': {'waist': {}}}, 6, 'cpu', task_module=SimpleNamespace(Bad=Bad))
    with pytest.raises(ValueError, match='finite'):
        manager.compute(RewardContext(env.state, env.previous_action, env.previous_action, {}))
