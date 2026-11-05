from copy import deepcopy
from dataclasses import replace
import pytest
import torch

from policy.ppo.multi_ppo import MultiPPO
from task.chairman import rewards
from utils.rewards import RewardContext, RewardManager, reward_term
from test_multi_ppo import make_env


def test_stage_masks_weights_shared_evaluation_and_function_defaults(monkeypatch):
    env, cfg = make_env()
    calls = []
    def formula(ctx, offset=0.):
        calls.append(ctx.state.stage.clone())
        return ctx.state.robot.position[:, 2]+offset
    monkeypatch.setattr(rewards, "sample", reward_term(stages=(1,))(formula), raising=False)
    cfg["reward_terms"] = {"from_function": {"function": "sample", "params": {"offset": 2.}},
                           "all": {"function": "sample", "stages": None},
                           "disabled": {"function": "sample", "stages": []}}
    for name, item in cfg["policies"].items():
        item["rewards"] = {"from_function": 2., "all": -1., "disabled": 5.} if name == "waist" else {}
    cfg["policies"]["right_arm"]["rewards"] = {"from_function": .5}
    ctx = RewardContext(env.state, env.previous_action, env.previous_action, {})
    ctx.state.stage[:] = torch.tensor([0, 1], device=env.device)
    manager = RewardManager(cfg, env.scenario.num_stages, env.device, task_module=rewards)
    result = manager.compute(ctx)
    assert torch.allclose(result["waist"],torch.tensor([-.8,4.8],device=env.device))
    assert torch.allclose(result["right_arm"],torch.tensor([0.,1.4],device=env.device))
    assert result["left_arm"].eq(0).all()
    assert len(calls) == 3  # each term once, not once per policy


def test_rewards_use_pre_reset_state_actions_and_stage(monkeypatch):
    env, cfg = make_env()
    def formula(ctx):
        return ctx.state.stage.float()+ctx.state.stage_elapsed.float()+ctx.actions[:,0]+ctx.previous_actions[:,0]
    monkeypatch.setattr(rewards, "sample", reward_term()(formula), raising=False)
    cfg["reward_terms"] = {"sample": {"stages": [1]}}
    for item in cfg["policies"].values():
        item["rewards"] = {"sample": 1.}
    manager = RewardManager(cfg,6,env.device,task_module=rewards)
    env.sim.set_stage(torch.tensor([0],device=env.device),1)
    env.checker.limits.fill_(.019)
    env.previous_action[:,0] = .1
    action = torch.zeros(2,34,device=env.device)
    action[:,0] = .2
    env.step(action)
    assert env.last_step_info["done"].all() and env.state.stage.eq(0).all()
    assert env.last_step_info["reward_state"].stage.tolist() == [1,0]
    result = manager(env)
    assert torch.allclose(result["waist"],torch.tensor([1.32,0.],device=env.device))
    assert env.previous_action.eq(0).all()
    env.reset()
    with pytest.raises(RuntimeError,match="after"):
        manager(env)


def test_stage_transition_uses_completed_stage_for_rewards(monkeypatch):
    env, cfg = make_env()
    def one(ctx):
        return torch.ones(ctx.state.num_envs, device=env.device)
    monkeypatch.setattr(rewards, "one", reward_term(stages=(0,))(one), raising=False)
    cfg["reward_terms"] = {"one": {}}
    for item in cfg["policies"].values():
        item["rewards"] = {"one": 1.}
    env.scenario = replace(env.scenario, snapshot_probability=0.)
    env.checker.scenario = env.scenario
    env.checker.functions[0] = lambda state, _: (torch.ones(2,dtype=torch.bool,device=env.device),torch.zeros(2,dtype=torch.bool,device=env.device))
    env.step(torch.zeros(2,34,device=env.device))
    assert env.state.stage.eq(1).all()
    assert RewardManager(cfg,6,env.device,task_module=rewards)(env)["waist"].eq(1).all()


def test_default_rewards_and_ppo_collect_update():
    env, cfg = make_env()
    policy = MultiPPO(env,cfg)
    rollout = policy.collect(env,rollout_steps=2)
    for batch in rollout.values():
        assert batch["reward"].shape == (2,2) and torch.isfinite(batch["reward"]).all()
    assert any(batch["reward"].abs().sum()>0 for batch in rollout.values())
    metrics = policy.update(rollout)
    assert len(metrics) == 6 and all(torch.isfinite(torch.tensor(item["loss"])) for item in metrics.values())


def test_invalid_reward_configuration_and_function_output(monkeypatch):
    env, cfg = make_env()
    for changes in ({"function": "missing"}, {"stages": [6]}, {"stages": [-1]},
                    {"stages": [True]}, {"params": []}):
        invalid = deepcopy(cfg)
        invalid["reward_terms"]["CenteredUpperBodyCOMReward"] = changes
        with pytest.raises(ValueError):
            RewardManager(invalid,6,env.device,task_module=rewards)
    for weights in ({"missing": 1.}, {"CenteredUpperBodyCOMReward": float('nan')}, {"CenteredUpperBodyCOMReward": True}):
        invalid = deepcopy(cfg)
        invalid["policies"]["waist"]["rewards"] = weights
        with pytest.raises(ValueError):
            RewardManager(invalid,6,env.device,task_module=rewards)
    def invalid(ctx):
        return ctx.zeros()[:,None]
    monkeypatch.setattr(rewards, "waist_posture", reward_term(name="CenteredUpperBodyCOMReward", weights={"waist": 1.})(invalid))
    manager = RewardManager(cfg,6,env.device,task_module=rewards)
    env.step(torch.zeros(2,34,device=env.device))
    with pytest.raises(ValueError,match="finite floating"):
        manager(env)


def test_task_weights_work_without_yaml_duplication_and_can_be_overridden(monkeypatch):
    env, cfg = make_env()
    @reward_term(name="right_reach", stages=(0,), weights={"right_arm": 3.})
    def formula(ctx):
        return ctx.zeros()+1.
    from types import SimpleNamespace
    task_module=SimpleNamespace(reach_right_hand=formula)
    env.step(torch.zeros(2,34,device=env.device))
    default = RewardManager(cfg,6,env.device,task_module=task_module)
    assert default(env)["right_arm"].eq(3.).all()
    override = deepcopy(cfg)
    override["policies"]["right_arm"]["rewards"] = {"right_reach": 7.}
    assert RewardManager(override,6,env.device,task_module=task_module)(env)["right_arm"].eq(7.).all()
    override["reward_terms"]["right_reach"] = {"stages": [1]}
    assert RewardManager(override,6,env.device,task_module=task_module)(env)["right_arm"].eq(0.).all()
    override["policies"]["right_arm"]["rewards"] = {}
    assert RewardManager(override,6,env.device,task_module=task_module)(env)["right_arm"].eq(0.).all()


def test_task_function_discovery_has_no_shared_registry():
    from types import SimpleNamespace
    @reward_term(weights={"waist": 1.})
    def first(ctx):
        return ctx.zeros()+1.
    @reward_term(weights={"waist": 2.})
    def second(ctx):
        return ctx.zeros()+1.
    cfg = {"policies": {"waist": {}}}
    a = RewardManager(cfg,6,"cpu",task_module=SimpleNamespace(sample=first))
    b = RewardManager(cfg,6,"cpu",task_module=SimpleNamespace(sample=second))
    assert a.weights == {"waist": {"sample": 1.}}
    assert b.weights == {"waist": {"sample": 2.}}
