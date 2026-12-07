from copy import deepcopy
import pytest
import torch

from env.chairman_env import ChairmanEnv
from policy.ppo.multi_ppo import ACTION_GROUPS, MultiPPO, load_policy_config, observation_fields
from policy.ppo.ppo import compute_gae
from test_chairman_env import FakeSimulation, FakeWalker, scenario


def make_env():
    config = load_policy_config()
    config["defaults"].update(epochs=1, minibatch_size=4)
    for cfg in config["policies"].values():
        cfg.update(actor_hidden_dims=[16], critic_hidden_dims=[16])
    sim = FakeSimulation()
    for state in (sim.initial, sim.state):
        links = state.robot.links
        links.names += ("left_hand_palm_link",)
        links.position = torch.cat((links.position, links.position[:, :1].clone()*2), dim=1)
        links.quaternion = torch.cat((links.quaternion, links.quaternion[:, :1].clone()), dim=1)
        links.linear_velocity = torch.cat((links.linear_velocity, links.linear_velocity[:, :1].clone()), dim=1)
        links.angular_velocity = torch.cat((links.angular_velocity, links.angular_velocity[:, :1].clone()), dim=1)
    env = ChairmanEnv(scenario(), simulation=sim, walker=FakeWalker(),
                      observation_fields=observation_fields(config), reward_config=config)
    env.reset()
    return env, config


def test_partition_observations_and_physical_actions():
    env, config = make_env()
    policy = MultiPPO(env, config)
    assert {k: len(v) for k,v in ACTION_GROUPS.items()} == dict(right_arm=7, right_fingers=7, left_arm=7, left_fingers=7, waist=3, walking=3)
    assert len(policy.actor_indices["walking"]) != len(policy.actor_indices["waist"])
    # Every output has a unique owner and distinct actors do not share parameters.
    assert sorted(torch.cat(list(policy.action_indices.values())).tolist()) == list(range(34))
    assert len({id(p) for model in policy.models.values() for p in model.parameters()}) == sum(len(list(m.parameters())) for m in policy.models.values())
    obs = env.get_observations()
    action, data = policy.act(obs)
    assert action.shape == (2,34)
    assert (action >= env.action_space.low).all() and (action <= env.action_space.high).all()
    assert torch.isfinite(action).all()
    for name, model in policy.models.items():
        assert torch.allclose(data[name]["logp"], model.log_prob(model.distribution(data[name]["obs"]), data[name]["raw"]))
    # Changing only a right-arm joint cannot affect a waist actor's input/output.
    baseline, _ = policy.act(obs, deterministic=True)
    changed = obs.clone()
    index = policy.actor_indices["right_arm"][-1]
    changed[:, index] += 10
    after, _ = policy.act(changed, deterministic=True)
    assert torch.equal(baseline[:,policy.action_indices["waist"]], after[:,policy.action_indices["waist"]])
    assert env.step(action)[0].shape == obs.shape


def test_rollout_update_per_policy_rewards_and_checkpoint(tmp_path):
    env, config = make_env()
    # Exercise a real stage-0 timeout and terminal-observation bootstrapping.
    env.checker.limits.fill_(.03)
    policy = MultiPPO(env, config)
    batch = policy.collect(env, lambda e: {name: e.previous_action.square().sum(-1)*-(i+1)
                                          for i,name in enumerate(ACTION_GROUPS)}, rollout_steps=3)
    assert batch["waist"]["done"][1].all()
    assert not batch["waist"]["terminated"][1].any()
    before = {name: {k:v.clone() for k,v in model.state_dict().items()} for name, model in policy.models.items()}
    metrics = policy.update(batch)
    assert policy.updates == 1
    for name in ACTION_GROUPS:
        assert torch.isfinite(torch.tensor(metrics[name]["loss"]))
        assert any(not torch.equal(before[name][key], value) for key,value in policy.models[name].state_dict().items())
    path = tmp_path / "policy.pt"
    policy.save(path)
    restored = MultiPPO(env, config)
    restored.load(path)
    obs = env.get_observations()
    assert torch.equal(policy.act(obs, True)[0], restored.act(obs, True)[0])
    assert restored.updates == 1 and all(opt.state for opt in restored.optimizers.values())
    different = deepcopy(config)
    different["policies"]["waist"]["observations"] = ["chair_position"]
    with pytest.raises(ValueError, match="Checkpoint"):
        MultiPPO(env, different).load(path)


def test_separate_critic_observation_and_configuration_errors():
    env, config = make_env()
    config["policies"]["waist"]["critic_observations"] = ["chair_position", "stage"]
    policy = MultiPPO(env, config)
    assert len(policy.critic_indices["waist"]) == 9
    assert len(policy.actor_indices["waist"]) != 9
    for update in ({"observations": ["missing"]}, {"learning_rate": -1},
                   {"actor_hidden_dims": [0]}, {"observations": ["stage", "stage"]},
                   {"observations": [{"field": "joint_position", "group": "walking"}]}):
        invalid = deepcopy(config)
        invalid["policies"]["waist"].update(update)
        with pytest.raises(ValueError):
            MultiPPO(env, invalid)
    invalid = deepcopy(config)
    del invalid["policies"]["left_arm"]
    with pytest.raises(ValueError, match="six"):
        MultiPPO(env, invalid)


def test_gae_distinguishes_timeout_from_terminal_and_stops_at_reset():
    reward = torch.tensor([[1.,1.],[100.,100.]],device="cpu")
    value = torch.zeros_like(reward)
    next_value = torch.ones_like(reward)*10
    done = torch.tensor([[True,True],[True,True]],device="cpu")
    terminated = torch.tensor([[False,True],[True,True]],device="cpu")
    advantage, _ = compute_gae(reward, value, next_value, done, terminated, .9, .95)
    assert torch.equal(advantage[0],torch.tensor([10.,1.],device="cpu"))


def test_collect_consumes_environment_rewards_and_evaluates_each_step_once(monkeypatch):
    env, config = make_env()
    policy = MultiPPO(env, config)
    assert not hasattr(policy, 'reward_manager')
    from unittest.mock import Mock
    compute = Mock(wraps=env.reward_manager.compute)
    monkeypatch.setattr(env.reward_manager, 'compute', compute)
    batch = policy.collect(env, rollout_steps=3)
    assert compute.call_count == 3
    for name in policy.models:
        assert batch[name]['reward'].shape == (3, 2)
        torch.testing.assert_close(batch[name]['reward'][-1], env.rewards[name])


def test_policy_does_not_override_environment_reward_configuration():
    env, config = make_env()
    rewards = deepcopy(config)
    for item in rewards['policies'].values():
        item['rewards'] = {}
    rewards['policies']['waist']['rewards'] = {'TerminationCfg': 3.}
    env.configure_rewards(rewards)
    manager = env.reward_manager
    policy = MultiPPO(env, config)
    assert env.reward_manager is manager
    env.checker.limits.fill_(.019)
    obs, values = env.step(torch.zeros(2, 34))
    assert env.last_step_info['done'].all()
    torch.testing.assert_close(values['waist'], torch.full((2,), 3.))
    assert all(value.eq(0).all() for name, value in values.items() if name != 'waist')
    # Returned reward belongs to the terminal step, despite auto-reset observations.
    assert env.state.stage.eq(0).all() and obs.shape == (2, env.num_observations)
