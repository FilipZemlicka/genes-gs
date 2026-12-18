from dataclasses import replace
from copy import deepcopy

import pytest
import torch

pytest.importorskip("skrl")

from env.chairman_env_share import ChairmanEnvShare
from policy.layout import ACTION_GROUPS
from policy.share.ppo import SharedPPO, checkpoint_metadata
from policy.share.run import load_config, run
from test_chairman_env import FakeSimulation, FakeWalker, scenario
from test_skrl import cpu_threads


def make_policy(*, full_size=False, progress=False):
    cfg = load_config("chairman_share/train", ["environment.backend=cpu", "environment.num_envs=2"])
    settings = cfg["policy"]
    if progress:
        cfg["task"] = "chairman_new"
        settings["reward_terms"] = {
            "RightFingersQualityDelta": {"class": "HeadQualityDelta", "params": {"head": "right_fingers"}}
        }
        settings["reward_weights"] = {name: {"TaskProgressDelta": 1.} for name in ACTION_GROUPS}
        settings["reward_weights"]["right_fingers"]["RightFingersQualityDelta"] = .25
    if not full_size:
        settings["actor_hidden_dims"] = [12, 8]
        settings["head_hidden_dims"] = dict.fromkeys(ACTION_GROUPS, [4])
        settings["critic_hidden_dims"] = [8]
        settings["ppo"].update(learning_epochs=1, mini_batches=1)
    env = ChairmanEnvShare(replace(scenario(), task_name=cfg["task"]), settings,
                           simulation=FakeSimulation(), walker=FakeWalker())
    return SharedPPO(env, settings, rollout_steps=2)


def test_shared_teacher_uses_original_rewards_and_privileged_observations():
    policy = make_policy(full_size=True)
    env = policy.env.core
    assert env.scenario.task_name == "chairman"
    assert env.reward_manager.weights["walking"]["PullChairReward"] == 1.25
    assert env.reward_manager.weights["right_arm"]["RightStage0ArmPoseReward"] == 1.
    assert "TaskProgressDelta" not in env.reward_manager.terms
    obs = env.get_observations()
    spans = env.observation_slices
    assert obs.shape == (2, 170)
    torch.testing.assert_close(obs[:, spans["hand_targets"]], torch.tensor(
        [[1., -.3, 0., 1., .3, 0.]]).expand(2, -1))
    torch.testing.assert_close(obs[:, spans["pelvis_position"]], torch.tensor([[0., 0., .8]]).expand(2, -1))
    actor_params = sum(p.numel() for p in policy.network.parameters()) - sum(
        p.numel() for p in policy.network.critic.parameters())
    assert actor_params == pytest.approx(170_180, rel=.05)
    assert sum(p.numel() for p in policy.network.parameters()) == pytest.approx(365_514, rel=.05)
    assert policy.models["right_arm"][0].out_features > policy.models["right_fingers"][0].out_features


def test_shared_ppo_updates_all_heads_and_resumes(tmp_path):
    policy = make_policy()
    policy.env.reset()
    groups = {"trunk": policy.network.trunk, "critic": policy.network.critic, **policy.models}
    before = {name: [p.detach().clone() for p in module.parameters()] for name, module in groups.items()}
    metrics = policy.train_iteration()
    assert set(metrics) == set(ACTION_GROUPS)
    assert policy.env_steps == 4 and policy.updates == 1
    for name, module in groups.items():
        assert any(not torch.equal(p, old) for p, old in zip(module.parameters(), before[name])), name
    path = tmp_path / "checkpoint_000000000004.pt"
    policy.save(path)
    assert checkpoint_metadata(path)["kind"] == "chairman_share"
    restored = make_policy()
    restored.load(path, training=True)
    obs = policy.env.core.get_observations()
    torch.testing.assert_close(policy.act(obs)[0], restored.act(obs)[0])
    assert restored.env_steps == policy.env_steps
    assert restored.optimizer.state

    from policy.dagger.run import _teacher_backend

    env_class, teacher_class, metadata = _teacher_backend("chairman_share")
    assert env_class is ChairmanEnvShare
    teacher = teacher_class(policy.env, metadata(path)["policy_config"], rollout_steps=2, training=False)
    teacher.load(path, restore_rng=False)
    torch.testing.assert_close(policy.act(obs)[0], teacher.act(obs)[0])


def test_timeout_bootstraps_from_observation_before_reset(monkeypatch):
    policy = make_policy()
    policy.env.reset()
    env = policy.env.core
    env.checker.limits.fill_(.019)
    progress = env.observation_slices["stage_progress"]

    def critic(obs):
        scale = env.scenario.stage_time_limits[0] / env.control_dt
        return (obs[:, progress] * scale).expand(-1, len(policy.names))

    monkeypatch.setattr(policy.network.critic, "forward", critic)
    rewards, batch = policy._collect(None)
    returns = batch[-1]
    assert env.last_step_info["truncated"].all()
    assert not env.last_step_info["terminated"].any()
    assert not env.get_observations()[:, progress].any()
    torch.testing.assert_close(returns, rewards.flatten(0, 1) + policy.settings["discount_factor"])


def test_progress_is_signed_and_stationary_release_has_zero_reward():
    from task.chairman_new.checker import STAGE2_FINGER_JOINT_TARGETS
    from utils.rewards import RewardContext

    policy = make_policy(progress=True)
    env = policy.env.core
    previous = deepcopy(env.state)
    previous.stage.fill_(4)
    ids = [previous.robot.joints.names.index(name) for name in STAGE2_FINGER_JOINT_TARGETS
           if name.startswith("right_")]
    previous.robot.joints.position[:, ids] = 1.
    opened = deepcopy(previous)
    opened.robot.joints.position[:, ids] = .6
    manager = env.reward_manager
    success = torch.zeros(env.num_envs, dtype=torch.bool)

    def reward(start, end):
        context = RewardContext(end, env.previous_action, env.previous_action, {"success": success},
                                previous_state=start)
        return manager.compute(context)["right_fingers"]

    assert not reward(previous, previous).any()
    forward = reward(previous, opened)
    assert (forward > 0).all()
    torch.testing.assert_close(reward(opened, previous), -forward)
    assert not reward(opened, opened).any()


def test_transition_keeps_completed_score_without_rewarding_the_new_phase_entry():
    from task.chairman_new.checker import STAGE2_FINGER_JOINT_TARGETS, TARGET_CHAIR_POSITION
    from utils.rewards import RewardContext

    policy = make_policy(progress=True)
    env = policy.env.core
    manager = env.reward_manager
    before = deepcopy(env.state)
    before.stage.fill_(3)
    chair, robot = before.assets["chair"].links, before.robot.links
    for hand, target in (("endeffector", "target_hand_right"), ("left_endeffector", "target_hand_left")):
        robot.position[:, robot.names.index(hand)] = chair.position[:, chair.names.index(target)]
    for joint, target in STAGE2_FINGER_JOINT_TARGETS.items():
        before.robot.joints.position[:, before.robot.joints.names.index(joint)] = target
    finished = deepcopy(before)
    finished.assets["chair"].links.position[:, chair.names.index("base_link")] = torch.tensor(TARGET_CHAIR_POSITION)

    def step(previous, current, success):
        context = RewardContext(current, env.previous_action, env.previous_action,
                                {"success": torch.full((2,), success)}, previous_state=previous)
        manager.compute(context)
        return manager.last_components["TaskProgressDelta"]

    torch.testing.assert_close(step(before, finished, True), torch.full((2,), 1 / 6))
    next_phase = deepcopy(finished)
    next_phase.stage.fill_(4)
    assert not step(next_phase, next_phase, False).any()
    term = manager.terms["TaskProgressDelta"]
    torch.testing.assert_close(term.last_score, torch.full((2,), 4 / 6))


def test_stage0_requires_arm_pose_and_reports_sustained_envelope_violation():
    from task.chairman_new.checker import STAGE0_ARM_POSE, check_stage0, create_checker_context

    policy = make_policy(progress=True)
    env = policy.env.core
    context = create_checker_context(env.scenario, env.device)
    state = deepcopy(env.state)
    pelvis = state.robot.links.names.index("pelvis")
    state.robot.links.position[:, pelvis, :2] = torch.tensor([1., .65])
    state.robot.links.quaternion[:, pelvis] = torch.tensor([.5 ** .5, 0., 0., -(.5 ** .5)])
    for arm in STAGE0_ARM_POSE.values():
        for joint, target in arm.items():
            state.robot.joints.position[:, state.robot.joints.names.index(joint)] = target
    wrist = state.robot.joints.names.index("right_wrist_yaw_joint")
    state.robot.joints.position[:, wrist] = torch.tensor([0., 1.3])
    for step in range(10):
        state = replace(state, stage_elapsed=torch.full((2,), .02 * (step + 1)))
        success, failed = check_stage0(state, env.scenario, context=context)
    assert success.tolist() == [True, False]
    assert failed.tolist() == [False, True]
    assert context.failures["stage0_arm_envelope_failure"].tolist() == [False, True]


def test_shared_runner_evaluates_latest_run_and_loads_it_for_video(tmp_path, monkeypatch):
    from policy.skrl import run as runner
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    def factory(scene, **options):
        options.pop("motion_checkpoint", None)
        return ChairmanEnvShare(replace(scene, num_envs=2), simulation=FakeSimulation(), walker=FakeWalker(), **options)

    overrides = ["environment.backend=cpu", "environment.num_envs=2", f"output_directory={tmp_path}"]
    training = load_config("chairman_share/train", [*overrides, "training.iterations=1",
                           "training.rollout_steps=2", "policy.ppo.learning_epochs=1",
                           "augmentation.observations.scale=1", "augmentation.actions.scale=1"])
    directory = run(training, env_factory=factory)
    checkpoint = directory / "checkpoint_000000000004.pt"
    events = EventAccumulator(str(directory / "tensorboard")).Reload()
    assert events.Scalars("policies/walking/reward_mean")[0].step == 4
    evaluation = load_config("chairman_share/eval", [*overrides, "evaluation.model_directory=null",
                            "evaluation.episodes=2", "evaluation.total_step_cap=2",
                            "augmentation.observations.scale=1", "augmentation.actions.scale=1"])
    report = run(evaluation, env_factory=factory)
    assert report.parent == directory and (report / "eval_ppo_summary.csv").is_file()

    def record(core, policy, settings, output, *, diagnostic_directory):
        obs, _ = core.reset()
        assert policy.updates == 1
        assert policy.act(obs)[0].shape == (2, 34)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.touch()

    monkeypatch.setattr(runner, "record_video", record)
    monkeypatch.setattr(runner.shutil, "which", lambda _: "ffmpeg")
    video = run(load_config("chairman_share/video", [*overrides, "video.checkpoint=null", "video.output=null",
                           "evaluation.model_directory=null"]), env_factory=factory)
    assert video.is_file() and video.name.startswith(checkpoint.stem)
