from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from env.task_env import TaskEnv
from utils.config import load_config
from utils.config import ROOT
from utils.reset_curiculum import ResetCurriculum
from policy.ppo.ppo import PPO, compute_gae
from policy.dagger.dagger import DAgger
from bridge.pose_bridge import camera_matrix


def config():
    return load_config("chairman/legacy/train_smoke")


def actions(env):
    return torch.zeros(env.num_envs, env.num_actions, device=env.device)


def complete_current(env, ids):
    """Put selected synthetic worlds at their actual configured success target."""
    for index in ids:
        sid = int(env.stage[index])
        metric = env.cfg["task"]["stages"][sid]["metric"]
        env.goals[index, sid] = env.state["base_pos"][index] if metric == "base_xy" else env.state["right_hand_pos"][index] if metric == "hand" else env.backend.asset_pose("chair")[0][index]


def test_config_includes_overrides_and_rejects_typos():
    cfg = load_config("chairman/legacy/train_smoke", ["env.num_envs=3"])
    assert cfg["env"]["num_envs"] == 3
    assert cfg["task"]["name"] == "chairman"
    with pytest.raises(ValueError, match="Unknown configuration"):
        load_config("chairman/legacy/train", ["env.num_env=3"])
    with pytest.raises(ValueError, match="positive integer"):
        load_config("chairman/legacy/train", ["env.num_envs=0"])
    with pytest.raises(ValueError, match="Invalid/cyclic"):
        load_config("../../README")


def test_parallel_reset_does_not_touch_other_worlds():
    with TaskEnv(config()) as env:
        env.backend.state_tensors["q"][1] = 5
        env.actions[1] = 0.7
        before = env.capture_snapshot(torch.tensor([1]))
        env.reset([0, 2])
        after = env.capture_snapshot(torch.tensor([1]))
        assert all(torch.equal(before[k], after[k]) for k in before)
        with pytest.raises(ValueError):
            env.reset([1, 1])


def test_stage_success_continues_physics_and_records_entry_state():
    cfg = config()
    cfg["task"]["stages"][0]["hold_steps"] = 1
    with TaskEnv(cfg) as env:
        complete_current(env, [0, 1])
        state_before = env.backend.state()
        _, _, done, info = env.step(actions(env))
        assert not done[:2].any()
        assert env.stage[:2].tolist() == [1, 1]
        assert info["stage_changed"][:2].all()
        assert env.curriculum.sizes[1] == 2
        assert env.curriculum.max_unlocked_stage == 1
        assert torch.equal(state_before["q"], env.state["q"])
        assert torch.equal(state_before["right_hand_pos"], env.state["right_hand_pos"])


def test_curriculum_downstream_reset_bypasses_initial_hook(monkeypatch):
    cfg = config()
    cfg["task"]["stages"][0]["hold_steps"] = 1
    cfg["reset_curriculum"]["latest_stage_probability"] = 1.0
    with TaskEnv(cfg) as env:
        complete_current(env, [0, 1])
        env.step(actions(env))
        sampled = env.curriculum.sample(1, 1)
        assert "backend/state/q" in sampled
        def unexpected(*args):
            raise AssertionError("Stage 1 must not invoke task/reset.py")
        monkeypatch.setattr(env.reset_hook, "reset", unexpected)
        env.reset([3, 4])
        assert env.stage[3:5].tolist() == [1, 1]
        assert torch.equal(env.goals[3], env.goals[0]) or torch.equal(env.goals[3], env.goals[1])


def test_failure_overrides_success_and_auto_resets_only_failed_world():
    cfg = config()
    cfg["task"]["stages"][0]["hold_steps"] = 1
    with TaskEnv(cfg) as env:
        complete_current(env, [0])
        env.backend.state_tensors["base_pos"][0, 2] = 0.1
        _, _, done, info = env.step(actions(env))
        assert done[0] and not done[1:].any()
        assert info["failed"][0] and not info["stage_changed"][0]
        assert env.curriculum.sizes[1] == 0
        assert env.stage[0] == 0
        assert env.state["base_pos"][0, 2] == pytest.approx(0.8)


def test_holds_apply_only_to_the_active_stage():
    cfg = config()
    cfg["task"]["stages"][0]["hold_steps"] = 2
    with TaskEnv(cfg) as env:
        complete_current(env, [0])
        env.step(actions(env))
        assert env.stage[0] == 0
        env.step(actions(env))
        assert env.stage[0] == 1
        assert env.success_streak[0] == 0


def test_final_success_is_episode_terminal():
    cfg = config()
    cfg["task"]["stages"] = [cfg["task"]["stages"][-1]]
    cfg["task"]["stages"][0]["hold_steps"] = 1
    with TaskEnv(cfg) as env:
        complete_current(env, [2])
        _, _, done, info = env.step(actions(env))
        assert done[2] and info["task_success"][2]
        assert info["terminated"][2] and not info["truncated"][2]
        assert env.episode_length_buf[2] == 0


def test_snapshot_restores_controller_inputs_goals_and_all_synthetic_state():
    with TaskEnv(config()) as env:
        ids = torch.tensor([0])
        env.step(torch.ones_like(actions(env))*0.1)
        captured = env.capture_snapshot(ids)
        env.step(torch.ones_like(actions(env))*0.2)
        env.restore_snapshot(ids, captured)
        again = env.capture_snapshot(ids)
        assert all(torch.equal(captured[k], again[k]) for k in captured)


def test_timeout_preserves_terminal_observation_for_value_bootstrap():
    cfg = config()
    cfg["env"]["max_episode_steps"] = 1
    with TaskEnv(cfg) as env:
        obs, _, done, info = env.step(torch.ones_like(actions(env))*0.1)
        assert done.all() and info["truncated"].all()
        assert env.episode_length_buf.sum() == 0
        assert not torch.equal(obs["policy"], info["terminal_observation"]["policy"])
        reward = torch.tensor([[1., 1.]])
        value = torch.zeros_like(reward)
        advantage, _ = compute_gae(reward, value, torch.full_like(reward, 2),
                                   torch.ones_like(reward, dtype=torch.bool),
                                   torch.tensor([[True, False]]), 0.9, 0.95)
        assert torch.allclose(advantage, torch.tensor([[1., 2.8]]))


def test_ring_buffer_is_bounded_and_unlocks_sequentially():
    cfg = {"capacity_per_stage": 3, "min_snapshots": 2, "latest_stage_probability": 1}
    curriculum = ResetCurriculum(3, cfg, "cpu")
    curriculum.record(2, {"q": torch.arange(5).reshape(5, 1)})
    assert curriculum.max_unlocked_stage == 0
    curriculum.record(1, {"q": torch.tensor([[1], [2]])})
    curriculum.record(1, {"q": torch.tensor([[3], [4]])})
    assert curriculum.max_unlocked_stage == 2
    assert curriculum.sizes[1:] == [3, 3]
    assert set(curriculum.banks[1]["q"].flatten().tolist()) == {2, 3, 4}
    state = curriculum.state_dict()
    other = ResetCurriculum(3, cfg, "cpu")
    other.load_state_dict(state)
    assert other.max_unlocked_stage == 2
    assert other.sample_stages(10).eq(2).all()


def test_ppo_checkpoint_evaluation_resume_and_dagger_update(tmp_path):
    cfg = config()
    cfg["policy"]["iterations"] = 1
    with TaskEnv(cfg) as env:
        ppo = PPO(env, cfg, tmp_path)
        old_weights = {k:v.clone() for k,v in ppo.model.state_dict().items()}
        path = ppo.train()
        assert path.is_file()
        assert any(not torch.equal(v, ppo.model.state_dict()[k]) for k,v in old_weights.items())
        expected = ppo.action()
        clone = PPO(env, cfg, tmp_path)
        clone.load(path)
        assert torch.allclose(expected, clone.action())
        cfg_dagger = deepcopy(cfg)
        cfg_dagger["policy"]["name"] = "dagger"
        cfg_dagger["policy"]["dagger"]["teacher_checkpoint"] = str(path)
        dagger_dir = tmp_path/"dagger"
        dagger_dir.mkdir()
        with TaskEnv(cfg_dagger) as student_env:
            dagger = DAgger(student_env, cfg_dagger, dagger_dir)
            checkpoint = dagger.train()
            assert checkpoint.is_file()
            assert dagger.size == cfg["env"]["num_envs"]*cfg["policy"]["rollout_steps"]
            restored = DAgger(student_env, cfg_dagger, dagger_dir)
            restored.load(checkpoint, training=True)
            assert restored.size == dagger.size
            assert torch.allclose(restored.action(), dagger.action())


def test_camera_matrix_and_invalid_camera():
    matrix = camera_matrix([2, -2, 1], [0, 0, 0], [0,0,1])
    assert np.allclose(matrix.T@matrix, np.eye(3), atol=1e-6)
    with pytest.raises(ValueError):
        camera_matrix([0,0,0], [0,0,0], [0,0,1])


def test_snapshot_storage_ignores_the_global_torch_default_device():
    incoming = {"q": torch.ones(2, 3, device="cpu")}
    previous = torch.get_default_device()
    try:
        # Genesis sets the default device to CUDA; meta reproduces accidental
        # allocations without requiring a GPU for this regression test.
        torch.set_default_device("meta")
        bank = ResetCurriculum(2, {"capacity_per_stage": 4, "min_snapshots": 2,
                                   "latest_stage_probability": 1}, "cpu")
        bank.record(1, incoming)
        result = bank.sample(1, 2)
        assert result["q"].device.type == "cpu"
        assert torch.equal(result["q"], incoming["q"])
    finally:
        torch.set_default_device(previous)


def test_observation_fields_and_joint_action_space_are_configurable():
    cfg = config()
    cfg["env"]["action_mode"] = "joint_positions"
    cfg["env"]["observations"]["policy"] = ["q", "stage"]
    with TaskEnv(cfg) as env:
        assert env.num_actions == 43
        assert env.get_observations()["policy"].shape == (8, 46)
        assert env.action_space["shape"] == (43,)
        with pytest.raises(ValueError, match="shape"):
            env.step(torch.zeros(8, 34))


def test_cli_train_eval_and_resume_from_another_working_directory(tmp_path):
    output = tmp_path/"runs"
    base = [sys.executable, str(ROOT/"scripts/train_pipeline.py"), "chairman/legacy/train_smoke", f"output_dir={output}"]
    result = subprocess.run([*base, "policy.iterations=1"], cwd=tmp_path,
                            check=True, capture_output=True, text=True)
    assert "Backend=tensor" in result.stdout
    checkpoint = next(output.glob("*/checkpoint_000001.pt"))
    subprocess.run([*base, "mode=eval", f"checkpoint={checkpoint}", "eval_steps=3"],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    metrics = json.loads(next(output.glob("*/evaluation.json")).read_text())
    assert np.isfinite(metrics["reward_mean"])
    subprocess.run([*base, f"checkpoint={checkpoint}", "policy.iterations=1"],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    assert len(list(output.glob("*/checkpoint_000002.pt"))) == 1


def test_stage_success_at_episode_deadline_still_populates_the_next_bank():
    cfg = config()
    cfg["env"]["max_episode_steps"] = 1
    cfg["task"]["stages"][0]["hold_steps"] = 1
    with TaskEnv(cfg) as env:
        complete_current(env, [0])
        _, _, done, info = env.step(actions(env))
        assert done[0] and info["truncated"][0]
        assert info["stage_changed"][0] and info["stage_after"][0] == 1
        assert env.curriculum.sizes[1] == 1

