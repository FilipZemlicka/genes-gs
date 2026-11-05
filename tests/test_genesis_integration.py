"""Opt-in tests using real Genesis, G1 assets and recurrent locomotion."""
import pytest
import torch
from copy import deepcopy
from env.task_env import TaskEnv
from utils.config import load_config


def test_physical_parallel_step_snapshot_and_optional_gs(request, tmp_path):
    if not request.config.getoption("--run-genesis"):
        pytest.skip("Use --run-genesis on a machine with CUDA")
    cfg = load_config("chairman/legacy/train_smoke", ["env.backend=genesis", "env.device=cuda", "env.num_envs=2"])
    cfg["task"]["stages"][0]["hold_steps"] = 1
    cfg["reset_curriculum"]["latest_stage_probability"] = 1.0
    with TaskEnv(cfg) as env:
        assert env.device.type == "cuda"
        action = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        for _ in range(3):
            obs, reward, _, _ = env.step(action)
            assert torch.isfinite(reward).all()
            assert torch.isfinite(obs["policy"]).all()
        source = torch.tensor([0], device=env.device)
        destination = torch.tensor([1], device=env.device)
        snapshot = env.capture_snapshot(source)
        env.restore_snapshot(destination, snapshot)
        restored = env.capture_snapshot(destination)
        for key, value in snapshot.items():
            assert torch.allclose(value, restored[key], atol=2e-5), key
        for sid in range(env.n_stages-1):
            env.stage[:] = sid
            env.success_streak[:] = 0
            env.step_in_stage[:] = 0
            spec = cfg["task"]["stages"][sid]
            spec["hold_steps"] = 1
            # A deliberately easy real-state criterion exercises the wiring;
            # it does not claim the policy has learned chair manipulation.
            if spec["metric"] == "base_xy":
                env.goals[:, sid] = env.state["base_pos"]
            else:
                env.goals[:, sid] = env.state["right_hand_pos"]
            env.previous_distance.copy_(env.reward_hook.distance(env))
            _, _, done, info = env.step(action)
            assert info["stage_changed"].all() and not done.any()
            assert env.curriculum.sizes[sid+1] == 2
        assert env.curriculum.max_unlocked_stage == 2
        env.reset()
        assert env.stage.eq(2).all()
        assert torch.isfinite(env.get_observations()["policy"]).all()
        from policy.ppo.ppo import PPO
        cfg["policy"].update(iterations=1, rollout_steps=2, epochs=1, minibatch_size=4)
        ppo = PPO(env, cfg, tmp_path)
        teacher_checkpoint = ppo.train()
        assert teacher_checkpoint.is_file()
        if request.config.getoption("--run-gs"):
            from bridge.pose_bridge import PoseBridge
            with_bridge = None
            try:
                with_bridge = PoseBridge(env.backend, cfg)
                image = with_bridge.render()
                assert image.shape == (2, cfg["rendering"]["height"], cfg["rendering"]["width"], 3)
                assert torch.isfinite(image).all() and image.max() > image.min()
                from policy.dagger.dagger import DAgger
                visual = deepcopy(cfg)
                visual["rendering"]["enabled"] = True
                visual["policy"]["name"] = "dagger"
                visual["policy"]["dagger"]["teacher_checkpoint"] = str(teacher_checkpoint)
                env.bridge = with_bridge
                student_dir = tmp_path/"visual_student"
                student_dir.mkdir()
                student = DAgger(env, visual, student_dir)
                assert student.train().is_file()
                assert student.size == 4
            finally:
                if with_bridge is not None:
                    with_bridge.close()
