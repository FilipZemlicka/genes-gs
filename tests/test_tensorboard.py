from types import SimpleNamespace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from utils.tensorboard import TrainingTensorBoard


def test_rollout_metrics_follow_completed_stages_and_episode_origins(tmp_path):
    env = SimpleNamespace(
        scenario=SimpleNamespace(num_stages=2, snapshot_capacity_per_stage=4),
        device=torch.device("cpu"), num_envs=2, decimation=4, control_dt=.02,
        state=SimpleNamespace(stage=torch.tensor([0, 1]), robot=SimpleNamespace(position=torch.zeros(2, 3))),
        reward_manager=SimpleNamespace(terms={"grasp": SimpleNamespace(stages=(1,))},
                                       weights={"arm": {"grasp": 2.}}),
        curriculum=SimpleNamespace(snapshot_counts=(0, 2), recorded_counts=(0, 7),
                                   disk_saved_counts=(0, 3), disk_loaded_counts=(0, 1)),
        action_space=SimpleNamespace(low=torch.tensor([-1.]), high=torch.tensor([1.])),
        action_names=("elbow",),
    )
    with TrainingTensorBoard(tmp_path, env) as monitor:
        monitor.begin_iteration()
        env.last_step_info = dict(
            stage_before=torch.tensor([0, 1]), stage_after=torch.tensor([1, 1]),
            reset_stage=torch.tensor([-1, 1]), success=torch.tensor([True, False]),
            term=torch.tensor([False, True]), done=torch.tensor([False, True]),
            timed_out=torch.tensor([False, True]), truncated=torch.tensor([False, True]),
            terminated=torch.tensor([False, False]), task_success=torch.tensor([False, False]),
            failure_masks={}, reward_state=SimpleNamespace(stage_elapsed=torch.tensor([.02, .02])),
            actions=torch.tensor([[0.], [1.]]), previous_actions=torch.zeros(2, 1),
        )
        env.rewards = {"arm": torch.tensor([0., 4.])}
        env.reward_manager.last_components = {"grasp": torch.tensor([0., 2.])}
        monitor.observe_step()
        monitor.write(update=1, env_steps=2, policies={}, diagnostics={})

        monitor.begin_iteration()
        env.last_step_info.update(
            stage_before=torch.tensor([1, 1]), stage_after=torch.tensor([0, 0]),
            reset_stage=torch.tensor([0, 0]), success=torch.tensor([True, False]),
            term=torch.tensor([False, True]), done=torch.tensor([True, True]),
            timed_out=torch.tensor([False, False]), truncated=torch.tensor([False, False]),
            terminated=torch.tensor([True, True]), task_success=torch.tensor([True, False]),
            failure_masks={"fall": torch.tensor([False, True])},
        )
        env.rewards = {"arm": torch.tensor([2., 6.])}
        env.reward_manager.last_components = {"grasp": torch.tensor([1., 3.])}
        monitor.observe_step()
        monitor.write(update=2, env_steps=4, policies={}, diagnostics={})

    events = EventAccumulator(str(tmp_path)).Reload()

    def values(tag):
        return [(event.step, event.value) for event in events.Scalars(tag)]

    assert values("stages/stage_0/success_rate") == [(2, 1.)]
    assert values("stages/stage_1/success_rate") == [(2, 0.), (4, .5)]
    assert values("stages/stage_1/success_rate_cumulative")[-1][1] == pytest.approx(1 / 3)
    assert values("stages/stage_1/failure_reason/fall") == [(4, 1.)]
    assert values("stages/stage_1/resets_into_stage")[0] == (2, 1.)
    assert values("reward_terms/grasp/active_mean") == [(2, 2.), (4, 2.)]
    assert values("reward_terms/grasp/all_steps_mean") == [(2, 1.), (4, 2.)]
    assert values("reward_terms/grasp/stage_1_mean") == [(2, 2.), (4, 2.)]
    assert values("reward_contributions/arm/grasp") == [(2, 2.), (4, 4.)]
    assert values("episodes/from_stage_0/success_rate") == [(4, 1.)]
    assert values("episodes/from_stage_0/mean_length_steps") == [(4, 2.)]
    assert values("episodes/from_stage_1/success_rate") == [(2, 0.), (4, 0.)]
    assert values("episodes/all/success_rate") == [(2, 0.), (4, .5)]
    assert values("actions/elbow/near_limit_fraction") == [(2, .5), (4, .5)]
    assert values("curriculum/stage_1/bank_fill_fraction")[-1] == (4, .5)
    assert values("curriculum/stage_1/snapshots_saved_to_disk")[-1] == (4, 3.)
