"""Privileged observations for the shared Chairman teacher."""
from importlib import import_module

import torch

from env.chairman_env import ChairmanEnv
from env.chairman_env_sk import ChairmanEnvSK
from policy.layout import ACTION_GROUPS
from utils.walk import WalkingController


class SharedChairmanObservations(ChairmanEnv):
    def __init__(self, scenario, **options):
        self._chair_goal = import_module(f"task.{scenario.task_name}.checker").TARGET_CHAIR_POSITION
        super().__init__(scenario, **options)

    def _observation_values(self):
        values = super()._observation_values()
        robot = self.state.robot
        chair = self.state.assets[self.chair_name]
        pelvis = robot.links.names.index("pelvis")
        base = chair.links.names.index(self.chair_link)
        to_body = WalkingController.rotate_world_to_body

        def relative(position):
            return to_body(robot.quaternion, position - robot.position)

        hands, targets, alignment = [], [], []
        for hand, target in (("endeffector", "target_hand_right"), ("left_endeffector", "target_hand_left")):
            hand_id = robot.links.names.index(hand)
            target_id = chair.links.names.index(target)
            hands.append(relative(robot.links.position[:, hand_id]))
            targets.append(relative(chair.links.position[:, target_id]))
            dot = (robot.links.quaternion[:, hand_id] * chair.links.quaternion[:, target_id]).sum(-1)
            alignment.append(dot.abs().clamp_max(1))

        goal = robot.position.new_tensor(self._chair_goal)
        stage_limits = robot.position.new_tensor(self.scenario.stage_time_limits)
        values.update(
            pelvis_position=robot.links.position[:, pelvis],
            chair_root_position=relative(chair.position),
            chair_velocity=torch.cat((to_body(robot.quaternion, chair.links.linear_velocity[:, base]),
                                      to_body(robot.quaternion, chair.links.angular_velocity[:, base])), dim=-1),
            hand_positions=torch.cat(hands, dim=-1),
            hand_targets=torch.cat(targets, dim=-1),
            hand_alignment=torch.stack(alignment, dim=-1),
            chair_goal=to_body(robot.quaternion, goal - chair.links.position[:, base]),
            stage_progress=(self.state.stage_elapsed.to(robot.position.dtype)
                            / stage_limits[self.state.stage]).clamp(0, 1)[:, None],
        )
        return values


class ChairmanEnvShare(ChairmanEnvSK):
    """Reuse the Chairman physics and action adapter with one common observation."""
    core_type = SharedChairmanObservations

    def __init__(self, scenario, policy_config, **options):
        adapter_config = {**policy_config, "policies": {
            name: {"observations": policy_config["observations"]} for name in ACTION_GROUPS}}
        super().__init__(scenario, adapter_config, **options)

    def split_observations(self, flat):
        return dict.fromkeys(self.possible_agents, flat)

    def split_states(self, flat):
        return self.split_observations(flat)
