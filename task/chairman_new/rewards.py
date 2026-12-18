"""Progress scores and step differences for the six Chairman phases."""
from dataclasses import replace

import torch

from policy.layout import ACTION_GROUPS
from utils.rewards import RewardTerm, StatefulRewardTerm
from .checker import (
    ARM_RESTING_JOINTS, ARM_RESTING_THRESHOLD, CHAIR_FINAL_DISTANCE, CHAIR_FINAL_TOLERANCE,
    DISTANCE_TO_CHAIR_HANDLE_THRESHOLD, FACING_CHAIR_THRESHOLD, FINGER_OPEN_THRESHOLD,
    HAND_VELOCITY_THRESHOLD, ORIENTATION_DISTANCE_HANDLE_THRESHOLD, POS_THRESHOLD,
    STAGE0_ARM_TOLERANCE, STAGE2_FINGER_JOINT_TARGETS, STAGE2_FINGER_JOINT_TOLERANCE,
    TARGET_CHAIR_POSITION, VELOCITY_THRESHOLD, _chair_back, _forward, _hand_pose,
    _normalize_xy, stage0_arm_errors,
)


NUM_PHASES = 6


def _quality(error, tolerance, scale):
    return (1 + (error - tolerance).clamp_min(0) / scale).reciprocal()


def _phase_scores(ctx):
    """Return one task score and six head scores for each world's current phase."""
    state = ctx.state
    robot, chair = state.robot.links, state.assets["chair"].links
    pelvis = robot.names.index("pelvis")
    chair_id = chair.names.index("base_link")
    pelvis_xy = robot.position[:, pelvis, :2]
    chair_pos = chair.position[:, chair_id]
    approach_target = chair_pos[:, :2] + CHAIR_FINAL_DISTANCE * _chair_back(chair.quaternion[:, chair_id])
    approach = _quality((pelvis_xy - approach_target).norm(dim=-1), CHAIR_FINAL_TOLERANCE, 1.)
    facing = (_forward(robot.quaternion[:, pelvis]) * _normalize_xy(chair_pos[:, :2] - pelvis_xy)).sum(-1)
    facing = _quality(1 - facing, 1 - FACING_CHAIR_THRESHOLD, .5)
    robot_still = _quality(robot.linear_velocity[:, pelvis, :2].norm(dim=-1), VELOCITY_THRESHOLD, .3)
    chair_still = _quality(chair.linear_velocity[:, chair_id].norm(dim=-1), VELOCITY_THRESHOLD, .3)
    approach_walk = approach * facing * torch.lerp(torch.ones_like(approach), robot_still, approach.square())
    chair_goal = _quality((chair_pos - ctx.tensor(TARGET_CHAIR_POSITION)).norm(dim=-1), POS_THRESHOLD, .5)
    stop = torch.minimum(robot_still, chair_still)
    pull_walk = chair_goal * torch.lerp(torch.ones_like(chair_goal), stop, chair_goal.pow(4))
    rest_walk = chair_goal * stop

    distances, errors = _hand_pose(state, slice(None), normalize=True)
    hand_pose = (_quality(distances, DISTANCE_TO_CHAIR_HANDLE_THRESHOLD, .20)
                 * _quality(errors, ORIENTATION_DISTANCE_HANDLE_THRESHOLD, .10))
    hand_ids = ctx.indices(robot.names, ("endeffector", "left_endeffector"))
    hand_speed = robot.linear_velocity.index_select(1, hand_ids).norm(dim=-1)
    approach_hands = hand_pose * _quality(hand_speed, HAND_VELOCITY_THRESHOLD, .30)

    joints = state.robot.joints
    arm_ready = _quality(stage0_arm_errors(state, slice(None), ctx), STAGE0_ARM_TOLERANCE, .45).flip(-1)
    grasp, opened, arms_down = [], [], []
    for side in ("right", "left"):
        fingers = {name: target for name, target in STAGE2_FINGER_JOINT_TARGETS.items()
                   if name.startswith(side + "_")}
        angles = joints.position.index_select(1, ctx.indices(joints.names, fingers))
        error = (angles - ctx.tensor(fingers.values())).abs().amax(-1)
        grasp.append(_quality(error, STAGE2_FINGER_JOINT_TOLERANCE, .35))
        opened.append(_quality(angles.abs().amax(-1), FINGER_OPEN_THRESHOLD, .35))
        resting = tuple(name for name in ARM_RESTING_JOINTS if name.startswith(side + "_"))
        angle = joints.position.index_select(1, ctx.indices(joints.names, resting)).abs().amax(-1)
        arms_down.append(_quality(angle, ARM_RESTING_THRESHOLD, .5))
    grasp, opened, arms_down = (torch.stack(part, dim=-1) for part in (grasp, opened, arms_down))

    # Train stability throughout the task without requiring the same arm pose in each phase.
    torso = robot.names.index("torso_link")
    tilt = (2 * robot.quaternion[:, torso, 1:3].square().sum(-1)).clamp(0, 2)
    waist = _quality(tilt, .04, .2)

    task_scores = torch.stack((
        approach_walk * arm_ready.amin(-1),
        approach_hands.amin(-1),
        hand_pose.amin(-1) * grasp.amin(-1),
        pull_walk * hand_pose.amin(-1) * grasp.amin(-1),
        rest_walk * hand_pose.amin(-1) * opened.amin(-1),
        rest_walk * arms_down.amin(-1) * opened.amin(-1),
    ), dim=1)

    index = state.stage[:, None]
    def select(*phases):
        return torch.stack(phases, dim=1).gather(1, index).squeeze(1)

    heads = {"waist": waist,
             "walking": select(approach_walk, robot_still, robot_still, pull_walk, rest_walk, rest_walk)}
    for column, side in enumerate(("right", "left")):
        grip = hand_pose[:, column]
        heads[f"{side}_arm"] = select(arm_ready[:, column], approach_hands[:, column],
                                      grip, grip, grip, arms_down[:, column])
        close, open_ = grasp[:, column], opened[:, column]
        heads[f"{side}_fingers"] = select(open_, open_, close, close, open_, open_)
    return task_scores.gather(1, index).squeeze(1), heads


def _scores_for_step(ctx):
    if "chairman_new_scores" not in ctx.cache:
        current = _phase_scores(ctx)
        # Both endpoints describe the current stage, before any transition or reset.
        previous = _phase_scores(replace(ctx, state=ctx.previous_state)) if ctx.previous_state is not None else current
        ctx.cache["chairman_new_scores"] = previous, current
    return ctx.cache["chairman_new_scores"]


class TaskProgressDelta(StatefulRewardTerm):
    """A phase contributes one sixth of the total task score."""
    def __init__(self):
        super().__init__(weights=dict.fromkeys(ACTION_GROUPS, 1.))
        self.last_score = None

    def __call__(self, ctx):
        ctx = self.context(ctx)
        (previous, _), (current, _) = _scores_for_step(ctx)
        # An entry pose may already satisfy many conditions, especially after
        # a curriculum reset. Credit starts from that pose, not from zero quality.
        baseline = ctx.reference("entry", current, previous)
        available_progress = (1 - baseline).clamp_min(1e-6)
        before = ((previous - baseline) / available_progress).clamp(0, 1)
        after = ((current - baseline) / available_progress).clamp(0, 1)
        completed = torch.where(ctx.checks["success"], 1., after)
        self.last_score = (ctx.state.stage + completed) / NUM_PHASES
        return (after - before) / NUM_PHASES


class HeadQualityDelta(RewardTerm):
    """Signed change in the quality controlled by a particular action group."""
    def __init__(self, *, head="walking"):
        super().__init__()
        if head not in ACTION_GROUPS:
            raise ValueError(f"Unknown Chairman head {head!r}")
        self.head = head

    def __call__(self, ctx):
        (_, previous), (_, current) = _scores_for_step(ctx)
        return (current[self.head] - previous[self.head]) / NUM_PHASES
