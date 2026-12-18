"""Chairman stages ported from the supplied MetaSim checkers.

Return (success, term), where term means FAILURE, never stage completion.
SceneState is read-only. StageChecker supplies a persistent CheckerContext for
consecutive holds; standalone calls may pass context=... explicitly.
All geometry uses local parallel-world coordinates and WXYZ quaternions.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F

from core import SceneState, Scenario
from utils.checker_state import CheckerContext

# Executable values from the original checker/helpers (not stale comments).
DEFAULT_STAGE_TIME_LIMITS = (16.,8.,6.,16.,4.,4.)
TIMEOUT_STRICT = True  # legacy stage_steps > limit, not >= limit
VELOCITY_THRESHOLD = .2
HEIGHT_THRESHOLD = .4
FACING_CHAIR_THRESHOLD = .90
HAND_VELOCITY_THRESHOLD = .30
DISTANCE_TO_CHAIR_HANDLE_THRESHOLD = .05
ORIENTATION_DISTANCE_HANDLE_THRESHOLD = .03
GRASP_DRIFT_THRESHOLD = .2
STAGE2_FINGER_JOINT_TOLERANCE = .10
CHAIR_FINAL_DISTANCE = .65
CHAIR_FINAL_TOLERANCE = .15
POS_THRESHOLD = .4
CHAIR_PULL_DISTANCE_THRESHOLD = 1.
ARM_RESTING_THRESHOLD = .35
FINGER_OPEN_THRESHOLD = .15
INITIAL_CHAIR_POSITION = (.75,0.,.1)
TARGET_CHAIR_POSITION = (-.25,0.,.1)
STAGE2_FINGER_JOINT_TARGETS = {
    "left_hand_thumb_0_joint": 0., "left_hand_thumb_1_joint": .14,
    "left_hand_thumb_2_joint": 0., "left_hand_index_0_joint": -1.16,
    "left_hand_index_1_joint": 0., "left_hand_middle_0_joint": -1.16,
    "left_hand_middle_1_joint": 0.,
    "right_hand_thumb_0_joint": 0., "right_hand_thumb_1_joint": -.14,
    "right_hand_thumb_2_joint": 0., "right_hand_index_0_joint": 1.16,
    "right_hand_index_1_joint": 0., "right_hand_middle_0_joint": 1.16,
    "right_hand_middle_1_joint": 0.,
}
ARM_RESTING_JOINTS = tuple(f"{side}_{joint}_joint" for side in ("left","right")
                          for joint in ("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow"))
STAGE0_ARM_POSE = {
    side: {f"{side}_{joint}_joint": target for joint, target in (
        ("shoulder_pitch", .28), ("shoulder_roll", roll), ("shoulder_yaw", 0.),
        ("elbow", .77), ("wrist_roll", 0.), ("wrist_pitch", 0.), ("wrist_yaw", 0.))}
    for side, roll in (("left", .35), ("right", -.35))
}
STAGE0_ARM_TOLERANCE = .45
STAGE0_ARM_ENVELOPE = 1.20


def stage0_arm_errors(state, idx, context):
    joints = state.robot.joints
    errors = []
    for targets in STAGE0_ARM_POSE.values():
        ids = context.indices(joints.names, targets)
        q = joints.position[idx].index_select(-1, ids)
        errors.append((q - q.new_tensor(tuple(targets.values()))).abs().amax(-1))
    return torch.stack(errors, dim=-1)


def create_checker_context(scenario, device, control_dt=.02):
    return CheckerContext(scenario.num_envs,device,control_dt)


@lru_cache(maxsize=64)
def _link(names, name):
    try:
        return names.index(name)
    except ValueError:
        raise ValueError(f"Chairman checker requires missing link {name!r}") from None


def _position(links,name,idx):
    return links.position[idx,_link(links.names,name)]


def _quaternion(links,name,idx):
    return links.quaternion[idx,_link(links.names,name)]


def _velocity(links,name,idx):
    return links.linear_velocity[idx,_link(links.names,name)]


def _zeros(state):
    return torch.zeros(state.num_envs,dtype=torch.bool,device=state.robot.position.device)


def check_termination(state: SceneState):
    links = state.robot.links
    height = (links.position[:,_link(links.names,"left_shoulder_roll_link"),2]
              +links.position[:,_link(links.names,"right_shoulder_roll_link"),2])/2
    return height < HEIGHT_THRESHOLD


def _start(state,sid,context):
    success,term = _zeros(state),_zeros(state)
    idx = (state.stage == sid).nonzero().flatten()
    if context is None:
        context = CheckerContext(state.num_envs,state.robot.position.device)
    context.prepare(state)
    return success,term,idx,context


def _common(state,scenario,sid,idx,context):
    if scenario is not None and sid >= scenario.num_stages:
        raise ValueError("Stage is not configured in scenario.stage_time_limits")
    fall = context.failure("fall",idx,check_termination(state)[idx])
    limit = DEFAULT_STAGE_TIME_LIMITS[sid] if scenario is None else scenario.stage_time_limits[sid]
    timeout = context.failure("stage_timeout",idx,state.stage_elapsed[idx] > limit)
    return fall | timeout


def _chair_displaced(state,idx,context,*,target=False):
    pos = _position(state.assets["chair"].links,"base_link",idx)
    reference = context.tensor(TARGET_CHAIR_POSITION if target else INITIAL_CHAIR_POSITION,dtype=pos.dtype)
    return context.failure("chair_displacement",idx,torch.linalg.vector_norm(pos-reference,dim=-1) > POS_THRESHOLD)


def _complete(success,term,idx,passed,failed):
    success[idx] = passed & ~failed
    term[idx] = failed
    return success,term


def _normalize_xy(vector):
    return vector/vector.norm(dim=-1,keepdim=True).clamp_min(1.e-6)


def _chair_back(quaternion):
    w,x,y,z = quaternion.unbind(-1)
    return _normalize_xy(torch.stack((2*(x*y-w*z),1-2*(x*x+z*z)),dim=-1))


def _forward(quaternion):
    w,x,y,z = quaternion.unbind(-1)
    return _normalize_xy(torch.stack((1-2*(y*y+z*z),2*(x*y+w*z)),dim=-1))


def _hand_pose(state,idx,*,normalize=False):
    robot,chair = state.robot.links,state.assets["chair"].links
    distances,errors = [],[]
    for hand,target in (("endeffector","target_hand_right"),("left_endeffector","target_hand_left")):
        distances.append((_position(robot,hand,idx)-_position(chair,target,idx)).norm(dim=-1))
        actual,goal = _quaternion(robot,hand,idx),_quaternion(chair,target,idx)
        if normalize:
            actual,goal = F.normalize(actual,dim=-1),F.normalize(goal,dim=-1)
        errors.append(1-(actual*goal).sum(-1).abs())
    return torch.stack(distances,dim=-1),torch.stack(errors,dim=-1)


def stage2_grasp_pose_status(state,idx,context=None):
    if context is None:
        context = CheckerContext(state.num_envs,state.robot.position.device)
    distances,errors = _hand_pose(state,idx,normalize=True)
    joints = state.robot.joints
    ids = context.indices(joints.names,STAGE2_FINGER_JOINT_TARGETS)
    targets = context.tensor(STAGE2_FINGER_JOINT_TARGETS.values(),dtype=joints.position.dtype)
    finger_error = (joints.position[idx][:,ids]-targets).abs()
    return dict(hands_near=(distances <= DISTANCE_TO_CHAIR_HANDLE_THRESHOLD).all(-1),
                hands_in_recovery_envelope=(distances <= GRASP_DRIFT_THRESHOLD).all(-1),
                orientations_correct=(errors <= ORIENTATION_DISTANCE_HANDLE_THRESHOLD).all(-1),
                fingers_correct=(finger_error <= STAGE2_FINGER_JOINT_TOLERANCE).all(-1))


def check_stage0(state: SceneState, scenario: Scenario | None=None, *, context=None):
    success,term,idx,ctx = _start(state,0,context)
    if not idx.numel():
        return success,term
    failed = _common(state,scenario,0,idx,ctx) | _chair_displaced(state,idx,ctx)
    robot,chair = state.robot.links,state.assets["chair"].links
    pos = _position(robot,"pelvis",idx)
    chair_pos = _position(chair,"base_link",idx)
    target = chair_pos[:,:2]+CHAIR_FINAL_DISTANCE*_chair_back(_quaternion(chair,"base_link",idx))
    position_ok = (pos[:,:2]-target).norm(dim=-1) <= CHAIR_FINAL_TOLERANCE
    facing = (_forward(_quaternion(robot,"pelvis",idx))*_normalize_xy(chair_pos[:,:2]-pos[:,:2])).sum(-1)
    still = _velocity(robot,"pelvis",idx)[:,:2].norm(dim=-1) < VELOCITY_THRESHOLD
    arm_error = stage0_arm_errors(state, idx, ctx).amax(-1)
    unsafe = ctx.held("stage0_arm_envelope", idx, arm_error > STAGE0_ARM_ENVELOPE, seconds=.20)
    failed |= ctx.failure("stage0_arm_envelope_failure", idx, unsafe)
    pose_ok = arm_error <= STAGE0_ARM_TOLERANCE
    passed = ctx.held("stage0_success",idx,position_ok & still & pose_ok & (facing >= FACING_CHAIR_THRESHOLD),steps=10)
    return _complete(success,term,idx,passed,failed)


def check_stage1(state: SceneState, scenario: Scenario | None=None, *, context=None):
    success,term,idx,ctx = _start(state,1,context)
    if not idx.numel():
        return success,term
    failed = _common(state,scenario,1,idx,ctx) | _chair_displaced(state,idx,ctx)
    distances,errors = _hand_pose(state,idx)
    still = torch.stack([_velocity(state.robot.links,name,idx).norm(dim=-1) < HAND_VELOCITY_THRESHOLD
                         for name in ("endeffector","left_endeffector")],dim=-1).all(-1)
    condition = ((distances < DISTANCE_TO_CHAIR_HANDLE_THRESHOLD).all(-1)
                 & (errors < ORIENTATION_DISTANCE_HANDLE_THRESHOLD).all(-1) & still)
    passed = ctx.held("stage1_success",idx,condition,steps=3)
    return _complete(success,term,idx,passed,failed)


def check_stage2(state: SceneState, scenario: Scenario | None=None, *, context=None):
    success,term,idx,ctx = _start(state,2,context)
    if not idx.numel():
        return success,term
    failed = _common(state,scenario,2,idx,ctx) | _chair_displaced(state,idx,ctx)
    pose = stage2_grasp_pose_status(state,idx,ctx)
    passed = ctx.held("stage2_success",idx,pose["hands_near"] & pose["orientations_correct"] & pose["fingers_correct"],steps=4)
    drift = ctx.held("stage2_drift",idx,~pose["hands_in_recovery_envelope"],seconds=.15)
    failed |= ctx.failure("stage2_drift_failure",idx,drift)
    return _complete(success,term,idx,passed,failed)


def check_stage3(state: SceneState, scenario: Scenario | None=None, *, context=None):
    success,term,idx,ctx = _start(state,3,context)
    if not idx.numel():
        return success,term
    failed = _common(state,scenario,3,idx,ctx)
    pose = stage2_grasp_pose_status(state,idx,ctx)
    drift = ~pose["hands_in_recovery_envelope"]
    failed |= ctx.failure("stage3_drift_failure",idx,ctx.held("stage3_drift",idx,drift,seconds=.15))
    chair = state.assets["chair"].links
    chair_pos = _position(chair,"base_link",idx)
    moved = ((chair_pos-ctx.tensor(TARGET_CHAIR_POSITION,dtype=chair_pos.dtype)).norm(dim=-1) <= POS_THRESHOLD)
    standing = _velocity(state.robot.links,"pelvis",idx)[:,:2].norm(dim=-1) < VELOCITY_THRESHOLD
    chair_still = _velocity(chair,"base_link",idx).norm(dim=-1) < VELOCITY_THRESHOLD
    condition = (~failed & ~drift & pose["hands_near"] & pose["orientations_correct"]
                 & pose["fingers_correct"] & moved & standing & chair_still)
    passed = ctx.held("stage3_success",idx,condition,steps=10)
    return _complete(success,term,idx,passed,failed)


def _rest_conditions(state,sid,idx,ctx,scenario):
    failed = _common(state,scenario,sid,idx,ctx)
    chair = state.assets["chair"].links
    pos = _position(chair,"base_link",idx)
    displaced = _chair_displaced(state,idx,ctx,target=True)
    chair_moved = displaced | (_velocity(chair,"base_link",idx).norm(dim=-1) > VELOCITY_THRESHOLD)
    robot_moved = _velocity(state.robot.links,"pelvis",idx)[:,:2].norm(dim=-1) > VELOCITY_THRESHOLD
    motion = ctx.held(f"stage{sid}_motion",idx,chair_moved | robot_moved,seconds=.20)
    failed |= displaced | ctx.failure(f"stage{sid}_motion_failure",idx,motion)
    names = tuple(name for name in state.robot.joints.names if any(part in name for part in ("thumb","index","middle")))
    if not names:
        raise ValueError("Chairman checker requires finger joints")
    ids = ctx.indices(state.robot.joints.names,names)
    fingers_open = state.robot.joints.position[idx][:,ids].abs().amax(-1) < FINGER_OPEN_THRESHOLD
    return failed,chair_moved,robot_moved,fingers_open


def check_stage4(state: SceneState, scenario: Scenario | None=None, *, context=None):
    success,term,idx,ctx = _start(state,4,context)
    if not idx.numel():
        return success,term
    failed,chair_moved,robot_moved,fingers_open = _rest_conditions(state,4,idx,ctx,scenario)
    pose = stage2_grasp_pose_status(state,idx,ctx)
    drift = ctx.held("stage4_drift",idx,~pose["hands_in_recovery_envelope"],seconds=.15)
    failed |= ctx.failure("stage4_hand_drift_failure",idx,drift)
    condition = ~failed & ~chair_moved & ~robot_moved & pose["hands_near"] & pose["orientations_correct"] & fingers_open
    passed = ctx.held("stage4_success",idx,condition,seconds=.10)
    return _complete(success,term,idx,passed,failed)


def check_stage5(state: SceneState, scenario: Scenario | None=None, *, context=None):
    success,term,idx,ctx = _start(state,5,context)
    if not idx.numel():
        return success,term
    failed,chair_moved,robot_moved,fingers_open = _rest_conditions(state,5,idx,ctx,scenario)
    joints = state.robot.joints
    ids = ctx.indices(joints.names,ARM_RESTING_JOINTS)
    arms_down = joints.position[idx][:,ids].abs().amax(-1) < ARM_RESTING_THRESHOLD
    condition = ~failed & ~chair_moved & ~robot_moved & arms_down & fingers_open
    passed = ctx.held("stage5_success",idx,condition,seconds=.10)
    return _complete(success,term,idx,passed,failed)
