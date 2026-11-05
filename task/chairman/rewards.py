"""Chairman staged reward formulas, names, stages and per-policy weights.

Names match the original reward_functions list. Weights follow the old
chairman_separate/train_ppo.yaml (direction -> walking). No MetaSim runtime is
needed. History, masks, caches and URDF mass geometry live in utils.
"""
import math
from functools import lru_cache
import torch
import torch.nn.functional as F

from utils.rewards import RewardContext, reward_term
from utils.kinematics import upper_body_center_of_mass
from utils.config import ROOT
from data.robot.g1.spec import UPPER_JOINT_NAMES, LEG_JOINT_NAMES
from .checker import STAGE2_FINGER_JOINT_TARGETS, INITIAL_CHAIR_POSITION, TARGET_CHAIR_POSITION, CHAIR_FINAL_DISTANCE, _chair_back, _forward

_ARM_TARGETS = {
    side: {f'{side}_{joint}_joint': value for joint,value in (
        ('shoulder_pitch',.28),('shoulder_roll',.35 if side=='left' else -.35),
        ('shoulder_yaw',0.),('elbow',.77),('wrist_roll',0.),('wrist_pitch',0.),('wrist_yaw',0.))}
    for side in ('left','right')
}
_FINGER_TARGETS = {
    side: {f'{side}_hand_{joint}_joint': value*(1 if side=='left' else -1) for joint,value in (
        ('thumb_0',.396),('thumb_1',.700),('thumb_2',1.),('middle_0',-1.5),
        ('middle_1',-1.7),('index_0',-1.5),('index_1',-1.7))}
    for side in ('left','right')
}


@lru_cache(maxsize=64)
def _link(names,name):
    return names.index(name)


def _p(ctx,name,*,chair=False,state=None):
    state = ctx.state if state is None else state
    links = state.assets['chair'].links if chair else state.robot.links
    return links.position[:,_link(links.names,name)]


def _q(ctx,name,*,chair=False):
    links = ctx.state.assets['chair'].links if chair else ctx.state.robot.links
    return links.quaternion[:,_link(links.names,name)]


def _v(ctx,name,*,chair=False,angular=False):
    links = ctx.state.assets['chair'].links if chair else ctx.state.robot.links
    values = links.angular_velocity if angular else links.linear_velocity
    return values[:,_link(links.names,name)]


def _joints(ctx,names,*,velocity=False,state=None):
    state = ctx.state if state is None else state
    joints = state.robot.joints
    ids = ctx.indices(joints.names,names)
    return (joints.velocity if velocity else joints.position).index_select(1,ids)


def _hand_names(side):
    return ('left_endeffector' if side=='left' else 'endeffector','target_hand_'+side)


def _distance(ctx,side):
    hand,target = _hand_names(side)
    return (_p(ctx,hand)-_p(ctx,target,chair=True)).norm(dim=-1)


def _orientation_error(ctx,side):
    hand,target = _hand_names(side)
    actual,desired = F.normalize(_q(ctx,hand),dim=-1),F.normalize(_q(ctx,target,chair=True),dim=-1)
    return 1-(actual*desired).sum(-1).abs()


def _smooth(x):
    x = x.clamp(0,1)
    return x*x*(3-2*x)


def _positive(**values):
    for name,value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')


def _com_error(ctx):
    if 'com_error' not in ctx.cache:
        path = ctx.checks.get('robot_urdf',ROOT/'data/robot/g1/urdf/g1_mygym.urdf')
        com = upper_body_center_of_mass(ctx.state.robot,path,ctx.checks.get('robot_scale',1.))
        ctx.cache['com_error'] = com[:,:2]-_p(ctx,'pelvis')[:,:2]
    return ctx.cache['com_error']


@reward_term(name='TerminationCfg',weights={'waist':-10.})
def termination_penalty(ctx: RewardContext):
    if 'term' in ctx.checks:
        return ctx.checks['term'].to(ctx.state.robot.joints.position.dtype)
    neck = (_p(ctx,'left_shoulder_roll_link')[:,2]+_p(ctx,'right_shoulder_roll_link')[:,2])/2
    return (neck < .4).to(ctx.state.robot.joints.position.dtype)


@reward_term(name='WaistStageProgressReward')
def waist_stage_progress(ctx):
    return ctx.zeros()


@reward_term(name='ArmStageProgressReward',weights={'right_arm':1.,'left_arm':1.})
def arm_stage_progress(ctx):
    return ctx.tensor((0,1,1,1,1,2))[ctx.state.stage.clamp(0,5)]


@reward_term(name='FingerStageProgressReward',weights={'right_fingers':.5,'left_fingers':.5})
def finger_stage_progress(ctx):
    return ctx.tensor((0,0,1,1,2,2))[ctx.state.stage.clamp(0,5)]


@reward_term(name='DirectionStageProgressReward',weights={'walking':1.})
def direction_stage_progress(ctx):
    return ctx.tensor((0,0,0,1,2,2))[ctx.state.stage.clamp(0,5)]


@reward_term(name='CenteredUpperBodyCOMReward',weights={'waist':1.})
def waist_posture(ctx,sigma=.05):
    _positive(sigma=sigma)
    reward = torch.exp(-.5*_com_error(ctx).square().sum(-1)/(sigma*sigma))
    return torch.nan_to_num(reward,nan=0.,posinf=0.,neginf=0.)


def _facing(ctx,link,angle,*,squared=False):
    delta = _p(ctx,'base_link',chair=True)[:,:2]-_p(ctx,link)[:,:2]
    distance = delta.norm(dim=-1)
    direction = delta/distance.clamp_min(1.e-6)[:,None]
    forward = _forward(_q(ctx,link))
    dot = (forward*direction).sum(-1)
    cross = forward[:,0]*direction[:,1]-forward[:,1]*direction[:,0]
    error = torch.atan2(cross.abs(),dot)/math.radians(angle)
    reward = 2*torch.exp(-math.log(2)*(error.square() if squared else error))-1
    valid = distance>1.e-6
    if not squared:
        valid &= forward.norm(dim=-1)>1.e-6
    reward = torch.where(valid,reward,torch.zeros_like(reward) if squared else -torch.ones_like(reward))
    return torch.nan_to_num(reward,nan=-1.,posinf=1.,neginf=-1.)


@reward_term(name='FaceChairAllStagesReward',weights={'waist':.3})
def face_chair(ctx,zero_reward_angle_degrees=20.):
    return _facing(ctx,'torso_link',zero_reward_angle_degrees)


@reward_term(name='PelvisFacingChairReward',weights={'walking':.15})
def pelvis_facing_chair(ctx,zero_reward_angle_degrees=30.):
    return _facing(ctx,'pelvis',zero_reward_angle_degrees,squared=True)


def _speed_penalty(ctx,names,speed_limit,full_penalty_speed):
    if not math.isfinite(speed_limit) or speed_limit < 0 or not math.isfinite(full_penalty_speed) or full_penalty_speed <= speed_limit:
        raise ValueError('full_penalty_speed must exceed a nonnegative speed_limit')
    speed = _joints(ctx,names,velocity=True).abs().amax(-1)
    return ((speed-speed_limit)/(full_penalty_speed-speed_limit)).clamp(0,1)


@reward_term(name='WaistVelocityPenalty',weights={'waist':-.2})
def waist_velocity(ctx,speed_limit=.8,full_penalty_speed=2.):
    return _speed_penalty(ctx,[n for n in ctx.state.robot.joints.names if n.startswith('waist_')],speed_limit,full_penalty_speed)


@reward_term(name='ApproachAndStandReward',stages=(0,1,2),weights={'walking':2.})
def approach_chair(ctx,target_speed=.5,slowdown_distance=.10,velocity_sigma=.25,progress_weight=.5):
    _positive(slowdown_distance=slowdown_distance,velocity_sigma=velocity_sigma)
    if not math.isfinite(target_speed) or target_speed < 0 or not math.isfinite(progress_weight) or not 0 <= progress_weight <= 1:
        raise ValueError('target_speed must be nonnegative and progress_weight must lie in [0, 1]')
    target = _p(ctx,'base_link',chair=True)[:,:2]+CHAIR_FINAL_DISTANCE*_chair_back(_q(ctx,'base_link',chair=True))
    delta = target-_p(ctx,'pelvis')[:,:2]
    distance = delta.norm(dim=-1)
    direction = delta/distance[:,None].clamp_min(1.e-6)
    fraction = (distance/slowdown_distance).clamp(0,1)
    velocity = _v(ctx,'pelvis')[:,:2]
    tracking = torch.exp(-.5*((velocity-direction*(target_speed*fraction)[:,None]).norm(dim=-1)/velocity_sigma).square())
    signed = ((velocity*direction).sum(-1)/target_speed).clamp(-1,1) if target_speed>0 else torch.zeros_like(distance)
    mix = progress_weight*fraction
    return torch.nan_to_num((1-mix)*tracking+mix*signed,nan=-1.,posinf=1.,neginf=-1.)


@reward_term(name='Stage3ReverseVelocityReward',stages=(3,),weights={'walking':2.})
def reverse_velocity(ctx,target_speed=.35,slowdown_distance=.20,velocity_sigma=.12):
    delta = ctx.tensor(TARGET_CHAIR_POSITION[:2])-_p(ctx,'base_link',chair=True)[:,:2]
    distance = delta.norm(dim=-1)
    direction = delta/distance[:,None].clamp_min(1.e-6)
    reference = direction*(target_speed*(distance/slowdown_distance).clamp(0,1))[:,None]
    return torch.exp(-.5*((_v(ctx,'pelvis')[:,:2]-reference).norm(dim=-1)/velocity_sigma).square())


@reward_term(name='StayNearAnchorReward',stages=(1,2,4),weights={'walking':.15})
def stay_near_anchor(ctx,max_xy_drift=.12):
    current = _p(ctx,'pelvis')[:,:2]
    baseline = _p(ctx,'pelvis',state=ctx.previous_state)[:,:2] if ctx.previous_state is not None else current
    anchor = ctx.reference('anchor',current,baseline)
    return (1-(current-anchor).norm(dim=-1)/max_xy_drift).clamp(0,1)


@reward_term(name='Stage2HandRetentionReward',stages=(2,3,4))
def hand_retention(ctx,distance_scale=.05):
    _positive(distance_scale=distance_scale)
    distance = torch.maximum(_distance(ctx,'left'),_distance(ctx,'right'))
    return torch.exp(-(distance/distance_scale).square())


@reward_term(name='Stage1HandOrientationReward',stages=(1,))
def bilateral_hand_orientation(ctx,error_scale=.05):
    _positive(error_scale=error_scale)
    return torch.exp(-torch.maximum(_orientation_error(ctx,'left'),_orientation_error(ctx,'right'))/error_scale)


@reward_term(name='Stage3HandDriftPenalty',stages=(3,))
def bilateral_hand_drift(ctx,safe_distance=.04,failure_distance=.10):
    distance = torch.maximum(_distance(ctx,'left'),_distance(ctx,'right'))
    return _smooth((distance-safe_distance)/(failure_distance-safe_distance))


@reward_term(name='PullChairReward',stages=(3,),weights={'right_arm':.25,'left_arm':.25,'walking':1.25})
def pull_chair(ctx,target_pull_speed=.35,vel_sigma=.12,brake_fraction=.20,progress_step_scale=.004,path_tolerance=.30,lateral_speed_scale=.15):
    pos,vel = _p(ctx,'base_link',chair=True),_v(ctx,'base_link',chair=True)
    target = ctx.tensor(TARGET_CHAIR_POSITION)
    progress = ((INITIAL_CHAIR_POSITION[0]-pos[:,0])/1.).clamp(0,1)
    signed = ((progress-ctx.previous('progress',progress))/progress_step_scale).clamp(-1,1)
    desired = target_pull_speed*_smooth((1-progress)/brake_fraction)
    pull_speed = -vel[:,0]
    tracking = torch.exp(-(pull_speed-desired).square()/(2*vel_sigma**2))
    continuity = _smooth(pull_speed.clamp_min(0)/desired.clamp_min(.05))
    path = (1-(pos[:,1:]-target[1:]).norm(dim=-1)/path_tolerance).clamp(0,1)
    lateral = (vel[:,1:].norm(dim=-1)/lateral_speed_scale).clamp(0,1)
    moving = (.65*signed+.20*tracking+.15*continuity)*(.50+.50*path)-.20*(1-path)-.15*lateral
    chair_stop = (1-vel.norm(dim=-1)/.20).clamp(0,1)
    robot_stop = (1-_v(ctx,'pelvis')[:,:2].norm(dim=-1)/.20).clamp(0,1)
    quality = (1-(pos-target).norm(dim=-1)/path_tolerance).clamp(0,1)
    stopping = 2*quality*(.60*chair_stop+.40*robot_stop)-1
    return torch.where(progress>=1,stopping,moving).clamp(-1,1)


@reward_term(name='PulledChairStillnessReward',stages=(4,5),weights={
    'waist':-.1,'right_arm':-.1,'left_arm':-.1,'right_fingers':-.1,'left_fingers':-.1,'walking':-.1})
def pulled_chair_stillness(ctx):
    position = ((_p(ctx,'base_link',chair=True)-ctx.tensor(TARGET_CHAIR_POSITION)).norm(dim=-1)/.40).clamp(0,1)
    chair_motion = (_v(ctx,'base_link',chair=True).norm(dim=-1)/.20).clamp(0,1)
    robot_motion = (_v(ctx,'pelvis')[:,:2].norm(dim=-1)/.20).clamp(0,1)
    return torch.maximum(position,torch.maximum(chair_motion,robot_motion))


def _release(ctx,sides,open_threshold=.15,goal_shaping_angle=.30,progress_scale=.04,velocity_scale=1.5):
    targets = {k:v for side in sides for k,v in _FINGER_TARGETS[side].items()}
    q = _joints(ctx,targets)
    scale = ctx.tensor([abs(v) for v in targets.values()])
    openness = (1-q.abs()/scale).clamp(0,1)
    delta = ((openness-ctx.previous('openness',openness))/progress_scale).clamp(-1,1)
    progress = .60*delta.mean(-1)+.40*delta.topk(k=min(4,len(targets)),dim=-1,largest=False).values.mean(-1)
    velocity = _joints(ctx,targets,velocity=True)
    motion = ((-q.sign()*velocity/velocity_scale).clamp(-1,1)*(1-openness)).mean(-1)
    goal = _smooth((goal_shaping_angle-q.abs().amax(-1))/(goal_shaping_angle-open_threshold))
    return (.55*progress+.25*motion+.20*goal).clamp(-1,1)


@reward_term(name='ReleaseFingersReward',stages=(4,))
def release_fingers(ctx,**params):
    return _release(ctx,('left','right'),**params)


def _arm_pose(ctx,side,sigma=.18):
    targets = _ARM_TARGETS[side]
    error = _joints(ctx,targets)-ctx.tensor(targets.values())
    return torch.exp(-(error/sigma).square().mean(-1))


@reward_term(name='LeftStage0ArmPoseReward',stages=(0,),weights={'left_arm':1.})
def left_arm_pose(ctx,sigma=.18):
    return _arm_pose(ctx,'left',sigma)


@reward_term(name='RightStage0ArmPoseReward',stages=(0,),weights={'right_arm':1.})
def right_arm_pose(ctx,sigma=.18):
    return _arm_pose(ctx,'right',sigma)


@reward_term(name='LeftHandDistanceReward',stages=(1,2,3,4),weights={'left_arm':1.2})
def reach_left_hand(ctx,distance_scale=.20):
    return torch.exp(-_distance(ctx,'left')/distance_scale)


@reward_term(name='RightHandDistanceReward',stages=(1,2,3,4),weights={'right_arm':1.2})
def reach_right_hand(ctx,distance_scale=.20):
    return torch.exp(-_distance(ctx,'right')/distance_scale)


@reward_term(name='LeftHandOrientationReward',stages=(1,2,3,4),weights={'left_arm':.8})
def left_hand_orientation(ctx,error_scale=.05):
    return torch.exp(-_orientation_error(ctx,'left')/error_scale)


@reward_term(name='RightHandOrientationReward',stages=(1,2,3,4),weights={'right_arm':.8})
def right_hand_orientation(ctx,error_scale=.05):
    return torch.exp(-_orientation_error(ctx,'right')/error_scale)


@reward_term(name='LeftArmVelocityPenalty',stages=(1,2,3),weights={'left_arm':-.1})
def left_arm_velocity(ctx,speed_limit=1.5,full_penalty_speed=3.):
    return _speed_penalty(ctx,_ARM_TARGETS['left'],speed_limit,full_penalty_speed)


@reward_term(name='RightArmVelocityPenalty',stages=(1,2,3),weights={'right_arm':-.1})
def right_arm_velocity(ctx,speed_limit=1.5,full_penalty_speed=3.):
    return _speed_penalty(ctx,_ARM_TARGETS['right'],speed_limit,full_penalty_speed)


@reward_term(name='LeftStage3HandDriftPenalty',stages=(3,),weights={'left_arm':-.1})
def left_hand_drift(ctx,safe_distance=.04,failure_distance=.10):
    return _smooth((_distance(ctx,'left')-safe_distance)/(failure_distance-safe_distance))


@reward_term(name='RightStage3HandDriftPenalty',stages=(3,),weights={'right_arm':-.1})
def right_hand_drift(ctx,safe_distance=.04,failure_distance=.10):
    return _smooth((_distance(ctx,'right')-safe_distance)/(failure_distance-safe_distance))


def _open(ctx,side):
    names = [n for n in ctx.state.robot.joints.names if n.startswith(side+'_hand_')]
    q,dq = _joints(ctx,names),_joints(ctx,names,velocity=True)
    return .8*torch.exp(-q.abs().mean(-1)/.35)+.2*torch.exp(-dq.abs().mean(-1))


@reward_term(name='LeftOpenFingersReward',stages=(0,1),weights={'left_fingers':.5})
def open_left_fingers(ctx):
    return _open(ctx,'left')


@reward_term(name='RightOpenFingersReward',stages=(0,1),weights={'right_fingers':.5})
def open_right_fingers(ctx):
    return _open(ctx,'right')


def _stage2_fingers(ctx,side,error_scale=.25):
    _positive(error_scale=error_scale)
    targets = {k:v for k,v in STAGE2_FINGER_JOINT_TARGETS.items() if k.startswith(side+'_')}
    error = (_joints(ctx,targets)-ctx.tensor(targets.values())).abs().mean(-1)
    return torch.exp(-error/error_scale)


@reward_term(name='LeftStage2FingerJointPositionReward',stages=(2,3),weights={'left_fingers':1.})
def grasp_left(ctx,error_scale=.25):
    return _stage2_fingers(ctx,'left',error_scale)


@reward_term(name='RightStage2FingerJointPositionReward',stages=(2,3),weights={'right_fingers':1.})
def grasp_right(ctx,error_scale=.25):
    return _stage2_fingers(ctx,'right',error_scale)


@reward_term(name='LeftReleaseFingersReward',stages=(4,),weights={'left_fingers':1.})
def release_left_fingers(ctx,**params):
    return _release(ctx,('left',),**params)


@reward_term(name='RightReleaseFingersReward',stages=(4,),weights={'right_fingers':1.})
def release_right_fingers(ctx,**params):
    return _release(ctx,('right',),**params)


def _chair_still(ctx):
    stage0 = ctx.state.stage==0
    lin_scale = torch.where(stage0,.08,.20)
    ang_scale = torch.where(stage0,.30,.70)
    lin = (_v(ctx,'base_link',chair=True).norm(dim=-1)/lin_scale).clamp(0,1)
    ang = (_v(ctx,'base_link',chair=True,angular=True).norm(dim=-1)/ang_scale).clamp(0,1)
    return .7*lin+.3*ang


@reward_term(name='KeepChairStillPenaltyWalk',stages=(0,),weights={'walking':-1.})
def keep_chair_still_walk(ctx):
    return _chair_still(ctx)


@reward_term(name='KeepChairStillPenaltyArms',stages=(1,),weights={'left_arm':-1.,'right_arm':-1.})
def keep_chair_still_arms(ctx):
    return _chair_still(ctx)


@reward_term(name='MultiPolicyStageCompletionReward')
def success_bonus(ctx):
    return ctx.checks.get('success',ctx.zeros()).to(ctx.state.robot.joints.position.dtype)


# Local PolicyDeltaAction from the original separate-policy wrapper.
def _local_delta(ctx,group,scale):
    names = (('vx','vy','yaw_rate') if group=='walking' else
             tuple(n for n in UPPER_JOINT_NAMES if n.startswith('waist_')) if group=='waist' else
             tuple(n for n in UPPER_JOINT_NAMES if n.startswith(group.split('_')[0]+'_') and
                   (('_hand_' in n) == group.endswith('fingers'))))
    ids = ctx.indices(UPPER_JOINT_NAMES+('vx','vy','yaw_rate'),names)
    return ((ctx.actions[:,ids]-ctx.previous_actions[:,ids]).abs().mean(-1)/scale).clamp(0,1)


@reward_term(name='PolicyDeltaAction_waist',weights={'waist':-.2})
def waist_action_delta(ctx,scale=.25):
    return _local_delta(ctx,'waist',scale)


@reward_term(name='PolicyDeltaAction_right_arm',weights={'right_arm':-.02})
def right_arm_action_delta(ctx,scale=.35):
    return _local_delta(ctx,'right_arm',scale)


@reward_term(name='PolicyDeltaAction_left_arm',weights={'left_arm':-.02})
def left_arm_action_delta(ctx,scale=.35):
    return _local_delta(ctx,'left_arm',scale)


@reward_term(name='PolicyDeltaAction_right_fingers',weights={'right_fingers':-.01})
def right_finger_action_delta(ctx,scale=.35):
    return _local_delta(ctx,'right_fingers',scale)


@reward_term(name='PolicyDeltaAction_left_fingers',weights={'left_fingers':-.01})
def left_finger_action_delta(ctx,scale=.35):
    return _local_delta(ctx,'left_fingers',scale)


@reward_term(name='PolicyDeltaAction_walking',weights={'walking':-.1})
def walking_action_delta(ctx,scale=.15):
    return _local_delta(ctx,'walking',scale)


# Optional terms from the attachment: no default weights in the separate task.
@reward_term(name='DeltaActionRateCfg',joint_targets=True)
def action_smoothness(ctx,scale=.35):
    names = tuple(n for n in UPPER_JOINT_NAMES if '_hand_' not in n)
    if 'joint_targets' in ctx.checks:
        ids = ctx.indices(ctx.state.robot.joints.names,names)
        delta = ctx.checks['joint_targets'][:,ids]-ctx.checks['previous_joint_targets'][:,ids]
        return (delta.abs().mean(-1)/scale).clamp(0,1)
    ids = ctx.indices(UPPER_JOINT_NAMES+('vx','vy','yaw_rate'),names)
    return ((ctx.actions[:,ids]-ctx.previous_actions[:,ids]).abs().mean(-1)/scale).clamp(0,1)


@reward_term(name='DoFVelocityAccelerationCfg')
def dof_velocity_acceleration(ctx,vel_scale=6.,acc_scale=8.):
    names = tuple(n for n in ctx.state.robot.joints.names if not any(t in n for t in ('hip','knee','ankle','hand')))
    velocity = _joints(ctx,names,velocity=True)
    previous = (_joints(ctx,names,velocity=True,state=ctx.previous_state) if ctx.previous_state is not None
                else ctx.previous('velocity',velocity))
    return .7*(velocity.abs().mean(-1)/vel_scale).clamp(0,1)+.3*((velocity-previous).abs().mean(-1)/acc_scale).clamp(0,1)


@reward_term(name='LocomotionCommandPenalty',stages=(0,1,2,3,4,5))
def locomotion_command_penalty(ctx,stop_radius=.45):
    command,previous = ctx.actions[:,-3:],ctx.previous_actions[:,-3:]
    smooth = ((command-previous).abs()/ctx.tensor((.08,.06,.15))).clamp(0,1).mean(-1)
    stop = (command.abs()/ctx.tensor((.50,.30,.80))).clamp(0,1).mean(-1)
    chair = _p(ctx,'base_link',chair=True)
    final = chair[:,:2]+CHAIR_FINAL_DISTANCE*_chair_back(_q(ctx,'base_link',chair=True))
    near = (_p(ctx,'pelvis')[:,:2]-final).norm(dim=-1)<stop_radius
    pulled = (chair-ctx.tensor(TARGET_CHAIR_POSITION)).norm(dim=-1)<.20
    stage = ctx.state.stage
    gate = (stage==1)|(stage==2)|(stage==4)|(stage==5)|((stage==0)&near)|((stage==3)&pulled)
    return torch.where(gate,.25*smooth+.75*stop,smooth).clamp(0,1)


@reward_term(name='UpperBodyCenterOfMassPenalty')
def upper_body_com_penalty(ctx):
    normalized = torch.relu(_com_error(ctx).norm(dim=-1)-.05)/.10
    return torch.nan_to_num(normalized.square()/(1+normalized.square()),nan=1.,posinf=1.)


@reward_term(name='Stage0ArmPos',stages=(0,))
def bilateral_stage0_pose(ctx,arm_sigma=.18,finger_sigma=.25):
    arms = {n:0. for n in UPPER_JOINT_NAMES if n.startswith('waist_')}
    arms.update(_ARM_TARGETS['left']); arms.update(_ARM_TARGETS['right'])
    arm_score = torch.exp(-((_joints(ctx,arms)-ctx.tensor(arms.values()))/arm_sigma).square().mean(-1))
    fingers = [n for n in ctx.state.robot.joints.names if '_hand_' in n]
    finger_score = torch.exp(-(_joints(ctx,fingers)/finger_sigma).square().mean(-1))
    return .90*arm_score+.10*finger_score


@reward_term(name='Stage0ReferenceVelocityReward',stages=(0,))
def stage0_reference_velocity(ctx,**params):
    return approach_chair(ctx,**params)


@reward_term(name='FaceChairReward',stages=(0,))
def stage0_face_chair(ctx):
    return face_chair(ctx)


@reward_term(name='Stage1JointVelocityPenalty',stages=(1,2,3,4))
def upper_body_velocity(ctx,speed_limit=1.5,full_penalty_speed=3.):
    names = [n for n in ctx.state.robot.joints.names if not any(t in n for t in ('hip','knee','ankle','hand'))]
    return _speed_penalty(ctx,names,speed_limit,full_penalty_speed)


@reward_term(name='Stage1HandDistanceReward',stages=(1,))
def bilateral_hand_distance(ctx,distance_scale=.2):
    _positive(distance_scale=distance_scale)
    return torch.exp(-torch.maximum(_distance(ctx,'left'),_distance(ctx,'right'))/distance_scale)


@reward_term(name='OpenGraspReward',stages=(0,1))
def open_grasp(ctx,pos_scale=.7,vel_scale=2.):
    names = [n for n in ctx.state.robot.joints.names if any(t in n for t in ('thumb','index','middle'))]
    pos,vel = _joints(ctx,names),_joints(ctx,names,velocity=True)
    return .75*(1-pos.abs().mean(-1)/pos_scale).clamp(0,1)+.25*(1-vel.abs().mean(-1)/vel_scale).clamp(0,1)


@reward_term(name='Stage2UpperBodyPoseRetentionReward',stages=(2,))
def upper_body_pose_retention(ctx,position_scale=.15):
    _positive(position_scale=position_scale)
    names = tuple(_ARM_TARGETS['left'])+tuple(_ARM_TARGETS['right'])
    current = _joints(ctx,names)
    baseline = _joints(ctx,names,state=ctx.previous_state) if ctx.previous_state is not None else current
    reference = ctx.reference('pose',current,baseline)
    score = torch.exp(-((current-reference).abs()/position_scale).square())
    return .75*score.amin(-1)+.25*score.mean(-1)


@reward_term(name='HandTargetStillnessReward',stages=(1,))
def hand_target_stillness(ctx,target_distance=.05,release_distance=.12,calm_speed=.10,progress_scale=.01):
    distance = torch.maximum(_distance(ctx,'left'),_distance(ctx,'right'))
    speed = torch.maximum(_v(ctx,'left_endeffector').norm(dim=-1),_v(ctx,'endeffector').norm(dim=-1))
    progress = ((ctx.previous('distance',distance)-distance)/progress_scale).clamp(-1,1)
    # Store booleans as floating history so row resets use the same NaN sentinel.
    reached = ctx.previous('reached',(distance<=target_distance).to(distance.dtype))
    reached = (reached>0)|(distance<=target_distance)
    if ctx.memory is not None:
        ctx.memory.values[(ctx.term_name,'reached')].copy_(reached.to(distance.dtype))
    hold = _smooth((release_distance-distance)/(release_distance-target_distance))
    calm = (1-speed/calm_speed).clamp(0,1)
    leave = -((distance-target_distance)/(release_distance-target_distance)).clamp(0,1)
    return torch.where(reached,torch.where(distance<=release_distance,(hold*calm).clamp_min(0).sqrt(),leave),.35*progress).clamp(-1,1)


@reward_term(name='PreciseHandTargetReward',stages=(1,2))
def precise_hand_target(ctx):
    distances = torch.stack((_distance(ctx,'left'),_distance(ctx,'right')),dim=-1)
    proximity = 1/(1+(distances/.02).pow(4))
    distance = distances.amax(-1)
    position = .40*(.10*proximity.mean(-1)+.90*proximity.amin(-1))+.60*_smooth((.05-distance)/(.05-.02))
    errors = torch.maximum(_orientation_error(ctx,'left'),_orientation_error(ctx,'right'))
    orientation = _smooth((.05-errors)/(.05-.02))
    speed = torch.maximum((_v(ctx,'left_endeffector')-_v(ctx,'target_hand_left',chair=True)).norm(dim=-1),
                          (_v(ctx,'endeffector')-_v(ctx,'target_hand_right',chair=True)).norm(dim=-1))
    stillness = _smooth((.30-speed)/(.30-.10))
    offsets = torch.stack((_p(ctx,'left_endeffector')-_p(ctx,'target_hand_left',chair=True),
                           _p(ctx,'endeffector')-_p(ctx,'target_hand_right',chair=True)),dim=1)
    z = offsets[:,:,2]
    below = _smooth((z+.04)/.02)
    above = torch.exp(-((z-.02).clamp_min(0)/.04).square())
    xy = 1/(1+offsets[:,:,:2].square().sum(-1)/.10**2)
    height = .5*(below*above*xy).amin(-1)*(ctx.state.stage==1)
    return position*(.10+.90*orientation)*(.20+.80*stillness)*(distance<=.05)*(1+height)


def _closure(ctx,sides):
    targets = {k:v for side in sides for k,v in _FINGER_TARGETS[side].items()}
    q = _joints(ctx,targets)
    goal = ctx.tensor(targets.values())
    return (1-(q-goal).abs()/goal.abs().clamp_min(.1)).clamp(0,1),q,goal,targets


@reward_term(name='CloseGraspReward',stages=(2,))
def close_grasp(ctx,progress_scale=.03,velocity_scale=1.5):
    closure,q,goal,names = _closure(ctx,('left','right'))
    per_hand = closure.reshape(-1,2,7)
    state = (.15*closure.mean(-1)+.20*per_hand.mean(-1).amin(-1)
             +.30*per_hand.topk(3,dim=-1,largest=False).values.mean(-1).amin(-1)+.35*closure.amin(-1))
    delta = ((closure-ctx.previous('closure',closure))/progress_scale).clamp(-1,1)
    progress = .50*delta.mean(-1)+.30*delta.topk(3,dim=-1,largest=False).values.mean(-1)+.20*delta.amin(-1)
    motion = (((goal-q).sign()*_joints(ctx,names,velocity=True)/velocity_scale).clamp(-1,1)*(1-closure)).mean(-1)
    return (state+(1-state)*(.12*progress+.08*motion)).clamp(-.2,1)


@reward_term(name='LeftCloseGraspReward',stages=(2,3))
def close_left_grasp(ctx):
    closure,_,_,_ = _closure(ctx,('left',))
    return .4*closure.mean(-1)+.6*closure.topk(3,dim=-1,largest=False).values.mean(-1)


@reward_term(name='RightCloseGraspReward',stages=(2,3))
def close_right_grasp(ctx):
    closure,_,_,_ = _closure(ctx,('right',))
    return .4*closure.mean(-1)+.6*closure.topk(3,dim=-1,largest=False).values.mean(-1)


@reward_term(name='ArmDownReward',stages=(5,))
def arms_down(ctx,rest_threshold=.35,goal_shaping_angle=.55,progress_scale=.035,velocity_scale=1.2):
    targets = {f'{side}_{joint}_joint': scale for joint,scale in (
        ('shoulder_pitch',2.5),('shoulder_roll',1.5),('shoulder_yaw',1.5),('elbow',2.)) for side in ('left','right')}
    q = _joints(ctx,targets)
    rest = (1-q.abs()/ctx.tensor(targets.values())).clamp(0,1)
    delta = ((rest-ctx.previous('rest',rest))/progress_scale).clamp(-1,1)
    progress = .60*delta.mean(-1)+.40*delta.topk(4,dim=-1,largest=False).values.mean(-1)
    motion = ((-q.sign()*_joints(ctx,targets,velocity=True)/velocity_scale).clamp(-1,1)*(1-rest)).mean(-1)
    goal = _smooth((goal_shaping_angle-q.abs().amax(-1))/(goal_shaping_angle-rest_threshold))
    return (.55*progress+.25*motion+.20*goal).clamp(-1,1)


@reward_term(name='KeepFingersOpenPenalty',stages=(5,))
def keep_fingers_open(ctx,open_threshold=.15,closed_angle=.50):
    names = [n for n in ctx.state.robot.joints.names if any(t in n for t in ('thumb','index','middle'))]
    return _smooth((_joints(ctx,names).abs().amax(-1)-open_threshold)/(closed_angle-open_threshold))


@reward_term(name='ContinuousStageReward')
def continuous_stage(ctx):
    return ctx.state.stage.to(ctx.state.robot.position.dtype)


@reward_term(name='StageProgressCfg')
def stage_progress_event(ctx):
    return success_bonus(ctx)*ctx.state.stage.to(ctx.state.robot.position.dtype)


def _tip_forces(ctx):
    if 'tip_forces' in ctx.cache:
        return ctx.cache['tip_forces']
    contact = ctx.state.robot.contacts
    result = ctx.state.robot.position.new_zeros((ctx.state.num_envs,6))
    if contact is not None and contact.link_a.shape[1]:
        a,b = contact.link_a,contact.link_b
        magnitude = contact.force.norm(dim=-1)
        a_chair,b_chair = torch.zeros_like(contact.valid),torch.zeros_like(contact.valid)
        for link_id in contact.chair_link_ids:
            a_chair |= a==link_id
            b_chair |= b==link_id
        for column,(side,tip) in enumerate((s,t) for s in ('left','right') for t in ('thumb_2','index_1','middle_1')):
            pair = torch.zeros_like(contact.valid)
            for name,link_id in zip(contact.robot_link_names,contact.robot_link_ids):
                if name.startswith(side+'_hand_') and tip in name:
                    pair |= ((a==link_id)&b_chair)|((b==link_id)&a_chair)
            result[:,column] = torch.where(pair&contact.valid,magnitude,0.).amax(-1)
    ctx.cache['tip_forces'] = result
    return result


@reward_term(name='GraspForceReward',stages=(2,),contacts=True)
def grasp_force(ctx,force_threshold=.5):
    score = (_tip_forces(ctx)/force_threshold).clamp(0,1).sqrt()
    ranked = score.reshape(-1,2,3).sort(dim=-1,descending=True).values
    return .25*score.mean(-1)+.75*ranked[:,:,1].amin(-1)


@reward_term(name='MaintainAnyGraspReward',stages=(3,),contacts=True)
def maintain_grasp(ctx,robust_force=1.):
    score = (_tip_forces(ctx)/robust_force).clamp(0,1).sqrt().reshape(-1,2,3)
    return (.75*score.amax(-1).amin(-1)+.25*score.mean(-1).amin(-1)).clamp(0,1)-1


@reward_term(name='LeftGraspForceReward',stages=(2,3),contacts=True)
def left_grasp_force(ctx,force_threshold=.5):
    return (_tip_forces(ctx)[:,:3]/force_threshold).clamp(0,1).sqrt().sort(dim=-1,descending=True).values[:,1]


@reward_term(name='RightGraspForceReward',stages=(2,3),contacts=True)
def right_grasp_force(ctx,force_threshold=.5):
    return (_tip_forces(ctx)[:,3:]/force_threshold).clamp(0,1).sqrt().sort(dim=-1,descending=True).values[:,1]


_JOINT_LIMITS = {'waist_yaw_joint': (-2.618, 2.618),
 'waist_roll_joint': (-0.52, 0.52),
 'waist_pitch_joint': (-0.52, 0.52),
 'left_shoulder_pitch_joint': (-3.0892, 2.6704),
 'left_shoulder_roll_joint': (-1.5882, 2.2515),
 'left_shoulder_yaw_joint': (-2.618, 2.618),
 'left_elbow_joint': (-1.0472, 2.0944),
 'left_wrist_roll_joint': (-1.972222054, 1.972222054),
 'left_wrist_pitch_joint': (-1.614429558, 1.614429558),
 'left_wrist_yaw_joint': (-1.614429558, 1.614429558),
 'right_shoulder_pitch_joint': (-3.0892, 2.6704),
 'right_shoulder_roll_joint': (-2.2515, 1.5882),
 'right_shoulder_yaw_joint': (-2.618, 2.618),
 'right_elbow_joint': (-1.0472, 2.0944),
 'right_wrist_roll_joint': (-1.972222054, 1.972222054),
 'right_wrist_pitch_joint': (-1.614429558, 1.614429558),
 'right_wrist_yaw_joint': (-1.614429558, 1.614429558)}

_HUMAN_LIMITS = {'waist_yaw_joint': (-1.0, 1.0),
 'waist_roll_joint': (-0.3, 0.3),
 'waist_pitch_joint': (-0.3, 0.5),
 'left_shoulder_pitch_joint': (-2.8, 2.5),
 'right_shoulder_pitch_joint': (-2.8, 2.5),
 'left_shoulder_roll_joint': (-0.5, 2.0),
 'right_shoulder_roll_joint': (-2.0, 0.5),
 'left_shoulder_yaw_joint': (-1.6, 1.6),
 'right_shoulder_yaw_joint': (-1.6, 1.6),
 'left_elbow_joint': (0.0, 2.1),
 'right_elbow_joint': (0.0, 2.1),
 'left_wrist_roll_joint': (-1.5, 1.5),
 'left_wrist_pitch_joint': (-1.0, 1.0),
 'left_wrist_yaw_joint': (-1.0, 1.0),
 'right_wrist_roll_joint': (-1.5, 1.5),
 'right_wrist_pitch_joint': (-1.0, 1.0),
 'right_wrist_yaw_joint': (-1.0, 1.0)}

_RESTING_LIMITS = {'left_shoulder_pitch_joint': (-0.3, 0.3),
 'right_shoulder_pitch_joint': (-0.3, 0.3),
 'left_shoulder_roll_joint': (-0.1, 0.1),
 'right_shoulder_roll_joint': (-0.1, 0.1),
 'left_shoulder_yaw_joint': (-0.1, 0.1),
 'right_shoulder_yaw_joint': (-0.1, 0.1),
 'left_elbow_joint': (-0.1, 0.3),
 'right_elbow_joint': (-0.1, 0.3)}


def _limit_penalty(ctx,limits,buffer,scale):
    selected = {n:bounds for n,bounds in limits.items() if n in ctx.state.robot.joints.names}
    if not selected:
        return ctx.zeros()
    q = _joints(ctx,selected)
    low = ctx.tensor([bounds[0]+buffer for bounds in selected.values()])
    high = ctx.tensor([bounds[1]-buffer for bounds in selected.values()])
    return ((torch.relu(low-q)+torch.relu(q-high)).mean(-1)/scale).clamp(0,1)


@reward_term(name='DofPositionLimitsCfg')
def joint_position_limits(ctx,limit_buffer=.05):
    return _limit_penalty(ctx,_JOINT_LIMITS,limit_buffer,.25)


@reward_term(name='HumanlyDofLimitCfg')
def human_joint_limits(ctx,limit_buffer=.05):
    return _limit_penalty(ctx,_HUMAN_LIMITS,limit_buffer,.20)


@reward_term(name='ArmRestingPosePenaltyCfg',stages=(0,))
def arm_resting_penalty(ctx):
    return _limit_penalty(ctx,_RESTING_LIMITS,0.,.25)
