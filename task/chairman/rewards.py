"""Chairman reward classes with constructor-time stages, parameters and weights.

Names match the original reward_functions list. Weights follow the old
chairman_separate/train_ppo.yaml (direction -> walking). No MetaSim runtime is
needed. Stateful terms own their history; utils aggregates the batched values.
"""
import math
from functools import lru_cache
import torch
import torch.nn.functional as F

from utils.rewards import RewardContext, RewardTerm, StatefulRewardTerm
from configs.g1 import JOINT_LIMITS, UPPER_JOINT_NAMES, LEG_JOINT_NAMES
from .checker import (CHAIR_FINAL_DISTANCE, INITIAL_CHAIR_POSITION, POS_THRESHOLD,
                      STAGE2_FINGER_JOINT_TARGETS, TARGET_CHAIR_POSITION, VELOCITY_THRESHOLD, _chair_back, _forward)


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


class TerminationCfg(RewardTerm):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages, weights={'waist': -10.0})

    def __call__(self, ctx: RewardContext):
        if 'term' in ctx.checks:
            return ctx.checks['term'].to(ctx.state.robot.joints.position.dtype)
        neck = (_p(ctx, 'left_shoulder_roll_link')[:, 2] + _p(ctx, 'right_shoulder_roll_link')[:, 2]) / 2
        return (neck < 0.4).to(ctx.state.robot.joints.position.dtype)


class WaistStageProgressReward(RewardTerm):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages, weights={})

    def __call__(self, ctx: RewardContext):
        return ctx.zeros()


class ArmStageProgressReward(RewardTerm):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages, weights={'right_arm': 1.0, 'left_arm': 1.0})

    def __call__(self, ctx: RewardContext):
        return ctx.tensor((0, 1, 1, 1, 1, 2))[ctx.state.stage.clamp(0, 5)]


class FingerStageProgressReward(RewardTerm):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages, weights={'right_fingers': 0.5, 'left_fingers': 0.5})

    def __call__(self, ctx: RewardContext):
        return ctx.tensor((0, 0, 1, 1, 2, 2))[ctx.state.stage.clamp(0, 5)]


class DirectionStageProgressReward(RewardTerm):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages, weights={'walking': 1.0})

    def __call__(self, ctx: RewardContext):
        return ctx.tensor((0, 0, 0, 1, 2, 2))[ctx.state.stage.clamp(0, 5)]


class CenteredUpperBodyCOMReward(RewardTerm):
    def __init__(self, *, stages=None, sigma=0.05, root_link='torso_link', reference_link='pelvis'):
        super().__init__(stages=stages, weights={'waist': 1.0}, link_inertials=True)
        _positive(sigma=sigma)
        if any(not isinstance(name, str) or not name.strip() for name in (root_link, reference_link)):
            raise ValueError('COM root_link and reference_link must be nonempty link names')
        self.sigma = sigma
        self.root_link = root_link
        self.reference_link = reference_link

    def center_of_mass(self, ctx: RewardContext):
        """Mass-weighted COM of the loaded model's subtree, using solver data."""
        key = ('subtree_com', self.root_link)
        if key not in ctx.cache:
            links = ctx.state.robot.links
            if links.center_of_mass is None or links.mass is None:
                raise ValueError('COM reward requires get_state(include_link_inertials=True)')
            layout_key = ('com_links', links.names, links.parent_names, self.root_link)
            if layout_key not in ctx.static_cache:
                if self.root_link not in links.names or len(links.parent_names) != len(links.names):
                    raise ValueError(f'COM requires model topology and root link {self.root_link!r}')
                children = {}
                for name, parent in zip(links.names, links.parent_names):
                    children.setdefault(parent, []).append(name)
                selected, pending = set(), [self.root_link]
                while pending:
                    name = pending.pop()
                    if name not in selected:
                        selected.add(name)
                        pending.extend(children.get(name, ()))
                ctx.static_cache[layout_key] = torch.tensor(
                    [i for i, name in enumerate(links.names) if name in selected],
                    dtype=torch.long, device=links.position.device,
                )
            ids = ctx.static_cache[layout_key]
            if links.center_of_mass.shape != links.position.shape:
                raise ValueError('Link COM positions must have shape [num_envs, num_links, 3]')
            if links.mass.shape not in ((len(links.names),), links.position.shape[:2]):
                raise ValueError('Link masses must have shape [num_links] or [num_envs, num_links]')
            positions = links.center_of_mass.index_select(1, ids)
            masses = links.mass.index_select(-1, ids)
            total_mass = masses.sum(-1, keepdim=True)
            com = (positions * masses[..., None]).sum(1) / total_mass
            ctx.cache[key] = com
        return ctx.cache[key]

    def com_error(self, ctx: RewardContext):
        key = ('com_error', self.root_link, self.reference_link)
        if key not in ctx.cache:
            ctx.cache[key] = self.center_of_mass(ctx)[:, :2] - _p(ctx, self.reference_link)[:, :2]
        return ctx.cache[key]

    def __call__(self, ctx: RewardContext):
        reward = torch.exp(-0.5 * self.com_error(ctx).square().sum(-1) / (self.sigma * self.sigma))
        return torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)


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


class FaceChairAllStagesReward(RewardTerm):
    def __init__(self, *, stages=None, zero_reward_angle_degrees=10.0):
        super().__init__(stages=stages, weights={'waist': 0.3})
        _positive(zero_reward_angle_degrees=zero_reward_angle_degrees)
        self.zero_reward_angle_degrees = zero_reward_angle_degrees

    def __call__(self, ctx: RewardContext):
        return _facing(ctx, 'torso_link', self.zero_reward_angle_degrees)


class PelvisFacingChairReward(RewardTerm):
    def __init__(self, *, stages=None, zero_reward_angle_degrees=30.0):
        super().__init__(stages=stages, weights={'walking': 0.15})
        _positive(zero_reward_angle_degrees=zero_reward_angle_degrees)
        self.zero_reward_angle_degrees = zero_reward_angle_degrees

    def __call__(self, ctx: RewardContext):
        return _facing(ctx, 'pelvis', self.zero_reward_angle_degrees, squared=True)


def _speed_penalty(ctx,names,speed_limit,full_penalty_speed):
    speed = _joints(ctx,names,velocity=True).abs().amax(-1)
    return ((speed-speed_limit)/(full_penalty_speed-speed_limit)).clamp(0,1)


class WaistVelocityPenalty(RewardTerm):
    def __init__(self, *, stages=None, speed_limit=0.8, full_penalty_speed=2.0):
        super().__init__(stages=stages, weights={'waist': -0.2})
        _positive(full_penalty_speed=full_penalty_speed)
        if not math.isfinite(speed_limit) or speed_limit < 0:
            raise ValueError("speed_limit must be finite and nonnegative")
        if full_penalty_speed <= speed_limit:
            raise ValueError("full_penalty_speed must exceed speed_limit")
        self.speed_limit = speed_limit
        self.full_penalty_speed = full_penalty_speed

    def __call__(self, ctx: RewardContext):
        return _speed_penalty(ctx, [n for n in ctx.state.robot.joints.names if n.startswith('waist_')], self.speed_limit, self.full_penalty_speed)


class ApproachAndStandReward(RewardTerm):
    def __init__(self, *, stages=(0, 1, 2), target_speed=0.5, slowdown_distance=0.1, velocity_sigma=0.25, progress_weight=0.5):
        super().__init__(stages=stages, weights={'walking': 2.0})
        _positive(slowdown_distance=slowdown_distance, velocity_sigma=velocity_sigma)
        if not math.isfinite(target_speed) or target_speed < 0:
            raise ValueError("target_speed must be finite and nonnegative")
        if not math.isfinite(progress_weight) or not 0 <= progress_weight <= 1:
            raise ValueError("progress_weight must lie in [0, 1]")
        self.target_speed = target_speed
        self.slowdown_distance = slowdown_distance
        self.velocity_sigma = velocity_sigma
        self.progress_weight = progress_weight

    def __call__(self, ctx: RewardContext):
        target = _p(ctx, 'base_link', chair=True)[:, :2] + CHAIR_FINAL_DISTANCE * _chair_back(_q(ctx, 'base_link', chair=True)) 
        delta = target - _p(ctx, 'pelvis')[:, :2]
        distance = delta.norm(dim=-1)
        direction = delta / distance[:, None].clamp_min(1e-06)
        fraction = (distance / self.slowdown_distance).clamp(0, 1)
        velocity = _v(ctx, 'pelvis')[:, :2]
        tracking = torch.exp(-0.5 * ((velocity - direction * (self.target_speed * fraction)[:, None]).norm(dim=-1) / self.velocity_sigma).square())
        signed = ((velocity * direction).sum(-1) / self.target_speed).clamp(-1, 1) if self.target_speed > 0 else torch.zeros_like(distance)
        mix = self.progress_weight * fraction
        return torch.nan_to_num((1 - mix) * tracking + mix * signed, nan=-1.0, posinf=1.0, neginf=-1.0)


def _stage3_goal(ctx):
    """Share the checker distance and braking curve between both pulling rewards."""
    if "stage3_goal" not in ctx.cache:
        delta = ctx.tensor(TARGET_CHAIR_POSITION) - _p(ctx, 'base_link', chair=True)
        distance = delta.norm(dim=-1)
        direction = F.normalize(delta[:, :2], dim=-1, eps=1.e-6)
        stop_radius = POS_THRESHOLD - 0.10
        brake_radius = POS_THRESHOLD + 0.15
        motion_fraction = _smooth((distance - stop_radius) / (brake_radius - stop_radius))
        ctx.cache["stage3_goal"] = distance, direction, motion_fraction
    return ctx.cache["stage3_goal"]


class Stage3ReverseVelocityReward(RewardTerm):
    def __init__(self, *, stages=(3,), target_speed=0.35, slowdown_distance=0.2, velocity_sigma=0.12,
                 stop_inside_goal=False):
        super().__init__(stages=stages, weights={'walking': 2.0})
        _positive(slowdown_distance=slowdown_distance, velocity_sigma=velocity_sigma)
        if not math.isfinite(target_speed) or target_speed < 0:
            raise ValueError("target_speed must be finite and nonnegative")
        if type(stop_inside_goal) is not bool:
            raise ValueError("stop_inside_goal must be boolean")
        self.target_speed = target_speed
        self.slowdown_distance = slowdown_distance
        self.velocity_sigma = velocity_sigma
        self.stop_inside_goal = stop_inside_goal

    def __call__(self, ctx: RewardContext):
        if self.stop_inside_goal:
            _, direction, motion_fraction = _stage3_goal(ctx)
        else:
            delta = ctx.tensor(TARGET_CHAIR_POSITION[:2]) - _p(ctx, 'base_link', chair=True)[:, :2]
            distance = delta.norm(dim=-1)
            direction = delta / distance[:, None].clamp_min(1e-06)
            motion_fraction = (distance / self.slowdown_distance).clamp(0, 1)
        reference = direction * (self.target_speed * motion_fraction)[:, None]
        return torch.exp(-0.5 * ((_v(ctx, 'pelvis')[:, :2] - reference).norm(dim=-1) / self.velocity_sigma).square())


class StayNearAnchorReward(StatefulRewardTerm):
    def __init__(self, *, stages=(1, 2, 4), max_xy_drift=0.12):
        super().__init__(stages=stages, weights={'walking': 0.15})
        _positive(max_xy_drift=max_xy_drift)
        self.max_xy_drift = max_xy_drift

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        current = _p(ctx, 'pelvis')[:, :2]
        baseline = _p(ctx, 'pelvis', state=ctx.previous_state)[:, :2] if ctx.previous_state is not None else current
        anchor = ctx.reference('anchor', current, baseline)
        return (1 - (current - anchor).norm(dim=-1) / self.max_xy_drift).clamp(0, 1)


class Stage2HandRetentionReward(RewardTerm):
    def __init__(self, *, stages=(2, 3, 4), distance_scale=0.05):
        super().__init__(stages=stages, weights={})
        _positive(distance_scale=distance_scale)
        self.distance_scale = distance_scale

    def __call__(self, ctx: RewardContext):
        distance = torch.maximum(_distance(ctx, 'left'), _distance(ctx, 'right'))
        return torch.exp(-(distance / self.distance_scale).square())


class Stage1HandOrientationReward(RewardTerm):
    def __init__(self, *, stages=(1,), error_scale=0.05):
        super().__init__(stages=stages, weights={})
        _positive(error_scale=error_scale)
        self.error_scale = error_scale

    def __call__(self, ctx: RewardContext):
        return torch.exp(-torch.maximum(_orientation_error(ctx, 'left'), _orientation_error(ctx, 'right')) / self.error_scale)


class Stage3HandDriftPenalty(RewardTerm):
    def __init__(self, *, stages=(3,), safe_distance=0.04, failure_distance=0.1):
        super().__init__(stages=stages, weights={})
        _positive(failure_distance=failure_distance)
        if not math.isfinite(safe_distance) or safe_distance < 0:
            raise ValueError("safe_distance must be finite and nonnegative")
        if failure_distance <= safe_distance:
            raise ValueError("failure_distance must exceed safe_distance")
        self.safe_distance = safe_distance
        self.failure_distance = failure_distance

    def __call__(self, ctx: RewardContext):
        distance = torch.maximum(_distance(ctx, 'left'), _distance(ctx, 'right'))
        return _smooth((distance - self.safe_distance) / (self.failure_distance - self.safe_distance))


class PullChairReward(StatefulRewardTerm):
    def __init__(self, *, stages=(3,), target_pull_speed=0.35, vel_sigma=0.12, brake_fraction=0.2,
                 progress_step_scale=0.004, path_tolerance=0.3, lateral_speed_scale=0.15, stop_inside_goal=False):
        super().__init__(stages=stages, weights={'right_arm': 0.25, 'left_arm': 0.25, 'walking': 1.25})
        _positive(
            target_pull_speed=target_pull_speed, vel_sigma=vel_sigma,
            brake_fraction=brake_fraction, progress_step_scale=progress_step_scale,
            path_tolerance=path_tolerance, lateral_speed_scale=lateral_speed_scale,
        )
        if type(stop_inside_goal) is not bool:
            raise ValueError("stop_inside_goal must be boolean")
        self.target_pull_speed = target_pull_speed
        self.vel_sigma = vel_sigma
        self.brake_fraction = brake_fraction
        self.progress_step_scale = progress_step_scale
        self.path_tolerance = path_tolerance
        self.lateral_speed_scale = lateral_speed_scale
        self.stop_inside_goal = stop_inside_goal

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        pos, vel = (_p(ctx, 'base_link', chair=True), _v(ctx, 'base_link', chair=True))
        target = ctx.tensor(TARGET_CHAIR_POSITION)
        if self.stop_inside_goal:
            distance, direction, motion_fraction = _stage3_goal(ctx)
            progress = -distance
            pull_speed = (vel[:, :2] * direction).sum(-1)
            lateral_xy = vel[:, :2] - direction * pull_speed[:, None]
            lateral_speed = torch.cat((lateral_xy, vel[:, 2:]), dim=-1).norm(dim=-1)
        else:
            progress = ((INITIAL_CHAIR_POSITION[0] - pos[:, 0]) / 1.0).clamp(0, 1)
            motion_fraction = _smooth((1 - progress) / self.brake_fraction)
            pull_speed = -vel[:, 0]
            lateral_speed = vel[:, 1:].norm(dim=-1)
        signed = ((progress - ctx.previous('progress', progress)) / self.progress_step_scale).clamp(-1, 1)
        desired = self.target_pull_speed * motion_fraction
        tracking = torch.exp(-(pull_speed - desired).square() / (2 * self.vel_sigma ** 2))
        continuity = _smooth(pull_speed.clamp_min(0) / desired.clamp_min(0.05))
        path = (1 - (pos[:, 1:] - target[1:]).norm(dim=-1) / self.path_tolerance).clamp(0, 1)
        lateral = (lateral_speed / self.lateral_speed_scale).clamp(0, 1)
        moving = (0.65 * signed + 0.2 * tracking + 0.15 * continuity) * (0.5 + 0.5 * path) - 0.2 * (1 - path) - 0.15 * lateral
        chair_stop = (1 - vel.norm(dim=-1) / VELOCITY_THRESHOLD).clamp(0, 1)
        robot_stop = (1 - _v(ctx, 'pelvis')[:, :2].norm(dim=-1) / VELOCITY_THRESHOLD).clamp(0, 1)
        stillness = 0.6 * chair_stop + 0.4 * robot_stop
        if self.stop_inside_goal:
            # Keep the best pulling reward below the reward for coming to rest.
            return torch.lerp(2 * stillness - 1, 0.75 * moving, motion_fraction).clamp(-1, 1)
        quality = (1 - (pos - target).norm(dim=-1) / self.path_tolerance).clamp(0, 1)
        stopping = 2 * quality * stillness - 1
        return torch.where(progress >= 1, stopping, moving).clamp(-1, 1)


class PulledChairStillnessReward(RewardTerm):
    def __init__(self, *, stages=(4, 5)):
        super().__init__(stages=stages, weights={'waist': -0.1, 'right_arm': -0.1, 'left_arm': -0.1, 'right_fingers': -0.1, 'left_fingers': -0.1, 'walking': -0.1})

    def __call__(self, ctx: RewardContext):
        position = ((_p(ctx, 'base_link', chair=True) - ctx.tensor(TARGET_CHAIR_POSITION)).norm(dim=-1) / 0.4).clamp(0, 1)
        chair_motion = (_v(ctx, 'base_link', chair=True).norm(dim=-1) / 0.2).clamp(0, 1)
        robot_motion = (_v(ctx, 'pelvis')[:, :2].norm(dim=-1) / 0.2).clamp(0, 1)
        return torch.maximum(position, torch.maximum(chair_motion, robot_motion))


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


class ReleaseFingersReward(StatefulRewardTerm):
    def __init__(self, *, stages=(4,), open_threshold=0.15, goal_shaping_angle=0.3, progress_scale=0.04, velocity_scale=1.5):
        super().__init__(stages=stages, weights={})
        _positive(goal_shaping_angle=goal_shaping_angle, progress_scale=progress_scale, velocity_scale=velocity_scale)
        if not math.isfinite(open_threshold) or open_threshold < 0:
            raise ValueError("open_threshold must be finite and nonnegative")
        if goal_shaping_angle <= open_threshold:
            raise ValueError("goal_shaping_angle must exceed open_threshold")
        self.open_threshold = open_threshold
        self.goal_shaping_angle = goal_shaping_angle
        self.progress_scale = progress_scale
        self.velocity_scale = velocity_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        return _release(
            ctx, ('left', 'right'), open_threshold=self.open_threshold,
            goal_shaping_angle=self.goal_shaping_angle,
            progress_scale=self.progress_scale, velocity_scale=self.velocity_scale,
        )


def _arm_pose(ctx,side,sigma=.18):
    targets = _ARM_TARGETS[side]
    error = _joints(ctx,targets)-ctx.tensor(targets.values())
    return torch.exp(-(error/sigma).square().mean(-1))


class LeftStage0ArmPoseReward(RewardTerm):
    def __init__(self, *, stages=(0,), sigma=0.18):
        super().__init__(stages=stages, weights={'left_arm': 1.0})
        _positive(sigma=sigma)
        self.sigma = sigma

    def __call__(self, ctx: RewardContext):
        return _arm_pose(ctx, 'left', self.sigma)


class RightStage0ArmPoseReward(RewardTerm):
    def __init__(self, *, stages=(0,), sigma=0.18):
        super().__init__(stages=stages, weights={'right_arm': 1.0})
        _positive(sigma=sigma)
        self.sigma = sigma

    def __call__(self, ctx: RewardContext):
        return _arm_pose(ctx, 'right', self.sigma)


class LeftHandDistanceReward(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3, 4), distance_scale=0.2):
        super().__init__(stages=stages, weights={'left_arm': 1.2})
        _positive(distance_scale=distance_scale)
        self.distance_scale = distance_scale

    def __call__(self, ctx: RewardContext):
        return torch.exp(-_distance(ctx, 'left') / self.distance_scale)


class RightHandDistanceReward(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3, 4), distance_scale=0.2):
        super().__init__(stages=stages, weights={'right_arm': 1.2})
        _positive(distance_scale=distance_scale)
        self.distance_scale = distance_scale

    def __call__(self, ctx: RewardContext):
        return torch.exp(-_distance(ctx, 'right') / self.distance_scale)


class LeftHandOrientationReward(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3, 4), error_scale=0.05):
        super().__init__(stages=stages, weights={'left_arm': 0.8})
        _positive(error_scale=error_scale)
        self.error_scale = error_scale

    def __call__(self, ctx: RewardContext):
        return torch.exp(-_orientation_error(ctx, 'left') / self.error_scale)


class RightHandOrientationReward(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3, 4), error_scale=0.05):
        super().__init__(stages=stages, weights={'right_arm': 0.8})
        _positive(error_scale=error_scale)
        self.error_scale = error_scale

    def __call__(self, ctx: RewardContext):
        return torch.exp(-_orientation_error(ctx, 'right') / self.error_scale)


class LeftArmVelocityPenalty(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3), speed_limit=1.5, full_penalty_speed=3.0):
        super().__init__(stages=stages, weights={'left_arm': -0.1})
        _positive(full_penalty_speed=full_penalty_speed)
        if not math.isfinite(speed_limit) or speed_limit < 0:
            raise ValueError("speed_limit must be finite and nonnegative")
        if full_penalty_speed <= speed_limit:
            raise ValueError("full_penalty_speed must exceed speed_limit")
        self.speed_limit = speed_limit
        self.full_penalty_speed = full_penalty_speed

    def __call__(self, ctx: RewardContext):
        return _speed_penalty(ctx, _ARM_TARGETS['left'], self.speed_limit, self.full_penalty_speed)


class RightArmVelocityPenalty(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3), speed_limit=1.5, full_penalty_speed=3.0):
        super().__init__(stages=stages, weights={'right_arm': -0.1})
        _positive(full_penalty_speed=full_penalty_speed)
        if not math.isfinite(speed_limit) or speed_limit < 0:
            raise ValueError("speed_limit must be finite and nonnegative")
        if full_penalty_speed <= speed_limit:
            raise ValueError("full_penalty_speed must exceed speed_limit")
        self.speed_limit = speed_limit
        self.full_penalty_speed = full_penalty_speed

    def __call__(self, ctx: RewardContext):
        return _speed_penalty(ctx, _ARM_TARGETS['right'], self.speed_limit, self.full_penalty_speed)


class LeftStage3HandDriftPenalty(RewardTerm):
    def __init__(self, *, stages=(3,), safe_distance=0.04, failure_distance=0.1):
        super().__init__(stages=stages, weights={'left_arm': -0.1})
        _positive(failure_distance=failure_distance)
        if not math.isfinite(safe_distance) or safe_distance < 0:
            raise ValueError("safe_distance must be finite and nonnegative")
        if failure_distance <= safe_distance:
            raise ValueError("failure_distance must exceed safe_distance")
        self.safe_distance = safe_distance
        self.failure_distance = failure_distance

    def __call__(self, ctx: RewardContext):
        return _smooth((_distance(ctx, 'left') - self.safe_distance) / (self.failure_distance - self.safe_distance))


class RightStage3HandDriftPenalty(RewardTerm):
    def __init__(self, *, stages=(3,), safe_distance=0.04, failure_distance=0.1):
        super().__init__(stages=stages, weights={'right_arm': -0.1})
        _positive(failure_distance=failure_distance)
        if not math.isfinite(safe_distance) or safe_distance < 0:
            raise ValueError("safe_distance must be finite and nonnegative")
        if failure_distance <= safe_distance:
            raise ValueError("failure_distance must exceed safe_distance")
        self.safe_distance = safe_distance
        self.failure_distance = failure_distance

    def __call__(self, ctx: RewardContext):
        return _smooth((_distance(ctx, 'right') - self.safe_distance) / (self.failure_distance - self.safe_distance))


def _open(ctx,side):
    names = [n for n in ctx.state.robot.joints.names if n.startswith(side+'_hand_')]
    q,dq = _joints(ctx,names),_joints(ctx,names,velocity=True)
    return .8*torch.exp(-q.abs().mean(-1)/.35)+.2*torch.exp(-dq.abs().mean(-1))


class LeftOpenFingersReward(RewardTerm):
    def __init__(self, *, stages=(0, 1)):
        super().__init__(stages=stages, weights={'left_fingers': 0.5})

    def __call__(self, ctx: RewardContext):
        return _open(ctx, 'left')


class RightOpenFingersReward(RewardTerm):
    def __init__(self, *, stages=(0, 1)):
        super().__init__(stages=stages, weights={'right_fingers': 0.5})

    def __call__(self, ctx: RewardContext):
        return _open(ctx, 'right')


def _stage2_fingers(ctx,side,error_scale=.25):
    targets = {k:v for k,v in STAGE2_FINGER_JOINT_TARGETS.items() if k.startswith(side+'_')}
    error = (_joints(ctx,targets)-ctx.tensor(targets.values())).abs().mean(-1)
    return torch.exp(-error/error_scale)


class LeftStage2FingerJointPositionReward(RewardTerm):
    def __init__(self, *, stages=(2, 3), error_scale=0.25):
        super().__init__(stages=stages, weights={'left_fingers': 1.0})
        _positive(error_scale=error_scale)
        self.error_scale = error_scale

    def __call__(self, ctx: RewardContext):
        return _stage2_fingers(ctx, 'left', self.error_scale)


class RightStage2FingerJointPositionReward(RewardTerm):
    def __init__(self, *, stages=(2, 3), error_scale=0.25):
        super().__init__(stages=stages, weights={'right_fingers': 1.0})
        _positive(error_scale=error_scale)
        self.error_scale = error_scale

    def __call__(self, ctx: RewardContext):
        return _stage2_fingers(ctx, 'right', self.error_scale)


class LeftReleaseFingersReward(StatefulRewardTerm):
    def __init__(self, *, stages=(4,), open_threshold=0.15, goal_shaping_angle=0.3, progress_scale=0.04, velocity_scale=1.5):
        super().__init__(stages=stages, weights={'left_fingers': 1.0})
        _positive(goal_shaping_angle=goal_shaping_angle, progress_scale=progress_scale, velocity_scale=velocity_scale)
        if not math.isfinite(open_threshold) or open_threshold < 0:
            raise ValueError("open_threshold must be finite and nonnegative")
        if goal_shaping_angle <= open_threshold:
            raise ValueError("goal_shaping_angle must exceed open_threshold")
        self.open_threshold = open_threshold
        self.goal_shaping_angle = goal_shaping_angle
        self.progress_scale = progress_scale
        self.velocity_scale = velocity_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        return _release(
            ctx, ('left',), open_threshold=self.open_threshold,
            goal_shaping_angle=self.goal_shaping_angle,
            progress_scale=self.progress_scale, velocity_scale=self.velocity_scale,
        )


class RightReleaseFingersReward(StatefulRewardTerm):
    def __init__(self, *, stages=(4,), open_threshold=0.15, goal_shaping_angle=0.3, progress_scale=0.04, velocity_scale=1.5):
        super().__init__(stages=stages, weights={'right_fingers': 1.0})
        _positive(goal_shaping_angle=goal_shaping_angle, progress_scale=progress_scale, velocity_scale=velocity_scale)
        if not math.isfinite(open_threshold) or open_threshold < 0:
            raise ValueError("open_threshold must be finite and nonnegative")
        if goal_shaping_angle <= open_threshold:
            raise ValueError("goal_shaping_angle must exceed open_threshold")
        self.open_threshold = open_threshold
        self.goal_shaping_angle = goal_shaping_angle
        self.progress_scale = progress_scale
        self.velocity_scale = velocity_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        return _release(
            ctx, ('right',), open_threshold=self.open_threshold,
            goal_shaping_angle=self.goal_shaping_angle,
            progress_scale=self.progress_scale, velocity_scale=self.velocity_scale,
        )


def _chair_still(ctx):
    stage0 = ctx.state.stage==0
    lin_scale = torch.where(stage0,.08,.20)
    ang_scale = torch.where(stage0,.30,.70)
    lin = (_v(ctx,'base_link',chair=True).norm(dim=-1)/lin_scale).clamp(0,1)
    ang = (_v(ctx,'base_link',chair=True,angular=True).norm(dim=-1)/ang_scale).clamp(0,1)
    return .7*lin+.3*ang


class KeepChairStillPenaltyWalk(RewardTerm):
    def __init__(self, *, stages=(0,)):
        super().__init__(stages=stages, weights={'walking': -1.0})

    def __call__(self, ctx: RewardContext):
        return _chair_still(ctx)


class KeepChairStillPenaltyArms(RewardTerm):
    def __init__(self, *, stages=(1,)):
        super().__init__(stages=stages, weights={'left_arm': -1.0, 'right_arm': -1.0})

    def __call__(self, ctx: RewardContext):
        return _chair_still(ctx)


class MultiPolicyStageCompletionReward(RewardTerm):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages, weights={})

    def __call__(self, ctx: RewardContext):
        return ctx.checks.get('success', ctx.zeros()).to(ctx.state.robot.joints.position.dtype)


# Local PolicyDeltaAction from the original separate-policy wrapper.
def _local_delta(ctx,group,scale):
    names = (('vx','vy','yaw_rate') if group=='walking' else
             tuple(n for n in UPPER_JOINT_NAMES if n.startswith('waist_')) if group=='waist' else
             tuple(n for n in UPPER_JOINT_NAMES if n.startswith(group.split('_')[0]+'_') and
                   (('_hand_' in n) == group.endswith('fingers'))))
    ids = ctx.indices(UPPER_JOINT_NAMES+('vx','vy','yaw_rate'),names)
    return ((ctx.actions[:,ids]-ctx.previous_actions[:,ids]).abs().mean(-1)/scale).clamp(0,1)


class PolicyDeltaAction_waist(RewardTerm):
    def __init__(self, *, stages=None, scale=0.25):
        super().__init__(stages=stages, weights={'waist': -0.2})
        _positive(scale=scale)
        self.scale = scale

    def __call__(self, ctx: RewardContext):
        return _local_delta(ctx, 'waist', self.scale)


class PolicyDeltaAction_right_arm(RewardTerm):
    def __init__(self, *, stages=None, scale=0.35):
        super().__init__(stages=stages, weights={'right_arm': -0.02})
        _positive(scale=scale)
        self.scale = scale

    def __call__(self, ctx: RewardContext):
        return _local_delta(ctx, 'right_arm', self.scale)


class PolicyDeltaAction_left_arm(RewardTerm):
    def __init__(self, *, stages=None, scale=0.35):
        super().__init__(stages=stages, weights={'left_arm': -0.02})
        _positive(scale=scale)
        self.scale = scale

    def __call__(self, ctx: RewardContext):
        return _local_delta(ctx, 'left_arm', self.scale)


class PolicyDeltaAction_right_fingers(RewardTerm):
    def __init__(self, *, stages=None, scale=0.35):
        super().__init__(stages=stages, weights={'right_fingers': -0.01})
        _positive(scale=scale)
        self.scale = scale

    def __call__(self, ctx: RewardContext):
        return _local_delta(ctx, 'right_fingers', self.scale)


class PolicyDeltaAction_left_fingers(RewardTerm):
    def __init__(self, *, stages=None, scale=0.35):
        super().__init__(stages=stages, weights={'left_fingers': -0.01})
        _positive(scale=scale)
        self.scale = scale

    def __call__(self, ctx: RewardContext):
        return _local_delta(ctx, 'left_fingers', self.scale)


class PolicyDeltaAction_walking(RewardTerm):
    def __init__(self, *, stages=None, scale=0.15):
        super().__init__(stages=stages, weights={'walking': -0.1})
        _positive(scale=scale)
        self.scale = scale

    def __call__(self, ctx: RewardContext):
        return _local_delta(ctx, 'walking', self.scale)


# Optional terms from the attachment: no default weights in the separate task.
class DeltaActionRateCfg(RewardTerm):
    def __init__(self, *, stages=None, scale=0.35):
        super().__init__(stages=stages, weights={}, joint_targets=True)
        _positive(scale=scale)
        self.scale = scale

    def __call__(self, ctx: RewardContext):
        names = tuple((n for n in UPPER_JOINT_NAMES if '_hand_' not in n))
        if 'joint_targets' in ctx.checks:
            ids = ctx.indices(ctx.state.robot.joints.names, names)
            delta = ctx.checks['joint_targets'][:, ids] - ctx.checks['previous_joint_targets'][:, ids]
            return (delta.abs().mean(-1) / self.scale).clamp(0, 1)
        ids = ctx.indices(UPPER_JOINT_NAMES + ('vx', 'vy', 'yaw_rate'), names)
        return ((ctx.actions[:, ids] - ctx.previous_actions[:, ids]).abs().mean(-1) / self.scale).clamp(0, 1)


class DoFVelocityAccelerationCfg(StatefulRewardTerm):
    def __init__(self, *, stages=None, vel_scale=6.0, acc_scale=8.0):
        super().__init__(stages=stages, weights={})
        _positive(vel_scale=vel_scale, acc_scale=acc_scale)
        self.vel_scale = vel_scale
        self.acc_scale = acc_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        names = tuple((n for n in ctx.state.robot.joints.names if not any((t in n for t in ('hip', 'knee', 'ankle', 'hand')))))
        velocity = _joints(ctx, names, velocity=True)
        previous = _joints(ctx, names, velocity=True, state=ctx.previous_state) if ctx.previous_state is not None else ctx.previous('velocity', velocity)
        return 0.7 * (velocity.abs().mean(-1) / self.vel_scale).clamp(0, 1) + 0.3 * ((velocity - previous).abs().mean(-1) / self.acc_scale).clamp(0, 1)


class LocomotionCommandPenalty(RewardTerm):
    def __init__(self, *, stages=(0, 1, 2, 3, 4, 5), stop_radius=0.45):
        super().__init__(stages=stages, weights={})
        _positive(stop_radius=stop_radius)
        self.stop_radius = stop_radius

    def __call__(self, ctx: RewardContext):
        command, previous = (ctx.actions[:, -3:], ctx.previous_actions[:, -3:])
        smooth = ((command - previous).abs() / ctx.tensor((0.08, 0.06, 0.15))).clamp(0, 1).mean(-1)
        stop = (command.abs() / ctx.tensor((0.5, 0.3, 0.8))).clamp(0, 1).mean(-1)
        chair = _p(ctx, 'base_link', chair=True)
        final = chair[:, :2] + CHAIR_FINAL_DISTANCE * _chair_back(_q(ctx, 'base_link', chair=True))
        near = (_p(ctx, 'pelvis')[:, :2] - final).norm(dim=-1) < self.stop_radius
        pulled = (chair - ctx.tensor(TARGET_CHAIR_POSITION)).norm(dim=-1) < 0.2
        stage = ctx.state.stage
        gate = (stage == 1) | (stage == 2) | (stage == 4) | (stage == 5) | (stage == 0) & near | (stage == 3) & pulled
        return torch.where(gate, 0.25 * smooth + 0.75 * stop, smooth).clamp(0, 1)


class UpperBodyCenterOfMassPenalty(CenteredUpperBodyCOMReward):
    def __init__(self, *, stages=None, root_link='torso_link', reference_link='pelvis'):
        super().__init__(stages=stages, root_link=root_link, reference_link=reference_link)
        self.weights = {}

    def __call__(self, ctx: RewardContext):
        normalized = torch.relu(self.com_error(ctx).norm(dim=-1) - 0.05) / 0.1
        return torch.nan_to_num(normalized.square() / (1 + normalized.square()), nan=1.0, posinf=1.0)


class Stage0ArmPos(RewardTerm):
    def __init__(self, *, stages=(0,), arm_sigma=0.18, finger_sigma=0.25):
        super().__init__(stages=stages, weights={})
        _positive(arm_sigma=arm_sigma, finger_sigma=finger_sigma)
        self.arm_sigma = arm_sigma
        self.finger_sigma = finger_sigma

    def __call__(self, ctx: RewardContext):
        arms = {n: 0.0 for n in UPPER_JOINT_NAMES if n.startswith('waist_')}
        arms.update(_ARM_TARGETS['left'])
        arms.update(_ARM_TARGETS['right'])
        arm_score = torch.exp(-((_joints(ctx, arms) - ctx.tensor(arms.values())) / self.arm_sigma).square().mean(-1))
        fingers = [n for n in ctx.state.robot.joints.names if '_hand_' in n]
        finger_score = torch.exp(-(_joints(ctx, fingers) / self.finger_sigma).square().mean(-1))
        return 0.9 * arm_score + 0.1 * finger_score


class Stage0ReferenceVelocityReward(ApproachAndStandReward):
    def __init__(self, *, stages=(0,), target_speed=0.5, slowdown_distance=0.1, velocity_sigma=0.25, progress_weight=0.5):
        super().__init__(
            stages=stages, target_speed=target_speed, slowdown_distance=slowdown_distance,
            velocity_sigma=velocity_sigma, progress_weight=progress_weight,
        )
        self.weights = {}

    def __call__(self, ctx: RewardContext):
        return super().__call__(ctx)


class FaceChairReward(FaceChairAllStagesReward):
    def __init__(self, *, stages=(0,), zero_reward_angle_degrees=20.0):
        super().__init__(stages=stages, zero_reward_angle_degrees=zero_reward_angle_degrees)
        self.weights = {}

    def __call__(self, ctx: RewardContext):
        return super().__call__(ctx)


class Stage1JointVelocityPenalty(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3, 4), speed_limit=1.5, full_penalty_speed=3.0):
        super().__init__(stages=stages, weights={})
        _positive(full_penalty_speed=full_penalty_speed)
        if not math.isfinite(speed_limit) or speed_limit < 0:
            raise ValueError("speed_limit must be finite and nonnegative")
        if full_penalty_speed <= speed_limit:
            raise ValueError("full_penalty_speed must exceed speed_limit")
        self.speed_limit = speed_limit
        self.full_penalty_speed = full_penalty_speed

    def __call__(self, ctx: RewardContext):
        names = [n for n in ctx.state.robot.joints.names if not any((t in n for t in ('hip', 'knee', 'ankle', 'hand')))]
        return _speed_penalty(ctx, names, self.speed_limit, self.full_penalty_speed)


class Stage1HandDistanceReward(RewardTerm):
    def __init__(self, *, stages=(1,), distance_scale=0.2):
        super().__init__(stages=stages, weights={})
        _positive(distance_scale=distance_scale)
        self.distance_scale = distance_scale

    def __call__(self, ctx: RewardContext):
        return torch.exp(-torch.maximum(_distance(ctx, 'left'), _distance(ctx, 'right')) / self.distance_scale)


class OpenGraspReward(RewardTerm):
    def __init__(self, *, stages=(0, 1), pos_scale=0.7, vel_scale=2.0):
        super().__init__(stages=stages, weights={})
        _positive(pos_scale=pos_scale, vel_scale=vel_scale)
        self.pos_scale = pos_scale
        self.vel_scale = vel_scale

    def __call__(self, ctx: RewardContext):
        names = [n for n in ctx.state.robot.joints.names if any((t in n for t in ('thumb', 'index', 'middle')))]
        pos, vel = (_joints(ctx, names), _joints(ctx, names, velocity=True))
        return 0.75 * (1 - pos.abs().mean(-1) / self.pos_scale).clamp(0, 1) + 0.25 * (1 - vel.abs().mean(-1) / self.vel_scale).clamp(0, 1)


class Stage2UpperBodyPoseRetentionReward(StatefulRewardTerm):
    def __init__(self, *, stages=(2,), position_scale=0.15):
        super().__init__(stages=stages, weights={})
        _positive(position_scale=position_scale)
        self.position_scale = position_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        names = tuple(_ARM_TARGETS['left']) + tuple(_ARM_TARGETS['right'])
        current = _joints(ctx, names)
        baseline = _joints(ctx, names, state=ctx.previous_state) if ctx.previous_state is not None else current
        reference = ctx.reference('pose', current, baseline)
        score = torch.exp(-((current - reference).abs() / self.position_scale).square())
        return 0.75 * score.amin(-1) + 0.25 * score.mean(-1)


class HandTargetStillnessReward(StatefulRewardTerm):
    def __init__(self, *, stages=(1,), target_distance=0.05, release_distance=0.12, calm_speed=0.1, progress_scale=0.01):
        super().__init__(stages=stages, weights={})
        _positive(target_distance=target_distance, release_distance=release_distance, calm_speed=calm_speed, progress_scale=progress_scale)
        if release_distance <= target_distance:
            raise ValueError("release_distance must exceed target_distance")
        self.target_distance = target_distance
        self.release_distance = release_distance
        self.calm_speed = calm_speed
        self.progress_scale = progress_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        distance = torch.maximum(_distance(ctx, 'left'), _distance(ctx, 'right'))
        speed = torch.maximum(_v(ctx, 'left_endeffector').norm(dim=-1), _v(ctx, 'endeffector').norm(dim=-1))
        progress = ((ctx.previous('distance', distance) - distance) / self.progress_scale).clamp(-1, 1)
        reached = ctx.previous('reached', (distance <= self.target_distance).to(distance.dtype))
        reached = (reached > 0) | (distance <= self.target_distance)
        if ctx.memory is not None:
            ctx.memory.values[ctx.term_name, 'reached'].copy_(reached.to(distance.dtype))
        hold = _smooth((self.release_distance - distance) / (self.release_distance - self.target_distance))
        calm = (1 - speed / self.calm_speed).clamp(0, 1)
        leave = -((distance - self.target_distance) / (self.release_distance - self.target_distance)).clamp(0, 1)
        return torch.where(reached, torch.where(distance <= self.release_distance, (hold * calm).clamp_min(0).sqrt(), leave), 0.35 * progress).clamp(-1, 1)


class PreciseHandTargetReward(RewardTerm):
    def __init__(self, *, stages=(1, 2)):
        super().__init__(stages=stages, weights={})

    def __call__(self, ctx: RewardContext):
        distances = torch.stack((_distance(ctx, 'left'), _distance(ctx, 'right')), dim=-1)
        proximity = 1 / (1 + (distances / 0.02).pow(4))
        distance = distances.amax(-1)
        position = 0.4 * (0.1 * proximity.mean(-1) + 0.9 * proximity.amin(-1)) + 0.6 * _smooth((0.05 - distance) / (0.05 - 0.02))
        errors = torch.maximum(_orientation_error(ctx, 'left'), _orientation_error(ctx, 'right'))
        orientation = _smooth((0.05 - errors) / (0.05 - 0.02))
        speed = torch.maximum(
            (_v(ctx, 'left_endeffector') - _v(ctx, 'target_hand_left', chair=True)).norm(dim=-1),
            (_v(ctx, 'endeffector') - _v(ctx, 'target_hand_right', chair=True)).norm(dim=-1),
        )
        stillness = _smooth((0.3 - speed) / (0.3 - 0.1))
        offsets = torch.stack((_p(ctx, 'left_endeffector') - _p(ctx, 'target_hand_left', chair=True), _p(ctx, 'endeffector') - _p(ctx, 'target_hand_right', chair=True)), dim=1)
        z = offsets[:, :, 2]
        below = _smooth((z + 0.04) / 0.02)
        above = torch.exp(-((z - 0.02).clamp_min(0) / 0.04).square())
        xy = 1 / (1 + offsets[:, :, :2].square().sum(-1) / 0.1 ** 2)
        height = 0.5 * (below * above * xy).amin(-1) * (ctx.state.stage == 1)
        return position * (0.1 + 0.9 * orientation) * (0.2 + 0.8 * stillness) * (distance <= 0.05) * (1 + height)


def _closure(ctx,sides):
    targets = {k:v for side in sides for k,v in _FINGER_TARGETS[side].items()}
    q = _joints(ctx,targets)
    goal = ctx.tensor(targets.values())
    return (1-(q-goal).abs()/goal.abs().clamp_min(.1)).clamp(0,1),q,goal,targets


class CloseGraspReward(StatefulRewardTerm):
    def __init__(self, *, stages=(2,), progress_scale=0.03, velocity_scale=1.5):
        super().__init__(stages=stages, weights={})
        _positive(progress_scale=progress_scale, velocity_scale=velocity_scale)
        self.progress_scale = progress_scale
        self.velocity_scale = velocity_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        closure, q, goal, names = _closure(ctx, ('left', 'right'))
        per_hand = closure.reshape(-1, 2, 7)
        state = 0.15 * closure.mean(-1) + 0.2 * per_hand.mean(-1).amin(-1) + 0.3 * per_hand.topk(3, dim=-1, largest=False).values.mean(-1).amin(-1) + 0.35 * closure.amin(-1)
        delta = ((closure - ctx.previous('closure', closure)) / self.progress_scale).clamp(-1, 1)
        progress = 0.5 * delta.mean(-1) + 0.3 * delta.topk(3, dim=-1, largest=False).values.mean(-1) + 0.2 * delta.amin(-1)
        motion = (((goal - q).sign() * _joints(ctx, names, velocity=True) / self.velocity_scale).clamp(-1, 1) * (1 - closure)).mean(-1)
        return (state + (1 - state) * (0.12 * progress + 0.08 * motion)).clamp(-0.2, 1)


class LeftCloseGraspReward(RewardTerm):
    def __init__(self, *, stages=(2, 3)):
        super().__init__(stages=stages, weights={})

    def __call__(self, ctx: RewardContext):
        closure, _, _, _ = _closure(ctx, ('left',))
        return 0.4 * closure.mean(-1) + 0.6 * closure.topk(3, dim=-1, largest=False).values.mean(-1)


class RightCloseGraspReward(RewardTerm):
    def __init__(self, *, stages=(2, 3)):
        super().__init__(stages=stages, weights={})

    def __call__(self, ctx: RewardContext):
        closure, _, _, _ = _closure(ctx, ('right',))
        return 0.4 * closure.mean(-1) + 0.6 * closure.topk(3, dim=-1, largest=False).values.mean(-1)


class ArmDownReward(StatefulRewardTerm):
    def __init__(self, *, stages=(5,), rest_threshold=0.35, goal_shaping_angle=0.55, progress_scale=0.035, velocity_scale=1.2):
        super().__init__(stages=stages, weights={})
        _positive(goal_shaping_angle=goal_shaping_angle, progress_scale=progress_scale, velocity_scale=velocity_scale)
        if not math.isfinite(rest_threshold) or rest_threshold < 0:
            raise ValueError("rest_threshold must be finite and nonnegative")
        if goal_shaping_angle <= rest_threshold:
            raise ValueError("goal_shaping_angle must exceed rest_threshold")
        self.rest_threshold = rest_threshold
        self.goal_shaping_angle = goal_shaping_angle
        self.progress_scale = progress_scale
        self.velocity_scale = velocity_scale

    def __call__(self, ctx: RewardContext):
        ctx = self.context(ctx)
        targets = {
            f'{side}_{joint}_joint': scale
            for joint, scale in (('shoulder_pitch', 2.5), ('shoulder_roll', 1.5),
                                 ('shoulder_yaw', 1.5), ('elbow', 2.0))
            for side in ('left', 'right')
        }
        q = _joints(ctx, targets)
        rest = (1 - q.abs() / ctx.tensor(targets.values())).clamp(0, 1)
        delta = ((rest - ctx.previous('rest', rest)) / self.progress_scale).clamp(-1, 1)
        progress = 0.6 * delta.mean(-1) + 0.4 * delta.topk(4, dim=-1, largest=False).values.mean(-1)
        motion = ((-q.sign() * _joints(ctx, targets, velocity=True) / self.velocity_scale).clamp(-1, 1) * (1 - rest)).mean(-1)
        goal = _smooth((self.goal_shaping_angle - q.abs().amax(-1)) / (self.goal_shaping_angle - self.rest_threshold))
        return (0.55 * progress + 0.25 * motion + 0.2 * goal).clamp(-1, 1)


class KeepFingersOpenPenalty(RewardTerm):
    def __init__(self, *, stages=(5,), open_threshold=0.15, closed_angle=0.5):
        super().__init__(stages=stages, weights={})
        _positive(closed_angle=closed_angle)
        if not math.isfinite(open_threshold) or open_threshold < 0:
            raise ValueError("open_threshold must be finite and nonnegative")
        if closed_angle <= open_threshold:
            raise ValueError("closed_angle must exceed open_threshold")
        self.open_threshold = open_threshold
        self.closed_angle = closed_angle

    def __call__(self, ctx: RewardContext):
        names = [n for n in ctx.state.robot.joints.names if any((t in n for t in ('thumb', 'index', 'middle')))]
        return _smooth((_joints(ctx, names).abs().amax(-1) - self.open_threshold) / (self.closed_angle - self.open_threshold))


class ContinuousStageReward(RewardTerm):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages, weights={})

    def __call__(self, ctx: RewardContext):
        return ctx.state.stage.to(ctx.state.robot.position.dtype)


class StageProgressCfg(MultiPolicyStageCompletionReward):
    def __init__(self, *, stages=None):
        super().__init__(stages=stages)

    def __call__(self, ctx: RewardContext):
        return super().__call__(ctx) * ctx.state.stage.to(ctx.state.robot.position.dtype)


def _tip_forces(ctx):
    if 'tip_forces' in ctx.cache:
        return ctx.cache['tip_forces']
    contact = ctx.state.robot.contacts
    result = ctx.state.robot.position.new_zeros((ctx.state.num_envs, 6))
    if contact is not None and contact.link_a.shape[1]:
        key = ('tip_contact_layout', contact.robot_link_names,
               contact.robot_link_ids, contact.chair_link_ids)
        if key not in ctx.static_cache:
            ids, groups = [], []
            for group, (side, tip) in enumerate(
                (side, tip) for side in ('left', 'right')
                for tip in ('thumb_2', 'index_1', 'middle_1')
            ):
                for name, link_id in zip(contact.robot_link_names, contact.robot_link_ids):
                    if name.startswith(side + '_hand_') and tip in name:
                        ids.append(link_id)
                        groups.append(group)
            ctx.static_cache[key] = tuple(
                torch.tensor(values, dtype=torch.long, device=result.device)
                for values in (ids, groups, contact.chair_link_ids)
            )
        ids, groups, chair_ids = ctx.static_cache[key]
        if ids.numel():
            a, b = contact.link_a, contact.link_b
            a_chair, b_chair = torch.isin(a, chair_ids), torch.isin(b, chair_ids)
            pair = ((a[..., None] == ids) & b_chair[..., None]
                    | (b[..., None] == ids) & a_chair[..., None])
            magnitude = contact.force.norm(dim=-1)
            per_link = torch.where(pair & contact.valid[..., None],
                                   magnitude[..., None], 0.).amax(dim=1)
            result.scatter_reduce_(1, groups.expand(result.shape[0], -1),
                                   per_link, reduce='amax', include_self=True)
    ctx.cache['tip_forces'] = result
    return result


class GraspForceReward(RewardTerm):
    def __init__(self, *, stages=(2,), force_threshold=0.5):
        super().__init__(stages=stages, weights={}, contacts=True)
        _positive(force_threshold=force_threshold)
        self.force_threshold = force_threshold

    def __call__(self, ctx: RewardContext):
        score = (_tip_forces(ctx) / self.force_threshold).clamp(0, 1).sqrt()
        ranked = score.reshape(-1, 2, 3).sort(dim=-1, descending=True).values
        return 0.25 * score.mean(-1) + 0.75 * ranked[:, :, 1].amin(-1)


class MaintainAnyGraspReward(RewardTerm):
    def __init__(self, *, stages=(3,), robust_force=1.0):
        super().__init__(stages=stages, weights={}, contacts=True)
        _positive(robust_force=robust_force)
        self.robust_force = robust_force

    def __call__(self, ctx: RewardContext):
        score = (_tip_forces(ctx) / self.robust_force).clamp(0, 1).sqrt().reshape(-1, 2, 3)
        return (0.75 * score.amax(-1).amin(-1) + 0.25 * score.mean(-1).amin(-1)).clamp(0, 1) - 1


class LeftGraspForceReward(RewardTerm):
    def __init__(self, *, stages=(2, 3), force_threshold=0.5):
        super().__init__(stages=stages, weights={}, contacts=True)
        _positive(force_threshold=force_threshold)
        self.force_threshold = force_threshold

    def __call__(self, ctx: RewardContext):
        return (_tip_forces(ctx)[:, :3] / self.force_threshold).clamp(0, 1).sqrt().sort(dim=-1, descending=True).values[:, 1]


class RightGraspForceReward(RewardTerm):
    def __init__(self, *, stages=(2, 3), force_threshold=0.5):
        super().__init__(stages=stages, weights={}, contacts=True)
        _positive(force_threshold=force_threshold)
        self.force_threshold = force_threshold

    def __call__(self, ctx: RewardContext):
        return (_tip_forces(ctx)[:, 3:] / self.force_threshold).clamp(0, 1).sqrt().sort(dim=-1, descending=True).values[:, 1]


_JOINT_LIMITS = {name: JOINT_LIMITS[name] for name in UPPER_JOINT_NAMES if '_hand_' not in name}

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


class DofPositionLimitsCfg(RewardTerm):
    def __init__(self, *, stages=None, limit_buffer=0.05):
        super().__init__(stages=stages, weights={})
        if not math.isfinite(limit_buffer) or limit_buffer < 0:
            raise ValueError("limit_buffer must be finite and nonnegative")
        self.limit_buffer = limit_buffer

    def __call__(self, ctx: RewardContext):
        return _limit_penalty(ctx, _JOINT_LIMITS, self.limit_buffer, 0.25)


class HumanlyDofLimitCfg(RewardTerm):
    def __init__(self, *, stages=None, limit_buffer=0.05):
        super().__init__(stages=stages, weights={})
        if not math.isfinite(limit_buffer) or limit_buffer < 0:
            raise ValueError("limit_buffer must be finite and nonnegative")
        self.limit_buffer = limit_buffer

    def __call__(self, ctx: RewardContext):
        return _limit_penalty(ctx, _HUMAN_LIMITS, self.limit_buffer, 0.2)


class ArmRestingPosePenaltyCfg(RewardTerm):
    def __init__(self, *, stages=(0,)):
        super().__init__(stages=stages, weights={})

    def __call__(self, ctx: RewardContext):
        return _limit_penalty(ctx, _RESTING_LIMITS, 0.0, 0.25)
