"""Observation/action adapter for historical ChairMan separate-PPO models.

Physics, walking, checks and resets still run in ChairmanEnv. The historical
328-vector and two local action-history frames are confined to this adapter.
"""
import torch

from env.chairman_env import ChairmanEnv, ContinuousSpace
from policy.ppo.legacy_sb3 import NAMES, read_manifest
from utils.config import read_yaml_config


def body_xy(vector, quaternion):
    w,x,y,z = quaternion.unbind(-1)
    forward = torch.stack((1-2*(y*y+z*z),2*(x*y+w*z)),-1)
    forward = forward/forward.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    left = torch.stack((-forward[:,1],forward[:,0]),-1)
    return torch.stack(((vector[:,:2]*forward).sum(-1),(vector[:,:2]*left).sum(-1)),-1)


def orientation_error(current, target):
    cw,cx,cy,cz = torch.nn.functional.normalize(current,dim=-1).unbind(-1)
    tw,tx,ty,tz = torch.nn.functional.normalize(target,dim=-1).unbind(-1)
    ew = cw*tw+cx*tx+cy*ty+cz*tz
    xyz = torch.stack((cw*tx-cx*tw-cy*tz+cz*ty,
                       cw*ty+cx*tz-cy*tw-cz*tx,
                       cw*tz-cx*ty+cy*tx-cz*tw),-1)
    return xyz*torch.where(ew<0,-1.,1.)[:,None]


class LegacyChairmanEnv(ChairmanEnv):
    def __init__(self, scenario, *, legacy_directory, legacy_profile="chairman/policies/legacy_sb3", **kwargs):
        super().__init__(scenario,**kwargs)
        try:
            self.profile = read_yaml_config(legacy_profile)
            if (self.profile["activation"]!="tanh" or self.profile["action_output"]!="absolute_clipped"
                or self.profile["action_history_length"]!=2):
                raise ValueError("Legacy ABI requires Tanh, absolute clipped actions and two history frames")
            self.manifest = read_manifest(legacy_directory)
            self.include_contacts = True
            # Historical MetaSim observations used native scalar-DOF order,
            # regardless of the joint order used to configure action limits.
            native = getattr(self.sim,"robot",None)
            names = (tuple(j.name for j in native.joints if len(j.dofs_idx_local)==1)
                     if native is not None else tuple(self.profile["joint_order"]))
            if len(names)!=43 or set(names)!=set(self.state.robot.joints.names):
                raise ValueError("Legacy observation requires all 43 native G1 scalar joints")
            self.legacy_joint_order = names
            self._legacy_joints = self._indices({n:i for i,n in enumerate(self.state.robot.joints.names)},names)
            self._legacy_links = self._indices({n:i for i,n in enumerate(self.state.robot.links.names)},
                                                self.profile["body_links"])
            aliases = dict(zip(("walk_vx","walk_vy","walk_yaw_rate"),("vx","vy","yaw_rate")))
            self.legacy_action_indices, self.legacy_observation_indices, self.action_history = {},{},{}
            groups, cursor = {},0
            for name,size in self.profile["physical_groups"].items():
                groups[name] = list(range(cursor,cursor+size))
                cursor += size
            for name,parts in self.profile["composite_groups"].items():
                groups[name] = [i for key,start,end in parts for i in groups[key][start:end]]
            groups["all"] = list(range(cursor))
            self.legacy_observation_groups = groups
            owners = []
            for name in NAMES:
                spec = self.manifest["policies"][name]
                indices = self._indices({n:i for i,n in enumerate(self.action_names)},
                                        [aliases.get(n,n) for n in spec["action_names"]])
                self.legacy_action_indices[name] = indices
                owners.extend(indices.tolist())
                selected = list(dict.fromkeys(i for g in spec["observation_groups"]
                            if g!="previous_policy_actions" for i in groups[g]))
                history = "previous_policy_actions" in spec["observation_groups"]
                if (selected!=spec["observation_indices"] or history!=spec["uses_action_history"]
                    or len(selected)+int(history)*2*len(indices)!=spec["observation_dim"]):
                    raise ValueError(f"Manifest observation layout mismatch for {name}")
                self.legacy_observation_indices[name] = torch.tensor(selected,device=self.device)
                self.action_history[name] = torch.zeros(self.num_envs,2,len(indices),device=self.device)
            if sorted(owners)!=list(range(self.num_actions)):
                raise ValueError("Legacy policies must partition all 34 actions exactly once")
            low,high = self.action_space.low.clone(),self.action_space.high.clone()
            for i,name in enumerate(self.action_names[:31]):
                low[i],high[i] = self.profile["joint_limits"][name]
            self.action_space = ContinuousSpace((self.num_actions,),low,high)
            self.num_observations = cursor
            self.observation_slices = {name:slice(ids[0],ids[-1]+1)
                                      for name,ids in groups.items() if name in self.profile["physical_groups"]}
            self.observation_space = ContinuousSpace((cursor,),low.new_full((cursor,),-torch.inf),
                                                     low.new_full((cursor,),torch.inf))
            self._legacy_velocity_state = None
            self._legacy_velocity = None
            self.state = self.sim.get_state(include_contacts=True)
        except BaseException:
            self.close()
            raise

    def _velocities(self):
        if self._legacy_velocity_state is not self.state:
            # The old handler exported Genesis' solver-origin velocities without
            # the user-origin correction applied by the new typed LinkState.
            # Cache this historical feedback alongside the immutable SceneState.
            native = getattr(self.sim,"robot",None)
            robot = (native.get_links_vel().detach().clone() if native is not None
                     else self.state.robot.links.linear_velocity)
            native_chair = getattr(self.sim,"assets",{}).get("chair")
            chair = (native_chair.get_links_vel().detach().clone() if native_chair is not None
                     else self.state.assets["chair"].links.linear_velocity)
            self._legacy_velocity = robot,chair
            self._legacy_velocity_state = self.state
        return self._legacy_velocity

    def get_observations(self):
        state = self.state
        robot,chair = state.robot.links,state.assets["chair"].links
        ri,ci = robot.names.index,chair.names.index
        pelvis = ri("pelvis")
        position,quaternion = robot.position[:,pelvis],robot.quaternion[:,pelvis]
        chair_pos,chair_quat = chair.position[:,ci("base_link")],chair.quaternion[:,ci("base_link")]
        rv,cv = self._velocities()
        vector = chair_pos-position
        w,x,y,z = chair_quat.unbind(-1)
        back = torch.stack((2*(x*y-w*z),1-2*(x*x+z*z)),-1)
        back = back/back.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        staging = chair_pos[:,:2]+1.50*back-position[:,:2]
        final = chair_pos[:,:2]+.65*back-position[:,:2]
        targets,orientations,velocities,errors = [],[],[],[]
        for ee,target in (("left_endeffector","target_hand_left"),("endeffector","target_hand_right")):
            hand,target_id = ri(ee),ci(target)
            delta = chair.position[:,target_id]-robot.position[:,hand]
            targets.append(torch.cat((body_xy(delta,quaternion),delta[:,2:3]),-1))
            orientations.append(orientation_error(robot.quaternion[:,hand],chair.quaternion[:,target_id]))
            velocity = rv[:,hand]
            velocities.append(torch.cat((body_xy(velocity,quaternion),velocity[:,2:3]),-1))
            errors.append(delta.norm(dim=-1,keepdim=True))
        # This helper shares the exact physical force reduction used by rewards.
        from task.chairman.rewards import _tip_forces
        from types import SimpleNamespace
        forces = (_tip_forces(SimpleNamespace(state=state,cache={}))/2).clamp(0,1)
        bodies = torch.cat((robot.position,robot.quaternion),-1).index_select(1,self._legacy_links).flatten(1)
        result = torch.cat((state.robot.joints.position.index_select(1,self._legacy_joints),bodies,
            rv[:,pelvis],robot.angular_velocity[:,pelvis],chair_pos,cv[:,ci("base_link")],vector,
            body_xy(vector,quaternion),vector[:,:2].norm(dim=-1,keepdim=True),final.norm(dim=-1,keepdim=True),
            body_xy(staging,quaternion),body_xy(final,quaternion),body_xy(back,quaternion),
            *targets,*orientations,*velocities,forces,self.previous_action[:,-3:],
            torch.nn.functional.one_hot(state.stage.clamp(0,6),7).float(),*errors),-1)
        if result.shape!=(self.num_envs,328):
            raise RuntimeError(f"Historical full observation must be [N,328], got {result.shape}")
        return result

    def policy_observations(self, full):
        result = {}
        for name,ids in self.legacy_observation_indices.items():
            value = full.index_select(1,ids)
            if self.manifest["policies"][name]["uses_action_history"]:
                value = torch.cat((value,self.action_history[name].flatten(1)),-1)
            result[name] = value
        return result

    def reset(self, scene=None, *, env_ids=None, stage0_only=False):
        obs = super().reset(scene,env_ids=env_ids,stage0_only=stage0_only)
        for history in self.action_history.values():
            if env_ids is None:
                history.zero_()
            else:
                history[env_ids] = 0
        return obs

    def step(self, actions):
        obs = super().step(actions)
        applied = self.last_step_info["actions"]
        for name,ids in self.legacy_action_indices.items():
            history = self.action_history[name]
            history[:,1].copy_(history[:,0])
            history[:,0].copy_(applied[:,ids])
            history[self.last_step_info["done"]] = 0
        return obs
