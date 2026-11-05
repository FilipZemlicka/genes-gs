"""Reusable reward context, task metadata discovery and weighted stage masks."""
from dataclasses import dataclass, field, replace
from collections.abc import Mapping
from math import isfinite

import torch
from core import SceneState
from utils.reward_state import RewardHistory


def reward_term(*, name=None, stages=None, weights=None, contacts=False, joint_targets=False):
    """Attach task defaults without a shared registry or wrapping the formula.

    YAML may override a term's stages/params and each policy's weight map.
    """
    def decorate(function):
        function.reward_definition = dict(name=name, stages=stages, weights=dict(weights or {}),
                                         contacts=contacts,joint_targets=joint_targets)
        return function
    return decorate


@dataclass(frozen=True)
class RewardContext:
    state: SceneState                 # completed physics step BEFORE transition/reset
    actions: torch.Tensor             # applied [N, 34] actions
    previous_actions: torch.Tensor    # preceding step's [N, 34] actions
    checks: Mapping                   # success, term, timed_out, task_success, ...
    previous_state: SceneState | None = None
    memory: RewardHistory | None = None
    active: torch.Tensor | None = None
    term_name: str = ""
    cache: dict = field(default_factory=dict)
    static_cache: dict = field(default_factory=dict)

    def zeros(self):
        return self.state.robot.position.new_zeros(self.state.num_envs)

    def previous(self, key, current):
        if self.memory is None:
            return current
        return self.memory.previous((self.term_name,key),current,self.active)

    def reference(self, key, current, baseline=None):
        if self.memory is None:
            return current if baseline is None else baseline
        return self.memory.reference((self.term_name,key),current,self.active,baseline)

    def tensor(self, values):
        values = tuple(values)
        key = ("tensor",values,self.state.robot.position.dtype)
        if key not in self.static_cache:
            self.static_cache[key] = self.state.robot.position.new_tensor(values)
        return self.static_cache[key]

    def indices(self, names, selected):
        selected = tuple(selected)
        key = ("indices",names,selected)
        if key not in self.static_cache:
            missing = [name for name in selected if name not in names]
            if missing:
                raise ValueError(f"Reward requires missing joints: {missing}")
            self.static_cache[key] = torch.tensor([names.index(name) for name in selected],dtype=torch.long,device=self.state.robot.position.device)
        return self.static_cache[key]


class RewardManager:
    """Compute each selected term once, then sum weighted terms per policy."""
    def __init__(self, config, num_stages, device, *, task_module):
        self.device = torch.device(device)
        self.memory = RewardHistory()
        self._last_context = None
        self._last_result = None
        self.last_components = {}
        self.static_cache = {}
        functions, definitions = {}, {}
        default_weights = {policy: {} for policy in config["policies"]}
        for attribute, function in vars(task_module).items():
            metadata = getattr(function, "reward_definition", None)
            if not callable(function) or metadata is None:
                continue
            name = metadata["name"] or attribute
            if name in definitions:
                raise ValueError(f"Duplicate task reward name {name!r}")
            functions[attribute] = function
            definitions[name] = dict(function=attribute, stages=metadata["stages"])
            for policy, weight in metadata["weights"].items():
                if policy not in default_weights:
                    raise ValueError(f"{name}: unknown policy {policy!r} in task reward weights")
                default_weights[policy][name] = weight
        overrides = config.get("reward_terms", {})
        if not isinstance(overrides, Mapping):
            raise ValueError("reward_terms must be a mapping")
        for name, spec in overrides.items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"{name}: reward definition must be a mapping")
            definitions[name] = {**definitions.get(name, {}), **spec}
        self.weights = {}
        used = set()
        for policy, cfg in config["policies"].items():
            weights = cfg.get("rewards", default_weights[policy])
            if not isinstance(weights, Mapping):
                raise ValueError(f"{policy}.rewards must map reward names to weights")
            self.weights[policy] = {}
            for name, weight in weights.items():
                if name not in definitions:
                    raise ValueError(f"{policy}: unknown reward term {name!r}")
                if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight):
                    raise ValueError(f"{policy}.{name}: weight must be finite")
                if weight != 0:
                    self.weights[policy][name] = weight
                    used.add(name)
        self.terms = {}
        self.requires_contacts = False
        self.requires_joint_targets = False
        for name, spec in definitions.items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"{name}: reward definition must be a mapping")
            function = functions.get(spec.get("function", name))
            if function is None:
                raise ValueError(f"{name}: unknown reward function")
            stages = spec.get("stages", function.reward_definition["stages"])
            if stages is not None and (not isinstance(stages, (list, tuple)) or
                any(type(stage) is not int or not 0 <= stage < num_stages for stage in stages)):
                raise ValueError(f"{name}: stages must be null or valid stage indices")
            params = spec.get("params", {})
            if not isinstance(params, Mapping):
                raise ValueError(f"{name}: params must be a mapping")
            active = torch.ones(num_stages, dtype=torch.bool, device=self.device) if stages is None else torch.zeros(num_stages, dtype=torch.bool, device=self.device)
            if stages:
                active[list(stages)] = True
            if name in used:
                self.terms[name] = (function, active, dict(params))
                self.requires_contacts |= function.reward_definition.get("contacts",False)
                self.requires_joint_targets |= function.reward_definition.get("joint_targets",False)

    @torch.no_grad()
    def compute(self, context: RewardContext):
        if (self._last_context is not None and self._last_context.state is context.state
            and self._last_context.actions is context.actions and self._last_context.checks is context.checks):
            return self._last_result
        state = context.state
        self.memory.prepare(state,context.checks.get("reward_generation"))
        components = {}
        finite = torch.ones(state.num_envs,dtype=torch.bool,device=self.device)
        for name, (function, active, params) in self.terms.items():
            local = replace(context,memory=self.memory,active=active[state.stage],term_name=name,
                            static_cache=self.static_cache)
            value = function(local, **params)
            if not isinstance(value, torch.Tensor) or value.shape != (state.num_envs,) or value.device != self.device or not value.is_floating_point():
                raise ValueError(f"{name}: reward must be a finite floating tensor [num_envs] on {self.device}")
            components[name] = torch.where(active[state.stage], value, 0.)
            finite &= torch.isfinite(value)
        if not finite.all():
            raise ValueError("Rewards must be finite floating tensors [num_envs]")
        result = {}
        for policy, weights in self.weights.items():
            total = context.zeros()
            for name, weight in weights.items():
                total = total + weight*components[name]
            result[policy] = total
        self.last_components = components
        self._last_context, self._last_result = context,result
        return result

    def __call__(self, env):
        info = env.last_step_info
        if "reward_state" not in info:
            raise RuntimeError("Compute rewards after ChairmanEnv.step(), before another reset")
        return self.compute(RewardContext(info["reward_state"], info["actions"],
                                          info["previous_actions"], info,
                                          previous_state=info.get("reward_previous_state")))
