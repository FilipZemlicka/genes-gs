"""Reusable reward context, task metadata discovery and weighted stage masks."""
from dataclasses import dataclass, field, replace
from collections.abc import Mapping
from math import isfinite

import torch
from core import SceneState
from utils.reward_state import RewardHistory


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


class RewardTerm:
    """Base for a batched reward with constructor-time stages and defaults.

    Concrete task classes implement __init__ and __call__(context) -> [N].
    Formulas return raw values; RewardManager applies stage masks and weights.
    """
    def __init__(self, *, stages=None, weights=None, contacts=False, joint_targets=False,
                 link_inertials=False):
        if stages is not None and (not isinstance(stages, (list, tuple)) or
                any(type(stage) is not int or stage < 0 for stage in stages)):
            raise ValueError("Reward stages must be null or nonnegative integer indices")
        self.stages = None if stages is None else tuple(stages)
        self.weights = dict(weights or {})
        self.requires_contacts = contacts
        self.requires_joint_targets = joint_targets
        self.requires_link_inertials = link_inertials

    def __call__(self, context: RewardContext) -> torch.Tensor:
        raise NotImplementedError


class StatefulRewardTerm(RewardTerm):
    """A reward owns its history; reset accepts env indices or a boolean mask."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.memory = RewardHistory()
        self._stage_mask = None

    def context(self, context: RewardContext) -> RewardContext:
        # The manager already prepared boundaries and bound this term's memory.
        if context.memory is self.memory:
            return context
        self.memory.prepare(context.state, context.checks.get("reward_generation"))
        if self._stage_mask is None:
            self._stage_mask = context.state.stage.new_tensor(self.stages or (), dtype=torch.long)
        active = (torch.ones_like(context.state.stage, dtype=torch.bool) if self.stages is None
                  else torch.isin(context.state.stage, self._stage_mask))
        return replace(context, memory=self.memory, active=active, term_name=type(self).__name__)

    def reset(self, env_ids=None):
        self.memory.reset(env_ids)


class RewardManager:
    """Instantiate task rewards once and aggregate batched values per policy."""
    def __init__(self, config, num_stages, device, *, task_module):
        if type(num_stages) is not int or num_stages < 1:
            raise ValueError("num_stages must be a positive integer")
        self.device = torch.empty(0, device=device).device
        self.memory = RewardHistory()  # shared boundary detection, no formula history
        self._last_context = None
        self._last_result = None
        self.last_components = {}
        self.static_cache = {}
        self._weight_matrices = {}
        classes, defaults, definitions = {}, {}, {}
        default_weights = {policy: {} for policy in config["policies"]}
        for name, cls in vars(task_module).items():
            if (not isinstance(cls, type) or cls in (RewardTerm, StatefulRewardTerm)
                    or not issubclass(cls, RewardTerm) or name.startswith("_")):
                continue
            instance = cls()
            classes[name] = cls
            defaults[name] = instance
            definitions[name] = {"class": name}
            for policy, weight in instance.weights.items():
                if policy not in default_weights:
                    raise ValueError(f"{name}: unknown policy {policy!r} in task reward weights")
                default_weights[policy][name] = weight
        overrides = config.get("reward_terms", {})
        if not isinstance(overrides, Mapping):
            raise ValueError("reward_terms must be a mapping")
        for name, spec in overrides.items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"{name}: reward definition must be a mapping")
            if set(spec) - {"class", "stages", "params"}:
                raise ValueError(f"{name}: expected class, stages or params")
            definitions[name] = {**definitions.get(name, {}), **spec}
        self.weights = {}
        used = set()
        reward_weights = config.get("reward_weights", {})
        if not isinstance(reward_weights, Mapping) or set(reward_weights) - default_weights.keys():
            raise ValueError("reward_weights must map known policies to reward weights")
        for policy, cfg in config["policies"].items():
            weights = reward_weights.get(policy, cfg.get("rewards", default_weights[policy]))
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
        masks = []
        for name, spec in definitions.items():
            cls = classes.get(spec.get("class", name))
            if cls is None:
                raise ValueError(f"{name}: unknown reward class")
            params = spec.get("params", {})
            if not isinstance(params, Mapping):
                raise ValueError(f"{name}: params must be a mapping")
            if "stages" in params:
                raise ValueError(f"{name}: put stages beside params")
            kwargs = dict(params)
            if "stages" in spec:
                kwargs["stages"] = spec["stages"]
            try:
                term = defaults[name] if not kwargs and name in defaults and classes[name] is cls else cls(**kwargs)
            except TypeError as exc:
                raise ValueError(f"{name}: invalid constructor parameters: {exc}") from exc
            if term.stages is not None and any(stage >= num_stages for stage in term.stages):
                raise ValueError(f"{name}: stages must be null or valid stage indices")
            if name in used:
                self.terms[name] = term
                active = torch.ones(num_stages, dtype=torch.bool, device=self.device) if term.stages is None else torch.zeros(num_stages, dtype=torch.bool, device=self.device)
                if term.stages:
                    active[list(term.stages)] = True
                masks.append(active)
        self._resettable_terms = tuple(term for term in self.terms.values() if callable(getattr(term, "reset", None)))
        self.requires_contacts = any(term.requires_contacts and term.stages != () for term in self.terms.values())
        self.requires_joint_targets = any(term.requires_joint_targets and term.stages != () for term in self.terms.values())
        self.requires_link_inertials = any(term.requires_link_inertials and term.stages != () for term in self.terms.values())
        self._stage_masks = torch.stack(masks) if masks else None
        self._weight_rows = [[weights.get(name, 0.) for name in self.terms] for weights in self.weights.values()]

    @torch.no_grad()
    def compute(self, context: RewardContext):
        previous = self._last_context
        if (previous is not None and previous.state is context.state
                and previous.actions is context.actions and previous.previous_actions is context.previous_actions
                and previous.checks is context.checks and previous.previous_state is context.previous_state):
            return self._last_result
        state = context.state
        changed = self.memory.prepare(state, context.checks.get("reward_generation"))
        if changed is not None:
            for term in self._resettable_terms:
                term.reset(changed)
        active = self._stage_masks[:, state.stage] if self.terms else None
        values = []
        for i, (name, term) in enumerate(self.terms.items()):
            if term.stages == ():
                value = context.zeros()
            else:
                local = replace(context, memory=getattr(term, "memory", None), active=active[i],
                                term_name=name, static_cache=self.static_cache)
                value = term(local)
            if not isinstance(value, torch.Tensor) or value.shape != (state.num_envs,) or value.device != self.device or not value.is_floating_point():
                raise ValueError(f"{name}: reward must be a finite floating tensor [num_envs] on {self.device}")
            values.append(value)
        if values:
            raw = torch.stack(values)
            if not torch.isfinite(raw).all():
                raise ValueError("Rewards must be finite floating tensors [num_envs]")
            masked = torch.where(active, raw, 0.)
            if raw.dtype not in self._weight_matrices:
                self._weight_matrices[raw.dtype] = raw.new_tensor(self._weight_rows)
            totals = self._weight_matrices[raw.dtype] @ masked
            self.last_components = dict(zip(self.terms, masked.unbind(0)))
        else:
            totals = state.robot.position.new_zeros((len(self.weights), state.num_envs))
            self.last_components = {}
        result = dict(zip(self.weights, totals.unbind(0)))
        self._last_context, self._last_result = context, result
        return result

    def reset(self, env_ids=None):
        """Clear selected histories after an explicit reset, without touching physics.

        Automatic boundaries use completed-step generation/stage metadata so the
        terminal reward is evaluated before its history is cleared.
        """
        for term in self._resettable_terms:
            term.reset(env_ids)
        self.memory.reset(env_ids)
        self._last_context = self._last_result = None
        self.last_components = {}

    def __call__(self, env):
        info = env.last_step_info
        if "reward_state" not in info:
            raise RuntimeError("Compute rewards after ChairmanEnv.step(), before another reset")
        return self.compute(RewardContext(info["reward_state"], info["actions"],
                                          info["previous_actions"], info,
                                          previous_state=info.get("reward_previous_state")))
