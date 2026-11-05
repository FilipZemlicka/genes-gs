"""Per-environment checker memory, isolated from immutable simulator snapshots."""
from math import ceil
import torch


class CheckerContext:
    def __init__(self, num_envs, device, control_dt=.02):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.control_dt = control_dt
        self.counters = {}
        self.failures = {}
        self._cache = {}
        self._state = None
        self._processed = set()
        self._stage = torch.full((num_envs,),-1,dtype=torch.long,device=self.device)
        self._elapsed = torch.full((num_envs,),-1.,dtype=torch.float64,device=self.device)

    def prepare(self, state):
        if self._state is state:
            return
        changed = (state.stage != self._stage) | (state.stage_elapsed < self._elapsed)
        for counter in self.counters.values():
            counter.masked_fill_(changed,0)
        self._stage.copy_(state.stage)
        self._elapsed.copy_(state.stage_elapsed)
        self._state = state
        self._processed.clear()
        for mask in self.failures.values():
            mask.zero_()

    def reset(self, env_ids):
        for counter in self.counters.values():
            counter[env_ids] = 0
        self._stage[env_ids] = -1
        # Keep the completed-step failure diagnostics until the next prepare().
        self._state = None

    def held(self, name, idx, condition, *, steps=None, seconds=None):
        required = steps if steps is not None else max(1,ceil(seconds/self.control_dt))
        if name not in self.counters:
            self.counters[name] = torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        counter = self.counters[name]
        if name not in self._processed:
            counter[idx] = torch.where(condition,counter[idx]+1,0)
            self._processed.add(name)
        return counter[idx] >= required

    def failure(self, name, idx, condition):
        if name not in self.failures:
            self.failures[name] = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.failures[name][idx] |= condition
        return condition

    def indices(self, names, selected):
        key = (names,tuple(selected))
        if key not in self._cache:
            missing = [name for name in selected if name not in names]
            if missing:
                raise ValueError(f"Checker requires missing joints: {missing}")
            self._cache[key] = torch.tensor([names.index(name) for name in selected],device=self.device)
        return self._cache[key]

    def tensor(self, values, *, dtype=torch.float32):
        values = tuple(values)
        key = (tuple(values),dtype)
        if key not in self._cache:
            self._cache[key] = torch.tensor(values,dtype=dtype,device=self.device)
        return self._cache[key]
