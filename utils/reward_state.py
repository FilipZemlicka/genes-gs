"""Batched history for reward formulas, with per-world episode/stage boundaries."""
import torch


class RewardHistory:
    def __init__(self):
        self.values = {}
        self.stage = None
        self.elapsed = None
        self.generation = None

    def prepare(self, state, generation=None):
        changed = None
        if self.stage is not None:
            changed = (state.stage != self.stage) | (state.stage_elapsed < self.elapsed)
            if generation is not None and self.generation is not None:
                changed |= generation != self.generation
            for value in self.values.values():
                mask = changed.reshape((-1,)+(1,)*(value.ndim-1))
                value.masked_fill_(mask,float('nan'))
        self.stage = state.stage.clone()
        self.elapsed = state.stage_elapsed.clone()
        self.generation = generation.clone() if generation is not None else None
        return changed

    def reset(self, env_ids=None):
        if env_ids is None:
            self.values.clear()
            self.stage = self.elapsed = self.generation = None
        else:
            for value in self.values.values():
                if isinstance(env_ids, torch.Tensor) and env_ids.dtype == torch.bool:
                    mask = env_ids.reshape((-1,) + (1,) * (value.ndim - 1))
                    value.masked_fill_(mask, float('nan'))
                else:
                    value[env_ids] = float('nan')

    def previous(self, key, current, active):
        if key not in self.values:
            self.values[key] = torch.full_like(current, float('nan'))
        stored = self.values[key]
        previous = torch.where(torch.isnan(stored),current,stored)
        mask = active.reshape((-1,)+(1,)*(current.ndim-1))
        stored.copy_(torch.where(mask,current.detach(),stored))
        return previous

    def reference(self, key, current, active, baseline=None):
        if key not in self.values:
            self.values[key] = torch.full_like(current, float('nan'))
        stored = self.values[key]
        baseline = current if baseline is None else baseline
        mask = active.reshape((-1,)+(1,)*(current.ndim-1))
        stored.copy_(torch.where(torch.isnan(stored)&mask,baseline.detach(),stored))
        return torch.where(torch.isnan(stored),baseline,stored)
