"""Bounded time-major replay. Every sampled column follows one environment."""
import torch

from .student_net import EMBEDDING_SIZE, PROPRIO_SIZE


class SequenceReplay:
    def __init__(self, steps, worlds, action_size, hidden_size, device):
        self.steps, self.worlds, self.device = steps, worlds, device
        self.count = 0
        self.fields = {
            "embedding": torch.empty(steps, worlds, EMBEDDING_SIZE, dtype=torch.float16, device=device),
            "proprio": torch.empty(steps, worlds, PROPRIO_SIZE, device=device),
            "target": torch.empty(steps, worlds, action_size, device=device),
            "reset": torch.empty(steps, worlds, dtype=torch.bool, device=device),
            "hidden": torch.empty(steps, worlds, hidden_size, dtype=torch.float16, device=device),
        }

    @property
    def size(self):
        return min(self.count, self.steps)

    def append(self, sample):
        slot = self.count % self.steps
        for name, storage in self.fields.items():
            storage[slot].copy_(sample[name])
        self.count += 1

    def tail(self, length, names):
        start = (self.count - length) % self.steps
        if start + length <= self.steps:
            return {name: self.fields[name][start:start+length] for name in names}
        return {name: torch.cat((self.fields[name][start:],
                                 self.fields[name][:(start+length) % self.steps]))
                for name in names}

    def sample(self, length, batch):
        starts = torch.randint(self.count - self.size, self.count - length + 1, (batch,), device=self.device)
        times = (starts + torch.arange(length, device=self.device)[:, None]) % self.steps
        worlds = torch.randint(self.worlds, (batch,), device=self.device)
        columns = {name: self.fields[name][times, worlds] for name in ("embedding", "proprio", "target", "reset")}
        return columns, self.fields["hidden"][times[0], worlds].float()

    def state_dict(self):
        return self.tail(self.size, self.fields)

    def load_state_dict(self, fields):
        count = len(fields["reset"])
        for name, storage in self.fields.items():
            values = fields[name]
            if values.shape != (count, *storage.shape[1:]) or values.dtype != storage.dtype:
                raise ValueError("DAgger replay requires the checkpoint's number of environments and model dimensions")
            kept = min(count, self.steps)
            storage[:kept].copy_(values[count-kept:])
        self.count = min(count, self.steps)
