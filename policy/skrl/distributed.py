"""Launch one SKRL worker per GPU and share rollout summaries on rank zero."""
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.distributed as dist


def validate_config(cfg):
    settings = cfg['distributed']
    if not isinstance(settings, dict) or set(settings) != {'num_gpus'}:
        raise ValueError('distributed must contain num_gpus')
    count = settings['num_gpus']
    if type(count) is not int or count < 2:
        raise ValueError('distributed.num_gpus must be an integer >= 2')
    environment = cfg['environment']
    if cfg['mode'] != 'train' or cfg.get('debug') or environment['backend'] != 'cuda' or not environment['headless']:
        raise ValueError('Multi-GPU requires non-debug, headless CUDA training')
    if environment['num_envs'] % count:
        raise ValueError('environment.num_envs is the total and must be divisible by distributed.num_gpus')


def launch(config_name, overrides, count):
    available = torch.cuda.device_count()
    if available < count:
        raise ValueError(f'distributed.num_gpus={count}, but only {available} CUDA GPUs are visible')
    script = Path(__file__).resolve().parents[2] / 'main_skrl.py'
    return subprocess.call([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                            '--nnodes=1', f'--nproc-per-node={count}', str(script),
                            config_name, *overrides])


class DistributedRun:
    def __init__(self, rank, world_size, device):
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(device)

    @classmethod
    def from_config(cls, cfg):
        validate_config(cfg)
        count = cfg['distributed']['num_gpus']
        rank = int(os.environ.get('RANK', '-1'))
        if (int(os.environ.get('WORLD_SIZE', '1')) != count
                or int(os.environ.get('LOCAL_WORLD_SIZE', '1')) != count
                or int(os.environ.get('LOCAL_RANK', '-1')) != rank
                or not 0 <= rank < count):
            raise ValueError('Launch a single-node job with main_skrl.py chairman_skrl/big_train')
        # SKRL initializes NCCL on import. Match Quadrants to the same visible CUDA index.
        os.environ['QD_VISIBLE_DEVICE'] = str(rank)
        torch.cuda.set_device(rank)
        return cls(rank, count, f'cuda:{rank}')

    @property
    def is_primary(self):
        return self.rank == 0

    def gather(self, payload):
        received = [None] * self.world_size if self.is_primary else None
        dist.gather_object(payload, received, dst=0)
        return received

    def mean_policy_metrics(self, metrics):
        keys = [(policy, name) for policy, values in metrics.items() for name in values]
        values = torch.tensor([metrics[policy][name] for policy, name in keys], device=self.device)
        dist.reduce(values, dst=0)
        if self.is_primary:
            for (policy, name), value in zip(keys, values.tolist()):
                metrics[policy][name] = value / self.world_size

    def gather_rng(self):
        return self.gather({'torch': torch.get_rng_state(),
                            'cuda': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None})

    def restore_rng(self, metadata):
        states = metadata.get('distributed_rng_states', [])
        if len(states) == self.world_size:
            torch.set_rng_state(states[self.rank]['torch'])
            if self.device.type == 'cuda' and states[self.rank]['cuda'] is not None:
                torch.cuda.set_rng_state(states[self.rank]['cuda'], self.device)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if dist.is_initialized():
            try:
                if exc_type is None:
                    dist.barrier(device_ids=[self.device.index] if self.device.type == 'cuda' else None)
            finally:
                dist.destroy_process_group()
