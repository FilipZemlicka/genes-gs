"""Launch one SKRL worker per GPU and share rollout summaries on rank zero."""
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.distributed as dist


def validate_config(cfg):
    settings = cfg['distributed']
    if not isinstance(settings, dict) or 'num_gpus' not in settings or set(settings) - {'num_gpus', 'nccl_p2p'}:
        raise ValueError('distributed requires num_gpus and accepts nccl_p2p')
    count = settings['num_gpus']
    if type(count) is not int or count < 2:
        raise ValueError('distributed.num_gpus must be an integer >= 2')
    nccl_p2p = settings.get('nccl_p2p')
    if nccl_p2p is not None and type(nccl_p2p) is not bool:
        raise ValueError('distributed.nccl_p2p must be boolean or null')
    environment = cfg['environment']
    if cfg['mode'] != 'train' or cfg.get('debug') or environment['backend'] != 'cuda' or not environment['headless']:
        raise ValueError('Multi-GPU requires non-debug, headless CUDA training')
    if environment['num_envs'] % count:
        raise ValueError('environment.num_envs is the total and must be divisible by distributed.num_gpus')


def launch(config_name, overrides, count, *, entrypoint='main_skrl.py'):
    available = torch.cuda.device_count()
    if available < count:
        raise ValueError(f'distributed.num_gpus={count}, but only {available} CUDA GPUs are visible')
    script = Path(__file__).resolve().parents[2] / entrypoint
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
        if torch.cuda.is_initialized():
            raise RuntimeError('Multi-GPU workers must select their GPU before CUDA initializes')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible is None:
            device = str(rank)
        else:
            devices = [device.strip() for device in visible.split(',')]
            if len(devices) < count or any(not device for device in devices[:count]):
                raise ValueError(f'CUDA_VISIBLE_DEVICES must list at least {count} GPUs')
            device = devices[rank]
        # Genesis/Quadrants zero-copy tensors can use CUDA ordinal zero. Give each
        # worker one visible card so that ordinal agrees with PyTorch on every rank.
        os.environ['CUDA_VISIBLE_DEVICES'] = device
        os.environ['QD_VISIBLE_DEVICE'] = '0'
        # SKRL selects its CUDA ordinal from LOCAL_RANK on import. Keep RANK and
        # WORLD_SIZE so NCCL still sees each worker's original global rank.
        os.environ['LOCAL_RANK'] = '0'
        nccl_p2p = cfg['distributed'].get('nccl_p2p')
        if nccl_p2p is not None:
            os.environ['NCCL_P2P_DISABLE'] = '0' if nccl_p2p else '1'
        torch.cuda.set_device(0)
        return cls(rank, count, 'cuda:0')

    @property
    def is_primary(self):
        return self.rank == 0

    def check_collectives(self):
        timeout = timedelta(seconds=60)
        p2p_disable = os.environ.get('NCCL_P2P_DISABLE', 'unset')
        if self.is_primary:
            print(f'Checking GPU communication (NCCL_P2P_DISABLE={p2p_disable})', flush=True)
        # Use a buffer comparable in size to a model broadcast. These are the
        # two collectives used to synchronize initial weights and gradients.
        values = torch.full((65536,), self.rank, dtype=torch.float32, device=self.device)
        try:
            dist.broadcast(values, src=0, async_op=True).wait(timeout)
            if not (values == 0).all().item():
                raise RuntimeError('broadcast returned unexpected values')
            values.fill_(1)
            dist.all_reduce(values, async_op=True).wait(timeout)
            if not (values == self.world_size).all().item():
                raise RuntimeError('all_reduce returned unexpected values')
        except RuntimeError as exc:
            raise RuntimeError(
                f'Rank {self.rank}: GPU communication check failed before Genesis startup '
                f'(NCCL_P2P_DISABLE={p2p_disable}): {exc}'
            ) from exc
        if self.is_primary:
            print('GPU communication check passed', flush=True)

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
