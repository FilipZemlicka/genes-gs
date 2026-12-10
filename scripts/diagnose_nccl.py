#!/usr/bin/env python3
"""Diagnose CUDA and NCCL communication between two GPUs on one Slurm node."""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def cuda_copy_probe():
    import torch

    count = torch.cuda.device_count()
    print(f'PyTorch {torch.__version__} | CUDA build {torch.version.cuda} | visible GPUs {count}', flush=True)
    if count < 2:
        print('Two CUDA GPUs must be visible to the diagnostic.', file=sys.stderr)
        return 2
    print(f'NCCL {torch.cuda.nccl.version()}', flush=True)
    for index in range(2):
        props = torch.cuda.get_device_properties(index)
        print(f'cuda:{index}: {props.name} ({getattr(props, "uuid", "UUID unavailable")})', flush=True)

    both_directions = True
    for src, dst in ((0, 1), (1, 0)):
        peer_access = torch.cuda.can_device_access_peer(src, dst)
        print(f'cuda:{src} -> cuda:{dst}: CUDA reports peer access={peer_access}', flush=True)
        if not peer_access:
            both_directions = False
            continue
        data = torch.arange(1 << 20, dtype=torch.int32, device=f'cuda:{src}')
        result = torch.empty_like(data, device=f'cuda:{dst}')
        result.copy_(data, non_blocking=True)
        torch.cuda.synchronize(dst)
        if not torch.equal(result.cpu(), data.cpu()):
            raise RuntimeError(f'cuda:{src} -> cuda:{dst}: copy returned incorrect data')
        print(f'cuda:{src} -> cuda:{dst}: 4 MiB CUDA tensor copy passed', flush=True)
    return 0 if both_directions else 1


def check_collectives(rank, device):
    import torch
    import torch.distributed as dist

    # First size matches the first broadcast that stalled. Also try a larger
    # buffer because NCCL can choose different protocols based on message size.
    for elements in (43_278, 1 << 20):
        values = torch.empty(elements, dtype=torch.float32, device=device)
        for root in (0, 1):
            expected = root + 1
            values.fill_(expected if rank == root else 0)
            print(f'Rank {rank}: broadcast from rank {root} ({values.nbytes} B)', flush=True)
            dist.broadcast(values, src=root)
            if not (values == expected).all().item():
                raise RuntimeError(f'Rank {rank}: broadcast from rank {root} returned incorrect data')
        values.fill_(rank + 1)
        print(f'Rank {rank}: all-reduce sum ({values.nbytes} B)', flush=True)
        dist.all_reduce(values)
        if not (values == 3).all().item():
            raise RuntimeError(f'Rank {rank}: all-reduce returned incorrect data')
    print(f'Rank {rank}: all collectives passed', flush=True)


def nccl_worker(rank, device_index, store, timeout):
    import torch
    import torch.distributed as dist

    device = torch.device('cuda', device_index)
    torch.cuda.set_device(device)
    visible = os.getenv('CUDA_VISIBLE_DEVICES', '<unset>')
    print(f'Rank {rank}: {device}, CUDA_VISIBLE_DEVICES={visible}', flush=True)
    dist.init_process_group('nccl', init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=timeout))
    try:
        check_collectives(rank, device)
    finally:
        dist.destroy_process_group()


def run_case(label, workers, timeout):
    print(f'\n=== {label} ===', flush=True)
    processes = []
    try:
        for argv, environment in workers:
            processes.append(subprocess.Popen([sys.executable, '-u', __file__, *argv], env=environment))
        deadline = time.monotonic() + timeout
        while True:
            codes = [process.poll() for process in processes]
            if None not in codes or any(code not in (0, None) for code in codes):
                return codes
            if time.monotonic() >= deadline:
                print(f'{label}: TIMEOUT after {timeout} s', flush=True)
                return None
            time.sleep(0.1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
        for process in processes:
            process.wait()


def run_diagnostic(timeout):
    print(f'Node: {socket.gethostname()} | Slurm job: {os.getenv("SLURM_JOB_ID", "<unset>")} | '
          f'CUDA_VISIBLE_DEVICES={os.getenv("CUDA_VISIBLE_DEVICES", "<unset>")}', flush=True)
    for args in (('-L',), ('topo', '-m'), ('topo', '-p2p', 'p'), ('topo', '-p2p', 'n')):
        print(f'\n=== nvidia-smi {" ".join(args)} ===', flush=True)
        try:
            subprocess.run(['nvidia-smi', *args], timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f'Topology query unavailable: {exc}', flush=True)

    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    devices = ('0', '1') if visible is None else [token.strip() for token in visible.split(',')]
    if len(devices) < 2 or not all(devices[:2]):
        print('CUDA_VISIBLE_DEVICES must expose at least two GPUs.', file=sys.stderr)
        return 2
    results = {'CUDA copies': run_case('CUDA copies', [(['--cuda-copy'], os.environ.copy())], timeout)}
    if results['CUDA copies'] == [2]:
        return 2

    base_env = dict(os.environ, NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,ENV,GRAPH,P2P,SHM',
                    NCCL_SHM_DISABLE='0')
    for key in ('NCCL_CUMEM_ENABLE', 'NCCL_P2P_LEVEL', 'NCCL_DEBUG_FILE'):
        base_env.pop(key, None)
    cases = (
        ('NCCL P2P / both GPUs visible', False, {'NCCL_P2P_DISABLE': '0'}),
        ('NCCL P2P / one GPU per worker', True, {'NCCL_P2P_DISABLE': '0'}),
        ('NCCL P2P / one GPU per worker, cuMem off', True, {'NCCL_P2P_DISABLE': '0', 'NCCL_CUMEM_ENABLE': '0'}),
        ('NCCL P2P off / one GPU per worker', True, {'NCCL_P2P_DISABLE': '1'}),
    )
    for label, isolate, overrides in cases:
        with tempfile.TemporaryDirectory(prefix='nccl-probe-') as scratch:
            store = (Path(scratch).resolve() / 'store').as_uri()
            workers = []
            for rank in range(2):
                environment = {**base_env, **overrides}
                if isolate:
                    environment['CUDA_VISIBLE_DEVICES'] = devices[rank]
                argv = ['--worker', str(rank), str(0 if isolate else rank), store, str(max(1, timeout - 5))]
                workers.append((argv, environment))
            results[label] = run_case(label, workers, timeout)

    print('\n=== Summary ===', flush=True)
    failed = False
    for label, codes in results.items():
        if codes is None:
            result = 'TIMEOUT'
        elif any(codes):
            result = f'FAIL (exit codes {codes})'
        else:
            result = 'PASS'
        failed |= result != 'PASS'
        print(f'{label}: {result}', flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=int, default=45, help='Maximum seconds per case (default: 45)')
    parser.add_argument('--cuda-copy', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker', nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cuda_copy:
        return cuda_copy_probe()
    if args.worker:
        rank, device, store, timeout = args.worker
        nccl_worker(int(rank), int(device), store, int(timeout))
        return 0
    if args.timeout < 10:
        parser.error('--timeout must be at least 10 seconds')
    return run_diagnostic(args.timeout)


if __name__ == '__main__':
    sys.exit(main())
