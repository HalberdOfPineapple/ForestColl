"""Eight-process fused benchmark. Use torchrun and the extension built by build.py."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path('bin').resolve()))
import _C

rank = int(os.environ['LOCAL_RANK'])
output = Path(sys.argv[1])
row_waits = os.environ.get('ROW_WAITS') == '1'
combine = os.environ.get('COMBINE') == '1'
counts = [2, 6, 8] if row_waits else [2, 4, 5, 8]
separate = ('scratch', 'gated')
controls = ('live', 'gated', 'scratch', 'single', 'pause')


def utc():
    return datetime.now(timezone.utc).isoformat()


def tensor(shape, dtype):
    return _C.TKParallelTensor(shape, dtype=dtype, local_rank=rank, local_world_size=8, multicast=True)


def sync():
    dist.barrier()
    torch.cuda.synchronize()


def measure(call):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        call()
    sync()
    begin.record()
    for _ in range(20):
        call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / 20


def shape(dim, log):
    dtype = torch.bfloat16
    width = dim // 8
    local = torch.randn(width, dim, dtype=dtype, device='cuda') / dim ** .25
    weights = torch.randn(dim, width, dtype=dtype, device='cuda') / dim ** .25
    full = torch.empty((dim, dim), dtype=dtype, device='cuda')
    a = tensor((dim, dim), dtype)
    scratch = tensor((dim, dim), dtype)
    flags = tensor((2, 1024, 1024), torch.int)
    flags.data_.zero_()
    result = torch.empty((dim, width), dtype=dtype, device='cuda')
    reference = torch.empty_like(result)
    empty = torch.empty(0, dtype=torch.long, device='cuda')
    dist.all_gather_into_tensor(full, local)
    torch.mm(full, weights, out=reference)
    sync()

    def run(mode, n, trace=empty):
        if mode == 'sequential':
            dist.all_gather_into_tensor(a.data_, local)
            torch.mm(a.data_, weights, out=result)
        elif mode == 'original':
            _C.all_gather_matmul(a, weights, result, flags, n)
        elif combine:
            method = ('live', 'counted', 'combined').index(mode)
            _C.control(a, weights, result, flags, n, 124, 0, method, trace, a)
        elif row_waits:
            workers = 1 if mode == 'single' else 3
            pause_ns = 256 if mode == 'pause' else 0
            delay = -1 if mode == 'scratch' else 0
            _C.control(a, weights, result, flags, n, 124, delay, workers, pause_ns, trace,
                       scratch if mode in separate else a)
        else:
            compute = 124 if mode in ('fixed', 'scratch') else 132 - n
            senders = 0 if mode == 'preload' else n
            delay = {'delayed': 1, 'scratch': -1}.get(mode, 0)
            _C.control(a, weights, result, flags, senders, compute, delay, trace,
                       scratch if mode == 'scratch' else a)

    rng = random.Random(dim)
    grid = [(mode, n) for mode in ('original', 'matched', 'fixed', 'preload', 'delayed', 'scratch')
            for n in counts if not (mode == 'fixed' and n == 8)]
    grid.append(('sequential', 0))
    if row_waits:
        grid = [(mode, n) for mode in controls for n in counts] + [('original', 2)]
    if combine:
        grid = [(mode, n) for mode in ('live', 'counted', 'combined') for n in (2, 8)]
    for repeat in range(1, 11 if row_waits or combine else 6):
        rng.shuffle(grid)
        for mode, n in grid:
            if mode == 'preload' or mode in separate:
                a.data_.copy_(full)
            else:
                a.data_.fill_(float('nan'))
                a.data_[rank * width:(rank + 1) * width].copy_(local)
            if mode in separate:
                scratch.data_.fill_(float('nan'))
            result.fill_(float('nan'))
            sync()
            run(mode, n)
            sync()
            target = scratch if mode in separate else a
            bad_a = int(torch.count_nonzero(target.data_ != full))
            bad_c = int(torch.count_nonzero(result != reference))
            ms = measure(lambda: run(mode, n))
            stats = [None] * 8
            dist.all_gather_object(stats, (ms, bad_a, bad_c))
            if rank == 0:
                print(json.dumps(dict(utc=utc(), dim=dim, mode=mode, blocks=n, repeat=repeat,
                                      ms=[s[0] for s in stats], wrong_input=[s[1] for s in stats],
                                      wrong_output=[s[2] for s in stats])), file=log, flush=True)
            if any(x or y for _, x, y in stats):
                raise RuntimeError((mode, n, stats))
        if rank == 0:
            print(utc(), dim, repeat, flush=True)

    if combine:
        return
    tiles = (dim // 128) * (width // 256)
    traces = {}
    for mode in (('live', 'gated', 'single', 'pause') if row_waits else ('matched', 'delayed')):
        if row_waits:
            a.data_.copy_(full)
        for n in counts:
            trace = torch.zeros((tiles, 5), dtype=torch.long, device='cuda')
            sync()
            run(mode, n, trace)
            sync()
            traces[f'{mode}_{n}'] = trace[tiles // 8:].cpu().numpy()
    np.savez_compressed(output / f'trace_{dim}_{rank}.npz', **traces)
    sync()


def main():
    torch.cuda.set_device(rank)
    torch.manual_seed(rank)
    dist.init_process_group('nccl', device_id=rank)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        root = Path(os.environ['TK_ROOT'])
        source = root / 'kernels/parallel/ag_gemm/ag_gemm_h100.cu'
        setup = dict(start=utc(), host=platform.node(), python=sys.version, torch=torch.__version__,
                     cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(), visible=os.environ['CUDA_VISIBLE_DEVICES'],
                     revision=subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip(),
                     source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        (output / 'setup.json').write_text(json.dumps(setup, indent=2))
    sync()
    with open(output / 'times.jsonl' if rank == 0 else os.devnull, 'w') as log:
        for dim in ((16384,) if row_waits or combine else (16384, 32768)):
            shape(dim, log)
    if rank == 0:
        (output / 'finish.txt').write_text(utc() + '\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
