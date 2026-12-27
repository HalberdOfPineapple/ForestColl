"""Eight ranks. Launch with torchrun and a separate output file per invocation."""
import ctypes
import datetime
import json
import os
import random
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sym

rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl', device_id=rank)
path, phase, seed, rows, inner, *cases = sys.argv[1:]
seed, rows, inner = map(int, (seed, rows, inner))
width = 8192
dtype = torch.bfloat16
group = dist.group.WORLD.group_name
library = ctypes.CDLL(os.environ['NORM_LIB'])
dual = library.outputs() == 2
native = library.run
native.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*6
native.restype = None
distribute = library.distribute_sum
distribute.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*3
distribute.restype = None
torch.manual_seed(seed)
res = torch.randn(rows, width, device='cuda', dtype=dtype)
weight = torch.rand(width, device='cuda', dtype=dtype) + 0.5
torch.manual_seed(seed + 100 + rank)
a = torch.randn(rows, inner, device='cuda', dtype=dtype) / inner**0.25
b = torch.randn(inner, width, device='cuda', dtype=dtype) / inner**0.25
ref = torch.mm(a, b).float()
dist.all_reduce(ref)
ref += res.float()
if dual:
    saved = ref.clone()
    saved_norm = saved.norm()
ref *= torch.rsqrt(ref.square().mean(1, keepdim=True) + 1e-5)
ref *= weight.float()
denom = ref.norm()
x = sym.empty((rows, width), dtype=dtype, device='cuda')
y = sym.empty((rows, width), dtype=dtype, device='cuda')
hx = sym.rendezvous(x, group)
hy = sym.rendezvous(y, group)
if dual:
    z = sym.empty((rows, width), dtype=dtype, device='cuda')
    hz = sym.rendezvous(z, group)
side = torch.cuda.Stream()
urgent = torch.cuda.Stream(priority=-1)
stream = torch.cuda.Stream()
tk = next((s[:2] for s in cases if s[:2] in ('ar', 'rs')), None)
if tk:
    sys.path.insert(0, str(Path(os.environ['TK_ROOT']) / 'kernels/parallel' / ('gemm_' + tk)))
    import _C

    def shared(shape, kind, multi):
        return _C.TKParallelTensor(shape, dtype=kind, local_rank=rank,
                                   local_world_size=8, multicast=multi)

    c = shared((rows if tk == 'ar' else rows//8, width), dtype, tk == 'ar')
    flags = shared((2, 1024, 1024) if tk == 'ar' else (1, 1), torch.int, True)
    flags.data_.zero_()
    c.data_.zero_()


private = False
rotation = 0

def norm(mode, start, n, ptr, cap=65536):
    offset = start*width*2
    out = y.data_ptr() if mode == 0 else hy.multicast_ptr
    if private and mode == 2:
        mode = 3
    extra = (z.data_ptr() if mode in (0, 3) else hz.multicast_ptr) + offset if dual else None
    native(cap, mode, n, ptr, res.data_ptr()+offset, weight.data_ptr(), out+offset,
           torch.cuda.current_stream().cuda_stream, extra)


def execute(case):
    if case.startswith('ar'):
        _C.matmul_all_reduce(a, b, c, flags, int(case[2:]))
        norm(0, 0, rows, c.data_.data_ptr())
    elif case == 'rs':
        c.data_.zero_()
        hx.barrier()
        _C.matmul_reduce_scatter(a, b, c, flags)
        norm(1, rank*rows//8, rows//8, c.data_.data_ptr())
        hy.barrier()
    elif case == 'nccl':
        torch.mm(a, b, out=x)
        dist.all_reduce(x)
        norm(0, 0, rows, x.data_ptr())
    else:
        groups = int(case[1:].split('_')[0])
        cap = int(case.split('_')[1]) if '_' in case else 65536
        size = rows//groups
        target = {'s': stream, 'p': side, 'h': urgent, 'd': side, 'l': side}[case[0]]
        for start in range(0, rows, size):
            torch.mm(a[start:start+size], b, out=x[start:start+size])
            if target != stream:
                target.wait_stream(stream)
            with torch.cuda.stream(target):
                hx.barrier()
                first = start + ((rank+rotation) % 8)*size//8
                if case[0] == 'l':
                    offset = first*width*2
                    distribute(cap, size//8, hx.multicast_ptr+offset, hy.multicast_ptr+offset,
                               torch.cuda.current_stream().cuda_stream)
                    hy.barrier()
                    norm(0, start, size, y[start:].data_ptr())
                    continue
                norm(2, first, size//8, hx.multicast_ptr + first*width*2,
                     65536 if case[0] == 'd' and start + size == rows else cap)
                hy.barrier()
        if target != stream:
            stream.wait_stream(target)


def sync():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()


def residual_error():
    return float((z.float()-saved).norm()/saved_norm) if dual else 0


if 'private' in cases:
    import chain
    execute, residual_error = chain.build(sys.modules[__name__])


def main():
    rng = random.Random(seed)
    rounds, warm, timed = (3, 3, 10) if phase == 'search' else (10, 5, 20)
    graphs = {}
    log = open(path, 'x') if rank == 0 else None
    sync()
    with torch.cuda.stream(stream):
        for case in cases:
            if rank == 0:
                print('prepare', case, flush=True)
            for _ in range(3):
                execute(case)
            sync()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                execute(case)
            graphs[case] = graph
            sync()
        for rep in range(rounds):
            rng.shuffle(cases)
            for case in cases:
                call = graphs[case].replay
                if dual:
                    z.fill_(float('nan'))
                y.fill_(float('nan'))
                x.fill_(float('nan'))
                sync()
                call()
                sync()
                error = float((y.float()-ref).norm()/denom)
                initial_z = residual_error()
                for _ in range(warm):
                    call()
                sync()
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(timed):
                    call()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end)/timed
                post = float((y.float()-ref).norm()/denom)
                final_z = residual_error()
                stats = [None]*8
                dist.all_gather_object(stats, (elapsed, error, post, initial_z, final_z))
                ok = all(v <= .02 for sample in stats for v in sample[1:])
                if rank == 0:
                    print(case, rep, max(v[0] for v in stats), max(v[1] for v in stats), flush=True)
                    record = dict(case=case, rep=rep, shape=[rows,inner,width], seed=seed,
                                  phase=phase, outputs=library.outputs(), stats=stats, ok=ok, torch=torch.__version__,
                                  cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                    print(json.dumps(record), file=log, flush=True)
                if not ok:
                    raise RuntimeError((case, stats))


main()
dist.destroy_process_group()
