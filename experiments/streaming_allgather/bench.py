"""Launch via torchrun with all eight GPUs visible. One process per GPU."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys

import torch
import torch.distributed as dist
from choices import search_grid

sys.path.insert(0, str(Path('bin').resolve()))
import _C


def sync():
    dist.barrier()
    torch.cuda.synchronize()


def measure(call, warm, timed):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(warm):
        call()
    sync()
    start.record()
    for _ in range(timed):
        call()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / timed


def run(folder, stage):
    job = json.loads((folder / 'job.json').read_text())
    rows, inner, width = job['shape']
    rank = dist.get_rank()
    seed = job['seed'] + {'search': 0, 'evaluation': 100, 'repeat': 200}[stage]
    rng = random.Random(seed)
    torch.manual_seed(seed + rank)
    if stage == 'search':
        grid = search_grid()
        rounds, warm, timed = 3, 3, 10
    else:
        choices = json.loads((folder / 'choices.json').read_text())
        grid = list(dict.fromkeys(map(tuple, choices.values())))
        rounds, warm, timed = 10, 5, 20

    def parallel(shape, dtype):
        return _C.TKParallelTensor(shape, dtype=dtype, local_rank=rank,
                                   local_world_size=8, multicast=True)

    dtype = torch.bfloat16
    local = torch.randn(rows // 8, inner, dtype=dtype, device='cuda') / inner ** .25
    weights = torch.randn(inner, width, dtype=dtype, device='cuda') / inner ** .25
    a = parallel((rows, inner), dtype)
    flags = parallel((2, 1024, 1024), torch.int)
    flags.data_.zero_()
    expected = torch.empty_like(a.data_)
    dist.all_gather_into_tensor(expected, local)
    reference = torch.mm(expected, weights)
    output = torch.empty_like(reference)
    sync()
    path = folder / (stage + '.jsonl')
    with (open(path, 'x') if rank == 0 else open(os.devnull, 'w')) as log:
        for repeat in range(rounds):
            rng.shuffle(grid)
            for config in grid:
                blocks, workers, parts, groups = config

                def call():
                    if not blocks:
                        dist.all_gather_into_tensor(a.data_, local)
                        torch.mm(a.data_, weights, out=output)
                    elif workers:
                        _C.stream(a, weights, output, flags, blocks, workers, parts, groups)
                    else:
                        _C.all_gather_matmul(a, weights, output, flags, blocks)

                # A missing transfer must not reuse valid input from the last batch.
                a.data_.fill_(float('nan'))
                a.data_.chunk(8)[rank].copy_(local)
                output.fill_(float('nan'))
                sync()
                call()
                sync()
                bad_a = int(torch.count_nonzero(a.data_ != expected))
                bad_c = int(torch.count_nonzero(output != reference))
                ms = measure(call, warm, timed)
                stats = [None] * 8
                dist.all_gather_object(stats, (ms, bad_a, bad_c))
                errors = [sum(x[i] for x in stats) for i in (1, 2)]
                if rank == 0:
                    row = dict(utc=datetime.now(timezone.utc).isoformat(), round=repeat,
                               config=config, errors=errors, ms=[x[0] for x in stats],
                               torch=torch.__version__, cuda=torch.version.cuda, nccl=torch.cuda.nccl.version())
                    print(json.dumps(row), file=log, flush=True)
                if any(errors):
                    raise RuntimeError((config, errors))


if __name__ == '__main__':
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=rank)
    run(Path(sys.argv[1]), sys.argv[2])
    dist.destroy_process_group()
