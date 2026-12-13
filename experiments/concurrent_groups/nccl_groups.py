"""E4.1: NCCL collectives on TP and DP groups, alone and at the same time.

Run: torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port <port> nccl_groups.py
Each rank is in one TP group ({0,1,2,3} or {4,5,6,7}) and one DP group ({0,4}, {1,5}, {2,6}, {3,7}).
Timing: wall time around `calls` iterations, each launching the group collectives with async_op=True and
waiting for them, after a cross-rank all-gather barrier; maximum over ranks.
"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist

SIZES = [16 << 20, 256 << 20, 1 << 30]
WARMUP, CALLS = 5, 20
TP_GROUPS = [[0, 1, 2, 3], [4, 5, 6, 7]]
DP_GROUPS = [[0, 4], [1, 5], [2, 6], [3, 7]]


def maxOverRanks(value):
    tensor = torch.tensor([value], device="cuda", dtype=torch.float64)
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    torch.cuda.synchronize()
    return torch.stack(gathered).max().item()


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    # every rank must create every group, in the same order
    tpHandles = [dist.new_group(group) for group in TP_GROUPS]
    dpHandles = [dist.new_group(group) for group in DP_GROUPS]
    tp = next(handle for handle, group in zip(tpHandles, TP_GROUPS) if rank in group)
    dp = next(handle for handle, group in zip(dpHandles, DP_GROUPS) if rank in group)
    rows = []
    for size in SIZES:
        elements = size // 4
        tpBuffer = torch.ones(elements, device="cuda")
        dpBuffer = torch.ones(elements, device="cuda")
        tpShard = torch.ones(elements // 4, device="cuda")       # AllGather: output is `size` per GPU
        tpGathered = torch.empty(elements, device="cuda")
        dpInput = torch.ones(elements, device="cuda")            # ReduceScatter: input is `size` per GPU
        dpReduced = torch.empty(elements // 2, device="cuda")

        def tpAllReduce():
            return dist.all_reduce(tpBuffer, group=tp, async_op=True)

        def dpAllReduce():
            return dist.all_reduce(dpBuffer, group=dp, async_op=True)

        def tpAllGather():
            return dist.all_gather_into_tensor(tpGathered, tpShard, group=tp, async_op=True)

        def dpReduceScatter():
            return dist.reduce_scatter_tensor(dpReduced, dpInput, group=dp, async_op=True)

        cases = {"tp_allreduce": [tpAllReduce], "dp_allreduce": [dpAllReduce], "tp_allreduce+dp_allreduce": [tpAllReduce, dpAllReduce],
                 "tp_allgather": [tpAllGather], "dp_reducescatter": [dpReduceScatter], "tp_allgather+dp_reducescatter": [tpAllGather, dpReduceScatter]}
        for name, launchers in cases.items():
            def once():
                works = [launch() for launch in launchers]
                for work in works:
                    work.wait()
            for _ in range(WARMUP):
                once()
            torch.cuda.synchronize()
            maxOverRanks(0.0)  # barrier
            start = time.perf_counter()
            for _ in range(CALLS):
                once()
            torch.cuda.synchronize()
            milliseconds = maxOverRanks((time.perf_counter() - start) * 1000 / CALLS)
            if rank == 0:
                rows.append({"case": name, "bytes": size, "msPerCall": milliseconds})
                print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
            tpBuffer.fill_(1.0)
            dpBuffer.fill_(1.0)
    if rank == 0:
        os.makedirs("results/2026-12-04", exist_ok=True)
        with open("results/2026-12-04/nccl_groups.jsonl", "a") as output:
            for row in rows:
                output.write(json.dumps(row) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
