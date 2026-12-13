"""Plan 05, E5.4: chains of AllGathers issued while a queue of compute kernels is running, against the SMs left free.

Run: E5_PART=profile|loop torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port <port> corun2.py
Per layer: N compute kernels are queued on the compute stream, then M AllGathers are issued one after the other;
the layer ends when both chains are done. With k > 0 the compute stream belongs to a green context with 132 - k SMs.
Every rank issues the same collectives in the same order.
"""
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import corun
from corun import Collective, barrier, maxOverRanks

FREE_SMS = [0, 2, 4, 8, 16]
SIZES = [16 << 20, 64 << 20, 256 << 20]
KINDS = ["gemm_square", "attention", "gemm_long"]
QUEUE = {"gemm_square": 300, "attention": 1500, "gemm_long": 40}   # kernels queued (about 0.45 s) while 20 AllGathers are timed
WORKLOADS = [("gemm_square", 8, 8, 16 << 20), ("gemm_square", 8, 32, 16 << 20), ("gemm_square", 8, 16, 64 << 20),
             ("attention", 32, 32, 16 << 20), ("attention", 32, 64, 64 << 20), ("attention", 32, 16, 256 << 20),
             ("gemm_long", 2, 16, 64 << 20)]
LAYERS = 4
RESULTS = "results/2026-12-05"


class Compute(corun.Compute):
    def __init__(self, kind):
        if kind == "gemm_long":
            self.kind = kind
            self.a = torch.randn(16384, 16384, dtype=torch.bfloat16, device="cuda")
            self.b = torch.randn(16384, 16384, dtype=torch.bfloat16, device="cuda")
            self.out = torch.empty(16384, 16384, dtype=torch.bfloat16, device="cuda")
        else:
            super().__init__(kind)


def makeStreams():
    smCount = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    streams = {0: torch.cuda.Stream()}
    contexts = []
    for freeSms in FREE_SMS[1:]:
        context = torch.cuda.green_contexts.GreenContext.create(num_sms=smCount - freeSms)
        contexts.append(context)
        streams[freeSms] = context.Stream()
    return streams, contexts


def timed(compute, count, stream):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    compute.run(count, stream)
    end.record(stream)
    torch.cuda.synchronize()
    return start.elapsed_time(end) / count


def profile(rank, groupName, symmetricOutput, streams):
    rows = []
    computes = {kind: Compute(kind) for kind in KINDS}
    for kind, compute in computes.items():
        for freeSms in FREE_SMS:
            estimate = timed(compute, 5, streams[freeSms])
            timed(compute, max(5, int(300 / estimate)), streams[freeSms])          # about 0.3 s of warm-up
            barrier()
            milliseconds = maxOverRanks([timed(compute, max(10, int(700 / estimate)), streams[freeSms])])[0]
            rows.append({"part": "compute_alone", "compute": kind, "freeSms": freeSms, "msPerKernel": milliseconds})
            if rank == 0:
                print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    for size in SIZES:
        for implementation in ("multimem", "nccl"):
            collective = Collective(implementation, size, groupName, symmetricOutput)
            for _ in range(5):
                collective.call()
            barrier()
            start = time.perf_counter()
            for _ in range(30):
                collective.call()
            alone = maxOverRanks([(time.perf_counter() - start) * 1000 / 30])[0]
            rows.append({"part": "collective_alone", "implementation": implementation, "bytes": size, "msPerCall": alone})
            for kind, compute in computes.items():
                for freeSms in FREE_SMS:
                    barrier()
                    stream = streams[freeSms]
                    computeStart = torch.cuda.Event(enable_timing=True)
                    computeEnd = torch.cuda.Event(enable_timing=True)
                    computeStart.record(stream)
                    compute.run(QUEUE[kind], stream)
                    computeEnd.record(stream)
                    start = time.perf_counter()
                    for _ in range(20):
                        collective.call()
                    during = (time.perf_counter() - start) * 1000 / 20
                    stillRunning = 0.0 if computeEnd.query() else 1.0   # 1 = the compute queue outlasted the 20 calls on this rank
                    torch.cuda.synchronize()
                    values = maxOverRanks([during, computeStart.elapsed_time(computeEnd) / QUEUE[kind], -stillRunning])
                    rows.append({"part": "collective_during_compute", "implementation": implementation, "bytes": size, "compute": kind, "freeSms": freeSms,
                                 "msPerCall": values[0], "computeMsPerKernel": values[1], "computeOutlastedCallsOnAllRanks": values[2] == -1.0})
            if rank == 0:
                print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


def loop(rank, groupName, symmetricOutput, streams):
    rows = []
    computes = {kind: Compute(kind) for kind in KINDS}
    configurations = [(implementation, freeSms, "overlap") for implementation in ("nccl", "multimem") for freeSms in FREE_SMS]
    configurations += [(implementation, 0, "sequential") for implementation in ("nccl", "multimem")]
    for kind, kernels, calls, size in WORKLOADS:
        compute = computes[kind]
        collectives = {implementation: Collective(implementation, size, groupName, symmetricOutput) for implementation in ("nccl", "multimem")}
        for implementation, freeSms, mode in configurations:
            collective = collectives[implementation]
            stream = streams[freeSms]
            times = []
            for attempt in range(6):  # first is warm-up
                barrier()
                start = time.perf_counter()
                for _ in range(LAYERS):
                    if mode == "overlap":
                        compute.run(kernels, stream)
                        for _ in range(calls):
                            collective.call()
                    else:
                        for _ in range(calls):
                            collective.call()
                        compute.run(kernels, stream)
                    stream.synchronize()
                torch.cuda.synchronize()
                elapsed = maxOverRanks([(time.perf_counter() - start) * 1000])[0]
                if attempt > 0:
                    times.append(elapsed)
            rows.append({"part": "loop", "compute": kind, "kernelsPerLayer": kernels, "callsPerLayer": calls, "bytes": size, "layers": LAYERS,
                         "implementation": implementation, "freeSms": freeSms, "mode": mode, "stepMs": statistics.median(times), "stepMsAll": times})
            if rank == 0:
                print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    groupName = dist.group.WORLD.group_name
    symmetricOutput = symm_mem.empty(max(SIZES) // 2, dtype=torch.bfloat16, device="cuda")
    symm_mem.rendezvous(symmetricOutput, groupName)
    streams, contexts = makeStreams()
    part = os.environ.get("E5_PART", "profile")
    rows = profile(rank, groupName, symmetricOutput, streams) if part == "profile" else loop(rank, groupName, symmetricOutput, streams)
    if rank == 0:
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, f"chain_{part}.jsonl"), "a") as output:
            for row in rows:
                row["launch"] = os.environ.get("E5_LAUNCH", "1")
                output.write(json.dumps(row) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
