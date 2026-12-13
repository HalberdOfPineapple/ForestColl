"""Plan 05: profiles (E5.1) and a layer loop (E5.2) for a collective that overlaps with compute.

Run: E5_PART=profile|loop torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port <port> corun.py
Collective: AllGather with `size` bytes of bfloat16 output per GPU, by PyTorch's multimem AllGather on symmetric
memory or by NCCL (default settings). Compute: bfloat16 kernels on a stream; with k > 0 the stream belongs to a
green context with 132 - k SMs, so k SMs stay free for the collective.
Every rank issues the same collectives in the same order (symmetric-memory kernels deadlock otherwise).
"""
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch.nn.functional as F

FREE_SMS = [0, 8, 16, 32]
SIZES = [16 << 20, 64 << 20, 256 << 20]
RESULTS = "results/2026-12-04"


def maxOverRanks(values):
    tensor = torch.tensor(values, device="cuda", dtype=torch.float64)
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    torch.cuda.synchronize()
    return torch.stack(gathered).max(dim=0).values.tolist()


def barrier():
    maxOverRanks([0.0])


class Compute:
    """One compute kernel type; run(count, stream) launches `count` kernels on `stream`."""

    def __init__(self, kind):
        self.kind = kind
        if kind == "gemm_square":
            self.a = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
            self.b = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
            self.out = torch.empty(8192, 8192, dtype=torch.bfloat16, device="cuda")
        elif kind == "gemm_tall":
            self.a = torch.randn(4096, 16384, dtype=torch.bfloat16, device="cuda")
            self.b = torch.randn(16384, 4096, dtype=torch.bfloat16, device="cuda")
            self.out = torch.empty(4096, 4096, dtype=torch.bfloat16, device="cuda")
        else:  # attention
            self.q = torch.randn(8, 16, 2048, 64, dtype=torch.bfloat16, device="cuda")
            self.k = torch.randn(8, 16, 2048, 64, dtype=torch.bfloat16, device="cuda")
            self.v = torch.randn(8, 16, 2048, 64, dtype=torch.bfloat16, device="cuda")

    def run(self, count, stream):
        with torch.cuda.stream(stream):
            for _ in range(count):
                if self.kind == "attention":
                    F.scaled_dot_product_attention(self.q, self.k, self.v)
                else:
                    torch.matmul(self.a, self.b, out=self.out)


class Collective:
    """AllGather of `size` bytes per GPU; call() issues one and waits for it."""

    def __init__(self, implementation, size, groupName, symmetricOutput):
        self.implementation = implementation
        elements = size // 2
        self.shard = torch.ones(elements // dist.get_world_size(), dtype=torch.bfloat16, device="cuda")
        self.groupName = groupName
        if implementation == "multimem":
            self.output = symmetricOutput[:elements]
        else:
            self.output = torch.empty(elements, dtype=torch.bfloat16, device="cuda")

    def start(self):
        if self.implementation == "multimem":
            torch.ops.symm_mem.multimem_all_gather_out(self.shard, self.groupName, self.output)
            return None
        return dist.all_gather_into_tensor(self.output, self.shard, async_op=True)

    def wait(self, work):
        if work is not None:
            work.wait()
        torch.cuda.current_stream().synchronize()

    def call(self):
        self.wait(self.start())


def makeStreams():
    smCount = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    streams = {0: torch.cuda.Stream()}
    contexts = []
    for freeSms in FREE_SMS[1:]:
        context = torch.cuda.green_contexts.GreenContext.create(num_sms=smCount - freeSms)
        contexts.append(context)
        streams[freeSms] = context.Stream()
    return streams, contexts


def timeKernels(compute, count, stream):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    compute.run(count, stream)
    end.record(stream)
    torch.cuda.synchronize()
    return start.elapsed_time(end) / count


def profile(rank, groupName, symmetricOutput, streams):
    rows = []
    computes = {kind: Compute(kind) for kind in ("gemm_square", "gemm_tall", "attention")}
    for kind, compute in computes.items():
        for freeSms in FREE_SMS:
            timeKernels(compute, 5, streams[freeSms])
            barrier()
            milliseconds = maxOverRanks([timeKernels(compute, 40, streams[freeSms])])[0]
            rows.append({"part": "compute_alone", "compute": kind, "freeSms": freeSms, "msPerKernel": milliseconds})
    gemm = computes["gemm_square"]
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
            for freeSms in FREE_SMS:
                barrier()
                stream = streams[freeSms]
                gemmStart = torch.cuda.Event(enable_timing=True)
                gemmEnd = torch.cuda.Event(enable_timing=True)
                gemmStart.record(stream)
                gemm.run(60, stream)
                gemmEnd.record(stream)
                start = time.perf_counter()
                for _ in range(30):
                    collective.call()
                during = (time.perf_counter() - start) * 1000 / 30
                torch.cuda.synchronize()
                values = maxOverRanks([during, gemmStart.elapsed_time(gemmEnd) / 60])
                rows.append({"part": "collective_during_gemm", "implementation": implementation, "bytes": size, "freeSms": freeSms,
                             "msPerCall": values[0], "gemmMsPerKernel": values[1]})
            if rank == 0:
                print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


def layerLoop(rank, groupName, symmetricOutput, streams):
    rows = []
    gemm = Compute("gemm_square")
    layers = 8
    workloads = {"communication_heavy": (1, 256 << 20), "balanced": (4, 64 << 20), "compute_heavy": (16, 16 << 20)}
    configurations = [(implementation, freeSms, "overlap") for implementation in ("nccl", "multimem") for freeSms in FREE_SMS]
    configurations += [(implementation, 0, "sequential") for implementation in ("nccl", "multimem")]
    for workloadName, (kernelsPerLayer, size) in workloads.items():
        collectives = {implementation: Collective(implementation, size, groupName, symmetricOutput) for implementation in ("nccl", "multimem")}
        for implementation, freeSms, mode in configurations:
            collective = collectives[implementation]
            stream = streams[freeSms]
            times = []
            for attempt in range(4):  # first pass is warm-up
                barrier()
                start = time.perf_counter()
                for _ in range(layers):
                    if mode == "overlap":
                        work = collective.start()
                        gemm.run(kernelsPerLayer, stream)
                        collective.wait(work)
                        stream.synchronize()
                    else:
                        collective.call()
                        gemm.run(kernelsPerLayer, stream)
                        stream.synchronize()
                torch.cuda.synchronize()
                elapsed = maxOverRanks([(time.perf_counter() - start) * 1000])[0]
                if attempt > 0:
                    times.append(elapsed)
            rows.append({"part": "loop", "workload": workloadName, "kernelsPerLayer": kernelsPerLayer, "bytes": size, "layers": layers,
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
    rows = profile(rank, groupName, symmetricOutput, streams) if part == "profile" else layerLoop(rank, groupName, symmetricOutput, streams)
    if rank == 0:
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, f"{part}.jsonl"), "a") as output:
            for row in rows:
                row["launch"] = os.environ.get("E5_LAUNCH", "1")
                output.write(json.dumps(row) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
