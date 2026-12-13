"""E4: AllReduce implementations across message sizes, alone and next to a GEMM.

Arms (8 GPUs, bfloat16, sum):
  nccl        torch.distributed.all_reduce (NCCL bundled with torch)
  one_shot    torch.ops.symm_mem.one_shot_all_reduce
  two_shot    torch.ops.symm_mem.two_shot_all_reduce_
  multimem    torch.ops.symm_mem.multimem_all_reduce_
Part 1: time per call for sizes 4 KiB .. 256 MiB (CUDA events around 50 calls
after 10 warm-up calls, barrier before each arm and size).
Part 2: a 8192 x 8192 x 8192 bfloat16 GEMM loop on a second stream; each arm
runs back-to-back calls of one size on the main stream at the same time. Records
GEMM TFLOP/s and AllReduce time alone and together.
Run: torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port 29541 run_small.py
"""
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

SIZES = [4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20]
ARMS = os.environ.get("E4_ARMS", "nccl,one_shot,two_shot,multimem").split(",")
WARMUP = 10
CALLS = 50


def maxOverRanks(tensor):
    """Element-wise maximum over ranks, with an all-gather so that a forced
    AllReduce algorithm (NCCL_ALGO, E3.3) does not apply to it."""
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return torch.stack(gathered).max(dim=0).values


def syncRanks():
    """Barrier built on an all-gather (dist.barrier uses an AllReduce)."""
    token = torch.zeros(1, device="cuda")
    maxOverRanks(token)
    torch.cuda.synchronize()


def makeRunner(arm, buffer, elementCount, groupName):
    view = buffer[:elementCount]
    if arm == "nccl":
        return lambda: dist.all_reduce(view)
    if arm == "one_shot":
        return lambda: torch.ops.symm_mem.one_shot_all_reduce(view, "sum", groupName)
    if arm == "two_shot":
        return lambda: torch.ops.symm_mem.two_shot_all_reduce_(view, "sum", groupName)
    if arm == "multimem":
        return lambda: torch.ops.symm_mem.multimem_all_reduce_(view, "sum", groupName)
    raise ValueError(arm)


def timeCalls(runner, calls):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        runner()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / calls  # milliseconds per call


def sizeSweep(buffer, groupName, rank):
    rows = []
    for size in SIZES:
        elementCount = size // 2
        for arm in ARMS:
            runner = makeRunner(arm, buffer, elementCount, groupName)
            try:
                syncRanks()
                for _ in range(WARMUP):
                    runner()
                torch.cuda.synchronize()
                syncRanks()
                milliseconds = timeCalls(runner, CALLS)
                status = "ok"
            except Exception as error:  # an arm may not support a size
                milliseconds = None
                status = repr(error)[:200]
                torch.cuda.synchronize()
            timing = maxOverRanks(torch.tensor([milliseconds if milliseconds is not None else -1.0], device="cuda"))
            if rank == 0:
                rows.append({"part": "size", "arm": arm, "bytes": size, "msPerCall": timing.item() if milliseconds is not None else None,
                             "status": status})
                print(arm, size, rows[-1]["msPerCall"], status, file=sys.stderr, flush=True)
    return rows


def gemmLoop(matrixA, matrixB, output, iterations, stream):
    with torch.cuda.stream(stream):
        for _ in range(iterations):
            torch.matmul(matrixA, matrixB, out=output)


def coRun(buffer, groupName, rank, size, freeSms=0):
    """freeSms > 0 (E3.4): the GEMM runs on a green context with all but freeSms SMs."""
    dimension = 8192
    matrixA = torch.randn(dimension, dimension, dtype=torch.bfloat16, device="cuda")
    matrixB = torch.randn(dimension, dimension, dtype=torch.bfloat16, device="cuda")
    output = torch.empty(dimension, dimension, dtype=torch.bfloat16, device="cuda")
    if freeSms > 0:
        smCount = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        greenContext = torch.cuda.green_contexts.GreenContext.create(num_sms=smCount - freeSms)
        gemmStream = greenContext.Stream()
    else:
        gemmStream = torch.cuda.Stream()
    flopsPerGemm = 2 * dimension ** 3
    gemmIterations = 60

    def timeGemm():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(gemmStream)
        gemmLoop(matrixA, matrixB, output, gemmIterations, gemmStream)
        end.record(gemmStream)
        return start, end

    rows = []
    # GEMM alone
    gemmLoop(matrixA, matrixB, output, 5, gemmStream)
    torch.cuda.synchronize()
    syncRanks()
    start, end = timeGemm()
    torch.cuda.synchronize()
    gemmAloneMs = start.elapsed_time(end)
    for arm in ARMS:
        runner = makeRunner(arm, buffer, size // 2, groupName)
        for _ in range(WARMUP):
            runner()
        torch.cuda.synchronize()
        syncRanks()
        commAloneMs = timeCalls(runner, CALLS)
        # together: start the GEMM loop, then issue AllReduce calls until it ends
        syncRanks()
        start, end = timeGemm()
        commStart = torch.cuda.Event(enable_timing=True)
        commEnd = torch.cuda.Event(enable_timing=True)
        # Every rank must issue the same number of collective calls, or symmetric-memory kernels deadlock.
        commStart.record()
        calls = 80
        for _ in range(calls):
            runner()
        commEnd.record()
        torch.cuda.synchronize()
        gemmTogetherMs = start.elapsed_time(end)
        commTogetherMs = commStart.elapsed_time(commEnd) / max(calls, 1)
        values = maxOverRanks(torch.tensor([gemmAloneMs, gemmTogetherMs, commAloneMs, commTogetherMs], device="cuda"))
        if rank == 0:
            gemmAlone, gemmTogether, commAlone, commTogether = values.tolist()
            rows.append({"part": "corun", "arm": arm, "bytes": size, "freeSms": freeSms, "gemmTflopsAlone": flopsPerGemm * gemmIterations / gemmAlone / 1e9,
                         "gemmTflopsTogether": flopsPerGemm * gemmIterations / gemmTogether / 1e9, "commMsAlone": commAlone,
                         "commMsTogether": commTogether, "callsDuringGemm": calls})
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


def main():
    localRank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(localRank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", localRank))
    rank = dist.get_rank()
    groupName = dist.group.WORLD.group_name
    buffer = symm_mem.empty(max(SIZES) // 2, dtype=torch.bfloat16, device="cuda")
    symm_mem.rendezvous(buffer, groupName)
    buffer.fill_(1.0)
    parts = os.environ.get("E4_PARTS", "size,corun").split(",")
    os.makedirs("results/2026-12-04", exist_ok=True)
    if "size" in parts:
        rows = sizeSweep(buffer, groupName, rank)
        if rank == 0:
            with open("results/2026-12-04/small.jsonl", "a") as output:
                for row in rows:
                    output.write(json.dumps(row) + "\n")
    if "green" in parts:
        for freeSms in (0, 8, 16, 32):
            for size in (1 << 20, 64 << 20):
                rows = coRun(buffer, groupName, rank, size, freeSms)
                if rank == 0:
                    with open("results/2026-12-04/corun_green.jsonl", "a") as output:
                        for row in rows:
                            output.write(json.dumps(row) + "\n")
    if "corun" in parts:
        # E4_TAG records the NCCL settings of this launch (E3.3); empty for E3.2.
        tag = os.environ.get("E4_TAG", "")
        outputName = "results/2026-12-04/corun_ctas.jsonl" if tag else "results/2026-12-04/corun.jsonl"
        for size in (1 << 20, 64 << 20):
            rows = coRun(buffer, groupName, rank, size)
            if rank == 0:
                with open(outputName, "a") as output:
                    for row in rows:
                        if tag:
                            row["ncclSetting"] = tag
                        output.write(json.dumps(row) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
