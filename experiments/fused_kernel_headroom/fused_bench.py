"""Times the arms of plan 09 for a list of shapes in one launch. One process per GPU, started by torchrun
(see run_headroom.py). Process 0 appends one JSON line per shape and arm to the output file.

Collective "allgather":     per GPU input piece (rows / gpus) x hidden, weight slice width x hidden,
                            gathered input rows x hidden, output rows x width.
Collective "reducescatter": per GPU input slice rows x width, weight slice hidden x width,
                            full output rows x hidden, result (rows / gpus) x hidden.

Usage: torchrun --nproc_per_node 8 fused_bench.py --collective allgather --hidden 8192 \
           --shapes 8192:4096,2048:1024 --arms collective_alone,fused_flux --output FILE
"""
import argparse
import faulthandler
import json
import os
import time

import torch
import torch.distributed as dist

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
DTYPE = torch.bfloat16  # replaced in main() by the data type given on the command line
BYTES_PER_ELEMENT = 2
FLUX_ARMS = {"gemm_alone_flux", "fused_flux"}
ALL_ARMS = ["collective_16_bytes", "collective_alone", "gemm_alone_torch", "gemm_alone_flux", "sequential",
            "fused_flux", "split_pieces_torch"]


def parseArguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collective", choices=["allgather", "reducescatter"], required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--shapes", required=True, help="comma-separated rows:width pairs")
    parser.add_argument("--arms", required=True, help="comma-separated arm names")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    parser.add_argument("--flux-fuse-reduction", action="store_true",
                        help="reducescatter only: Flux adds the partial results inside the GEMM kernel (float16 only)")
    parser.add_argument("--warmup-calls", type=int, default=10)
    parser.add_argument("--timed-calls", type=int, default=30)
    parser.add_argument("--launch-label", default="")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def startProcessGroup(needsFlux):
    """Joins the 8 processes. Flux needs its own shared-memory setup on top of the PyTorch group."""
    if needsFlux:
        import flux.testing
        return flux.testing.initialize_distributed()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl")
    return dist.new_group(ranks=list(range(dist.get_world_size())), backend="nccl")


def randomMatrix(rows, columns):
    # Small values, so that sums of thousands of products stay well inside the bfloat16 range.
    return (torch.randn(rows, columns, device="cuda", dtype=torch.float32) * 0.01).to(DTYPE)


def timeCalls(group, operation, warmupCalls, timedCalls):
    """Host time of each call, in ms, on this process. Every call starts from idle GPUs."""
    durationsMs = []
    for callIndex in range(warmupCalls + timedCalls):
        dist.barrier(group=group)
        torch.cuda.synchronize()
        startNs = time.perf_counter_ns()
        operation()
        torch.cuda.synchronize()
        endNs = time.perf_counter_ns()
        if callIndex >= warmupCalls:
            durationsMs.append((endNs - startNs) / 1e6)
    return durationsMs


def collectFromAllProcesses(group, values):
    """Returns values[process][call] gathered from the 8 processes (same list on every process)."""
    local = torch.tensor(values, device="cuda", dtype=torch.float64)
    gathered = torch.empty(group.size() * local.numel(), device="cuda", dtype=torch.float64)
    dist.all_gather_into_tensor(gathered, local, group=group)
    return gathered.view(group.size(), local.numel()).tolist()


def buildAllGatherArms(group, rows, width, hidden, armNames, fluxFuseReduction=False):
    """Returns ({arm: operation}, {arm: tensor that holds its result}, payload bytes)."""
    gpus = group.size()
    inputPiece = randomMatrix(rows // gpus, hidden)
    weightSlice = randomMatrix(width, hidden)
    weightTransposed = weightSlice.t().contiguous()
    gathered = torch.zeros(rows, hidden, device="cuda", dtype=DTYPE)
    tinyPiece = torch.zeros(8, device="cuda", dtype=DTYPE)
    tinyGathered = torch.zeros(8 * gpus, device="cuda", dtype=DTYPE)
    results = {name: torch.zeros(rows, width, device="cuda", dtype=DTYPE) for name in ("sequential", "gemm_alone_flux", "fused_flux")}
    dist.all_gather_into_tensor(gathered, inputPiece, group=group)

    def collectiveAlone():
        dist.all_gather_into_tensor(gathered, inputPiece, group=group)

    def gemmAloneTorch():
        torch.matmul(gathered, weightSlice.t(), out=results["sequential"])

    def sequential():
        collectiveAlone()
        gemmAloneTorch()

    arms = {
        "collective_16_bytes": lambda: dist.all_gather_into_tensor(tinyGathered, tinyPiece, group=group),
        "collective_alone": collectiveAlone,
        "gemm_alone_torch": gemmAloneTorch,
        "sequential": sequential,
    }
    if FLUX_ARMS & set(armNames):
        import flux
        import flux.testing
        gemmOnly = flux.GemmOnly(input_dtype=DTYPE, weight_dtype=DTYPE, output_dtype=DTYPE, transpose_weight=True, use_fp8_gemm=False)
        fusedKernel = flux.AGKernel(group, flux.testing.NNODES(), rows, width, hidden, DTYPE, output_dtype=DTYPE, use_pdl=False)
        allGatherOption = flux.AllGatherOption()  # defaults: Flux picks the transfer pattern for this machine
        arms["gemm_alone_flux"] = lambda: gemmOnly.forward(
            gathered, weightTransposed, bias=None, output_buf=results["gemm_alone_flux"], input_scale=None,
            weight_scale=None, output_scale=None, fast_accum=False)
        arms["fused_flux"] = lambda: fusedKernel.forward(
            inputPiece, weightTransposed, bias=None, output=results["fused_flux"], input_scale=None, weight_scale=None,
            output_scale=None, fast_accum=False, gathered_input=None, transpose_weight=True, all_gather_option=allGatherOption)
    if "split_pieces_torch" in armNames:
        import torch.distributed._symmetric_memory as symmetricMemory
        symmetricMemory.enable_symm_mem_for_group(group.group_name)
        splitHolder = {}

        def splitPieces():
            _, outputs = symmetricMemory._fused_all_gather_matmul(inputPiece, [weightTransposed], gather_dim=0, group_name=group.group_name)
            splitHolder["output"] = outputs[0]
        arms["split_pieces_torch"] = splitPieces
        results["split_pieces_torch"] = splitHolder
    return arms, results, rows * hidden * BYTES_PER_ELEMENT


def buildReduceScatterArms(group, rows, width, hidden, armNames, fluxFuseReduction=False):
    gpus = group.size()
    inputSlice = randomMatrix(rows, width)
    weightSlice = randomMatrix(hidden, width)
    fullOutput = torch.zeros(rows, hidden, device="cuda", dtype=DTYPE)
    tinyFull = torch.zeros(8 * gpus, device="cuda", dtype=DTYPE)
    tinyResult = torch.zeros(8, device="cuda", dtype=DTYPE)
    results = {"sequential": torch.zeros(rows // gpus, hidden, device="cuda", dtype=DTYPE),
               "gemm_alone_flux": torch.zeros(rows, hidden, device="cuda", dtype=DTYPE)}

    def collectiveAlone():
        dist.reduce_scatter_tensor(results["sequential"], fullOutput, group=group)

    def gemmAloneTorch():
        torch.matmul(inputSlice, weightSlice.t(), out=fullOutput)

    def sequential():
        gemmAloneTorch()
        collectiveAlone()

    arms = {
        "collective_16_bytes": lambda: dist.reduce_scatter_tensor(tinyResult, tinyFull, group=group),
        "collective_alone": collectiveAlone,
        "gemm_alone_torch": gemmAloneTorch,
        "sequential": sequential,
    }
    gemmAloneTorch()
    if FLUX_ARMS & set(armNames):
        import flux
        import flux.testing
        gemmOnly = flux.GemmOnly(DTYPE, DTYPE, DTYPE, transpose_weight=False, use_fp8_gemm=False)
        paddedRows = (rows + 1023) // 1024 * 1024
        fusedKernel = flux.GemmRS(group, flux.testing.NNODES(), paddedRows, hidden, DTYPE, DTYPE, transpose_weight=False,
                                  fuse_reduction=fluxFuseReduction, ring_reduction=False)
        reduceScatterOption = flux.ReduceScatterOption()
        fusedHolder = {}

        def fused():
            fusedHolder["output"] = fusedKernel.forward(
                inputSlice, weightSlice, bias=None, input_scale=None, weight_scale=None, output_scale=None,
                fast_accum=False, reduce_scatter_option=reduceScatterOption)
        arms["gemm_alone_flux"] = lambda: gemmOnly.forward(
            inputSlice, weightSlice, bias=None, output_buf=results["gemm_alone_flux"], input_scale=None,
            weight_scale=None, output_scale=None, fast_accum=False)
        arms["fused_flux"] = fused
        results["fused_flux"] = fusedHolder
    if "split_pieces_torch" in armNames:
        import torch.distributed._symmetric_memory as symmetricMemory
        symmetricMemory.enable_symm_mem_for_group(group.group_name)
        weightTransposed = weightSlice.t().contiguous()
        splitHolder = {}

        def splitPieces():
            splitHolder["output"] = symmetricMemory._fused_matmul_reduce_scatter(inputSlice, weightTransposed, "sum", scatter_dim=0, group_name=group.group_name)
        arms["split_pieces_torch"] = splitPieces
        results["split_pieces_torch"] = splitHolder
    return arms, results, rows * hidden * BYTES_PER_ELEMENT


def resultTensor(entry):
    return entry["output"] if isinstance(entry, dict) else entry


def compareWithSequential(results, armName):
    """Largest absolute difference between an arm's result and the sequential result, and the largest value."""
    reference = resultTensor(results["sequential"]).float()
    candidate = resultTensor(results[armName]).float()
    return {"maxAbsDifference": (reference - candidate).abs().max().item(), "maxAbsValue": reference.abs().max().item(),
            "bitwiseEqual": bool(torch.equal(reference, candidate))}


def softwareVersions():
    versions = {"torch": torch.__version__, "ncclLoaded": ".".join(map(str, torch.cuda.nccl.version())),
                "gpu": torch.cuda.get_device_name(0)}
    try:
        import flux
        versions["flux"] = flux.__version__
    except ImportError:
        versions["flux"] = None
    for name in ("NCCL_MIN_CTAS", "NCCL_MAX_CTAS"):
        versions[name] = os.environ.get(name)
    return versions


def main():
    global DTYPE
    arguments = parseArguments()
    DTYPE = DTYPES[arguments.dtype]
    stackDumpAfterS = int(os.environ.get("FUSED_BENCH_STACK_DUMP_S", "0"))
    if stackDumpAfterS:  # debugging aid for a launch that hangs
        faulthandler.dump_traceback_later(stackDumpAfterS, exit=True)
    unknown = set(arguments.arms.split(",")) - set(ALL_ARMS)
    assert not unknown, f"unknown arms {unknown}"
    # Fixed order: the sequential arm runs before the arms whose results are compared with it.
    armNames = [name for name in ALL_ARMS if name in arguments.arms.split(",")]
    group = startProcessGroup(needsFlux=bool(FLUX_ARMS & set(armNames)))
    isWriter = group.rank() == 0
    builders = {"allgather": buildAllGatherArms, "reducescatter": buildReduceScatterArms}
    for shape in arguments.shapes.split(","):
        rows, width = map(int, shape.split(":"))
        arms, results, payloadBytes = builders[arguments.collective](group, rows, width, arguments.hidden, armNames,
                                                                     arguments.flux_fuse_reduction)
        for armName in armNames:
            localTimesMs = timeCalls(group, arms[armName], arguments.warmup_calls, arguments.timed_calls)
            timesMsPerProcess = collectFromAllProcesses(group, localTimesMs)
            record = {
                "collective": arguments.collective, "rows": rows, "sliceWidth": width, "hidden": arguments.hidden,
                "payloadBytes": payloadBytes, "gpus": group.size(), "arm": armName, "launchLabel": arguments.launch_label,
                "warmupCalls": arguments.warmup_calls, "timedCalls": arguments.timed_calls,
                "dtype": arguments.dtype, "fluxFuseReduction": arguments.flux_fuse_reduction,
                "timesMsPerProcess": timesMsPerProcess, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **softwareVersions(),
            }
            if armName in ("fused_flux", "split_pieces_torch") and "sequential" in armNames:
                # The sequential arm ran before this one (order of ALL_ARMS), so its result is in place.
                differences = collectFromAllProcesses(group, list(compareWithSequential(results, armName).values()))
                record["maxAbsDifferencePerProcess"] = [row[0] for row in differences]
                record["maxAbsValuePerProcess"] = [row[1] for row in differences]
                record["bitwiseEqualPerProcess"] = [bool(row[2]) for row in differences]
            if isWriter:
                with open(arguments.output, "a") as output:
                    output.write(json.dumps(record) + "\n")
                print(f"{arguments.collective} rows {rows} width {width} {armName}: "
                      f"{sorted(max(column) for column in zip(*timesMsPerProcess))[len(localTimesMs) // 2]:.3f} ms", flush=True)
        del arms, results
        torch.cuda.empty_cache()
    dist.barrier(group=group)


if __name__ == "__main__":
    main()
