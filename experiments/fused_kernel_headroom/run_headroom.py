"""Runs plan 09: one launch of fused_bench.py per collective, shape, NCCL CTA setting and round.

Launches with NCCL's own CTA choice time every arm. Launches with a fixed CTA count time only the arms that
use NCCL, because the other arms do not depend on it. Raw output of every launch is kept under OUTPUT_DIR/raw.

Usage: python run_headroom.py OUTPUT_DIR [--rounds 3] [--torchrun torchrun]
The torchrun given must belong to a Python environment that has PyTorch and Flux.
"""
import argparse
import os
import subprocess
import time

HIDDEN = 8192
ROWS = [2048, 8192, 32768]
SLICE_WIDTHS = [1024, 2048, 4096]
COLLECTIVES = ["allgather", "reducescatter"]
NCCL_CTA_SETTINGS = [None, 64]  # None: NCCL chooses
ARMS_ALL = "collective_16_bytes,collective_alone,gemm_alone_torch,gemm_alone_flux,sequential,fused_flux,split_pieces_torch"
ARMS_NCCL_ONLY = "collective_16_bytes,collective_alone,gemm_alone_torch,sequential"
LAUNCH_TIMEOUT_S = 300
# Settings of Flux's own launcher (launch.sh in the Flux repository), needed by its shared-memory setup.
FLUX_ENVIRONMENT = {"NVSHMEM_BOOTSTRAP": "UID", "NVSHMEM_DISABLE_CUDA_VMM": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                    "CUDA_MODULE_LOADING": "LAZY", "BYTED_TORCH_BYTECCL": "O0", "NVSHMEM_SYMMETRIC_SIZE": "8000000000"}


def utcNow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def launchEnvironment(ncclCtas):
    environment = dict(os.environ)
    environment.update(FLUX_ENVIRONMENT)
    environment["FUSED_BENCH_STACK_DUMP_S"] = str(LAUNCH_TIMEOUT_S - 60)
    for name in ("NCCL_MIN_CTAS", "NCCL_MAX_CTAS"):
        environment.pop(name, None)
        if ncclCtas is not None:
            environment[name] = str(ncclCtas)
    return environment


def shapesInRotatedOrder(roundIndex):
    shapes = [(rows, width) for rows in ROWS for width in SLICE_WIDTHS]
    shift = (roundIndex * 4) % len(shapes)
    return shapes[shift:] + shapes[:shift]


def runLaunch(arguments, collective, rows, width, ncclCtas, roundIndex, sessionLog, arms=None, extraArguments=(),
              variant="", outputName="headroom.jsonl"):
    """One launch of fused_bench.py. arms: defaults to all arms with NCCL's own CTA choice and to the NCCL arms otherwise.
    variant: added to the launch label; extraArguments: passed on to fused_bench.py."""
    setting = "nccl_choice" if ncclCtas is None else f"nccl_{ncclCtas}ctas"
    label = f"{collective}_rows{rows}_width{width}_{setting}{variant}_round{roundIndex}"
    if arms is None:
        arms = ARMS_ALL if ncclCtas is None else ARMS_NCCL_ONLY
    workerPath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fused_bench.py")
    command = [arguments.torchrun, "--node_rank=0", "--nproc_per_node=8", "--nnodes=1", "--rdzv_endpoint=127.0.0.1:23456",
               workerPath, "--collective", collective, "--hidden", str(HIDDEN), "--shapes", f"{rows}:{width}",
               "--arms", arms, "--launch-label", label,
               "--output", os.path.join(arguments.outputDirectory, outputName), *extraArguments]
    startUtc = utcNow()
    with open(os.path.join(arguments.outputDirectory, "raw", label + ".log"), "w") as rawLog:
        try:
            exitCode = subprocess.run(command, env=launchEnvironment(ncclCtas), stdout=rawLog, stderr=subprocess.STDOUT,
                                      timeout=LAUNCH_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            exitCode = "timeout"
    sessionLog.write(f"{startUtc} {utcNow()} {label} exit={exitCode}\n")
    sessionLog.flush()
    print(f"{utcNow()} {label} exit={exitCode}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outputDirectory")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--torchrun", default="torchrun")
    arguments = parser.parse_args()
    os.makedirs(os.path.join(arguments.outputDirectory, "raw"), exist_ok=True)
    with open(os.path.join(arguments.outputDirectory, "session.txt"), "a") as sessionLog:
        sessionLog.write(f"{utcNow()} start rounds={arguments.rounds}\n")
        for roundIndex in range(arguments.rounds):
            for rows, width in shapesInRotatedOrder(roundIndex):
                for collective in COLLECTIVES:
                    for ncclCtas in NCCL_CTA_SETTINGS:
                        runLaunch(arguments, collective, rows, width, ncclCtas, roundIndex, sessionLog)
        sessionLog.write(f"{utcNow()} end\n")


if __name__ == "__main__":
    main()
