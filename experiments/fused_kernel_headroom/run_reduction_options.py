"""Runs E9.3 of plan 09: GEMM + ReduceScatter with Flux's two ways of adding the 8 partial results.

Variants: bfloat16 with a separate adding step, float16 with a separate adding step, float16 with adding inside the
kernel (Flux builds that kernel for float16 only). The three variants of one shape run directly after each other.
NCCL's CTA count is fixed to 64 in every launch.

Usage: python run_reduction_options.py OUTPUT_DIR [--rounds 3] [--torchrun torchrun]
"""
import argparse
import os

from run_headroom import ARMS_ALL, runLaunch, shapesInRotatedOrder, utcNow

NCCL_CTAS = 64
ARMS_INSIDE_KERNEL = "collective_alone,gemm_alone_torch,gemm_alone_flux,sequential,fused_flux"
# (label suffix, arms, extra arguments of fused_bench.py)
VARIANTS = [
    ("_bfloat16_separate", ARMS_ALL, ["--dtype", "bfloat16"]),
    ("_float16_separate", ARMS_ALL, ["--dtype", "float16"]),
    ("_float16_inside", ARMS_INSIDE_KERNEL, ["--dtype", "float16", "--flux-fuse-reduction"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outputDirectory")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--torchrun", default="torchrun")
    arguments = parser.parse_args()
    os.makedirs(os.path.join(arguments.outputDirectory, "raw"), exist_ok=True)
    with open(os.path.join(arguments.outputDirectory, "session.txt"), "a") as sessionLog:
        sessionLog.write(f"{utcNow()} start reduction options rounds={arguments.rounds}\n")
        for roundIndex in range(arguments.rounds):
            for rows, width in shapesInRotatedOrder(roundIndex):
                for variant, arms, extraArguments in VARIANTS:
                    runLaunch(arguments, "reducescatter", rows, width, NCCL_CTAS, roundIndex, sessionLog, arms=arms,
                              extraArguments=extraArguments, variant=variant, outputName="reduction_options.jsonl")
        sessionLog.write(f"{utcNow()} end reduction options\n")


if __name__ == "__main__":
    main()
