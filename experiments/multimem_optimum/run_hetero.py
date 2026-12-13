"""Heterogeneous topologies: optimal AllReduce with and without in-switch
operations (H100 semantics), with free and with equal root shares."""
import json
import sys
import time

from general_lp import solve

H100 = 478.0
A100 = 300.0
CASES = {
    "two_h100_boxes_b50": [dict(gpus=8, nvlink=H100, nic=50, multimem=True), dict(gpus=8, nvlink=H100, nic=50, multimem=True)],
    "h100_box_plus_a100_box": [dict(gpus=8, nvlink=H100, nic=50, multimem=True), dict(gpus=8, nvlink=A100, nic=25, multimem=False)],
    "h100_box_plus_half_box": [dict(gpus=8, nvlink=H100, nic=50, multimem=True), dict(gpus=4, nvlink=H100, nic=50, multimem=True)],
    "h100_box_plus_7gpu_box": [dict(gpus=8, nvlink=H100, nic=50, multimem=True), dict(gpus=7, nvlink=H100, nic=50, multimem=True)],
    "h100_boxes_nic50_and_nic100": [dict(gpus=8, nvlink=H100, nic=50, multimem=True), dict(gpus=8, nvlink=H100, nic=100, multimem=True)],
    "h100_box_with_two_nicless_gpus": [dict(gpus=8, nvlink=H100, nic=[50, 50, 50, 50, 50, 50, 0, 0], multimem=True), dict(gpus=8, nvlink=H100, nic=50, multimem=True)],
}

with open("results/2026-12-04/hetero.jsonl", "a") as output:
    for name, domains in CASES.items():
        row = {"case": name, "domains": domains}
        for collective in ("allreduce", "allreduce_equal"):
            for semantics in ("none", "h100"):
                startTime = time.time()
                result = solve({"domains": domains}, collective, semantics)
                row[f"{collective}_{semantics}"] = result.get("timePerByte")
                if collective == "allreduce":
                    row[f"rootRates_{semantics}"] = result.get("rootRates")
                print(name, collective, semantics, result.get("timePerByte"), f"{time.time()-startTime:.1f}s", file=sys.stderr, flush=True)
        output.write(json.dumps(row) + "\n")
        output.flush()
