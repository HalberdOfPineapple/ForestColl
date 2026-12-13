"""E3c: hybrid two-shot AllReduce predicted by the measured-cost model.

The cost model (e1_bounds/hyperarc_lp.py, COST_MODEL = "measured") predicts
that the best single-box AllReduce sends a share f of the broadcast phase with
plain stores instead of multimem.st: f = 0.13 at 4 GPUs, 0.12 at 8, with a
1.2-2.4% gain over pure two-shot (f = 0). This sweep measures algBW against f.

Predicted wire bytes per payload byte for one GPU (n GPUs, share f):
  egress  = 1.15 + 0.062/n + (1.15/n + 0.125)(1 - f) + 1.14 f (n - 1)/n
  ingress = 0.239 + 1.15/n + 1.15 (1 - f) + 1.14 f (n - 1)/n
  algBW   = 420 / max(egress, ingress)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BINARY = os.path.join(HERE, "bin", "mcbench")
OUTPUT = os.path.join(HERE, "results", "2026-12-04", "hybrid.jsonl")
SHARES_PER_MILLE = [0, 40, 80, 100, 120, 140, 160, 200, 250, 300]
GPU_SETS = {4: "0,1,2,3", 6: "0,1,2,3,4,5", 8: "0,1,2,3,4,5,6,7"}


def predictedAlgBandwidth(gpuCount, share):
    egress = 1.15 + 0.062 / gpuCount + (1.15 / gpuCount + 0.125) * (1 - share) + 1.14 * share * (gpuCount - 1) / gpuCount
    ingress = 0.239 + 1.15 / gpuCount + 1.15 * (1 - share) + 1.14 * share * (gpuCount - 1) / gpuCount
    return 420.0 / max(egress, ingress)


def runOne(gpuCount, perMille, ctas, repeat):
    command = [BINARY, "--gpus", GPU_SETS[gpuCount], "--bytes", str(1 << 30), "--op", "far", "--ctas", str(ctas),
               "--threads", "512", "--iters", "300", "--warmup", "5", "--unicast-permille", str(perMille)]
    result = json.loads(subprocess.run(command, capture_output=True, text=True).stdout.strip().splitlines()[-1])
    record = {"gpuCount": gpuCount, "gpus": GPU_SETS[gpuCount], "unicastPerMille": perMille, "ctas": ctas, "threadsPerCta": 512,
              "repeat": repeat, "algBandwidthGBs": result.get("algBandwidthGBs"), "predictedGBs": predictedAlgBandwidth(gpuCount, perMille / 1000)}
    with open(OUTPUT, "a") as output:
        output.write(json.dumps(record) + "\n")
    print(gpuCount, ctas, perMille, repeat, record["algBandwidthGBs"], round(record["predictedGBs"], 1), file=sys.stderr, flush=True)


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    for repeat in range(3):
        for gpuCount in (8, 4, 6):
            for ctas in (8, 16):
                # rotate the order of shares each repeat so drift does not align with f
                rotation = repeat * 3 % len(SHARES_PER_MILLE)
                for perMille in SHARES_PER_MILLE[rotation:] + SHARES_PER_MILLE[:rotation]:
                    runOne(gpuCount, perMille, ctas, repeat)


if __name__ == "__main__":
    main()
