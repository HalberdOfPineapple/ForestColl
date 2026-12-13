"""E2.6: AllGather role with a share f of plain stores, against the measured-cost
prediction; link data and raw counters at f = 0, 0.3, 1 (8 CTAs).

Prediction (per payload byte, n GPUs, in-place AllGather):
  egress  = 1.15 (1 - f)/n + 0.125 (1 - f) + 1.14 f (n - 1)/n
  ingress = 1.15 (1 - f) + 1.14 f (n - 1)/n
  algBW   = 420 / max(egress, ingress)
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BINARY = os.path.join(HERE, "bin", "mcbench")
OUTPUT = os.path.join(HERE, "results", "2026-12-04", "ag_hybrid.jsonl")
SHARES = [0, 120, 300, 600, 1000]
GPU_COUNT = 8


def predicted(share):
    egress = 1.15 * (1 - share) / GPU_COUNT + 0.125 * (1 - share) + 1.14 * share * (GPU_COUNT - 1) / GPU_COUNT
    ingress = 1.15 * (1 - share) + 1.14 * share * (GPU_COUNT - 1) / GPU_COUNT
    return 420.0 / max(egress, ingress)


def readCounters(kind):
    text = subprocess.run(["nvidia-smi", "nvlink", "-gt", kind], capture_output=True, text=True).stdout
    totals = {}
    gpu = None
    for line in text.splitlines():
        match = re.match(r"GPU (\d+):", line)
        if match:
            gpu = int(match.group(1))
            totals[gpu] = [0, 0]
            continue
        counter = re.search(r"(Tx|Rx): (\d+) KiB", line)
        if counter and gpu is not None:
            totals[gpu][0 if counter.group(1) == "Tx" else 1] += int(counter.group(2))
    return totals


def run(share, ctas, passes, repeat, withCounters):
    before = (readCounters("d"), readCounters("r")) if withCounters else None
    command = [BINARY, "--gpus", "0,1,2,3,4,5,6,7", "--bytes", str(1 << 30), "--op", "agh", "--ctas", str(ctas), "--threads", "512",
               "--iters", str(passes), "--warmup", "5", "--unicast-permille", str(share)]
    result = json.loads(subprocess.run(command, capture_output=True, text=True).stdout.strip().splitlines()[-1])
    record = {"unicastPerMille": share, "ctas": ctas, "threadsPerCta": 512, "passes": passes, "repeat": repeat,
              "algBandwidthGBs": result["algBandwidthGBs"], "predictedGBs": predicted(share / 1000)}
    if withCounters:
        afterData, afterRaw = readCounters("d"), readCounters("r")
        payloadKiB = (passes + 5) * result["payloadBytes"] / 1024
        record["gpu0PerPayloadByte"] = {
            "dataTx": (afterData[0][0] - before[0][0][0]) / payloadKiB, "dataRx": (afterData[0][1] - before[0][0][1]) / payloadKiB,
            "rawTx": (afterRaw[0][0] - before[1][0][0]) / payloadKiB, "rawRx": (afterRaw[0][1] - before[1][0][1]) / payloadKiB}
    with open(OUTPUT, "a") as output:
        output.write(json.dumps(record) + "\n")
    print(json.dumps(record), file=sys.stderr, flush=True)


def main():
    for repeat in range(2):
        order = SHARES if repeat == 0 else list(reversed(SHARES))
        for ctas in (8, 32):
            for share in order:
                run(share, ctas, 300, repeat, False)
    for share in (0, 300, 1000):
        run(share, 8, 1500, 0, True)


if __name__ == "__main__":
    main()
