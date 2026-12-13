"""E3c follow-up: link data and raw bytes of the hybrid AllReduce at f = 0,
0.12 and 0.3 on 8 GPUs, to see which bytes grow when plain stores are mixed
with multimem. Counters: nvidia-smi nvlink -gt d (data) and -gt r (raw), read
before and after one long run; per payload byte = counter difference ÷
(passes × payload bytes). Interleaved over 3 repeats.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BINARY = os.path.join(HERE, "bin", "mcbench")
OUTPUT = os.path.join(HERE, "results", "2026-12-04", "hybrid_links.jsonl")
PAYLOAD = 1 << 30
PASSES = 1500
WARMUP = 5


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


def runOne(perMille, repeat):
    beforeData = readCounters("d")
    beforeRaw = readCounters("r")
    command = [BINARY, "--gpus", "0,1,2,3,4,5,6,7", "--bytes", str(PAYLOAD), "--op", "far", "--ctas", "8", "--threads", "512",
               "--iters", str(PASSES), "--warmup", str(WARMUP), "--unicast-permille", str(perMille)]
    result = json.loads(subprocess.run(command, capture_output=True, text=True).stdout.strip().splitlines()[-1])
    afterData = readCounters("d")
    afterRaw = readCounters("r")
    # setup fills are local (no NVLink); passes include warm-up
    payloadKiB = (PASSES + WARMUP) * result["payloadBytes"] / 1024
    perGpu = {}
    for gpu in range(8):
        perGpu[gpu] = {"dataTx": (afterData[gpu][0] - beforeData[gpu][0]) / payloadKiB,
                       "dataRx": (afterData[gpu][1] - beforeData[gpu][1]) / payloadKiB,
                       "rawTx": (afterRaw[gpu][0] - beforeRaw[gpu][0]) / payloadKiB,
                       "rawRx": (afterRaw[gpu][1] - beforeRaw[gpu][1]) / payloadKiB}
    record = {"unicastPerMille": perMille, "repeat": repeat, "algBandwidthGBs": result["algBandwidthGBs"], "perGpu": perGpu}
    with open(OUTPUT, "a") as output:
        output.write(json.dumps(record) + "\n")
    gpu0 = perGpu[0]
    print(perMille, repeat, result["algBandwidthGBs"], {key: round(value, 3) for key, value in gpu0.items()}, file=sys.stderr, flush=True)


if __name__ == "__main__":
    for repeat in range(3):
        for perMille in ([0, 120, 300] if repeat % 2 == 0 else [300, 120, 0]):
            runOne(perMille, repeat)
