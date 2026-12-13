"""E3b: multicast teams smaller than the domain, alone and concurrently.

Each team is one mcbench process (one multicast object over the team's GPUs).
Concurrent teams are separate processes started together and run long enough
(about 6 s) that start skew is small. Link data counters (nvidia-smi nvlink
-gt d) are read before and after each case for every GPU involved.

Question: does a multimem team cost only the port capacity of its members,
so that disjoint teams run at their solo rate and teams sharing a GPU split
that GPU's port?
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BINARY = os.path.join(HERE, "bin", "mcbench")
OUTPUT = os.path.join(HERE, "results", "2026-12-04", "teams.jsonl")


def readLinkDataKiB():
    """Return {gpu: (txKiB, rxKiB)} summed over links, from the data counters."""
    text = subprocess.run(["nvidia-smi", "nvlink", "-gt", "d"], capture_output=True, text=True).stdout
    totals = {}
    currentGpu = None
    for line in text.splitlines():
        gpuMatch = re.match(r"GPU (\d+):", line)
        if gpuMatch:
            currentGpu = int(gpuMatch.group(1))
            totals[currentGpu] = [0, 0]
            continue
        counterMatch = re.search(r"Data (Tx|Rx): (\d+) KiB", line)
        if counterMatch and currentGpu is not None:
            slot = 0 if counterMatch.group(1) == "Tx" else 1
            totals[currentGpu][slot] += int(counterMatch.group(2))
    return totals


def runCase(caseName, teams, operation, payloadBytes, iterations, ctasPerRole=8):
    before = readLinkDataKiB()
    processes = []
    startTime = time.time()
    for team in teams:
        command = [BINARY, "--gpus", ",".join(map(str, team)), "--bytes", str(payloadBytes), "--op", operation,
                   "--ctas", str(ctasPerRole), "--iters", str(iterations), "--warmup", "2"]
        processes.append(subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    outputs = []
    for process in processes:
        stdout, stderr = process.communicate()
        try:
            outputs.append(json.loads(stdout.strip().splitlines()[-1]))
        except Exception:
            outputs.append({"status": "parse_error", "stdout": stdout[-300:], "stderr": stderr[-300:]})
    wallSeconds = time.time() - startTime
    after = readLinkDataKiB()
    involved = sorted({gpu for team in teams for gpu in team})
    linkGiB = {gpu: {"txGiB": (after[gpu][0] - before[gpu][0]) / 2**20, "rxGiB": (after[gpu][1] - before[gpu][1]) / 2**20}
               for gpu in involved}
    record = {"case": caseName, "operation": operation, "teams": teams, "payloadBytes": payloadBytes,
              "iterations": iterations, "ctasPerRole": ctasPerRole, "wallSeconds": round(wallSeconds, 3),
              "results": outputs, "linkGiB": linkGiB}
    with open(OUTPUT, "a") as outputFile:
        outputFile.write(json.dumps(record) + "\n")
    rates = [round(output.get("algBandwidthGBs", -1), 1) for output in outputs]
    print(caseName, operation, teams, "algBW per team:", rates, file=sys.stderr, flush=True)
    return record


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    payload = 1 << 30
    # iterations chosen so each process runs about 6 s at about 370 GB/s
    iterations = 2000
    cases = [
        ("team8_alone", [[0, 1, 2, 3, 4, 5, 6, 7]]),
        ("team4_alone", [[0, 1, 2, 3]]),
        ("team2_alone", [[0, 1]]),
        ("two_disjoint_team4", [[0, 1, 2, 3], [4, 5, 6, 7]]),
        ("four_disjoint_team2", [[0, 1], [2, 3], [4, 5], [6, 7]]),
        ("two_team4_sharing_gpu0", [[0, 1, 2, 3], [0, 4, 5, 6]]),
    ]
    for repeat in range(3):
        for operation in ("ag", "rs"):
            for caseName, teams in cases:
                teamSize = len(teams[0])
                # keep each process's run time similar: smaller teams move the same buffer
                runCase(f"{caseName}", teams, operation, payload, iterations // 4 if teamSize == 8 else iterations // 4)


if __name__ == "__main__":
    main()
