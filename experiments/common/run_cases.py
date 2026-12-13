"""Run named mcmulti cases and record rates and NVLink counters.

A case is a list of spec strings; each spec string is one mcmulti process
(normally one: several roles in one process). Counters (nvidia-smi nvlink
-gt d and -gt r, summed over links per GPU) are read before and after.
Usage from a plan's runner: runCases(outputPath, [(name, [spec, ...]), ...], repeats)
"""
import json
import os
import re
import subprocess
import sys

BINARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "mcmulti")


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


def runCase(name, specs, warmupSeconds=2.0, windowSeconds=6.0):
    before = (readCounters("d"), readCounters("r"))
    processes = [subprocess.Popen([BINARY, "--spec", spec, "--warmup-s", str(warmupSeconds), "--window-s", str(windowSeconds)],
                                  stdout=subprocess.PIPE, text=True) for spec in specs]
    entries = []
    for process in processes:
        output = process.communicate()[0].strip().splitlines()[-1]
        result = json.loads(output)
        if result.get("status") != "ok":
            return {"case": name, "specs": specs, "status": result}
        entries.extend(result["entries"])
    after = (readCounters("d"), readCounters("r"))
    # counters as GiB over the whole run (set-up fills are local and do not use NVLink)
    links = {gpu: {"dataTxGiB": (after[0][gpu][0] - before[0][gpu][0]) / 2**20, "dataRxGiB": (after[0][gpu][1] - before[0][gpu][1]) / 2**20,
                   "rawTxGiB": (after[1][gpu][0] - before[1][gpu][0]) / 2**20, "rawRxGiB": (after[1][gpu][1] - before[1][gpu][1]) / 2**20}
             for gpu in before[0]}
    return {"case": name, "specs": specs, "processes": len(specs), "status": "ok", "entries": entries, "links": links}


def runCases(outputPath, cases, repeats=2):
    os.makedirs(os.path.dirname(outputPath), exist_ok=True)
    with open(outputPath, "a") as output:
        for repeat in range(repeats):
            order = cases if repeat % 2 == 0 else list(reversed(cases))
            for name, specs in order:
                record = runCase(name, specs)
                record["repeat"] = repeat
                output.write(json.dumps(record) + "\n")
                output.flush()
                rates = [(entry["op"], entry["gpus"], round(entry["algBandwidthGBs"], 1)) for entry in record.get("entries", [])]
                print(repeat, name, rates if rates else record["status"], file=sys.stderr, flush=True)
