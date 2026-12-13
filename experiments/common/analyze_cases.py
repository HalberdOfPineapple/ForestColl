"""Analyze mcmulti case records (from run_cases.py).

For every case: each role's rate (median over repeats), and the modelled wire load on every GPU port,
    load(gpu, direction) = sum over roles of rate x wire bytes per payload byte of that role on that port,
with the per-primitive costs measured earlier (plan 02 and ~/nccl/experiments). If the busiest port's load is
near the raw NVLink ceiling (about 420 GB/s), the roles together fill the port as the cost model says; if it is
well below, something not in the model limits them. Also the measured raw and data link rates of the busiest GPU.

Usage: analyze_cases.py <cases.jsonl> [<summary.json>]
"""
import json
import statistics
import sys
from collections import defaultdict

CEILING = 420.0
RUN_SECONDS = 8.0  # warm-up + window; counters cover the whole run


def roleLoads(entry):
    """{(gpu, 'out'|'in'): wire GB/s} of one entry at its measured rate."""
    rate = entry["algBandwidthGBs"]
    gpus = [int(g) for g in entry["gpus"].split(",")]
    loads = defaultdict(float)
    g = len(gpus)
    op = entry["op"]
    if op in ("ag", "far"):       # multimem.st: issuer egress, every member ingress and a write response on egress
        for gpu in gpus:
            loads[(gpu, "out")] += rate * (1.15 / g + 0.125)
            loads[(gpu, "in")] += rate * 1.15
    if op in ("rs", "far"):       # multimem.ld_reduce: every member egress (replies) and read requests on ingress; issuer ingress
        for gpu in gpus:
            loads[(gpu, "out")] += rate * (1.15 + 0.062 / g)
            loads[(gpu, "in")] += rate * (1.15 / g + 0.239)
    if op in ("p2p", "p2pld"):
        partners = [int(g) for g in entry["dst"].split(",")]
        for gpu, partner in zip(gpus, partners):
            sender, receiver = (gpu, partner) if op == "p2p" else (partner, gpu)
            loads[(sender, "out")] += rate * 1.14
            loads[(receiver, "in")] += rate * 1.14
    return loads


def summarize(path):
    byCase = defaultdict(list)
    order = []
    for line in open(path):
        record = json.loads(line)
        if record.get("status") != "ok":
            continue
        if record["case"] not in byCase:
            order.append(record["case"])
        byCase[record["case"]].append(record)
    rows = []
    for case in order:
        records = byCase[case]
        entryCount = len(records[0]["entries"])
        medianEntries = []
        for index in range(entryCount):
            entry = dict(records[0]["entries"][index])
            entry["algBandwidthGBs"] = statistics.median(r["entries"][index]["algBandwidthGBs"] for r in records)
            entry["allRepeats"] = [round(r["entries"][index]["algBandwidthGBs"], 1) for r in records]
            medianEntries.append(entry)
        total = defaultdict(float)
        for entry in medianEntries:
            for key, value in roleLoads(entry).items():
                total[key] += value
        busiest = max(total, key=total.get)
        gpu = busiest[0]
        links = [r["links"][str(gpu)] for r in records]
        gib = 2**30 / 1e9
        row = {"case": case, "processes": records[0].get("processes", 1),
               "roles": [{"op": e["op"], "gpus": e["gpus"], "dst": e["dst"], "ctas": e["ctas"], "rateGBs": round(e["algBandwidthGBs"], 1),
                          "repeats": e["allRepeats"]} for e in medianEntries],
               "busiestPort": f"GPU {busiest[0]} {busiest[1]}", "modelWireLoadGBs": round(total[busiest], 1),
               "modelWireLoadOverCeiling": round(total[busiest] / CEILING, 3),
               "rawRateGBs": {"out": round(statistics.median(l["rawTxGiB"] for l in links) * gib / RUN_SECONDS, 1),
                              "in": round(statistics.median(l["rawRxGiB"] for l in links) * gib / RUN_SECONDS, 1)},
               "dataRateGBs": {"out": round(statistics.median(l["dataTxGiB"] for l in links) * gib / RUN_SECONDS, 1),
                               "in": round(statistics.median(l["dataRxGiB"] for l in links) * gib / RUN_SECONDS, 1)}}
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = summarize(sys.argv[1])
    if len(sys.argv) > 2:
        json.dump(rows, open(sys.argv[2], "w"), indent=1)
    for row in rows:
        roles = "  ".join(f"{r['op']}[{r['gpus']}]{'->' + r['dst'] if r['dst'] else ''} {r['rateGBs']}" for r in row["roles"])
        print(f"{row['case']:34} | {roles[:110]:110} | {row['busiestPort']:9} load {row['modelWireLoadGBs']:6.1f} ({row['modelWireLoadOverCeiling']:.2f}) "
              f"| raw out/in {row['rawRateGBs']['out']:.0f}/{row['rawRateGBs']['in']:.0f} data {row['dataRateGBs']['out']:.0f}/{row['dataRateGBs']['in']:.0f}")
