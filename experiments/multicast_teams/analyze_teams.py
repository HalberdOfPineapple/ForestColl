"""Summarize E3b team runs: rate per team (median over repeats) and link data
bytes per payload byte for each GPU, against the port model."""
import json
import statistics
from collections import defaultdict

rates = defaultdict(list)
linkRatios = defaultdict(list)
for line in open("results/2026-12-04/teams.jsonl"):
    record = json.loads(line)
    key = (record["case"], record["operation"])
    perTeamRates = [result.get("algBandwidthGBs", float("nan")) for result in record["results"]]
    rates[key].append(perTeamRates)
    # payload bytes each GPU's process moved: (warmup + iterations) passes of payloadBytes
    for team, result in zip(record["teams"], record["results"]):
        passes = record["iterations"] + 2
        payloadGiB = passes * result["payloadBytes"] / 2**30
        for gpu in team:
            link = record["linkGiB"][str(gpu)]
            linkRatios[(key, gpu)].append((link["txGiB"] / payloadGiB, link["rxGiB"] / payloadGiB))

print(f"{'case':26}{'op':4}{'teams':>6} | {'median algBW per team (GB/s)':40} | link tx, rx per payload byte (GPU 0; GPU 1)")
for key in sorted(rates):
    caseName, operation = key
    perTeam = list(zip(*rates[key]))
    medians = [round(statistics.median(values), 1) for values in perTeam]
    gpu0 = [statistics.median(v) for v in zip(*linkRatios[(key, 0)])]
    gpu1 = [statistics.median(v) for v in zip(*linkRatios[(key, 1)])]
    print(f"{caseName:26}{operation:4}{len(perTeam):>6} | {str(medians):40} | ({gpu0[0]:.3f}, {gpu0[1]:.3f}); ({gpu1[0]:.3f}, {gpu1[1]:.3f})")
