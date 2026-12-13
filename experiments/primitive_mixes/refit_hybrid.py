"""E6.3: does a cap on plain-store traffic next to multimem explain plan 02's hybrid AllReduce sweep?

Plan 06 measured that plain stores sharing GPUs with a saturating multimem role get about 47-65 GB/s on a team
of 8. In the fused hybrid two-shot kernel a share f of the broadcast is written with plain stores to the 7
peers, so each GPU must send f x 7/8 x R GB/s of plain data at AllReduce rate R. Rule tested:
    R(f) = min( port model of plan 02 , cap / (f x 7/8) )   with cap = 47 and 65 GB/s.
Writes results/2026-12-04/refit_hybrid.jsonl.
"""
import json
import statistics
from collections import defaultdict

measured = defaultdict(list)
predicted = {}
for line in open("../multicast_teams/results/2026-12-04/hybrid.jsonl"):
    row = json.loads(line)
    if row["gpuCount"] == 8 and row["ctas"] == 8:
        measured[row["unicastPerMille"]].append(row["algBandwidthGBs"])
        predicted[row["unicastPerMille"]] = row["predictedGBs"]
with open("results/2026-12-04/refit_hybrid.jsonl", "w") as output:
    print("f      measured  port model  with cap 47  with cap 65")
    for share in sorted(measured):
        f = share / 1000
        row = {"share": f, "measuredGBs": statistics.median(measured[share]), "portModelGBs": predicted[share]}
        for cap in (47.0, 65.0):
            row[f"cap{cap:.0f}GBs"] = min(predicted[share], cap / (f * 7 / 8)) if f > 0 else predicted[share]
        output.write(json.dumps(row) + "\n")
        print(f"{f:.2f}   {row['measuredGBs']:7.1f}   {row['portModelGBs']:7.1f}     {row['cap47GBs']:7.1f}      {row['cap65GBs']:7.1f}")
