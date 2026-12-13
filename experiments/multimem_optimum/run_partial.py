"""E1.10: partial nodes (8 + m GPUs), general program, idealized costs. Writes results/2026-12-04/partial.jsonl."""
import json

from general_lp import solve

with open("results/2026-12-04/partial.jsonl", "w") as output:
    for nic in (50.0, 100.0):
        for small in (7, 6, 4):
            domains = [dict(gpus=8, nvlink=478.0, nic=nic, multimem=True), dict(gpus=small, nvlink=478.0, nic=nic, multimem=True)]
            none = solve({"domains": domains}, "allreduce", "none")["timePerByte"]
            h100 = solve({"domains": domains}, "allreduce", "h100")["timePerByte"]
            output.write(json.dumps({"bigBox": 8, "smallBox": small, "nic": nic, "forestcoll": none, "multimem": h100, "gain": none / h100}) + "\n")
            print(small, nic, round(none / h100, 3), flush=True)
