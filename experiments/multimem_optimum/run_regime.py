"""Regime map: gain of the in-switch-aware optimum over ForestColl's optimum
and over the hierarchical NVLS schedule, versus rho = n b / B.
NVLink capacity is normalized to B = 1."""
import json
import sys
import time

from hyperarc_lp import Topology, solveCollective

RHOS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
SHAPES = [(n, k) for n in (4, 8, 16) for k in (2, 4, 8)] + [(32, 2), (32, 4), (72, 2)]

with open("results/2026-12-04/regime.jsonl", "a") as output:
    for n, k in SHAPES:
        for rho in RHOS:
            nic = rho / n
            topology = Topology(k, n, 1.0, nic, "full")
            startTime = time.time()
            none = solveCollective(topology, "allreduce", "none")["timePerByte"]
            h100 = solveCollective(topology, "allreduce", "h100")["timePerByte"]
            hierarchical = max((1 + 1 / n) / 1.0, 2 * (k - 1) / (k * n * nic))
            record = dict(n=n, k=k, rho=rho, nic=nic, forestcoll=none, lpH100=h100, hierarchical=hierarchical,
                          gainOverForestcoll=none / h100, gainOverHierarchical=hierarchical / h100,
                          seconds=round(time.time() - startTime, 1))
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(n, k, rho, round(none / h100, 3), round(hierarchical / h100, 3), f"{record['seconds']}s", file=sys.stderr, flush=True)
