"""Grid of multi-domain topologies: optimal AllReduce time per payload byte
without in-switch operations (ForestColl's model), with H100 multimem
semantics, and with hypothetical self-excluding teams.

Writes one JSON line per (topology, semantics) to results/2026-12-04/grid.jsonl.
"""
import json
import os
import sys
import time

from hyperarc_lp import Topology, solveCollective

OUTPUT = os.path.join(os.path.dirname(__file__), "results", "2026-12-04", "grid.jsonl")


def configurations():
    # H100 boxes: n = 8, NVLink rating 478 GB/s per direction (18 links x 26.56 GB/s).
    for fabric in ("full", "rail"):
        for domainCount in (2, 4, 8):
            for nic in (12.5, 25.0, 50.0, 100.0, 200.0):
                yield dict(k=domainCount, n=8, B=478.0, b=nic, fabric=fabric, family="h100_box")
    # NVL72-sized domains: n = 72, 900 GB/s per direction (NVLink 5), NIC 50 or 100 GB/s.
    for nic in (50.0, 100.0):
        yield dict(k=2, n=72, B=900.0, b=nic, fabric="rail", family="nvl72")


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    done = set()
    if os.path.exists(OUTPUT):
        for line in open(OUTPUT):
            record = json.loads(line)
            done.add(json.dumps({key: record[key] for key in ("k", "n", "B", "b", "fabric", "family", "semantics", "collective")}, sort_keys=True))
    with open(OUTPUT, "a") as outputFile:
        for config in configurations():
            for collective, semantics in (("allgather", "none"), ("allreduce", "none"), ("allreduce", "h100"), ("allreduce", "self_excluding")):
                key = json.dumps(dict(config, semantics=semantics, collective=collective), sort_keys=True)
                if key in done:
                    continue
                topology = Topology(config["k"], config["n"], config["B"], config["b"], config["fabric"])
                startTime = time.time()
                result = solveCollective(topology, collective, semantics)
                record = dict(config, semantics=semantics, collective=collective, solveSeconds=round(time.time() - startTime, 2), **result)
                outputFile.write(json.dumps(record) + "\n")
                outputFile.flush()
                print(config["family"], config["fabric"], config["k"], config["b"], collective, semantics,
                      result.get("timePerByte"), f"{record['solveSeconds']}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
