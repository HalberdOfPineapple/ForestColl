"""How the predicted gains depend on two inputs that were not validated on several servers: NIC efficiency and
the speed multimem keeps next to NIC traffic. Plan addition of 2026-12-09 (third). CPU only."""
import copy
import json
import os

import hyperarc_lp
from hyperarc_lp import Topology, solveCollective

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "2026-12-09", "sensitivity.jsonl")
RAW_NVLINK = 420.0
BASE = copy.deepcopy(hyperarc_lp.COSTS["measured"])
MULTIMEM_KEYS = [key for key in BASE if key.startswith("mc") or key.startswith("lr")]


def solve(domainCount, nic, penalty):
    costs = dict(BASE)
    for key in MULTIMEM_KEYS:
        costs[key] = BASE[key] * penalty
    hyperarc_lp.COSTS["measured"] = costs
    hyperarc_lp.COST_MODEL = "measured"
    topology = Topology(domainCount, 8, RAW_NVLINK, nic, "full")
    forestcoll = 1.0 / solveCollective(topology, "allreduce", "none")["timePerByte"]
    optimum = 1.0 / solveCollective(topology, "allreduce", "h100")["timePerByte"]
    oneServer = 1.0 / solveCollective(Topology(1, 8, RAW_NVLINK, 0.0), "allreduce", "h100")["timePerByte"]
    hierarchical = min(oneServer, domainCount * 8 * nic / (2 * (domainCount - 1)))
    return forestcoll, hierarchical, optimum


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as output:
        for domainCount in (2, 4):
            for line in (50.0, 100.0):
                for efficiency in (0.6, 0.7, 0.8, 0.92, 1.0):
                    forestcoll, hierarchical, optimum = solve(domainCount, efficiency * line, 1.0)
                    record = dict(sweep="nic_efficiency", k=domainCount, nicLineGBs=line, efficiency=efficiency, penalty=1.0, forestcoll=forestcoll,
                                  hierarchical=hierarchical, optimum=optimum, gainOverForestcoll=optimum / forestcoll, gainOverHierarchical=optimum / hierarchical)
                    output.write(json.dumps(record) + "\n")
                for penalty in (1.0, 1.05, 1.10, 1.15, 1.20, 1.30, 1.40, 1.50, 1.60):
                    forestcoll, hierarchical, optimum = solve(domainCount, 0.92 * line, penalty)
                    record = dict(sweep="multimem_penalty", k=domainCount, nicLineGBs=line, efficiency=0.92, penalty=penalty, forestcoll=forestcoll,
                                  hierarchical=hierarchical, optimum=optimum, gainOverForestcoll=optimum / forestcoll, gainOverHierarchical=optimum / hierarchical)
                    output.write(json.dumps(record) + "\n")
                    print(f"k={domainCount} line {line:.0f} penalty {penalty:.2f}: FC {forestcoll:.0f} hier {hierarchical:.0f} opt {optimum:.0f} gain {optimum / forestcoll:.3f} / {optimum / hierarchical:.3f}", flush=True)
    hyperarc_lp.COSTS["measured"] = BASE


if __name__ == "__main__":
    main()
