"""Checks the baselines on equal servers against ForestColl's own code.

For every H100 system of run_grid.py (idealized costs) and run_measured.py (measured costs) it compares
- the program's AllGather speed without multimem with ForestColl's unmodified binary search, and
- ForestColl (half of that AllGather speed) with ForestColl + Joint Planning (AllReduce program without multimem).
The first pair must agree; the second shows whether joint planning changes the baseline on equal servers.
Usage: python run_baseline_check.py OUTPUT.jsonl   (needs SciPy and networkx, no GPU)
"""
import json
import os
import sys
from fractions import Fraction

import networkx as nx

import hyperarc_lp
from hyperarc_lp import Topology, solveCollective

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pipeline_allgather import OptimalBranchingsAlgo  # noqa: E402

RELATIVE_TOLERANCE = 1e-9
PLAIN_NVLINK_COST = {"ideal": Fraction(1), "measured": Fraction("1.14")}
SYSTEMS = ([("ideal", servers, 478, nic, fabric) for fabric in ("full", "rail") for servers in (2, 4, 8) for nic in ("12.5", "25", "50", "100")]
           + [("measured", servers, 420, nic, "full") for servers in (2, 4, 8) for nic in ("46", "92")])


def forestCollAllGatherSpeed(costModel, servers, nvlink, nic, fabric):
    """Best AllGather speed in GB/s; ForestColl's code needs whole-number capacities, so they are scaled up."""
    nvlinkCapacity = Fraction(nvlink) / PLAIN_NVLINK_COST[costModel]
    nicCapacity = Fraction(nic)
    scale = nvlinkCapacity.denominator * nicCapacity.denominator
    graph = nx.DiGraph()
    gpus = [(server, index) for server in range(servers) for index in range(8)]
    for gpu in gpus:
        fabricSwitch = ("IB", gpu[1] if fabric == "rail" else 0)
        for switch, capacity in ((("NVSwitch", gpu[0]), nvlinkCapacity), (fabricSwitch, nicCapacity)):
            graph.add_edge(gpu, switch, capacity=int(capacity * scale))
            graph.add_edge(switch, gpu, capacity=int(capacity * scale))
    algorithm = OptimalBranchingsAlgo(graph, capacitated=True, compute_nodes=gpus)
    scaledU, treesPerRoot = algorithm.binary_search()
    return 1.0 / (algorithm.convertToRuntime(scaledU, treesPerRoot) * scale)


def main():
    failed = 0
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True)
    with open(sys.argv[1], "w") as output:
        for costModel, servers, nvlink, nic, fabric in SYSTEMS:
            hyperarc_lp.COST_MODEL = costModel
            topology = Topology(servers, 8, float(nvlink), float(nic), fabric)
            original = forestCollAllGatherSpeed(costModel, servers, nvlink, nic, fabric)
            program = solveCollective(topology, "allgather", "none")["algBandwidth"]
            jointPlanning = solveCollective(topology, "allreduce", "none")["algBandwidth"]
            row = {"cost": costModel, "servers": servers, "n": 8, "B": nvlink, "b": float(nic), "fabric": fabric,
                   "allGatherForestCollCode": original, "allGatherProgram": program, "forestColl": original / 2,
                   "forestCollJointPlanning": jointPlanning,
                   "allGatherAgrees": bool(abs(program / original - 1) < RELATIVE_TOLERANCE),
                   "jointPlanningChangesNothing": bool(abs(jointPlanning / (original / 2) - 1) < RELATIVE_TOLERANCE)}
            failed += not row["allGatherAgrees"]
            output.write(json.dumps(row) + "\n")
            print(costModel, servers, nic, fabric, round(original / 2, 3), round(jointPlanning, 3), row["allGatherAgrees"],
                  row["jointPlanningChangesNothing"], flush=True)
    if failed:
        raise SystemExit(f"{failed} systems disagree with ForestColl's code")
    print("all", len(SYSTEMS), "systems agree with ForestColl's code")


if __name__ == "__main__":
    main()
