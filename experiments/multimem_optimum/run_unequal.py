"""E1.10: unequal systems. Two baselines, the multimem-aware optimum, and a check against ForestColl's own code.

- ForestColl: the main method of the paper. Its unmodified binary search gives the best AllGather speed; the
  AllReduce uses the AllGather trees and the same trees reversed, so its speed is half of the AllGather speed.
  The script also overlaps these two sets of trees in time (the loads of both add up on each link).
- ForestColl + Joint Planning: the linear program of the paper's Appendix G (general_lp.py without multimem).
- Multimem-aware optimum: the same program with multicast and load-reduce.

Stops with an error if the program's AllGather speed differs from ForestColl's own code on any system.
Usage: python run_unequal.py OUTPUT.jsonl   (idealized costs; needs SciPy and networkx, no GPU)
"""
import contextlib
import io
import json
import os
import sys

import networkx as nx

from general_lp import expandTopology, solve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pipeline_allgather import OptimalBranchingsAlgo, optimal_pipeline_spanning_trees  # noqa: E402

H100_NVLINK = 478
A100_NVLINK = 300
RELATIVE_TOLERANCE = 1e-9


def server(gpus, nic, nvlink=H100_NVLINK, multimem=True):
    return {"gpus": gpus, "nvlink": nvlink, "nic": nic, "multimem": multimem}


SYSTEMS = {
    "8 + 8 GPUs, b = 50": [server(8, 50), server(8, 50)],
    "8 + 8 GPUs, b = 100": [server(8, 100), server(8, 100)],
    "8 + 7 GPUs, b = 50": [server(8, 50), server(7, 50)],
    "8 + 6 GPUs, b = 50": [server(8, 50), server(6, 50)],
    "8 + 4 GPUs, b = 50": [server(8, 50), server(4, 50)],
    "8 + 7 GPUs, b = 100": [server(8, 100), server(7, 100)],
    "8 + 6 GPUs, b = 100": [server(8, 100), server(6, 100)],
    "8 + 4 GPUs, b = 100": [server(8, 100), server(4, 100)],
    "H100 server (b = 50) + A100 server (b = 25)": [server(8, 50), server(8, 25, A100_NVLINK, multimem=False)],
    "8 + 8 GPUs, b = 50 and b = 100": [server(8, 50), server(8, 100)],
    "8 + 8 GPUs, b = 50, two GPUs without NIC": [server(8, [50] * 6 + [0, 0]), server(8, 50)],
}


def forestCollGraph(description):
    """The system in ForestColl's format: one NVSwitch per server and one switch that joins all NICs."""
    gpus, nvlinkCapacity, nicCapacity, _ = expandTopology(description)
    graph = nx.DiGraph()
    for gpu in gpus:
        for switch, capacity in ((("NVSwitch", gpu[0]), nvlinkCapacity[gpu]), (("IB", 0), nicCapacity[gpu])):
            if capacity > 0:
                graph.add_edge(gpu, switch, capacity=capacity)
                graph.add_edge(switch, gpu, capacity=capacity)
    return graph, gpus


def forestCollAllGatherSpeed(description):
    """Best AllGather speed in GB/s from ForestColl's unmodified binary search."""
    graph, gpus = forestCollGraph(description)
    algorithm = OptimalBranchingsAlgo(graph, capacitated=True, compute_nodes=gpus)
    scaledU, treesPerRoot = algorithm.binary_search()
    return 1.0 / algorithm.convertToRuntime(scaledU, treesPerRoot)


def overlappedTreesSpeed(description):
    """AllReduce speed in GB/s when ForestColl's AllGather trees and the same trees reversed run at the same time."""
    graph, gpus = forestCollGraph(description)
    with contextlib.redirect_stdout(io.StringIO()):
        (_, treesPerRoot), (trees, copies) = optimal_pipeline_spanning_trees(graph.copy(), compute_nodes=gpus)
    loads = {edge: 0.0 for edge in graph.edges}  # share of the buffer carried by each link
    for tree, paths in trees.items():
        for path in paths:
            for edge in path:
                loads[edge] += copies[tree] / treesPerRoot / len(gpus)
    return 1.0 / max((loads[(tail, head)] + loads[(head, tail)]) / graph.edges[tail, head]["capacity"] for tail, head in loads)


def speed(description, collective, semantics):
    return solve(description, collective, semantics)["algBandwidth"]


def main():
    outputPath = sys.argv[1]
    os.makedirs(os.path.dirname(os.path.abspath(outputPath)), exist_ok=True)
    with open(outputPath, "w") as output:
        for name, domains in SYSTEMS.items():
            description = {"domains": domains}
            originalAllGather = forestCollAllGatherSpeed(description)
            programAllGather = speed(description, "allgather", "none")
            if abs(programAllGather / originalAllGather - 1.0) > RELATIVE_TOLERANCE:
                raise SystemExit(f"{name}: AllGather {programAllGather} GB/s, ForestColl's code {originalAllGather} GB/s")
            forestColl = originalAllGather / 2
            jointPlanning = speed(description, "allreduce", "none")
            multimem = speed(description, "allreduce", "h100")
            row = {"system": name, "domains": domains, "allGatherForestCollCode": originalAllGather,
                   "allGatherProgram": programAllGather, "forestColl": forestColl,
                   "forestCollTreesOverlapped": overlappedTreesSpeed(description),
                   "forestCollJointPlanning": jointPlanning, "multimem": multimem,
                   "jointPlanningEqualShares": speed(description, "allreduce_equal", "none"),
                   "multimemEqualShares": speed(description, "allreduce_equal", "h100"),
                   "gainOverForestColl": multimem / forestColl, "gainOverJointPlanning": multimem / jointPlanning}
            output.write(json.dumps(row) + "\n")
            print(f"{name:45s} {forestColl:8.2f} {jointPlanning:8.2f} {multimem:8.2f}  {row['gainOverForestColl']:.3f} "
                  f"{row['gainOverJointPlanning']:.3f}  overlapped {row['forestCollTreesOverlapped']:.2f}  equal shares {row['jointPlanningEqualShares']:.2f} {row['multimemEqualShares']:.2f}", flush=True)


if __name__ == "__main__":
    main()
