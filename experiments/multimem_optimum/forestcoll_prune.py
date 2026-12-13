"""Run the repo's ForestColl on a multi-box topology, then measure what
in-switch pruning (ForestColl section 5.6) does to the schedule's time.

Topology: k domains of n GPUs. Each domain has one NVLink switch node (edges
GPU<->switch of capacity B each direction). Each GPU has a NIC edge to one
scale-out switch node "IB" (capacity b each direction): a non-blocking fabric.

Schedules evaluated, all as time per payload byte for AllReduce of M bytes:
  forestcoll        : ForestColl's reduce-scatter (reversed trees) followed by
                      its allgather, no pruning. Equals 2 x allgather time.
  pruned_sequential : same trees with in-switch pruning at every NVLink switch,
                      phases run one after the other.
  pruned_overlapped : same pruned trees, reduce-scatter and allgather of
                      different chunks overlapped (pipelined), so their port
                      loads add before dividing by capacity.
Pruning is evaluated under two semantics:
  ideal : the switch forwards to exactly the tree's children, and reduces
          exactly the tree's children (any subset of the domain).
  h100  : a multimem op reaches / reads every GPU of the domain, including the
          issuer (measured on this machine), so every domain GPU pays
          ingress (multicast) or egress (load-reduce) once per tree using it.
"""
import argparse
import json
import os
import sys
import time

import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from pipeline_allgather import OptimalBranchingsAlgo, optimal_pipeline_spanning_trees  # noqa: E402


def buildTopology(domainCount, gpusPerDomain, nvlinkCapacity, nicCapacity):
    graph = nx.DiGraph()
    gpus = []
    for domain in range(domainCount):
        switch = (domain, "NVS", 0)
        for index in range(gpusPerDomain):
            gpu = (domain, "GPU", index)
            gpus.append(gpu)
            graph.add_edge(gpu, switch, capacity=nvlinkCapacity)
            graph.add_edge(switch, gpu, capacity=nvlinkCapacity)
            if nicCapacity > 0 and domainCount > 1:
                fabric = (-1, "IB", 0)
                graph.add_edge(gpu, fabric, capacity=nicCapacity)
                graph.add_edge(fabric, gpu, capacity=nicCapacity)
    return graph, gpus


def isNvlinkSwitch(node):
    return node[1] == "NVS"


def treeEdgeLoads(paths):
    """Unpruned physical edge multiset of one tree: every path edge counts."""
    loads = {}
    for path in paths:
        for edge in path:
            loads[edge] = loads.get(edge, 0) + 1
    return loads


def prunedOutTreeLoads(paths, gpusByDomain, semantics):
    """Out-tree (broadcast) loads after multicast pruning at NVLink switches.

    For each NVLink switch the tree passes through, keep one edge into the
    switch. Under "ideal" the switch then sends to the tree's children; under
    "h100" it writes every GPU of the domain (issuer included).
    """
    loads = {}
    seenInto = set()
    childrenOf = {}
    for path in paths:
        for edge in path:
            source, destination = edge
            if isNvlinkSwitch(destination):
                if destination in seenInto:
                    continue
                seenInto.add(destination)
                loads[edge] = loads.get(edge, 0) + 1
            elif isNvlinkSwitch(source):
                childrenOf.setdefault(source, set()).add(destination)
            else:
                loads[edge] = loads.get(edge, 0) + 1
    for switch in seenInto:
        if semantics == "h100":
            receivers = gpusByDomain[switch[0]]
        else:
            receivers = childrenOf.get(switch, set())
        for receiver in receivers:
            loads[(switch, receiver)] = loads.get((switch, receiver), 0) + 1
    return loads


def reverseLoads(loads):
    return {(destination, source): count for (source, destination), count in loads.items()}


def prunedInTreeLoads(paths, gpusByDomain, semantics):
    """In-tree (reduction) = reversed out-tree with reduction pruning: by
    symmetry of the rules, reduce loads are the mirror of multicast loads."""
    return reverseLoads(prunedOutTreeLoads(paths, gpusByDomain, semantics))


def addScaled(total, loads, weight):
    for edge, count in loads.items():
        total[edge] = total.get(edge, 0.0) + count * weight


def phaseTime(loads, graph):
    worst = 0.0
    for (source, destination), load in loads.items():
        worst = max(worst, load / graph[source][destination]["capacity"])
    return worst


def evaluate(domainCount, gpusPerDomain, nvlinkCapacity, nicCapacity, fixedK):
    graph, gpus = buildTopology(domainCount, gpusPerDomain, nvlinkCapacity, nicCapacity)
    gpuCount = len(gpus)
    gpusByDomain = {}
    for gpu in gpus:
        gpusByDomain.setdefault(gpu[0], []).append(gpu)

    startTime = time.time()
    algorithm = OptimalBranchingsAlgo(graph, capacitated=True, compute_nodes=gpus)
    optimalU, optimalK = algorithm.binary_search()
    allgatherTimeOptimal = algorithm.convertToRuntime(optimalU, optimalK)
    (scaledU, treeCount), (trees, chunks) = optimal_pipeline_spanning_trees(graph, compute_nodes=gpus, fixed_K=fixedK)
    treeSeconds = time.time() - startTime

    # Each tree (root, index) carries chunks/treeCount of the root's shard M/N.
    results = {"k": domainCount, "n": gpusPerDomain, "B": nvlinkCapacity, "b": nicCapacity, "fixedK": fixedK,
               "treesPerRoot": treeCount, "allgatherTimeOptimal": allgatherTimeOptimal,
               "forestcollSeconds": round(treeSeconds, 1)}
    unprunedAllgather = {}
    for (root, index), paths in trees.items():
        addScaled(unprunedAllgather, treeEdgeLoads(paths), chunks[root, index] / (treeCount * gpuCount))
    allgatherTime = phaseTime(unprunedAllgather, graph)
    results["allgatherTimeSchedule"] = allgatherTime
    results["forestcoll"] = 2 * allgatherTime
    for semantics in ("ideal", "h100"):
        gatherLoads = {}
        reduceLoads = {}
        for (root, index), paths in trees.items():
            weight = chunks[root, index] / (treeCount * gpuCount)
            addScaled(gatherLoads, prunedOutTreeLoads(paths, gpusByDomain, semantics), weight)
            addScaled(reduceLoads, prunedInTreeLoads(paths, gpusByDomain, semantics), weight)
        combined = dict(gatherLoads)
        addScaled(combined, reduceLoads, 1.0)
        results[f"pruned_sequential_{semantics}"] = phaseTime(gatherLoads, graph) + phaseTime(reduceLoads, graph)
        results[f"pruned_overlapped_{semantics}"] = phaseTime(combined, graph)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--B", type=int, default=478)
    parser.add_argument("--b", type=int, default=50)
    parser.add_argument("--fixed-k", type=int, default=None)
    arguments = parser.parse_args()
    print(json.dumps(evaluate(arguments.k, arguments.n, arguments.B, arguments.b, arguments.fixed_k)))


if __name__ == "__main__":
    main()
