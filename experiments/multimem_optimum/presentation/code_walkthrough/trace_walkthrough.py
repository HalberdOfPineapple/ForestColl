"""Records what ForestColl's code and this study's code do on one small system, for the code walkthrough page.

System: 2 servers with 4 GPUs each, NVLink 10 per GPU and direction (Figure 5 of the ForestColl paper), NIC 1, 2 or 3.
Usage: python trace_walkthrough.py OUTPUT.json   (needs networkx and SciPy, no GPU)
"""
import json
import os
import sys

import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", ".."), os.path.join(HERE, "..", "..")]
import colgen  # noqa: E402
import hyperarc_lp  # noqa: E402
import pipeline_allgather  # noqa: E402

NVLINK = 10
GPUS_PER_SERVER = 4


def gpuName(gpu):
    return "AB"[gpu[0]] + str(gpu[-1])


def nodeName(node):
    return {"GPU": gpuName(node), "NVS": "NVSwitch " + "AB"[node[0]], "IB": "IB"}[node[1]]


def buildGraph(nic):
    graph = nx.DiGraph()
    gpus = [(server, "GPU", index) for server in range(2) for index in range(GPUS_PER_SERVER)]
    for gpu in gpus:
        for switch, capacity in (((gpu[0], "NVS", 0), NVLINK), ((-1, "IB", 0), nic)):
            graph.add_edge(gpu, switch, capacity=capacity)
            graph.add_edge(switch, gpu, capacity=capacity)
    return graph, gpus


def traceOriginal(nic):
    graph, gpus = buildGraph(nic)
    tests = []
    edgeTests = []

    class TracedSearch(pipeline_allgather.OptimalBranchingsAlgo):
        def test(self, U, k, floor):
            passed = super().test(U, k, floor)
            tests.append([float(k), bool(passed)])
            return passed

    class TracedPacking(pipeline_allgather.BranchingGenerator):
        def test_edge(self, w, j, x, y):
            amount = super().test_edge(w, j, x, y)
            edgeTests.append([nodeName(w), j, nodeName(x), nodeName(y), amount])
            return amount

    algorithm = TracedSearch(graph, capacitated=True, compute_nodes=gpus)
    U, k = algorithm.binary_search()
    flowGraph, edgeMap = algorithm.removeSwitchNodes(U, k)
    logical = [[nodeName(u), nodeName(v), data["capacity"]] for u, v, data in flowGraph.edges(data=True)]
    edgeMapNames = [[nodeName(u), nodeName(t), {nodeName(w): c for w, c in through.items()}] for (u, t), through in edgeMap.items()]
    trees, copies = TracedPacking(flowGraph, k).generate()
    logicalTrees = [[nodeName(u), copies[u, i], [[nodeName(a), nodeName(b)] for a, b in edges]] for (u, i), edges in trees.items()]
    mapped, mappedCopies = pipeline_allgather.mapBackSwitchNodes(trees, copies, edgeMap)
    paths = [[nodeName(u), mappedCopies[u, i], [[nodeName(p[0][0])] + [nodeName(e[1]) for e in p] for p in edges]] for (u, i), edges in mapped.items()]
    return {"U": float(U), "k": k, "rootRate": float(k / U), "allGather": float(1 / algorithm.convertToRuntime(U, k)), "tests": tests,
            "logical": logical, "edgeMap": edgeMapNames, "edgeTests": edgeTests, "logicalTrees": logicalTrees, "paths": paths}


def parse(text):
    server, index = text.strip("()").split(",")
    return "AB"[int(server)] + index.strip()


def plainTree(description):
    return {"plain": [[parse(a), parse(b)] for a, b in description["unicast"]], "multimem": [parse(issuer) for issuer in description["hyperarcs"]]}


def traceColumnGeneration(nic, multimem):
    topology = hyperarc_lp.Topology(2, GPUS_PER_SERVER, float(NVLINK), float(nic), "full")
    colgen.NO_MULTIMEM = not multimem
    colgen.TREES_OUT.clear()
    events = []
    solveMaster, cheapestTree = colgen.solveMaster, colgen.cheapestTree

    def tracedMaster(*arguments):
        result = solveMaster(*arguments)
        events.append({"rate": float(result[0]), "prices": {port: float(value) for port, value in result[1].items()}, "balance": float(result[2])})
        return result

    def tracedTree(*arguments):
        usage, cost, description = cheapestTree(*arguments)
        events.append({"tree": plainTree(description), "usage": usage, "cost": float(cost)})
        return usage, cost, description

    colgen.solveMaster, colgen.cheapestTree = tracedMaster, tracedTree
    try:
        result = colgen.columnGeneration(topology)
    finally:
        colgen.solveMaster, colgen.cheapestTree = solveMaster, cheapestTree
    program = hyperarc_lp.solveCollective(topology, "allreduce", "h100" if multimem else "none")
    used = [{"kind": tree["kind"], "share": float(tree["shareOfRootRate"]), "usage": tree["portUses"], "tree": plainTree(tree["tree"])} for tree in colgen.TREES_OUT]
    return {"rate": float(result["rootRate"]), "programRate": float(program["rootRate"]), "events": events, "used": used}


def main():
    record = {"original": {str(nic): traceOriginal(nic) for nic in (1, 2, 3)},
              "ours": {str(nic): {"plain": traceColumnGeneration(nic, False), "multimem": traceColumnGeneration(nic, True)} for nic in (1, 2, 3)}}
    with open(sys.argv[1], "w") as output:
        json.dump(record, output, default=float)
    for nic in (1, 2, 3):
        ours = record["ours"][str(nic)]
        print("NIC", nic, "AllGather", record["original"][str(nic)]["allGather"], "AllReduce plain", 8 * ours["plain"]["rate"], 8 * ours["plain"]["programRate"],
              "multimem", 8 * ours["multimem"]["rate"], 8 * ours["multimem"]["programRate"])


if __name__ == "__main__":
    main()
