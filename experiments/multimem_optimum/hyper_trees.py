"""Construct AllReduce trees that use multicast and load-reduce hyperarcs.

Pipeline:
1. Solve the hyperarc linear program (hyperarc_lp.py) for a topology.
2. Turn its per-arc capacities into integer tree counts: K trees per root,
   capacity = floor(K * c / x).
3. Pack broadcast out-trees on the broadcast network, and reduction in-trees as
   out-trees on the reversed reduction network, with a generalization of
   ForestColl's spanning tree construction (its Algorithm 4, class
   BranchingGenerator in pipeline_allgather.py): trees may pass through
   hyperarc gadget nodes (Steiner nodes) and must span only the GPUs.
   Whether this greedy always succeeds with hyperarcs is not proven; every
   produced tree is checked, and failures are reported.
4. Compute each GPU port's load from the trees (multicast and load-reduce
   costs as in the LP, H100 semantics) and the schedule's time per byte, and
   compare with the LP optimum.
"""
import argparse
import json
import math
import time
from fractions import Fraction

import networkx as nx
import numpy as np
import scipy.sparse as sparse
from scipy.sparse.csgraph import maximum_flow

UNBOUNDED = 1 << 30
USE_DOMAIN_HUB = False  # set by --hub  # capacity used for arcs without a "capacity" attribute (tree source arcs)


def minimumFlowToTargets(graph, source, targets, required):
    """True if the max flow from source to every target is at least `required`.
    Uses SciPy's compiled max-flow on integer capacities (much faster than networkx)."""
    index = {node: position for position, node in enumerate(graph.nodes())}
    rows = []
    cols = []
    caps = []
    for tail, head, data in graph.edges(data=True):
        rows.append(index[tail])
        cols.append(index[head])
        caps.append(int(data.get("capacity", UNBOUNDED)))
    size = len(index)
    matrix = sparse.csr_matrix((np.array(caps, dtype=np.int32), (rows, cols)), shape=(size, size))
    for target in targets:
        if maximum_flow(matrix, index[source], index[target]).flow_value < required:
            return False
    return True

from hyperarc_lp import Topology, hyperarcTeams, solveCollective, unicastArcOrbits


def integerNetwork(topology, solution, kind, treesPerRoot, slack=0.0):
    """Build the integer-capacity network for kind "BC" (broadcast) or "RE"
    (reduction, already reversed so that its in-trees become out-trees).

    Returns (graph, arcInfo) where arcInfo[(u, v)] = ("nvl"|"nic", None) for
    unicast arcs and ("mc_in", hyperIndex) / ("mc_out", hyperIndex) for gadget arcs.
    """
    # Per-tree rate is (1 - slack) * x / K, so each arc holds floor(K c / ((1 - slack) x)) trees.
    rate = solution["rootRate"] * (1.0 - slack)
    allocations = solution["allocations"]
    graph = nx.DiGraph()
    graph.add_nodes_from(topology.gpus())
    arcInfo = {}

    def toTrees(value):
        return int(math.floor(value * treesPerRoot / rate + 1e-6))

    for orbitName, arcs in unicastArcOrbits(topology).items():
        value = allocations.get(f"{kind}_{orbitName}", 0.0)
        capacity = toTrees(value)
        if capacity <= 0:
            continue
        assert orbitName != "nic_intra", "parallel NVLink and NIC arcs inside a domain are not modelled here"
        portKind = "nvl" if orbitName == "nvl" else "nic"
        for source, destination in arcs:
            if kind == "RE":
                source, destination = destination, source
            graph.add_edge(source, destination, capacity=capacity)
            arcInfo[(source, destination)] = (portKind, None)
    hyperKind = "MC" if kind == "BC" else "LR"
    hyperarcs = hyperarcTeams(topology, "h100", None)
    for hyperIndex, (orbitName, issuer, team) in enumerate(hyperarcs):
        capacity = toTrees(allocations.get(f"{hyperKind}_{orbitName}", 0.0))
        if capacity <= 0:
            continue
        if USE_DOMAIN_HUB:
            # One hub per domain: issuer -> hub (this issuer's hyperarc), hub -> every member with the
            # summed capacity. Equivalent for domain-wide teams: a tree that enters the hub from any
            # member can reach the whole domain, and the hub's out-arcs never bind.
            gadget = ("hyper", "domain", issuer[0])
            graph.add_edge(issuer, gadget, capacity=capacity)
            arcInfo[(issuer, gadget)] = ("mc_in", hyperIndex)
            for member in list(team) + [issuer]:
                if graph.has_edge(gadget, member):
                    graph[gadget][member]["capacity"] += capacity
                else:
                    graph.add_edge(gadget, member, capacity=capacity)
                    arcInfo[(gadget, member)] = ("mc_out", None)
            continue
        gadget = ("hyper", hyperIndex)
        # Broadcast: issuer -> gadget -> members. Reduction (reversed): issuer -> gadget -> members too,
        # because the in-hyperarc members -> issuer reverses to issuer -> members.
        graph.add_edge(issuer, gadget, capacity=capacity)
        arcInfo[(issuer, gadget)] = ("mc_in", hyperIndex)
        for member in team:
            graph.add_edge(gadget, member, capacity=capacity)
            arcInfo[(gadget, member)] = ("mc_out", hyperIndex)
    return graph, arcInfo, hyperarcs


def minimumRootedFlow(graph, gpus, treesPerRoot):
    """min over target GPUs of the max flow from a super source (arcs of
    capacity treesPerRoot to every GPU) to that target."""
    flowGraph = nx.DiGraph(graph)
    for gpu in gpus:
        flowGraph.add_edge("SOURCE", gpu, capacity=treesPerRoot)
    return min(nx.maximum_flow_value(flowGraph, "SOURCE", target) for target in gpus)


class HyperBranchingGenerator:
    """ForestColl's tree construction with Steiner (gadget) nodes allowed.

    Structure follows pipeline_allgather.BranchingGenerator: trees with
    multiplicities grow one arc at a time; when an arc can only take part of a
    tree's multiplicity, the tree is split. The test for an arc differs: the
    per-arc test of BranchingGenerator assumes every node must be reached by
    every tree, which is false for gadget nodes. Instead, as in
    SymmtricBranchingGenerator.test_edge, the largest multiplicity mu is found
    with a global check: after the change, a super source with an arc of
    capacity m(T) to each unfinished tree T's source node must still send the
    total remaining multiplicity to every GPU. A tree is complete when it
    contains every GPU; gadget entries it never used are given back.
    """

    def __init__(self, graph, gpus, treesPerRoot):
        self.gpus = sorted(gpus)
        self.gpuSet = set(gpus)
        self.flowGraph = nx.DiGraph(graph)
        self.treeCount = {}
        self.sourceNodes = {}
        self.treeEdges = {}
        self.treeNodes = {}
        self.treeMultiplicity = {}
        self.flowGraph.add_node("SUPER")
        for gpu in self.gpus:
            treeId = (gpu, 0)
            self.treeCount[gpu] = 1
            self.addTree(treeId, [], {gpu}, treesPerRoot)

    def addTree(self, treeId, edges, nodes, multiplicity):
        sourceNode = ("TREE_SOURCE", treeId)
        self.sourceNodes[treeId] = sourceNode
        self.flowGraph.add_edge("SUPER", sourceNode, capacity=multiplicity)
        for node in nodes:
            self.flowGraph.add_edge(sourceNode, node)
        self.treeEdges[treeId] = list(edges)
        self.treeNodes[treeId] = set(nodes)
        self.treeMultiplicity[treeId] = multiplicity

    def totalRemaining(self):
        return sum(self.treeMultiplicity[treeId] for treeId in self.sourceNodes)

    def feasible(self):
        return minimumFlowToTargets(self.flowGraph, "SUPER", self.gpus, self.totalRemaining())

    def tryAmount(self, treeId, tail, head, amount):
        """Tentatively split `amount` of tree treeId onto arc (tail, head);
        return whether the global condition still holds."""
        sourceNode = self.sourceNodes[treeId]
        multiplicity = self.treeMultiplicity[treeId]
        temporary = ("TEMP", treeId)
        self.flowGraph[tail][head]["capacity"] -= amount
        self.flowGraph["SUPER"][sourceNode]["capacity"] = multiplicity - amount
        self.flowGraph.add_edge("SUPER", temporary, capacity=amount)
        for node in self.treeNodes[treeId] | {head}:
            self.flowGraph.add_edge(temporary, node)
        result = self.feasible()
        self.flowGraph.remove_node(temporary)
        self.flowGraph["SUPER"][sourceNode]["capacity"] = multiplicity
        self.flowGraph[tail][head]["capacity"] += amount
        return result

    def largestAmount(self, treeId, tail, head):
        upper = min(self.treeMultiplicity[treeId], self.flowGraph[tail][head]["capacity"])
        if upper <= 0 or not self.tryAmount(treeId, tail, head, 1):
            return 0
        if self.tryAmount(treeId, tail, head, upper):
            return upper
        low, high = 1, upper  # low feasible, high infeasible
        while high - low > 1:
            middle = (low + high) // 2
            if self.tryAmount(treeId, tail, head, middle):
                low = middle
            else:
                high = middle
        return low

    def splitTree(self, treeId, multiplicity):
        root = treeId[0]
        newId = (root, self.treeCount[root])
        self.treeCount[root] += 1
        self.addTree(newId, self.treeEdges[treeId], self.treeNodes[treeId], multiplicity)
        return newId

    def growTree(self, treeId, queue):
        sourceNode = self.sourceNodes[treeId]
        frontier = list(self.treeNodes[treeId])
        while frontier and not self.gpuSet <= self.treeNodes[treeId]:
            tail = frontier.pop(0)
            successors = [node for node in self.flowGraph.successors(tail)
                          if "capacity" in self.flowGraph[tail][node] and node not in self.treeNodes[treeId]]
            # Prefer GPUs reached directly over entering a gadget.
            successors.sort(key=lambda node: (node[0] == "hyper", str(node)))
            for head in successors:
                amount = self.largestAmount(treeId, tail, head)
                if amount <= 0:
                    continue
                if amount < self.treeMultiplicity[treeId]:
                    queue.append(self.splitTree(treeId, self.treeMultiplicity[treeId] - amount))
                    self.treeMultiplicity[treeId] = amount
                    self.flowGraph["SUPER"][sourceNode]["capacity"] = amount
                self.treeEdges[treeId].append((tail, head))
                self.treeNodes[treeId].add(head)
                self.flowGraph.add_edge(sourceNode, head)
                self.flowGraph[tail][head]["capacity"] -= amount
                if self.flowGraph[tail][head]["capacity"] == 0:
                    self.flowGraph.remove_edge(tail, head)
                frontier.append(head)
                if self.gpuSet <= self.treeNodes[treeId]:
                    break

    def releaseUnusedGadgets(self, treeId):
        """Give back the capacity of gadget entries the finished tree never used."""
        edges = self.treeEdges[treeId]
        usedGadgets = {tail for tail, head in edges if tail[0] == "hyper"}
        kept = []
        for tail, head in edges:
            if head[0] == "hyper" and head not in usedGadgets:
                if self.flowGraph.has_edge(tail, head):
                    self.flowGraph[tail][head]["capacity"] += self.treeMultiplicity[treeId]
                else:
                    self.flowGraph.add_edge(tail, head, capacity=self.treeMultiplicity[treeId])
                continue
            kept.append((tail, head))
        self.treeEdges[treeId] = kept

    def generate(self):
        queue = sorted(self.sourceNodes.keys())
        while queue:
            treeId = queue.pop(0)
            self.growTree(treeId, queue)
            if not self.gpuSet <= self.treeNodes[treeId]:
                missing = sorted(map(str, self.gpuSet - self.treeNodes[treeId]))
                return {"status": "stuck", "tree": str(treeId), "missingGpus": missing[:5]}
            self.releaseUnusedGadgets(treeId)
            self.flowGraph.remove_node(self.sourceNodes[treeId])
            del self.sourceNodes[treeId]
        return {"status": "ok", "trees": self.treeEdges, "multiplicity": self.treeMultiplicity}


def checkTree(edges, root, gpus):
    """Every GPU reachable from root; every node entered at most once."""
    entered = {}
    graph = nx.DiGraph(edges)
    graph.add_node(root)
    for tail, head in edges:
        entered[head] = entered.get(head, 0) + 1
    if any(count > 1 for count in entered.values()) or root in entered:
        return False
    reachable = nx.descendants(graph, root) | {root}
    return set(gpus) <= reachable


def portLoads(topology, trees, multiplicity, arcInfo, hyperarcs, treesPerRoot, reverse):
    """Load per GPU port, in payload bytes per byte of M (AllReduce payload)."""
    gpuCount = topology.gpuCount
    loads = {}

    def add(gpu, port, amount):
        loads[(gpu, port)] = loads.get((gpu, port), 0.0) + amount

    for treeId, edges in trees.items():
        weight = multiplicity[treeId] / (treesPerRoot * gpuCount)
        for tail, head in edges:
            kind, hyperIndex = arcInfo[(tail, head)]
            if kind in ("nvl", "nic"):
                sender, receiver = (head, tail) if reverse else (tail, head)
                add(sender, f"{kind}_out", weight)
                add(receiver, f"{kind}_in", weight)
            elif kind == "mc_in":
                _, issuer, team = hyperarcs[hyperIndex]
                if not reverse:   # multimem.st: issuer egress; issuer and members ingress
                    add(issuer, "nvl_out", weight)
                    add(issuer, "nvl_in", weight)
                    for member in team:
                        add(member, "nvl_in", weight)
                else:             # multimem.ld_reduce: issuer and members egress; issuer ingress
                    add(issuer, "nvl_in", weight)
                    add(issuer, "nvl_out", weight)
                    for member in team:
                        add(member, "nvl_out", weight)
    return loads


def chooseTreesPerRoot(topology, solution, largest, slack):
    """Smallest K whose rounded capacities keep the flow condition in both networks."""
    gpus = topology.gpus()
    for treesPerRoot in range(1, largest + 1):
        ok = True
        for kind in ("BC", "RE"):
            graph, _, _ = integerNetwork(topology, solution, kind, treesPerRoot, slack)
            if minimumRootedFlow(graph, gpus, treesPerRoot) < treesPerRoot * len(gpus):
                ok = False
                break
        if ok:
            return treesPerRoot
    return None


def attempt(topology, solution, treesPerRoot, slack):
    """Pack broadcast and reduction trees for one (K, slack). Returns a record."""
    record = {"k": topology.domainCount, "n": topology.gpusPerDomain, "B": topology.nvlinkPerDirection,
              "b": topology.nicPerDirection, "treesPerRoot": treesPerRoot, "slack": slack, "lpTimePerByte": solution["timePerByte"]}
    gpus = topology.gpus()
    totalLoads = {}
    for kind in ("BC", "RE"):
        graph, arcInfo, hyperarcs = integerNetwork(topology, solution, kind, treesPerRoot, slack)
        flowAfterRounding = minimumRootedFlow(graph, gpus, treesPerRoot)
        record[f"{kind}_flowAfterRounding"] = flowAfterRounding
        record[f"{kind}_flowRequired"] = treesPerRoot * len(gpus)
        if flowAfterRounding < treesPerRoot * len(gpus):
            record["status"] = f"{kind}: rounding broke the flow condition"
            return record
        startTime = time.time()
        result = HyperBranchingGenerator(graph, gpus, treesPerRoot).generate()
        record[f"{kind}_seconds"] = round(time.time() - startTime, 1)
        if result["status"] != "ok":
            record["status"] = f"{kind}: {result}"
            return record
        trees, multiplicity = result["trees"], result["multiplicity"]
        record[f"{kind}_distinctTrees"] = len(trees)
        record[f"{kind}_treesValid"] = all(checkTree(edges, treeId[0], gpus) for treeId, edges in trees.items())
        perRoot = {}
        for treeId, count in multiplicity.items():
            perRoot[treeId[0]] = perRoot.get(treeId[0], 0) + count
        record[f"{kind}_treesPerRootOk"] = all(count == treesPerRoot for count in perRoot.values())
        record[f"{kind}_gadgetTrees"] = sum(1 for edges in trees.values() if any(h[0] == "hyper" for _, h in edges))
        for key, value in portLoads(topology, trees, multiplicity, arcInfo, hyperarcs, treesPerRoot, kind == "RE").items():
            totalLoads[key] = totalLoads.get(key, 0.0) + value
    capacityOf = {"nvl_out": topology.nvlinkPerDirection, "nvl_in": topology.nvlinkPerDirection,
                  "nic_out": topology.nicPerDirection, "nic_in": topology.nicPerDirection}
    worstPort = max(totalLoads, key=lambda key: totalLoads[key] / capacityOf[key[1]])
    record["scheduleTimePerByte"] = totalLoads[worstPort] / capacityOf[worstPort[1]]
    record["worstPort"] = [str(worstPort[0]), worstPort[1]]
    record["scheduleOverLp"] = record["scheduleTimePerByte"] / record["lpTimePerByte"]
    record["status"] = "ok"
    return record


def construct(topology, treesPerRoot):
    """Try slack values in increasing order (and, for each, the smallest K that
    keeps the flow condition after rounding); return the first success, with
    the failed attempts listed."""
    solution = solveCollective(topology, "allreduce", "h100")
    failures = []
    for slack in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1):
        if treesPerRoot > 0:
            candidateK = treesPerRoot
        else:
            candidateK = chooseTreesPerRoot(topology, solution, 40, slack)
            if candidateK is None:
                continue
        record = attempt(topology, solution, candidateK, slack)
        if record["status"] == "ok":
            record["failedAttempts"] = failures
            return record
        failures.append({"treesPerRoot": candidateK, "slack": slack, "status": record["status"][:200]})
    return {"k": topology.domainCount, "n": topology.gpusPerDomain, "b": topology.nicPerDirection,
            "status": "all attempts failed", "failedAttempts": failures}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--B", type=float, default=478.0)
    parser.add_argument("--b", type=float, default=50.0)
    parser.add_argument("--trees-per-root", type=int, default=0, help="0 = choose automatically")
    parser.add_argument("--hub", action="store_true", help="merge each domain's hyperarcs into one hub node")
    arguments = parser.parse_args()
    global USE_DOMAIN_HUB
    USE_DOMAIN_HUB = arguments.hub
    topology = Topology(arguments.k, arguments.n, arguments.B, arguments.b, "full")
    record = construct(topology, arguments.trees_per_root)
    record["domainHub"] = USE_DOMAIN_HUB
    print(json.dumps(record))


if __name__ == "__main__":
    main()
