"""Exact optimal AllReduce tree packing with hyperarcs for heterogeneous
topologies, by column generation (no symmetry assumed).

Topology description as in general_lp.py. Idealized costs, H100 semantics
(multicast teams = whole domain, issuer included and paying for its own piece).

Master LP: maximize sum over roots r and broadcast trees T of w_{r,T}
  subject to, for every GPU g and port p, total uses <= capacity(g, p),
  and for every root r: sum_T w_{r,T} = sum_R v_{r,R} (each root reduces and
  broadcasts the same share; shares may differ between roots).
AllReduce time per byte = 1 / sum w.
Pricing: for each root, the cheapest spanning out-tree under per-port prices
(mixed-integer program, single-commodity flow); reduction trees are out-trees
of the reversed arcs. A column-generation value is a feasible schedule; when it
meets the general_lp.py bound, that bound is the optimum.
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

from general_lp import expandTopology, solve as solveBound

PORTS = ("nvl_out", "nvl_in", "nic_out", "nic_in")
LAST_TREE = {}  # structure of the tree found by the most recent cheapestTree call


def _plain(node):
    """A node as JSON: (domain, index) tuples become lists, other node names stay."""
    return list(node) if isinstance(node, tuple) else node


def buildArcs(description):
    """Broadcast arcs and reduction arcs (as reversed out-tree arcs), each
    (tail, heads tuple, usage {(gpu, port): amount})."""
    gpus, nvlinkCapacity, nicCapacity, multimemDomains = expandTopology(description)
    broadcast = []
    reduction = []
    for source in gpus:
        for destination in gpus:
            if source == destination:
                continue
            usages = []
            if source[0] == destination[0]:
                usages.append({(source, "nvl_out"): 1.0, (destination, "nvl_in"): 1.0})
            # The scale-out network joins all NICs, so two GPUs of one server can also exchange data through it.
            if nicCapacity[source] > 0 and nicCapacity[destination] > 0:
                usages.append({(source, "nic_out"): 1.0, (destination, "nic_in"): 1.0})
            for usage in usages:
                broadcast.append((source, (destination,), usage))
                # reduction: source sends its partial sum to destination; as an out-tree arc of the
                # reversed graph it points from destination to source
                reduction.append((destination, (source,), usage))
    for domain in sorted(multimemDomains):
        members = [gpu for gpu in gpus if gpu[0] == domain]
        if len(members) < 2:
            continue
        for issuer in members:
            heads = tuple(gpu for gpu in members if gpu != issuer)
            multicastUsage = {(issuer, "nvl_out"): 1.0}
            for member in members:
                multicastUsage[(member, "nvl_in")] = multicastUsage.get((member, "nvl_in"), 0.0) + 1.0
            broadcast.append((issuer, heads, multicastUsage))
            loadReduceUsage = {(issuer, "nvl_in"): 1.0}
            for member in members:
                loadReduceUsage[(member, "nvl_out")] = loadReduceUsage.get((member, "nvl_out"), 0.0) + 1.0
            reduction.append((issuer, heads, loadReduceUsage))
    capacities = {}
    for gpu in gpus:
        capacities[(gpu, "nvl_out")] = capacities[(gpu, "nvl_in")] = nvlinkCapacity[gpu]
        capacities[(gpu, "nic_out")] = capacities[(gpu, "nic_in")] = nicCapacity[gpu]
    return gpus, broadcast, reduction, capacities


def cheapestTree(gpus, arcs, prices, root, timeLimit=120):
    """Cheapest spanning out-tree from root; an arc's cost is paid once if any of its heads uses it."""
    gpuCount = len(gpus)
    arcCount = len(arcs)
    headEdges = [(arcIndex, head) for arcIndex, (_, heads, _) in enumerate(arcs) for head in heads]
    edgeCount = len(headEdges)
    # variables: z_a (arc used), e_ah (arc enters head h), q_a (flow into arc), r_ah (flow arc -> head)
    zOffset, eOffset, qOffset, rOffset = 0, arcCount, arcCount + edgeCount, 2 * arcCount + edgeCount
    total = 2 * arcCount + 2 * edgeCount
    objective = np.zeros(total)
    for arcIndex, (_, _, usage) in enumerate(arcs):
        objective[zOffset + arcIndex] = sum(prices.get(key, 0.0) * value for key, value in usage.items()) + 1e-9
    matrix = lil_matrix((2 * gpuCount + 2 * edgeCount + 2 * arcCount, total))
    lower = []
    upper = []
    row = 0
    gpuIndex = {gpu: position for position, gpu in enumerate(gpus)}
    entering = [[] for _ in gpus]
    for edgeIndex, (arcIndex, head) in enumerate(headEdges):
        entering[gpuIndex[head]].append(edgeIndex)
    for gpu in gpus:
        for edgeIndex in entering[gpuIndex[gpu]]:
            matrix[row, eOffset + edgeIndex] = 1
        value = 0 if gpu == root else 1
        lower.append(value)
        upper.append(value)
        row += 1
    capacity = gpuCount - 1
    for edgeIndex, (arcIndex, _) in enumerate(headEdges):
        matrix[row, eOffset + edgeIndex] = 1
        matrix[row, zOffset + arcIndex] = -1
        lower.append(-np.inf)
        upper.append(0)
        row += 1
        matrix[row, rOffset + edgeIndex] = 1
        matrix[row, eOffset + edgeIndex] = -capacity
        lower.append(-np.inf)
        upper.append(0)
        row += 1
    for arcIndex in range(arcCount):
        matrix[row, qOffset + arcIndex] = 1
        matrix[row, zOffset + arcIndex] = -capacity
        lower.append(-np.inf)
        upper.append(0)
        row += 1
        # gadget conservation: q_a = sum of r_ah over its heads
        matrix[row, qOffset + arcIndex] = 1
        for edgeIndex, (edgeArc, _) in enumerate(headEdges):
            if edgeArc == arcIndex:
                matrix[row, rOffset + edgeIndex] = -1
        lower.append(0)
        upper.append(0)
        row += 1
    # GPU conservation: inflow - outflow = 1 (non-root), -(N - 1) (root)
    for gpu in gpus:
        for edgeIndex in entering[gpuIndex[gpu]]:
            matrix[row, rOffset + edgeIndex] += 1
        for arcIndex, (tail, _, _) in enumerate(arcs):
            if tail == gpu:
                matrix[row, qOffset + arcIndex] -= 1
        value = -(gpuCount - 1) if gpu == root else 1
        lower.append(value)
        upper.append(value)
        row += 1
    matrix = matrix[:row].tocsr()
    integrality = np.zeros(total)
    integrality[: qOffset] = 1
    upperBounds = np.full(total, np.inf)
    upperBounds[: qOffset] = 1
    result = milp(objective, constraints=LinearConstraint(matrix, lower, upper), integrality=integrality,
                  bounds=Bounds(np.zeros(total), upperBounds), options={"time_limit": timeLimit})
    if result.x is None:
        raise RuntimeError(result.message)
    usage = {}
    for arcIndex in range(arcCount):
        if result.x[zOffset + arcIndex] > 0.5:
            for key, value in arcs[arcIndex][2].items():
                usage[key] = usage.get(key, 0.0) + value
    cost = sum(prices.get(key, 0.0) * value for key, value in usage.items())
    # Record the tree: plain transfers as (tail, head); multicasts as (issuer, heads reached through it).
    LAST_TREE.clear()
    LAST_TREE["unicast"] = []
    LAST_TREE["hyperarcs"] = []
    LAST_TREE["nicInsideServer"] = []  # the entries of "unicast" that join two GPUs of one server through their NICs
    reached = {}
    for edgeIndex, (arcIndex, head) in enumerate(headEdges):
        if result.x[eOffset + edgeIndex] > 0.5:
            reached.setdefault(arcIndex, []).append(head)
    for arcIndex, heads in sorted(reached.items()):
        tail, allHeads, _ = arcs[arcIndex]
        if len(allHeads) == 1:
            LAST_TREE["unicast"].append([_plain(tail), _plain(heads[0])])
            usesNic = (tail, "nic_out") in arcs[arcIndex][2] or (heads[0], "nic_out") in arcs[arcIndex][2]
            if usesNic and tail[0] == heads[0][0]:
                LAST_TREE["nicInsideServer"].append([_plain(tail), _plain(heads[0])])
        else:
            LAST_TREE["hyperarcs"].append({"issuer": _plain(tail), "headsReached": [_plain(head) for head in heads]})
    return usage, cost, result.status == 0


def solveMaster(columns, gpus, capacities):
    """columns: list of (root, kind, usage). Returns total rate, port prices, balance prices, weights."""
    portKeys = sorted(capacities)
    portRow = {key: row for row, key in enumerate(portKeys)}
    rootRow = {gpu: row for row, gpu in enumerate(gpus)}
    objective = np.array([-1.0 if kind == "broadcast" else 0.0 for _, kind, _ in columns])
    inequality = np.zeros((len(portKeys), len(columns)))
    equality = np.zeros((len(gpus), len(columns)))
    for column, (root, kind, usage) in enumerate(columns):
        for key, value in usage.items():
            inequality[portRow[key], column] += value
        equality[rootRow[root], column] = 1.0 if kind == "broadcast" else -1.0
    result = linprog(objective, A_ub=inequality, b_ub=[capacities[key] for key in portKeys], A_eq=equality,
                     b_eq=np.zeros(len(gpus)), bounds=(0, None), method="highs")
    prices = {key: -result.ineqlin.marginals[portRow[key]] for key in portKeys}
    balance = {gpu: result.eqlin.marginals[rootRow[gpu]] for gpu in gpus}
    solveMaster.weights = result.x
    return -result.fun, prices, balance


def columnGeneration(description, maxIterations=100, tolerance=1e-7):
    gpus, broadcastArcs, reductionArcs, capacities = buildArcs(description)
    unit = {key: 1.0 for key in capacities}
    columns = []
    trees = []  # structure of each column, in the same order
    for root in gpus:
        columns.append((root, "broadcast", cheapestTree(gpus, broadcastArcs, unit, root)[0]))
        trees.append(dict(LAST_TREE))
        columns.append((root, "reduction", cheapestTree(gpus, reductionArcs, unit, root)[0]))
        trees.append(dict(LAST_TREE))
    allOptimal = True
    for iteration in range(maxIterations):
        total, prices, balance = solveMaster(columns, gpus, capacities)
        added = 0
        for root in gpus:
            usage, cost, optimal = cheapestTree(gpus, broadcastArcs, prices, root)
            allOptimal &= optimal
            if 1.0 - cost + balance[root] > tolerance:
                columns.append((root, "broadcast", usage))
                trees.append(dict(LAST_TREE))
                added += 1
            usage, cost, optimal = cheapestTree(gpus, reductionArcs, prices, root)
            allOptimal &= optimal
            if -cost - balance[root] > tolerance:
                columns.append((root, "reduction", usage))
                trees.append(dict(LAST_TREE))
                added += 1
        if added == 0:
            break
    total, _, _ = solveMaster(columns, gpus, capacities)
    usedTrees = [{"root": _plain(columns[index][0]), "kind": columns[index][1], "bytesPerSecond": float(weight), "tree": trees[index]}
                 for index, weight in enumerate(solveMaster.weights) if weight > 1e-9]
    return {"trees": usedTrees, "gpus": [_plain(gpu) for gpu in gpus], "timePerByte": 1.0 / total, "iterations": iteration + 1, "columns": len(columns), "converged": added == 0,
            "pricingAllOptimal": allOptimal}


CASES = {
    "h100_box_plus_7gpu_box_b50": [dict(gpus=8, nvlink=478.0, nic=50.0, multimem=True), dict(gpus=7, nvlink=478.0, nic=50.0, multimem=True)],
    "h100_box_plus_6gpu_box_b50": [dict(gpus=8, nvlink=478.0, nic=50.0, multimem=True), dict(gpus=6, nvlink=478.0, nic=50.0, multimem=True)],
    "h100_box_plus_7gpu_box_b100": [dict(gpus=8, nvlink=478.0, nic=100.0, multimem=True), dict(gpus=7, nvlink=478.0, nic=100.0, multimem=True)],
    "h100_box_with_two_nicless_gpus": [dict(gpus=8, nvlink=478.0, nic=[50, 50, 50, 50, 50, 50, 0, 0], multimem=True), dict(gpus=8, nvlink=478.0, nic=50.0, multimem=True)],
    "h100_box_plus_6gpu_box_b100": [dict(gpus=8, nvlink=478.0, nic=100.0, multimem=True), dict(gpus=6, nvlink=478.0, nic=100.0, multimem=True)],
    "h100_box_plus_4gpu_box_b100": [dict(gpus=8, nvlink=478.0, nic=100.0, multimem=True), dict(gpus=4, nvlink=478.0, nic=100.0, multimem=True)],
    "two_h100_boxes_b50": [dict(gpus=8, nvlink=478.0, nic=50.0, multimem=True), dict(gpus=8, nvlink=478.0, nic=50.0, multimem=True)],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=list(CASES))
    arguments = parser.parse_args()
    for name in arguments.cases:
        description = {"domains": CASES[name]}
        startTime = time.time()
        result = columnGeneration(description)
        bound = solveBound(description, "allreduce", "h100")["timePerByte"]
        result.update({"case": name, "boundTimePerByte": bound, "colgenOverBound": result["timePerByte"] / bound,
                       "seconds": round(time.time() - startTime, 1)})
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
