"""Exact optimal AllReduce tree packing with hyperarcs by column generation,
for vertex-transitive topologies (k identical domains, non-blocking fabric).

Why: the hyperarc linear program (hyperarc_lp.py) is an upper bound, because
max-flow conditions are not sufficient for packing trees that use multicast
hyperarcs. Column generation optimizes directly over trees, so its value is
the true optimum over tree packings if pricing and convergence are exact.
Use --certificate-output to verify routes with rational arithmetic. A
pricing timeout or a floating-point stopping test is not a certificate.

Symmetry: the translations (d, i) -> (d + a mod k, i + c mod n) are
automorphisms acting regularly on the GPUs, so a schedule is given by the
broadcast and reduction trees of root (0, 0); every other root uses the
translated trees. A GPU port of type p then carries, per unit of root rate,
exactly the number of type-p port uses of the root's trees.

Master LP: maximize W = sum w_T (broadcast trees) subject to
  sum_T w_T uses_p(T) + sum_R v_R uses_p(R) <= capacity_p  for p in ports
  sum_T w_T = sum_R v_R  (each root reduces and broadcasts the same share)
AllReduce time per byte = 1 / (N W).

Pricing: cheapest spanning out-arborescence from root (0, 0) under port
prices, as a mixed-integer program (single-commodity flow). Reduction trees
are priced as out-arborescences with egress and ingress swapped (the reduction
analogue of a multicast store is a load-reduce, with costs mirrored).
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

import hyperarc_lp
from hyperarc_lp import Topology

PORTS = ["nvl_out", "nvl_in", "nic_out", "nic_in"]
PRICING_STATUS = []  # MILP status of every pricing call
TREES_OUT = []  # trees with nonzero weight in the final master solution
NO_MULTIMEM = False  # set by --no-multimem: only plain transfers, which gives ForestColl's optimum
SWAP = {"nvl_out": "nvl_in", "nvl_in": "nvl_out", "nic_out": "nic_in", "nic_in": "nic_out"}


def buildArcs(topology):
    """Unicast arcs (u, v, usage dict) and hyperarcs (issuer, heads, usage dict) for broadcast trees."""
    cost = hyperarc_lp.COSTS[hyperarc_lp.COST_MODEL]
    gpus = topology.gpus()
    unicast = []
    for source in gpus:
        for destination in gpus:
            if source == destination:
                continue
            if source[0] == destination[0]:
                unicast.append((source, destination, {"nvl_out": cost["unicastOut"], "nvl_in": cost["unicastIn"]}))
            elif topology.nicPerDirection > 0 and (topology.fabric == "full" or source[1] == destination[1]):
                unicast.append((source, destination, {"nic_out": 1.0, "nic_in": 1.0}))
    hyperarcs = []
    n = topology.gpusPerDomain
    for issuer in gpus:
        heads = tuple(gpu for gpu in gpus if gpu[0] == issuer[0] and gpu != issuer)
        if not heads:
            continue
        # H100 semantics: issuer egress 1, every member including the issuer ingress 1 (plus measured extras)
        usage = {"nvl_out": cost["mcIssuerOut"] + cost["mcMemberOut"] * n, "nvl_in": cost["mcMemberIn"] * n}
        hyperarcs.append((issuer, heads, usage))
    if NO_MULTIMEM:
        hyperarcs = []
    return unicast, hyperarcs


def reductionArcs(topology):
    """Arcs for reduction in-trees, written as out-trees of the reversed graph:
    a reversed unicast u->v means v sends to u; a load-reduce team->issuer
    becomes issuer->team. Usage is given in original-port terms."""
    cost = hyperarc_lp.COSTS[hyperarc_lp.COST_MODEL]
    unicast, _ = buildArcs(topology)
    reversedUnicast = [(destination, source, {SWAP[port]: value for port, value in usage.items()}) for source, destination, usage in unicast]
    n = topology.gpusPerDomain
    hyperarcs = []
    for issuer in topology.gpus():
        heads = tuple(gpu for gpu in topology.gpus() if gpu[0] == issuer[0] and gpu != issuer)
        if not heads:
            continue
        usage = {"nvl_in": cost["lrIssuerIn"] + cost["lrMemberIn"] * n, "nvl_out": cost["lrIssuerOut"] + cost["lrMemberOut"] * n}
        hyperarcs.append((issuer, heads, usage))
    if NO_MULTIMEM:
        hyperarcs = []
    return reversedUnicast, hyperarcs


def cheapestTree(topology, unicast, hyperarcs, prices, root):
    """Min-cost spanning out-arborescence from root; hyperarc cost is paid once if any head uses it."""
    gpus = topology.gpus()
    index = {gpu: position for position, gpu in enumerate(gpus)}
    gpuCount = len(gpus)
    unicastCount = len(unicast)
    headEdges = [(hyperIndex, head) for hyperIndex, (_, heads, _) in enumerate(hyperarcs) for head in heads]
    hyperCount = len(hyperarcs)
    headCount = len(headEdges)
    # variables: x_a (unicast used), z_h (hyperarc used), e_hm (hyperarc enters m),
    #            g_a (flow on unicast), q_h (flow into hyperarc gadget), r_hm (flow gadget -> head)
    offsets = {}
    total = 0
    for name, count in (("x", unicastCount), ("z", hyperCount), ("e", headCount), ("g", unicastCount), ("q", hyperCount), ("r", headCount)):
        offsets[name] = total
        total += count

    def arcCost(usage):
        return sum(prices[port] * value for port, value in usage.items())

    objective = np.zeros(total)
    for arcIndex, (_, _, usage) in enumerate(unicast):
        objective[offsets["x"] + arcIndex] = arcCost(usage)
    for hyperIndex, (_, _, usage) in enumerate(hyperarcs):
        objective[offsets["z"] + hyperIndex] = arcCost(usage)
    objective += 1e-9  # prefer smaller trees among equal-cost ones

    rows = []
    lower = []
    upper = []
    matrix = lil_matrix((4 * gpuCount + 3 * (unicastCount + hyperCount + headCount), total))
    rowIndex = 0
    # each non-root GPU entered exactly once; root never entered
    for gpu in gpus:
        for arcIndex, (_, destination, _) in enumerate(unicast):
            if destination == gpu:
                matrix[rowIndex, offsets["x"] + arcIndex] = 1
        for edgeIndex, (_, head) in enumerate(headEdges):
            if head == gpu:
                matrix[rowIndex, offsets["e"] + edgeIndex] = 1
        value = 0 if gpu == root else 1
        lower.append(value)
        upper.append(value)
        rowIndex += 1
    # e_hm <= z_h
    for edgeIndex, (hyperIndex, _) in enumerate(headEdges):
        matrix[rowIndex, offsets["e"] + edgeIndex] = 1
        matrix[rowIndex, offsets["z"] + hyperIndex] = -1
        lower.append(-np.inf)
        upper.append(0)
        rowIndex += 1
    capacity = gpuCount - 1
    # flow bounds: g_a <= cap x_a, q_h <= cap z_h, r_hm <= cap e_hm
    for arcIndex in range(unicastCount):
        matrix[rowIndex, offsets["g"] + arcIndex] = 1
        matrix[rowIndex, offsets["x"] + arcIndex] = -capacity
        lower.append(-np.inf)
        upper.append(0)
        rowIndex += 1
    for hyperIndex in range(hyperCount):
        matrix[rowIndex, offsets["q"] + hyperIndex] = 1
        matrix[rowIndex, offsets["z"] + hyperIndex] = -capacity
        lower.append(-np.inf)
        upper.append(0)
        rowIndex += 1
    for edgeIndex in range(headCount):
        matrix[rowIndex, offsets["r"] + edgeIndex] = 1
        matrix[rowIndex, offsets["e"] + edgeIndex] = -capacity
        lower.append(-np.inf)
        upper.append(0)
        rowIndex += 1
    # flow conservation at GPUs: inflow - outflow = 1 (non-root), = -(N-1) (root)
    for gpu in gpus:
        for arcIndex, (source, destination, _) in enumerate(unicast):
            if destination == gpu:
                matrix[rowIndex, offsets["g"] + arcIndex] += 1
            if source == gpu:
                matrix[rowIndex, offsets["g"] + arcIndex] -= 1
        for edgeIndex, (_, head) in enumerate(headEdges):
            if head == gpu:
                matrix[rowIndex, offsets["r"] + edgeIndex] += 1
        for hyperIndex, (issuer, _, _) in enumerate(hyperarcs):
            if issuer == gpu:
                matrix[rowIndex, offsets["q"] + hyperIndex] -= 1
        value = -(gpuCount - 1) if gpu == root else 1
        lower.append(value)
        upper.append(value)
        rowIndex += 1
    # conservation at gadgets: q_h = sum r_hm
    for hyperIndex in range(hyperCount):
        matrix[rowIndex, offsets["q"] + hyperIndex] = 1
        for edgeIndex, (edgeHyper, _) in enumerate(headEdges):
            if edgeHyper == hyperIndex:
                matrix[rowIndex, offsets["r"] + edgeIndex] = -1
        lower.append(0)
        upper.append(0)
        rowIndex += 1
    matrix = matrix[:rowIndex].tocsr()
    integrality = np.zeros(total)
    integrality[: offsets["g"]] = 1
    bounds_upper = np.full(total, np.inf)
    bounds_upper[: offsets["g"]] = 1
    from scipy.optimize import Bounds
    result = milp(objective, constraints=LinearConstraint(matrix, lower, upper), integrality=integrality,
                  bounds=Bounds(np.zeros(total), bounds_upper), options={"time_limit": 120})
    if result.x is None:
        raise RuntimeError(f"pricing failed: {result.message}")
    PRICING_STATUS.append(result.status)  # 0 = proven optimal; 1 = time limit (column may not be the cheapest)
    solution = result.x
    usage = {port: 0.0 for port in PORTS}
    usedUnicast = [arcIndex for arcIndex in range(unicastCount) if solution[offsets["x"] + arcIndex] > 0.5]
    usedHyper = [hyperIndex for hyperIndex in range(hyperCount) if solution[offsets["z"] + hyperIndex] > 0.5]
    for arcIndex in usedUnicast:
        for port, value in unicast[arcIndex][2].items():
            usage[port] += value
    for hyperIndex in usedHyper:
        for port, value in hyperarcs[hyperIndex][2].items():
            usage[port] += value
    description = {"unicast": [(str(unicast[a][0]), str(unicast[a][1])) for a in usedUnicast],
                   "hyperarcs": [str(hyperarcs[h][0]) for h in usedHyper]}
    return usage, sum(prices[p] * usage[p] for p in PORTS), description


def solveMaster(broadcastColumns, reductionColumns, capacities):
    columnCount = len(broadcastColumns) + len(reductionColumns)
    objective = np.zeros(columnCount)
    objective[: len(broadcastColumns)] = -1.0
    inequality = np.zeros((len(PORTS), columnCount))
    for column, usage in enumerate(broadcastColumns + reductionColumns):
        for row, port in enumerate(PORTS):
            inequality[row, column] = usage[port]
    equality = np.zeros((1, columnCount))
    equality[0, : len(broadcastColumns)] = 1.0
    equality[0, len(broadcastColumns):] = -1.0
    result = linprog(objective, A_ub=inequality, b_ub=[capacities[p] for p in PORTS], A_eq=equality, b_eq=[0.0],
                     bounds=(0, None), method="highs")
    portPrices = {port: -result.ineqlin.marginals[row] for row, port in enumerate(PORTS)}
    balancePrice = result.eqlin.marginals[0]
    return -result.fun, portPrices, balancePrice, result.x


def columnGeneration(topology, maxIterations=200, tolerance=1e-7):
    # A certificate must refer to exactly this call's trees and search history.
    TREES_OUT.clear()
    PRICING_STATUS.clear()
    capacities = {"nvl_out": topology.nvlinkPerDirection, "nvl_in": topology.nvlinkPerDirection,
                  "nic_out": topology.nicPerDirection if topology.nicPerDirection > 0 else 1e-9,
                  "nic_in": topology.nicPerDirection if topology.nicPerDirection > 0 else 1e-9}
    root = topology.gpus()[0]
    broadcastUnicast, broadcastHyper = buildArcs(topology)
    reductionUnicast, reductionHyper = reductionArcs(topology)
    # start with one cheap tree each, priced with unit prices
    unitPrices = {port: 1.0 for port in PORTS}
    firstBroadcast = cheapestTree(topology, broadcastUnicast, broadcastHyper, unitPrices, root)
    firstReduction = cheapestTree(topology, reductionUnicast, reductionHyper, unitPrices, root)
    broadcastColumns = [firstBroadcast[0]]
    reductionColumns = [firstReduction[0]]
    broadcastTrees = [firstBroadcast[2]]
    reductionTrees = [firstReduction[2]]
    history = []
    for iteration in range(maxIterations):
        rate, prices, balance, weights = solveMaster(broadcastColumns, reductionColumns, capacities)
        broadcastUsage, broadcastCost, broadcastTree = cheapestTree(topology, broadcastUnicast, broadcastHyper, prices, root)
        reductionUsage, reductionCost, reductionTree = cheapestTree(topology, reductionUnicast, reductionHyper, prices, root)
        # Reduced costs of the minimization master (objective -sum w): a broadcast column (c = -1, balance
        # coefficient +1) improves if -1 + cost - balance < 0; a reduction column (c = 0, balance
        # coefficient -1) improves if cost + balance < 0. HiGHS reports the balance dual in `balance`.
        broadcastGain = 1.0 - broadcastCost + balance
        reductionGain = -reductionCost - balance
        history.append({"iteration": iteration, "rootRate": rate, "broadcastGain": broadcastGain, "reductionGain": reductionGain})
        added = False
        if broadcastGain > tolerance:
            broadcastColumns.append(broadcastUsage)
            broadcastTrees.append(broadcastTree)
            added = True
        if reductionGain > tolerance:
            reductionColumns.append(reductionUsage)
            reductionTrees.append(reductionTree)
            added = True
        if not added:
            break
    gpuCount = topology.gpuCount
    rate, prices, balance, weights = solveMaster(broadcastColumns, reductionColumns, capacities)
    usedTrees = []
    for column, weight in enumerate(weights):
        if weight > 1e-9:
            isBroadcast = column < len(broadcastColumns)
            tree = broadcastTrees[column] if isBroadcast else reductionTrees[column - len(broadcastColumns)]
            usage = broadcastColumns[column] if isBroadcast else reductionColumns[column - len(broadcastColumns)]
            usedTrees.append({"kind": "broadcast" if isBroadcast else "reduction", "shareOfRootRate": float(weight / rate),
                              "portUses": {p: round(v, 3) for p, v in usage.items() if v}, "tree": tree})
    TREES_OUT.extend(usedTrees)
    return {"rootRate": rate, "timePerByte": 1.0 / (gpuCount * rate), "iterations": len(history),
            "pricingAllOptimal": all(status == 0 for status in PRICING_STATUS),
            "broadcastColumns": len(broadcastColumns), "reductionColumns": len(reductionColumns), "converged": not added}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--B", type=float, default=478.0)
    parser.add_argument("--b", type=float, default=50.0)
    parser.add_argument("--cost", default="ideal")
    parser.add_argument("--no-multimem", action="store_true", help="plain transfers only (ForestColl's model)")
    parser.add_argument("--certificate-output", metavar="FILE",
                        help="also save an exact schedule and audit of the returned routes")
    arguments = parser.parse_args()
    if arguments.certificate_output and (arguments.no_multimem or arguments.cost not in ("ideal", "measured")):
        parser.error("certification requires multimem with ideal or measured costs")
    global NO_MULTIMEM
    NO_MULTIMEM = arguments.no_multimem
    hyperarc_lp.COST_MODEL = arguments.cost
    topology = Topology(arguments.k, arguments.n, arguments.B, arguments.b, "full")
    startTime = time.time()
    result = columnGeneration(topology)
    bound = hyperarc_lp.solveCollective(topology, "allreduce", "none" if NO_MULTIMEM else "h100")["timePerByte"]
    result.update({"multimem": not NO_MULTIMEM, "k": arguments.k, "n": arguments.n, "B": arguments.B, "b": arguments.b, "cost": arguments.cost,
                   "lpBoundTimePerByte": bound, "colgenOverBound": result["timePerByte"] / bound,
                   "seconds": round(time.time() - startTime, 1)})
    result["trees"] = TREES_OUT
    if arguments.certificate_output:
        from multimem_optimal import audit
        certificate = audit(result)
        with open(arguments.certificate_output, "x") as output:
            print(json.dumps(certificate, indent=2), file=output)
        result["routeAudit"] = certificate["audit"]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
