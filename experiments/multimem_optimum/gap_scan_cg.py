"""Exactness test with larger and denser instances: the fractional packing
number is computed by column generation (pricing = cheapest spanning tree with
hyperarcs, the integer program of general_colgen.py) instead of enumerating all
spanning trees. Only instances with cut value >= 2 are kept, since with cut
value 1 the conditions are trivially exact.

Shapes: domain-wide teams (multicast heads = rest of the issuer's domain) and
arbitrary multicasts, on 8 nodes in two domains of 4 and 9 nodes in three
domains of 3. Writes results/2026-12-04/gap_scan_cg.json.
"""
import json
import random
import sys

import numpy as np
from scipy.optimize import linprog

from fractional_check import minCut
from general_colgen import cheapestTree


def fractionalPackingCG(nodeCount, hyperarcs, maxIterations=200):
    nodes = list(range(nodeCount))
    arcs = [(tail, tuple(heads), {("arc", index): 1.0}) for index, (tail, heads) in enumerate(hyperarcs)]
    columns = []
    prices = {("arc", index): 1.0 for index in range(len(arcs))}
    usage, _, _ = cheapestTree(nodes, arcs, prices, 0)
    columns.append(usage)
    for _ in range(maxIterations):
        matrix = np.zeros((len(arcs), len(columns)))
        for column, use in enumerate(columns):
            for (kind, index), value in use.items():
                matrix[index, column] += value
        result = linprog(-np.ones(len(columns)), A_ub=matrix, b_ub=np.ones(len(arcs)), bounds=(0, None), method="highs")
        prices = {("arc", index): -result.ineqlin.marginals[index] for index in range(len(arcs))}
        usage, cost, _ = cheapestTree(nodes, arcs, prices, 0)
        if cost >= 1.0 - 1e-7:
            return -result.fun
        columns.append(usage)
    return -result.fun


def makeInstance(rng, nodeCount, domains, arcRange, domainShaped):
    domainOf = {node: index for index, domain in enumerate(domains) for node in domain}
    hyperarcs = []
    for _ in range(rng.randint(*arcRange)):
        tail = rng.randrange(nodeCount)
        if domainShaped:
            if rng.random() < 0.5:
                hyperarcs.append((tail, (rng.choice([node for node in range(1, nodeCount) if node != tail]),)))
            else:
                team = tuple(node for node in domains[domainOf[tail]] if node != tail and node != 0)
                hyperarcs.append((tail, team) if team else (tail, (rng.choice([node for node in range(1, nodeCount) if node != tail]),)))
        else:
            others = [node for node in range(1, nodeCount) if node != tail]
            hyperarcs.append((tail, tuple(sorted(rng.sample(others, rng.randint(1, 3))))))
    return hyperarcs


def scan(name, nodeCount, domains, arcRange, domainShaped, wanted, seed):
    rng = random.Random(seed)
    kept = 0
    gaps = []
    cutValues = {}
    attempts = 0
    while kept < wanted and attempts < 50 * wanted:
        attempts += 1
        hyperarcs = makeInstance(rng, nodeCount, domains, arcRange, domainShaped)
        cut = minCut(nodeCount, hyperarcs)
        if cut < 2:
            continue
        kept += 1
        cutValues[cut] = cutValues.get(cut, 0) + 1
        packing = fractionalPackingCG(nodeCount, hyperarcs)
        if cut > packing + 1e-6:
            gaps.append({"cut": cut, "packing": packing, "hyperarcs": hyperarcs})
    summary = {"shape": name, "instances": kept, "gaps": len(gaps), "cutValues": cutValues,
               "worstRatio": max([g["cut"] / g["packing"] for g in gaps], default=1.0), "examples": gaps[:2]}
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}), flush=True)
    return summary


if __name__ == "__main__":
    wanted = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    results = [
        scan("domain-wide teams, 8 nodes (4 + 4)", 8, [[0, 1, 2, 3], [4, 5, 6, 7]], (10, 20), True, wanted, 41),
        scan("arbitrary multicasts, 8 nodes", 8, [[0, 1, 2, 3], [4, 5, 6, 7]], (10, 20), False, wanted, 42),
        scan("domain-wide teams, 9 nodes (3 + 3 + 3)", 9, [[0, 1, 2], [3, 4, 5], [6, 7, 8]], (12, 22), True, wanted, 43),
    ]
    json.dump(results, open("results/2026-12-04/gap_scan_cg.json", "w"), indent=1)
