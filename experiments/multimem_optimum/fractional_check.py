"""Fractional packing number for hyperarc instances: max sum of tree weights
with each hyperarc's total weight <= its capacity (1). Compares with the
cut value (min over cuts of entering hyperarcs), which the LP uses."""
import itertools
import sys

import numpy as np
from scipy.optimize import linprog

from packing_bruteforce import spanningTrees


def minCut(nodeCount, hyperarcs):
    best = None
    nonRoot = list(range(1, nodeCount))
    for size in range(1, len(nonRoot) + 1):
        for subset in itertools.combinations(nonRoot, size):
            inside = set(subset)
            entering = sum(1 for tail, heads in hyperarcs if tail not in inside and inside & set(heads))
            best = entering if best is None else min(best, entering)
    return best


def fractionalPacking(nodeCount, hyperarcs):
    trees = sorted(spanningTrees(nodeCount, hyperarcs), key=sorted)
    matrix = np.zeros((len(hyperarcs), len(trees)))
    for column, tree in enumerate(trees):
        for arc in tree:
            matrix[arc, column] = 1.0
    result = linprog(-np.ones(len(trees)), A_ub=matrix, b_ub=np.ones(len(hyperarcs)), bounds=(0, None), method="highs")
    return -result.fun


if __name__ == "__main__":
    instance = [(0, (1, 3, 4)), (4, (1, 2, 3)), (1, (4,)), (0, (2, 4))]
    print("counterexample: cut value", minCut(5, instance), "fractional packing", fractionalPacking(5, instance))
