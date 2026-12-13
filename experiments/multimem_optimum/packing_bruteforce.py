"""Is the cut condition sufficient for packing spanning out-arborescences that
may use multicast hyperarcs (one tail, several heads)?

Instance: node 0 is the root; hyperarcs (tail, heads) each with capacity 1
(parallel copies allowed). Want k spanning out-arborescences: every non-root
node is entered exactly once, through some hyperarc whose tail is already in
the tree; a tree uses a hyperarc at most once (one copy of the data), and
across the k trees each hyperarc is used at most its capacity.

Cut condition: for every nonempty X not containing the root, the number of
hyperarcs with tail outside X and at least one head inside X is >= k.
This is exactly the max-flow condition of the linear program (gadget nodes).

The script searches random small instances for one where the cut condition
holds but no packing exists.
"""
import itertools
import random
import sys


def cutConditionHolds(nodeCount, hyperarcs, treeCount):
    nonRoot = list(range(1, nodeCount))
    for size in range(1, len(nonRoot) + 1):
        for subset in itertools.combinations(nonRoot, size):
            inside = set(subset)
            entering = sum(1 for tail, heads in hyperarcs if tail not in inside and inside & set(heads))
            if entering < treeCount:
                return False
    return True


def spanningTrees(nodeCount, hyperarcs):
    """All spanning out-arborescences as frozensets of used hyperarc indices."""
    candidates = {node: [index for index, (tail, heads) in enumerate(hyperarcs) if node in heads] for node in range(1, nodeCount)}
    trees = set()
    nodes = list(range(1, nodeCount))
    for choice in itertools.product(*(candidates[node] for node in nodes)):
        enteringArc = dict(zip(nodes, choice))
        # every node must reach the root by following tails
        valid = True
        for node in nodes:
            seen = set()
            current = node
            while current != 0:
                if current in seen:
                    valid = False
                    break
                seen.add(current)
                current = hyperarcs[enteringArc[current]][0]
            if not valid:
                break
        if valid:
            trees.add(frozenset(choice))
    return trees


def packingExists(nodeCount, hyperarcs, treeCount):
    trees = sorted(spanningTrees(nodeCount, hyperarcs), key=sorted)
    for combination in itertools.combinations_with_replacement(trees, treeCount):
        usage = {}
        for tree in combination:
            for arc in tree:
                usage[arc] = usage.get(arc, 0) + 1
        if all(count <= 1 for count in usage.values()):
            return True
    return False


def randomInstance(rng, nodeCount, arcCount, maxHeads):
    hyperarcs = []
    for _ in range(arcCount):
        tail = rng.randrange(nodeCount)
        others = [node for node in range(1, nodeCount) if node != tail]
        headCount = rng.randint(1, min(maxHeads, len(others)))
        hyperarcs.append((tail, tuple(sorted(rng.sample(others, headCount)))))
    return hyperarcs


def main():
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    checked = 0
    conditionHeld = 0
    for trial in range(20000):
        nodeCount = rng.choice([4, 5])
        treeCount = 2
        hyperarcs = randomInstance(rng, nodeCount, rng.randint(4, 8), 3)
        if not cutConditionHolds(nodeCount, hyperarcs, treeCount):
            continue
        conditionHeld += 1
        checked += 1
        if not packingExists(nodeCount, hyperarcs, treeCount):
            print("COUNTEREXAMPLE", {"nodes": nodeCount, "k": treeCount, "hyperarcs": hyperarcs})
            return
    print(f"no counterexample: {conditionHeld} random instances satisfied the cut condition, all had a packing")


if __name__ == "__main__":
    main()
