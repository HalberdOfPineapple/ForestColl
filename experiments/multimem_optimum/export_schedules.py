"""Export the trees of the schedules that the report compares, in the format of general_colgen.py
(see draw_trees.py): hierarchical schedule, ForestColl's own trees (one per root) before and after pruning,
and the greedy construction. Plan addition of 2026-12-09 (second). CPU only.

Usage: export_schedules.py hierarchical|forestcoll|greedy
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "2026-12-09", "schedules")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))

import hyperarc_lp  # noqa: E402
from hyperarc_lp import Topology, solveCollective  # noqa: E402


def write(name, record):
    os.makedirs(OUT, exist_ok=True)
    json.dump(record, open(os.path.join(OUT, name + ".json"), "w"))
    print(name, f"{1.0 / record['timePerByte']:.1f} GB/s", len(record["trees"]), "trees", record.get("note", ""))


def hierarchical(k, n, B, b):
    """Trees of the hierarchical schedule for root (0, 0): a multicast in the root's server, one NIC transfer to the
    same-index GPU of every other server, and a multicast there. The reduction tree is the mirror image (stored
    reversed, so it has the same stored structure). Rate from the trees' port uses, with every root using the
    shifted trees: per unit of root rate a port type carries the uses of one broadcast and one reduction tree."""
    gpus = [[d, i] for d in range(k) for i in range(n)]
    unicast = [[[0, 0], [d, 0]] for d in range(1, k)]
    hyperarcs = [{"issuer": [d, 0], "headsReached": [[d, i] for i in range(1, n)]} for d in range(k)]
    nvlinkUses = k * (n + 1)          # broadcast: k out + k n in; reduction: k n out + k in; per direction k (n + 1)
    nicUses = 2 * (k - 1)
    rootRate = min(B / nvlinkUses, b / nicUses) if k > 1 else B / nvlinkUses
    timePerByte = 1.0 / (k * n * rootRate)
    formula = max((1 + 1.0 / n) / B, 2 * (k - 1) / (k * n * b)) if k > 1 else (1 + 1.0 / n) / B
    assert abs(timePerByte - formula) < 1e-12 * formula, (timePerByte, formula)
    bound = solveCollective(Topology(k, n, B, b, "full"), "allreduce", "h100")["timePerByte"]
    trees = [{"root": [0, 0], "kind": kind, "bytesPerSecond": 1.0, "tree": {"unicast": unicast, "hyperarcs": hyperarcs}} for kind in ("broadcast", "reduction")]
    write(f"hierarchical_k{k}_n{n}_b{b:g}", {"schedule": "hierarchical", "k": k, "n": n, "B": B, "b": b, "gpus": gpus, "trees": trees, "shifted": True,
                                             "timePerByte": timePerByte, "overMultimemOptimum": timePerByte / bound})


def forestcoll(k, n, B, b):
    """ForestColl's own trees with one tree per root (fixed_K = 1), and the same trees pruned at every NVSwitch by the
    rule of forestcoll_prune.py under H100 rules: one transfer into the switch, which then writes the whole server."""
    from forestcoll_prune import buildTopology, evaluate
    from pipeline_allgather import optimal_pipeline_spanning_trees
    B, b = int(B), int(b)  # ForestColl needs integer capacities
    graph, gpuNodes = buildTopology(k, n, B, b)
    _, (trees, chunks) = optimal_pipeline_spanning_trees(graph, compute_nodes=gpuNodes, fixed_K=1)
    rates = evaluate(k, n, B, b, 1)
    gpus = [[d, i] for d in range(k) for i in range(n)]
    plain, pruned = [], []
    for (root, index), paths in sorted(trees.items()):
        arcs = []
        for path in paths:
            (source, via), (_, destination) = path[0], path[-1]
            assert len(path) == 2 and source[1] == "GPU" and destination[1] == "GPU"
            arcs.append(([source[0], source[2]], [destination[0], destination[2]], "nvlink" if via[1] == "NVS" else "nic"))
        rootName = [root[0], root[2]]
        plain.append({"root": rootName, "kind": "broadcast", "bytesPerSecond": float(chunks[root, index]),
                      "tree": {"unicast": [[a, b_, kind] for a, b_, kind in arcs], "hyperarcs": []}})
        # pruning: per server, all transfers through the NVSwitch become one multicast, issued by a sender that is
        # not itself reached through that switch
        keep = [[a, b_, kind] for a, b_, kind in arcs if kind == "nic"]
        hyperarcs = []
        for domain in range(k):
            local = [(a, b_) for a, b_, kind in arcs if kind == "nvlink" and a[0] == domain]
            if not local:
                continue
            heads = [b_ for _, b_ in local]
            issuers = [a for a, _ in local if a not in heads]
            hyperarcs.append({"issuer": issuers[0], "headsReached": heads})
        pruned.append({"root": rootName, "kind": "broadcast", "bytesPerSecond": float(chunks[root, index]), "tree": {"unicast": keep, "hyperarcs": hyperarcs}})
    note = "reduction trees are the same trees with every arrow reversed"
    write(f"forestcoll_k1tree_k{k}_n{n}_b{b:g}", {"schedule": "forestcoll", "k": k, "n": n, "B": B, "b": b, "gpus": gpus, "trees": plain, "note": note,
                                                  "timePerByte": rates["forestcoll"]})
    write(f"forestcoll_pruned_k{k}_n{n}_b{b:g}", {"schedule": "forestcoll_pruned", "k": k, "n": n, "B": B, "b": b, "gpus": gpus, "trees": pruned, "note": note,
                                                  "timePerByte": rates["pruned_overlapped_h100"],
                                                  "sequentialTimePerByte": rates["pruned_sequential_h100"]})


def greedy(k, n, B, b, treesPerRoot, slack):
    """Trees of the greedy construction (hyper_trees.py) with their multiplicities."""
    import hyper_trees
    topology = Topology(k, n, B, b, "full")
    solution = solveCollective(topology, "allreduce", "h100")
    record = hyper_trees.attempt(topology, solution, treesPerRoot, slack)
    assert record["status"] == "ok", record["status"]
    gpus = topology.gpus()
    trees = []
    for kind, name in (("BC", "broadcast"), ("RE", "reduction")):
        graph, arcInfo, hyperarcs = hyper_trees.integerNetwork(topology, solution, kind, treesPerRoot, slack)
        result = hyper_trees.HyperBranchingGenerator(graph, gpus, treesPerRoot).generate()
        assert result["status"] == "ok"
        for treeId, edges in sorted(result["trees"].items(), key=lambda item: str(item[0])):
            unicast, gadgets = [], {}
            for tail, head in edges:
                if head[0] == "hyper":
                    gadgets.setdefault(head, {"issuer": list(tail), "headsReached": []})
                elif tail[0] == "hyper":
                    gadgets.setdefault(tail, {"issuer": None, "headsReached": []})["headsReached"].append(list(head))
                else:
                    unicast.append([list(tail), list(head)])
            trees.append({"root": list(treeId[0]), "kind": name, "bytesPerSecond": float(result["multiplicity"][treeId]),
                          "tree": {"unicast": unicast, "hyperarcs": [g for g in gadgets.values() if g["headsReached"]]}})
    write(f"greedy_k{k}_n{n}_b{b:g}", {"schedule": "greedy", "k": k, "n": n, "B": B, "b": b, "gpus": [list(g) for g in gpus], "trees": trees,
                                       "treesPerRoot": treesPerRoot, "slack": slack, "timePerByte": record["scheduleTimePerByte"],
                                       "overMultimemOptimum": record["scheduleOverLp"]})


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "hierarchical":
        hierarchical(1, 8, 478.0, 50.0)
        for b in (25.0, 50.0, 100.0):
            hierarchical(2, 8, 478.0, b)
        for b in (50.0, 100.0):
            hierarchical(4, 8, 478.0, b)
    elif what == "forestcoll":
        forestcoll(1, 8, 478.0, 50.0)
        for b in (50.0, 100.0):
            forestcoll(2, 8, 478.0, b)
    elif what == "greedy":
        greedy(2, 8, 478.0, 100.0, 9, 0.005)
