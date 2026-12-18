"""Summary of run_pruning.py: per system, ForestColl, ForestColl + pruning under two ways to choose the number of trees
per root, the hierarchical schedule and the multimem-aware optimum. Writes pruning_summary.json next to the input.

Two ways to choose the number of trees per root:
- "before pruning": as the ForestColl paper does: the count below 10 whose unpruned trees are fastest (smallest on ties).
- "after pruning":  the count, out of 1-10 and ForestColl's best number, that is fastest once pruned (smallest on ties).
Usage: python summarize_pruning.py results/2026-12-16/pruning.jsonl
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOLERANCE = 1e-9


def loadRows(path):
    return [json.loads(line) for line in open(path)]


def references():
    """Speeds of the hierarchical schedule and the multimem-aware optimum, from the recorded results."""
    table = {}
    for row in loadRows(os.path.join(HERE, "results", "2026-12-04", "grid.jsonl")):
        if row.get("semantics") == "h100" and row.get("collective") == "allreduce" and row["n"] == 8 and row["fabric"] == "full":
            hierarchical = min(row["B"] / (1 + 1 / 8), row["k"] * 8 * row["b"] / (2 * (row["k"] - 1)))
            table[("ideal", row["b"], (8,) * row["k"])] = (hierarchical, 1 / row["timePerByte"])
    for row in loadRows(os.path.join(HERE, "results", "2026-12-09", "measured_cost.jsonl")):
        if row.get("part") == "several_servers":
            table[("measured", round(row["nicLine"] * 0.92, 6), (8,) * row["k"])] = (row["algbwHierarchical"], row["algbwLp"])
    for row in loadRows(os.path.join(HERE, "results", "2026-12-16", "unequal.jsonl")):
        nics = {str(domain["nic"]) for domain in row["domains"]}
        servers = tuple(domain["gpus"] for domain in row["domains"])
        if len(nics) == 1 and len(set(servers)) == 2 and all(domain["multimem"] for domain in row["domains"]):
            table[("ideal", float(nics.pop()), servers)] = (None, row["multimem"])
    return table


def fastest(rows, version):
    best = max(row["algBandwidth"][version] for row in rows)
    return min((row for row in rows if row["algBandwidth"][version] > best * (1 - TOLERANCE)), key=lambda row: row["treesPerRoot"])


def main():
    rows = loadRows(sys.argv[1])
    table = references()
    systems = {}
    for row in rows:
        systems.setdefault((row["cost"], row["nic"], tuple(row["servers"])), []).append(row)
    summary = []
    for key, group in systems.items():
        done = [row for row in group if row["status"] == "ok" and row["seed"] == 0]
        small = [row for row in done if row["fixedTreeCount"] is not None and row["fixedTreeCount"] < 10]
        unpruned = fastest(done, "unpruned")
        paperChoice = fastest(small, "unpruned")
        afterChoice = fastest(done, "pruned")
        seedSpread = max(abs(a["algBandwidth"][v] / b["algBandwidth"][v] - 1) for a in group for b in group if a["status"] == b["status"] == "ok"
                         and a["fixedTreeCount"] == b["fixedTreeCount"] for v in ("unpruned", "pruned"))
        hierarchical, optimum = table[key]
        summary.append({"cost": key[0], "nic": key[1], "servers": key[2],
                        "forestColl": unpruned["algBandwidth"]["unpruned"], "forestCollTrees": unpruned["treesPerRoot"],
                        "prunedChosenBefore": paperChoice["algBandwidth"]["pruned"], "treesChosenBefore": paperChoice["treesPerRoot"],
                        "prunedChosenAfter": afterChoice["algBandwidth"]["pruned"], "treesChosenAfter": afterChoice["treesPerRoot"],
                        "prunedExtendedBest": max(row["algBandwidth"]["prunedExtended"] for row in done),
                        "prunedExtendedEvenBest": max(row["algBandwidth"]["prunedExtendedEven"] for row in done),
                        "hierarchical": hierarchical, "optimum": optimum, "seedSpread": seedSpread,
                        "notFinished": [row["fixedTreeCount"] for row in group if row["status"] != "ok"]})
    summary.sort(key=lambda row: (row["cost"] != "measured", len(row["servers"]), [-size for size in row["servers"]], row["nic"]))
    with open(os.path.join(os.path.dirname(sys.argv[1]), "pruning_summary.json"), "w") as output:
        json.dump(summary, output, indent=1)
    for row in summary:
        print(row["cost"], row["servers"], row["nic"], *(f"{row[name]:.1f}" if isinstance(row[name], float) else row[name] for name in
              ("forestColl", "forestCollTrees", "prunedChosenBefore", "treesChosenBefore", "prunedChosenAfter", "treesChosenAfter",
               "prunedExtendedBest", "prunedExtendedEvenBest", "hierarchical", "optimum")), "spread", row["seedSpread"], "missing", row["notFinished"])


if __name__ == "__main__":
    main()
