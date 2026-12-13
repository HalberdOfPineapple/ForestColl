"""E4.3: joint choice of primitives for concurrent collectives on overlapping groups (one NVLink domain).

Layout: every GPU is in one tensor-parallel (TP) group of size 4 and one data-parallel (DP) group of size 2.
Each collective can be done with its multimem schedule, its unicast schedule, or any mix. A schedule costs
(egress, ingress) wire bytes per payload byte on every member's NVLink port. All GPUs are alike, so one GPU's
two port directions are the only constraints: summed load <= capacity x finish time.

Independent templates: each collective takes the option that is fastest when it runs alone.
Joint plan: a linear program chooses the mix for all collectives together to minimize the common finish time.
Writes results/2026-12-04/joint_plan.jsonl.
"""
import itertools
import json
import os

from scipy.optimize import linprog

CAPACITY = {"ideal": 478.0, "measured": 420.0}


def options(kind, groupSize, costs):
    """{optionName: (egress, ingress)} per payload byte of the collective, on each member."""
    g = groupSize
    unicastFactor = 1.14 if costs == "measured" else 1.0
    if costs == "measured":
        multicast = (1.15 / g + 0.125, 1.15)                 # multimem.st: issuer egress, member ingress, write responses
        loadReduce = (1.15 + 0.062 / g, 1.15 / g + 0.239)    # multimem.ld_reduce: replies, issuer ingress, read requests
    else:
        multicast = (1.0 / g, 1.0)
        loadReduce = (1.0, 1.0 / g)
    ring = (g - 1) / g * unicastFactor
    if kind == "allgather":
        return {"multimem": multicast, "unicast": (ring, ring)}
    if kind == "reducescatter":
        return {"multimem": loadReduce, "unicast": (ring, ring)}
    return {"multimem": (multicast[0] + loadReduce[0], multicast[1] + loadReduce[1]), "unicast": (2 * ring, 2 * ring)}


def bestAlone(optionCosts):
    return min(optionCosts, key=lambda name: max(optionCosts[name]))


def plan(collectives, costs):
    """collectives: list of (kind, groupSize, relativeSize). Returns times per unit payload (seconds per GB of size 1)."""
    capacity = CAPACITY[costs]
    allOptions = [options(kind, g, costs) for kind, g, _ in collectives]
    # independent: each takes its best-alone option
    egress = ingress = 0.0
    choice = []
    for (kind, g, size), optionCosts in zip(collectives, allOptions):
        name = bestAlone(optionCosts)
        choice.append(name)
        egress += size * optionCosts[name][0]
        ingress += size * optionCosts[name][1]
    independentTime = max(egress, ingress) / capacity
    # joint LP: variables = share of each (collective, option), then T
    names = [(index, name) for index, optionCosts in enumerate(allOptions) for name in optionCosts]
    count = len(names)
    egressRow = [collectives[index][2] * allOptions[index][name][0] for index, name in names] + [-capacity]
    ingressRow = [collectives[index][2] * allOptions[index][name][1] for index, name in names] + [-capacity]
    equalities = []
    for index in range(len(collectives)):
        equalities.append([1.0 if other == index else 0.0 for other, _ in names] + [0.0])
    result = linprog([0.0] * count + [1.0], A_ub=[egressRow, ingressRow], b_ub=[0.0, 0.0], A_eq=equalities,
                     b_eq=[1.0] * len(collectives), bounds=[(0, 1)] * count + [(0, None)], method="highs")
    shares = {f"{collectives[index][0]}{collectives[index][1]}_{name}": round(result.x[position], 3)
              for position, (index, name) in enumerate(names)}
    return {"independentChoice": choice, "independentTime": independentTime, "jointTime": result.x[-1], "jointShares": shares,
            "gain": independentTime / result.x[-1]}


if __name__ == "__main__":
    sets = {
        "TP allreduce + DP allreduce": [("allreduce", 4), ("allreduce", 2)],
        "TP allgather + DP reducescatter": [("allgather", 4), ("reducescatter", 2)],
        "TP reducescatter + DP allgather": [("reducescatter", 4), ("allgather", 2)],
        "TP allgather + DP allgather": [("allgather", 4), ("allgather", 2)],
        "TP allreduce + DP allgather": [("allreduce", 4), ("allgather", 2)],
        "TP allgather + TP reducescatter (one group, FSDP)": [("allgather", 4), ("reducescatter", 4)],
        "TP allgather + DP allreduce": [("allgather", 4), ("allreduce", 2)],
    }
    os.makedirs("results/2026-12-04", exist_ok=True)
    with open("results/2026-12-04/joint_plan.jsonl", "w") as output:
        for costs in ("ideal", "measured"):
            for name, pair in sets.items():
                for ratio in ((1.0, 1.0), (4.0, 1.0), (1.0, 4.0)):
                    collectives = [(kind, g, size) for (kind, g), size in zip(pair, ratio)]
                    record = dict(costs=costs, set=name, sizes=ratio, **plan(collectives, costs))
                    output.write(json.dumps(record) + "\n")
                    print(f"{costs:8} {name:50} sizes {ratio}: independent {record['independentChoice']} gain {record['gain']:.3f} joint {record['jointShares']}")

    # Group-size sweep: an allgather in one group kind and a reduce-scatter in the other, equal sizes.
    with open("results/2026-12-04/joint_plan_sizes.jsonl", "w") as output:
        for costs in ("ideal", "measured"):
            for first, second in itertools.product((2, 4, 8, 16), repeat=2):
                for name, kinds in (("allgather + reducescatter", ("allgather", "reducescatter")), ("allreduce + allreduce", ("allreduce", "allreduce")),
                                    ("allreduce + allgather", ("allreduce", "allgather"))):
                    record = dict(costs=costs, set=name, firstGroup=first, secondGroup=second,
                                  **plan([(kinds[0], first, 1.0), (kinds[1], second, 1.0)], costs))
                    output.write(json.dumps(record) + "\n")
