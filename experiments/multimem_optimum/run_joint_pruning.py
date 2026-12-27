"""E1.11. Joint ordinary tree packing, then E1.5 pruning on regular servers.

Run with python run_joint_pruning.py results/YYYY-MM-DD/joint_pruning.jsonl.
A tree on N GPUs has N-1 edges, of which m-1 to N-1 use NICs. With
translations over all roots, a tree's entire port vector is affine in that
count. The two endpoint trees thus suffice for the ordinary optimum.
"""
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy
import scipy

import colgen
import hyperarc_lp
from run_pruning import addLoads, treeOperations

COST = hyperarc_lp.COSTS["measured"]
KINDS = ("broadcast", "reduction")
SHAPES = ("local", "network")


def edges(m, shape):
    # Outward orientation for both phases, as required by addLoads.
    for d in range(1, m):
        yield (0, 0), (d, 0), "nic"
    for d in range(m):
        for i in range(1, 8):
            if shape == "local":
                yield (d, 0), (d, i), "nvl"
            else:
                yield (1 if d == 0 else 0, 0), (d, i), "nic"


def replay(m, shape, version, reduction):
    """Replay each root's translated schedule before collapsing equal port loads."""
    gpus = [(d, i) for d in range(m) for i in range(8)]
    loads = {}
    for root in gpus:
        def shift(gpu):
            return ((gpu[0] + root[0]) % m, (gpu[1] + root[1]) % 8)

        transfers = [(shift(a), shift(b), net) for a, b, net in edges(m, shape)]
        assert len(transfers) == len(gpus) - 1
        assert {b for _, b, _ in transfers} == set(gpus) - {root}
        ops = treeOperations(root, transfers, gpus, version)
        # A pruned local tree reaches each server exactly once. Reversing
        # this tree reduces each local input once, with no duplicate terms.
        if version == "pruned" and shape == "local":
            assert sum(op[0] == "multicast" for op in ops) == m
            assert len(ops) == 2 * m - 1
        addLoads(loads, ops, 1.0, gpus, COST, reduction)
    usage = {}
    for port in colgen.PORTS:
        values = [loads.get((gpu, port), 0.0) for gpu in gpus]
        assert max(values) - min(values) < 1e-8
        usage[port] = values[0]
    return usage


def fit(columns, caps, allowed):
    active = [[j for j in phase if allowed[j] > 1e-10] for phase in ((0, 1), (2, 3))]
    rate, _, _, weights = colgen.solveMaster(
        *[[columns[j] for j in phase] for phase in active], caps)
    shares = [0.0] * 4
    for j, w in zip(active[0] + active[1], weights, strict=True):
        shares[j] = float(w / rate)
    for offset in (0, 2):
        assert math.isclose(sum(shares[offset:offset + 2]), 1)
    return shares


def score(columns, shares, caps, count):
    loads = {p: sum(w * c[p] for w, c in zip(shares, columns)) for p in caps}
    rate = min(caps[p] / load for p, load in loads.items() if load > 0)
    return dict(algBW=count * rate, shares=shares, bytes=loads,
                utilization={p: rate * loads[p] / caps[p] for p in caps})


def evaluate(record, versions):
    m = record["k"]
    topology = hyperarc_lp.Topology(m, 8, 420., record["nic"])
    caps = {p: 420. if p.startswith("nvl") else record["nic"] for p in colgen.PORTS}
    bound = hyperarc_lp.solveCollective(topology, "allreduce", "none")["algBandwidth"]
    assert math.isclose(bound, record["algbwForestcoll"], rel_tol=1e-7)
    ordinary, pruned = versions
    shares = fit(ordinary, caps, [1] * 4)
    balanced = [(a + b) / 2 for a, b in zip(shares, shares[2:] + shares[:2])]
    variants = {}
    for label, weights in (("solver", shares), ("symmetric", balanced)):
        before = score(ordinary, weights, caps, 8 * m)
        after = score(pruned, weights, caps, 8 * m)
        refit = score(pruned, fit(pruned, caps, weights), caps, 8 * m)
        assert math.isclose(bound, before["algBW"], rel_tol=1e-7)
        for port in ("nic_in", "nic_out"):
            assert math.isclose(before["utilization"][port], 1, abs_tol=1e-7)
            assert math.isclose(before["bytes"][port], after["bytes"][port])
        assert after["algBW"] <= refit["algBW"] + 1e-6
        assert refit["algBW"] <= record["algbwLp"] + 1e-6
        variants[label] = dict(before=before, fixed=after, refit=refit)
    return dict(servers=m, gpusPerServer=8, nicGbps=8 * record["nicLine"],
                cost="measured", capacities=caps, ordinaryBound=bound,
                integrated=record["algbwLp"], variants=variants,
                shareOrder=[k + "_" + s for k in KINDS for s in SHAPES],
                rootTrees={s: list(edges(m, s)) for s in SHAPES})


def main(output):
    hyperarc_lp.COST_MODEL = "measured"
    inputs = Path(__file__).parent / "results/2026-12-09/measured_cost.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(host=platform.node(), cpu=platform.machine(), python=platform.python_version(),
               numpy=numpy.__version__, scipy=scipy.__version__, gpu="none")
    start = datetime.now(timezone.utc).isoformat()
    with output.open("x") as out:
        for m in (2, 4, 8):
            versions = [[replay(m, shape, version, kind == "reduction")
                         for kind in KINDS for shape in SHAPES]
                        for version in ("unpruned", "pruned")]
            for r in map(json.loads, inputs.read_text().splitlines()):
                if r.get("k") != m:
                    continue
                result = evaluate(r, versions)
                result.update(environment=env, startUTC=start, recordedUTC=datetime.now(timezone.utc).isoformat())
                print(json.dumps(result), file=out, flush=True)
                print(m, result["nicGbps"], result["ordinaryBound"], result["integrated"],
                      [(v["fixed"]["algBW"], v["refit"]["algBW"], v["before"]["shares"]) for v in result["variants"].values()])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
