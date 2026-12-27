"""E1.14. Compare expanded exact AllReduce schedules with A–J on the same systems."""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from fractions import Fraction as Q
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

import certify_refit
import hyperarc_lp
import multimem_optimal as exact
import run_joint_pruning as joint
import run_pruning
from summarize_pruning import fastest


SYSTEMS = [(m, b) for m in (2, 4, 8) for b in (46, 92)]
ARCHIVE = Path(__file__).resolve().parent / "results"
networkx_flow = nx.maximum_flow_value


def integer_flow(graph, source, sink):
    """Use SciPy Dinic only on bounded integer DiGraphs in ForestColl."""
    successors = graph._succ
    index = dict(zip(successors, range(len(successors))))
    pointers = [0]
    columns = []
    capacities = []
    for neighbors in successors.values():
        for target, attrs in neighbors.items():
            capacity = attrs.get("capacity")
            if capacity is not None and (type(capacity) is not int or capacity < 0):
                return networkx_flow(graph, source, sink)
            columns.append(index[target])
            capacities.append(capacity)
        pointers.append(len(columns))
    # A finite cut uses at most the sum of all explicit capacities.
    infinity = 1 + sum(c for c in capacities if c is not None)
    if infinity >= 2**30:
        return networkx_flow(graph, source, sink)
    data = [infinity if c is None else c for c in capacities]
    size = len(index)
    matrix = csr_matrix((data, columns, pointers), shape=(size, size), dtype=np.int32)
    value = int(maximum_flow(matrix, index[source], index[sink]).flow_value)
    if value >= infinity:
        return networkx_flow(graph, source, sink)
    return value


def evaluate_candidate(case):
    # Scope the faster flow oracle to this experiment and this worker only.
    with patch.object(nx, "maximum_flow_value", integer_flow):
        return run_pruning.evaluate(case)


def utc():
    return datetime.now(timezone.utc).isoformat()


def generate_candidates(directory, workers):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Launch with PYTHONHASHSEED=0 to reproduce the original tree order")
    directory.mkdir(parents=True, exist_ok=True)
    environment = dict(host=platform.node(), cpu=platform.machine(), python=platform.python_version(),
                       numpy=np.__version__, scipy=scipy.__version__, networkx=nx.__version__,
                       gpu="none", workers=workers, start=utc(), hashSeed=0,
                       gitHead=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    with (directory / "environment.json").open("x") as output:
        json.dump(environment, output, indent=2)
    cases = [dict(cost="measured", nvlink=420., nic=float(b), servers=[8] * m,
                  fixedTreeCount=count, seed=0)
             for m, b in reversed(SYSTEMS) for count in reversed(run_pruning.TREE_COUNTS)]
    with (directory / "candidates.jsonl").open("x") as output, ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(evaluate_candidate, case) for case in cases]
        for future in as_completed(futures):
            row = future.result()
            print(json.dumps(dict(row, finished=utc())), file=output, flush=True)
            print(len(row["servers"]), row["nic"], row["fixedTreeCount"], row["seconds"], flush=True)


def run_search(directory, m, b):
    """Keep the original numerical result distinct from its optional exact refit."""
    stem = directory / f"search_{m}_{b}"
    command = [sys.executable, str(Path(__file__).with_name("colgen.py")),
               "--cost", "measured", "--k", str(m), "--n", "8", "--B", "420", "--b", str(b),
               "--certificate-output", str(stem.with_suffix(".certificate.json"))]
    with stem.with_suffix(".json").open("x") as output:
        subprocess.run(command, check=True, stdout=output)
    return m, b, utc()


def generate_searches(directory):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(run_search, directory, m, b) for m, b in reversed(SYSTEMS)]
        for job in as_completed(jobs):
            print(job.result(), flush=True)


def replay_piece(stream, root, m, share, loads, costs):
    """Track the original inputs in each partial sum, for one translated tree."""
    count = 8*m
    complete = (1 << count) - 1
    reducing = stream["phase"] == "reduction"
    values = [1 << i if reducing else (complete if i == root else 0) for i in range(count)]

    def translate(gpu):
        assert 0 <= gpu < count
        return ((root//8 + gpu//8) % m)*8 + (root + gpu) % 8

    def deliver(sender, receiver):
        assert sender != receiver and values[sender]
        if reducing:
            assert values[receiver] and not values[receiver] & values[sender]
            values[receiver] |= values[sender]
            values[sender] = 0
        else:
            values[receiver] = values[sender]

    for op, *ids in stream["steps"]:
        if op in ("nic", "nvlink"):
            sender, receiver = map(translate, ids)
            deliver(sender, receiver)
            if op == "nic":
                loads[sender]["nic_out"] += share
                loads[receiver]["nic_in"] += share
            else:
                assert sender//8 == receiver//8
                loads[sender]["nvl_out"] += share*costs["unicastOut"]
                loads[receiver]["nvl_in"] += share*costs["unicastIn"]
            continue
        assert op == ("load_reduce" if reducing else "multicast")
        issuer, = map(translate, ids)
        prefix = "lr" if reducing else "mc"
        for member in range(issuer//8*8, issuer//8*8 + 8):
            if member != issuer:
                if reducing:
                    deliver(member, issuer)
                else:
                    deliver(issuer, member)
            for direction in ("In", "Out"):
                port = "nvl_" + direction.lower()
                loads[member][port] += share*costs[prefix + "Member" + direction]
                if member == issuer:
                    loads[issuer][port] += share*costs.get(prefix + "Issuer" + direction, 0)
    assert values[root] == complete
    assert sum(values) == (complete if reducing else complete*count)


def replay_all_roots(streams, m, b):
    """Use only the routes and relative shares. Never read a claimed aggregate rate."""
    capacities = dict(nvl_out=420, nvl_in=420, nic_out=b, nic_in=b)
    costs = {key: Q(str(value)) for key, value in hyperarc_lp.COSTS["measured"].items()}
    loads = [dict.fromkeys(capacities, Q(0)) for _ in range(8*m)]
    assert {s["phase"] for s in streams} == set(joint.KINDS)
    for phase in ("reduction", "broadcast"):
        group = [s for s in streams if s["phase"] == phase]
        total = sum(Q(s["rate"]) for s in group)
        for stream in group:
            assert Q(stream["rate"]) > 0
            share = Q(stream["rate"])/total/len(loads)
            for root in range(len(loads)):
                replay_piece(stream, root, m, share, loads, costs)
    limits = {p: cap/max(row[p] for row in loads) for p, cap in capacities.items()
              if any(row[p] for row in loads)}
    rate = min(limits.values())
    return dict(rate=str(rate), GBps=float(rate), roots=len(loads),
                trees=len(loads)*len(streams), steps=len(loads)*sum(len(s["steps"]) for s in streams),
                limitingPorts=[p for p, v in limits.items() if v == rate],
                wireBytesPerPayloadByte=[{p: str(v) for p, v in row.items()} for row in loads])


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_candidates(candidates):
    saved = [row for row in rows(ARCHIVE / "2026-12-16/pruning.jsonl")
             if row["cost"] == "measured" and row["seed"] == 0]
    keys = {(m, b, count) for m, b in SYSTEMS for count in run_pruning.TREE_COUNTS}
    index = {(len(r["servers"]), r["nic"], r["fixedTreeCount"]): r for r in candidates}
    assert set(index) == keys and len(candidates) == len(keys)
    assert len(saved) == 44
    for old in saved:
        new = index[len(old["servers"]), old["nic"], old["fixedTreeCount"]]
        for key in ("servers", "nvlink", "cost", "seed", "treesPerRoot", "algBandwidth"):
            assert new[key] == old[key], (key, new, old)
    return len(saved)


def baseline_rates(m, b, candidates):
    """Recompute the two selection rules, the joint fits and the flow bounds."""
    group = [r for r in candidates if r["servers"] == [8]*m and r["nic"] == b]
    automatic, = [r for r in group if r["fixedTreeCount"] is None]
    before = fastest([r for r in group if r["fixedTreeCount"] in range(1, 10)], "unpruned")
    after = fastest(group, "pruned")
    hyperarc_lp.COST_MODEL = "measured"
    topology = hyperarc_lp.Topology(m, 8, 420., b, "full")
    flow = hyperarc_lp.solveCollective(topology, "allreduce", "h100")["algBandwidth"]
    one = hyperarc_lp.Topology(1, 8, 420., 0.)
    local = hyperarc_lp.solveCollective(one, "allreduce", "h100")["algBandwidth"]
    versions = [[joint.replay(m, shape, version, phase == "reduction")
                 for phase in joint.KINDS for shape in joint.SHAPES]
                for version in ("unpruned", "pruned")]
    plan = joint.evaluate(dict(k=m, nic=b, nicLine=b*100/92,
                               algbwForestcoll=automatic["algBandwidth"]["unpruned"], algbwLp=flow), versions)
    variants = plan["variants"]
    solver = variants["solver"]
    refit = certify_refit.certify(certify_refit.tree_costs(m), [8*m*420, 8*m*420, 8*m*b])
    rates = dict(A=automatic["algBandwidth"]["unpruned"], B=solver["before"]["algBW"],
                 C=before["algBandwidth"]["pruned"], D=after["algBandwidth"]["pruned"],
                 E=solver["fixed"]["algBW"], F=solver["refit"]["algBW"],
                 G=variants["symmetric"]["refit"]["algBW"], H=min(local, 8*m*b/(2*(m-1))),
                 J=refit["GBps"])
    selected = {name: r["treesPerRoot"] for name, r in zip("ACD", (automatic, before, after))}
    return dict(servers=m, nicGbps=400 if b == 46 else 800, cost="measured", selected=selected,
                rates=rates, integratedFlowBoundGBps=flow, joint=variants, refit=refit)


def check_history(row):
    m, line = row["servers"], row["nicGbps"]
    old, = [r for r in rows(ARCHIVE / "2026-12-09/measured_cost.jsonl")
            if r["part"] == "several_servers" and (r["k"], 8*r["nicLine"]) == (m, line)]
    plans, = [r["variants"] for r in rows(ARCHIVE / "2026-12-24/joint_pruning.jsonl")
              if (r["servers"], r["nicGbps"]) == (m, line)]
    proof, = [r["full"] for r in rows(ARCHIVE / "2026-12-27/refit_certificates.jsonl")
              if (r["servers"], r["nicGbps"]) == (m, line)]
    assert proof["rate"] == row["refit"]["rate"]
    assert math.isclose(row["integratedFlowBoundGBps"], old["algbwLp"], rel_tol=1e-9)
    checks = dict(A=old["algbwForestcoll"], B=plans["solver"]["before"]["algBW"],
                  E=plans["solver"]["fixed"]["algBW"], F=plans["solver"]["refit"]["algBW"],
                  G=plans["symmetric"]["refit"]["algBW"], H=old["algbwHierarchical"])
    for key, saved in checks.items():
        assert math.isclose(row["rates"][key], saved, rel_tol=1e-9), (key, saved, row["rates"][key])


def run_exact(directory):
    candidates = rows(directory / "candidates.jsonl")
    matched = check_candidates(candidates)
    with (directory / "replay.jsonl").open("x") as output:
        for m, b in SYSTEMS:
            row = baseline_rates(m, b, candidates)
            check_history(row)
            schedule = exact.optimize(exact.System(m, 8, 420, b), "allreduce")
            path = directory / f"allreduce_{m}_{b}.json"
            with path.open("x") as file:
                json.dump(schedule, file, indent=2)
            emitted = json.loads(path.read_text())
            replay = replay_all_roots(emitted["streams"], m, b)
            rate = Q(replay["rate"])
            assert rate == exact.verify(emitted) == Q(row["refit"]["rate"])
            assert math.isclose(float(rate), row["integratedFlowBoundGBps"], rel_tol=1e-9)
            row.update(replay=replay, file=path.name, matchedCandidates=matched, finished=utc())
            print(json.dumps(row), file=output, flush=True)
            print(m, b, replay["GBps"], replay["limitingPorts"], row["rates"], flush=True)


def compare_search(directory, row):
    """Measure I at the saved decimal ratios before inspecting its exact certificate."""
    m = row["servers"]
    b = 46 if row["nicGbps"] == 400 else 92
    stem = directory / f"search_{m}_{b}"
    search = json.loads(stem.with_suffix(".json").read_text())
    assert (search["k"], search["n"], search["B"], search["b"], search["cost"]) == (m, 8, 420, b, "measured")
    system = exact.System(m, 8, 420, b)
    streams = [dict(phase=entry["kind"], rate=str(entry["shareOfRootRate"]),
                    steps=exact.legacy_steps(system, entry)) for entry in search["trees"]]
    replay = replay_all_roots(streams, m, b)
    certificate = json.loads(stem.with_suffix(".certificate.json").read_text())
    audit = certificate["audit"]
    optimal = Q(row["replay"]["rate"])
    achieved = Q(replay["rate"])
    assert exact.verify(certificate) == optimal
    assert Q(audit["normalizedRate"]) == achieved <= Q(audit["bestRateOnOriginalTrees"]) <= optimal
    assert math.isclose(float(achieved), 1/search["timePerByte"], rel_tol=1e-9)
    rates = dict(row["rates"], I=float(achieved))
    assert set(rates) == set("ABCDEFGHIJ") and max(rates.values()) <= float(optimal)*(1 + 1e-9)
    return dict(servers=m, nicGbps=row["nicGbps"], cost=row["cost"], selected=row["selected"],
                ratesGBps=dict(sorted(rates.items())), exactSchedule=row["file"], exactGBps=float(optimal),
                gainPercent={key: 100*(float(optimal)/v - 1) for key, v in sorted(rates.items())},
                boundGBps=row["integratedFlowBoundGBps"], timeRatio=float(row["integratedFlowBoundGBps"]/float(optimal)),
                search=dict(file=stem.name+".json", replayRate=str(achieved), iterations=search["iterations"],
                            seconds=search["seconds"], pricingAllOptimal=search["pricingAllOptimal"],
                            converged=search["converged"], exactGainPercent=str(100*(optimal/achieved - 1)), **audit),
                finished=utc())


def compare(directory):
    data = rows(directory / "replay.jsonl")
    assert len(data) == len(SYSTEMS)
    comparison = [compare_search(directory, row) for row in data]
    with (directory / "comparison.jsonl").open("x") as output:
        for row in comparison:
            print(json.dumps(row), file=output)
            print(row["servers"], row["nicGbps"], row["exactGBps"], row["ratesGBps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory")
    parser.add_argument("--workers", type=int, default=4, help="ForestColl worker processes")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable Python assertions to run the consistency checks")
    generate_candidates(args.directory, args.workers)
    run_exact(args.directory)
    generate_searches(args.directory)
    compare(args.directory)


if __name__ == "__main__":
    main()
