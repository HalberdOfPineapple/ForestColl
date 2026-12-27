"""Synthesize or verify exact fractional communication schedules for Experiment 01.

Rates use GB/s, and b means effective bandwidth per GPU in one NIC direction.
For CLI examples and the certificate argument see OPTIMIZER.md.
"""
import argparse
import ast
from dataclasses import asdict, dataclass
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import sys

from exact_packing import dot, number, pack, require, solve_graph, verify_graph
from hyperarc_lp import COSTS


PHASES = {"allreduce": ("broadcast", "reduction"), "allgather": ("broadcast",),
          "reducescatter": ("reduction",), "broadcast": ("broadcast",)}


@dataclass(frozen=True)
class System:
    m: int
    n: int
    B: Q
    b: Q
    cost: str = "measured"

    def __post_init__(self):
        require(type(self.m) is int and type(self.n) is int and self.m >= 1 and self.n >= 2,
                "expected equal servers with n >= 2")
        require(self.cost in ("measured", "ideal"), "unsupported cost model")
        for key in ("B", "b"):
            object.__setattr__(self, key, number(getattr(self, key)))
        require(self.B > 0 and self.b >= 0, "invalid bandwidth")
        require(self.m == 1 or self.b > 0, "disconnected servers: maximum throughput is zero")

    @property
    def N(self):
        return self.m*self.n

    @property
    def costs(self):
        # Restore the finite decimal coefficients before doing any arithmetic.
        return {k: Q(str(v)) for k, v in COSTS[self.cost].items()}

    @property
    def capacities(self):
        return [self.N*self.B, self.N*self.B, self.N*self.b]

    def team(self, gpu):
        first = gpu//self.n*self.n
        return range(first, first+self.n)


def check_gpu(system, gpu):
    require(type(gpu) is int and 0 <= gpu < system.N, "unknown GPU")


def replay(system, phase, steps, root=0):
    """Check ordered data dependencies and count the four port loads for every GPU.

    A reduction consumes disjoint partial sums. Once consumed, a GPU cannot
    contribute again. With N distinct inputs a single survivor contains them all.
    """
    c = system.costs
    reducing = phase == "reduction"
    active = set(range(system.N)) if reducing else {root}
    loads = [[Q(0)]*4 for _ in range(system.N)]
    for op, *ids in steps:
        for gpu in ids:
            check_gpu(system, gpu)
        if op in ("nic", "nvlink"):
            u, v = ids
            require(u != v and u in active, "illegal sender or self-send")
            if op == "nvlink":
                require(v in system.team(u), "NVLink crosses a server boundary")
                loads[u][0] += c["unicastOut"]
                loads[v][1] += c["unicastIn"]
            else:
                loads[u][2] += 1
                loads[v][3] += 1
            if reducing:
                require(v in active, "receiver already gave up its partial sum")
                active.remove(u)
            else:
                active.add(v)
        else:
            require(op == ("load_reduce" if reducing else "multicast"), "unknown or wrong operation")
            issuer, = ids
            team = system.team(issuer)
            require(issuer in active, "issuer has no data")
            if reducing:
                require(active.issuperset(team), "duplicate or missing contribution")
                active.difference_update(team)
                active.add(issuer)
                loads[issuer][0] += c["lrIssuerOut"]
                loads[issuer][1] += c["lrIssuerIn"]
                for gpu in team:
                    loads[gpu][0] += c["lrMemberOut"]
                    loads[gpu][1] += c["lrMemberIn"]
            else:
                active.update(team)
                loads[issuer][0] += c["mcIssuerOut"]
                for gpu in team:
                    loads[gpu][0] += c["mcMemberOut"]
                    loads[gpu][1] += c["mcMemberIn"]
    require(active == ({root} if reducing else set(range(system.N))), "incomplete collective")
    return loads


def template_cost(system, phase, steps):
    # All N translations act regularly. Each GPU sees the same fraction of
    # these aggregate loads. Total NIC input always equals total NIC output.
    loads = replay(system, phase, steps)
    return tuple(sum(row[i] for row in loads) for i in range(3))


def reverse(steps):
    result = []
    for step in reversed(steps):
        if step[0] == "multicast":
            result.append(["load_reduce", step[1]])
        else:
            op, u, v = step
            result.append([op, v, u])
    return result


def templates(system):
    """Outward trees for root 0. NIC-only reaches local peers via server 1 when available."""
    n = system.n
    leaders = range(0, system.N, n)
    cross = [["nic", 0, g] for g in leaders if g]
    switch = cross + [["multicast", g] for g in leaders]
    plain = cross + [["nvlink", g, g+i] for g in leaders for i in range(1, n)]
    network = [["nic", n if g < n and system.m > 1 else 0, g]
               for g in [*range(n, system.N), *range(1, n)]]
    return [switch, plain, network]


def phase_bound(system, phase, prices):
    """Lower bound on price per payload byte for *all* routes (not just the supplied trees)."""
    out, inc, nic = prices
    c = system.costs
    local = out*c["unicastOut"] + inc*c["unicastIn"]
    if phase == "broadcast":
        group = out*(c["mcIssuerOut"] + system.n*c["mcMemberOut"]) + inc*system.n*c["mcMemberIn"]
    else:
        group = out*(c["lrIssuerOut"] + system.n*c["lrMemberOut"])
        group += inc*(c["lrIssuerIn"] + system.n*c["lrMemberIn"])
    return (system.m-1)*nic + (system.N-system.m)*min(nic, local, group/(system.n-1))


def fit(system, collective, options):
    """One column per pair enforces equal phase totals without coupling the two splits."""
    phases = PHASES[collective]
    choices = [options[k] for k in phases]
    costs = [[template_cost(system, phase, tree) for tree in trees]
             for phase, trees in zip(phases, choices)]
    pairs = list(product(*(range(len(trees)) for trees in choices)))
    columns = [tuple(map(sum, zip(*(cost[j] for cost, j in zip(costs, pair))))) for pair in pairs]
    rates, prices = pack(system.capacities, columns)
    streams = []
    for i, (phase, trees) in enumerate(zip(phases, choices)):
        for j, steps in enumerate(trees):
            value = sum(r for r, pair in zip(rates, pairs) if pair[i] == j)
            if value:
                streams.append(dict(phase=phase, rate=str(value), steps=steps))
    return sum(rates), prices, streams


def source_bound(system):
    # Every source operation pays at least a on NVLink out or 1 on NIC out.
    c = system.costs
    a = c["unicastOut"]
    require(c["mcIssuerOut"] + c["mcMemberOut"] >= a, "invalid source cut model")
    source = system.B/a + system.b
    return min(source, system.n*system.b) if system.m > 1 else source


def broadcast(system, root):
    """Pack single-source trees at the smaller of the source and source-server cuts."""
    check_gpu(system, root)
    n, m = system.n, system.m
    local = system.B/system.costs["unicastOut"]
    streams = []

    def emit(rate, steps):
        if not rate:
            return
        def shift(g):
            return ((g//n + root//n) % m)*n + (g % n + root % n) % n
        translated = [[op, shift(u), shift(v)] for op, u, v in steps]
        streams.append(dict(phase="broadcast", rate=str(rate), steps=translated))

    if m == 1:
        for op, rate in (("nvlink", local), ("nic", system.b)):
            emit(rate, [[op, g-1, g] for g in range(1, n)])
        return streams

    # n streams at t each. Stream 0 returns home via the last server.
    # Each remote server rotates the start of its local chain across streams.
    t = min(system.b, local/(n-1))
    for i in range(n):
        steps = [["nvlink", g-1, g] for g in range(1, n)] if i else []
        for d in range(1, m):
            steps.append(["nic", (d-1)*n+i, d*n+i])
            order = [d*n+(i+j) % n for j in range(n)]
            steps.extend(["nvlink", u, v] for u, v in zip(order, order[1:]))
        if not i:
            steps.extend(["nic", (m-1)*n+j, j] for j in range(1, n))
        emit(t, steps)
    # Spare NIC capacity can carry an additional chain without using NVLink.
    order = [d*n+i for i in range(n) for d in range(m)]
    emit(system.b-t, [["nic", u, v] for u, v in zip(order, order[1:])])
    return streams


def schedule(system, collective, root, rate, prices, streams):
    return dict(model={**asdict(system), "B": str(system.B), "b": str(system.b)},
                collective=collective, root=root, rotate=collective != "broadcast",
                rate=str(rate), prices=list(map(str, prices)), streams=streams)


def optimize(system, collective="allreduce", root=0):
    require(collective in PHASES, "unknown collective")
    if collective == "broadcast":
        result = schedule(system, collective, root, source_bound(system), [], broadcast(system, root))
    else:
        require(root == 0, "collective uses every root")
        options = templates(system)
        rate, prices, streams = fit(system, collective,
                                    {"broadcast": options, "reduction": list(map(reverse, options))})
        result = schedule(system, collective, 0, rate, prices, streams)
    verify(result)
    return result


def verify(result):
    """Only use the stated model, stream operations, rates and upper bound witness."""
    system = System(**result["model"])
    collective, root = result["collective"], result["root"]
    check_gpu(system, root)
    single = collective == "broadcast"
    require(collective in PHASES and result["rotate"] is (not single), "incorrect root convention")
    require(single or root == 0, "expected base root 0")
    rate = number(result["rate"])
    require(rate > 0, "invalid rate")
    totals = {phase: Q(0) for phase in PHASES[collective]}
    loads = [[Q(0)]*4 for _ in range(system.N)]
    for stream in result["streams"]:
        kind, value = stream["phase"], number(stream["rate"])
        require(kind in totals and value > 0, "invalid stream")
        totals[kind] += value
        for acc, use in zip(loads, replay(system, kind, stream["steps"], root)):
            for j in range(4):
                acc[j] += use[j]*value
    require(all(r == rate for r in totals.values()), "phase rates do not match")
    if not single:
        # Stream rates include all roots. Each of the N cyclic shifts gets 1/N.
        loads = [[sum(column)/system.N for column in zip(*loads)]]
    for load in loads:
        for usage, cap in zip(load, (system.B, system.B, system.b, system.b)):
            require(usage <= cap, "port overload")
    if single:
        require(rate == source_bound(system), "single-source cut not reached")
    else:
        prices = list(map(number, result["prices"]))
        require(len(prices) == 3 and min(prices) >= 0, "bad port prices")
        cost = sum(phase_bound(system, phase, prices) for phase in totals)
        require(cost > 0 and rate*cost == dot(system.capacities, prices), "no matching upper bound")
    return rate


def legacy_steps(system, entry):
    """Topologically sort colgen.py's outward representation before reversing reductions."""
    def gpu(value):
        d, i = ast.literal_eval(value) if isinstance(value, str) else value
        require(type(d) is int and type(i) is int and 0 <= d < system.m and 0 <= i < system.n,
                "bad legacy GPU index")
        return d*system.n+i

    pending = []
    for src, dst in entry["tree"]["unicast"]:
        u, v = gpu(src), gpu(dst)
        pending.append(["nvlink" if v in system.team(u) else "nic", u, v])
    for issuer in entry["tree"]["hyperarcs"]:
        pending.append(["multicast", gpu(issuer)])
    known = {0}
    steps = []
    while pending:
        i = next((i for i, op in enumerate(pending) if op[1] in known), None)
        require(i is not None, "unreachable legacy operation")
        step = pending.pop(i)
        if step[0] == "multicast":
            known.update(system.team(step[1]))
        else:
            known.add(step[2])
        steps.append(step)
    return reverse(steps) if entry["kind"] == "reduction" else steps


def audit(record):
    """Score a colgen export, then test whether its route set can attain the exact optimum."""
    require(record.get("fabric", "full") == "full" and record.get("multimem", True) is True,
            "audit expects full-network multimem colgen output")
    system = System(record["k"], record["n"], record["B"], record["b"], record["cost"])
    options = {phase: [] for phase in PHASES["allreduce"]}
    totals = {phase: Q(0) for phase in options}
    usage = {phase: [Q(0)]*3 for phase in options}
    for entry in record["trees"]:
        phase = entry["kind"]
        share = number(entry["shareOfRootRate"])
        require(phase in options and share > 0, "invalid legacy tree")
        steps = legacy_steps(system, entry)
        cost = template_cost(system, phase, steps)
        options[phase].append(steps)
        totals[phase] += share
        for j in range(3):
            usage[phase][j] += share*cost[j]
    require(all(abs(s-1) <= Q("1e-9") for s in totals.values()), "legacy shares do not sum to one")
    # Rounded JSON weights need not sum to one. Report the exact rate for
    # their normalized ratios separately from that of reoptimizing the shares.
    loads = [sum(usage[k][j]/totals[k] for k in options) for j in range(3)]
    fixed = min(cap/x for cap, x in zip(system.capacities, loads) if x)
    restricted, _, streams = fit(system, "allreduce", options)
    result = optimize(system)
    optimum = number(result["rate"])
    require(fixed <= restricted <= optimum, "inconsistent bounds")
    if restricted == optimum:
        result["streams"] = streams
        verify(result)
    result["audit"] = dict(originalShareSums={k: str(v) for k, v in totals.items()},
                           normalizedRate=str(fixed), normalizedOptimal=fixed == optimum,
                           bestRateOnOriginalTrees=str(restricted), originalTreesSuffice=restricted == optimum,
                           originalSharesExact=all(s == 1 for s in totals.values()) and fixed == optimum)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve", help="regular full-network schedule, rates in GB/s")
    solve.add_argument("collective", choices=PHASES)
    solve.add_argument("--servers", type=int, required=True)
    solve.add_argument("--gpus", type=int, default=8, help="GPUs per server")
    solve.add_argument("--nvlink", required=True, help="NVLink wire capacity per direction")
    solve.add_argument("--nic", required=True, help="effective NIC capacity per direction")
    solve.add_argument("--cost", choices=("ideal", "measured"), default="measured")
    solve.add_argument("--root", type=int, default=0, help="single-source broadcast GPU")
    for command, help_text in [("audit", "check and refit a regular colgen.py AllReduce JSON"),
                               ("graph", "exact broadcast on a small directed hypergraph"),
                               ("verify", "verify a schedule and matching upper bound")]:
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "solve":
        system = System(args.servers, args.gpus, args.nvlink, args.nic, args.cost)
        result = optimize(system, args.collective, args.root)
    else:
        record = json.loads(args.file.read_text(), parse_float=str)
        if args.command == "graph":
            result = solve_graph(record)
        elif args.command == "audit":
            result = audit(record)
        else:
            rate = verify(record) if "collective" in record else verify_graph(record)
            result = dict(verified=True, rate=str(rate), decimal=float(rate))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError, SyntaxError, OSError) as error:
        sys.exit(f"Cannot certify: {error}")
