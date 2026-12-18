"""Read a stored AllReduce schedule of plan 01 and describe it for execution and measurement.

Plan 01 stores schedules in two formats:
  * export format (export_schedules.py): every root's trees, arcs labelled "nvlink"/"nic",
    multicasts as {"issuer", "headsReached"}, a tree weight "bytesPerSecond";
  * column-generation format (colgen.py): the trees of root (0, 0) only, with
    "shareOfRootRate" and "portUses"; every other root uses the same trees shifted by
    (server, index) -> (server + a mod m, index + c mod n). Arcs between servers are NIC
    transfers, arcs inside a server plain NVLink transfers, and each listed issuer does a
    multicast store (broadcast) or load-reduce (reduction) over its whole server.

Both are turned into one list of trees for all N roots, with typed arcs. A reduction tree is
kept as stored, as an out-tree from its root: arc (a, b) means b sends its partial sum to a.

From the trees, the port load factor L_p is computed: data bytes that one GPU port carries per
byte of AllReduce payload (per GPU), for p in NVLink out/in and NIC out/in, under H100 behaviour
(the issuer is in its multicast team). algBW x L_p is the data rate the schedule needs from
that port; it replaces nccl-tests' busBW, whose factor 2(N - 1)/N holds only for plain
transfers.

Usage: python schedule_model.py <schedule.json> [...]   prints one JSON line per file.
"""
import ast
import json
import sys
from dataclasses import dataclass, field

PORTS = ("nvl_out", "nvl_in", "nic_out", "nic_in")


@dataclass
class Tree:
    root: tuple            # (server, index)
    kind: str              # "broadcast" or "reduction"
    share: float           # fraction of the root's slice carried by this tree
    unicast: list = field(default_factory=list)   # [(tail, head, "nvlink" | "nic")]
    issuers: list = field(default_factory=list)   # GPUs that issue a server-wide multimem op


@dataclass
class Schedule:
    name: str
    servers: int           # m
    gpus_per_server: int   # n
    trees: list            # Tree for every root
    predicted_algbw_gbs: float
    cost: str              # "ideal" or "measured": which costs the prediction used

    @property
    def gpu_count(self):
        return self.servers * self.gpus_per_server

    def gpus(self):
        return [(s, i) for s in range(self.servers) for i in range(self.gpus_per_server)]


def parseGpu(value):
    if isinstance(value, str):
        return tuple(ast.literal_eval(value))
    return tuple(value)


def linkKind(tail, head):
    return "nvlink" if tail[0] == head[0] else "nic"


def shiftGpu(gpu, offset, servers, gpus_per_server):
    return ((gpu[0] + offset[0]) % servers, (gpu[1] + offset[1]) % gpus_per_server)


def fromColgen(name, data):
    servers = data["k"]
    gpus_per_server = data["n"]
    base = []
    for stored in data["trees"]:
        tree = Tree(root=(0, 0), kind=stored["kind"], share=stored["shareOfRootRate"])
        for tail, head in stored["tree"]["unicast"]:
            tail, head = parseGpu(tail), parseGpu(head)
            tree.unicast.append((tail, head, linkKind(tail, head)))
        tree.issuers = [parseGpu(g) for g in stored["tree"].get("hyperarcs", [])]
        base.append(tree)
    trees = []
    for offset in [(a, c) for a in range(servers) for c in range(gpus_per_server)]:
        for tree in base:
            def move(gpu):
                return shiftGpu(gpu, offset, servers, gpus_per_server)
            trees.append(Tree(
                root=move(tree.root), kind=tree.kind, share=tree.share,
                unicast=[(move(t), move(h), k) for t, h, k in tree.unicast],
                issuers=[move(g) for g in tree.issuers]))
    return Schedule(name, servers, gpus_per_server, trees,
                    predicted_algbw_gbs=1.0 / data["timePerByte"], cost=data.get("cost", "ideal"))


def fromExport(name, data):
    servers = data["k"]
    gpus_per_server = data["n"]
    raw = []
    for stored in data["trees"]:
        tree = Tree(root=parseGpu(stored["root"]), kind=stored["kind"], share=stored["bytesPerSecond"])
        for arc in stored["tree"]["unicast"]:
            tail, head = parseGpu(arc[0]), parseGpu(arc[1])
            kind = arc[2] if len(arc) > 2 else linkKind(tail, head)
            tree.unicast.append((tail, head, kind))
        for hyper in stored["tree"].get("hyperarcs", []):
            tree.issuers.append(parseGpu(hyper["issuer"]))
        raw.append(tree)
    # Only some files store reduction trees; ForestColl's own trees use the broadcast trees
    # reversed for the reduction ("as broadcast, reversed" in plan 01).
    if not any(t.kind == "reduction" for t in raw):
        raw += [Tree(t.root, "reduction", t.share, list(t.unicast), list(t.issuers)) for t in raw]
    # Normalize weights so each root's broadcast trees sum to 1.
    trees = []
    shifted = data.get("shifted", False) or len({t.root for t in raw}) == 1
    roots = [(s, i) for s in range(servers) for i in range(gpus_per_server)]
    for kind in ("broadcast", "reduction"):
        of_kind = [t for t in raw if t.kind == kind]
        if shifted:
            total = sum(t.share for t in of_kind)
            for offset in roots:
                for t in of_kind:
                    def move(gpu):
                        return shiftGpu(gpu, offset, servers, gpus_per_server)
                    trees.append(Tree(move(t.root), kind, t.share / total,
                                      [(move(a), move(b), k) for a, b, k in t.unicast],
                                      [move(g) for g in t.issuers]))
        else:
            for root in roots:
                mine = [t for t in of_kind if t.root == root]
                total = sum(t.share for t in mine)
                trees += [Tree(t.root, kind, t.share / total, t.unicast, t.issuers) for t in mine]
    return Schedule(name, servers, gpus_per_server, trees,
                    predicted_algbw_gbs=1.0 / data["timePerByte"], cost="ideal")


def load(path):
    with open(path) as handle:
        data = json.load(handle)
    name = path.rsplit("/", 1)[-1].removesuffix(".json")
    if "shareOfRootRate" in data["trees"][0]:
        return fromColgen(name, data)
    return fromExport(name, data)


def portLoadFactors(schedule):
    """Data bytes per payload byte on each port of each GPU; returns (per GPU, maximum)."""
    n = schedule.gpus_per_server
    load = {(gpu, port): 0.0 for gpu in schedule.gpus() for port in PORTS}
    for tree in schedule.trees:
        # Root slice is 1/N of the payload; this tree carries `share` of it.
        weight = tree.share / schedule.gpu_count
        broadcast = tree.kind == "broadcast"
        for tail, head, kind in tree.unicast:
            sender, receiver = (tail, head) if broadcast else (head, tail)
            prefix = "nvl" if kind == "nvlink" else "nic"
            load[(sender, prefix + "_out")] += weight
            load[(receiver, prefix + "_in")] += weight
        for issuer in tree.issuers:
            team = [(issuer[0], i) for i in range(n)]     # whole server, issuer included
            if broadcast:   # multimem.st: issuer sends once; every member receives once
                load[(issuer, "nvl_out")] += weight
                for member in team:
                    load[(member, "nvl_in")] += weight
            else:           # multimem.ld_reduce: every member is read once; issuer receives once
                load[(issuer, "nvl_in")] += weight
                for member in team:
                    load[(member, "nvl_out")] += weight
    maximum = {port: max(load[(gpu, port)] for gpu in schedule.gpus()) for port in PORTS}
    return load, maximum


def checkTrees(schedule):
    """Every tree must reach every GPU exactly once from its root."""
    n = schedule.gpus_per_server
    problems = []
    for tree in schedule.trees:
        reached = {tree.root}
        children = {}
        for tail, head, _ in tree.unicast:
            children.setdefault(tail, []).append(head)
        for issuer in tree.issuers:
            children.setdefault(issuer, []).extend((issuer[0], i) for i in range(n) if i != issuer[1])
        frontier = [tree.root]
        while frontier:
            gpu = frontier.pop()
            for child in children.get(gpu, []):
                if child not in reached:
                    reached.add(child)
                    frontier.append(child)
        if len(reached) != schedule.gpu_count:
            problems.append(f"root {tree.root} {tree.kind}: reaches {len(reached)} of {schedule.gpu_count}")
    return problems


def describe(path):
    schedule = load(path)
    _, maximum = portLoadFactors(schedule)
    algbw = schedule.predicted_algbw_gbs
    return {
        "schedule": schedule.name,
        "servers": schedule.servers,
        "gpusPerServer": schedule.gpus_per_server,
        "cost": schedule.cost,
        "treeCount": len(schedule.trees),
        "predictedAlgbwGBs": algbw,
        "portLoadFactorData": maximum,
        "requiredPortRateDataGBs": {p: algbw * v for p, v in maximum.items()},
        "treeProblems": checkTrees(schedule),
    }


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        print(json.dumps(describe(argument)))
