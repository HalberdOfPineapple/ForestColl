"""Draw the trees stored by column generation (results/2026-12-09/trees_*.json) as SVG, one figure per tree.

Every figure is drawn from the JSON alone with one layout rule: servers side by side, each with its NVSwitch above
a row of GPUs, and the scale-out network as a band below in which every NIC transfer gets its own lane.

Stored format. A tree is stored as an out-tree from its root. For a broadcast tree that is the direction of the
data. A reduction tree is stored reversed (as column generation packs it), so its arrows are drawn the other way:
a stored arc (a, b) means b sends its partial sum to a, and a stored multicast of issuer g means g issues a
load-reduce that reads the GPUs reached through it.

Usage: draw_trees.py            writes results/2026-12-09/figures/trees/*.svg and trees_index.json
"""
import ast
import re
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "2026-12-09")
OUT = os.path.join(RESULTS, "figures", "trees")

FIXED = dict(ink="#17212b", muted="#5a6876", line="#d5dce3", panel="#ffffff", multimem="#1f6fd1", nic="#e9722e", nvlink="#12a383")
THEMED = dict(ink="var(--ink)", muted="var(--muted)", line="var(--line)", panel="var(--panel)", multimem="var(--opt)", nic="var(--hier)", nvlink="var(--alt)")

# (file below results/2026-12-09, system, schedule, experiments of the presentation that show it)
OPT, FCO, HIER, FCT, FCP, GREEDY = ("Multimem-aware optimum", "ForestColl's optimum (no multimem)", "Hierarchical schedule",
                                    "ForestColl's own trees, one per root", "ForestColl's own trees, pruned (as H100 behaves)", "Greedy construction")
REGISTRY = [("schedules/forestcollopt_k1_n8_b50", "1 H100 server", FCO, [1, 2]), ("schedules/optimum_k1_n8_b50", "1 H100 server", OPT, [1, 2, 5, 7]),
            ("schedules/forestcoll_k1tree_k1_n8_b50", "1 H100 server", FCT, [5]), ("schedules/forestcoll_pruned_k1_n8_b50", "1 H100 server", FCP, [5])]
for _b in (25, 50, 100):
    _system = f"2 H100 servers, NIC b = {_b} GB/s"
    REGISTRY += [(f"schedules/forestcollopt_k2_n8_b{_b}", _system, FCO, [3]), (f"schedules/hierarchical_k2_n8_b{_b}", _system, HIER, [3]),
                 (f"schedules/optimum_k2_n8_b{_b}", _system, OPT, [3, 5, 6, 7] if _b != 25 else [3, 7])]
    if _b != 25:
        REGISTRY += [(f"schedules/forestcoll_k1tree_k2_n8_b{_b}", _system, FCT, [5]), (f"schedules/forestcoll_pruned_k2_n8_b{_b}", _system, FCP, [5])]
REGISTRY += [("schedules/greedy_k2_n8_b100", "2 H100 servers, NIC b = 100 GB/s", GREEDY, [6])]
for _b in (100,):
    _system = f"4 H100 servers, NIC b = {_b} GB/s"
    REGISTRY += [(f"schedules/forestcollopt_k4_n8_b{_b}", _system, FCO, [3]), (f"schedules/hierarchical_k4_n8_b{_b}", _system, HIER, [3]),
                 (f"schedules/optimum_k4_n8_b{_b}", _system, OPT, [3, 7])]
for _b, _rate in ((46, "400 Gb/s"), (92, "800 Gb/s")):
    _system = f"2 H100 servers, measured costs, NIC {_rate} (b = {_b} GB/s)"
    REGISTRY += [(f"schedules/forestcollopt_measured_k2_n8_b{_b}", _system, FCO, [4]), (f"schedules/optimum_measured_k2_n8_b{_b}", _system, OPT, [4, 7])]
REGISTRY += [("trees_ideal_k2_n16_b100", "2 domains of 16 GPUs, NIC b = 100 GB/s", OPT, [7]),
             ("trees_ideal_8plus7_b50", "One 8-GPU and one 7-GPU H100 server, NIC b = 50 GB/s", OPT, [7, 10]),
             ("schedules/optimum_nicless", "H100 server with two GPUs without NIC + full H100 server, NIC b = 50 GB/s", OPT, [7, 10])]


def node(value):
    return tuple(ast.literal_eval(value)) if isinstance(value, str) else tuple(value)


def loadSystem(path, title=""):
    """Return a system in one common form: domain sizes, rate, and a list of trees.
    A tree: root, kind, share, unicast [(tail, head, "nvlink" | "nic")], multicasts [{issuer, heads}]."""
    data = json.load(open(path))
    name = os.path.basename(path)[:-5]
    trees = []

    def arcKind(a, b, given=None):
        return given or ("nvlink" if a[0] == b[0] else "nic")

    if "gpus" in data:  # general format: trees with explicit roots and weights
        sizes = {}
        for domain, index in data["gpus"]:
            sizes[domain] = max(sizes.get(domain, 0), index + 1)
        domainSizes = [sizes[d] for d in sorted(sizes)]
        totals = {}
        for tree in data["trees"]:
            key = (tuple(tree["root"]), tree["kind"])
            totals[key] = totals.get(key, 0.0) + tree["bytesPerSecond"]
        for tree in data["trees"]:
            root = tuple(tree["root"])
            unicast = [(node(arc[0]), node(arc[1]), arcKind(arc[0], arc[1], arc[2] if len(arc) > 2 else None)) for arc in tree["tree"]["unicast"]]
            trees.append({"root": root, "kind": tree["kind"], "share": tree["bytesPerSecond"] / totals[(root, tree["kind"])], "unicast": unicast,
                          "multicasts": [{"issuer": node(h["issuer"]), "heads": [node(x) for x in h["headsReached"]]} for h in tree["tree"]["hyperarcs"]]})
    else:  # colgen.py: trees of root (0, 0) only; the other roots use the same trees shifted
        domainSizes = [data["n"]] * data["k"]
        for tree in data["trees"]:
            unicast = [(node(a), node(b), arcKind(node(a), node(b))) for a, b in tree["tree"]["unicast"]]
            issuers = [node(h) for h in tree["tree"]["hyperarcs"]]
            entered = {b for _, b, _ in unicast} | {(0, 0)}
            multicasts = []
            for issuer in issuers:  # the GPUs of its domain that no plain transfer enters are reached through the multicast
                heads = [(issuer[0], i) for i in range(domainSizes[issuer[0]]) if (issuer[0], i) not in entered and (issuer[0], i) != issuer]
                entered |= set(heads)
                multicasts.append({"issuer": issuer, "heads": heads})
            trees.append({"root": (0, 0), "kind": tree["kind"], "share": tree["shareOfRootRate"], "unicast": unicast, "multicasts": multicasts})
    ratio = data.get("colgenOverBound")
    return {"name": name, "title": title or name, "domainSizes": domainSizes, "algBandwidth": 1.0 / data["timePerByte"], "overBound": ratio,
            "overMultimemOptimum": data.get("overMultimemOptimum"), "sequentialAlgBandwidth": 1.0 / data["sequentialTimePerByte"] if "sequentialTimePerByte" in data else None,
            "fileNote": data.get("note", ""), "shifted": "gpus" not in data or data.get("shifted", False), "trees": trees}


def checkTree(system, tree):
    """Every GPU except the root is entered exactly once, and all are reachable from the root."""
    gpus = [(d, i) for d, size in enumerate(system["domainSizes"]) for i in range(size)]
    children = {}
    enteredCount = {}
    for a, b, _ in tree["unicast"]:
        children.setdefault(a, []).append(b)
        enteredCount[b] = enteredCount.get(b, 0) + 1
    for multicast in tree["multicasts"]:
        for head in multicast["heads"]:
            children.setdefault(multicast["issuer"], []).append(head)
            enteredCount[head] = enteredCount.get(head, 0) + 1
    seen, stack = {tree["root"]}, [tree["root"]]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen == set(gpus) and all(enteredCount.get(g, 0) == 1 for g in gpus if g != tree["root"])


def portUses(system, tree):
    """Port uses per unit of data under idealized costs and H100 rules, counted from the drawn structure."""
    uses = {"NVLink out": 0, "NVLink in": 0, "NIC out": 0, "NIC in": 0}
    for a, b, arcKind in tree["unicast"]:
        kind = "NVLink" if arcKind == "nvlink" else "NIC"
        uses[kind + " out"] += 1
        uses[kind + " in"] += 1
    for multicast in tree["multicasts"]:
        members = system["domainSizes"][multicast["issuer"][0]]
        one, many = ("NVLink out", "NVLink in") if tree["kind"] == "broadcast" else ("NVLink in", "NVLink out")
        uses[one] += 1
        uses[many] += members
    return uses


def arrowHead(x, y, dx, dy, color, size=5.5):
    length = (dx * dx + dy * dy) ** 0.5 or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    points = [(x, y), (x - ux * size * 1.6 + px * size * 0.6, y - uy * size * 1.6 + py * size * 0.6),
              (x - ux * size * 1.6 - px * size * 0.6, y - uy * size * 1.6 - py * size * 0.6)]
    return f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in points)}" fill="{color}"/>'


def segment(x1, y1, x2, y2, color, width=1.8, dash=False, head=True, opacity=1.0):
    extra = ' stroke-dasharray="4 3"' if dash else ""
    out = f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" opacity="{opacity}"{extra}/>'
    if head:
        out += arrowHead(x2, y2, x2 - x1, y2 - y1, color).replace("/>", f' opacity="{opacity}"/>')
    return out


def treeSvg(system, tree, index, count, themed=False):
    c = THEMED if themed else FIXED
    sizes = system["domainSizes"]
    k = len(sizes)
    width, margin, gap = 980, 20, 18
    boxWidth = (width - 2 * margin - gap * (k - 1)) / k
    largest = max(sizes)
    spacing = min(52, (boxWidth - 24) / largest)
    radius = max(7, min(12, spacing * 0.36))
    switchY, gpuY = 86, 172
    broadcast = tree["kind"] == "broadcast"
    nicArcs = [(a, b) for a, b, arcKind in tree["unicast"] if arcKind == "nic"]
    localArcs = [(a, b) for a, b, arcKind in tree["unicast"] if arcKind == "nvlink"]
    lane = 6 if len(nicArcs) <= 16 else 4
    arcLift = max([14 + min(30, abs(a[1] - b[1]) * 5) for a, b in localArcs] or [0])
    bandTop = gpuY + radius + 26
    bandHeight = max(26, len(nicArcs) * lane + 14)
    height = bandTop + bandHeight + 52

    def position(gpu):
        domain, i = gpu
        left = margin + domain * (boxWidth + gap)
        start = left + (boxWidth - spacing * (sizes[domain] - 1)) / 2
        return start + i * spacing

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:.0f}" width="{width}" height="{height:.0f}" role="img" '
             f'aria-label="{tree["kind"]} tree {index} of {count} for root server {chr(65 + tree["root"][0])} GPU {tree["root"][1]}" font-family="IBM Plex Sans, system-ui, sans-serif">']
    if not themed:
        parts.append(f'<rect width="{width}" height="{height:.0f}" fill="{c["panel"]}"/>')
    uses = portUses(system, tree)
    usesText = " · ".join(f"{name} {value}" for name, value in uses.items() if value)
    kindName = "Broadcast" if broadcast else "Reduction"
    parts.append(f'<text x="{margin}" y="20" font-size="13.5" font-weight="600" fill="{c["ink"]}">{kindName} tree {index} of {count} for root: server {chr(65 + tree["root"][0])}, GPU {tree["root"][1]}'
                 f' — carries {tree["share"] * 100:.1f}% of the root\'s data</text>')
    parts.append(f'<text x="{margin}" y="38" font-size="11.5" fill="{c["muted"]}">Port uses per byte: {usesText}</text>')
    # servers
    for domain, size in enumerate(sizes):
        left = margin + domain * (boxWidth + gap)
        parts.append(f'<rect x="{left:.1f}" y="52" width="{boxWidth:.1f}" height="{gpuY + radius + 12 - 52:.1f}" rx="8" fill="none" stroke="{c["line"]}" stroke-width="1.2"/>')
        parts.append(f'<text x="{left + 8:.1f}" y="66" font-size="10.5" fill="{c["muted"]}">server {chr(65 + domain)}</text>')
        usesSwitch = any(m["issuer"][0] == domain for m in tree["multicasts"]) or any(a[0] == domain for a, _ in localArcs)
        first, last = position((domain, 0)), position((domain, size - 1))
        parts.append(f'<rect x="{first - radius - 4:.1f}" y="{switchY - 10}" width="{last - first + 2 * radius + 8:.1f}" height="20" rx="5" fill="none" stroke="{c["ink"] if usesSwitch else c["line"]}" stroke-width="1.2"/>')
        parts.append(f'<text x="{(first + last) / 2:.1f}" y="{switchY + 4}" text-anchor="middle" font-size="10.5" fill="{c["ink"] if usesSwitch else c["muted"]}">NVSwitch</text>')
    # multicast or load-reduce
    for multicast in tree["multicasts"]:
        issuer = multicast["issuer"]
        heads = set(multicast["heads"])
        x = position(issuer)
        top, bottom = switchY + 10, gpuY - radius
        if broadcast:
            parts.append(segment(x - 3, bottom, x - 3, top + 1, c["multimem"], width=2.6))
            for i in range(sizes[issuer[0]]):
                gpu = (issuer[0], i)
                gx = position(gpu) + (3 if gpu == issuer else 0)
                used = gpu in heads
                parts.append(segment(gx, top, gx, bottom - 1, c["multimem"], width=1.7 if used else 1.1, dash=not used, opacity=1.0 if used else 0.55))
        else:
            parts.append(segment(x - 3, top, x - 3, bottom - 1, c["multimem"], width=2.6))
            for i in range(sizes[issuer[0]]):
                gpu = (issuer[0], i)
                gx = position(gpu) + (3 if gpu == issuer else 0)
                used = gpu in heads
                parts.append(segment(gx, bottom, gx, top + 1, c["multimem"], width=1.7 if used else 1.1, dash=not used, opacity=1.0 if used else 0.55))
    # plain NVLink transfers inside a server: arcs above the GPU row
    for a, b in localArcs:
        source, target = (a, b) if broadcast else (b, a)
        x1, x2 = position(source), position(target)
        lift = 14 + min(26, abs(x2 - x1) * 0.12)
        y = gpuY - radius - 1
        parts.append(f'<path d="M{x1:.1f} {y:.1f} Q{(x1 + x2) / 2:.1f} {y - 2 * lift:.1f} {x2:.1f} {y:.1f}" fill="none" stroke="{c["nvlink"]}" stroke-width="1.8"/>')
        parts.append(arrowHead(x2, y, (x2 - x1) * 0.5, lift, c["nvlink"]))
    # NIC transfers: one lane each in the network band
    parts.append(f'<rect x="{margin}" y="{bandTop:.1f}" width="{width - 2 * margin}" height="{bandHeight:.1f}" rx="10" fill="none" stroke="{c["ink"] if nicArcs else c["line"]}" stroke-width="1.2"/>')
    parts.append(f'<text x="{width - margin - 4}" y="{bandTop + bandHeight + 14:.1f}" text-anchor="end" font-size="10.5" fill="{c["muted"]}">scale-out network (one lane per NIC transfer)</text>')
    ordered = sorted(nicArcs, key=lambda arc: (min(position(arc[0]), position(arc[1])), max(position(arc[0]), position(arc[1]))))
    for laneIndex, (a, b) in enumerate(ordered):
        source, target = (a, b) if broadcast else (b, a)
        x1, x2 = position(source) - 3, position(target) + 3
        y = bandTop + 9 + laneIndex * lane
        parts.append(f'<path d="M{x1:.1f} {gpuY + radius:.1f} V{y:.1f} H{x2:.1f} V{gpuY + radius + 6:.1f}" fill="none" stroke="{c["nic"]}" stroke-width="1.5"/>')
        parts.append(arrowHead(x2, gpuY + radius + 1, 0, -1, c["nic"]))
    # GPUs
    for domain, size in enumerate(sizes):
        for i in range(size):
            gpu = (domain, i)
            x = position(gpu)
            isRoot = gpu == tree["root"]
            issues = any(m["issuer"] == gpu for m in tree["multicasts"])
            fill = c["ink"] if isRoot else (c["multimem"] if issues else c["panel"])
            parts.append(f'<circle cx="{x:.1f}" cy="{gpuY}" r="{radius:.1f}" fill="{fill}" stroke="{c["ink"]}" stroke-width="1.2"/>')
            if radius >= 9:
                parts.append(f'<text x="{x:.1f}" y="{gpuY + 3.5}" text-anchor="middle" font-size="9.5" fill="{c["panel"] if (isRoot or issues) else c["ink"]}">{i}</text>')
    # legend
    y = height - 12
    operation = "multicast store (dashed: delivered but not needed by this tree)" if broadcast else "load-reduce (dashed: read but not needed by this tree)"
    items = [(c["ink"], "root", "dot")]
    if tree["multicasts"]:
        items += [(c["multimem"], "GPU that issues a " + ("multicast store" if broadcast else "load-reduce") + " (if not the root)", "dot"), (c["multimem"], operation, "line")]
    if nicArcs:
        items.append((c["nic"], "NIC transfer", "line"))
    if localArcs:
        items.append((c["nvlink"], "plain NVLink transfer", "line"))
    x = margin
    for color, text, shape in items:
        if shape == "dot":
            parts.append(f'<circle cx="{x + 5}" cy="{y - 4}" r="5" fill="{color}"/>')
        else:
            parts.append(f'<rect x="{x}" y="{y - 6}" width="14" height="3.5" fill="{color}"/>')
        parts.append(f'<text x="{x + 19}" y="{y}" font-size="10.5" fill="{c["muted"]}">{text}</text>')
        x += 30 + len(text) * 5.4
    parts.append("</svg>")
    # text colours as inline styles, so that a host page's own rule for svg text does not override them
    return re.sub(r'(<text[^>]*?) fill="([^"]+)"', r'\1 style="fill:\2"', "".join(parts))


def compact(tree):
    return {"r": list(tree["root"]), "k": "b" if tree["kind"] == "broadcast" else "r", "s": round(tree["share"], 4),
            "u": [[list(a), list(b), 1 if kind == "nic" else 0] for a, b, kind in tree["unicast"]],
            "m": [{"i": list(m["issuer"]), "h": [list(h) for h in m["heads"]]} for m in tree["multicasts"]]}


def main():
    os.makedirs(OUT, exist_ok=True)
    index = []
    for relative, systemName, schedule, experiments in REGISTRY:
        path = os.path.join(RESULTS, relative + ".json")
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            print("missing", relative)
            continue
        system = loadSystem(path, systemName + " — " + schedule)
        name = system["name"]
        roots = sorted({tree["root"] for tree in system["trees"]})
        entry = {"name": name, "system": systemName, "schedule": schedule, "experiments": experiments, "algBandwidthGBs": round(system["algBandwidth"], 1),
                 "overBound": system["overBound"], "overMultimemOptimum": system["overMultimemOptimum"],
                 "sequentialAlgBandwidthGBs": round(system["sequentialAlgBandwidth"], 1) if system["sequentialAlgBandwidth"] else None,
                 "fileNote": system["fileNote"], "shifted": system["shifted"], "domainSizes": system["domainSizes"], "roots": len(roots), "trees": [], "files": []}
        allValid = True
        for root in roots:
            for kind in ("broadcast", "reduction"):
                group = sorted((t for t in system["trees"] if t["root"] == root and t["kind"] == kind), key=lambda t: -t["share"])
                for position, tree in enumerate(group, 1):
                    allValid &= checkTree(system, tree)
                    fileName = f"{name}__root{root[0]}_{root[1]}__{kind}_{position}.svg"
                    open(os.path.join(OUT, fileName), "w").write(treeSvg(system, tree, position, len(group)))
                    entry["trees"].append(compact(tree))
                    entry["files"].append(fileName)
        entry["allValid"] = bool(allValid)
        index.append(entry)
        print(f"{name}: {system['algBandwidth']:.1f} GB/s, {len(entry['trees'])} trees for {len(roots)} root(s), all valid: {allValid}")
    json.dump(index, open(os.path.join(RESULTS, "trees_index.json"), "w"))


if __name__ == "__main__":
    main()
