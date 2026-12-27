"""Figures for the E1 report. Reads results/2026-12-04/*.jsonl, writes results/2026-12-04/figures/*.png.

Colors: first slots of the reference categorical palette (blue, orange, aqua),
assigned in fixed order to the number of domains k = 2, 4, 8. Lines are also
direct-labeled, so identity does not rely on color.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, "results", "2026-12-04", "figures")
SERIES_COLORS = {2: "#257de0", 4: "#f47230", 8: "#00b894"}
TEXT = "#2b2b2b"
GRID = "#d9d9d9"


def load(name):
    return [json.loads(line) for line in open(os.path.join(HERE, "results", "2026-12-04", name))]


def styleAxis(axis):
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    axis.grid(False, axis="x")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["left"].set_color(GRID)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT, labelsize=8)


def regimeFigure():
    rows = load("regime.jsonl")
    sizes = [4, 8, 16, 32]
    figure, axes = plt.subplots(2, len(sizes), figsize=(13, 6), sharex=True, sharey="row")
    for column, n in enumerate(sizes):
        for row, (key, title) in enumerate((("gainOverForestcoll", "over ForestColl"),
                                            ("gainOverHierarchical", "over the hierarchical schedule"))):
            axis = axes[row][column]
            for k in (2, 4, 8):
                points = sorted((r["rho"], r[key]) for r in rows if r["n"] == n and r["k"] == k)
                if not points:
                    continue
                xs, ys = zip(*points)
                axis.plot(xs, ys, color=SERIES_COLORS[k], linewidth=2, marker="o", markersize=4, label=f"{k} domains")
                axis.annotate(f"{k} domains", (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, 0), fontsize=7, color=TEXT,
                              va="center")
            axis.set_xscale("log", base=2)
            axis.set_xticks([0.25, 0.5, 1, 2, 4, 8])
            axis.set_xticklabels(["1/4", "1/2", "1", "2", "4", "8"])
            axis.set_ylim(0, 2.0 if row == 0 else 2.6)
            if n == 8:
                axis.axvline(0.84, color=TEXT, linewidth=0.8, linestyle="--")
                axis.annotate("H100 server,\n400 Gb/s NIC", (0.84, 0.25), textcoords="offset points", xytext=(-4, 0), ha="right", fontsize=7, color=TEXT)
            if n == 32:
                axis.axvspan(4, 8, color="#257de0", alpha=0.08)
                axis.annotate("where NVL72-sized\ndomains sit (n = 72)", (5.6, 0.25), ha="center", fontsize=7, color=TEXT)
            axis.axhline(1.0, color=TEXT, linewidth=0.8)
            styleAxis(axis)
            if row == 0:
                axis.set_title(f"n = {n} GPUs per domain", fontsize=9, color=TEXT)
            if column == 0:
                axis.set_ylabel(f"Predicted AllReduce speed of the\nmultimem-aware optimum / speed\n{title}", fontsize=8, color=TEXT)
            if row == 1:
                axis.set_xlabel("ratio = n x NIC bandwidth / NVLink bandwidth", fontsize=8, color=TEXT)
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    figure.suptitle("Predicted speedup of the multimem-aware optimum (multimem as H100 behaves, idealized links) by hardware ratio",
                    fontsize=10, color=TEXT)
    figure.tight_layout()
    path = os.path.join(FIGURES, "regime_map.png")
    figure.savefig(path, dpi=150)
    print("wrote", path)


def measuredFigure():
    rows = [json.loads(line) for line in open(os.path.join(HERE, "results", "2026-12-09", "measured_cost.jsonl"))]
    rows = [r for r in rows if r.get("part") == "several_servers"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    arms = [("algbwForestcoll", "ForestColl", "#9c9c9c"), ("algbwHierarchical", "Hierarchical schedule", "#f47230"),
            ("algbwLp", "Multimem-aware optimum", "#257de0")]
    for column, k in enumerate((2, 4, 8)):
        axis = axes[column]
        subset = sorted((r for r in rows if r["k"] == k), key=lambda r: r["nicLine"])
        positions = range(len(subset))
        width = 0.26
        for armIndex, (key, label, color) in enumerate(arms):
            values = [r[key] for r in subset]
            bars = axis.bar([p + (armIndex - 1) * width for p in positions], values, width=width - 0.02, color=color, label=label)
            for bar, value in zip(bars, values):
                axis.annotate(f"{value:.0f}", (bar.get_x() + bar.get_width() / 2, value), textcoords="offset points",
                              xytext=(0, 2), ha="center", fontsize=6, color=TEXT)
        axis.set_xticks(list(positions))
        axis.set_xticklabels([f"{r['nicLine']*8/1000:.1f} Tb/s" if r['nicLine'] >= 125 else f"{r['nicLine']*8:.0f} Gb/s" for r in subset])
        axis.set_title(f"{k} H100 servers", fontsize=9, color=TEXT)
        axis.set_xlabel("NIC line rate per GPU", fontsize=8, color=TEXT)
        axis.set_ylim(0, 400)
        styleAxis(axis)
    axes[0].set_ylabel("Predicted AllReduce algBW (GB/s)", fontsize=8, color=TEXT)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    figure.suptitle("Predicted AllReduce speed with measured costs (packet cost model, NVLink 420 GB/s raw, NIC at 92% of line rate)",
                    fontsize=10, color=TEXT)
    figure.tight_layout()
    path = os.path.join(HERE, "results", "2026-12-09", "figures", "measured_cost.png")
    figure.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    regimeFigure()
    measuredFigure()


# ---------------------------------------------------------------- figures added for the report format

DATE_DIR = os.path.join(HERE, "results", "2026-12-04")
ARM_COLORS = {"forestcoll": "#9c9c9c", "hierarchical": "#f47230", "optimum": "#257de0", "pruned_seq": "#ee7fac", "pruned_ovl": "#00b894",
              "greedy": "#f2a600", "colgen": "#257de0"}


def checksFigure():
    """Speeds in GB/s with the real NVLink speed. The stored results are times per byte with B = 1; speed = B / that value."""
    nvlink = 478.0
    rows = [json.loads(line) for line in open(os.path.join(DATE_DIR, "checks.jsonl"))]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8))
    caseColors = {"none": "#9c9c9c", "h100": "#257de0", "self_excluding": "#00b894"}
    names = {"none": "only plain transfers allowed (ForestColl's model)", "h100": "multimem also allowed, as H100 behaves: best of both",
             "self_excluding": "multimem also allowed, hypothetical switch that skips the sender"}
    sizes = [2, 3, 4, 8]
    for index, case in enumerate(("none", "h100", "self_excluding")):
        values = [nvlink / next(r["timePerByte"] for r in rows if r["part"] == "closed_form" and r["collective"] == "allreduce" and r["n"] == n and r["semantics"] == case) for n in sizes]
        expected = [nvlink / next(r["expected"] for r in rows if r["part"] == "closed_form" and r["collective"] == "allreduce" and r["n"] == n and r["semantics"] == case) for n in sizes]
        positions = [p + (index - 1) * 0.26 for p in range(len(sizes))]
        left.bar(positions, values, width=0.24, color=caseColors[case], label=f"program: {names[case]}")
        left.scatter(positions, expected, marker="_", s=200, color=TEXT, zorder=3, label="expected from the byte count" if index == 0 else None)
    left.set_xticks(range(len(sizes)))
    left.set_xticklabels([f"{n} GPUs" for n in sizes])
    left.set_ylim(0, 720)
    left.set_ylabel("Best AllReduce speed (GB/s), NVLink 478 GB/s per port", fontsize=8, color=TEXT)
    left.set_title("One server: the program against speeds known from byte counts", fontsize=9, color=TEXT)
    left.legend(fontsize=6, frameon=False, loc="upper left")
    styleAxis(left)
    teamRows = [r for r in rows if r["part"] == "all_team_sizes"]
    ns = [r["n"] for r in teamRows]
    right.bar([p - 0.15 for p in range(len(ns))], [nvlink / r["timePerByte"] for r in teamRows], width=0.3, color="#257de0", label="program, every team size and plain transfers allowed")
    right.bar([p + 0.15 for p in range(len(ns))], [nvlink / r["twoShot"] for r in teamRows], width=0.3, color="#9c9c9c", label="two-shot, from its byte count: B / (1 + 1/n)")
    right.set_xticks(range(len(ns)))
    right.set_xticklabels([f"{n} GPUs" for n in ns])
    right.set_ylim(0, 620)
    right.set_ylabel("Best AllReduce speed (GB/s)", fontsize=8, color=TEXT)
    right.set_title("One server, multimem as H100 behaves: best schedule with any team size", fontsize=9, color=TEXT)
    right.legend(fontsize=7, frameon=False, loc="upper left")
    styleAxis(right)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "model_checks.png"), dpi=150)
    print("wrote model_checks.png")


def pruneFigure():
    """ForestColl with and without pruning, the hierarchical schedule and the optimum (summarize_pruning.py)."""
    dateDir = os.path.join(HERE, "results", "2026-12-16")
    rows = json.load(open(os.path.join(dateDir, "pruning_summary.json")))
    arms = [("forestColl", "ForestColl", ARM_COLORS["forestcoll"]),
            ("prunedChosenBefore", "ForestColl + pruning, trees per root chosen before pruning", ARM_COLORS["pruned_seq"]),
            ("prunedChosenAfter", "ForestColl + pruning, trees per root chosen after pruning", "#8c5fd3"),
            ("hierarchical", "Hierarchical schedule", ARM_COLORS["hierarchical"]),
            ("optimum", "Multimem-aware optimum", ARM_COLORS["optimum"])]
    figure, axes = plt.subplots(2, 1, figsize=(13, 8.4), sharey=True)
    panels = [("Equal servers", [row for row in rows if len(set(row["servers"])) == 1]),
              ("Unequal servers (no hierarchical schedule defined)", [row for row in rows if len(set(row["servers"])) > 1])]
    width = 0.17
    for axis, (title, subset) in zip(axes, panels):
        for armIndex, (key, label, color) in enumerate(arms):
            points = [(position + (armIndex - 2) * width, row[key]) for position, row in enumerate(subset) if row[key] is not None]
            axis.bar([x for x, _ in points], [y for _, y in points], width=width - 0.015, color=color, label=label if axis is axes[0] else None)
            for x, y in points:
                axis.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6.5, color=TEXT)
        axis.set_xticks(range(len(subset)))
        axis.set_xticklabels([f"{' + '.join(map(str, row['servers']))} GPUs\n{'400' if row['nic'] <= 50 else '800'} Gb/s NICs\n"
                              f"{'measured' if row['cost'] == 'measured' else 'idealized'} costs" for row in subset], fontsize=7)
        axis.set_ylim(0, 550)
        axis.set_ylabel("Predicted AllReduce algBW (GB/s)", fontsize=8, color=TEXT)
        axis.set_title(title, fontsize=9, color=TEXT)
        styleAxis(axis)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left", ncols=3)
    figure.tight_layout()
    os.makedirs(os.path.join(dateDir, "figures"), exist_ok=True)
    figure.savefig(os.path.join(dateDir, "figures", "pruning.png"), dpi=150)
    print("wrote pruning.png")


def constructionFigure():
    greedy = {}
    for line in open(os.path.join(DATE_DIR, "construct.jsonl")):
        record = json.loads(line)
        if record.get("status") == "ok" and record.get("scheduleOverLp"):
            greedy[(record["k"], record.get("n", 8), float(record["b"]))] = record["scheduleOverLp"]
    colgen = {}
    for line in open(os.path.join(DATE_DIR, "colgen.jsonl")):
        record = json.loads(line)
        if record.get("cost") == "ideal" and "colgenOverBound" in record:
            colgen[(record["k"], record["n"], float(record["b"]))] = record["colgenOverBound"]
    hub = json.load(open(os.path.join(DATE_DIR, "construct_hub_4_100.json")))  # 4 servers: the greedy only finishes with one hub node per server
    greedy[(hub["k"], hub["n"], float(hub["b"]))] = hub["scheduleOverLp"]
    keys = sorted(key for key in set(greedy) | set(colgen) if key[2] < 200)
    figure, axis = plt.subplots(figsize=(10, 3.8))
    for index, (source, name) in enumerate(((greedy, "greedy tree packing (with slack)"), (colgen, "column generation"))):
        xs = [p + (index - 0.5) * 0.35 for p in range(len(keys))]
        values = [source.get(key, float("nan")) for key in keys]
        axis.bar(xs, values, width=0.33, color=ARM_COLORS["greedy" if index == 0 else "colgen"], label=name)
        for x, value in zip(xs, values):
            if value == value:
                axis.annotate(f"{value:.3f}", (x, value), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6, color=TEXT)
    axis.set_xticks(range(len(keys)))
    axis.set_xticklabels([f"{k} x {n} GPUs\nb = {b:.0f}" for k, n, b in keys], fontsize=7)
    axis.set_ylim(0, 1.35)
    axis.axhline(1.0, color=TEXT, linewidth=0.8)
    axis.set_ylabel("Constructed schedule time / bound", fontsize=8, color=TEXT)
    axis.set_title("Constructing the optimum: greedy packing and column generation (idealized links, multimem as H100 behaves)", fontsize=9, color=TEXT)
    axis.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "construction.png"), dpi=150)
    print("wrote construction.png")


def closedFormFigure():
    def closed(n, k, B, b, coefficient):
        N = n * k
        if k == 1:
            return coefficient / (n * B)
        nvl = k * coefficient / B
        nic0 = 2 * (k - 1) / b
        if nic0 >= nvl:
            return nic0 / N
        s = (nvl - nic0) / (nvl + (2 * (N - 1) - 2 * (k - 1)) / b)
        return nvl * (1 - s) / N
    points = {"h100": [], "none": []}
    for line in open(os.path.join(DATE_DIR, "regime.jsonl")):
        r = json.loads(line)
        # stored values are times per byte with B = 1; plot speeds as multiples of the NVLink speed B
        points["h100"].append((1.0 / r["lpH100"], 1.0 / closed(r["n"], r["k"], 1.0, r["nic"], r["n"] + 1)))
        points["none"].append((1.0 / r["forestcoll"], 1.0 / closed(r["n"], r["k"], 1.0, r["nic"], 2 * (r["n"] - 1))))
    figure, axis = plt.subplots(figsize=(5, 4.6))
    for key, color, name in (("none", "#9c9c9c", "no multimem, c = 2(n - 1)"), ("h100", "#257de0", "multimem as H100 behaves, c = n + 1")):
        xs, ys = zip(*points[key])
        axis.scatter(xs, ys, s=10, color=color, label=name)
    top = max(max(x for x, _ in points["h100"]), max(y for _, y in points["h100"])) * 1.1
    axis.plot([0, top], [0, top], color=TEXT, linewidth=0.8)
    axis.set_xlim(0, top)
    axis.set_ylim(0, top)
    axis.set_xlabel("Program: predicted AllReduce speed, as a multiple of the NVLink speed B", fontsize=8, color=TEXT)
    axis.set_ylabel("Formula: predicted AllReduce speed, same unit", fontsize=8, color=TEXT)
    axis.set_title("Formula against the program (132 systems each)", fontsize=9, color=TEXT)
    axis.legend(fontsize=7, frameon=False)
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "closed_form.png"), dpi=150)
    print("wrote closed_form.png")


def heteroFigure():
    """Unequal systems: both baselines and the multimem-aware optimum (run_unequal.py)."""
    dateDir = os.path.join(HERE, "results", "2026-12-16")
    rows = [json.loads(line) for line in open(os.path.join(dateDir, "unequal.jsonl"))]
    arms = [("forestColl", "ForestColl", ARM_COLORS["forestcoll"]),
            ("forestCollJointPlanning", "ForestColl + Joint Planning", "#00b894"),
            ("multimem", "Multimem-aware optimum", ARM_COLORS["optimum"])]
    figure, axis = plt.subplots(figsize=(13, 4.6))
    width = 0.27
    for armIndex, (key, label, color) in enumerate(arms):
        positions = [position + (armIndex - 1) * width for position in range(len(rows))]
        axis.bar(positions, [row[key] for row in rows], width=width - 0.02, color=color, label=label)
        for position, row in zip(positions, rows):
            axis.annotate(f"{row[key]:.0f}", (position, row[key]), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6, color=TEXT)
    axis.set_xticks(range(len(rows)))
    axis.set_xticklabels([row["system"].replace(", ", ",\n", 1).replace("H100 server (b = 50) + A100 server (b = 25)", "H100 (b = 50)\n+ A100 (b = 25)").replace(" and b = 100", "\nand b = 100").replace(", two", ",\ntwo") for row in rows], fontsize=7)
    axis.set_ylim(0, 550)
    axis.set_ylabel("Predicted AllReduce algBW (GB/s)", fontsize=8, color=TEXT)
    axis.set_title("Two H100 servers with equal or unequal hardware: prediction with idealized costs (b = NIC bandwidth per GPU in GB/s)", fontsize=9, color=TEXT)
    axis.legend(fontsize=7, frameon=False, loc="upper left", ncols=3)
    styleAxis(axis)
    figure.tight_layout()
    os.makedirs(os.path.join(dateDir, "figures"), exist_ok=True)
    figure.savefig(os.path.join(dateDir, "figures", "hetero.png"), dpi=150)
    print("wrote hetero.png")


def exactnessFigure():
    import re
    counts = []
    texts = {name: open(os.path.join(DATE_DIR, name)).read() for name in ("gap_scan.txt", "gap_scan_domains.txt")}
    match = re.search(r"random multicast hyperarcs: (\d+)/(\d+)", texts["gap_scan.txt"])
    counts.append(("arbitrary multicasts, 4-5 nodes", int(match[1]), int(match[2])))
    match = re.search(r"domain-team instances: (\d+)/(\d+)", texts["gap_scan_domains.txt"])
    counts.append(("domain-wide teams, 6 nodes", int(match[1]), int(match[2])))
    large = json.load(open(os.path.join(DATE_DIR, "gap_scan_large.json")))
    counts.append(("arbitrary multicasts, 7 nodes", large["arbitraryGaps"], large["arbitraryInstances"]))
    counts.append(("domain-wide teams, 7 nodes", large["domainGaps"], large["domainInstances"]))
    for row in json.load(open(os.path.join(DATE_DIR, "gap_scan_cg.json"))):
        label = row["shape"].replace(" (4 + 4)", "").replace(" (3 + 3 + 3)", "") + ", cut value >= 2"
        counts.append((label, row["gaps"], row["instances"]))
    colors = ["#257de0" if "domain" in name else "#f47230" for name, _, _ in counts]
    figure, axis = plt.subplots(figsize=(11, 3.8))
    axis.bar(range(len(counts)), [100 * gaps / total for _, gaps, total in counts], color=colors)
    for index, (_, gaps, total) in enumerate(counts):
        axis.annotate(f"{gaps} of {total}", (index, 100 * gaps / total), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=TEXT)
    axis.set_xticks(range(len(counts)))
    axis.set_xticklabels([name.replace(", ", "\n") for name, _, _ in counts], fontsize=7)
    axis.set_ylim(0, 2.5)
    axis.set_ylabel("Instances with cut value > fractional packing (%)", fontsize=8, color=TEXT)
    axis.set_title("When are the max-flow conditions exact for multicast hyperarcs?", fontsize=9, color=TEXT)
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "exactness.png"), dpi=150)
    print("wrote exactness.png")


if __name__ == "__main__":
    for function in (checksFigure, pruneFigure, constructionFigure, closedFormFigure, heteroFigure, exactnessFigure):
        try:
            function()
        except FileNotFoundError as error:
            print("skipped", function.__name__, error)


def sensitivityFigure():
    rows = [json.loads(line) for line in open(os.path.join(HERE, "results", "2026-12-09", "sensitivity.jsonl"))]
    colors = {50.0: "#7fb2ee", 100.0: "#144f9c"}
    names = {50.0: "400 Gb/s", 100.0: "800 Gb/s"}
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    sweeps = (("nic_efficiency", "efficiency", "Share of its line rate the NIC delivers (assumed 0.92 elsewhere)"),
              ("multimem_penalty", "penalty", "Factor on every multimem wire cost (1.0 = as measured on one server)"))
    for column, (sweep, key, label) in enumerate(sweeps):
        for row, servers in enumerate((2, 4)):
            axis = axes[row][column]
            for line in (50.0, 100.0):
                points = sorted((r[key], r["gainOverForestcoll"]) for r in rows if r["sweep"] == sweep and r["k"] == servers and r["nicLineGBs"] == line)
                axis.plot([p[0] for p in points], [p[1] for p in points], color=colors[line], linewidth=2, marker="o", markersize=4, label=f"NIC {names[line]} per GPU")
            axis.axhline(1.0, color=TEXT, linewidth=0.8)
            axis.set_ylim(0, 1.5)
            axis.set_title(f"{servers} H100 servers", fontsize=9, color=TEXT)
            axis.set_xlabel(label, fontsize=8, color=TEXT)
            styleAxis(axis)
            if column == 0:
                axis.set_ylabel("Predicted speed: multimem-aware optimum /\nForestColl", fontsize=8, color=TEXT)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower right")
    figure.suptitle("How the predicted gain over ForestColl depends on two inputs that were not validated (measured costs)", fontsize=10, color=TEXT)
    figure.tight_layout()
    figure.savefig(os.path.join(HERE, "results", "2026-12-09", "figures", "sensitivity.png"), dpi=150)
    print("wrote sensitivity.png")


def joint_pruning():
    """E1.11, also callable alone with python -c 'import make_figures as f; f.joint_pruning()'."""
    folder = os.path.join(HERE, "results", "2026-12-24")
    with open(os.path.join(folder, "joint_pruning.jsonl")) as source:
        rows = list(map(json.loads, source))
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for axis, speed in zip(axes, [400, 800]):
        group = [r for r in rows if r["nicGbps"] == speed]
        series = [
            ("Fixed shares", "#4166af", [r["variants"]["solver"]["fixed"]["algBW"] for r in group]),
            ("Refit, solver trees", "#007867", [r["variants"]["solver"]["refit"]["algBW"] for r in group]),
            ("Refit, symmetric trees", "#8756aa", [r["variants"]["symmetric"]["refit"]["algBW"] for r in group]),
            ("Integrated", "#bc4a20", [r["integrated"] for r in group]),
        ]
        for j, (label, color, values) in enumerate(series):
            axis.bar([i + (j - 1.5) * .2 for i in range(len(group))], values, .18, color=color, label=label)
        axis.set_xticks(range(len(group)), [str(r["servers"]) for r in group])
        axis.set_xlabel("Servers (8 H100 GPUs each)")
        axis.set_title(f"{speed} Gb/s per GPU" + (" · hypothetical" if speed == 800 else ""))
        axis.set_ylim(0, 350)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce3e1")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted AllReduce throughput (GB/s)")
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    figure.tight_layout(rect=(0, 0, 1, .90))
    os.makedirs(os.path.join(folder, "figures"), exist_ok=True)
    figure.savefig(os.path.join(folder, "figures", "joint_pruning.png"), dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    joint_pruning()


def refit_certificates():
    """E1.12. Run separately with python -c 'import make_figures as f; f.refit_certificates()'."""
    from fractions import Fraction
    folder = os.path.join(HERE, "results", "2026-12-27")
    with open(os.path.join(folder, "refit_certificates.jsonl")) as source:
        rows = sorted(map(json.loads, source), key=lambda r: (r["nicGbps"], r["servers"]))
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    colors = ["#006c5e", "#4166af", "#ba4e1a"]
    for axis, phase in zip(axes, ["B", "R"]):
        edges = [0.] * len(rows)
        for key, color, label in zip(["switch", "plain", "nic"], colors,
                                     ["Switch operations", "Local point-to-point", "NIC only"]):
            values = [100*float(Fraction(r["full"]["shares"][phase+"_"+key])) for r in rows]
            axis.barh(range(len(rows)), values, left=edges, height=.58, color=color, label=label)
            edges = [x+y for x, y in zip(edges, values)]
        axis.set_title("Broadcast" if phase == "B" else "Reduction")
        axis.set_xlabel("Share of the block (%)")
        axis.set_xlim(0, 100)
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [
        f"{r['servers']} servers · {r['nicGbps']} Gb/s" + (" *" if r["nicGbps"] == 800 else "") for r in rows])
    axes[0].invert_yaxis()
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    figure.text(.5, .025, "Packet model · 8 GPUs per server · NIC speed per GPU · * hypothetical for H100", ha="center")
    figure.tight_layout(rect=(0, .07, 1, .92))
    os.makedirs(os.path.join(folder, "figures"), exist_ok=True)
    figure.savefig(os.path.join(folder, "figures", "refit_shares.png"), dpi=115)
    plt.close(figure)


def broadcast_streams():
    """Run with python -c 'import make_figures as f; f.broadcast_streams()'."""
    from fractions import Fraction
    folder = os.path.join(HERE, "results", "2026-12-27")
    fig, ax = plt.subplots(figsize=(9, 3.1))
    for i, b in enumerate([46, 92]):
        with open(os.path.join(folder, 'optimal', f'broadcast_m2_b{b}.json')) as f:
            data = json.load(f)
        start = Fraction()
        for j, stream in enumerate(data['streams']):
            width = Fraction(stream['rate'])
            nic_only = all(step[0] == 'nic' for step in stream['steps'])
            color = '#ba4e1a' if nic_only else '#006c5e'
            ax.barh(i, float(width), left=float(start), height=.53, edgecolor='white', color=color)
            ax.text(float(start+width/2), i, str(j) if not nic_only else '+', color='white',
                    ha='center', va='center', weight='bold')
            start += width
        ax.text(float(start)+5, i, f"{float(start):.1f}", ha='left', va='center')
    ax.set_xlabel("One-source broadcast rate (GB/s)")
    ax.set_xlim(0, 515)
    ax.set_xticks(range(0,501,100))
    ax.set_yticks([0,1],["400 Gb/s","800 Gb/s *"])
    ax.invert_yaxis()
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_title("Two servers · eight GPUs per server · packet model", pad=13)
    fig.text(.5,.04,"Green 0–7 = one stream per sending GPU    ·    Orange + = extra NIC chain    ·    * hypothetical for H100",
             ha='center', color='#314450', fontsize=9)
    fig.tight_layout(rect=(0,.08,1,1))
    os.makedirs(os.path.join(folder, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(folder, 'figures', 'broadcast_streams.png'), dpi=125)
    plt.close(fig)


def comparison_figure():
    """Run from this directory with python -c 'import make_figures as f; f.comparison_figure()'."""
    from pathlib import Path
    from matplotlib.colors import LinearSegmentedColormap
    from presentation.build_findings import ARMS

    folder = Path(HERE) / "results/2026-12-27"
    rows = [json.loads(line) for line in (folder/"comparison/comparison.jsonl").read_text().splitlines()]
    rows.sort(key=lambda r: (r["nicGbps"], r["servers"]))
    values = [[max(0, row["gainPercent"][k]) for row in rows] for k in ARMS]
    colors = LinearSegmentedColormap.from_list("gain", ["#f1f5f4", "#a7dad0", "#006c5e"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.subplots_adjust(left=.425, right=.98, top=.82, bottom=.14)
    ax.imshow(values, aspect="auto", cmap=colors, vmin=0, vmax=30)
    ax.set_yticks(range(len(ARMS)), [f"{k}   {name}" for k, (name, _) in ARMS.items()])
    ax.set_xticks(range(len(rows)), [str(r["servers"])+" servers" for r in rows])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, colors="#182e38", labelsize=10.5)
    for j in range(len(ARMS)):
        ax.axhline(j-.5, color="white", lw=2)
        for i, value in enumerate(values[j]):
            ax.text(i, j, f"{value:.2f}%", ha="center", va="center",
                    color="white" if value >= 23 else "#182e38", fontsize=10.5)
    for i in range(len(rows)):
        ax.axvline(i-.5, color="white", lw=5 if i == 3 else 2)
    for pos, title in ((.25, "400 Gb/s per GPU"), (.75, "800 Gb/s per GPU *")):
        ax.text(pos, 1.095, title, ha="center", transform=ax.transAxes, weight="bold", color="#006c5e")
    ax.spines[:].set_visible(False)
    fig.text(.025, .904, "AllReduce throughput gain", fontsize=16, color="#182e38", weight="bold")
    fig.text(.025, .844, "Exact schedule compared with each row", fontsize=11, color="#516873")
    fig.text(.025, .052, "Packet model   ·   8 GPUs per server   ·   Darker means larger gain   ·   0.00% means tied to two decimals   ·   * hypothetical for H100",
             fontsize=10, color="#314450")
    (folder/"figures").mkdir(exist_ok=True)
    fig.savefig(folder/"figures/comparison.png", dpi=145)
    plt.close(fig)
