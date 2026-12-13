"""Figure for the hybrid AllReduce section: measured (median of 3 repeats,
8 CTAs x 512 threads/CTA) and predicted algBW against the unicast share f."""
import json
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {4: "#257de0", 6: "#f47230", 8: "#00b894"}
TEXT = "#2b2b2b"
GRID = "#d9d9d9"

measured = defaultdict(list)
predicted = {}
for line in open(os.path.join(HERE, "results", "2026-12-04", "hybrid.jsonl")):
    record = json.loads(line)
    if record["ctas"] != 8:
        continue
    key = (record["gpuCount"], record["unicastPerMille"])
    measured[key].append(record["algBandwidthGBs"])
    predicted[key] = record["predictedGBs"]

figure, axis = plt.subplots(figsize=(7, 4.2))
for gpuCount in (4, 6, 8):
    shares = sorted(share for count, share in measured if count == gpuCount)
    xs = [share / 1000 for share in shares]
    axis.plot(xs, [statistics.median(measured[(gpuCount, share)]) for share in shares], color=COLORS[gpuCount], linewidth=2,
              marker="o", markersize=4, label=f"{gpuCount} GPUs measured")
    axis.plot(xs, [predicted[(gpuCount, share)] for share in shares], color=COLORS[gpuCount], linewidth=1.5, linestyle="--",
              label=f"{gpuCount} GPUs predicted")
axis.set_ylim(0, 300)
axis.set_xlabel("Share f of the broadcast phase sent with plain stores", fontsize=9, color=TEXT)
axis.set_ylabel("AllReduce algBW (GB/s), 1 GiB", fontsize=9, color=TEXT)
axis.grid(True, axis="y", color=GRID, linewidth=0.6)
for side in ("top", "right"):
    axis.spines[side].set_visible(False)
axis.tick_params(colors=TEXT, labelsize=8)
axis.legend(fontsize=7, frameon=False, ncol=3, loc="lower left")
axis.set_title("Hybrid two-shot AllReduce: measured vs cost-model prediction (8 CTAs x 512 threads/CTA)", fontsize=9, color=TEXT)
figure.tight_layout()
os.makedirs(os.path.join(HERE, "results", "2026-12-04", "figures"), exist_ok=True)
path = os.path.join(HERE, "results", "2026-12-04", "figures", "hybrid.png")
figure.savefig(path, dpi=150)
print("wrote", path)


# ---------------------------------------------------------------- figures added for the report format
DATE_DIR = os.path.join(HERE, "results", "2026-12-04")
FIGURES = os.path.join(DATE_DIR, "figures")


def styleAxis(axis):
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT, labelsize=8)


def calibrationFigure():
    rows = [json.loads(line) for line in open(os.path.join(DATE_DIR, "calibration.jsonl"))]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for op, color, name in (("ag", "#257de0", "AllGather role (multimem.st)"), ("rs", "#00b894", "ReduceScatter role (ld_reduce)")):
        points = sorted((r["ctas"], r["algBandwidthGBs"]) for r in rows if r["sweep"] == "single_roles" and r["op"] == op)
        xs, ys = zip(*points)
        left.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4, label=name)
    left.axhline(373.6, color="#257de0", linewidth=0.8, linestyle=":", label="NCCL AllGather_STMC 373.6")
    left.axhline(364.1, color="#00b894", linewidth=0.8, linestyle=":", label="NCCL ReduceScatter_LDMC 364.1")
    left.set_xscale("log", base=2)
    left.set_xlabel("CTAs (512 threads/CTA)", fontsize=8, color=TEXT)
    left.set_ylabel("algBW (GB/s), 8 GPUs, 1 GiB", fontsize=8, color=TEXT)
    left.set_title("Single roles", fontsize=9, color=TEXT)
    left.legend(fontsize=6, frameon=False, loc="lower right")
    for gpus, color in ((8, "#257de0"), (4, "#f47230")):
        for threads, style in ((512, "-"), (1024, "--")):
            points = sorted((r["ctas"], r["algBandwidthGBs"]) for r in rows if r["sweep"] == "fused_allreduce" and r["gpuCount"] == gpus and r["threadsPerCta"] == threads)
            xs, ys = zip(*points)
            right.plot(xs, ys, color=color, linewidth=2, linestyle=style, marker="o", markersize=4, label=f"{gpus} GPUs, {threads} threads/CTA")
    right.axhline(276.2, color="#257de0", linewidth=0.8, linestyle=":", label="NCCL fused kernel, 8 GPUs: 276.2")
    right.axhline(251.9, color="#f47230", linewidth=0.8, linestyle=":", label="NCCL fused kernel, 4 GPUs: 251.9")
    right.set_xscale("log", base=2)
    right.set_xlabel("CTAs", fontsize=8, color=TEXT)
    right.set_title("Fused two-shot AllReduce", fontsize=9, color=TEXT)
    right.legend(fontsize=6, frameon=False, loc="lower right")
    left.set_ylim(0, 420)
    styleAxis(left)
    styleAxis(right)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "calibration.png"), dpi=150)
    print("wrote calibration.png")


def teamsFigure():
    from collections import defaultdict
    rates = defaultdict(list)
    for line in open(os.path.join(DATE_DIR, "teams.jsonl")):
        record = json.loads(line)
        rates[(record["case"], record["operation"])].append([r.get("algBandwidthGBs") for r in record["results"]])
    cases = [("team8_alone", "team of 8\nalone"), ("team4_alone", "team of 4\nalone"), ("team2_alone", "team of 2\nalone"),
             ("two_disjoint_team4", "two disjoint\nteams of 4"), ("four_disjoint_team2", "four disjoint\nteams of 2"),
             ("two_team4_sharing_gpu0", "two teams of 4\nsharing GPU 0")]
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for axis, (operation, title) in zip(axes, (("ag", "AllGather role"), ("rs", "ReduceScatter role"))):
        for index, (case, name) in enumerate(cases):
            perTeam = list(zip(*rates[(case, operation)]))
            medians = [statistics.median(values) for values in perTeam]
            width = 0.8 / len(medians)
            for teamIndex, value in enumerate(medians):
                x = index - 0.4 + width * (teamIndex + 0.5)
                axis.bar(x, value, width=width * 0.9, color="#257de0" if len(medians) == 1 else "#00b894")
        axis.set_xticks(range(len(cases)))
        axis.set_xticklabels([name for _, name in cases], fontsize=7)
        axis.set_ylim(0, 420)
        axis.set_title(f"{title}: algBW per team (bars = teams), 1 GiB, 8 CTAs x 512 threads/CTA", fontsize=8, color=TEXT)
        styleAxis(axis)
    axes[0].set_ylabel("algBW per team (GB/s), median of 3", fontsize=8, color=TEXT)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "teams.png"), dpi=150)
    print("wrote teams.png")


def pcieFigure():
    rows = [json.loads(line) for line in open(os.path.join(DATE_DIR, "pcie_interference.jsonl"))]
    figure, axis = plt.subplots(figsize=(7, 3.6))
    for index, op in enumerate(("ag", "rs")):
        for armIndex, (arm, color) in enumerate((("alone", "#9c9c9c"), ("with_pcie", "#f47230"))):
            values = [r["mcbench"]["algBandwidthGBs"] for r in rows if r["op"] == op and r["arm"] == arm]
            x = index + (armIndex - 0.5) * 0.35
            axis.bar(x, statistics.median(values), width=0.33, color=color, label=("multimem alone" if arm == "alone" else "with PCIe load on all GPUs") if index == 0 else None)
            axis.scatter([x] * len(values), values, color=TEXT, s=8, zorder=3)
    axis.set_xticks([0, 1])
    axis.set_xticklabels(["AllGather role", "ReduceScatter role"])
    axis.set_ylim(0, 420)
    axis.set_ylabel("algBW (GB/s), 8 GPUs, 1 GiB; dots = pairs", fontsize=8, color=TEXT)
    axis.set_title("Multimem next to PCIe copies (8 CTAs x 512 threads/CTA)", fontsize=9, color=TEXT)
    axis.legend(fontsize=7, frameon=False, loc="lower right")
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "pcie.png"), dpi=150)
    print("wrote pcie.png")


def rolesFigure():
    from collections import defaultdict
    rows = [json.loads(line) for line in open(os.path.join(DATE_DIR, "roles.jsonl"))]
    grouped = defaultdict(list)
    for r in rows:
        if r["gpuCount"] == 8 and r["payload"] == "1GiB":
            grouped[(r["op"], r["ctasPerRole"])].append(r["algBandwidthGBs"])
    figure, axis = plt.subplots(figsize=(7.5, 4))
    names = {"ar": ("two kernels, one per role", "#f47230"), "split": ("one kernel, CTAs split between roles", "#00b894")}
    for op, (name, color) in names.items():
        points = sorted((ctas, statistics.median(values)) for (o, ctas), values in grouped.items() if o == op)
        xs, ys = zip(*points)
        axis.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4, label=f"{name} (x = CTAs per role)")
    fused = statistics.median(grouped[("far", 4)])
    axis.axhline(fused, color="#257de0", linewidth=1.5, label=f"fused two-shot, 4 CTAs: {fused:.1f}")
    axis.set_xscale("log", base=2)
    axis.set_ylim(0, 300)
    axis.set_xlabel("CTAs per role (512 threads/CTA)", fontsize=8, color=TEXT)
    axis.set_ylabel("AllReduce-equivalent algBW (GB/s), 8 GPUs, 1 GiB", fontsize=8, color=TEXT)
    axis.set_title("Concurrent allgather and reduce-scatter: role layout", fontsize=9, color=TEXT)
    axis.legend(fontsize=7, frameon=False, loc="lower right")
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "roles.png"), dpi=150)
    print("wrote roles.png")


for function in (calibrationFigure, teamsFigure, pcieFigure, rolesFigure):
    function()


def agHybridFigure():
    """E2.6: AllGather role with plain stores, measured against predicted."""
    from collections import defaultdict as _defaultdict
    rows = [json.loads(line) for line in open(os.path.join(DATE_DIR, "ag_hybrid.jsonl")) if "gpu0PerPayloadByte" not in json.loads(line)]
    grouped = _defaultdict(list)
    predicted = {}
    for r in rows:
        grouped[(r["ctas"], r["unicastPerMille"])].append(r["algBandwidthGBs"])
        predicted[r["unicastPerMille"]] = r["predictedGBs"]
    figure, axis = plt.subplots(figsize=(7, 4))
    for ctas, color in ((8, "#f47230"), (32, "#257de0")):
        shares = sorted(share for c, share in grouped if c == ctas)
        axis.plot([s / 1000 for s in shares], [statistics.median(grouped[(ctas, s)]) for s in shares], color=color, linewidth=2, marker="o",
                  markersize=4, label=f"measured, {ctas} CTAs x 512 threads/CTA")
    shares = sorted(predicted)
    axis.plot([s / 1000 for s in shares], [predicted[s] for s in shares], color=TEXT, linewidth=1.2, linestyle="--", label="predicted (measured costs)")
    axis.axhline(373.6, color="#9c9c9c", linewidth=0.8, linestyle=":", label="NCCL AllGather_STMC 373.6")
    axis.axhline(414.1, color="#9c9c9c", linewidth=0.8, linestyle="-.", label="NCCL Ring, 64 CTAs, 2 GiB: about 414")
    axis.set_ylim(0, 450)
    axis.set_xlabel("Share f of the AllGather sent with plain stores", fontsize=8, color=TEXT)
    axis.set_ylabel("AllGather algBW (GB/s), 8 GPUs, 1 GiB, median of 2", fontsize=8, color=TEXT)
    axis.set_title("AllGather role with a share of plain stores", fontsize=9, color=TEXT)
    axis.legend(fontsize=7, frameon=False, loc="lower left")
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "ag_hybrid.png"), dpi=150)
    print("wrote ag_hybrid.png")


agHybridFigure()


def arhFigure():
    """E2.7: plain stores with load-reduce, as two kernels or fused, against the prediction."""
    from collections import defaultdict as _defaultdict
    grouped = _defaultdict(list)
    predicted = {}
    for line in open(os.path.join(DATE_DIR, "arh.jsonl")):
        r = json.loads(line)
        grouped[(r["op"], r["unicastPerMille"])].append(r["algBandwidthGBs"])
        predicted[r["unicastPerMille"]] = r["predictedGBs"]
    shares = sorted(predicted)
    figure, axis = plt.subplots(figsize=(7, 4))
    arms = (("arh", "two kernels: ReduceScatter + AllGather with plain stores, 64 CTAs per role", "#f47230"),
            ("far", "fused hybrid two-shot, 4 CTAs", "#257de0"))
    for index, (op, name, color) in enumerate(arms):
        xs = [p + (index - 1) * 0.27 for p in range(len(shares))]
        values = [statistics.median(grouped[(op, s)]) for s in shares]
        axis.bar(xs, values, width=0.25, color=color, label=name)
    axis.bar([p + 0.27 for p in range(len(shares))], [predicted[s] for s in shares], width=0.25, color="#9c9c9c", label="predicted (measured costs)")
    axis.set_xticks(range(len(shares)))
    axis.set_xticklabels([f"f = {s / 1000:.2f}" for s in shares])
    axis.set_ylim(0, 330)
    axis.set_ylabel("AllReduce-equivalent algBW (GB/s), 8 GPUs, 1 GiB", fontsize=8, color=TEXT)
    axis.set_title("Plain stores with load-reduce traffic: separate kernels or fused", fontsize=9, color=TEXT)
    axis.legend(fontsize=6, frameon=False, loc="upper right")
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "arh.png"), dpi=150)
    print("wrote arh.png")


arhFigure()


def rsHybridFigure():
    """E2.8: ReduceScatter role with plain loads, measured against predicted."""
    from collections import defaultdict as _defaultdict
    grouped = _defaultdict(list)
    predicted = {}
    for line in open(os.path.join(DATE_DIR, "rs_hybrid.jsonl")):
        r = json.loads(line)
        grouped[(r["ctas"], r["unicastPerMille"])].append(r["algBandwidthGBs"])
        predicted[r["unicastPerMille"]] = r["predictedGBs"]
    figure, axis = plt.subplots(figsize=(7, 4))
    for ctas, color in ((8, "#f47230"), (32, "#257de0"), (64, "#00b894"), (128, "#f2a600")):
        shares = sorted(share for c, share in grouped if c == ctas)
        axis.plot([s / 1000 for s in shares], [statistics.median(grouped[(ctas, s)]) for s in shares], color=color, linewidth=2, marker="o",
                  markersize=4, label=f"measured, {ctas} CTAs x 512 threads/CTA")
    shares = sorted(predicted)
    axis.plot([s / 1000 for s in shares], [predicted[s] for s in shares], color=TEXT, linewidth=1.2, linestyle="--", label="predicted (measured costs)")
    axis.axhline(364.1, color="#9c9c9c", linewidth=0.8, linestyle=":", label="NCCL ReduceScatter_LDMC 364.1")
    axis.axhline(414.7, color="#9c9c9c", linewidth=0.8, linestyle="-.", label="NCCL Ring, 64 CTAs, 2 GiB: about 415")
    axis.set_ylim(0, 450)
    axis.set_xlabel("Share f of the ReduceScatter computed with plain loads", fontsize=8, color=TEXT)
    axis.set_ylabel("ReduceScatter algBW (GB/s), 8 GPUs, 1 GiB, median of 2", fontsize=8, color=TEXT)
    axis.set_title("ReduceScatter role with a share of plain loads", fontsize=9, color=TEXT)
    axis.legend(fontsize=6, frameon=False, loc="lower left")
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "rs_hybrid.png"), dpi=150)
    print("wrote rs_hybrid.png")


rsHybridFigure()
