"""Figures for E4: AllReduce time per call against size (8 GPUs), and GEMM
slowdown next to each AllReduce arm."""
import json
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"nccl": "#9c9c9c", "one_shot": "#f47230", "two_shot": "#00b894", "multimem": "#257de0"}
LABELS = {"nccl": "NCCL all_reduce", "one_shot": "symm_mem one-shot", "two_shot": "symm_mem two-shot", "multimem": "symm_mem multimem"}
TEXT = "#2b2b2b"
GRID = "#d9d9d9"


def style(axis):
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT, labelsize=8)


sizeRows = [json.loads(line) for line in open(os.path.join(HERE, "results", "2026-12-04", "small.jsonl"))]
corunRows = [json.loads(line) for line in open(os.path.join(HERE, "results", "2026-12-04", "corun.jsonl"))]
figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
for arm in ("nccl", "one_shot", "two_shot", "multimem"):
    points = sorted((row["bytes"], row["msPerCall"] * 1000) for row in sizeRows if row["arm"] == arm)
    xs, ys = zip(*points)
    left.plot(xs, ys, color=COLORS[arm], linewidth=2, marker="o", markersize=4, label=LABELS[arm])
left.set_xscale("log", base=2)
left.set_yscale("log")
left.set_xlabel("AllReduce size per GPU (bytes, bfloat16)", fontsize=9, color=TEXT)
left.set_ylabel("Time per call (microseconds, log scale)", fontsize=9, color=TEXT)
left.set_title("AllReduce time per call, 8 x H100, alone", fontsize=9, color=TEXT)
left.legend(fontsize=7, frameon=False)
style(left)

grouped = defaultdict(list)
for row in corunRows:
    grouped[(row["bytes"], row["arm"])].append(100 * (1 - row["gemmTflopsTogether"] / row["gemmTflopsAlone"]))
arms = ["nccl", "one_shot", "two_shot", "multimem"]
width = 0.2
for armIndex, arm in enumerate(arms):
    for groupIndex, size in enumerate((1 << 20, 64 << 20)):
        values = grouped[(size, arm)]
        x = groupIndex + (armIndex - 1.5) * width
        right.bar(x, statistics.median(values), width=width - 0.02, color=COLORS[arm], label=LABELS[arm] if groupIndex == 0 else None)
        right.scatter([x] * len(values), values, color=TEXT, s=8, zorder=3)
right.set_xticks([0, 1])
right.set_xticklabels(["1 MiB AllReduce calls", "64 MiB AllReduce calls"])
right.set_ylim(-2, 16)
right.axhline(0, color=TEXT, linewidth=0.8)
right.set_ylabel("GEMM slowdown (%), median of 3; dots = repeats", fontsize=9, color=TEXT)
right.set_title("8192^3 bfloat16 GEMM loop with 80 AllReduce calls alongside", fontsize=9, color=TEXT)
right.legend(fontsize=7, frameon=False)
style(right)
figure.tight_layout()
os.makedirs(os.path.join(HERE, "results", "2026-12-04", "figures"), exist_ok=True)
path = os.path.join(HERE, "results", "2026-12-04", "figures", "small_and_corun.png")
figure.savefig(path, dpi=150)
print("wrote", path)


def ctasFigure():
    """E3.3: GEMM slowdown and AllReduce time against NCCL's pinned CTA count."""
    from collections import defaultdict as _defaultdict
    grouped = _defaultdict(list)
    for line in open(os.path.join(HERE, "results", "2026-12-04", "corun_ctas.jsonl")):
        row = json.loads(line)
        algorithm, ctas, _ = row["ncclSetting"].split(",")
        grouped[(row["bytes"], algorithm, int(ctas))].append(row)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"NVLS": "#257de0", "Ring": "#f47230"}
    for axis, size, title in ((axes[0], 1 << 20, "1 MiB AllReduce calls"), (axes[1], 64 << 20, "64 MiB AllReduce calls")):
        for algorithm in ("NVLS", "Ring"):
            points = sorted((ctas, rows) for (s, a, ctas), rows in grouped.items() if s == size and a == algorithm)
            xs = [ctas for ctas, _ in points]
            medians = [statistics.median(100 * (1 - r["gemmTflopsTogether"] / r["gemmTflopsAlone"]) for r in rows) for _, rows in points]
            axis.plot(xs, medians, color=colors[algorithm], linewidth=2, marker="o", markersize=4, label=f"NCCL {algorithm} (median of 2)")
            for ctas, rows in points:
                values = [100 * (1 - r["gemmTflopsTogether"] / r["gemmTflopsAlone"]) for r in rows]
                axis.scatter([ctas] * len(values), values, color=colors[algorithm], s=10, alpha=0.6)
        axis.set_xscale("log", base=2)
        axis.set_ylim(-2, 18)
        axis.axhline(0, color=TEXT, linewidth=0.8)
        axis.set_xlabel("NCCL CTAs (NCCL_MIN_CTAS = NCCL_MAX_CTAS)", fontsize=8, color=TEXT)
        axis.set_ylabel("GEMM slowdown (%)", fontsize=8, color=TEXT)
        axis.set_title(f"{title} next to a bfloat16 8192^3 GEMM loop", fontsize=9, color=TEXT)
        axis.legend(fontsize=7, frameon=False, loc="upper left")
        style(axis)
    figure.tight_layout()
    path = os.path.join(HERE, "results", "2026-12-04", "figures", "corun_ctas.png")
    figure.savefig(path, dpi=150)
    print("wrote", path)


ctasFigure()


def greenFigure():
    """E3.4: reserving SMs for the collective with a green context for the GEMM."""
    from collections import defaultdict as _defaultdict
    grouped = _defaultdict(list)
    for line in open(os.path.join(HERE, "results", "2026-12-04", "corun_green.jsonl")):
        row = json.loads(line)
        grouped[(row["bytes"], row["arm"], row["freeSms"])].append(row)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    styles = {("multimem", 1 << 20): ("#257de0", "-"), ("multimem", 64 << 20): ("#257de0", "--"),
              ("nccl", 1 << 20): ("#9c9c9c", "-"), ("nccl", 64 << 20): ("#9c9c9c", "--")}
    for (arm, size), (color, lineStyle) in styles.items():
        points = sorted((free, statistics.median(r["commMsTogether"] for r in rows)) for (s, a, free), rows in grouped.items() if a == arm and s == size)
        xs, ys = zip(*points)
        left.plot(xs, ys, color=color, linestyle=lineStyle, linewidth=2, marker="o", markersize=4,
                  label=f"{'multimem' if arm == 'multimem' else 'NCCL (default)'}, {size >> 20} MiB")
    left.set_yscale("log")
    left.set_xlabel("SMs left free for the collective (GEMM on 132 - k SMs)", fontsize=8, color=TEXT)
    left.set_ylabel("AllReduce time per call during the GEMM (ms, log scale)", fontsize=8, color=TEXT)
    left.set_title("Collective time next to the GEMM", fontsize=9, color=TEXT)
    left.legend(fontsize=7, frameon=False)
    style(left)
    for arm, color in (("multimem", "#257de0"), ("nccl", "#9c9c9c")):
        points = sorted((free, statistics.median(r["gemmTflopsTogether"] for r in rows)) for (s, a, free), rows in grouped.items() if a == arm and s == 1 << 20)
        xs, ys = zip(*points)
        right.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4, label=f"GEMM with {'multimem' if arm == 'multimem' else 'NCCL'} 1 MiB calls")
    aloneRows = sorted((free, statistics.median(r["gemmTflopsAlone"] for r in rows)) for (s, a, free), rows in grouped.items() if a == "multimem" and s == 1 << 20)
    xs, ys = zip(*aloneRows)
    right.plot(xs, ys, color=TEXT, linewidth=1.2, linestyle=":", marker="o", markersize=3, label="GEMM alone on its SMs")
    right.set_ylim(0, 800)
    right.set_xlabel("SMs left free for the collective", fontsize=8, color=TEXT)
    right.set_ylabel("GEMM TFLOP/s (bfloat16 8192^3)", fontsize=8, color=TEXT)
    right.set_title("GEMM rate", fontsize=9, color=TEXT)
    right.legend(fontsize=7, frameon=False, loc="lower left")
    style(right)
    figure.tight_layout()
    path = os.path.join(HERE, "results", "2026-12-04", "figures", "corun_green.png")
    figure.savefig(path, dpi=150)
    print("wrote", path)


greenFigure()
