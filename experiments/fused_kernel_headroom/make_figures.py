"""Plan 09 figures, drawn from headroom_summary.csv (written by analyze.py).

One figure per collective: for every shape, the time of the sequential arm, of PyTorch's split-into-pieces operator
and of Flux's fused kernel, each divided by the lower bound of that shape. Both figures use the same y scale.

A third figure shows the reference times of one shape on a common time axis. A fourth (E9.3, drawn when
reduction_options_summary.csv exists) compares Flux's variants of GEMM + ReduceScatter.

Usage: python make_figures.py RESULTS_DIR      (writes RESULTS_DIR/figures/time_over_bound_<collective>.png and
                                                reference_times_example.png)
"""
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT, GRID = "#2b2b2b", "#d9d9d9"
ARMS = [("sequentialMs", "Sequential: collective and GEMM one after the other", "#9c9c9c"),
        ("split_pieces_torchMs", "Split into pieces, not fused (PyTorch)", "#f47230"),
        ("fused_fluxMs", "Fused kernel (Flux)", "#257de0")]
TITLES = {"allgather": "AllGather + GEMM on 8 H100 GPUs, hidden size 8192, bfloat16",
          "reducescatter": "GEMM + ReduceScatter on 8 H100 GPUs, hidden size 8192, bfloat16"}
WIDTH_NAMES = {"allgather": "weight slice", "reducescatter": "input slice"}


def loadSummary(resultsDirectory):
    with open(os.path.join(resultsDirectory, "headroom_summary.csv")) as source:
        return list(csv.DictReader(source))


def ratioToBound(row, column):
    return float(row[column]) / float(row["lowerBoundMs"]) if row.get(column) else float("nan")


def drawCollective(rows, collective, yLimit, path):
    figure, axis = plt.subplots(figsize=(11, 4.6))
    barWidth = 0.26
    for shapeIndex, row in enumerate(rows):
        for armIndex, (column, label, color) in enumerate(ARMS):
            axis.bar(shapeIndex + (armIndex - 1) * barWidth, ratioToBound(row, column), width=barWidth - 0.03, color=color,
                     label=label if shapeIndex == 0 else None)
        low, high = ratioToBound(row, "fused_fluxMinMs"), ratioToBound(row, "fused_fluxMaxMs")
        axis.plot([shapeIndex + barWidth] * 2, [low, high], color=TEXT, linewidth=1)
    axis.axhline(1.0, color=TEXT, linewidth=1, linestyle="--", label="Lower bound of the shape (= 1)")
    labels = [f"{row['rows']} rows\n{WIDTH_NAMES[collective]} {row['sliceWidth']}\n{row['payloadMiB']} MiB" for row in rows]
    axis.set_xticks(range(len(rows)))
    axis.set_xticklabels(labels, fontsize=7.5, color=TEXT)
    axis.set_ylim(0, yLimit)
    axis.set_ylabel("Time of the operation ÷ lower bound", fontsize=9, color=TEXT)
    axis.set_title(TITLES[collective], fontsize=10, color=TEXT)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def drawTimeline(row, path):
    """The reference times of one shape as bars on a common time axis, to show how they relate."""
    collectiveMs, gemmMs = float(row["collectiveAloneMs"]), float(row["gemmAloneMs"])
    figure, axis = plt.subplots(figsize=(9, 3.2))
    collectiveColor, gemmColor = "#00b894", "#b0b0b0"
    bars = [
        ("Collective alone", [(0, collectiveMs, collectiveColor)]),
        ("GEMM alone, input already on the GPU", [(0, gemmMs, gemmColor)]),
        ("Sequential", [(0, collectiveMs, collectiveColor), (collectiveMs, float(row["sequentialMs"]) - collectiveMs, gemmColor)]),
        ("Split into pieces (PyTorch)", [(0, float(row["split_pieces_torchMs"]), "#f47230")]),
        ("Fused kernel (Flux)", [(0, float(row["fused_fluxMs"]), "#257de0")]),
    ]
    for barIndex, (label, segments) in enumerate(bars):
        position = len(bars) - 1 - barIndex
        for start, length, color in segments:
            axis.barh(position, length, left=start, height=0.6, color=color)
        end = sum(length for _, length, _ in segments)
        axis.text(end + 0.01, position, f"{end:.3f} ms", va="center", fontsize=8, color=TEXT)
    bound = float(row["lowerBoundMs"])
    axis.axvline(bound, color=TEXT, linewidth=1, linestyle="--")
    axis.text(bound + 0.01, len(bars) - 0.45, f"lower bound {bound:.3f} ms", fontsize=8, color=TEXT)
    axis.set_yticks(range(len(bars)))
    axis.set_yticklabels([label for label, _ in reversed(bars)], fontsize=8, color=TEXT)
    axis.set_xlim(0, math.ceil(float(row["sequentialMs"]) * 1.2 * 10) / 10)
    axis.set_ylim(-0.6, len(bars) - 0.1)
    axis.set_xlabel("Time of one call (ms)", fontsize=9, color=TEXT)
    axis.set_title(f"AllGather + GEMM, {row['rows']} rows, weight slice {row['sliceWidth']}, payload {row['payloadMiB']} MiB", fontsize=10, color=TEXT)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def drawReductionOptions(resultsDirectory):
    """E9.3: fused time divided by the sequential time of the same data type, three variants per shape."""
    path = os.path.join(resultsDirectory, "reduction_options_summary.csv")
    if not os.path.exists(path):
        return
    with open(path) as source:
        rows = list(csv.DictReader(source))
    variants = [("bfloat16, separate adding step", "#257de0"), ("float16, separate adding step", "#8fbdf0"),
                ("float16, adding inside the kernel", "#00b894")]
    shapes = sorted({(int(row["rows"]), int(row["sliceWidth"]), row["payloadMiB"]) for row in rows})
    figure, axis = plt.subplots(figsize=(11, 4.6))
    barWidth = 0.26
    for shapeIndex, (rowCount, width, _) in enumerate(shapes):
        for variantIndex, (variant, color) in enumerate(variants):
            row = [r for r in rows if r["variant"] == variant and int(r["rows"]) == rowCount and int(r["sliceWidth"]) == width][0]
            position = shapeIndex + (variantIndex - 1) * barWidth
            sequential = float(row["sequentialMs"])
            axis.bar(position, float(row["fusedMs"]) / sequential, width=barWidth - 0.03, color=color,
                     label="Flux fused kernel: " + variant if shapeIndex == 0 else None)
            axis.plot([position] * 2, [float(row["fusedMinMs"]) / sequential, float(row["fusedMaxMs"]) / sequential], color=TEXT, linewidth=1)
    axis.axhline(1.0, color=TEXT, linewidth=1, linestyle="--", label="Sequential arm of the same data type (= 1)")
    axis.set_xticks(range(len(shapes)))
    axis.set_xticklabels([f"{rowCount} rows\ninput slice {width}\n{payload} MiB" for rowCount, width, payload in shapes], fontsize=7.5, color=TEXT)
    highest = max(float(row["fusedMaxMs"]) / float(row["sequentialMs"]) for row in rows)
    axis.set_ylim(0, math.ceil(highest * 1.35 * 2) / 2)
    axis.set_ylabel("Time of the fused kernel ÷ time of the sequential arm", fontsize=9, color=TEXT)
    axis.set_title("GEMM + ReduceScatter on 8 H100 GPUs, hidden size 8192: where the 8 partial results are added", fontsize=10, color=TEXT)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
    figure.tight_layout()
    figure.savefig(os.path.join(resultsDirectory, "figures", "reduction_options.png"), dpi=150)
    plt.close(figure)


def main():
    resultsDirectory = sys.argv[1]
    summary = loadSummary(resultsDirectory)
    os.makedirs(os.path.join(resultsDirectory, "figures"), exist_ok=True)
    ratios = [ratioToBound(row, column) for row in summary for column, _, _ in ARMS]
    highest = max(ratio for ratio in ratios if not math.isnan(ratio))
    yLimit = math.ceil(highest * 1.25 * 2) / 2  # rounded headroom for the legend, shared by both figures
    example = [row for row in summary if (row["collective"], row["rows"], row["sliceWidth"]) == ("allgather", "8192", "4096")]
    if example:
        drawTimeline(example[0], os.path.join(resultsDirectory, "figures", "reference_times_example.png"))
    for collective in ("allgather", "reducescatter"):
        rows = [row for row in summary if row["collective"] == collective]
        if rows:
            drawCollective(rows, collective, yLimit, os.path.join(resultsDirectory, "figures", f"time_over_bound_{collective}.png"))
    drawReductionOptions(resultsDirectory)


if __name__ == "__main__":
    main()
