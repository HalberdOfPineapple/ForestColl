"""Plan 05 analysis: predict each layer-loop configuration's step time from the profiles (E5.1), pick the
predicted best, and compare with the measured loop (E5.2). Also draws the figures.

Prediction per layer (G compute kernels, one AllGather of the layer's size):
  sequential:            collective alone + G x compute alone on 132 SMs
  overlap, k SMs free:   max( G x compute alone on 132 - k SMs , collective time measured during a GEMM loop with k SMs free )
                         for k = 0 the collective waits for SMs, so the layer also cannot end before the compute does.
Step = 8 layers. Profile values are medians over launches.
"""
import json
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "2026-12-04")
FIGURES = os.path.join(RESULTS, "figures")
TEXT, GRID = "#2b2b2b", "#d9d9d9"
COLORS = {"nccl": "#9c9c9c", "multimem": "#257de0"}


def load(name):
    return [json.loads(line) for line in open(os.path.join(RESULTS, name))]


def median(rows, key):
    return statistics.median(row[key] for row in rows)


def profiles():
    rows = load("profile.jsonl")
    compute = defaultdict(list)
    alone = defaultdict(list)
    during = defaultdict(list)
    for row in rows:
        if row["part"] == "compute_alone":
            compute[(row["compute"], row["freeSms"])].append(row)
        elif row["part"] == "collective_alone":
            alone[(row["implementation"], row["bytes"])].append(row)
        else:
            during[(row["implementation"], row["bytes"], row["freeSms"])].append(row)
    return ({key: median(value, "msPerKernel") for key, value in compute.items()},
            {key: median(value, "msPerCall") for key, value in alone.items()},
            {key: (median(value, "msPerCall"), median(value, "gemmMsPerKernel")) for key, value in during.items()})


def predict(compute, alone, during, kernels, size, implementation, freeSms, mode, layers=8):
    if mode == "sequential":
        return layers * (alone[(implementation, size)] + kernels * compute[("gemm_square", 0)])
    return layers * max(kernels * compute[("gemm_square", freeSms)], during[(implementation, size, freeSms)][0])


def styleAxis(axis):
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT, labelsize=7)


def main():
    os.makedirs(FIGURES, exist_ok=True)
    compute, alone, during = profiles()
    loopRows = load("loop.jsonl")
    grouped = defaultdict(list)
    for row in loopRows:
        grouped[(row["workload"], row["implementation"], row["freeSms"], row["mode"])].append(row)
    workloads = []
    for row in loopRows:
        if row["workload"] not in [w[0] for w in workloads]:
            workloads.append((row["workload"], row["kernelsPerLayer"], row["bytes"]))
    summary = []
    for workload, kernels, size in workloads:
        table = []
        for (name, implementation, freeSms, mode), rows in grouped.items():
            if name != workload:
                continue
            measured = statistics.median(row["stepMs"] for row in rows)
            table.append({"workload": workload, "kernelsPerLayer": kernels, "bytes": size, "implementation": implementation, "freeSms": freeSms,
                          "mode": mode, "measuredStepMs": measured, "measuredAll": [round(row["stepMs"], 2) for row in rows],
                          "predictedStepMs": predict(compute, alone, during, kernels, size, implementation, freeSms, mode)})
        baseline = next(r for r in table if r["implementation"] == "nccl" and r["freeSms"] == 0 and r["mode"] == "overlap")
        predictedBest = min(table, key=lambda r: r["predictedStepMs"])
        measuredBest = min(table, key=lambda r: r["measuredStepMs"])
        for r in table:
            r["isBaseline"] = r is baseline
            r["isPredictedBest"] = r is predictedBest
            r["isMeasuredBest"] = r is measuredBest
            r["overBaseline"] = r["measuredStepMs"] / baseline["measuredStepMs"]
        summary.extend(table)
        print(f"\n{workload}: {kernels} GEMM per layer, {size >> 20} MiB AllGather; baseline (NCCL, overlap, 0 free SMs) {baseline['measuredStepMs']:.2f} ms")
        for r in sorted(table, key=lambda r: r["measuredStepMs"]):
            flags = ("  <- predicted best" if r["isPredictedBest"] else "") + ("  <- baseline" if r["isBaseline"] else "")
            print(f"  {r['implementation']:9} {r['mode']:10} free SMs {r['freeSms']:>2}: measured {r['measuredStepMs']:7.2f} ms (x{r['overBaseline']:.3f}), predicted {r['predictedStepMs']:7.2f}{flags}")
    json.dump(summary, open(os.path.join(RESULTS, "loop_summary.json"), "w"), indent=1)
    json.dump({"compute": {f"{k[0]}|{k[1]}": v for k, v in compute.items()}, "collectiveAlone": {f"{k[0]}|{k[1]}": v for k, v in alone.items()},
               "collectiveDuringGemm": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in during.items()}}, open(os.path.join(RESULTS, "profile_summary.json"), "w"), indent=1)

    # Figure 1: profiles
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    kinds = {"gemm_square": ("GEMM 8192 x 8192 x 8192", "#257de0"), "gemm_tall": ("GEMM 4096 x 4096 x 16384", "#f47230"), "attention": ("attention 8 x 16 x 2048 x 64", "#00b894")}
    for kind, (name, color) in kinds.items():
        frees = sorted(free for (k, free) in compute if k == kind)
        left.plot([132 - free for free in frees], [compute[(kind, free)] / compute[(kind, 0)] for free in frees], color=color, linewidth=2, marker="o",
                  markersize=4, label=f"{name} ({compute[(kind, 0)]:.2f} ms on 132 SMs)")
    left.plot([100, 132], [132 / 100, 1.0], color=TEXT, linewidth=0.8, linestyle=":", label="132 / SMs (proportional)")
    left.set_ylim(0, 1.7)
    left.set_xlabel("SMs given to compute", fontsize=8, color=TEXT)
    left.set_ylabel("Time per kernel / time on 132 SMs", fontsize=8, color=TEXT)
    left.set_title("Compute alone against its SMs (bfloat16)", fontsize=9, color=TEXT)
    left.legend(fontsize=6, frameon=False, loc="lower left")
    styleAxis(left)
    sizes = sorted({size for (_, size, _) in during})
    for implementation in ("nccl", "multimem"):
        for size, lineStyle in zip(sizes, ("-", "--", ":")):
            frees = sorted(free for (i, s, free) in during if i == implementation and s == size)
            right.plot(frees, [during[(implementation, size, free)][0] for free in frees], color=COLORS[implementation], linestyle=lineStyle, linewidth=2,
                       marker="o", markersize=4, label=f"{'NCCL' if implementation == 'nccl' else 'multimem'} {size >> 20} MiB (alone {alone[(implementation, size)]:.2f} ms)")
    right.set_yscale("log")
    right.set_xlabel("SMs left free for the collective during a GEMM loop", fontsize=8, color=TEXT)
    right.set_ylabel("AllGather time per call (ms, log scale)", fontsize=8, color=TEXT)
    right.set_title("AllGather during a GEMM 8192^3 loop", fontsize=9, color=TEXT)
    right.legend(fontsize=6, frameon=False)
    styleAxis(right)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "profiles.png"), dpi=150)

    # Figure 2: layer loop
    figure, axes = plt.subplots(1, len(workloads), figsize=(5 * len(workloads), 4.2))
    for axis, (workload, kernels, size) in zip(axes, workloads):
        table = sorted((r for r in summary if r["workload"] == workload), key=lambda r: (r["mode"] != "overlap", r["implementation"], r["freeSms"]))
        for position, r in enumerate(table):
            axis.bar(position, r["measuredStepMs"], color=COLORS[r["implementation"]], width=0.7,
                     edgecolor=TEXT if r["isBaseline"] else "none", linewidth=1.5)
            axis.scatter([position], [r["predictedStepMs"]], marker="_", s=160, color=TEXT, zorder=3)
            marks = [text for text, flag in (("baseline", r["isBaseline"]), ("predicted\nbest", r["isPredictedBest"])) if flag]
            if marks:
                axis.annotate("\n".join(marks), (position, r["measuredStepMs"]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6, color=TEXT)
        axis.set_xticks(range(len(table)))
        axis.set_xticklabels([("seq" if r["mode"] == "sequential" else f"k={r['freeSms']}") for r in table], fontsize=7)
        axis.set_ylim(0, max(r["measuredStepMs"] for r in table) * 1.25)
        axis.set_title(f"{workload.replace('_', ' ')}: {kernels} GEMM + {size >> 20} MiB AllGather per layer", fontsize=8, color=TEXT)
        axis.set_xlabel("overlap with k SMs left free, or sequential", fontsize=7, color=TEXT)
        styleAxis(axis)
    axes[0].set_ylabel("Step time, 8 layers (ms); bars measured, dashes predicted", fontsize=8, color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["nccl"]), plt.Rectangle((0, 0), 1, 1, color=COLORS["multimem"])]
    axes[0].legend(handles, ["NCCL AllGather (default)", "multimem AllGather"], fontsize=7, frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "layer_loop.png"), dpi=150)
    print("wrote figures")


if __name__ == "__main__":
    main()
