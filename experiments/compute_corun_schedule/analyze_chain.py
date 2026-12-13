"""Plan 05 E5.4 analysis: measured step times of AllGather chains during compute against the SMs left free,
a prediction from the profiles, tables and figures. Medians over launches (the trial launch is included in the loop medians: 3 launches)."""
import json
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "2026-12-05")
FIGURES = os.path.join(RESULTS, "figures")
TEXT, GRID = "#2b2b2b", "#d9d9d9"
COLORS = {"nccl": "#9c9c9c", "multimem": "#257de0"}
KIND = {"gemm_square": "GEMM 8192³", "attention": "attention", "gemm_long": "GEMM 16384³"}
FREE = [0, 2, 4, 8, 16]
LAYERS = 4


def load(name):
    return [json.loads(line) for line in open(os.path.join(RESULTS, name))]


def styleAxis(axis):
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT, labelsize=7)


def main():
    os.makedirs(FIGURES, exist_ok=True)
    compute, alone, during, outlasted = defaultdict(list), defaultdict(list), defaultdict(list), {}
    for row in load("chain_profile.jsonl"):
        if row["part"] == "compute_alone":
            compute[(row["compute"], row["freeSms"])].append(row["msPerKernel"])
        elif row["part"] == "collective_alone":
            alone[(row["implementation"], row["bytes"])].append(row["msPerCall"])
        else:
            key = (row["implementation"], row["bytes"], row["compute"], row["freeSms"])
            during[key].append(row["msPerCall"])
            outlasted[key] = outlasted.get(key, True) and row["computeOutlastedCallsOnAllRanks"]
    compute = {k: statistics.median(v) for k, v in compute.items()}
    alone = {k: statistics.median(v) for k, v in alone.items()}
    during = {k: statistics.median(v) for k, v in during.items()}

    loops = defaultdict(list)
    workloads = []
    for name in ("chain_loop.jsonl", "chain_loop_trial.jsonl"):
        for row in load(name):
            workload = (row["compute"], row["kernelsPerLayer"], row["callsPerLayer"], row["bytes"])
            if workload not in workloads:
                workloads.append(workload)
            loops[(workload, row["implementation"], row["freeSms"], row["mode"])].append(row["stepMs"])

    def predict(workload, implementation, freeSms, mode):
        kind, kernels, calls, size = workload
        c = alone[(implementation, size)]
        if mode == "sequential":
            return LAYERS * (calls * c + kernels * compute[(kind, 0)])
        t, d = compute[(kind, freeSms)], during[(implementation, size, kind, freeSms)]
        done = min(calls, int(kernels * t / d))
        return LAYERS * (kernels * t if done == calls else kernels * t + (calls - done) * c)

    summary = []
    lines = ["LOOP", "| Workload per layer | AllGather | Arrangement | SMs left free | Step time per launch (ms) | Median (ms) | ÷ default | Predicted (ms) | Note |", "|---|---|---|---|---|---|---|---|---|"]
    best = ["BEST", "| Workload per layer | Default (ms) | Best with nothing reserved | Best overall | Best overall ÷ default | Best overall ÷ best with nothing reserved | Predicted best | Its measured time ÷ measured best |", "|---|---|---|---|---|---|---|---|"]
    for workload in workloads:
        kind, kernels, calls, size = workload
        name = f"{kernels} × {KIND[kind]} + {calls} × {size >> 20} MiB AllGather"
        table = []
        for (w, implementation, freeSms, mode), values in loops.items():
            if w == workload:
                table.append({"workload": name, "compute": kind, "kernelsPerLayer": kernels, "callsPerLayer": calls, "bytes": size, "implementation": implementation,
                              "freeSms": freeSms, "mode": mode, "launches": [round(v, 2) for v in values], "measuredStepMs": statistics.median(values),
                              "predictedStepMs": predict(workload, implementation, freeSms, mode)})
        default = next(r for r in table if r["implementation"] == "nccl" and r["freeSms"] == 0 and r["mode"] == "overlap")
        measuredBest = min(table, key=lambda r: r["measuredStepMs"])
        predictedBest = min(table, key=lambda r: r["predictedStepMs"])
        bestUnreserved = min((r for r in table if r["freeSms"] == 0), key=lambda r: r["measuredStepMs"])
        for r in sorted(table, key=lambda r: (r["mode"] != "overlap", r["implementation"] != "nccl", r["freeSms"])):
            r["overDefault"] = r["measuredStepMs"] / default["measuredStepMs"]
            notes = [text for text, flag in (("default", r is default), ("measured best", r is measuredBest), ("predicted best", r is predictedBest)) if flag]
            r["notes"] = notes
            lines.append(f"| {name} | {'NCCL' if r['implementation'] == 'nccl' else 'multimem'} | {r['mode']} | {r['freeSms']} | {' / '.join(f'{v:.1f}' for v in r['launches'])} | "
                         f"{r['measuredStepMs']:.1f} | {r['overDefault']:.2f} | {r['predictedStepMs']:.1f} | {', '.join(notes)} |")
            summary.append(r)

        def describe(r):
            return f"{'NCCL' if r['implementation'] == 'nccl' else 'multimem'}, {r['mode']}, {r['freeSms']} free ({r['measuredStepMs']:.1f} ms)"
        best.append(f"| {name} | {default['measuredStepMs']:.1f} | {describe(bestUnreserved)} | {describe(measuredBest)} | {measuredBest['measuredStepMs'] / default['measuredStepMs']:.2f} | "
                    f"{measuredBest['measuredStepMs'] / bestUnreserved['measuredStepMs']:.2f} | {describe(predictedBest)} | {predictedBest['measuredStepMs'] / measuredBest['measuredStepMs']:.2f} |")
    lines += [""] + best
    lines += ["", "COMPUTE", "| Kernel (bfloat16) | 132 SMs (ms) | 130 SMs | 128 SMs | 124 SMs | 116 SMs |", "|---|---|---|---|---|---|"]
    for kind in KIND:
        base = compute[(kind, 0)]
        lines.append(f"| {KIND[kind]} | {base:.3f} | " + " | ".join(f"{compute[(kind, k)]:.3f} ({100 * (compute[(kind, k)] / base - 1):+.0f}%)" for k in FREE[1:]) + " |")
    lines += ["", "DURING", "| AllGather | Size | Alone (ms) | During square GEMM, 0 / 2 / 4 / 8 / 16 SMs free (ms) | During attention | During long GEMM |", "|---|---|---|---|---|---|"]
    for implementation in ("multimem", "nccl"):
        for size in sorted({k[1] for k in alone}):
            cells = [" / ".join(f"{during[(implementation, size, kind, k)]:.2f}" for k in FREE) for kind in KIND]
            lines.append(f"| {'NCCL' if implementation == 'nccl' else 'multimem'} | {size >> 20} MiB | {alone[(implementation, size)]:.3f} | " + " | ".join(cells) + " |")
    notOutlasted = [key for key, flag in outlasted.items() if not flag]
    lines += ["", f"profile cells where the compute queue ended before the 20 calls on some rank: {len(notOutlasted)} of {len(outlasted)}: {notOutlasted}"]
    open(os.path.join(RESULTS, "chain_report_tables.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(RESULTS, "chain_loop_summary.json"), "w"), indent=1)
    print("\n".join(lines[lines.index("BEST"):]))

    # Figure 1: step time / default against SMs left free, one panel per workload
    figure, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharey=True)
    flat = axes.flatten()
    for axis, workload in zip(flat, workloads):
        kind, kernels, calls, size = workload
        rows = [r for r in summary if (r["compute"], r["kernelsPerLayer"], r["callsPerLayer"], r["bytes"]) == workload]
        for implementation in ("nccl", "multimem"):
            points = sorted((r["freeSms"], r["overDefault"]) for r in rows if r["implementation"] == implementation and r["mode"] == "overlap")
            axis.plot(range(len(points)), [p[1] for p in points], color=COLORS[implementation], linewidth=2, marker="o", markersize=5,
                      label=("NCCL AllGather" if implementation == "nccl" else "multimem AllGather") + ", overlap")
            sequential = next(r for r in rows if r["implementation"] == implementation and r["mode"] == "sequential")
            axis.scatter([len(points) - 0.4 + (0.2 if implementation == "multimem" else 0)], [sequential["overDefault"]], marker="D", s=28, color=COLORS[implementation],
                         edgecolor="white", linewidth=0.8, zorder=3, label=("NCCL" if implementation == "nccl" else "multimem") + ", AllGathers first then compute")
        axis.axhline(1.0, color=TEXT, linewidth=0.8)
        axis.set_xticks(list(range(len(FREE))) + [len(FREE) - 0.3])
        axis.set_xticklabels([str(k) for k in FREE] + ["seq."])
        axis.set_ylim(0, 1.5)
        axis.set_title(f"{kernels} × {KIND[kind]} + {calls} × {size >> 20} MiB AllGather", fontsize=8, color=TEXT)
        axis.set_xlabel("SMs left free for the collectives", fontsize=7, color=TEXT)
        styleAxis(axis)
    for axis in axes[:, 0]:
        axis.set_ylabel("Step time / default\n(default: NCCL, overlap, 0 free)", fontsize=8, color=TEXT)
    flat[-1].axis("off")
    handles, labels = flat[0].get_legend_handles_labels()
    flat[-1].legend(handles, labels, fontsize=8, frameon=False, loc="center")
    figure.suptitle("Chains of AllGathers issued while compute runs: step time against the SMs left free (measured, medians of 3 launches)", fontsize=10, color=TEXT)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "chain_loop.png"), dpi=150)

    # Figure 2: profiles
    figure, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    kindColors = {"gemm_square": "#257de0", "attention": "#00b894", "gemm_long": "#f47230"}
    for kind in KIND:
        axes[0].plot(range(len(FREE)), [compute[(kind, k)] / compute[(kind, 0)] for k in FREE], color=kindColors[kind], linewidth=2, marker="o", markersize=5,
                     label=f"{KIND[kind]} ({compute[(kind, 0)]:.2f} ms on 132 SMs)")
    axes[0].set_ylim(0, 1.6)
    axes[0].set_ylabel("Time per kernel / time on 132 SMs", fontsize=8, color=TEXT)
    axes[0].set_title("Compute alone", fontsize=9, color=TEXT)
    axes[0].legend(fontsize=6, frameon=False, loc="lower right")
    for axis, kind in zip(axes[1:], KIND):
        for implementation in ("nccl", "multimem"):
            for size, lineStyle in zip(sorted({k[1] for k in alone}), ("-", "--", ":")):
                axis.plot(range(len(FREE)), [during[(implementation, size, kind, k)] for k in FREE], color=COLORS[implementation], linestyle=lineStyle, linewidth=2,
                          marker="o", markersize=4, label=f"{'NCCL' if implementation == 'nccl' else 'multimem'} {size >> 20} MiB (alone {alone[(implementation, size)]:.2f} ms)")
        axis.set_ylim(0, max(during[(i, s, kind, k)] for i in COLORS for s in {k[1] for k in alone} for k in FREE) * 1.15)
        axis.set_ylabel("AllGather time per call (ms)", fontsize=8, color=TEXT)
        axis.set_title(f"AllGather while {KIND[kind]} kernels run", fontsize=9, color=TEXT)
        axis.legend(fontsize=6, frameon=False)
    for axis in axes:
        axis.set_xticks(range(len(FREE)))
        axis.set_xticklabels([str(k) for k in FREE])
        axis.set_xlabel("SMs left free", fontsize=8, color=TEXT)
        styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "chain_profiles.png"), dpi=150)


if __name__ == "__main__":
    main()
