"""Figures and tables for plan 04 from results/2026-12-04."""
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from analyze_cases import summarize  # noqa: E402
from case_figure import caseFigure, plt, TEXT, GRID  # noqa: E402

RESULTS = os.path.join(HERE, "results", "2026-12-04")
FIGURES = os.path.join(RESULTS, "figures")
os.makedirs(FIGURES, exist_ok=True)
LABEL = {"tp_ag": "multicast store on TP teams of 4", "tp_rs": "load-reduce on TP teams of 4", "tp_far": "fused two-shot AllReduce on TP teams of 4",
         "dp_swap": "plain stores between DP pairs (AllReduce of 2 by unicast)", "dp_ag": "multicast store on DP teams of 2",
         "dp_rs": "load-reduce on DP teams of 2", "dp_far": "fused two-shot AllReduce on DP teams of 2",
         "b_rs": "load-reduce on B teams of 4", "b_ag": "multicast store on B teams of 4",
         "ring_tp": "ring step in TP teams (3/4 GiB plain stores)", "ring_b": "ring step in B teams (3/4 GiB plain stores)"}


SHORT = {"tp_ag": "multicast store (TP teams)", "tp_rs": "load-reduce (TP teams)", "tp_far": "fused two-shot AllReduce (TP teams)",
         "ring_tp": "ring step (TP teams)"}


def label(case):
    if case.endswith("_alone"):
        return LABEL[case[:-6]] + ", alone"
    first, second = case.split("+")
    return SHORT[first] + " + " + LABEL[second]


def styleAxis(axis):
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT, labelsize=7)


# shared GPU, one or two processes
if os.path.exists(os.path.join(RESULTS, "shared_gpu.jsonl")):
    rows = summarize(os.path.join(RESULTS, "shared_gpu.jsonl"))
    json.dump(rows, open(os.path.join(RESULTS, "shared_gpu_summary.json"), "w"), indent=1)
    names = {"ag": "multicast store", "rs": "load-reduce"}
    labels = [names[r["case"][:2]] + ": " + r["case"][3:].replace("_", " ").replace("teamA", "team {0,1,2,3}").replace("teamB", "team {0,4,5,6}") for r in rows]
    caseFigure(rows, labels, "Two teams of 4 sharing GPU 0: one process or two (32 CTAs x 512 threads/CTA, 1 GiB)", os.path.join(FIGURES, "shared_gpu.png"))

# overlapping teams
if os.path.exists(os.path.join(RESULTS, "groups.jsonl")):
    rows = summarize(os.path.join(RESULTS, "groups.jsonl"))
    json.dump(rows, open(os.path.join(RESULTS, "groups_summary.json"), "w"), indent=1)
    caseFigure(rows, [label(r["case"]) for r in rows], "Roles on overlapping teams in one process (1 GiB per role unless noted, 32 CTAs x 512 threads/CTA; fused: 8 CTAs)",
               os.path.join(FIGURES, "groups.png"))

# NCCL groups
if os.path.exists(os.path.join(RESULTS, "nccl_groups.jsonl")):
    grouped = defaultdict(list)
    for line in open(os.path.join(RESULTS, "nccl_groups.jsonl")):
        row = json.loads(line)
        grouped[(row["case"], row["bytes"])].append(row["msPerCall"])
    med = {key: statistics.median(value) for key, value in grouped.items()}
    sizes = sorted({size for _, size in med})
    figure, axis = plt.subplots(figsize=(7, 3.6))
    pairs = (("tp_allreduce", "dp_allreduce", "TP AllReduce with DP AllReduce", "#257de0"),
             ("tp_allgather", "dp_reducescatter", "TP AllGather with DP ReduceScatter", "#f47230"))
    for index, (first, second, title, color) in enumerate(pairs):
        for position, size in enumerate(sizes):
            ratio = med[(first + "+" + second, size)] / (med[(first, size)] + med[(second, size)])
            x = position + (index - 0.5) * 0.38
            axis.bar(x, ratio, width=0.36, color=color, label=title if position == 0 else None)
            axis.annotate(f"{ratio:.2f}", (x, ratio), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=TEXT)
    axis.axhline(1.0, color=TEXT, linewidth=0.8)
    axis.set_xticks(range(len(sizes)))
    axis.set_xticklabels([f"{size >> 20} MiB" for size in sizes])
    axis.set_ylim(0, 1.3)
    axis.set_xlabel("Size per GPU", fontsize=8, color=TEXT)
    axis.set_ylabel("Time with both at the same time /\n(TP alone + DP alone)", fontsize=8, color=TEXT)
    axis.set_title("NCCL, TP groups of 4 and DP groups of 2 at the same time (1.0 = no better than one after the other)", fontsize=8, color=TEXT)
    axis.legend(fontsize=7, frameon=False, loc="upper left")
    styleAxis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(FIGURES, "nccl_groups.png"), dpi=150)
    json.dump({f"{case}|{size}": value for (case, size), value in med.items()}, open(os.path.join(RESULTS, "nccl_groups_summary.json"), "w"), indent=1)
    print("wrote nccl_groups.png")

# joint plan gain against group sizes
rows = [json.loads(line) for line in open(os.path.join(RESULTS, "joint_plan_sizes.jsonl"))]
figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
colors = {2: "#9c9c9c", 4: "#f47230", 8: "#257de0", 16: "#00b894"}
for axis, costs in zip(axes, ("ideal", "measured")):
    for first in (2, 4, 8, 16):
        points = sorted((r["secondGroup"], r["gain"]) for r in rows if r["costs"] == costs and r["set"] == "allgather + reducescatter" and r["firstGroup"] == first)
        axis.plot([p[0] for p in points], [p[1] for p in points], color=colors[first], linewidth=2, marker="o", markersize=4, label=f"allgather group of {first}")
    axis.set_xscale("log", base=2)
    axis.set_xticks([2, 4, 8, 16])
    axis.set_xticklabels(["2", "4", "8", "16"])
    axis.set_ylim(0, 2)
    axis.axhline(1.0, color=TEXT, linewidth=0.8)
    axis.set_xlabel("Size of the group running the reduce-scatter", fontsize=8, color=TEXT)
    axis.set_title(f"{costs} costs", fontsize=9, color=TEXT)
    styleAxis(axis)
axes[0].set_ylabel("Predicted speedup of the joint plan\nover each group's best-alone choice", fontsize=8, color=TEXT)
axes[0].legend(fontsize=7, frameon=False, loc="lower right")
figure.suptitle("Model: an allgather in one group overlapping a reduce-scatter in another, equal sizes, every GPU in both groups", fontsize=9, color=TEXT)
figure.tight_layout()
figure.savefig(os.path.join(FIGURES, "joint_plan_sizes.png"), dpi=150)
print("wrote joint_plan_sizes.png")
