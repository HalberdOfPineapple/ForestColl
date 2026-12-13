"""Shared figure for mcmulti case summaries (from analyze_cases.summarize):
left, the rate of every role in each case; right, the modelled wire load of the busiest port over the 420 GB/s ceiling."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#2b2b2b"
GRID = "#d9d9d9"
ROLE_COLORS = {"ag": "#257de0", "rs": "#00b894", "far": "#f2a600", "p2p": "#f47230", "p2pld": "#ee7fac"}
ROLE_NAMES = {"ag": "multicast store (AllGather role)", "rs": "load-reduce (ReduceScatter role)", "far": "fused two-shot AllReduce",
              "p2p": "plain stores to a peer", "p2pld": "plain loads from a peer"}


def style(axis):
    axis.grid(True, axis="x", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT, labelsize=7)


def caseFigure(rows, labels, title, path, rateLimit=420):
    """rows: summaries in display order; labels: one text per row."""
    height = max(3.0, 0.42 * len(rows) + 1.2)
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, height), gridspec_kw={"width_ratios": [3, 1.3]}, sharey=True)
    seen = set()
    for position, row in enumerate(rows):
        # one bar per role kind: roles of the same kind on several teams are shown by their median rate
        kinds = []
        seenKeys = []
        for role in row["roles"]:
            key = (role["op"], len(role["gpus"].split(",")))  # the same role on teams of another size is a separate bar
            if key not in seenKeys:
                seenKeys.append(key)
                kinds.append((role["op"], [r["rateGBs"] for r in row["roles"] if (r["op"], len(r["gpus"].split(","))) == key]))
        if len(kinds) == 1 and len(row["roles"]) > 1 and len({r["gpus"] for r in row["roles"]}) == 1:
            kinds = [(row["roles"][0]["op"], [r["rateGBs"]]) for r in row["roles"]]  # same role twice on the same GPUs: show both
        barHeight = 0.8 / len(kinds)
        for index, (op, rates) in enumerate(kinds):
            value = sorted(rates)[len(rates) // 2]
            y = position - 0.4 + barHeight * (index + 0.5)
            left.barh(y, value, height=barHeight * 0.9, color=ROLE_COLORS[op], label=ROLE_NAMES[op] if op not in seen else None)
            left.annotate(f"{value:.0f}", (value, y), textcoords="offset points", xytext=(3, 0), va="center", fontsize=6, color=TEXT)
            seen.add(op)
        right.barh(position, row["modelWireLoadOverCeiling"], height=0.6, color="#9c9c9c")
        right.annotate(f"{row['modelWireLoadOverCeiling']:.2f}", (row["modelWireLoadOverCeiling"], position), textcoords="offset points",
                       xytext=(3, 0), va="center", fontsize=6, color=TEXT)
    left.set_yticks(range(len(rows)))
    left.set_yticklabels(labels, fontsize=7)
    left.invert_yaxis()
    left.set_xlim(0, rateLimit)
    left.set_xlabel("Rate of each role (GB/s of its payload)", fontsize=8, color=TEXT)
    left.legend(fontsize=6, frameon=False, loc="lower right")
    right.set_xlim(0, 1.25)
    right.axvline(1.0, color=TEXT, linewidth=0.8)
    right.set_xlabel("Modelled wire load of the busiest port / 420 GB/s", fontsize=8, color=TEXT)
    style(left)
    style(right)
    figure.suptitle(title, fontsize=9, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    print("wrote", path)
