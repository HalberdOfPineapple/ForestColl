"""Figures for plan 06 from results/2026-12-04/*.jsonl."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from analyze_cases import summarize  # noqa: E402
from case_figure import caseFigure  # noqa: E402

RESULTS = os.path.join(HERE, "results", "2026-12-04")
FIGURES = os.path.join(RESULTS, "figures")
os.makedirs(FIGURES, exist_ok=True)
NAMES = {"ag": "multicast store", "rs": "load-reduce", "p2p": "plain stores", "p2pld": "plain loads"}

pairRows = summarize(os.path.join(RESULTS, "pairs.jsonl"))
json.dump(pairRows, open(os.path.join(RESULTS, "pairs_summary.json"), "w"), indent=1)
for ctas in (32, 64):
    rows = [row for row in pairRows if row["case"].endswith(f"_c{ctas}")]
    if not rows:
        continue
    labels = []
    for row in rows:
        name = row["case"][: -len(f"_c{ctas}")]
        labels.append(NAMES[name[:-6]] + " alone" if name.endswith("_alone") else " + ".join(NAMES[part] for part in name.split("+")))
    caseFigure(rows, labels, f"Pairs of roles as separate kernels on 8 GPUs, {ctas} CTAs x 512 threads/CTA per role, 1 GiB per role",
               os.path.join(FIGURES, f"pairs_c{ctas}.png"))

placementRows = summarize(os.path.join(RESULTS, "placement.jsonl"))
json.dump(placementRows, open(os.path.join(RESULTS, "placement_summary.json"), "w"), indent=1)
where = {"into_members": "plain stores from GPUs 4-7 into the team", "from_members": "plain stores from the team to GPUs 4-7",
         "outsiders_only": "plain stores among GPUs 4-7 (control)", "between_members": "plain stores among the team"}
labels = []
for row in placementRows:
    case = row["case"]
    if case.startswith("p2p_"):
        labels.append(where[case[4:-6]] + ", alone")
    elif case.endswith("_alone"):
        labels.append(NAMES[case[:2]] + " on team {0,1,2,3}, alone")
    else:
        labels.append(NAMES[case[:2]] + " team + " + where[case.split("+p2p_")[1]])
caseFigure(placementRows, labels, "Plain stores placed relative to a multimem team {0,1,2,3}; 32 CTAs x 512 threads/CTA per role, 1 GiB",
           os.path.join(FIGURES, "placement.png"))

# plain-load placement (E6.4)
loadRows = summarize(os.path.join(RESULTS, "placement_loads.jsonl"))
json.dump(loadRows, open(os.path.join(RESULTS, "placement_loads_summary.json"), "w"), indent=1)
loadNames = {"p2pld_outsiders_load_from_members_alone": "GPUs 4-7 load from the team's GPUs, alone", "p2pld_members_load_from_outsiders_alone": "the team's GPUs load from GPUs 4-7, alone",
             "rs_team4+p2pld_outsiders_load_from_members": "load-reduce team + GPUs 4-7 load from the team", "rs_team4+p2pld_members_load_from_outsiders": "load-reduce team + team loads from GPUs 4-7",
             "ag_team4+p2pld_outsiders_load_from_members": "multicast-store team + GPUs 4-7 load from the team", "ag_team4+p2pld_members_load_from_outsiders": "multicast-store team + team loads from GPUs 4-7"}
caseFigure(loadRows, [loadNames[r["case"]] for r in loadRows], "Plain loads placed relative to a multimem team {0,1,2,3}; 32 CTAs x 512 threads/CTA per role, 1 GiB",
           os.path.join(FIGURES, "placement_loads.png"))
