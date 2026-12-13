"""Print the result tables of the plan 06 report as Markdown, from the summaries written by make_figures.py."""
import json

NAMES = {"ag": "multicast store", "rs": "load-reduce", "p2p": "plain stores", "p2pld": "plain loads"}
pairs = json.load(open("results/2026-12-04/pairs_summary.json"))
print("PAIRS")
print("| Roles | Rates at 32 CTAs per role (GB/s) | Rates at 64 CTAs per role (GB/s) | Busiest port (model) | Modelled wire load ÷ 420 GB/s (32 / 64 CTAs) | Raw link rate out / in, GPU 0 (GB/s, 32 CTAs) | Data link rate out / in (GB/s, 32 CTAs) |")
print("|---|---|---|---|---|---|---|")
byName = {}
for row in pairs:
    name, ctas = row["case"].rsplit("_c", 1)
    byName.setdefault(name, {})[int(ctas)] = row
for name, rows in byName.items():
    label = NAMES[name[:-6]] + " alone" if name.endswith("_alone") else " + ".join(NAMES[p] for p in name.split("+"))
    def rates(row):
        return ", ".join(f"{r['rateGBs']:.1f}" for r in row["roles"])
    a, b = rows[32], rows.get(64)
    print(f"| {label} | {rates(a)} | {rates(b) if b else ''} | {a['busiestPort']} | {a['modelWireLoadOverCeiling']:.2f} / {b['modelWireLoadOverCeiling']:.2f} | "
          f"{a['rawRateGBs']['out']:.0f} / {a['rawRateGBs']['in']:.0f} | {a['dataRateGBs']['out']:.0f} / {a['dataRateGBs']['in']:.0f} |")

placement = json.load(open("results/2026-12-04/placement_summary.json"))
where = {"into_members": "from GPUs 4–7 into the team", "from_members": "from the team to GPUs 4–7", "outsiders_only": "among GPUs 4–7 (control)",
         "between_members": "among the team's GPUs"}
alone = {row["case"]: row["roles"][0]["rateGBs"] for row in placement if row["case"].endswith("_alone")}
print("\nPLACEMENT")
print("| Multimem role on team {0,1,2,3} | Plain stores | Multimem rate (GB/s), alone → together | Plain-store rate (GB/s), alone → together | Ports the plain stores use, and their other traffic |")
print("|---|---|---|---|---|")
notes = {("rs", "into_members"): "Team ingress (holds only read requests and 1/4 of the sums); team egress is full of read replies",
         ("rs", "from_members"): "Team egress, shared with read replies",
         ("rs", "outsiders_only"): "None of the team's ports",
         ("rs", "between_members"): "Team egress (shared with read replies) and team ingress",
         ("ag", "into_members"): "Team ingress, shared with multicast writes",
         ("ag", "from_members"): "Team egress (holds only 1/4 of the stores and write responses); team ingress is full of multicast writes",
         ("ag", "outsiders_only"): "None of the team's ports",
         ("ag", "between_members"): "Team ingress (shared with multicast writes) and team egress"}
for row in placement:
    if "+p2p_" not in row["case"]:
        continue
    team, place = row["case"].split("_team4+p2p_")
    multimem = next(r for r in row["roles"] if r["op"] == team)
    plain = next(r for r in row["roles"] if r["op"] == "p2p")
    print(f"| {NAMES[team]} | {where[place]} | {alone[team + '_team4_alone']:.0f} → {multimem['rateGBs']:.0f} | {alone['p2p_' + place + '_alone']:.0f} → {plain['rateGBs']:.0f} | {notes[(team, place)]} |")
