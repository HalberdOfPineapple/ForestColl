"""E4.2 and E4.4: roles on overlapping teams in one process.

Layout TP4 x DP2: TP teams {0,1,2,3}, {4,5,6,7}; DP teams {0,4}, {1,5}, {2,6}, {3,7}.
Layout 4 x 4:     A teams {0,1,2,3}, {4,5,6,7}; B teams {0,1,4,5}, {2,3,6,7}.
A ring AllGather or ReduceScatter of a team of g is represented by plain stores of (g - 1)/g of the payload to
the next GPU of the team's ring: the same bytes per port direction as NCCL's Ring.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from run_cases import runCases

C = "ctas=32"


def teams(role, groups, extra=C):
    return ";".join(f"{role}:{','.join(map(str, group))}:{extra}" for group in groups)


TP = [[0, 1, 2, 3], [4, 5, 6, 7]]
DP = [[0, 4], [1, 5], [2, 6], [3, 7]]
B = [[0, 1, 4, 5], [2, 3, 6, 7]]
DP_SWAP = f"p2p:0,4,1,5,2,6,3,7:dst=4,0,5,1,6,2,7,3:{C}"                      # each DP pair exchanges 1 GiB (AllReduce of 2 by unicast)
RING_TP = f"p2p:0,1,2,3,4,5,6,7:dst=1,2,3,0,5,6,7,4:{C}:mib=768"              # ring step inside each TP / A team, 3/4 of the payload
RING_B = f"p2p:0,4,1,5,2,6,3,7:dst=4,1,5,0,6,3,7,2:{C}:mib=768"               # ring step inside each B team

solo = [("tp_ag", teams("ag", TP)), ("tp_rs", teams("rs", TP)), ("tp_far", teams("far", TP, "ctas=8")),
        ("dp_swap", DP_SWAP), ("dp_ag", teams("ag", DP)), ("dp_rs", teams("rs", DP)), ("dp_far", teams("far", DP, "ctas=8")),
        ("b_rs", teams("rs", B)), ("b_ag", teams("ag", B)), ("ring_tp", RING_TP), ("ring_b", RING_B)]
soloSpec = dict(solo)
pairs = [("tp_ag", "dp_swap"), ("tp_rs", "dp_swap"), ("tp_far", "dp_swap"), ("tp_far", "dp_far"), ("tp_ag", "dp_rs"), ("tp_ag", "dp_ag"),
         ("tp_rs", "dp_ag"),
         # 4 x 4 layout: joint plan (multimem both) against independent templates (ring both)
         ("tp_ag", "b_rs"), ("ring_tp", "ring_b"), ("tp_ag", "b_ag"), ("tp_rs", "b_rs")]
cases = [(name + "_alone", [spec]) for name, spec in solo]
cases += [(f"{first}+{second}", [soloSpec[first] + ";" + soloSpec[second]]) for first, second in pairs]
runCases(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "2026-12-04", "groups.jsonl"), cases, repeats=2)
