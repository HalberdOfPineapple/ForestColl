"""Closed form under measured costs: hierarchical multimem trees and NIC-only
trees, with separate NIC-only shares for broadcast (sB) and reduction (sR),
chosen by a 3-variable linear program. Compared with the program's optimum
(results/2026-12-04/measured_cost.jsonl). Writes closed_form_measured.jsonl."""
import json

from scipy.optimize import linprog

from hyperarc_lp import COSTS


def twoShares(n, k, B, b):
    N = n * k
    c = COSTS["measured"]
    outB, inB = k * (c["mcIssuerOut"] + c["mcMemberOut"] * n), k * c["mcMemberIn"] * n            # broadcast tree: one multicast per domain
    outR, inR = k * (c["lrMemberOut"] * n + c["lrIssuerOut"]), k * (c["lrMemberIn"] * n + c["lrIssuerIn"])  # reduction tree: one load-reduce per domain
    nicH, nicF = (k - 1), (N - 1)
    rows = [[-outB, -outR, -B], [-inB, -inR, -B], [nicF - nicH, nicF - nicH, -b]]
    rhs = [-(outB + outR), -(inB + inR), -2 * nicH]
    result = linprog([0, 0, 1], A_ub=rows, b_ub=rhs, bounds=[(0, 1), (0, 1), (0, None)], method="highs")
    return result.x[2] / N, result.x[0], result.x[1]


with open("results/2026-12-09/closed_form_measured.jsonl", "w") as output:
    for line in open("results/2026-12-09/measured_cost.jsonl"):
        record = json.loads(line)
        if record.get("part") != "several_servers":
            continue
        time, shareBroadcast, shareReduction = twoShares(8, record["k"], 420.0, record["nic"])
        row = {"k": record["k"], "nicLine": record["nicLine"], "programAlgBW": 1 / record["lpH100"], "closedFormAlgBW": 1 / time,
               "shareBroadcast": shareBroadcast, "shareReduction": shareReduction}
        output.write(json.dumps(row) + "\n")
        print(json.dumps(row))
