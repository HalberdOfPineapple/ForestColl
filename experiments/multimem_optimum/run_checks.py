"""E1.1 and E1.2: the program on one domain against closed forms, and with every team size allowed.
Writes results/2026-12-04/checks.jsonl."""
import json

from hyperarc_lp import Topology, solveCollective

with open("results/2026-12-04/checks.jsonl", "w") as output:
    for n in (2, 3, 4, 8):
        expected = {"none": 2 * (n - 1) / n, "h100": min(2 * (n - 1) / n, 1 + 1 / n), "self_excluding": 1.0}
        for semantics in ("none", "h100", "self_excluding"):
            value = solveCollective(Topology(1, n, 1.0, 0.0), "allreduce", semantics)["timePerByte"]
            output.write(json.dumps({"part": "closed_form", "n": n, "semantics": semantics, "collective": "allreduce",
                                     "timePerByte": value, "expected": expected[semantics]}) + "\n")
    for collective in ("allgather", "reducescatter"):
        for semantics in ("none", "h100"):
            value = solveCollective(Topology(1, 8, 1.0, 0.0), collective, semantics)["timePerByte"]
            output.write(json.dumps({"part": "closed_form", "n": 8, "semantics": semantics, "collective": collective,
                                     "timePerByte": value, "expected": 7 / 8}) + "\n")
    for n in (4, 5, 6, 8):
        result = solveCollective(Topology(1, n, 1.0, 0.0), "allreduce", "h100", list(range(1, n)))
        output.write(json.dumps({"part": "all_team_sizes", "n": n, "timePerByte": result["timePerByte"], "twoShot": 1 + 1 / n,
                                 "allocations": {k: v for k, v in result["allocations"].items() if v > 1e-6}}) + "\n")
print("ok")
