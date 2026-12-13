"""E4.0: two teams of 4 sharing GPU 0, in one process and in two processes."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from run_cases import runCases

cases = []
for role in ("ag", "rs"):
    a, b = f"{role}:0,1,2,3", f"{role}:0,4,5,6"
    cases += [(f"{role}_teamA_alone", [a]), (f"{role}_teamB_alone", [b]),
              (f"{role}_one_process", [a + ";" + b]), (f"{role}_two_processes", [a, b])]
runCases(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "2026-12-04", "shared_gpu.jsonl"), cases, repeats=2)
