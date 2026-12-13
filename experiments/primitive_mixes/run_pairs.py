"""E6.1: every pair of roles as separate kernels on the team of 8, plus each role alone.
E6.2 (second argument "placement"): plain stores placed relative to a load-reduce or multicast team {0,1,2,3}."""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from run_cases import runCases

ALL = "0,1,2,3,4,5,6,7"
NEXT = "1,2,3,4,5,6,7,0"
PREVIOUS = "7,0,1,2,3,4,5,6"
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "2026-12-04")


def roleSpec(role, ctas, second=False):
    # the second copy of a plain role uses the other neighbour, so that the pair loads different peers' buffers
    if role == "p2p":
        return f"p2p:{ALL}:dst={PREVIOUS if second else NEXT}:ctas={ctas}"
    if role == "p2pld":
        return f"p2pld:{ALL}:dst={PREVIOUS if second else NEXT}:ctas={ctas}"
    return f"{role}:{ALL}:ctas={ctas}"


def pairCases(ctas):
    roles = ["ag", "rs", "p2p", "p2pld"]
    cases = [(f"{role}_alone_c{ctas}", [roleSpec(role, ctas)]) for role in roles]
    for first, second in itertools.combinations_with_replacement(roles, 2):
        cases.append((f"{first}+{second}_c{ctas}", [roleSpec(first, ctas) + ";" + roleSpec(second, ctas, second=True)]))
    return cases


def placementCases(ctas):
    cases = []
    stores = {"into_members": "p2p:4,5,6,7:dst=0,1,2,3", "from_members": "p2p:0,1,2,3:dst=4,5,6,7",
              "outsiders_only": "p2p:4,5,6,7:dst=5,6,7,4", "between_members": "p2p:0,1,2,3:dst=1,2,3,0"}
    for name, spec in stores.items():
        cases.append((f"p2p_{name}_alone", [f"{spec}:ctas={ctas}"]))
    for team in ("rs", "ag"):
        cases.append((f"{team}_team4_alone", [f"{team}:0,1,2,3:ctas={ctas}"]))
        for name, spec in stores.items():
            cases.append((f"{team}_team4+p2p_{name}", [f"{team}:0,1,2,3:ctas={ctas};{spec}:ctas={ctas}"]))
    return cases


def loadPlacementCases(ctas):
    """Added after the store placements: the same test with plain loads (data flows from the partner to the loader)."""
    cases = []
    loads = {"outsiders_load_from_members": "p2pld:4,5,6,7:dst=0,1,2,3", "members_load_from_outsiders": "p2pld:0,1,2,3:dst=4,5,6,7"}
    for name, spec in loads.items():
        cases.append((f"p2pld_{name}_alone", [f"{spec}:ctas={ctas}"]))
    for team in ("rs", "ag"):
        for name, spec in loads.items():
            cases.append((f"{team}_team4+p2pld_{name}", [f"{team}:0,1,2,3:ctas={ctas};{spec}:ctas={ctas}"]))
    return cases


if __name__ == "__main__":
    what = sys.argv[1]
    ctas = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    if what == "pairs":
        runCases(os.path.join(RESULTS, "pairs.jsonl"), pairCases(ctas), repeats=2)
    elif what == "placement_loads":
        runCases(os.path.join(RESULTS, "placement_loads.jsonl"), loadPlacementCases(ctas), repeats=2)
    else:
        runCases(os.path.join(RESULTS, "placement.jsonl"), placementCases(ctas), repeats=2)
