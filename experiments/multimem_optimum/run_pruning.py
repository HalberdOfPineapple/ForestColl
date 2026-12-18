"""E1.5 rerun: ForestColl's own trees with in-switch pruning, for 1 to 10 trees per root and ForestColl's best number.

Trees come from ForestColl's unmodified optimal_pipeline_spanning_trees. Three versions of every tree are charged:
- "unpruned": every transfer of the tree is a plain transfer.
- "pruned": section 5.6 of the paper. Where a tree sends through one NVSwitch more than once, the transfers become one
  multicast store (H100: written to the whole server, sender included). A single transfer stays a plain transfer.
- "prunedExtended": not in the paper, stronger. In every server where the pruned tree has a multicast, the first GPU that
  has the data issues it, and all other transfers of the tree into that server, NIC transfers included, are removed.
- "prunedExtendedEven": the same, if the loads could also be spread evenly over the GPUs of each server. No schedule is
  built for this; it is the most that any choice of the remaining transfers could give, an optimistic value.
ReduceScatter uses the same trees reversed, with load-reduce in place of multicast. Both collectives run at the same
time, so their wire bytes add up on every port.

ForestColl's trees depend on Python's hash seed (iteration order of sets), so the 2-server cases run with three seeds.
Usage: python run_pruning.py OUTPUT.jsonl [--workers 2]        (needs networkx and SciPy, no GPU)
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from hyperarc_lp import COSTS  # noqa: E402

PORTS = ("nvl_out", "nvl_in", "nic_out", "nic_in")
TREE_COUNTS = list(range(1, 11)) + [None]  # None: the number of trees per root that ForestColl's search finds
SECONDS_LIMIT = 2400


def allCases():
    cases = []
    for costModel, nvlink, nics in (("ideal", 478.0, (50.0, 100.0)), ("measured", 420.0, (46.0, 92.0))):
        for nic in nics:
            for serverCount, seeds in ((2, 3), (4, 1)):
                for treeCount in TREE_COUNTS:
                    cases += [dict(cost=costModel, nvlink=nvlink, nic=nic, servers=[8] * serverCount, fixedTreeCount=treeCount, seed=seed)
                              for seed in range(seeds)]
    for nic in (50.0, 100.0):
        for small in (7, 6, 4):
            for treeCount in TREE_COUNTS:
                cases.append(dict(cost="ideal", nvlink=478.0, nic=nic, servers=[8, small], fixedTreeCount=treeCount, seed=0))
    return sorted(cases, key=lambda case: sum(case["servers"]))  # the slow 4-server cases last


def forestCollTrees(case):
    """Returns (trees per root, [(root, share of the root's data, [(sender, receiver, network)])])."""
    import networkx as nx
    from pipeline_allgather import optimal_pipeline_spanning_trees
    nvlinkCapacity = case["nvlink"] / COSTS[case["cost"]]["unicastOut"]
    graph = nx.DiGraph()
    gpus = [(server, "GPU", index) for server, size in enumerate(case["servers"]) for index in range(size)]
    for gpu in gpus:
        for switch, capacity in (((gpu[0], "NVS", 0), nvlinkCapacity), ((-1, "IB", 0), case["nic"])):
            graph.add_edge(gpu, switch, capacity=capacity)
            graph.add_edge(switch, gpu, capacity=capacity)
    with contextlib.redirect_stdout(io.StringIO()):
        (_, treesPerRoot), (trees, copies) = optimal_pipeline_spanning_trees(graph, compute_nodes=gpus, fixed_K=case["fixedTreeCount"])
    result = []
    for (root, index), paths in trees.items():
        transfers = []
        for path in paths:
            # a path GPU -> switch -> GPU (-> switch -> GPU ...) is a chain of transfers between GPUs
            for position in range(0, len(path), 2):
                sender, switch = path[position]
                receiver = path[position + 1][1]
                assert path[position + 1][0] == switch and sender[1] == "GPU" and receiver[1] == "GPU"
                transfers.append((sender, receiver, "nvl" if switch[1] == "NVS" else "nic"))
        result.append((root, copies[root, index] / treesPerRoot, transfers))
    return treesPerRoot, gpus, result


def treeOperations(root, transfers, gpus, version):
    """Operations of one broadcast tree in an order in which every sender already has the data.
    Returns a list of ("plain", sender, receiver, network) or ("multicast", issuer); checks that every GPU is reached."""
    membersOf = {}
    for gpu in gpus:
        membersOf.setdefault(gpu[0], []).append(gpu)
    nvlinkTransfers = {}
    for _, receiver, network in transfers:
        if network == "nvl":
            nvlinkTransfers[receiver[0]] = nvlinkTransfers.get(receiver[0], 0) + 1
    multicastServers = set() if version == "unpruned" else {server for server, count in nvlinkTransfers.items() if count > 1}
    operations = []
    hasData = {root}
    written = set()  # servers already written by this tree's multicast
    pending = list(transfers)

    def writeServer(issuer):
        operations.append(("multicast", issuer))
        written.add(issuer[0])
        hasData.update(membersOf[issuer[0]])

    if version == "prunedExtended" and root[0] in multicastServers:
        writeServer(root)
    while pending:
        waiting = []
        for sender, receiver, network in pending:
            server = receiver[0]
            if network == "nvl" and server in multicastServers:
                if server in written:
                    continue
                if sender in hasData:
                    writeServer(sender)
                    continue
            elif version == "prunedExtended" and network == "nic" and server in written:
                continue
            elif sender in hasData:
                operations.append(("plain", sender, receiver, network))
                hasData.add(receiver)
                if version == "prunedExtended" and server in multicastServers:
                    writeServer(receiver)
                continue
            waiting.append((sender, receiver, network))
        assert len(waiting) < len(pending), "tree cannot be ordered"
        pending = waiting
    assert hasData == set(gpus), "a GPU is not reached"
    return operations


def addLoads(loads, operations, share, gpus, cost, reduction):
    """Adds wire bytes per port. A reduction tree is the broadcast tree reversed: senders and receivers swap."""
    def add(gpu, port, value):
        loads[(gpu, port)] = loads.get((gpu, port), 0.0) + value * share
    for operation in operations:
        if operation[0] == "plain":
            _, sender, receiver, network = operation
            if reduction:
                sender, receiver = receiver, sender
            add(sender, f"{network}_out", cost["unicastOut"] if network == "nvl" else 1.0)
            add(receiver, f"{network}_in", cost["unicastIn"] if network == "nvl" else 1.0)
            continue
        issuer = operation[1]
        add(issuer, "nvl_in" if reduction else "nvl_out", cost["lrIssuerIn"] if reduction else cost["mcIssuerOut"])
        if reduction:
            add(issuer, "nvl_out", cost["lrIssuerOut"])
        for member in gpus:
            if member[0] == issuer[0]:
                add(member, "nvl_out", cost["lrMemberOut"] if reduction else cost["mcMemberOut"])
                add(member, "nvl_in", cost["lrMemberIn"] if reduction else cost["mcMemberIn"])


def evaluate(case):
    startTime = time.time()
    treesPerRoot, gpus, trees = forestCollTrees(case)
    cost = COSTS[case["cost"]]
    row = dict(case, treesPerRoot=treesPerRoot, algBandwidth={})
    for version in ("unpruned", "pruned", "prunedExtended"):
        loads = {}
        for root, shareOfRoot, transfers in trees:
            operations = treeOperations(root, transfers, gpus, version)
            for reduction in (False, True):
                addLoads(loads, operations, shareOfRoot / len(gpus), gpus, cost, reduction)
        portSeconds = {key: load / (case["nvlink"] if key[1].startswith("nvl") else case["nic"]) for key, load in loads.items()}
        row["algBandwidth"][version] = 1.0 / max(portSeconds.values())
        if version == "prunedExtended":
            serverMeans = [sum(portSeconds.get(((server, "GPU", index), port), 0.0) for index in range(size)) / size
                           for server, size in enumerate(case["servers"]) for port in PORTS]
            row["algBandwidth"]["prunedExtendedEven"] = 1.0 / max(serverMeans)
    row["seconds"] = round(time.time() - startTime, 1)
    return row


def runOne(case):
    environment = dict(os.environ, PYTHONHASHSEED=str(case["seed"]), OMP_NUM_THREADS="1")
    try:
        done = subprocess.run([sys.executable, os.path.abspath(__file__), "--case", json.dumps(case)], env=environment, capture_output=True,
                              text=True, timeout=SECONDS_LIMIT)
    except subprocess.TimeoutExpired:
        return dict(case, status=f"stopped after {SECONDS_LIMIT} s")
    if done.returncode:
        return dict(case, status="failed: " + done.stderr.strip().splitlines()[-1][:200])
    return dict(json.loads(done.stdout), status="ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case", help="evaluate one case given as JSON and print the result")
    arguments = parser.parse_args()
    if arguments.case:
        print(json.dumps(evaluate(json.loads(arguments.case))))
        return
    cases = allCases()
    with open(arguments.output, "w") as output, ThreadPoolExecutor(arguments.workers) as pool:
        for row in pool.map(runOne, cases):
            output.write(json.dumps(row) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
