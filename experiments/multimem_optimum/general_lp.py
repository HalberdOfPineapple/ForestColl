"""Hyperarc linear program for heterogeneous topologies (no symmetry assumed).

Same model as hyperarc_lp.py, but with one capacity variable per arc, one
root rate x_v per GPU (AllReduce lets roots carry unequal shares, as in
ForestColl's Appendix G), and flow constraints for every target GPU.

Topology description (a dict):
  domains: list of {"gpus": n, "nvlink": B, "nic": b or [b per GPU], "multimem": bool}
  fabric:  scale-out network is non-blocking between all NICs.
Semantics: "none" (no in-switch operations) or "h100" (full-domain teams,
issuer included) applied to domains whose "multimem" is true.
"""
import itertools
import json
import math

from hyperarc_lp import LinearProgram


def expandTopology(description):
    gpus = []
    nvlinkCapacity = {}
    nicCapacity = {}
    multimemDomains = set()
    for domainIndex, domain in enumerate(description["domains"]):
        nics = domain["nic"] if isinstance(domain["nic"], list) else [domain["nic"]] * domain["gpus"]
        for index in range(domain["gpus"]):
            gpu = (domainIndex, index)
            gpus.append(gpu)
            nvlinkCapacity[gpu] = domain["nvlink"]
            nicCapacity[gpu] = nics[index]
        if domain.get("multimem"):
            multimemDomains.add(domainIndex)
    return gpus, nvlinkCapacity, nicCapacity, multimemDomains


def buildArcs(gpus, nicCapacity, multimemDomains, semantics):
    unicast = []  # (u, v, port) with port "nvl" or "nic"
    for source, destination in itertools.permutations(gpus, 2):
        if source[0] == destination[0]:
            unicast.append((source, destination, "nvl"))
        # The scale-out network joins all NICs, so two GPUs of one server can also exchange data through it.
        if nicCapacity[source] > 0 and nicCapacity[destination] > 0:
            unicast.append((source, destination, "nic"))
    hyperarcs = []  # (issuer, team without issuer)
    if semantics == "h100":
        for domainIndex in sorted(multimemDomains):
            members = [gpu for gpu in gpus if gpu[0] == domainIndex]
            if len(members) < 2:
                continue
            for issuer in members:
                hyperarcs.append((issuer, tuple(gpu for gpu in members if gpu != issuer)))
    return unicast, hyperarcs


def solve(description, collective="allreduce", semantics="h100"):
    gpus, nvlinkCapacity, nicCapacity, multimemDomains = expandTopology(description)
    unicast, hyperarcs = buildArcs(gpus, nicCapacity, multimemDomains, semantics)
    program = LinearProgram()
    useBroadcast = collective in ("allreduce", "allreduce_equal", "allgather")
    useReduce = collective in ("allreduce", "allreduce_equal", "reducescatter")
    equalRoots = collective != "allreduce"  # allreduce_equal: every GPU reduces and broadcasts an equal share

    if equalRoots:
        sharedRate = program.addVariable("x", objectiveCoefficient=len(gpus))
        rootRate = {gpu: sharedRate for gpu in gpus}
    else:
        rootRate = {gpu: program.addVariable(f"x_{gpu}", objectiveCoefficient=1.0) for gpu in gpus}
    kinds = ([("BC", "MC")] if useBroadcast else []) + ([("RE", "LR")] if useReduce else [])
    unicastVariable = {}
    hyperVariable = {}
    for unicastKind, hyperKind in kinds:
        for arcIndex, (source, destination, port) in enumerate(unicast):
            unicastVariable[(unicastKind, arcIndex)] = program.addVariable(f"c{unicastKind}_{arcIndex}")
        for hyperIndex in range(len(hyperarcs)):
            hyperVariable[(hyperKind, hyperIndex)] = program.addVariable(f"y{hyperKind}_{hyperIndex}")

    # Port constraints.
    portTerms = {}

    def addPort(gpu, port, variable):
        portTerms.setdefault((gpu, port), []).append((variable, 1.0))

    for unicastKind, hyperKind in kinds:
        for arcIndex, (source, destination, port) in enumerate(unicast):
            variable = unicastVariable[(unicastKind, arcIndex)]
            addPort(source, f"{port}_out", variable)
            addPort(destination, f"{port}_in", variable)
        for hyperIndex, (issuer, team) in enumerate(hyperarcs):
            variable = hyperVariable[(hyperKind, hyperIndex)]
            addPort(issuer, "nvl_out", variable)   # issuer pays both directions in either role
            addPort(issuer, "nvl_in", variable)
            for member in team:
                addPort(member, "nvl_in" if hyperKind == "MC" else "nvl_out", variable)
    for (gpu, port), terms in portTerms.items():
        limit = nvlinkCapacity[gpu] if port.startswith("nvl") else nicCapacity[gpu]
        program.addLessEqual(terms, limit)

    totalRate = [(rootRate[gpu], 1.0) for gpu in gpus] if not equalRoots else [(rootRate[gpus[0]], float(len(gpus)))]

    def addFlows(target, unicastKind, hyperKind, direction):
        edges = []
        for gpu in gpus:
            edges.append((("s",), gpu, rootRate[gpu]) if direction == "broadcast" else (gpu, ("s",), rootRate[gpu]))
        for arcIndex, (source, destination, port) in enumerate(unicast):
            edges.append((source, destination, unicastVariable[(unicastKind, arcIndex)]))
        for hyperIndex, (issuer, team) in enumerate(hyperarcs):
            gadget = ("h", hyperIndex)
            variable = hyperVariable[(hyperKind, hyperIndex)]
            if direction == "broadcast":
                edges.append((issuer, gadget, variable))
                edges.extend((gadget, member, variable) for member in team)
            else:
                edges.extend((member, gadget, variable) for member in team)
                edges.append((gadget, issuer, variable))
        start, end = ((("s",), target) if direction == "broadcast" else (target, ("s",)))
        nodeTerms = {}
        for edgeIndex, (tail, head, capacityVariable) in enumerate(edges):
            flow = program.addVariable(f"f_{target}_{direction}_{edgeIndex}")
            program.addLessEqual([(flow, 1.0), (capacityVariable, -1.0)], 0.0)
            nodeTerms.setdefault(tail, []).append((flow, 1.0))
            nodeTerms.setdefault(head, []).append((flow, -1.0))
        for node, terms in nodeTerms.items():
            if node == start:
                continue
            if node == end:
                program.addLessEqual(terms + totalRate, 0.0)
            else:
                program.addLessEqual(terms, 0.0)

    for target in gpus:
        if useBroadcast:
            addFlows(target, "BC", "MC", "broadcast")
        if useReduce:
            addFlows(target, "RE", "LR", "reduce")

    result = program.solve()
    if result.status != 0:
        return {"status": result.message}
    total = sum(result.x[rootRate[gpu]] for gpu in gpus) if not equalRoots else result.x[rootRate[gpus[0]]] * len(gpus)
    return {"status": "ok", "timePerByte": 1.0 / total, "algBandwidth": total,
            "rootRates": {str(gpu): round(float(result.x[rootRate[gpu]]), 4) for gpu in gpus}}


if __name__ == "__main__":
    single = {"domains": [{"gpus": 8, "nvlink": 1.0, "nic": 0, "multimem": True}]}
    for semantics in ("none", "h100"):
        print("one box", semantics, solve(single, "allreduce", semantics)["timePerByte"])
    two = {"domains": [{"gpus": 8, "nvlink": 478, "nic": 50, "multimem": True}] * 2}
    for semantics in ("none", "h100"):
        print("two boxes b=50", semantics, solve(two, "allreduce", semantics)["timePerByte"] * 1e3)
