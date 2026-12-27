"""Throughput-optimal AllReduce / AllGather / ReduceScatter with and without
in-switch multicast and reduction, as a linear program.

Model (extends ForestColl's Appendix G linear program):
- A schedule is a packing of broadcast out-trees and reduction in-trees, as in
  ForestColl. Each GPU v is the root of trees carrying x_v bytes/s.
- Arcs available to the trees:
    * unicast arcs between two GPUs, through the NVLink switch of their
      domain or through the scale-out fabric (NIC to NIC);
    * multicast hyperarcs (r -> team T): one multimem.st issued by r reaches
      every member of T. For tree connectivity the heads are T minus r;
    * reduction hyperarcs (team T -> r): one multimem.ld_reduce issued by r
      sums the members of T and delivers the sum to r.
- Each arc type uses port capacity per direction:
    unicast u->v: egress of u, ingress of v (NVLink or NIC port);
    multicast r->T: egress of r, ingress of every member of T;
    reduction T->r: egress of every member of T, ingress of r.
  Under "H100" semantics the issuer r must be in T (measured: an issuer
  without bound memory faults), so r pays for its own piece. Under
  "self_excluding" semantics T excludes r (hypothetical hardware).
- Feasibility of the tree packing is expressed with max-flow conditions, as in
  Appendix G: for every target t the flow from a super source s (arcs s->v of
  capacity x_v) to t is at least sum_v x_v in the broadcast network, and the
  flow from t to s is at least sum_v x_v in the reduction network. For
  ordinary arcs this is exact by Edmonds' theorem (as ForestColl uses). For
  hyperarcs with one tail and several heads no such theorem is known (Frank,
  Kiraly and Kriesell 2003 cover several tails and one head), and a
  counterexample exists for arbitrary teams (see README, Exactness), so the
  optimum of this program is an upper bound until trees are constructed.
  A hyperarc is a gadget node h with arcs r->h and h->m (each of capacity y),
  whose min cut equals the hyperarc's cut value.
- Topologies are vertex-transitive (k identical domains of n GPUs; a
  non-blocking or rail-only scale-out fabric). Averaging any optimal solution
  over the symmetry group keeps it feasible and optimal, so capacities are
  parameterized per orbit and only one target GPU needs flow constraints.

Outputs time per byte of payload: AllReduce time = M / sum_v x_v.
"""
import argparse
import itertools
import json
import math
from dataclasses import dataclass, field


@dataclass
class Topology:
    domainCount: int            # k
    gpusPerDomain: int          # n
    nvlinkPerDirection: float   # B, GB/s per GPU per direction
    nicPerDirection: float      # b, GB/s per GPU per direction (0 = no scale-out)
    fabric: str = "full"        # "full": non-blocking any-to-any; "rail": rail-only (GPU i to GPU i of other domains)

    @property
    def gpuCount(self):
        return self.domainCount * self.gpusPerDomain

    def gpus(self):
        return [(domain, index) for domain in range(self.domainCount) for index in range(self.gpusPerDomain)]


def unicastArcOrbits(topology):
    """Return {orbitName: list of (u, v)} for all unicast arcs."""
    orbits = {}
    for source, destination in itertools.permutations(topology.gpus(), 2):
        sameDomain = source[0] == destination[0]
        if sameDomain and topology.gpusPerDomain > 1:
            orbits.setdefault("nvl", []).append((source, destination))
        if topology.nicPerDirection <= 0 or topology.domainCount < 1:
            continue
        if topology.fabric == "full":
            if sameDomain:
                orbits.setdefault("nic_intra", []).append((source, destination))
            elif source[1] == destination[1]:
                orbits.setdefault("nic_rail", []).append((source, destination))
            else:
                orbits.setdefault("nic_cross", []).append((source, destination))
        elif topology.fabric == "rail":
            if not sameDomain and source[1] == destination[1]:
                orbits.setdefault("nic_rail", []).append((source, destination))
    return orbits


def hyperarcTeams(topology, semantics, teamSizes):
    """Return list of (orbitName, issuer, team) for multicast/reduction hyperarcs.

    semantics:
      "none"           no hyperarcs (ForestColl's model)
      "h100"           team contains the issuer; issuer pays for its own piece
      "self_excluding" team excludes the issuer
    teamSizes: number of GPUs in the team *other than the issuer* (None = n - 1).
    """
    if semantics == "none" or topology.gpusPerDomain < 2:
        return []
    n = topology.gpusPerDomain
    sizes = teamSizes or [n - 1]
    result = []
    for domain in range(topology.domainCount):
        for issuerIndex in range(n):
            others = [index for index in range(n) if index != issuerIndex]
            for otherCount in sizes:
                for chosen in itertools.combinations(others, otherCount):
                    team = tuple((domain, index) for index in chosen)
                    result.append((f"team{otherCount}", (domain, issuerIndex), team))
    return result


class LinearProgram:
    """Small helper to build a sparse LP: maximize c.x with A_ub x <= b_ub."""

    def __init__(self):
        self.variableNames = []
        self.objective = []
        self.rows = []
        self.cols = []
        self.values = []
        self.rightHandSides = []
        self.rowCount = 0

    def addVariable(self, name, objectiveCoefficient=0.0):
        self.variableNames.append(name)
        self.objective.append(objectiveCoefficient)
        return len(self.variableNames) - 1

    def addLessEqual(self, terms, rightHandSide):
        for variableIndex, coefficient in terms:
            self.rows.append(self.rowCount)
            self.cols.append(variableIndex)
            self.values.append(coefficient)
        self.rightHandSides.append(rightHandSide)
        self.rowCount += 1

    def solve(self):
        # The exact verifier also uses COSTS and needs no numerical solver.
        import numpy as np
        import scipy.sparse as sparse
        from scipy.optimize import linprog

        matrix = sparse.csr_matrix((self.values, (self.rows, self.cols)), shape=(self.rowCount, len(self.variableNames)))
        result = linprog(c=-np.array(self.objective), A_ub=matrix, b_ub=np.array(self.rightHandSides),
                         bounds=(0, None), method="highs")
        return result


def addFlowNetwork(program, topology, target, rootRate, unicastCapacity, hyperarcCapacity, hyperarcs, unicastOrbits,
                   direction, requiredFlow):
    """Add flow variables and constraints for one target.

    direction "broadcast": flow from super source s to target, arcs as given.
    direction "reduce":    flow from target to s, every arc reversed in meaning:
                           unicast u->v carries partial sums from u to v;
                           reduction hyperarc team -> issuer.
    Implemented uniformly as flow from `start` to `end` on a directed network.
    """
    gpus = topology.gpus()
    edges = []  # (tail, head, capacityTerms) where capacityTerms is list of (var, coef)
    sourceNode = ("s",)
    for gpu in gpus:
        if direction == "broadcast":
            edges.append((sourceNode, gpu, [(rootRate, 1.0)]))
        else:
            edges.append((gpu, sourceNode, [(rootRate, 1.0)]))
    for orbitName, arcs in unicastOrbits.items():
        for source, destination in arcs:
            edges.append((source, destination, [(unicastCapacity[orbitName], 1.0)]))
    for hyperIndex, (orbitName, issuer, team) in enumerate(hyperarcs):
        gadget = ("h", hyperIndex)
        variable = hyperarcCapacity[orbitName]
        if direction == "broadcast":
            edges.append((issuer, gadget, [(variable, 1.0)]))
            for member in team:
                edges.append((gadget, member, [(variable, 1.0)]))
        else:
            for member in team:
                edges.append((member, gadget, [(variable, 1.0)]))
            edges.append((gadget, issuer, [(variable, 1.0)]))

    start, end = (sourceNode, target) if direction == "broadcast" else (target, sourceNode)
    flowVariables = []
    for edgeIndex, (tail, head, capacityTerms) in enumerate(edges):
        flowVariable = program.addVariable(f"f_{direction}_{edgeIndex}")
        flowVariables.append(flowVariable)
        program.addLessEqual([(flowVariable, 1.0)] + [(var, -coef) for var, coef in capacityTerms], 0.0)

    nodeTerms = {}
    for edgeIndex, (tail, head, _) in enumerate(edges):
        nodeTerms.setdefault(tail, []).append((flowVariables[edgeIndex], 1.0))   # outflow
        nodeTerms.setdefault(head, []).append((flowVariables[edgeIndex], -1.0))  # inflow
    for node, terms in nodeTerms.items():
        if node == start:
            continue
        if node == end:
            # inflow - outflow >= requiredFlow  ->  outflow - inflow + requiredFlow <= 0
            program.addLessEqual(terms + [(var, coef) for var, coef in requiredFlow], 0.0)
        else:
            # conservation: outflow <= inflow
            program.addLessEqual(terms, 0.0)


# Wire bytes on each NVLink port per byte an operation carries.
# "ideal" counts data only.
# "measured" is the packet cost model of ~/nccl/experiments (h100x4/nvls/rca/multimem_contention), which gives, for
# an AllReduce with payload S per GPU on N GPUs (every GPU issues one multicast store and one load-reduce of S/N):
#     sent     = S/N (1 + eta + rho_own) + S (1 + eta + alpha)
#     received = S (1 + eta + rho_switch) + S/N (1 + eta) + (r_st + r_ld) S
# The S/N terms belong to a GPU's own operation (it is the issuer); the S terms arise once for every operation issued
# on the team, the GPU's own included (it is a member N times). Per operation and per byte it carries:
#     multicast store: issuer sends 1 + eta; every member receives 1 + eta + r_st and sends alpha (write response)
#     load-reduce:     every member sends 1 + eta (read reply) and receives rho_switch + r_ld (read request);
#                      the issuer receives 1 + eta (the sums) and sends rho_own (its own read requests)
# Port capacities are raw-byte ceilings (about 420 GB/s per direction for NVLink). A plain NVLink transfer costs 1.14
# at both ends (raw counter of a plain store). NIC arcs cost 1.0; give the NIC capacity as its achievable data rate.
# "measured_flat" holds the coefficients used before 2026-12-09, read from raw counters; kept for the comparison in
# run_packet_model.py only.
ETA, ALPHA, RHO_OWN, RHO_SWITCH, R_ST, R_LD = 0.125, 0.125, 0.25, 0.231, 0.009, 0.021
COSTS = {
    "ideal": dict(unicastOut=1.0, unicastIn=1.0, mcIssuerOut=1.0, mcMemberIn=1.0, mcMemberOut=0.0,
                  lrMemberOut=1.0, lrMemberIn=0.0, lrIssuerIn=1.0, lrIssuerOut=0.0),
    "measured": dict(unicastOut=1.14, unicastIn=1.14, mcIssuerOut=1 + ETA, mcMemberIn=1 + ETA + R_ST, mcMemberOut=ALPHA,
                     lrMemberOut=1 + ETA, lrMemberIn=RHO_SWITCH + R_LD, lrIssuerIn=1 + ETA, lrIssuerOut=RHO_OWN),
    "measured_flat": dict(unicastOut=1.14, unicastIn=1.14, mcIssuerOut=1.15, mcMemberIn=1.15, mcMemberOut=0.125,
                          lrMemberOut=1.15, lrMemberIn=0.239, lrIssuerIn=1.15, lrIssuerOut=0.062),
}
COST_MODEL = "ideal"


def portUsage(topology, unicastOrbits, hyperarcs, semantics, reference):
    """For GPU `reference`, return coefficient dicts {variableKey: count} for
    NVLink egress, NVLink ingress, NIC egress, NIC ingress.

    variableKey is (kind, orbitName) with kind in BC/RE for unicast and
    MC (multicast hyperarc) / LR (load-reduce hyperarc) for hyperarcs.
    """
    usage = {"nvl_out": {}, "nvl_in": {}, "nic_out": {}, "nic_in": {}}
    cost = COSTS[COST_MODEL]

    def bump(port, key, amount=1.0):
        usage[port][key] = usage[port].get(key, 0) + amount

    for orbitName, arcs in unicastOrbits.items():
        isNvlink = orbitName == "nvl"
        portPrefix = "nvl" if isNvlink else "nic"
        outCost = cost["unicastOut"] if isNvlink else 1.0
        inCost = cost["unicastIn"] if isNvlink else 1.0
        for source, destination in arcs:
            for kind in ("BC", "RE"):
                if source == reference:
                    bump(f"{portPrefix}_out", (kind, orbitName), outCost)
                if destination == reference:
                    bump(f"{portPrefix}_in", (kind, orbitName), inCost)
    issuerPays = semantics == "h100"
    for orbitName, issuer, team in hyperarcs:
        # The issuer is a member too when it pays for its own piece (H100).
        members = list(team) + ([issuer] if issuerPays else [])
        # multicast issuer -> team
        if issuer == reference:
            bump("nvl_out", ("MC", orbitName), cost["mcIssuerOut"])
        if reference in members:
            bump("nvl_in", ("MC", orbitName), cost["mcMemberIn"])
            bump("nvl_out", ("MC", orbitName), cost["mcMemberOut"])
        # load-reduce team -> issuer
        if issuer == reference:
            bump("nvl_in", ("LR", orbitName), cost["lrIssuerIn"])
            bump("nvl_out", ("LR", orbitName), cost["lrIssuerOut"])
        if reference in members:
            bump("nvl_out", ("LR", orbitName), cost["lrMemberOut"])
            bump("nvl_in", ("LR", orbitName), cost["lrMemberIn"])
    return usage


def solveCollective(topology, collective, semantics, teamSizes=None):
    """collective: "allreduce", "allgather" or "reducescatter".
    Returns a flow bound with rootRate x per GPU and time per payload byte.
    For exact schedules on the regular full fabric use multimem_optimal.optimize.
    """
    unicastOrbits = unicastArcOrbits(topology)
    hyperarcs = hyperarcTeams(topology, semantics, teamSizes)
    hyperOrbitNames = sorted({orbit for orbit, _, _ in hyperarcs})
    program = LinearProgram()
    gpuCount = topology.gpuCount
    useBroadcast = collective in ("allreduce", "allgather")
    useReduce = collective in ("allreduce", "reducescatter")

    rootRate = program.addVariable("x", objectiveCoefficient=gpuCount)
    capacity = {}
    for orbitName in unicastOrbits:
        if useBroadcast:
            capacity[("BC", orbitName)] = program.addVariable(f"cBC_{orbitName}")
        if useReduce:
            capacity[("RE", orbitName)] = program.addVariable(f"cRE_{orbitName}")
    for orbitName in hyperOrbitNames:
        if useBroadcast:
            capacity[("MC", orbitName)] = program.addVariable(f"yMC_{orbitName}")
        if useReduce:
            capacity[("LR", orbitName)] = program.addVariable(f"yLR_{orbitName}")

    reference = topology.gpus()[0]
    usage = portUsage(topology, unicastOrbits, hyperarcs, semantics, reference)
    limits = {"nvl_out": topology.nvlinkPerDirection, "nvl_in": topology.nvlinkPerDirection,
              "nic_out": topology.nicPerDirection, "nic_in": topology.nicPerDirection}
    for port, coefficients in usage.items():
        terms = [(capacity[key], count) for key, count in coefficients.items() if key in capacity]
        if terms:
            program.addLessEqual(terms, limits[port])

    target = topology.gpus()[-1] if topology.gpuCount > 1 else reference
    requiredFlow = [(rootRate, float(gpuCount))]
    zeroVariable = program.addVariable("zero")
    program.addLessEqual([(zeroVariable, 1.0)], 0.0)
    if useBroadcast:
        unicastCapacity = {orbit: capacity[("BC", orbit)] for orbit in unicastOrbits}
        hyperCapacity = {orbit: capacity[("MC", orbit)] for orbit in hyperOrbitNames}
        addFlowNetwork(program, topology, target, rootRate, unicastCapacity, hyperCapacity, hyperarcs, unicastOrbits,
                       "broadcast", requiredFlow)
    if useReduce:
        unicastCapacity = {orbit: capacity[("RE", orbit)] for orbit in unicastOrbits}
        hyperCapacity = {orbit: capacity[("LR", orbit)] for orbit in hyperOrbitNames}
        addFlowNetwork(program, topology, target, rootRate, unicastCapacity, hyperCapacity, hyperarcs, unicastOrbits,
                       "reduce", requiredFlow)

    result = program.solve()
    if result.status != 0:
        return {"status": result.message}
    solution = result.x
    rate = solution[rootRate]
    totalRate = rate * gpuCount
    # Time per payload byte M. AllReduce: M / sum x. AllGather / ReduceScatter:
    # each root's shard is M/N, carried at rate x: (M/N)/x = M / sum x.
    timePerByte = 1.0 / totalRate if totalRate > 0 else math.inf
    allocations = {f"{kind}_{orbit}": round(float(solution[var]), 6) for (kind, orbit), var in capacity.items()}
    return {"status": "ok", "rootRate": float(rate), "timePerByte": timePerByte, "algBandwidth": totalRate,
            "allocations": allocations}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--B", type=float, default=478.0)
    parser.add_argument("--b", type=float, default=0.0)
    parser.add_argument("--fabric", default="full")
    parser.add_argument("--collective", default="allreduce")
    parser.add_argument("--semantics", default="h100")
    parser.add_argument("--team-sizes", default=None, help="comma list of team sizes excluding issuer")
    arguments = parser.parse_args()
    teamSizes = [int(value) for value in arguments.team_sizes.split(",")] if arguments.team_sizes else None
    topology = Topology(arguments.k, arguments.n, arguments.B, arguments.b, arguments.fabric)
    print(json.dumps(solveCollective(topology, arguments.collective, arguments.semantics, teamSizes)))


if __name__ == "__main__":
    main()
