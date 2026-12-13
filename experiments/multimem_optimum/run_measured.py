"""Predictions for several H100 servers under measured costs: the packet cost model of ~/nccl/experiments for NVLink
(hyperarc_lp.COSTS["measured"]), NVLink ceiling 420 GB/s raw, NIC at 92% of line rate (an assumption).
NIC line rates: 400 and 800 Gb/s per GPU. Writes results/2026-12-09/measured_cost.jsonl."""
import json

import hyperarc_lp
from hyperarc_lp import Topology, solveCollective

hyperarc_lp.COST_MODEL = "measured"
RAW_NVLINK = 420.0
costs = hyperarc_lp.COSTS["measured"]


def speed(topology, semantics):
    return 1.0 / solveCollective(topology, "allreduce", semantics)["timePerByte"]


with open("results/2026-12-09/measured_cost.jsonl", "w") as output:
    for n in (4, 8):  # one server: wire bytes of a two-shot AllReduce per payload byte, and the speeds
        sent = costs["mcIssuerOut"] / n + costs["mcMemberOut"] + costs["lrMemberOut"] + costs["lrIssuerOut"] / n
        received = costs["mcMemberIn"] + costs["lrMemberIn"] + costs["lrIssuerIn"] / n
        box = Topology(1, n, RAW_NVLINK, 0.0)
        record = dict(part="one_server", n=n, sentPerPayloadByte=sent, receivedPerPayloadByte=received, twoShot=RAW_NVLINK / max(sent, received),
                      programOptimum=speed(box, "h100"), plainOnly=speed(box, "none"))
        output.write(json.dumps(record) + "\n")
        print(record, flush=True)
    oneServer = speed(Topology(1, 8, RAW_NVLINK, 0.0), "h100")
    for domainCount in (2, 4, 8):
        for nicLine in (50.0, 100.0):
            nic = 0.92 * nicLine
            topology = Topology(domainCount, 8, RAW_NVLINK, nic, "full")
            forestcoll, optimum = speed(topology, "none"), speed(topology, "h100")
            hierarchical = min(oneServer, domainCount * 8 * nic / (2 * (domainCount - 1)))
            plain = dict(costs)
            hyperarc_lp.COSTS["measured"] = dict(costs, unicastOut=1e6, unicastIn=1e6)  # forbid plain NVLink transfers
            withoutPlain = speed(topology, "h100")
            hyperarc_lp.COSTS["measured"] = plain
            record = dict(part="several_servers", k=domainCount, nicLine=nicLine, nic=nic, forestcoll=1 / forestcoll, lpH100=1 / optimum, hierarchical=1 / hierarchical,
                          algbwForestcoll=forestcoll, algbwLp=optimum, algbwHierarchical=hierarchical, algbwWithoutPlainNvlink=withoutPlain)
            output.write(json.dumps(record) + "\n")
            print(f"{domainCount} servers, NIC {nicLine * 8:.0f} Gb/s: ForestColl {forestcoll:.1f}, hierarchical {hierarchical:.1f}, optimum {optimum:.1f} "
                  f"(without plain NVLink {withoutPlain:.1f}) GB/s; gain {optimum / forestcoll:.3f} over ForestColl, {optimum / hierarchical:.3f} over hierarchical", flush=True)
