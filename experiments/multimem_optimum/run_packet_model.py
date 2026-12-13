"""Measured-cost predictions under three versions of the NVLink cost model. Plan addition of 2026-12-09 (fourth).

The program charges nine coefficients (wire bytes per byte the operation carries):
  multicast store: issuer egress, every member's ingress, every member's egress
  load-reduce:     every member's egress, every member's ingress, issuer ingress, issuer egress
  plain transfer:  sender egress, receiver ingress
"flat"    the coefficients used in this plan so far (from raw link counters)
"packet"  the packet cost model of ~/nccl/experiments (h100x4/nvls/rca/multimem_contention), per payload byte S of an
          AllReduce on N GPUs:
            sent:     S/N (1 + eta + rho_own) + S (1 + eta + alpha)
            received: S (1 + eta + rho_switch) + S/N (1 + eta) + (r_st + r_ld) S
"packet+outside"  the same plus the raw bytes outside the packet counters measured in AllReduce
"""
import json
import os

import hyperarc_lp
from hyperarc_lp import Topology, solveCollective

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "2026-12-09", "packet_model.jsonl")
RAW_NVLINK = 420.0
ETA, ALPHA, RHO_OWN, RHO_SWITCH, R_ST, R_LD = 0.125, 0.125, 0.25, 0.231, 0.009, 0.021
OUTSIDE_SENT, OUTSIDE_RECEIVED = 0.076, 0.012
FLAT = dict(hyperarc_lp.COSTS["measured_flat"])
PACKET = dict(unicastOut=1.14, unicastIn=1.14,
              mcIssuerOut=1 + ETA, mcMemberIn=1 + ETA + R_ST, mcMemberOut=ALPHA,
              lrMemberOut=1 + ETA, lrMemberIn=RHO_SWITCH + R_LD, lrIssuerIn=1 + ETA, lrIssuerOut=RHO_OWN)
# bytes outside the packet counters: charged to the operation that carries the data of that direction
PACKET_OUTSIDE = dict(PACKET, lrMemberOut=PACKET["lrMemberOut"] + OUTSIDE_SENT, mcMemberIn=PACKET["mcMemberIn"] + OUTSIDE_RECEIVED)
MODELS = {"flat": FLAT, "packet": PACKET, "packet+outside": PACKET_OUTSIDE}


def speed(topology, semantics):
    return 1.0 / solveCollective(topology, "allreduce", semantics)["timePerByte"]


def main():
    hyperarc_lp.COST_MODEL = "measured"
    with open(OUT, "w") as output:
        for name, costs in MODELS.items():
            hyperarc_lp.COSTS["measured"] = costs
            for n in (4, 8):
                c = costs
                sent = c["mcIssuerOut"] / n + c["mcMemberOut"] + c["lrMemberOut"] + c["lrIssuerOut"] / n
                received = c["mcMemberIn"] + c["lrMemberIn"] + c["lrIssuerIn"] / n
                record = dict(model=name, system=f"one server of {n}", sentPerPayloadByte=sent, receivedPerPayloadByte=received,
                              optimum=speed(Topology(1, n, RAW_NVLINK, 0.0), "h100"), forestcoll=speed(Topology(1, n, RAW_NVLINK, 0.0), "none"))
                output.write(json.dumps(record) + "\n")
                print(name, record["system"], f"sent {sent:.3f} received {received:.3f} two-shot {RAW_NVLINK / max(sent, received):.1f} program optimum {record['optimum']:.1f}", flush=True)
            oneServer = speed(Topology(1, 8, RAW_NVLINK, 0.0), "h100")
            for k in (2, 4, 8):
                for line in (50.0, 100.0, 200.0):
                    nic = 0.92 * line
                    topology = Topology(k, 8, RAW_NVLINK, nic, "full")
                    forestcoll, optimum = speed(topology, "none"), speed(topology, "h100")
                    hierarchical = min(oneServer, k * 8 * nic / (2 * (k - 1)))
                    record = dict(model=name, system=f"{k} servers", k=k, nicLineGBs=line, forestcoll=forestcoll, hierarchical=hierarchical, optimum=optimum,
                                  gainOverForestcoll=optimum / forestcoll, gainOverHierarchical=optimum / hierarchical)
                    output.write(json.dumps(record) + "\n")
                    print(name, k, line, f"FC {forestcoll:.0f} hier {hierarchical:.0f} opt {optimum:.0f} gain {optimum / forestcoll:.3f} / {optimum / hierarchical:.3f}", flush=True)
    hyperarc_lp.COSTS["measured"] = PACKET


if __name__ == "__main__":
    main()
