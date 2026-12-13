# Collective Synthesis with NVLS and Symmetric Memory: Research Questions and Preliminary Experiments

Draft of 2026-12-04. Starting point: ForestColl (NSDI '26) and the question of how NVLink SHARP (NVLS) and symmetric memory change the way collective synthesis should be modelled.

## 1. Motivation

ForestColl turns "synthesize a collective schedule" into "pack spanning trees into a graph with capacities". Its model has one resource, the bandwidth of a directed point-to-point link, and it treats a switch as passive wiring that is removed before trees are built. In-network multicast and aggregation appear only at the end, as a pruning pass over finished trees. Pruning removes traffic, but the schedule is already fixed by then, so the capacity it frees is never reused. The optimizer never sees the operations that the hardware offers.

NVLS and symmetric memory do not fit that model cleanly:

- **The switch computes.** With NVLS, one multimem store reaches many GPUs and one multimem load-reduce pulls a reduction of many buffers. The primitive is a hyperedge that touches one port on one side and many ports on the other. Edge-disjoint tree packing has no native way to count it.
- **Communication is one-sided.** With symmetric memory, peer buffers are mapped into each GPU's virtual address space. A schedule is a set of loads and stores against addresses, with barriers or signal pads for synchronization, in place of matched send/recv pairs.
- **Inside one NVLink domain, allgather and reduce-scatter are nearly trivial for throughput.** The topology is a star with uniform ports, the bottleneck cut is a single GPU's port, and one multimem operation already meets it. Allreduce is different (RQ2). Beyond throughput, what remains to optimize is latency, SM usage and memory traffic, which ForestColl leaves to the implementation.
- **The collective is no longer a standalone operation.** Fused compute-communication kernels make the unit of synthesis a kernel, and a bandwidth-only graph cannot express contention between compute and communication for SMs and HBM.

The gap this plan aims at: recent systems that use these primitives are hand-designed or template-derived, and none has a model that says what is optimal or a method that constructs it. That is the piece ForestColl supplied for point-to-point links.

## 2. Adjacent work

Positioning below rests on summaries of these papers, not full reads. Read each one before relying on any novelty claim.

| Paper | What it does | What it leaves open |
|---|---|---|
| TIDE, "The Endgame of FSDP Communication" (arXiv 2610.38228) | Zero-copy FSDP collectives on copy engines, NVSwitch multicast and RDMA, evaluated on 64 GPUs | Patterns are fixed (Bruck recursive doubling, Latin-square placement). No lower bounds. Multimem is characterized empirically, with no formal cost model. |
| "Every μs Matters" (arXiv 2607.16100) | Barrier-free low-latency AllReduce kernels inside one scale-up domain, on GB200 NVL72 | Kernel selection is empirical. A performance model is left to future work. Multi-node is out of scope. |
| Purlin (arXiv 2609.36954) | Derives orchestration from layout specifications at compile time, with hardware-specific copy and reduce primitives | Does not search for schedules. Does not model NVLS, which it exposes only as an alternative reduction path. Beyond 8-GPU domains is future work. |
| DySHARP (arXiv 2605.05607) | In-switch computing for MoE with dynamic multimem addressing | Not read. Abstract mentions directional bandwidth imbalance between dispatch and combine, which is close to RQ2. |
| flash-comm (arXiv 2611.06634) | Self-synchronizing collectives for distributed LLM decoding on symmetric memory | Not read. |
| "Demystifying NVSHMEM" (arXiv 2606.05951, HOTI '26) | System-level study of symmetric memory and device-initiated operations | Not read. Useful background for E1. |

## 3. Research questions

### RQ1. What does a hyperedge consume, in a form a synthesizer can use?

A multimem store or load-reduce touches one sender port, the switch, and many receiver ports at once. Synthesis needs each primitive as a capacity constraint: how much of each port direction it uses at the issuer and at every group member, and what else it uses (HBM, SM time).

**Status: answered for H100** ([multicast teams report](../experiments/multicast_teams/README.md)).

- **Port counts are exact for every team size.** A multicast store costs the issuer 1× egress and every member 1× ingress; a load-reduce costs every member 1× egress and the issuer 1× ingress, for teams of 2, 4 and 8 ([link bytes report](../../nccl/experiments/h100-scale/allreduce/scalability/link_bytes/README.md) for the full team).
- **The issuer is always a member and pays for its own piece.** An issuer without memory bound at the address faults, and a GPU outside a team cannot get access.
- **Disjoint teams do not interfere.** Teams sharing a GPU split its port, with an extra 11–18% loss.
- **Wire costs per primitive are measured** (headers, write responses, read requests), and a model built on them reproduces NCCL's measured AllReduce rates within 2% at 4 and 8 GPUs.
- **Open:** other NVLink generations, and interference with full-rate NIC traffic (a PCIe load at a quarter of a NIC's rate had no effect).

### RQ2. What is the lower bound once the primitive is a hyperedge, and how far below it is tree-then-prune?

ForestColl argues that multicast leaves the allgather bound unchanged, since each GPU must still receive N − 1 shards. Allreduce is different. On one star, with buffer size M, N GPUs and port bandwidth B per direction:

| Per GPU | Egress | Ingress |
|---|---|---|
| Phase 1: each GPU load-reduces its own M/N shard | about M (it is a source for every reader) | M/N |
| Phase 2: each GPU multicast-stores its reduced shard | M/N | about M |

The two phases load opposite directions of the port, so they can overlap: about M(1 + 1/N)/B. Trees without in-switch reduction load both directions in both phases: 2(N − 1)/N · M/B. Pruning those trees afterwards removes bytes but does not overlap the phases. The gap is 2(N − 1)/(N + 1): 1.56 at 8 GPUs, approaching 2.

**Status: confirmed on one star.** Both assumptions behind the table hold on this machine, and NCCL's fused multimem kernel reaches about 0.85 of M(1 + 1/N)/B; the rest is lost to control packets ([RCA series](../../nccl/experiments/h100x4/nvls/rca/PLANS.md)). Measured gain over Ring at 8 GPUs is 1.31–1.33.

**Status of the general case** ([optimal schedules report](../experiments/multimem_optimum/README.md)). All of the following are model results; the multi-server numbers are predictions, since no multi-server hardware was used.

- **A bound exists and is computable.** ForestColl's AllReduce linear program (its Appendix G) has no in-switch operations. Extended with multicast and load-reduce hyperarcs that charge ports as measured, it reproduces every closed form and ForestColl's own results.
- **One star: two-shot is optimal under H100 semantics** for N ≥ 3, even with every team size and unicast allowed.
- **Several servers: the model predicts a large gap to ForestColl.** 1.42–1.46× on H100 servers and about 1.9× on NVL72-sized domains with links at full rating; 1.15–1.29× with costs measured on this server and NICs assumed at 92% of their rating. Zero when the NICs are the bottleneck.
- **Tree-then-prune recovers 0–100% of the gap, and 0% with ForestColl's own optimal trees.** Pruning helps only if reduce-scatter and allgather overlap; run one after the other, pruned trees are never faster and under H100 semantics slower.
- **The bound is an upper bound, not always exact.** For multicast hyperarcs the max-flow conditions are not sufficient: a 5-node instance has cut value 2 and fractional packing 1.5, and 3 of 150 random 8-node instances with cut value ≥ 2 have a gap. With multicasts that cover the rest of a domain (the only shape NVLink offers), no gap appeared in 300 such instances, and column generation meets the bound on every NVLink topology tried.
- **Concurrent allgather and reduce-scatter (FSDP) is the same problem** as allreduce with equal root shares, so these results carry over.

### RQ3. How do you construct a schedule that meets the bound?

ForestColl's construction removes switches by edge splitting and packs trees among compute nodes. A switch that reduces or multicasts cannot be removed that way: it is a branch or merge point that holds no data of its own. The question is what replaces the construction:

- Trees that branch and merge at capable switches, packed against per-direction port capacity.
- In-trees and out-trees packed jointly, so that a direction freed by one is used by the other.
- Hyperedges that are not arbitrary subsets. A real multimem operation acts on a fixed group, and a load-reduce pulls from every member. How much of the ideal optimum survives that restriction?

**Status: an exact construction exists for the systems tried.** Column generation over trees (pricing: a cheapest spanning tree with hyperarcs, as a small integer program) meets the bound on every system tried, symmetric (2–8 H100 servers, 16-GPU domains, idealized and measured costs) and heterogeneous (partial nodes, NIC-less GPUs), with one to three tree shapes per root on symmetric systems. ForestColl's tree packing generalized to hyperarcs (greedy) reaches the bound on 1 and 2 servers but needs 5% slack on larger systems (1.5–3.7% above the bound). Two open problems remain:

- **Theory:** prove the conjecture that the max-flow conditions are exact for domain-wide teams.
- **Algorithm:** a polynomial construction that never gets stuck; column generation's pricing is an integer program (minutes per step at 64 GPUs).

The issuer-in-team restriction costs 12.5% on one 8-GPU star (M(1 + 1/N)/B against M/B) and up to 11% across domains.

### RQ4. Does a two-level decomposition keep optimality?

Treat each NVLink domain as one supernode whose internal step is a one-shot NVLS operation, and run ForestColl's cut analysis and tree packing only on the scale-out graph between domains. Is the optimum the same as on the full graph? For which collectives? If it is not, what does a counterexample look like?

The answer probably depends on one ratio: a domain's total scale-out bandwidth against one GPU's scale-up port. When the ratio is well above 1, the GPU's own port limits even cross-domain traffic, and the inside of the domain cannot be treated as free.

**Status: answered in the model (predictions, not measured).** The decomposed schedule (multimem two-shot inside each domain, ring across domains on the NIC rails, pipelined) is optimal when ρ = n·b/B is below about 1, because one tier binds. Above that it falls behind the full optimum, which also routes traffic over the NICs. The gap is 2.5–18% with idealized links and 3–31% with measured costs, for H100 servers with 800 Gb/s to 1.6 Tb/s NICs per GPU, and 2–5% on NVL72-sized domains. Typical H100 servers with 400 Gb/s NICs per GPU sit at ρ ≈ 0.84, where the decomposition is lossless (idealized) or within 3% (measured costs).

### RQ5. When throughput is not the binding constraint, what is?

A relay GPU in a tree spends SMs and memory traffic that a direct load from the owner's buffer does not. TIDE reports that NCCL's default reduce-scatter slowed a concurrent GEMM by 69%, and that remote HBM reads disturb compute more than inbound writes. On this machine, multicast kernels reach full rate with 2–4 CTAs where Ring needs 64. That suggests a synthesis objective should include SM count and the direction of memory traffic, not only time.

**Status: first data on one box** ([small messages report](../experiments/small_messages_corun/README.md)). Multimem is the fastest AllReduce at every size from 4 KiB to 256 MiB. Next to a full-occupancy GEMM, every collective call waits for SMs (about one GEMM kernel, 1.2 ms), so latency there is set by SM scheduling, not links. Small calls (1 MiB) slow the GEMM by 12–14% with NCCL and 5–8% with multimem; large ones (64 MiB) by at most 3% with either. With NCCL's CTAs pinned, the GEMM's slowdown follows the collective's CTA count, for NVLS and Ring alike; the earlier NCCL-versus-multimem gap is mostly NCCL's default CTA count. Reserving SMs for the collective with a green context removes the wait (8 SMs suffice for multimem, NCCL at its default needs 32), at a cost of 11% of the GEMM's rate for 8 SMs.

### RQ6. Which model parameters are invisible from end-to-end timing?

This links the synthesis question to intra-kernel probing. If the RQ1 model needs quantities that only per-operation latency or packet counters can reveal, then the model motivates the probing and the probing validates the model. One example already exists: the control-packet share in RQ2 does not show in timing or in the data counters.

**Status: one decisive parameter found** ([multicast teams report](../experiments/multicast_teams/README.md)). When plain stores meet load-reduce traffic, throughput falls far below the model while data bytes and packet bytes by type are exactly as modelled; only the raw link counter shows a change (bytes outside every packet type), and it cannot tell whether those bytes cause the loss or fill stalled link time. The parameter that decides whether such a schedule is worth it is therefore invisible to timing and to packet counters.

## 4. Preliminary experiments (done)

Run on 8 × H100. Series index and reports: [experiments/PLANS.md](../experiments/PLANS.md).

| Plan | What | Main result |
|---|---|---|
| [00 Environment check](../experiments/environment_check/README.md) | PyTorch symmetric memory | Works on 8 GPUs; multicast pointer present; four ops correct |
| [01 Optimal schedules with multimem](../experiments/multimem_optimum/README.md) | Hyperarc program, sweeps, ForestColl with pruning, construction, exactness, closed forms | Gaps in RQ2–RQ4; two-shot optimal on one star; column generation constructs the optimum on every system tried; closed forms with a proof sketch; a counterexample to exactness for arbitrary multicasts |
| [02 Multicast teams on hardware](../experiments/multicast_teams/README.md) | Team structure, costs, model-predicted kernels | Issuer must be a member; port costs exact per team size; plain stores with multicast stores and plain loads with load-reduce behave as modelled; plain stores meeting load-reduce traffic cost far more (invisible to packet counters); separate roles need about 30 times the CTAs of a fused kernel |
| [03 Small messages and a co-running GEMM](../experiments/small_messages_corun/README.md) | Latency and interference with compute | Multimem fastest at every size; SM scheduling dominates next to a GEMM; the GEMM's slowdown follows the collective's CTA count; reserving SMs removes the wait |

## 5. Next experiments

### N1. Exact optimum and construction by column generation (RQ2, RQ3)

Column generation over trees gives the true optimum over tree packings and the trees themselves; it met the bound on every symmetric and heterogeneous system tried, and its trees led to the closed forms. Next: larger systems (NVL72-sized domains, oversubscribed fabrics), faster pricing (a combinatorial cheapest-tree routine in place of the integer program), and a polynomial construction for domain-wide teams.

### N2. Theory (RQ2, RQ3)

- Prove or refute: the max-flow conditions are exact when every multicast covers the rest of its issuer's domain. A useful reformulation: all of a domain's multicasts are one hub node whose in-arcs and out-arcs both stay inside the domain.
- Write up the closed form for two-level topologies, time per byte = min over s of max(k·c·(1 − s)/B, (2(k − 1)(1 − s) + 2(N − 1)s)/b) / N with c = n + 1 (multimem) or 2(n − 1) (ForestColl). It matches all 164 solved cases, and a pricing argument proves it ([optimal schedules report](../experiments/multimem_optimum/README.md)); under measured costs the same two tree types with separate broadcast and reduction shares reproduce the optimum without NVLink unicast in all 9 cases. Extend it to heterogeneous domains and oversubscribed fabrics.

### N3. Interaction costs (RQ1, RQ6)

The model predicts each primitive alone, and also predicts plain stores mixed with multicast stores: an AllGather that sends 60% of its data with plain stores runs at the predicted 397 GB/s (6% above NCCL's multicast AllGather, 4% below NCCL's Ring with 64 CTAs, which is the model's own optimum for AllGather alone). Plain loads mix safely with load-reduce, but plain loads alone run below the model and need their own calibration. What it misses is plain stores meeting load-reduce traffic on the links: a predicted hybrid AllReduce loses instead of gaining (−2% when one thread interleaves them, −19% as separate kernels, at a 12% plain-store share), with data and packet bytes exactly as modelled and only raw link bytes outside every packet type growing; raw counters cannot tell cause from symptom. Separately, running allgather and reduce-scatter as separate roles reaches the fused rate only with about 30 times the CTAs. Next: find which part of the plain-store and load-reduce combination costs (read requests and plain writes on the same receive direction, ordering), add a measured interaction term and a CTA cost to the model. The multi-box gains predicted in plan 01 do not depend on this mix (with NVLink unicast removed, the measured-cost optimum changes by at most 2 GB/s).

### N4. SM budget and interference (RQ5)

Plan 03 showed that next to compute, SM scheduling decides collective latency, and that a collective's cost to a co-running GEMM follows its CTA count (1 MiB: about 6–8% at 2 CTAs, 14–16% at 32, NVLS and Ring alike), while the collective itself is no slower with few CTAs during overlap. Reserving SMs with a green context removes the wait once the reservation covers the collective's CTAs. Next: other GEMM shapes (the reservation's cost depends on how the GEMM's tiles divide over the SMs), and a synthesis objective with CTA count and SM reservation as decision variables.

## 6. Decision on multi-node hardware

What the model predicts for systems one can rent (measured costs, NIC assumed at 92% of line rate). These are predictions; checking them is the purpose of a rental:

| System | ρ | Over ForestColl | Over the hierarchical NVLS schedule |
|---|---|---|---|
| 2 × H100 servers, 400 Gb/s per GPU | 0.84 | 1.29× | 1.03× |
| 4 × H100 servers, 400 Gb/s per GPU | 0.84 | 1.15× | 1.00× |
| 2 × H100 servers, 800 Gb/s per GPU | 1.67 | 1.28× | 1.13× |
| B200 servers, 400 Gb/s per GPU (NVLink 5) | about 0.44 | no gain expected | no gain expected |
| NVL72 domains, 400–800 Gb/s per GPU | 4–8 | about 1.9× (idealized) | 1.02–1.05× (idealized) |
| 8 + 7 GPUs (one GPU out), 400 Gb/s per GPU | — | 1.245× (idealized, certified by column generation) | not computed |

Recommendation:

- **Do not rent yet to show a gain over NCCL.** On common systems the hierarchical schedule NCCL uses is within 0–3% of the optimum; the gains over it need fast NICs relative to NVLink (ρ > 1.5), which few rentable systems have.
- **A short 2 × H100 rental is worth it once a schedule executor exists**, to validate three things the single box cannot: NIC traffic at full rate alongside multimem (interference), the 1.29× prediction over ForestColl's schedules (run through MSCCL), and partial nodes (8 + 7), where NCCL's behaviour and the model's 1.25× are both untested.
- **Build first:** an executor that runs a tree set from the construction (multimem within a box, IB across), so that the rental time goes to measurement.

## 7. Risks

- **Scale.** One 8-GPU domain cannot test anything across domains; every multi-box number above is a model prediction.
- **Model limits.** The model is exact for each primitive alone, but misses the cost of plain stores meeting load-reduce traffic and overrates plain loads (plan 02); the NIC side is unmeasured.
- **Exactness.** The hyperarc bound can exceed the true optimum (a 5-node counterexample); the greedy construction needs slack on larger systems. Column generation is exact on the cases tried but its pricing is an integer program whose size grows with the system (several minutes per step at 64 GPUs).
- **Overlap with recent work.** The papers in Section 2 need a full read before committing; DySHARP is the closest to the team-structure question.
- **One platform.** All costs are from H100 and NVLink 4.
- **API churn.** `torch.distributed._symmetric_memory` is marked alpha, and the NCCL device API has changed across releases.

## Sources

- Zhao et al., "ForestColl: Throughput-Optimal Collective Communications on Heterogeneous Network Fabrics", NSDI 2026. https://www.usenix.org/conference/nsdi26/presentation/zhao-liangyu
- "The Endgame of FSDP Communication: Layout-Aware Collectives on Copy Engines, RDMA, and NVSwitch" (TIDE). https://arxiv.org/pdf/2610.38228
- "Every μs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives". https://arxiv.org/html/2607.16100
- "Purlin: Separating Orchestration from the Datapath of Collectives". https://arxiv.org/pdf/2609.36954
- "Accelerating MoE with Dynamic In-Switch Computing on Multi-GPUs" (DySHARP). https://arxiv.org/html/2605.05607v1
- "flash-comm: Self-Synchronizing Collective Communication". https://arxiv.org/html/2611.06634
- "Demystifying NVSHMEM". https://arxiv.org/html/2606.05951v1
- PyTorch SymmetricMemory announcement. https://dev-discuss.pytorch.org/t/pytorch-symmetricmemory-harnessing-nvlink-programmability-with-ease/2798
- PyTorch Symmetric Memory documentation. https://docs.pytorch.org/docs/main/symmetric_memory.html
- NCCL device API documentation. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html
- NCCL 2.27 release blog (symmetric memory, NVLink and IB SHARP). https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27
