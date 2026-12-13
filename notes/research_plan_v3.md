# Collective Synthesis Where Templates Stop: Shared Domains, Compute, Mixed Primitives and Irregular Systems

Research plan, draft of 2026-12-04. Background experiments: [experiments/PLANS.md](../experiments/PLANS.md).

## 1. Starting point

ForestColl (NSDI '26) synthesizes throughput-optimal collective schedules by packing trees into a graph whose only resource is link bandwidth. Switches are wiring it removes before building trees; in-switch multicast and reduction (NVLink SHARP, "multimem") appear only as a pruning pass over finished trees.

Preliminary work on one 8 × H100 server established the following. Results marked [model] are computed; [measured] were measured on this server.

| Finding | Kind | Consequence for this plan |
|---|---|---|
| Putting multimem into ForestColl's optimization predicts 1.42–1.9× over ForestColl across servers when NVLink is the bottleneck | [model] | Real, but it is the known advantage of NVLS AllReduce over Ring. It is a feature gap of ForestColl, not a research contribution |
| At today's hardware ratios (H100 servers with 400 Gb/s NICs per GPU) the predicted optimum is the hierarchical schedule NCCL already ships (NVLS inside a server, tree or ring across) | [model] | For one collective on a regular cluster, throughput-optimal AllReduce is effectively solved by templates |
| A GPU that issues a multimem operation must belong to the team and pays for its own piece | [measured] | A hardware rule any synthesizer must respect |
| Two multicast teams of 4 that share one GPU reach together 93–96% of one team's rate; when every GPU is in two teams, the busiest port carries only 79–92% of what the port costs allow | [measured] | Direction A |
| Next to a full-occupancy GEMM, every collective call waits for SMs (about 1.2 ms per call); the GEMM's slowdown follows the collective's CTA count; reserving SMs removes the wait at a cost to the GEMM | [measured] | Direction B |
| Plain stores meeting load-reduce traffic run far below the cost model (−19% as separate kernels), with data and packet bytes exactly as modelled; separate roles need about 30 times the CTAs of a fused kernel | [measured] | Direction C |
| Partial servers (8 + 7 GPUs) are predicted 1.25× over ForestColl; what NCCL does there is unknown | [model] | Direction D |

The conclusion that shapes this plan: synthesis is worth doing where no hand-written template applies. The four directions below are four such places.

## 2. The four directions at a glance

| | Direction | The situation | Why a template is not enough | What the synthesizer decides | Evidence so far | Hardware |
|---|---|---|---|---|---|---|
| A | **Several communicators sharing one NVLink domain** | Tensor-parallel and data-parallel groups (or several jobs) run collectives at the same time on overlapping GPU sets, so multicast teams are proper subsets of the domain and every GPU is in several teams | NCCL plans each collective for one group, alone; concurrent groups collide on shared GPU ports | For each concurrent collective: primitive (multicast or unicast), team, share of each shared port, order and chunking | With every GPU in two teams, the busiest port carries 79–92% of what port costs allow; a joint multimem plan ran 15% slower than rings; predicted gains only for groups of 8 or more [measured, model] | This server |
| B | **Collectives co-scheduled with compute under an SM budget** | Collectives overlap with GEMMs and attention in a training step; both need SMs | NCCL picks its algorithm and CTA count from message size alone; frameworks schedule a collective as a black box | Per collective: implementation, CTA count, SM reservation, start time, chunking; per compute kernel: SM partition | SM wait of about 1.2 ms per call; GEMM slowdown follows the collective's CTA count; 8 reserved SMs make a multimem call 65× faster [measured] | This server |
| C | **Cost models that hold for mixed primitives** | A synthesizer mixes primitives (multicast, load-reduce, plain stores and loads) to balance ports | Per-primitive costs do not add up for some mixes, and packet counters do not show why | Which mixes are allowed and at what cost: interaction terms or rules in the model used by A, B and D | A predicted hybrid AllReduce lost instead of gaining; plain stores with multicast stores and plain loads with load-reduce behave as modelled [measured] | This server |
| D | **Irregular systems** | Partial servers (a GPU out of service), mixed GPU generations, unequal NICs | Templates assume identical nodes | The whole schedule (trees across servers), as in plan 01 | 8 + 7 GPUs predicted 1.25× over ForestColl, certified optimal under the model [model]; no NCCL baseline | Two or more servers |

A, B and D are synthesis problems in situations templates do not cover. C supplies the cost model all three need.

## 3. Direction A: several communicators sharing one NVLink domain

### What it means

A parallel training job splits the GPUs into communication groups. On this 8-GPU server, a layout with tensor parallelism 4 and data parallelism 2 gives:

| Group kind | Groups | GPUs per group |
|---|---|---|
| Tensor-parallel (TP) | {0,1,2,3}, {4,5,6,7} | 4 |
| Data-parallel (DP) | {0,4}, {1,5}, {2,6}, {3,7} | 2 |

TP AllReduces and DP AllReduces (or reduce-scatters in FSDP) can run at the same time. Every GPU is then a member of one TP team and one DP team, and the teams are proper subsets of the NVLink domain. On a 72-GPU NVLink rack the same happens at larger scale: TP groups of 8, expert-parallel groups, DP groups across trays, all inside one domain.

### Concrete example (measured)

Every GPU of this server in two teams of 4 at once: TP teams {0,1,2,3}, {4,5,6,7} and a second layout {0,1,4,5}, {2,3,6,7}. An AllGather runs on the first layout and a ReduceScatter on the second ([plan 04](../experiments/concurrent_groups/README.md)):

| | AllGather | ReduceScatter | Kind |
|---|---|---|---|
| Multicast AllGather + load-reduce ReduceScatter, port model | 250 GB/s | 250 GB/s | model |
| The same, measured | 200 | 199 | measured |
| Ring-style plain stores for both, measured | 233 | 233 | measured |

The choice the port model prefers is 15% slower than plain rings on hardware: overlapping multicast teams lose capacity that the per-primitive costs do not contain. A planner for concurrent groups needs that overlap cost as an input.

### Inputs and outputs

| Inputs | Outputs |
|---|---|
| The groups and the collectives each runs concurrently (type, size), possibly with priorities or deadlines | For each collective: primitive per phase (multicast, load-reduce, plain stores or loads), the team it uses, CTA count |
| Port capacities and the cost model, including the cost of overlapping teams (from direction C) | How each shared GPU's port is divided between the concurrent collectives (rates), or an order and chunking that interleaves them |
| | Predicted completion time of each collective, and of the set |

Objective: minimize the time until all concurrent collectives finish (or a weighted version when one group is on the critical path).

### Research questions

- **A1. What does it cost when teams overlap?** Port split, the measured extra loss, and its dependence on team sizes, primitives and how the teams overlap.
- **A2. How much does a jointly planned schedule gain over independent templates?** For example, one group using plain stores while the other uses multicast, so their traffic loads different port directions; or interleaving chunks instead of colliding.
- **A3. What is the optimum?** Extend the hyperarc program of plan 01 from one collective to several concurrent ones sharing ports (a multi-commodity version), and find whether its bound is achievable.

### Experiments

| Id | What | Output |
|---|---|---|
| A-E1 | Baseline: NCCL AllReduce and AllGather on TP4 × DP2 and TP2 × DP4 layouts on this server, each group alone and all groups at once, 1 MiB to 1 GiB | How much concurrent groups lose against running alone, per layout and size |
| A-E2 | Overlap cost: `mcbench` teams of 2, 4 and 8 overlapping in different patterns, multicast and unicast roles, link and packet counters | The cost model for overlapping teams (feeds C) |
| A-E3 | Model: the multi-collective program, solved for the layouts of A-E1 | Predicted best joint schedule and its gain over A-E1 |
| A-E4 | Implement the predicted joint schedule for one layout in `mcbench` and measure | Whether the predicted gain is real |

**Decision:** pursue A as a main thrust if A-E1 shows a loss of 10% or more that A-E3 predicts a joint schedule can remove.

**State (2026-12-04):** A-E1 to A-E4 are done on this server ([report](../experiments/concurrent_groups/README.md)). [measured] NCCL uses Ring for TP groups of 4 and DP groups of 2, and running both at once takes 0.92–1.05 of running them one after the other at 256 MiB and 1 GiB: no collision loss to remove. [model] A joint choice of primitives is predicted to gain only for an allgather in one group overlapping a reduce-scatter in another, and only with large groups: 1.05 (4 and 4), 1.32 (8 and 8), 1.47 (16 and 16). [measured] The one such case that fits on 8 GPUs ran 15% slower than rings. The decision threshold is not met on 8 GPUs; the open case is groups of 8 or more inside a larger NVLink domain, where the measured overlap cost (up to 21% of the port) has to be set against the predicted 1.3–1.5.

## 4. Direction B: collectives co-scheduled with compute under an SM budget

### What it means

In a training step, collectives overlap with compute. Both need SMs: a collective kernel needs CTAs to issue its loads and stores, and a GEMM wants every SM. Today two independent decisions are made: NCCL chooses its algorithm and CTA count from the message size and GPU count only, and the framework chooses when to launch the collective, treating it as a fixed cost. Neither sees the other's effect.

### Concrete example (measured)

One FSDP step: while the GPUs compute layer i's forward pass, they all-gather layer i+1's parameters. On this server (8 GPUs, a 64 MiB collective, a bfloat16 8192³ GEMM, plan 03):

| Choice | Collective time while the GEMM runs | GEMM rate |
|---|---|---|
| NCCL default, no SM reservation | 1.28 ms (waits for SMs) | 691 TFLOP/s (unchanged) |
| Multimem, no reservation | 1.25 ms (waits for SMs) | 686 (unchanged) |
| Multimem, 8 SMs reserved | 0.27 ms | 607 (−12%) |
| NCCL, 32 SMs reserved | 0.42 ms | 547 (−20%) |
| No overlap: collective after the GEMM | 0.26 ms, alone | 686 |

Which choice is best depends on the rest of the step:

- If layer i+1 needs the parameters soon, reserve 8 SMs and use multimem.
- If the GEMM is long, don't reserve and let the collective wait.
- NCCL needs 32 reserved SMs to stop waiting, which costs the GEMM 20%, so the implementation and the reservation must be chosen together.

### Inputs and outputs

| Input | Example | Source |
|---|---|---|
| The step's task graph: compute kernels, collectives, dependencies | FSDP: allgather of layer i+1 before forward of layer i+1; reduce-scatter of layer i's gradients during backward of layer i − 1 | Framework or a profile of one step |
| Each compute kernel's time against the SMs it gets | GEMM 8192³: 735 TFLOP/s on 132 SMs, 654 on 124, 606 on 116, 578 on 100 | Profiling each kernel |
| Each collective implementation's time against its CTA count, alone and next to compute | NCCL Ring 1 MiB: 0.155 ms at 2 CTAs, 0.033 ms at 32; multimem flat from 2 CTAs | Microbenchmarks |
| The cost a collective imposes on compute when SMs are not partitioned | GEMM slowdown at 1 MiB: about 6% at 2 CTAs, 16% at 32 | Co-run benchmarks |
| Hardware: SMs per GPU, port bandwidths, primitive costs | 132 SMs; NVLink 478 GB/s per direction | Plans 01–02 |
| Which GPUs each collective involves | All 8, or groups (direction A) | Parallel layout |

| Output (decision) | Per |
|---|---|
| Implementation: Ring, NVLS two-shot, one-shot, mixes, or a tree set across servers | Collective |
| CTA count | Collective |
| SM reservation during the overlap window (green-context size), or none | Overlap window, per GPU |
| Start time or position in the stream: overlapped with which compute, or alone | Collective |
| Chunking: split a large collective into pieces between kernels | Collective |

Objective: minimize the step time, the end of the last task on the slowest GPU. All members of a collective must make the same choices, and one GPU starved of SMs delays the whole collective.

### Research questions

- **B1. Interference model.** How do compute time and collective time depend on SMs, CTAs, the primitive and the message size? How much of the reservation's cost is tile quantization of the GEMM (124 SMs cost 11%, not 6%)?
- **B2. Scheduler.** An optimization (mixed-integer program or search) that makes the decisions above from the measured model.
- **B3. Gain.** How much step time does it save against NCCL's defaults with the framework's usual overlap, and against the best fixed setting tuned by hand?

### Experiments

| Id | What | Output |
|---|---|---|
| B-E1 | Profiles: compute time against SMs (several GEMM shapes, attention); collective time against CTAs and reserved SMs, alone and next to compute, for NCCL arms and multimem | The interference model |
| B-E2 | A synthetic FSDP-like layer loop on 8 GPUs (GEMMs plus allgather and reduce-scatter per layer): NCCL default against the configuration chosen by the scheduler | Step-time gain on a controlled workload |
| B-E3 | One real model step (for example a transformer block with FSDP in PyTorch, using symmetric memory and green contexts) | Gain on a real workload |

**Decision:** pursue B as a main thrust if B-E2 saves 10% or more of step time against NCCL's default overlap and 5% or more against a hand-tuned fixed setting.

**State (2026-12-05):** B-E1 and B-E2 are done with synthetic layers ([report](../experiments/compute_corun_schedule/README.md)); B-E3 is not. [measured] The answer depends on the workload. With one AllGather per layer started before the layer's GEMMs, the default (overlap, nothing reserved) is the best of 10 configurations and every reservation is 7–29% slower, because the AllGather never waits and a square GEMM loses 17–37% from giving up 8 SMs. With a chain of 8–64 AllGathers issued while compute runs, each unreserved call waits for a running kernel to end (1.3–1.7 ms behind a 1.5 ms GEMM, 11–13 ms behind a 13 ms GEMM), and the best configuration (multimem AllGather with 4 or 8 SMs left free in 6 of 7 workloads) takes 0.61–0.95 of the default's step time and 0.72–0.97 of the best unreserved one. The gain is largest when the compute loses little from a small reservation (attention: 4% for 4 SMs). A rule built from three profiles ranks the configurations (within 4% of the best in 6 of 7 workloads) but mispredicts absolute times by up to 54%. The threshold is met for chain workloads and not for single-AllGather layers; whether real training steps look like the former is the open question.

## 5. Direction C: cost models that hold for mixed primitives

### What it means

A synthesizer (including the one in plan 01) assumes that the cost of a schedule is the sum of its primitives' costs on each port. Mixing primitives is how it balances ports, so if mixes cost extra, its optimum is wrong.

### Concrete example (measured)

| Mix | Predicted from per-primitive costs | Measured |
|---|---|---|
| AllGather: 60% plain stores + 40% multicast | 396.8 GB/s | 397 GB/s (holds) |
| ReduceScatter: 60% plain loads + 40% load-reduce | 395.6 GB/s | 376 GB/s (direction holds, plain loads overrated) |
| AllReduce: load-reduce + multicast with 12% plain stores, one thread doing both | 277.3 GB/s | 272.4 GB/s (−2%) |
| Same mix as two separate kernels | 277.3 GB/s | 222 GB/s (−19%) |
| AllGather and ReduceScatter as separate roles at 8 CTAs each, against fused | 277 GB/s | 236 GB/s; equal only with 64 CTAs per role |

In the failing cases, data bytes and packet bytes per type match the model exactly. Only the raw link counter changes (bytes outside every packet type), and it cannot tell cause from symptom.

### Inputs and outputs

| Inputs | Outputs |
|---|---|
| Microbenchmarks of pairs and triples of primitives: same thread, same CTA, separate CTAs, separate kernels; same or different receiving GPU | A cost model with interaction terms, or a set of rules (which mixes are safe, which to avoid), usable as constraints by A, B and D |
| Link data and raw counters, packet counters, and if possible switch-side or SM-side counters | The mechanism behind the cost, where it can be found |

### Research questions

- **C1. Which mixes interact, and by how much?** A matrix of primitive pairs × placement (same thread, separate CTAs, separate kernels) × receiver (same or different GPU).
- **C2. Why?** Read requests and plain writes arriving on the same receive direction, ordering between them, switch arbitration; what the raw counter's extra bytes are.
- **C3. Does an interaction-aware model change the synthesized schedules?** Refit and re-solve plans 01, A and B.

### Experiments

| Id | What | Output |
|---|---|---|
| C-E1 | Mix matrix with `mcbench` (extend its roles to every pair), 8 GPUs, link and packet counters | Interaction terms |
| C-E2 | Targeted mechanism tests: plain writes into a GPU that is being read by load-reduce against one that is not; ordering variants | Which part of the combination costs |
| C-E3 | Refit the cost model and re-predict the hybrid kernels of plan 02 | Whether the refit predicts them |

**State (2026-12-04):** C-E1 to C-E3 are done ([report](../experiments/primitive_mixes/README.md)). [measured] Port capacity holds for all 10 pairs of roles on one team (busiest port at 0.88–1.02 of the ceiling), and two multimem roles share a port evenly. A port shared by multimem and plain traffic is not divided in proportion to demand: in 9 of the 10 placements where plain stores or loads touch a 4-GPU multimem team, they get 35–96 GB/s of their 344–372, including cases where only their return traffic meets the saturated direction; in one case (plain loads out of a multicast-store team) the multicast store is the loser. A single cap on plain traffic does not reproduce the hybrid AllReduce sweep of plan 02. The result is a rule for the synthesizer (do not route plain transfers through GPUs whose port multimem saturates), not a cost formula; the mechanism is not identified.

This direction connects to the earlier observability work: a parameter that decides the best schedule is invisible to timing and to packet counters.

## 6. Direction D: irregular systems

### What it means

Real clusters are not uniform: a server runs with 7 GPUs after a failure, generations are mixed, some servers have faster NICs. Templates assume identical nodes; a synthesizer can plan for what is actually there.

### Concrete example (model)

Two servers, one with a GPU out of service (8 + 7 GPUs), 400 Gb/s NIC per GPU: the model's best schedule is 1.245× as fast as ForestColl's, and column generation confirmed the bound is achievable under the model. With 800 Gb/s NICs: 1.44×. What NCCL achieves on such a system is not known, so the relevant gain (over NCCL) is unknown.

### Inputs and outputs

| Inputs | Outputs |
|---|---|
| The actual system: servers, GPUs per server, NVLink and NIC bandwidths, multimem availability | A set of trees (which GPU sends what to whom through which primitive) and its predicted rate |
| The cost model (from C), measured NIC efficiency | An executable schedule (needs an executor) |

### Research questions

- **D1. What does NCCL achieve on uneven systems?**
- **D2. How large is the gap to the synthesized optimum?**
- **D3. Can the synthesized trees be executed efficiently** (multimem inside servers, RDMA across)?

### Experiments

| Id | What | Output |
|---|---|---|
| D-E1 | Build an executor for tree schedules: multimem and plain stores inside a server, and an RDMA path across servers | Prerequisite for any multi-server test |
| D-E2 | Rent 2 H100 servers; measure NCCL on 8 + 8, 8 + 7, 8 + 6 GPUs; run the synthesized schedules | D1 and D2 |

**Decision:** D waits until A–C are under way and the executor exists; renting before that spends hardware time on building.

**State (2026-12-04):** not run; it needs two or more servers and a schedule executor ([plan 07](../experiments/irregular_systems/07_irregular_systems.md)).

## 7. Shared infrastructure

| Component | State | Needed by |
|---|---|---|
| Hyperarc program and column generation ([multimem_optimum](../experiments/multimem_optimum/README.md)) | Done for one collective | A (extend to several collectives), D |
| `mcbench` multimem harness ([multicast_teams](../experiments/multicast_teams/README.md)) | Roles, teams, hybrids, fused AllReduce | A, C |
| `mcmulti` harness: several roles and teams in one process, each with its own host thread ([common/mcmulti.cu](../experiments/common/mcmulti.cu)) | Done | A, C |
| Co-run harness with NCCL CTA control and green contexts ([small_messages_corun](../experiments/small_messages_corun/README.md)) | Done for one GEMM shape | B |
| Link data and raw counters, Nsight packet profiles | Done | A, C |
| Schedule executor (trees to kernels) | Not started | D, and for A and B to run synthesized schedules |

## 8. State and decision points

The baselines of A, B and C have been measured on the 8-GPU server (states under each direction). Against the thresholds set for them:

| Direction | Threshold | Result on the 8-GPU server | Consequence |
|---|---|---|---|
| A | Concurrent groups lose 10% or more that a joint plan removes | No loss for NCCL's rings at TP 4 × DP 2; predicted joint gain 1.00–1.05 at this size; the joint multimem plan measured 15% slower than rings | Not a main thrust at 8 GPUs. Open only for groups of 8 or more in one domain (predicted 1.3–1.5 before overlap cost), which needs a larger NVLink domain to test |
| B | A per-workload choice saves 10% or more of step time | Default best with one AllGather per layer started before its GEMMs; with chains of AllGathers issued during compute the best configuration saves 5–39% (10% or more in 3 of 7 workloads) | Open and the most promising on this server: the choice (implementation, 0, 4 or 8 SMs) depends on the workload. Next: a real model step |
| C | Supporting work | Rules found, no formula; mechanism unknown | Use the rules; a mechanism study needs NVSwitch-level counters or vendor information |
| D | Needs rental and an executor | Not run | Unchanged: 8 + 7 GPUs predicted 1.25× over ForestColl [model] |

Read together, the measurements on this server say two things. For collectives alone, with 8 GPUs behind one switch layer, today's templates (rings for small groups, two-shot multimem for the whole domain) are at or near the best of what was tried; synthesis is still predicted to matter outside this server: several servers with an NVLink-to-NIC ratio near or above 1 (plan 01, model), irregular systems (D, model), and large groups inside a rack-scale NVLink domain (A, model). For collectives next to compute (B), the fixed default is beaten on this server whenever collectives are issued while compute runs, and the best choice changes with the workload, which is the case for planning it.

Next steps, in order of cost:

1. **B on a real model step** on this server (for example FSDP on a transformer block, with parameter AllGathers and gradient ReduceScatters issued while compute runs): how often collectives are issued during compute, and whether the 5–39% of the synthetic chains carries over. Alongside it, a better model of collective time during compute, since the profile-based rule ranks configurations but mispredicts times.
2. **A at larger group sizes** needs a domain of 16 or more GPUs (for example an NVL72 rack); the measurement to make first there is the overlap cost of two layouts of 8-GPU teams.
3. **D and the multi-server predictions of plan 01** need a rental of two or more servers and the executor.

## 9. Risks

- **Related work.** TIDE (compute-communication overlap for FSDP), Flux and FlashOverlap (fused or overlapped GEMM and communication), "Every μs Matters", and NCCL's own tuner and symmetric kernels may cover parts of B. Read them before committing; for A, check how frameworks place TP and DP collectives today.
- **Strong baselines.** Gains must be measured against NCCL with tuned CTA counts and the best hand setting, not only defaults.
- **One platform.** H100 with NVLink 4; subset teams on NVL72 may behave differently.
- **Undocumented hardware.** The cause of mixing costs may not be identifiable from available counters; C may end with rules rather than a mechanism.
- **Beta APIs.** Green contexts and `torch.distributed._symmetric_memory` are marked beta or alpha.

## Sources

- Zhao et al., "ForestColl: Throughput-Optimal Collective Communications on Heterogeneous Network Fabrics", NSDI 2026. https://www.usenix.org/conference/nsdi26/presentation/zhao-liangyu
- "The Endgame of FSDP Communication: Layout-Aware Collectives on Copy Engines, RDMA, and NVSwitch" (TIDE). https://arxiv.org/pdf/2610.38228
- "Every μs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives". https://arxiv.org/html/2607.16100
- "Accelerating MoE with Dynamic In-Switch Computing on Multi-GPUs" (DySHARP). https://arxiv.org/html/2605.05607v1
- PyTorch Symmetric Memory documentation. https://docs.pytorch.org/docs/main/symmetric_memory.html
- NCCL device API documentation. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html
- Preliminary experiments of this project: [experiments/PLANS.md](../experiments/PLANS.md)
