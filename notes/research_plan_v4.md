# Communication Planning for Fused Compute and Communication Kernels

Research plan, draft of 2026-12-19. Background experiments: [experiments/PLANS.md](../experiments/PLANS.md). The wider set of directions this plan belongs to: [research_plan_v3.md](research_plan_v3.md).

## 1. Summary

**Question.** Is there a better communication schedule for kernels that fuse a collective with a matrix multiplication, how much faster is it than existing fused kernels, and is the gain worth the cost of finding it?

- ForestColl finds the collective schedule with the highest communication speed. It assumes a very large message and enough GPU cores to drive every link at its full rate.
- Training and inference systems now often run a collective inside the same kernel as a matrix multiplication. There, communication gets few GPU cores, and messages are tens to hundreds of MiB.

**Proposal.** Build a planner for the communication half of a fused kernel. It takes the topology, the compute operation and a budget of GPU cores, and returns the schedule that minimizes the time of the whole fused operation.

**First decision.** Before any planner is built, one measurement decides whether the single-server case is worth pursuing: how far existing fused kernels are from a lower bound that no implementation can beat (section 8). The experiment is [plan 09](../experiments/fused_kernel_headroom/09_fused_kernel_headroom.md).

| Item | Content |
|---|---|
| Where it is used | A matrix multiplication fused with an AllGather or a ReduceScatter, or a collective issued while compute runs |
| What it optimizes | Time of the whole fused operation, not communication speed alone |
| What is new against ForestColl | The GPU cores that communication uses and the payload size are part of the optimization |
| What is new against existing fused kernels | The communication schedule is chosen, not fixed |
| State | Proposal. No part of the planner exists. Step 1 of section 11 was measured on 2026-12-19 (state under that section) |

## 2. Words used in this plan

| Word | Meaning |
|---|---|
| Collective | An operation in which every GPU of a group sends data to, or receives data from, the others |
| AllGather | Each of N GPUs holds one piece; afterwards every GPU holds all N pieces |
| ReduceScatter | Each of N GPUs holds a full buffer; afterwards GPU r holds piece r of the element-wise sum of all buffers |
| GEMM | A dense matrix multiplication, the main compute operation of a transformer layer |
| Payload | The bytes of the whole gathered buffer of one GPU (AllGather output, ReduceScatter input) |
| algBW | Payload ÷ time of one call, in GB/s |
| SM | Streaming multiprocessor: one of the 132 processing cores of an H100 GPU |
| CTA | Thread block: a group of up to 1024 threads that runs on one SM. A kernel with c CTAs occupies up to c SMs at a time |
| Warp | 32 threads of a CTA that execute together |
| Fused kernel | One operation that does a GEMM and a collective together, so that the GEMM works on data while other data is still moving |
| Multimem | Two instructions of the NVLink switch: a multicast store (one store that the switch delivers to every GPU of a group) and a load-reduce (one load for which the switch reads every GPU of a group and returns the sum) |
| Plain store | An ordinary store instruction to another GPU's memory over NVLink |
| Tree | The path a piece of data takes from its source GPU to all others. A schedule is a set of trees with a data rate for each |

## 3. What ForestColl assumes

ForestColl (NSDI 2026) computes, for a given network, a set of trees that reaches the highest possible communication speed. Three assumptions are built into its model. Page numbers refer to the paper in `notes/papers/`.

| Assumption | Where it appears | What it leaves out |
|---|---|---|
| Time grows in exact proportion to the data size | The bound Tcomm ≥ (M/N) · \|S ∩ Vc\| / B⁺(S) (§4, p. 5); in the released code the result is "a runtime of M·x" (`convertToRuntime` in `pipeline_allgather.py`) | Every fixed cost: starting a kernel, synchronizing GPUs, signalling each chunk |
| Chunks can be made as small as needed | The optimality proof reaches the bound only "by making chunk C infinitesimally small" (appendix, p. 21) | The cost of each chunk, and the time a tree of several hops needs before data flows on every hop |
| A GPU can issue bytes at any rate | Edge capacities are link bandwidths and nothing else | The SMs needed to issue loads and stores |

In the bound, M is the total data size, N the number of GPUs, S a set of GPUs and switches separated from the rest of the network, \|S ∩ Vc\| the number of GPUs in S, and B⁺(S) the bandwidth of the links leaving S.

The paper states the first limit itself: ForestColl "prioritizes throughput over latency" (p. 5). Its headline results are at 1 GB. It mentions SMs once, to explain poor overlap of compute and communication: "comm kernel requires more SMs to saturate bandwidth for large data transfers" (p. 12).

The multimem-aware linear program of this repository ([multimem_optimum](../experiments/multimem_optimum/README.md)) makes the same three assumptions. Its cost model changes only the bytes that each port carries.

## 4. What measurements on one H100 server show

The numbers in this section were measured on this 8-GPU server with nccl-tests, AllGather, in the series `~/nccl/experiments/h100-scale/allgather_reducescatter/scalability/symmetric_multicast` (2026-11-18). Each row is one implementation of AllGather.

AllGather on 8 GPUs with a 2 GiB payload, algBW in GB/s against the number of CTAs (median of 3 runs):

| Implementation | 2 CTAs | 4 CTAs | 8 CTAs | 16 CTAs | 32 CTAs | 64 CTAs | Smallest payload that reaches 95% of the 8 GiB speed |
|---|---|---|---|---|---|---|---|
| Multicast store | 373 | 374 | 374 | 374 | 374 | 374 | 128 MiB |
| Plain stores | 101 | 202 | 377 | 381 | 386 | 387 | 128 MiB |
| Classic NVLS | 74 | 134 | 220 | 349 | 358 | 365 | 512 MiB |
| Ring | 50 | 98 | 191 | 357 | 409 | 414 | 1 GiB |

The last column was measured at NCCL's own CTA choice for each implementation (multicast 2, plain stores 10, classic NVLS 16, Ring 24).

- **At full speed, counting link bytes is right.** Ring and multicast both run their busiest link direction at 360–375 GB/s, and their speed ratio is close to (N − 1)/N, the ratio of the bytes each sends on that direction. This is the regime ForestColl's model describes.
- **The order of the implementations reverses with the CTA count.** With 64 CTAs Ring is the fastest (414 GB/s) and multicast the third (374 GB/s). With 2 CTAs multicast is 7.5 times as fast as Ring (373 against 50 GB/s).
- **Where speed still grows with CTAs, one CTA moves a fixed amount:** about 50 GB/s with plain stores, 25 GB/s with Ring and 28–37 GB/s with classic NVLS. Multicast is already at its top speed with 2 CTAs.
- **The payload needed to reach full speed differs by a factor of about 8.** Implementations that move data in one step reach 95% at 128 MiB. Ring, which passes data through several GPUs, needs 1 GiB.

## 5. Why fused kernels change the objective

In a fused kernel the collective does not need to be as fast as possible. It needs to deliver each piece of data before the GEMM wants it, and to take as few SMs from the GEMM as possible. Two cases follow.

| Case | When it occurs | What the best schedule is |
|---|---|---|
| Compute takes longer than communication | A GEMM with much work per input byte | The schedule that delivers data in time with the fewest SMs and the least disturbance to the GEMM |
| Communication takes longer than compute | A GEMM with little work per input byte, hops over network cards, large NVLink groups | The fastest schedule under the SMs the GEMM can give up |

ForestColl solves neither case. It solves the second with an unlimited number of SMs and an unlimited payload.

Both cases occur on this server. In an earlier experiment of this series (plan 03), a 64 MiB AllGather alone took 0.26 ms next to a GEMM of about 1.5 ms: the first case. In a trial run for this plan (section 8), a 384 MiB AllGather took 1.05 ms and its GEMM 0.80 ms: the second case, though in a shape that is not typical of a model layer.

## 6. The target prototype

The prototype is a planner. It does not generate the GEMM kernel; existing systems do that (section 7). It decides how the communication inside such a kernel is done.

| Input | Example | Source |
|---|---|---|
| Topology: GPUs, switches, link bandwidths, multimem groups | 8 H100 GPUs on one NVLink switch, 478 GB/s per GPU per direction | As for ForestColl |
| Speed of one CTA for each way of moving data, against payload size | Multicast store, plain store, load-reduce | Measured once per GPU model |
| Time of the compute operation against the SMs it keeps | A GEMM that loses 17–37% when 8 of 132 SMs are taken (plan 05) | Measured once per operation shape |
| The order in which the compute operation needs its input | A GEMM that works through its input rows from first to last | From the kernel |
| Payload size and the collective (AllGather or ReduceScatter) | 384 MiB AllGather | From the model layer |

| Output | Meaning |
|---|---|
| Trees, and for each hop the instruction that moves the data | For example: all data by multicast store; or a share by plain stores |
| CTAs (or warps) used for communication on each GPU | The rest stay with the GEMM |
| Chunk size and delivery order | Which rows arrive first, and in how many pieces |

**Objective.** Minimize the time of the whole fused operation: from its start until every GPU holds its GEMM result and the collective is complete.

**Not in scope.** Generating GEMM kernels; scheduling a whole training step (direction B of research plan v3 covers that); collectives that run alone, which ForestColl and the multimem-aware optimum already cover.

## 7. Existing fused kernels

These are the systems a planner must be compared with. "Checked" says how each statement was verified.

| System | What it fuses | How the data moves | Checked |
|---|---|---|---|
| Flux (ByteDance) | AllGather + GEMM, GEMM + ReduceScatter | AllGather + GEMM on an NVLink switch: every GPU copies each peer's piece directly with a device-to-device memory copy issued from the host, one fixed pattern (two ring patterns exist for PCIe systems). The GEMM kernel waits for a flag per piece. GEMM + ReduceScatter, default options: the GEMM kernel writes its output tiles to the GPUs that keep those rows, and each GPU adds the 8 partial results in a separate step; adding inside the kernel is accepted only for float16. No multimem. No choice by payload size or SM count | Source code of the checkout on this server (version 1.1.2); runs here after a small compatibility fix for the installed PyTorch (recorded with plan 09) |
| PyTorch symmetric memory | AllGather + matmul, matmul + ReduceScatter | The AllGather is split into one piece per source GPU; a matmul on each piece starts when the piece has arrived | Source code of PyTorch 2.13 |
| FlashOverlap (EuroSys 2026) | GEMM + AllReduce, GEMM + ReduceScatter | The GEMM kernel signals finished output tiles; NCCL sends groups of tiles on a second stream | Its README. It does not support H100-class GPUs (listed as future work) and has no AllGather + GEMM |
| NCCL next to a GEMM, not fused | Any | Two separate kernels, one after the other or at the same time on two streams | Plans 03 and 05 of this series |

- **None of these systems chooses its communication schedule** from the topology, the SM budget or the payload size, and none uses multimem inside a fused kernel. That is the opening for this work.
- **Whether the opening is large enough to matter is the first research question.**

## 8. How a gain will be judged

Four reference times are needed for every workload. Each answers a different question.

| Reference | What is run | Question it answers |
|---|---|---|
| Sequential | The collective with its best CTA count, then the GEMM | How much does fusing gain at all? This is the fair comparison for fusion itself |
| Split into pieces, not fused | PyTorch's fused operators: the collective is split into one piece per GPU, and a GEMM on each piece runs while other pieces move | How much of that gain needs no fused kernel? The two kernels cannot simply run at the same time, because one needs the other's output |
| Existing fused kernel | Flux; PyTorch's fused operators | What must a planner beat? |
| Lower bound | The larger of two times: the GEMM alone with its input already on the GPU, and the fastest collective alone | How much is left for anyone to gain? |

The lower bound holds for every implementation, because a fused operation must still do all of the compute and all of the communication. It is a bound and not a baseline: it may not be reachable, since a GEMM cannot work on data that has not arrived. The distance between the existing fused kernel and the bound is the most that a better communication schedule can ever gain.

**Trial run (2026-12-19, not a result).** Flux's own benchmark was run once on 8 GPUs to check that it works: bfloat16, gathered input 4096 × 49152 (384 MiB), weight 1536 × 49152 per GPU, 10 timed calls, values of GPU 0.

| Reference | Time | How it was obtained |
|---|---|---|
| Sequential | 1.85 ms | NCCL AllGather with its default CTA count (1.05 ms), then PyTorch's GEMM (0.80 ms) |
| Existing fused kernel | 1.49 ms | Flux AllGather + GEMM |
| Lower bound, provisional | 1.05 ms | The larger of 1.05 ms and 0.80 ms. Provisional because the collective was not tuned |

- In this one shape, fusing saved 0.36 ms of the sequential 1.85 ms (19%), and 0.44 ms of the fused 1.49 ms (30%) lies above the provisional bound. Communication is the longer of the two operations here.
- The shape is not typical of a model layer: its input is 49152 wide, four times a usual hidden size, which makes the payload large for the GEMM's work. Plan 09 uses a hidden size of 8192 and varies the GEMM's work per payload byte.
- These numbers come from one untuned run and must not be quoted as findings.

## 9. Research questions

| | Question | Why it matters | How it is answered | Needs GPUs |
|---|---|---|---|---|
| 1 | How far are existing fused kernels from the lower bound, across GEMM shapes and payload sizes? | It bounds the gain of the whole project on one server | Plan 09 | Yes |
| 2 | Where does that distance come from: SMs taken from the GEMM, a slow transfer, or data arriving in an unhelpful order? | Only the first two can be changed by a planner's choice of instruction and CTA count; the third by its delivery order | Flux with its transfer method and CTA settings varied; SM counters | Yes |
| 3 | How fast is one CTA, and one warp, for each instruction and payload size, inside a kernel that also computes? | These are the planner's inputs. Existing data varies CTAs only for kernels that do nothing else | A test kernel in which some warps compute and others issue stores | Yes |
| 4 | What does a GEMM lose for each SM it gives up? | The other side of the trade | Extends plan 05 (17–37% for 8 SMs on a square GEMM, 4% for 4 SMs on attention) | Yes |
| 5 | Does the best schedule change with the SM budget, or only its speed? | If the trees do not change, a tuning table is enough and no optimizer is needed | The linear program of this repository with one more limit per GPU (section 10) | No |
| 6 | Does delivery order matter, and what does a tree of several hops cost before the first data arrives? | It decides whether tree depth must enter the objective | Model first; then Flux with its copy order changed | Partly |
| 7 | Where does topology matter? | On one switch there is little topology to optimize | The model on several servers and on rack-size NVLink groups | No |
| 8 | What is the gain against tuned baselines on a real model layer? | The claim of the project | The prototype against the four references of section 8 | Yes |
| 9 | What does planning cost? | ForestColl runs once per network. This planner depends also on operation shape, payload and SM budget | Solve times; whether a precomputed table per GPU model is enough | No |

## 10. How the model would be extended

Two additions to the linear program in [multimem_optimum](../experiments/multimem_optimum/README.md).

1. **A limit on CTAs for each GPU.** For GPU g: the sum over all hops that g issues of (data rate of the hop ÷ speed of one CTA for that hop's instruction) must not exceed the CTAs given to communication on g. The limit is linear, like the existing port limits.
2. **A fixed-cost term outside the program.** Predicted time = payload ÷ (speed of the schedule) + (tree depth + number of chunks) × fixed cost per step. The number of chunks is then chosen for each payload size.

Solving the first for every CTA budget gives the best communication speed as a function of the budget. Two properties of that function are useful:

- **Each extra CTA helps less than the one before.** The optimum of a linear program is a concave function of a resource limit.
- **Its slope is the value of one more CTA for communication, in GB/s.** In the case where communication takes longer than compute, the best split is where this slope equals what the GEMM loses by giving up one CTA.

Known weakness: speed does not grow in proportion to CTAs near full speed (section 4), so a single speed per CTA is an approximation. A version with several linear pieces from the measured curves would be closer.

## 11. Experiments and decisions

| Step | What | Cost | Decision |
|---|---|---|---|
| 1 | Plan 09: the four references of section 8 for Flux AllGather + GEMM and GEMM + ReduceScatter on this server, across GEMM shapes and payload sizes | About one day, all 8 GPUs | If the fused kernel is within 5% of the lower bound in every shape, close the single-server case. If it is 10% or more above the bound in shapes that real models use, go to step 3 |
| 2 | The CTA limit in the linear program, solved for one H100 server and for 2–8 servers | No GPU | If the trees are the same for every budget, the planner reduces to a table; say so and scale the project down |
| 3 | Attribute the distance found in step 1 (research question 2) | Days, all 8 GPUs | Continue only with the part a planner can change |
| 4 | A test kernel that mixes compute warps and communication warps (research question 3) | Weeks | Supplies the planner's inputs |
| 5 | Prototype and evaluation (research question 8) | Months | Thresholds as in research plan v3: 10% or more of operation time against the best existing fused kernel |

Steps 1 and 2 are independent and cheap. Nothing after them should start before both are read together.

**State (2026-12-19).** Step 1 is done for 9 shapes per operation (hidden size 8192, payloads of 32, 128 and 512 MiB; bfloat16, and float16 for one variant of GEMM + ReduceScatter); report: [fused_kernel_headroom](../experiments/fused_kernel_headroom/README.md). Step 2 is not started. All numbers below are [measured] on this server.

| Operation | Fused kernel (Flux) against the sequential arm | Share of the fused kernel's time above the lower bound | What the time above the bound looks like |
|---|---|---|---|
| AllGather + GEMM, 128 and 512 MiB | 11–39% faster | 8.6–22.7% | About 0.1 ms per call in 4 of 6 shapes; a GEMM kernel 8–9% slower than PyTorch's in the other 2 |
| AllGather + GEMM, 32 MiB | From 29% slower to 5% faster | 36.7–41.4% | The same 0.1 ms per call |
| GEMM + ReduceScatter, bfloat16 (partial results added in a separate step) | 40–126% slower | 50.4–72.3% | Grows with the payload, as a transfer at 116–174 GB/s would |
| GEMM + ReduceScatter, float16 (added inside the kernel) | 32–106% slower | 45.1–69.5% | The same pattern, at 107–200 GB/s |

- **Neither threshold of step 1 gives a clean answer.** No shape is within 5% of the bound, and most are 10% or more above it, so by the rule the work continues with step 3. The content of the result is more specific than the rule.
- **AllGather + GEMM at 128 MiB and above leaves little for a planner on one server.** Flux already hides the shorter part behind the longer one; the remainder is a fixed cost per call and the speed of its GEMM kernel, neither of which a choice of communication schedule changes.
- **AllGather + GEMM at 32 MiB is open.** The fixed cost per call decides there, and the lower bound must be repeated with the fastest AllGather known at that size.
- **GEMM + ReduceScatter has the most room.** No existing kernel overlaps it successfully on this server, with the reduction outside or inside the kernel, so the fastest existing way is the sequential arm, 26–49% above the lower bound. Flux's kernel delivers its output at about half the speed of NCCL's ReduceScatter and hardly overlaps the delivery with the GEMM.
- **Why a transfer issued from inside the computing kernel is slow is the next question.** It is research question 3 in a concrete form, and the first place where a different way of moving data (for example the switch's load-reduce, which plan 00 of this series ran correctly on bfloat16) could be tried against an existing kernel. That idea is untested.
- **The case this plan is about was not tested.** In step 1 the GEMM had the whole GPU. What communication costs in SMs shows only when another kernel needs them, which is research question 3.

## 12. Expectations and risks

These are expectations before the measurements, not results.

- **One 8-GPU server, compute longer than communication: a small gain is expected.** For AllGather and ReduceScatter alone, plain stores already send the fewest link bytes ((N − 1)/N of the payload, against 1 for multicast). What a planner can still gain there is SMs returned to the GEMM.
- **One server, communication longer than compute: open.** The trial run shows such a shape exists and that Flux is well above the provisional bound in it.
- **Collectives issued while compute runs: a gain was measured, but against NCCL.** Plan 05 found 0.61–0.95 of the default's step time for chains of AllGathers. No fused kernel was in that comparison.
- **Several servers and rack-size NVLink groups: the largest predicted gain, not testable here.**

| Risk | Consequence |
|---|---|
| On one server the choice reduces to about ten configurations | The result is a tuning table, not a synthesis method. Step 2 detects this early |
| The device-to-device copy that Flux uses may need no SMs at all | Then SM savings cannot be the source of a gain against Flux. Research question 2 checks this first |
| The lower bound may be far from reachable | A large distance in step 1 would overstate the opportunity. Step 3 attributes it before anything is built |
| Flux on this server is a patched build on newer software than it was written for | Its numbers may understate what Flux can do. Plan 09 cross-checks its GEMM against PyTorch's |
| Only one server is available | Every multi-server statement stays a model prediction |
| Related systems (TileLink, Triton-distributed, COMET) were not read | They may already choose transfer patterns automatically. Read before step 3 |

## Sources

- Zhao et al., "ForestColl: Throughput-Optimal Collective Communications on Heterogeneous Network Fabrics", NSDI 2026. Paper in `notes/papers/`.
- Flux: "FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion". https://arxiv.org/pdf/2406.06858 ; code https://github.com/bytedance/flux
- FlashOverlap: "Efficient and Adaptable Overlapping for Computation and Communication via Signaling and Reordering", EuroSys 2026. https://arxiv.org/abs/2504.19519
- PyTorch Symmetric Memory documentation. https://docs.pytorch.org/docs/main/symmetric_memory.html
- AllGather and ReduceScatter with symmetric multicast, 2 to 8 GPUs: `~/nccl/experiments/h100-scale/allgather_reducescatter/scalability/symmetric_multicast/README.md`
- Experiments of this project: [experiments/PLANS.md](../experiments/PLANS.md), in particular plans 03 and 05.
