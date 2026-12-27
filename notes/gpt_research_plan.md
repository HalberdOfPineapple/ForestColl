# When should a fused GPU kernel change its communication schedule?

Can changing which GPU sends each piece of data, or when it sends it, shorten a matrix multiplication after we have already tuned the number of communication workers?

**First test whether the division of compute work explains the sharp slowdown in ThunderKittens. Then test whether changing delivery order or forwarding paths saves time at the best worker split.**

Research priorities for one server with eight H100 GPUs, 2026-12-21. The measurements below come from existing runs. The proposed comparisons have yet to run.

## Why the first test is unusually informative

AllGather gives every GPU a copy of all input rows. In ThunderKittens, each GPU starts with its own rows of matrix A and its own columns of matrix B.

It multiplies local rows first and can start multiplying remote rows as they arrive. GEMM means dense matrix multiplication.

A thread block (CTA) is a group of threads scheduled on a streaming multiprocessor (SM). The H100 kernel assigns some blocks to communication and the rest to GEMM.

The setting counts blocks by role. It does not identify the physical SMs that ran them.

**[measured] More communication blocks increased fused time in both timing runs. The increase was much larger at the smaller of these two shapes.**

Each entry is the largest of eight GPU times. Each GPU timed a batch with CUDA events and divided by the call count. The runs used bfloat16, a two-byte number format.

| Rows of A × columns of A × local columns of B | Warm-up / timed calls | 2 communication blocks (ms) | 4 blocks (ms) | 8 blocks (ms) |
|---|---|---:|---:|---:|
| 16,384 × 16,384 × 2,048 | 1 / 5 | 1.774 | 1.920 | 2.310 |
| 16,384 × 16,384 × 2,048 | 5 / 20, correctness checked | 1.636 | untested | 2.283 |
| 32,768 × 32,768 × 4,096 | 1 / 5 | 12.204 | 12.375 | 12.783 |
| 32,768 × 32,768 × 4,096 | 5 / 20, correctness checked | 12.936 | untested | 13.812 |

The first row gives 2.310 ÷ 1.774 − 1 = 30.2% more time. Each setting has only one batch per protocol. The two protocols agree on the direction, but neither estimates run-to-run spread.

### A discrete change in compute work

The kernel assigns output tiles, rectangular pieces of the result, to compute blocks in a repeating sequence. If there is one tile left after a full round, one block must compute it before the kernel can finish. A model based only on the fraction of SMs left for compute misses this step.

| Quantity from the H100 kernel | Smaller shape | Larger shape |
|---|---:|---:|
| Output tiles per GPU, (rows ÷ 128) × (local columns ÷ 256) | 1,024 | 4,096 |
| Maximum tiles per compute block at 2 communication blocks, round up after dividing by 130 | 8 | 32 |
| At 4 communication blocks, divide by 128 | 8 | 32 |
| At 5 communication blocks, divide by 127 | 9 | 33 |
| At 8 communication blocks, divide by 124 | 9 | 34 |

For the smaller shape, 124 blocks finish 992 tiles in eight rounds. The remaining 32 tiles require a ninth round.

Equal tile durations and no waiting would give 9 ÷ 8 − 1 = 12.5% more time. This estimate describes compute work alone.

The short run already slows between two and four communication blocks while the maximum stays at eight tiles. Tile count alone cannot explain the full pattern. The unmeasured transition from four to five blocks lets us test its contribution directly.

### The same setting also changes when inputs become usable

Each communication block uses the Tensor Memory Accelerator (TMA) to copy a local tile into shared memory and multicast it through NVSwitch to every GPU. A worker signals completion after its last store for a group of rows. A compute block waits for the required number of signals before reading a remote group.

| Smaller shape, one group of 256 rows | 2 communication blocks | 4 blocks | 5 blocks | 8 blocks |
|---|---:|---:|---:|---:|
| Input tiles per group, 16,384 columns ÷ 128 | 128 | 128 | 128 | 128 |
| Signals required per group, smaller of tile count and 3 workers per block × block count | 6 | 12 | 15 | 24 |

For example, GPU 0 can start its own rows immediately. For the first group from GPU 1, GPU 0 waits for the last required signal from GPU 1. Moving more bytes early helps only if the group that GPU 0 needs becomes usable sooner.

## What the other experiments settle

### Standalone AllGather already shows a change of winner

**[measured] NCCL's multicast leads with few blocks. Ring leads with many.**

Ring forwards pieces through neighboring GPUs. A plain store writes to one peer, while a multicast store sends one copy to the switch for delivery to the whole team. Classic NVLS is a separate NCCL implementation using NVLink SHARP.

The payload is the full gathered output per GPU. Algorithmic bandwidth (algBW) is payload bytes divided by seconds per call and by one billion.

These are out-of-place transfers, with separate input and output buffers. Each cell uses the median of three runs on eight GPUs at 2 GiB per GPU.

| NCCL implementation | 2 CTAs (GB/s) | 8 CTAs (GB/s) | 64 CTAs (GB/s) | First tested CTAs at 90% of own best | First tested CTAs at 350 GB/s |
|---|---:|---:|---:|---:|---:|
| Symmetric multicast | 373.40 | 373.75 | 373.91 | 2 | 2 |
| Symmetric plain stores | 101.38 | 377.33 | 386.82 | 8 | 8 |
| Ring | 49.80 | 190.87 | 414.27 | 32 | 16 |
| Classic NVLS | 74.23 | 219.51 | 365.42 | 16 | 32 |

The fixed counts double from 2 through 64. Ring reaches 357.10 GB/s at 16 CTAs, above the common target but below 90% × 414.27 = 372.84 GB/s.

The common target is a comparison point that all four methods reach. Neither threshold proves hardware saturation.

A separate payload sweep used five runs per point. Each threshold below uses the best median for that row over sizes doubling from 32 MiB through 8 GiB.

| NCCL implementation | 32 MiB (GB/s) | 64 MiB (GB/s) | 128 MiB (GB/s) | First tested payload at 90% of own best |
|---|---:|---:|---:|---:|
| Symmetric multicast, NCCL chooses blocks | 330.13 | 350.32 | 361.66 | 64 MiB |
| Ring, 64 CTAs | 285.52 | 338.52 | 370.71 | 256 MiB |
| Symmetric plain stores, 32 CTAs | 288.51 | 328.16 | 359.22 | 128 MiB |

These comparisons change the implementation along with the schedule. They justify a selector among existing kernels.

To isolate routing, keep the instruction that moves data and the code that executes each transfer fixed. The two sweeps also leave most combinations of size and block count unmeasured.

### Fusing the operations changes the comparison

**[measured] Flux saved time for AllGather followed by GEMM and lost time for GEMM followed by ReduceScatter at the same payload.** ReduceScatter sums corresponding partial results from all GPUs and leaves each GPU with its assigned slice.

| ForestColl experiment 09, bfloat16, 8,192 rows, hidden dimension 8,192, local width 2,048, 128 MiB | Collective alone (ms) | GEMM alone (ms) | Sequential (ms) | Fused (ms) |
|---|---:|---:|---:|---:|
| AllGather then GEMM | 0.398595 | 0.366876 | 0.746412 | 0.515414 |
| GEMM then ReduceScatter | 0.384687 | 0.391628 | 0.760780 | 1.414499 |

Each call uses the slowest host time across GPUs through device completion. The analysis takes the median of 30 calls after 10 warm-ups, then the median across launches per setting. Each standalone and sequential column uses its fastest tested setting.

For AllGather, 0.515414 − 0.398595 = 0.116819 ms separates fused time from the slower standalone operation. That difference can include changes in GEMM speed, synchronization and launch costs.

The standalone times are empirical references. They do not establish how much a new schedule can save.

**[measured] ThunderKittens also has a successful ReduceScatter case.** At 16,384 square global dimensions its checked run took 1.966 ms fused and 3.041 ms sequential using the event timing above. The shapes, timing and kernels differ from Flux. Compare both on matched shapes before treating the Flux loss as an opportunity for synthesis.

### What to carry over from earlier interference tests

- **[measured] Placement matters in the two-GPU TMA push test.** Local writes slowed the transfer most when they shared the sending SMs. ThunderKittens assigns distinct blocks to the two roles. Check residency before attributing its slowdown to the same mechanism.
- **[measured] Sharing can be unequal.** In ForestColl experiment 06, simultaneous multicast and plain stores gave much more bandwidth to multicast. A model can account for total port traffic yet miss when a particular input arrives. Measure each transfer separately when testing mixed traffic.
- **[measured] Launch order matters for separate kernels.** Experiment 05 found different benefits from reserving SMs when AllGather started before GEMM and when it arrived during compute. Keep these as separate baselines. A single fused kernel assigns both roles at launch.

## Which decisions belong in ForestColl?

A broadcast tree describes how one source reaches all GPUs. A GPU can forward a piece only after receiving it.

ForestColl takes a graph of directed link capacities, chooses the number of trees per root (k), removes switches, constructs trees and restores the physical paths. The XML export describes sends and chunk counts. It leaves block assignments and input readiness to the executor.

**[model] A CPU check of the upstream single-server example produced a useful third schedule.** The idealized A100 topology has eight equal GPU links to a switch in each direction. The default solver returned k = 1 and eight trees.

This checks structure only. The example supplies no H100 timing.

| Schedule | Path for GPU 0's piece | Path for GPU 1's piece |
|---|---|---|
| Direct unicast | GPU 0 sends to each peer | GPU 1 sends to each peer |
| Ring | 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 | 1 → 2 → 3 → 4 → 5 → 6 → 7 → 0 |
| Observed ForestColl output | 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 | 1 → 0 and 1 → 2 → 3 → 4 → 5 → 6 → 7 |

Run all roots concurrently. Split each source piece into chunks so a relay can forward one while receiving the next. Save every tree and its weight, since looking only at GPU 0 would make the last two schedules appear identical.

If each source contributes P bytes, direct and Ring each send and receive 7P useful bytes per GPU. A single budget on total bytes issued per GPU cannot distinguish them.

A common multiplier on every link also preserves the continuous throughput ranking. Candidate explanations include the number of peers served together, waiting for a previous hop and the order that GEMM needs the rows.

Multicast changes the comparison. The issuer sends P useful bytes to the switch and the switch delivers a copy to every team member, including the issuer. Each GPU receives 8P across all roots.

With direct unicast each GPU receives 7P remotely and keeps its own P locally. Count the local copy when comparing output layouts.

The existing multimem model already lets the optimizer choose a transfer from one GPU to a whole team or a load that sums team values. Its measured packet costs charge each port for wire bytes.

The open problem is to predict when each group of rows becomes usable under limited workers. Keep packet costs in the port constraint and test execution limits separately.

## Proposed comparisons and decisions

### First isolate compute work, then change delivery order

Use the smaller ThunderKittens shape for diagnosis. Reserve the larger shape for checking predictions. Keep the same eight GPUs, bfloat16 layout, GEMM implementation and output checks throughout.

| **Variable** | Comparison | What would distinguish the explanations |
|---|---|---|
| **Communication blocks** | 2, 4, 5 and 8 out of 132 in the original fused kernel | A step between 4 and 5 is consistent with the extra compute tile |
| **Input availability** | Preload the full input, omit transfers, satisfy row waits in advance and retain the same compute blocks and task order | A similar step in GEMM alone would show how much the compute assignment can explain |
| **Active senders** | Hold compute at 124 blocks, run 2, 4, 5 or 8 communication blocks and leave unused blocks idle | Remaining differences can come from transfers, signaling or interference |
| **Delivery order** | Keep worker counts fixed and compare the original row order with an order that delays the first remote group, then restore it | A slower delayed case establishes sensitivity only. A useful new order must beat the original |

1. Verify the full gathered input and output against a sequential reference. Fill remote regions with fresh invalid values before each correctness check so a missing store cannot reuse a previous result.
2. In separate diagnostic runs, record the physical SM and task count per block. On each receiving GPU record when a compute block starts and ends its wait, which row group it needs and when its final tile finishes. Compare timestamps on the same GPU.
3. Inspect the blocks that finish last. If they wait for particular groups, prioritize those groups at the sender and repeat with the compute order fixed. Preserve all completion signals and verify that each signal follows the corresponding stores.
4. If compute alone explains the step and little waiting remains, tune the compute assignment first. If extra senders slow GEMM even with inputs ready, compare preloaded GEMM with transfers to a separate buffer to isolate interference.

### Test whether changing the trees earns anything beyond tuning

Use one unicast executor for direct, Ring and the exported ForestColl trees. Implement the same chunk transfer, buffer layout, memory visibility rules and completion checks for every edge. Verify that each root reaches each peer exactly once per chunk and that no relay reads unfinished data.

| **Variable** | Proposed settings | Reason |
|---|---|---|
| **Gathered output per GPU** | 32, 128 and 512 MiB | Cover the NCCL change of winner and the smaller ThunderKittens case |
| **Communication CTAs per GPU** | 2, 4, 8, 16 and 32 | Include the observed low and high worker regimes |
| **Routing** | Direct, Ring, exported trees | Separate peer fan-out from forwarding dependencies |
| **Execution** | Standalone first, then fused at 512 MiB | Determine whether the order of arrival changes the winner |
| **Chunk size** | Match first, then tune each schedule over the same legal sizes | Separate an execution choice from a routing advantage |

Start with the same worker count and payload on both sides of every comparison. A reversal in ranking matters only when paired differences change sign beyond the observed variation on both sides. A consistent win over the tuned baseline also matters even if there is no reversal.

For multicast, first combine eligible sends from the same issuer carrying the same bytes on a fixed tree. Verify team membership and local writes.

Then let the optimizer change the trees and teams. Compare against direct full-team multicast and the best fixed tree after combining sends. Only the last comparison isolates the value of choosing trees and multicast together.

### How to judge the result

Use the shared operation time (H14) and sequential time saved (H15) for new end-to-end comparisons. Interleave configurations in randomized order across at least five independent batches. Report the paired differences, their median and range.

Repeat close results in a fresh session. Keep diagnostic logging out of the timed kernel.

| Observation on held-out shapes or budgets | Research decision |
|---|---|
| The best static block split and compute assignment explain the gain | Develop a split selector. Check against the best measured static split for each shape |
| Only the transfer instruction changes the winner | Select the implementation by payload and worker budget |
| Changing arrival order helps with the same trees | Schedule chunks by when compute needs them. Compare against tuning compute order alone |
| Independent link measurements predict the winning trees | Regenerate ForestColl with those capacities and quantify the remaining loss |
| Concurrent transfers repeatedly miss those predictions | Fit a shared GPU limit from separate paired-transfer tests. Check it on unseen trees before adding it to synthesis |
| Early waits and late unfinished transfers favor different allocations | Try one role change at a safe boundary and include its synchronization cost |

Compare every choice with the fastest tested candidate on fresh batches. Report losses as well as wins. For fused work, also compare against sequential execution, tuned ThunderKittens and Flux where shapes and semantics match.

Keep multiple servers as a later test because these runs provide no measured cost for forwarding through a network card.

## Sources and reproduction

- [ThunderKittens measurements and timing protocols](../../ThunderKittens/notes/2026-12-20-parallel-fused-gemm.md) and [H100 task assignment and waits](../../ThunderKittens/kernels/parallel/ag_gemm/ag_gemm_h100.cu).
- [Benchmark](../../ThunderKittens/kernels/parallel/ag_gemm/benchmark.py) and [timers](../../ThunderKittens/kernels/parallel/common.py). The four-block timings came from the temporary run log and are absent from the published table.
- [NCCL AllGather study](../../nccl/experiments/h100-scale/allgather_reducescatter/scalability/symmetric_multicast/README.md). Filter to eight-GPU AllGather and exclude automatic settings from the fixed CTA sweep.
- [CTA sweep](../../nccl/experiments/h100-scale/allgather_reducescatter/scalability/symmetric_multicast/results/2026-11-18/calibration_summary.csv) and [payload sweep](../../nccl/experiments/h100-scale/allgather_reducescatter/scalability/symmetric_multicast/results/2026-11-18/payload_summary.csv).
- [TMA placement](../../nccl/experiments/h100x2/tma/observation/data_store_congest/README.md), [compute overlap](../experiments/compute_corun_schedule/README.md), [mixed traffic](../experiments/primitive_mixes/README.md), [Flux timings](../experiments/fused_kernel_headroom/results/2026-12-19/headroom_summary.csv) and [measurement definitions](../experiments/00_common_setup.md).
- [ForestColl paper](papers/26_ForestColl_Throughput-Optimal_Collective_Heterogeneous_Network_Fabrics.pdf), [topologies](../topologies.py), [tree generation and XML export](../pipeline_allgather.py), [multimem model](../experiments/multimem_optimum/hyperarc_lp.py) and [fused kernel research plan](research_plan_v4.md).
- For the CPU check pass both outputs of `a100_topology(1)` to `optimal_pipeline_spanning_trees` with default options. Read each path's first and last GPU.
- Before claiming novelty, compare execution tuning with [ResCCL](https://ennanzhai.github.io/pub/sigcomm25-resccl.pdf), primitive selection with ParallelKittens and T-CCL, worker allocation with Lagom and [mKernel](https://arxiv.org/abs/2609.13585).
- Compare forwarding depth with [multi-rack AllGather](https://sc26.supercomputing.org/proceedings/posters/poster_files/rpost268s2-file3.pdf). These are literature questions pending review.
