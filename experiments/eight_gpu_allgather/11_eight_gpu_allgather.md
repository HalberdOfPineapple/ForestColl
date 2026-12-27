# Plan 11 — How does the communication block count change AllGather on eight GPUs?

Written before measurement on 2026-12-21 UTC. [Research questions](../../notes/gpt_research_plan.md) · [Metrics](../00_common_setup.md)

## E11.1 — Standalone routes

### Motivation

With four GPUs, Direct won at low block counts and Ring won at high counts. With eight GPUs Ring needs more hops and Direct must serve more peers.

A repeated reversal would support using block count to select a route. A change of winner between servers of different sizes would limit the scope of a rule learned with four GPUs.

### Configuration

| Setting | Values |
|---|---|
| **Route** | Direct, Ring, default ForestColl on one equal-capacity switch |
| **Blocks per GPU** | 2, 4, 8, 16, 32 with 256 threads each |
| **Gathered output per GPU** | 32, 128, 512 MiB, equal in-place pieces |
| **Chunk per block** | 64 and 128 KiB at 32 MiB, 64 and 256 KiB otherwise. Each block must have at least one chunk |
| Fixed | H100 GPUs 0–7, one process, 16-byte unicast copies, completion signal after each send |

### Procedure

1. Reuse the plan 10 executor with eight peers. Check coverage and run five shuffled rounds with 10 warm-up and 30 timed passes.
2. Choose the faster chunk per route on the first two rounds. Compare paired times on the last three.
3. Confirm a reversal with five fresh rounds at 8, 16 and 32 blocks with the larger legal chunk for each size.

### Privileged access

None.

### Metrics

| Metric | Expectation | What it separates |
|---|---|---|
| Time and algBW (H17) | Direct may lead at low counts | Route choice at fixed chunk size versus separate tuning |
| Correct elements (H9) | Exact at batch end | Missing pieces |

## E11.2 — Fused AllGather and matrix multiplication

### Motivation

ThunderKittens gives communication and matrix multiplication different thread blocks. Giving more blocks to communication also changes how many output tiles the busiest compute block must finish.

At the smaller shape the busiest block goes from eight to nine tiles when senders increase from four to five. If the slowdown persists when compute work is fixed, we need to examine input readiness and interference.

### Configuration

| Setting | Values |
|---|---|
| **Global square dimension** | 16,384 and 32,768, local output width one eighth of dimension |
| **Communication blocks per GPU** | 2, 4, 5, 8 out of 132 blocks |
| **Kernel** | Original split, preloaded input without senders at corresponding compute count, 124 compute blocks with varying senders, delay first remote group at original split |
| Fixed | GPUs 0–7, one process per GPU, bfloat16, ThunderKittens H100 tile layout and multicast stores |
| Timing | Five randomized rounds with 5 warm-up and 20 timed calls per batch |

### Procedure

1. Compare the full gathered input and output against NCCL AllGather followed by PyTorch matrix multiplication. Invalidate remote inputs before correctness trials with active senders.
2. Compare the original split against preloaded compute. Keep the same compute task order. Compare sender counts again at fixed compute capacity.
3. Send the first group last to test sensitivity to delivery order. Collect separate diagnostic traces of waits and work distribution. Exclude instrumentation from performance comparisons.

### Privileged access

None.

### Metrics

| Metric | Expectation | What it separates |
|---|---|---|
| Fused and control time (H18) | A step at five blocks may also occur with preloaded input | Compute assignment versus communication |
| Row waits (H19) | Delaying input should increase waits | A blocked input loader versus the total operation |
| Correct elements (H9) | Exact agreement with reference | Synchronization or mapping errors |

2026-12-21 — The fused run also included the normal order through the same modified code as the controls, a sequential reference and the separate destination proposed in the research note. This last control sends data while compute uses a preloaded copy. It removes the dependency on arriving data while retaining multicast traffic.
