# When should computation change the collective algorithm?

ForestColl chooses communication trees to maximize sustained throughput. A layer can finish earlier if one GPU receives a particular input sooner, even when the last transfer finishes at the same time. Can we predict when this changes the best tree?

## What information should the planner use?

| Paper | Decision in the paper | Implication for a collective planner |
|---|---|---|
| [FlashOverlap, Algorithm 1](https://arxiv.org/pdf/2504.19519) | Group output tiles of a matrix multiplication into contiguous transfers and signal NCCL as each group finishes. | A producer can delay the start of a transfer. Changing group size changes both the wait and the transfer cost. |
| [TileLink, sections 3–6](https://arxiv.org/pdf/2503.20313#page=5) | Map pieces of tensors across GPUs and specify which pieces each computation needs. Attention can run on a separate stream from data movement. Expert routing can change the mapping at runtime. | A consumer can start when its last required input arrives. Counting bytes delivered misses this dependency. |
| [TokenWeave, section 4](https://arxiv.org/pdf/2505.11329#page=7) | Assign each complete token row to a GPU. That GPU obtains the sum across GPUs, adds the residual, normalizes the row and multicasts the result. | The GPU that finishes a reduction can also perform the next operation. Choosing that GPU determines where the next transfer starts. |
| [Syncopate, page 5](https://arxiv.org/pdf/2601.20595#page=5) | Take a communication plan as input and search for a schedule that maps computation and communication onto hardware. | Compare against a well-scheduled plan. Generating overlap automatically is already an existing capability. |

The first two papers describe opposite directions of dependence. TokenWeave connects both directions in one operation.

A planner needs to know when each input becomes available, which sets of inputs enable useful work, and where that work can legally run. A single fused kernel is one way to execute the resulting plan.

## A small example that separates routing from ordering

Assume GPU A has one indivisible piece of data for B and C. Each GPU can send one copy per time step. A transfer takes one step.

B needs two steps of independent local work after receipt. C only needs the data. Assume no multicast and that forwarding can overlap local work.

| Fixed forwarding tree | B receives at step | C receives at step | All transfers finish at step | All work finishes at step |
|---|---:|---:|---:|---:|
| A → C → B | 2 | 1 | 2 | 4 |
| A → B → C | 1 | 2 | 2 | 3 |

Both trees send the same bytes. Each has only one legal transfer order. Reversing which GPU has work reverses the preference.

This example only breaks a tie between trees. A direct send to B followed by a direct send to C also finishes in three steps.

If a switch can multicast to both GPUs in one step at the same cost as one send, both receive the data immediately. This removes the reason to choose a forwarding tree here. The harder question is whether limited switch capacity, uneven production times or a choice of reduction owner creates a benefit even after tuning the direct and multicast alternatives.

## Where to focus

**Find when the communication plan can safely be chosen independently of the computation.** Compare the best grouping and ordering on each throughput-optimal tree against the best legal tree for layer completion. Separate gains from breaking ties among equally fast trees from gains that require giving up some throughput.

**Start with a reduction followed by row normalization and distribution.** A row owner needs the complete sum before it can finish normalization. If some GPUs are busy, assigning rows elsewhere may shorten the layer. Equal GPU loads and a symmetric switch give a useful case where changing owners may buy nothing.

**Use attention as a second case.** An attention computation can process a block once its matching keys and values arrive. Check whether pairing those deliveries already captures the benefit with fixed routes. If it does, the useful choice is transfer order.

Our [standalone comparison](../experiments/allgather_routes/README.md) varied routes. Our [ThunderKittens comparison](../experiments/streaming_allgather/README.md) changed when parts of the input became usable while keeping multicast.

Neither establishes that changing routes improves a fused layer. If optimized fixed routes match joint planning across these cases, focus on grouping and placement before building a new tree solver.

## Prototype priorities after the [CPU search](../experiments/dependent_transfers/README.md)

### First target — produce a normalized row and distribute it

Start with a tensor-parallel output projection. Each GPU multiplies its local matrices and produces partial sums. Every GPU needs the sum plus the residual, normalized with the same weights and epsilon.

Build a small offline planner that emits a table of row groups, producer order per GPU, reduction owner and communication method. A GPU executor follows this table without a CPU decision per group. Start with equal owners and keep the matrix multiplication inner loop fixed.

| Decision | Strong comparison | How the candidate could win |
|---|---|---|
| When to finish a row group | ThunderKittens GEMM + ReduceScatter followed by local residual addition, RMSNorm and multicast | Stagger writes across destinations within a small set of groups. Complete all contributions for those groups early enough to normalize and multicast while later groups are computed. |
| How to reduce | Same group order with direct remote additions versus local writes followed by owner-issued switch reduction | Direct additions avoid staging. Switch reduction may avoid contention at a busy destination. Charge local storage, signals and waiting to the latter. |
| Whether to change owners | Same kernel with equal ownership and optimized order | Move work only if observed compute delays survive reordering and exceed the added distribution cost. |

The [ThunderKittens H100 kernel](../../ThunderKittens/kernels/parallel/gemm_rs/gemm_rs_h100.cu) already offsets tile order by GPU and adds into destination memory. An owner needs a completion signal from every contributor before it reads the sum. The implementation must guarantee visibility and avoid blocking the producers that would release a waiting owner.

### What counts as a win?

Compare the complete chain against a tuned matrix multiplication followed by NCCL AllReduce and residual RMSNorm, a fused GEMM + AllReduce followed by residual RMSNorm, and a matrix multiplication followed by fused AllReduce + residual RMSNorm. Candidate implementations include ThunderKittens and NCCL UBX. Check support for the required outputs and precision before timing.

Also compare the best composed ReduceScatter chain above. If the model requires a replicated updated residual, every method must return it and pay for moving it. Include layout changes, output initialization, synchronization and any per-call planning.

Use saved runs to select compatible workloads. The [Flux study](../experiments/fused_kernel_headroom/README.md) and [ThunderKittens study](../../ThunderKittens/notes/2026-12-20-parallel-fused-gemm.md) used different comparison sets. Their speedups cannot be combined to rank the kernels.

First inspect existing traces for the time between the last contribution to each group and the end of matrix multiplication. If missing, collect only those timestamps on a representative workload. Estimate how much normalization and distribution could fit there, and how much earlier completion would cost in producer time.

Time the full chain on held-out inputs against the fastest compatible baseline with the same precision, layout and output requirements. Report the slowest GPU per call, variability across paired rounds and numerical error. Compare the planner with the best fixed schedule and an exhaustive choice on small inputs to distinguish a better kernel from better planning.

### Second target — reuse the planner for attention

Use a key block and its corresponding value block as a group. Compare tuned multicast with the existing ring attention implementation and a fixed order using the same transfers. Only pursue this if ready key blocks actually wait for values and the delay reaches the end of the layer.

### Scope of paper comparisons

[FlashOverlap](https://arxiv.org/pdf/2504.19519) motivates tuning group boundaries. The local README lists support through SM89, so an H100 adaptation needs independent validation.

[TokenWeave](https://arxiv.org/pdf/2505.11329) motivates the owner-based baseline. Label an independent implementation as a reproduction and distinguish its operator from the full token-splitting pipeline.

[TileLink](https://arxiv.org/pdf/2503.20313) and [Syncopate](https://arxiv.org/pdf/2601.20595) are relevant to schedule generation. Only claim a performance comparison when an equivalent operator runs under the same conditions. A tuned fixed plan in our executor isolates the planner's contribution.


## Decision after [Experiment 15](../experiments/projection/README.md)

**[measured] Preserve the owner of a residual across operations when the next consumer permits it.** On a synthetic chain, the owner schedule saved 4.51% against the mixed replicated baseline in the rotation test. Moving every row to another owner left 0.80%.

This suggests a concrete planner input. For each tensor, record which GPUs need each row, which may compute it and how long the row must remain available. Include the cost of converting the output layout of one operator into the input layout of the next.

A useful next test is a real transformer block with two residual additions. Identify whether attention, the feed-forward network or a saved activation actually requires a complete residual on every GPU. If any consumer does, charge the full conversion before comparing schedules.

The strongest control is a hand-written implementation with the same persistent owners. A planner must show that it finds good assignments on new dependencies or avoids bad assignments when rows move. The current measurements establish the value of layout choice only.
