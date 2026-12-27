# Does the next operation change where a GPU should normalize a row?

**[measured] Yes, on this two-projection workload.** Keeping each intermediate residual row on the GPU that uses it next saved **4.57%** against the fastest measured choices for each operation with a replicated intermediate. Requiring both outputs on every GPU reversed the advantage of owner normalization in a single projection.

[Plan 15](15_projection.md) · [Raw records](results/2026-12-23/) · [Metric definitions](../00_common_setup.md)

| Term | Meaning | Metric |
|---|---|---|
| Search | Median of three batches of ten calls after three warm-ups each | H20 |
| Time | Median of ten batches of twenty calls after five warm-ups each | H18 |
| Savings | Within each round, 100 × (1 − candidate time / reference time). Positive means faster. | H21 |
| Error | Euclidean norm of output difference divided by reference norm | H22 |

## What crosses the network?

Each GPU multiplies its input columns by its own weight matrix. The eight products must be added to form the projection. A residual is an earlier activation added to that sum.

Root mean square normalization (RMSNorm) divides each row by the square root of its mean square plus 0.00001 and applies a shared vector of weights. The next operation may need both the normalized output and the updated residual before normalization.

NVSwitch can sum the eight contributions for an owner GPU, or multicast one value to all GPUs. An owner is the GPU responsible for a particular row. ThunderKittens (TK) can overlap matrix multiplication with the sum and distribution of the result.

## E15.1 Does overlap help after accounting for the cost of smaller matrix multiplications?

### Motivation

Splitting the output lets normalization start sooner. Splitting can also make the multiplication slower.

A serial schedule with the same groups measures the cost of exposing that parallelism. A fused AllReduce tests whether this approach can compete with an optimized kernel.

### Setup

| Choice | Values |
|---|---|
| **Schedule** | Multiply then NCCL AllReduce, TK fused AllReduce, or multiply then owner reduction, normalization and multicast |
| **Execution** | Serial or overlapping row groups, capped or uncapped normalization grid |
| Data | 16,384 rows × 8,192 output columns. Local input columns 1,024 during selection and 4,096 for transfer. All tensor inputs and outputs bfloat16. |
| Hardware | GPUs 0–7 on one H100 server. Each GPU starts with the same residual and normalization weights. Only the normalized output must be replicated. |

### Method

Each GPU times graph replays using CUDA events. Divide the largest GPU span by the number of calls. Randomize schedule order in each round and use new input seeds for evaluation.

For four groups, the first stream multiplies 4,096 rows at a time. A second stream waits for that product on every GPU. Each GPU owns 512 consecutive rows within the group.

Each owner reads sums from the switch, adds residuals, normalizes in float32 and multicasts bfloat16 rows. A barrier completes each distribution. The serial control uses one stream for both operations.

The capped kernel launches 32 blocks per GPU and loops over rows. The uncapped kernel launches one block per owned row. Both include barriers, and neither count identifies the physical multiprocessors used.

### Results

[measured] Search medians in milliseconds per complete call. The higher priority stream and removing the cap on the last group did not improve on the fixed cap.

| Schedule with 1,024 input columns per GPU | Search time (ms) |
|---|---:|
| TK fused ReduceScatter, then owner normalization and multicast, including zeroing | 1.609 |
| Four groups, higher priority, uncapped | 1.600 |
| Four groups, 32 blocks until the last group, then uncapped | 1.350 |
| Four groups, 32 blocks throughout | 1.249 |

[measured] Evaluation medians in milliseconds per call. The schedule stayed fixed across input widths. TK used the best screened allocation for each width, 80 and 24 communication blocks respectively.

| Schedule | 1,024 input columns | 4,096 input columns |
|---|---:|---:|
| NCCL then local RMSNorm | 1.680 | 2.757 |
| TK then local RMSNorm | 1.293 | 2.006 |
| One group, 32 blocks | 1.384 | 2.463 |
| Four serial groups, 32 blocks | 1.449 | 2.477 |
| Four overlapping groups, uncapped | 1.638 | 2.485 |
| Four overlapping groups, 32 blocks | **1.249** | **2.005** |

![First input width](results/2026-12-23/figures/confirm.png)

At 1,024 input columns, each horizontal bar shows median milliseconds per call for the schedule on the left. Green marks the capped pipeline.

![Second input width](results/2026-12-23/figures/transfer.png)

At 4,096 input columns, horizontal bars show median milliseconds per call by schedule. The capped pipeline and TK are nearly tied.


### Interpretation

- **Overlap paid for the split.** At 1,024 input columns the capped pipeline saved 13.83% against four serial groups and 9.76% against one group.
- **The advantage over TK depends on the workload.** At 1,024 columns it saved 3.38% [3.03%, 3.61%] in ten wins. At 4,096 columns it saved −0.24% [−2.87%, 2.83%] with five wins.
- **The block count matters.** Capping the grid saved 23.72% over uncapped overlap at 1,024 columns. These timings do not isolate the hardware cause.

## E15.2 What if both outputs must be replicated?

### Motivation

Sending only normalized rows leaves the residual available at its owner. A caller may instead require every residual row on every GPU.

Sending both outputs doubles the data delivered by the multicast stage. Computing the normalization locally requires only one multicast of the summed matrix.

### Setup

| Choice | Values |
|---|---|
| **Placement** | Owner normalization, local normalization after distributing the sum, or TK fused AllReduce then local normalization |
| **Required outputs** | Normalized rows alone or normalized rows plus the updated residual |
| Fixed | 1,024 input columns per GPU. Same four groups and 32 switch blocks for both explicit pipelines. TK uses 80 communication blocks. |

### Method

Build separate kernels for each output requirement. For local normalization, overwrite each replicated sum row with the normalized result after reading it. Time both writes when the residual is required.

### Results

[measured] Median milliseconds per call in the matched placement comparison. Each column uses a fresh process and seed.

| Placement | Normalized only | Both replicated |
|---|---:|---:|
| Owner | 1.250 | 1.929 |
| Local after switch sum and multicast | 1.517 | 1.602 |
| TK then local | 1.293 | 1.383 |

![Effect of the required outputs](results/2026-12-23/figures/placement.png)

Each pair of bars compares median milliseconds per call for one placement. Blue includes the replicated residual and green returns only the normalized output.


### Interpretation

- **The preferred placement reverses.** Compared with local normalization in the same pipeline, the owner saved 17.58% with one output and took 20.39% longer with two. All ten paired rounds agreed in each case.
- **TK is the strongest two-output baseline tested.** Its 1.383 ms includes the extra local write. The owner path took 39.40% longer.

## E15.3 Can a later projection consume the residual where it was produced?

### Motivation

An intermediate residual can stay on its owner when the next operation uses the same row assignment. This removes a multicast without dropping a required computation.

Compare this with choosing each operation independently under a replicated interface. This tests the value of changing the interface.

### Setup

| Choice | Values |
|---|---|
| **Intermediate layout** | Owner rows only or replicated rows |
| Fixed | Two projections with different weight matrices, 1,024 input columns per GPU each. Same replicated initial residual and final normalized output. |
| Reference | Best measured replicated choices, TK first and capped owner pipeline second. Also TK twice. |

### Method

| Step | Keep each row on its owner | Choose each operation independently |
|---|---|---|
| First projection | Owner stores its residual rows locally and multicasts normalized rows | TK distributes summed products and every GPU computes both outputs |
| Intermediate input | Each GPU copies its 1,024 columns of the normalized matrix | Same copy |
| Second projection | Each owner reads its retained residual rows and multicasts normalized rows | Same owner computation reads rows from a full residual copy |

Both operations and the intermediate copy run in one timed graph. The prototype allocates a full residual buffer in both cases. The private path writes and reads only the owned rows, so the experiment measures time and does not establish a memory allocation saving.

### Results

[measured] Median times and paired savings of keeping each row on its owner over each reference. The first round in [mixed.jsonl](results/2026-12-23/mixed.jsonl) gives 100 × (1 − 2.555110 / 2.678837) = 4.62% using the slowest GPU times in milliseconds per call.

| Schedule | Two projections (ms) | Median savings [range] | Wins |
|---|---:|---:|---:|
| Keep residual on owner | 2.556 | Reference candidate | — |
| Best per operation with replication | 2.677 | 4.57% [4.34%, 4.80%] | 10/10 |
| TK twice | 2.718 | 5.96% [5.86%, 6.09%] | 10/10 |

![Two projections](results/2026-12-23/figures/chain.png)

The horizontal bars show median milliseconds for two projections by schedule. Green marks the schedule that keeps each residual row on its owner.


In a fresh [rotation test](results/2026-12-23/rotate.jsonl), GPU r takes the rows previously owned by GPU (r + 1) modulo eight. It reads the residual directly from that GPU. Each GPU now reads 2,048 rows × 8,192 values × 2 bytes = 32 MiB remotely.

| Second operation in the rotation test | Median chain time (ms) | Savings against mixed [range] | Wins |
|---|---:|---:|---:|
| Keep owner | 2.557 | 4.51% [4.33%, 4.76%] | 10/10 |
| Rotate owner | 2.658 | 0.80% [0.46%, 1.07%] | 10/10 |
| Mixed reference | 2.678 | — | — |

### Interpretation

- **Changing owners consumed most of the margin.** The median paired penalty was 101 microseconds. The rotation also changes which GPU reduces each row, so this difference includes any change in contention.
- **Ownership can persist across this boundary.** The next operation reads every needed residual row locally.
- **The advantage depends on the comparison.** In the first [chain run](results/2026-12-23/chain.jsonl), retaining rows saved 20.65% against the same pipeline replicating them. The stronger mixed baseline reduces this advantage to 4.57% on fresh inputs.

## Correctness and limits

The reference sums bfloat16 local products in float32, then applies the residual and normalization. The two-projection reference rounds intermediate tensors to bfloat16. Checks cover the final output on every GPU and the required intermediate residual rows before and after each timing batch.

[measured] All 440 recorded batches passed. The largest relative error was 0.00415 or less against a threshold of 0.02. The inputs stayed fixed within each graph replay batch.

This is a synthetic two-projection chain with a shared normalization scale. It omits attention and nonlinear sublayers. It does not establish an end-to-end inference gain or a win over complete TokenWeave, FlashOverlap or compiler implementations.

The rotation is a controlled change to the assignment. A real operator may allow the next consumer to choose its row order or require a different distribution.

## Session log and files

2026-12-23 UTC on brev-4ieq2eav4, eight H100 80 GB GPUs, driver 595.71.05, PyTorch 2.13.0+cu130, CUDA 13.0 and NCCL 2.29.7. The initial standalone launcher stalled before starting ranks. The recorded jobs used a local rendezvous.

| UTC from records | Files in [results](results/2026-12-23/) | Purpose |
|---|---|---|
| 10:49–10:51 | screen, priority, cap, dynamic | Grouping, worker count and TK selection |
| 10:51–10:52 | confirm, holdsearch, transfer | Confirmation and second width |
| 10:53–10:54 | dual, place2, place1 | Output requirements and placement |
| 10:55–10:58 | chain, mixed, rotate | Intermediate ownership and stronger reference |

[CUDA kernels](norm.cu) · [Build](build.sh) · [Launcher](run.sh) · [Benchmark](bench.py) · [Two projections](chain.py) · [Summaries](summarize.py) · [Figures](make_figures.py).

Run from this directory with the PyTorch environment active, TK_ROOT pointing to ThunderKittens with the H100 extensions built, and eight idle GPUs. The following example uses a new output file. The first projection uses the dual-output library and the second uses the single-output library.

```sh
bash build.sh
NORM_LIB=bin/dual.so SINGLE_LIB=bin/single.so bash run.sh new.jsonl eval 1517 16384 1024 private rotate mixed ar80
python3 summarize.py new.jsonl
```

In the logs, ar and rs refer to TK AllReduce and ReduceScatter. The letters s, p, h, d and l mean serial, overlapped, high priority, uncapped last group and local normalization. The number after the letter counts groups and the suffix after an underscore caps the switch blocks.
