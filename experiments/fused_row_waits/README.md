# Why do more sender blocks slow fused AllGather when compute work stays fixed?

**[Measured] Waiting for row completion restored the slowdown even when compute already had all the data.** Adding senders with waits cost time in every round. With the same transfers and no waits, the change varied in sign.

[Plan 12](12_fused_row_waits.md) · [Earlier experiment](../eight_gpu_allgather/README.md) · [Metrics](../00_common_setup.md) · 2026-12-21 UTC · GPUs 0–7.

| Compute reads preloaded data while senders write elsewhere | Median change from 2 to 8 senders | Range across 10 rounds |
|---|---:|---:|
| Wait for each remote group | +0.3732 ms | +0.2898 to +0.6333 ms |
| Skip waits | +0.0102 ms | −0.1231 to +0.1267 ms |

## Background and measurements

AllGather gives each GPU every GPU's rows of matrix A. A matrix multiplication (GEMM) multiplies these rows by the local columns of B. The fused ThunderKittens kernel starts computing local rows while other thread blocks copy input rows over NVLink.

| Word | Meaning | Metric |
|---|---|---|
| Sender block | A group of threads assigned to move input tiles | |
| Worker | One thread issuing copies through the Tensor Memory Accelerator in a sender block | |
| Signal | An increment delivered to each GPU's counter for a group of 256 rows | |
| Poll | A read of that counter by a compute block's input loader | |
| Operation time | Largest CUDA event time among GPUs for 20 calls divided by 20, in ms | H18 |
| Loader wait | Sum of remote waits per loader, maximum across compute blocks and GPUs in a separate diagnostic call, in µs | H19 |
| Correctness | Number of gathered input and GEMM output elements differing from sequential execution | H9 |

For example, GPU 1 copies a group of rows in tiles to all GPUs through NVSwitch. Each worker signals after finishing its last tile for that group. GPU 0's loader waits for every expected signal before loading those rows.

| Example with 8 sender blocks | Value |
|---|---|
| Workers per sender and signals needed for one group | 3 workers × 8 blocks = 24 signals |
| First timing batch, 6 senders and a pause between polls | GPU 2 gave the longest average at 1.8898 ms per operation |

## Shared setup

| Setting | Value |
|---|---|
| Machine | brev-4ieq2eav4, eight H100 80 GB GPUs 0–7 in PCI bus order, one NVSwitch fabric, all pairs NV18 |
| Software | Driver 595.71.05, CUDA 13.0, Python 3.12.3, PyTorch 2.13.0+cu130, reported NCCL 2.29.7, one process per GPU |
| Input | bfloat16, 16,384 × 16,384 gathered A (512 MiB per GPU), 16,384 × 2,048 local B |
| Execution | 132 blocks of 384 threads per GPU, 124 compute blocks for controls, unused blocks return immediately |
| Batches | 10 shuffled rounds, 5 warm-up calls and 20 measured calls per setting per round |
| Checks | Invalidate outputs and missing inputs before a separate check per batch. Require exact agreement with NCCL AllGather followed by PyTorch GEMM |

Subtract within each round before taking the median. Brackets give the smallest and largest difference in the ten rounds. A positive difference means the first named setting took longer.

## E12.1 — Restoring the waits

### Motivation

Previously, moving the transfers into a separate buffer also removed waiting. This made it impossible to tell whether memory placement or waiting explained the change.

Here the compute input stays fully populated in both separate-buffer cases. Waiting serves no correctness purpose there. It lets us measure the effect of tying compute progress to the sender's signals.

### Setup

| **Variant** | Compute input | Senders and waits |
|---|---|---|
| Live input | Received rows | Three workers per block, wait for all signals |
| Separate, wait | Preloaded | Same waits, multicast into another buffer |
| Separate, no wait | Preloaded | Same multicast into another buffer, skip waits |
| One worker | Received rows | One worker per block, wait for all signals |
| Pause polling | Received rows | Three workers per block, request 256 ns sleep after each unsuccessful poll |
| **Sender blocks per GPU** | All five variants | 2, 6, 8 |
| Original reference | Received rows | Unmodified ThunderKittens with 2 sender and 130 compute blocks |

### Method

1. Keep the order of compute tiles fixed across the controls. Verify the separate destination when it receives the multicast.
2. Compute the change from two to eight senders in each variant. Subtract the change without waits from the change with waits in the separate buffer cases.
3. Compare six senders with one worker each against two with three workers each. Both send six signals per row group.
4. Record wait start and end times in separate instrumented calls. Exclude those calls from timing.

### Results

![Time against sender count](results/2026-12-21/figures/controls.png)

Figure: horizontal groups show sender blocks per GPU. Colors identify the five variants in the legend. Dots show median operation time in ms and bars cover all ten rounds.

The first three numeric columns give median times in ms. The final column gives paired differences in ms.

| Mode | 2 blocks | 6 blocks | 8 blocks | 8 minus 2 (ms) |
|---|---|---|---|---|
| Live input | 1.8693 | 2.0824 | 2.2129 | 0.3470 [0.2891, 0.4738] |
| Separate, wait | 1.8367 | 1.8959 | 2.2196 | 0.3732 [0.2898, 0.6333] |
| Separate, no wait | 1.8235 | 1.8334 | 1.8473 | 0.0102 [-0.1231, 0.1267] |
| One worker | 1.9232 | 1.8782 | 2.0416 | 0.1227 [0.0339, 0.1373] |
| Pause polling | 1.8638 | 1.9033 | 2.2227 | 0.3673 [0.2960, 0.4663] |

Maximum accumulated loader wait in µs in one diagnostic call per setting. The no-wait variant skips these reads.

| Mode | 2 blocks | 6 blocks | 8 blocks |
|---|---|---|---|
| Live input | 242.3 | 242.8 | 560.4 |
| Separate, wait | 165.3 | 258.9 | 557.7 |
| One worker | 411.6 | 161.8 | 426.2 |
| Pause polling | 172.7 | 437.8 | 577.2 |

Selected comparisons in ms. Positive rounds count how often the difference exceeded zero. The [complete table](results/2026-12-21/main/tables.md) also compares live variants against the original kernel.

| Comparison | Median [min, max] (ms) | Positive rounds |
|---|---|---|
| Original time | 1.8287 [1.7318, 1.8627] | 10 |
| Extra sender penalty with waits | 0.4257 [0.1631, 0.6574] | 10 |
| Six workers, six blocks minus two | 0.0270 [-0.0922, 0.3423] | 6 |
| One worker minus three, eight blocks | -0.1746 [-0.2504, -0.1313] | 0 |
| Pause minus live, eight blocks | 0.0078 [-0.0792, 0.0597] | 6 |

### Interpretation

- **Waiting restored the penalty.** The extra sender penalty with waits was positive in all ten rounds. The input and destination addresses have the same roles across both separate-buffer controls. Even with ready data, requiring compute to observe completion was sufficient to reproduce the pattern.
- **One worker helped at eight senders.** This reduced the time in every round but also changed both the number of simultaneous copies and the number of signals. Spreading six workers across six blocks instead of two gave mixed results.
- **Pausing between polls had no clear benefit.** At eight senders, differences spanned both signs. This test covers one requested pause duration.
- **The original two-sender kernel retained the lowest median among usable variants.** Its median was 1.8287 ms. With eight senders, one worker per block still took a paired median 0.2158 ms longer than that reference.

## E12.2 — Combining completion signals

### Motivation

Reducing the worker count improved the eight-sender case. One possible reason is that fewer workers update the same remote counter.

A local counter can collect all completions before the last worker signals remote GPUs. Counting also adds work. A second control uses the same counter and preserves every remote signal.

### Setup

| Setting | Values |
|---|---|
| **Sender blocks per GPU** | 2 or 8 with three workers each, 124 compute blocks |
| **Completion method** | Every worker signals directly, every worker counts then signals, or only the last worker signals after counting |
| Fixed | GPUs 0–7, live input, same shape and tile assignment within each sender count, 10 rounds of 5 warm-up and 20 timed calls |

### Method

1. Keep the copy assignment fixed. In the counted variants each worker increments a local counter after finishing its last store to a row group.
2. Use an atomic increment with acquire and release ordering so the last worker observes earlier completions. In the combined version only this worker sends a signal and the receiver waits for one.
3. Compare combined time with each control within a round. Counted means that every worker counts and signals. Live means that every worker signals directly.

### Results

![Completion methods at fixed worker count](results/2026-12-21/figures/signals.png)

Figure: x groups the sender block counts. Blue means direct signals, orange means each worker counts and signals, and green means only the last worker signals. Dots show median operation time in ms and bars span all ten rounds.

| Signal method | 2 senders (ms) | 8 senders (ms) | 8 minus 2 (ms) |
|---|---|---|---|
| Every worker | 1.8386 | 2.2396 | 0.4310 [0.3325, 0.6301] |
| Count then signal all workers | 1.7924 | 2.1745 | 0.3651 [0.2446, 0.5589] |
| Count then signal once | 1.8044 | 2.3456 | 0.5465 [0.3421, 0.6642] |

| Combined minus comparison | 2 senders (ms) | 8 senders (ms) |
|---|---|---|
| counted | 0.0449 [-0.1462, 0.4217] | 0.1929 [0.0483, 0.3098] |
| live | -0.0155 [-0.1122, 0.2852] | 0.0928 [-0.0399, 0.2907] |

### Interpretation

- **Combining signals did not remove the sender penalty.** With eight sender blocks the combined version used one remote update per group instead of 24. It still took longer than the two-sender version in every round.
- **The extra local work matters to interpretation.** Combining signals was slower in all rounds than counting and sending every signal at eight blocks. Against direct signals the difference varied in sign. This implementation gives no evidence of a reliable speedup.

## Scope and limits

The strongest finding concerns the dependency between the receiver and its next group of input rows. These measurements cannot distinguish a slow final copy, delayed visibility of completion or contention while waiting. The next comparison should record the last sender completion and the first consumer use for each group with a shared timing reference.

We tested one shape on one server and reused inputs within each batch. The diagnostic kernel recorded one call and spilled registers to local memory. Its wait times can overlap useful work and cannot be added to GEMM time.

The original reference uses more compute blocks than the controls. It is a practical performance target. The causal comparisons use equal compute counts within each run.

## Session log

| UTC on 2026-12-21 | Activity | Result |
|---|---|---|
| 21:31:52–21:32:03 | GPU 0–7, input and waiting controls | 160 batches, 0 rejected, 0 wrong checked elements |
| 21:33:57–21:34:02 | GPU 0–7, signal methods | 60 batches, 0 rejected, 0 wrong checked elements |

## Files and reproduction

- [Builder](../eight_gpu_allgather/build.py) and [benchmark](../eight_gpu_allgather/fused.py) extend the previous harness. The ThunderKittens source revision and digest are recorded in both setup files.
- [First setup](results/2026-12-21/main/setup.json), [times](results/2026-12-21/main/times.jsonl) and [traces](results/2026-12-21/main).
- [Second setup](results/2026-12-21/signals/setup.json), [times](results/2026-12-21/signals/times.jsonl) and [comparisons](results/2026-12-21/signals/tables.md).
- [Analysis](make_figures.py) rebuilds both sets of tables and figures with `python make_figures.py results/2026-12-21` in the forestcoll environment.

For a new allocation set TK_ROOT to the recorded ThunderKittens checkout and OUT to a new results directory. From this directory use the PyTorch environment. Build before each run because the two controls have different kernel arguments.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1
ROW_WAITS=1 python ../eight_gpu_allgather/build.py
ROW_WAITS=1 torchrun --master-addr=127.0.0.1 --master-port=29531 --nproc-per-node=8 ../eight_gpu_allgather/fused.py "${OUT:?}/main"
COMBINE=1 python ../eight_gpu_allgather/build.py
COMBINE=1 torchrun --master-addr=127.0.0.1 --master-port=29531 --nproc-per-node=8 ../eight_gpu_allgather/fused.py "${OUT:?}/signals"
```
