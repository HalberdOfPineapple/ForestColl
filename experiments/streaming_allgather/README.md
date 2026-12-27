# Can GEMM start using a row before AllGather finishes it?

**[Measured] With 512 output columns per GPU, starting with part of each row and sending several groups of rows concurrently saved 7.51% of the tuned ThunderKittens time. A fresh process saved 7.39%.** At 2,048 columns the modified kernel lost three of ten rounds.

[Plan 13](13_streaming_allgather.md) · [Measurements](../00_common_setup.md) · [Live results and next decisions](results/2026-12-22/progress.md) · 2026-12-22 UTC · GPUs 0–7.

## How the input arrives

Each GPU starts with a different slice of matrix A. AllGather delivers all slices to every GPU. Each GPU performs a matrix multiplication (GEMM) using A and its own columns of matrix B.

ThunderKittens assigns some thread blocks to the transfers and the rest to GEMM. Each sender uses the Tensor Memory Accelerator to copy a tile. A multicast store sends that tile through NVSwitch to all eight GPUs.

Each sender worker signals completion after its last tile for a group of rows.

A complete group of rows contains many columns. GEMM processes these columns in order, so it can begin before the final column arrives. [Experiment 12](../fused_row_waits/README.md) showed that waiting for completion can slow the operation even when the data is already present.

| Example on GPU 0 waiting for GPU 1 | Original | Selected schedule at width 512 |
|---|---|---|
| Input being sent | 256 rows × 16,384 columns per group | Same |
| Group size at two bytes per element | 8 MiB | 8 MiB |
| First readiness signal required by the loader | All workers finish their share of 8 MiB | All workers for that group finish their share of the first 2 MiB |
| Work on subsequent columns | No additional waits for that group | Wait before each later 2 MiB part |
| Sender assignment on GPU 1 | Two blocks divide the full sequence of input tiles | Four blocks start on groups 0, 1, 2 and 3 respectively, then handle groups 4, 5, 6 and 7 |

For example, the first block sends part of group 0 while the second sends part of group 1. Once GPU 0 sees all required signals for the first part of group 0, its input loader can start reading columns 0–4,095. The computation accumulates partial sums in the original column order.

## How to read the measurements

| Term | Definition | Metric |
|---|---|---|
| Width | Output columns computed by one GPU | |
| Search time | Largest CUDA event duration across GPUs divided by 10 calls after 3 warm-ups, median of 3 shuffled rounds | H20 |
| Evaluation time | Largest CUDA event duration across GPUs divided by 20 calls after 5 warm-ups, median of 10 shuffled rounds in a new process | H18 |
| Time saved | Within a round, 100 × (1 − candidate time ÷ reference time). Report median [minimum, maximum] in percent and number of wins | H21 |
| Correctness | Positions unequal to the complete reference input or output in a separate call before every timing batch | H9 |

For the first round at width 512 the slowest GPU averages were 1.494406 ms for the candidate and 1.615640 ms for the original. The paired saving was 100 × (1 − 1.494406 ÷ 1.615640) = 7.50%. The reported median uses all ten pairs.

## Shared setup

| Item | Value |
|---|---|
| Machine | brev-4ieq2eav4, H100 80 GB GPUs 0–7 in PCI bus order, one NVSwitch fabric, all pairs NV18 |
| Software | CUDA 13.0, driver 595.71.05, PyTorch 2.13.0+cu130, reported NCCL 2.29.7, Python 3.12.3 |
| Build | ThunderKittens 67845f5f, H100 kernel compiled for SM90a using its own build flags. Both implementations in one extension |
| Compute | One process per GPU, 132 blocks of 384 threads per GPU, unchanged 128 × 256 output tiles and GEMM order |
| Input | bfloat16. The initial studies use 16,384 × 16,384 gathered A, 512 MiB per GPU. Each GPU owns 2,048 rows initially |
| Validity | Clear remote positions and outputs to invalid values, run the kernel, compare every input and output element with NCCL AllGather followed by PyTorch GEMM. Exclude studies with errors |

## E13.1 — Testing a schedule selected on separate data

### Motivation

A better sender count might be enough to hide communication. To measure an additional benefit, compare against the original kernel tuned separately for each shape.

A shorter wait for the first columns also adds more waits later. A wider output requires more work per input byte and could hide the original wait. Hold the input fixed while varying output width.

### Setup

| Setting | Values |
|---|---|
| **Width** | 512, 1,024 and 2,048 in the initial studies |
| **Original sender count** | 1, 2, 3, 4, 5, 6, 8, 12, 16 |
| **Modified whole group** | 1, 2, 3, 4, 6 or 8 sender blocks with 1–3 active workers per block |
| **Earlier signals** | 1, 2, 4 or 8 blocks with 1 or 3 workers each, 2, 4 or 8 parts per group |
| **Concurrent groups** | 2, 4 or 8 blocks with 3 workers each, 2 or 4 groups that evenly divide the block count, 1 or 4 parts |
| Fixed | Shared setup above. Every additional sender removes one compute block |

### Method

1. Shuffle all 61 configurations within each search round. Select the original and modified schedules with the smallest median search times. Save the choices before launching the evaluation.
2. Use a new process and fresh random inputs for evaluation. Compare the candidate with the selected original, the same modified code with one whole group at a time (Matched), the best of each modified family and sequential execution.
3. Deduplicate identical settings. Require at least 3% median savings and nine wins in ten rounds against the selected original before repeating the frozen choices with another seed in another process. Apply the same criterion to the repeat.

### Results

![Operation time for the three initial shapes](results/2026-12-22/figures/early.png)

Figure: x identifies local output width and process, y gives milliseconds per call. Blue shows the tuned original, green the chosen schedule and orange the matched whole-group control. Dots show medians and bars span ten shuffled rounds.

**[Measured] Evaluation times in ms.** The saving column compares the candidate to the original within each round. Sequential runs NCCL followed by PyTorch GEMM. All chosen schedules used three workers per sender.

| Width | Process | Original | Candidate | Matched | Sequential | Saved vs original (%) |
|---|---|---|---|---|---|---|
| 2048 | evaluation | 1.7621 | 1.6852 | 1.7495 | 2.8877 | +3.36 [-6.23, +12.15] · 7/10 |
| 512 | evaluation | 1.6156 | 1.4944 | 1.7210 | 1.7461 | +7.51 [+7.27, +7.84] · 10/10 |
| 512 | repeat | 1.6149 | 1.4951 | 1.7325 | 1.7491 | +7.39 [+7.02, +7.56] · 10/10 |
| 1024 | evaluation | 1.6172 | 1.5304 | 1.6172 | 2.0838 | +5.36 [+5.31, +5.44] · 10/10 |
| 1024 | repeat | 1.6180 | 1.5295 | 1.6195 | 2.0850 | +5.47 [+4.65, +5.74] · 10/10 |

| Output width | Original senders | Selected senders | Parts of each group | Groups in parallel |
|---|---|---|---|---|
| 512 | 2 | 4 | 4 | 4 |
| 1,024 | 2 | 2 | 4 | 2 |
| 2,048 | 2 | 2 | 2 | 1 |

### Interpretation

- **At width 1,024 the sender count is identical.** Both kernels leave 130 compute blocks. The modified schedule won every evaluation and repeat round against the original and against the matched control. Changing how input becomes usable helped beyond choosing the block count.
- **Width 512 shows the largest saving of the three.** Its selected schedule changes both sender count and delivery. The fixed-sender comparison below separates the two delivery changes.
- **Width 2,048 remains inconclusive.** The range contains both gains and losses. More compute per input byte could hide the original wait. This timing experiment does not identify which particular waits overlap computation.

## E13.3 — What contributed to the saving at width 512?

### Motivation

When a worker finishes part of a row group, it can either signal immediately or keep copying until the entire group is ready. A separate choice assigns workers to the same or different groups.

The winner at width 512 changed both decisions. The search also skipped several sender counts in the original kernel. Test each decision and check whether a denser search removes the benefit.

### Setup

| Setting | Values |
|---|---|
| **Modified assignment** | 1 or 4 parts crossed with 1 or 4 concurrent groups. Four senders, three workers each, 128 compute blocks |
| **Original sender blocks** | Every integer 1–16, plus 24, 32, 48 and 64 |
| Fixed | GPUs 0–7, 512 MiB gathered A, width 512, same tile layout and build, 10 shuffled evaluation rounds |

### Method

1. Freeze the previously selected schedule. In a new process, compare all four assignments and all 20 original settings in every round.
2. Compare against the two-sender original chosen in the earlier search. Check separately whether another original setting achieved a lower median on these same rounds.

### Results

![Original counts and delivery combinations](results/2026-12-22/figures/factors.png)

Figure: left x shows original sender counts on a doubling scale. Right x shows parts per group with one group in orange and four in green. Both panels show median ms per call and full ranges over ten rounds.

**[Measured] Four sender blocks.** Savings use the two-sender original as reference. Its 1.6143 ms median was also the lowest of the [20 original medians](results/2026-12-22/initial_tables.md).

| Parts | Groups | Time (ms) | Saved vs original with two senders (%) |
|---|---|---|---|
| 1 | 1 | 1.7496 | -8.42 [-9.41, -5.47] · 0/10 |
| 1 | 4 | 1.6236 | -0.53 [-0.85, -0.45] · 0/10 |
| 4 | 1 | 1.5765 | +2.43 [+2.09, +2.96] · 10/10 |
| 4 | 4 | 1.4940 | +7.42 [+7.33, +7.58] · 10/10 |

### Interpretation

- **Each change reduced the median relative to the four-sender whole-group control.** Four groups alone remained slightly slower than the tuned original. Four parts alone already beat it.
- **Applying both gave the lowest time.** This is consistent with starting work on parts of several groups earlier. The two changes also alter signaling traffic and the mapping of tiles to workers. The timings do not separate those physical mechanisms.

## Where the evidence ends

The findings cover one server and one gathered input shape at three output widths. The fastest original is the fastest tested configuration. Extra processes use fresh seeds but share a machine and ran minutes apart.

The optimization keeps switch multicast and the GEMM output order fixed. It does not yet demonstrate a gain from changing ForestColl trees. Correctness checks precede each batch and do not cover every transient failure during repeated calls.

## Ongoing tests and next decisions

The [live report](results/2026-12-22/progress.md) records complete studies separately from this initial snapshot. It includes the E13.2 transfer test once six distinct shapes have finished. Each prediction uses the chosen schedule of a previously measured shape and is saved before the new search.

1. **Test whether shape predicts the gain.** Hold the gathered input fixed and widen the output. If the advantage disappears, check if the change occurs at the same amount of GEMM work per input byte for other input sizes.
2. **Test whether tuning transfers.** Compare the nearest earlier shape with a fixed two-sender choice and the separately tuned original. If transfer is unreliable, use a small calibration set to select among whole groups, parts and concurrent groups.
3. **Separate readiness from transport.** Measure arrival and first use of each part on the receiver. Compare a version that signals every part but waits for the whole group against immediate use with the same signals. This would isolate the value of acting on earlier readiness.
4. **Decide whether to extend tree synthesis.** Only pursue new routes if changing the path still helps when sender count, group assignment and readiness are equally tuned. Compare direct unicast and forwarding in the same fused compute loop.

## Session log

Initial snapshot on 2026-12-22 UTC, GPUs 0–7, no rejected batches. All 1,089 recorded batches passed the input and output comparisons. One source generation error and one compile error were corrected before the first launch.

| UTC | Work | Batches |
|---|---|---:|
| 17:11:53–17:12:39 | Width 2,048 search and evaluation | 243 |
| 17:12:46–17:13:52 | Width 512 search, evaluation and repeat | 303 |
| 17:14:28–17:14:39 | Width 512 dense comparison, first and last batch times | 240 |
| 17:15:19–17:16:24 | Width 1,024 search, evaluation and repeat | 303 |

## Files and reproduction

- [Experiment plan](13_streaming_allgather.md), [kernel builder](build.py), [benchmark](bench.py) and [schedule selection](choices.py).
- Raw runs at widths [2,048](results/2026-12-22/anchor), [512](results/2026-12-22/narrow), [1,024](results/2026-12-22/study_20261222_171519) and the [dense comparison](results/2026-12-22/factors). Each directory contains environment metadata, seeds, schedules and per-GPU times.
- [Initial analysis](make_figures.py), [study launcher](run_job.py), [bounded queue](campaign.py) and [live report generator](progress.py).
- Rebuild the initial figures and tables in the forestcoll environment with `python make_figures.py results/2026-12-22`. For a new experiment use the PyTorch environment, set TK_ROOT to the ThunderKittens checkout and run `python build.py`.
- With all eight GPUs allocated, run `python run_job.py NEW_DIRECTORY 16384 16384 512 13400 DEADLINE`. Substitute a new directory and an absolute Unix deadline in seconds. The numerical arguments give rows, inner dimension, local width and seed.
- Replay the [dense comparison](factors.py) with `python factors.py NEW_DIRECTORY DEADLINE` in the same environment.
- The local queue attempts one study every 24 minutes and retries after three minutes if GPUs are busy. It does not reserve GPUs. Create an empty file named STOP under the campaign results directory to end the queue after the current study.
