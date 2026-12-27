# Plan 13 — Can earlier use of incoming rows beat the tuned ThunderKittens kernel?

Written on 2026-12-22 before measurement. [Previous result](../fused_row_waits/README.md) · [Shared metrics](../00_common_setup.md)

## E13.1 — Search and independent comparison

### Motivation

The earlier measurements showed a penalty when compute had to observe row completion, even with the input preloaded. Combining counters did not remove it.

The input loader can multiply the first columns while the rest arrive. Earlier signals might help when communication is slow relative to matrix multiplication. Too many signals can instead add work and delay later data.

### Configuration

| Setting | Values |
|---|---|
| **Input rows and inner dimension** | Each of 8,192, 16,384 and 32,768 |
| **Output columns per GPU** | 512, 1,024, 2,048, 4,096, 8,192 |
| **Original sender blocks** | 1, 2, 3, 4, 5, 6, 8, 12, 16 |
| **Modified schedule** | 1–3 workers per block, 1, 2, 4 or 8 parts per group of 256 rows, 1, 2 or 4 groups in parallel when divisible |
| Fixed setup | H100 GPUs 0–7, 132 blocks × 384 threads, bfloat16, same multicast stores and matrix multiplication tile order |
| Search | Three shuffled rounds per candidate, ten calls after three warm-ups in each batch |
| Evaluation | Ten fresh shuffled rounds per finalist in another process, 20 calls after five warm-ups |

### Procedure

1. Compare the original sender counts. Search the modified kernel at a defined subset of legal assignments. Include the whole-row implementation with three workers for a matched control.
2. Select the lowest median per shape for the original, whole-row controls, earlier signals and concurrent groups. Freeze the best modified candidate before evaluation.
3. Evaluate the frozen choices with fresh inputs. Include a matched control with the same sender count, workers and one whole row at a time. Also compare against NCCL AllGather followed by PyTorch GEMM.
4. Using within-round times, call a gain promising only when the modified choice saves at least 3% by median paired ratio and wins at least 9 of 10 rounds. Repeat promising cases in a fresh process before claiming replication. Keep inconclusive and negative results.
5. Starting with the earlier 16,384 shape, vary the ratio of compute to communication by changing output width at fixed input. Revisit the anchor at separated times. Skip busy intervals and stop at the end of the allocation window.

### Privileged access

None.

### Metrics

| Metric | Expected outcome | What it separates |
|---|---|---|
| Operation time (H18) | Earlier signals may help narrower outputs | Held-out comparison with a tuned split |
| Search time (H20) | The preferred split may vary by shape | Training measurements versus independent evaluation |
| Paired time saved (H21) | Larger benefits when compute waits for input | Gains beyond block tuning and beyond a matched control |
| Correct elements (H9) | Exact agreement for full input and output | Premature reads or dropped tiles |

## E13.2 — Transfer to unseen shapes

2026-12-22 after starting the anchor and narrow cases. The anchor choice had mixed results in fresh rounds. Add a test of whether the search can be avoided for new shapes.

### Motivation

A fast schedule found using a large sweep may be too expensive to find for every input. If similar shapes share a good schedule, one earlier measurement could guide the next decision.

There is a risk of learning from the very shape used for evaluation. Choose the schedule before starting that shape and save which prior study supplied it.

### Configuration

| Setting | Values |
|---|---|
| **Selector** | Original with two senders, original tuned on the current shape, modified choice from nearest earlier shape, modified choice tuned on the current shape |
| Eligibility | At least six distinct finished shapes, excluding exact repeats |
| Distance | Sum of absolute base-two log ratios for input rows, inner dimension and output width, with ties resolved by earliest completion |
| Fixed | Same inputs, transfers, rounds and checks as E13.1. Deduplicate identical schedules |

### Procedure

1. Before a new search, record the nearest different shape and copy its selected modified schedule.
2. Include that schedule and the original two-sender reference in fresh evaluation alongside the locally tuned choices.
3. Report the transferred time against each original baseline on unseen shapes separately. Use later visits to check stability, not as new unseen shapes.

### Privileged access

None.

### Metrics

| Metric | Expectation | What it separates |
|---|---|---|
| Operation time and paired savings (H18, H21) | Nearby shapes may share a good setting | Transfer versus tuning on the current shape |
| Correct elements (H9) | Exact agreement | Incompatible dimensions or missing tiles |

## E13.3 — Which change helps at width 512?

2026-12-22 after E13.1 on the narrow output. The selected configuration used both changes. Test them separately before attributing the gain to either.

### Motivation

The selected four-sender kernel starts four row groups at once and signals four parts of each group. Either change might suffice. The original search also skipped some sender counts.

Compare the four combinations with the same four senders. Include the original at a denser range of counts. This is a diagnostic comparison with a frozen candidate.

### Configuration

| Setting | Values |
|---|---|
| **Parts and groups** | One or four of each in all combinations with four sender blocks and three workers per sender |
| **Original sender blocks** | Every count from 1 to 16 plus 24, 32, 48 and 64 |
| Fixed | GPUs 0–7, input 16,384 × 16,384, local width 512, same kernel build and evaluation method as E13.1 |

### Procedure

1. Freeze the candidate from the narrow result. Run ten fresh shuffled rounds of all combinations.
2. Compare against the previously selected original and the fastest observed original median. Label the latter as a retrospective comparison.
3. Compare four parts with one part separately at each group count.

### Privileged access

None.

### Metrics

| Metric | Expectation | What it separates |
|---|---|---|
| Time and savings (H18, H21) | Earlier use may help with fewer concurrent groups | Parts, concurrent row groups and their interaction |
| Correctness (H9) | Exact agreement | Missing tiles |
