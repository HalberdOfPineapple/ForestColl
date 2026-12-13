# Small messages and a co-running GEMM (plan 03)

**Status (2026-12-04): done.** GPUs 0–7. Plan: [03_small_messages_corun.md](03_small_messages_corun.md). Series index: [PLANS.md](../PLANS.md). Setup and metric ids: [00_common_setup.md](../00_common_setup.md).

## Question and answer

**Question:** below the large-payload regime, which AllReduce implementation is fastest on one H100 box, and what does each cost a GEMM that runs at the same time? This is the non-throughput side of synthesis: latency and interference with compute.

**Answer:** PyTorch's multimem AllReduce is the fastest of the four at every size from 4 KiB to 256 MiB: 8.2 µs at 4 KiB against NCCL's 33.9 µs, and 0.99 ms at 256 MiB against NCCL's 1.09 ms. Next to a full-occupancy GEMM, every AllReduce call waits for SMs: about 1.2–1.3 ms per call for every implementation (2.2 ms for one-shot at 64 MiB), against 0.014–1.56 ms alone, because each GEMM kernel holds every SM for about 1.5 ms. Small calls cost the GEMM more than large ones: with 1 MiB calls it loses 12–14% next to NCCL and 5–8% next to multimem; with 64 MiB calls at most about 3% next to NCCL or multimem and 1.5–5.6% next to one-shot or two-shot. The collective's CTA count is what sets this cost: with NCCL's CTAs pinned, the GEMM's slowdown at 1 MiB grows from about 6–8% at 2 CTAs to 14–16% at 32, for NVLS and Ring alike, while the collective's own time during the GEMM barely changes. So during overlap a collective should use few CTAs. Reserving SMs for the collective removes the wait: with the GEMM confined to 124 SMs, multimem 1 MiB calls take 0.018 ms during the GEMM instead of 1.2 ms; NCCL at its default CTA count needs 32 reserved SMs. The reservation costs the GEMM 11% of its solo rate for 8 SMs.

## Words used in this report

| Word in this report | Meaning | Id in [00_common_setup.md](../00_common_setup.md) |
|---|---|---|
| Implementation | NCCL (`torch.distributed.all_reduce`, NCCL 2.30.7 loaded at run time (`torch.cuda.nccl.version()` reports 2.29.7, the version torch was built against), NCCL chooses the algorithm), or `torch.ops.symm_mem.one_shot_all_reduce`, `two_shot_all_reduce_`, `multimem_all_reduce_` | |
| Time per call | Mean over back-to-back calls between CUDA events, maximum over the 8 ranks | H6 |
| GEMM slowdown | 1 − GEMM TFLOP/s with AllReduce calls alongside ÷ GEMM TFLOP/s alone | H7 |

## Time per call against message size

### Motivation

Earlier runs in `~/nccl/experiments` covered 32 MiB and larger. A synthesizer that targets latency needs the crossovers between implementations at small sizes.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **AllReduce size per GPU: 4 KiB to 256 MiB in steps of 4×**, for each implementation |
| GPUs | 0–7, all free |
| Data | bfloat16, sum, one 256 MiB symmetric-memory buffer per GPU (views for smaller sizes) |
| Calls | Barrier, 10 warm-up calls, barrier, 50 timed calls |
| Script | [`run_small.py`](run_small.py) (`E4_PARTS=size`) |

### Method

1. 2026-12-04, about 04:38–04:39 UTC, one run (`torchrun --nproc-per-node 8 --master-addr 127.0.0.1`).
2. The run's co-run part then deadlocked (next section); the size sweep had finished and was recovered from rank 0's log into `results/2026-12-04/small.jsonl`.

### Results

![AllReduce time per call against size (left), and GEMM slowdown next to each implementation (right)](results/2026-12-04/figures/small_and_corun.png)

Time per call alone (µs), left panel:

| Size | NCCL | One-shot | Two-shot | Multimem |
|---|---|---|---|---|
| 4 KiB | 33.9 | 12.4 | 11.4 | 8.2 |
| 16 KiB | 25.2 | 13.1 | 11.5 | 8.0 |
| 64 KiB | 30.3 | 14.2 | 12.4 | 9.4 |
| 256 KiB | 33.2 | 19.4 | 15.0 | 9.5 |
| 1 MiB | 32.3 | 37.7 | 16.8 | 13.1 |
| 4 MiB | 51.7 | 108.2 | 36.1 | 24.3 |
| 16 MiB | 118.4 | 393.8 | 113.0 | 72.2 |
| 64 MiB | 322.8 | 1540.2 | 418.2 | 255.9 |
| 256 MiB | 1086.4 | 6218.3 | 1634.2 | 986.3 |

### Interpretation

- **Multimem is the fastest at every size**, so for latency on this box there is no crossover among these four, only NCCL's fixed cost of about 30 µs below 1 MiB.
- **One-shot falls behind from 1 MiB**: every GPU reduces the whole buffer, so its traffic grows N times faster.
- **Two-shot is between multimem and NCCL up to 16 MiB and slower than NCCL above.**
- **Limit:** one run per point.

## A GEMM next to AllReduce calls

### Motivation

In fused or overlapped training steps, the collective shares the GPU with compute. Earlier series measured communication as the victim; this measures the GEMM.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Implementation, and AllReduce size 1 MiB or 64 MiB** |
| GEMM | 60 bfloat16 8192 × 8192 × 8192 products on a second stream (about 1.5 ms each) |
| AllReduce | 80 calls of one size on the main stream, issued right after the GEMM loop starts; same count on every rank |
| Repeats | 3 |
| Script | [`run_small.py`](run_small.py) (`E4_PARTS=corun`) |

### Method

1. 2026-12-04, about 04:50–04:51 UTC.
2. The first attempt (04:39–04:50) issued calls until each rank's own GEMM finished, so ranks issued different numbers of collectives; the multimem implementation deadlocked and NCCL's watchdog aborted all ranks after 600 s. Its partial rows are kept in `results/2026-12-04/corun_first_attempt.jsonl` and not used.
3. GEMM alone, each implementation alone (50 calls), then together.

### Results

Right panel of the figure above.

| AllReduce size | Implementation | GEMM slowdown, each repeat (%) | Time per call alone (ms, median) | Time per call during the GEMM (ms, median) |
|---|---|---|---|---|
| 1 MiB | NCCL | 14.2, 12.4, 13.0 | 0.031 | 1.291 |
| 1 MiB | One-shot | 9.4, 11.5, 8.1 | 0.040 | 1.230 |
| 1 MiB | Two-shot | 11.7, 8.2, 8.7 | 0.019 | 1.233 |
| 1 MiB | Multimem | 8.3, 5.4, 7.9 | 0.014 | 1.182 |
| 64 MiB | NCCL | 1.0, 2.8, −1.5 | 0.323 | 1.283 |
| 64 MiB | One-shot | 5.6, 5.4, 2.6 | 1.555 | 2.215 |
| 64 MiB | Two-shot | 5.1, 4.9, 1.5 | 0.418 | 1.344 |
| 64 MiB | Multimem | 1.3, 2.0, −1.1 | 0.257 | 1.248 |

The GEMM's solo rate differs by about 5% between runs (701–745 TFLOP/s), so differences below a few percent are not reliable.

### Interpretation

- **Next to compute, SM time decides collective latency, not link bandwidth.** Every implementation's calls take about one GEMM kernel's length. A synthesis objective for this regime needs the number of SMs a collective needs and how long it holds them.
- **Many small collectives disturb compute more than a few large ones**, and NCCL is the most disruptive at 1 MiB (12–14% against 5–8% for multimem).
- **Not separated:** whether the cost comes from CTA count, launch interleaving or memory traffic.
- **Limits:** one GEMM shape, one stream arrangement, no SM partitioning (CTA limits, green contexts), 3 repeats.

## Collective CTA count and the GEMM's slowdown

### Motivation

The previous section found that small NCCL calls cost the GEMM about twice what multimem calls cost. Is that set by how many SMs the collective occupies, rather than by the algorithm?

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **NCCL CTAs: 2, 4, 8, 16, 32** (`NCCL_MIN_CTAS` = `NCCL_MAX_CTAS`), for **algorithm NVLS or Ring** (`NCCL_ALGO`) |
| Sizes | 1 MiB and 64 MiB |
| GEMM, calls | As in the previous section: 60 bfloat16 8192³ products on a second stream; 80 AllReduce calls, same count on every rank |
| Repeats | 2 per setting, CTA order reversed in the second repeat ([`run_ctas.sh`](run_ctas.sh)) |
| Check | NCCL log (`NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=TUNING`): every run used the intended algorithm and channel count; Ring used the LL protocol at 1 MiB and Simple at 64 MiB, NVLS Simple at both |

### Method

1. 2026-12-04, 05:17–05:29 UTC; 20 launches in the first pass (15 valid), then 5 reruns of the failed round.
2. The first NVLS round failed: `NCCL_ALGO=NVLS` also applied to the script's small float32 MAX AllReduce used to collect timings, which NVLS cannot run. Timing collection and the barrier were switched to all-gathers (not affected by an AllReduce algorithm setting) and the round was rerun; the other runs had already used the fixed script or were Ring runs.

### Results

![GEMM slowdown against NCCL's pinned CTA count, NVLS and Ring](results/2026-12-04/figures/corun_ctas.png)

| Size | Algorithm | CTAs | GEMM slowdown, 2 repeats (%) | AllReduce time alone (ms, median) | AllReduce time during the GEMM (ms, median) |
|---|---|---|---|---|---|
| 1 MiB | NVLS | 2 | 8.5, 7.7 | 0.065 | 1.226 |
| 1 MiB | NVLS | 4 | 5.9, 8.6 | 0.051 | 1.217 |
| 1 MiB | NVLS | 8 | 10.9, 8.1 | 0.044 | 1.240 |
| 1 MiB | NVLS | 16 | 10.8, 11.7 | 0.042 | 1.269 |
| 1 MiB | NVLS | 32 | 13.2, 14.7 | 0.045 | 1.316 |
| 1 MiB | Ring | 2 | 6.1, 5.6 | 0.155 | 1.231 |
| 1 MiB | Ring | 4 | 7.5, 6.3 | 0.082 | 1.220 |
| 1 MiB | Ring | 8 | 10.2, 10.5 | 0.054 | 1.253 |
| 1 MiB | Ring | 16 | 12.8, 14.2 | 0.042 | 1.276 |
| 1 MiB | Ring | 32 | 16.6, 15.9 | 0.033 | 1.329 |
| 64 MiB | NVLS | 2 | 3.4, 2.0 | 1.882 | 2.446 |
| 64 MiB | NVLS | 4 | 1.5, 2.7 | 1.091 | 1.679 |
| 64 MiB | NVLS | 8 | −1.4, 1.6 | 0.592 | 1.359 |
| 64 MiB | NVLS | 16 | 0.2, 7.7 | 0.352 | 1.309 |
| 64 MiB | NVLS | 32 | 12.2, 7.4 | 0.357 | 1.387 |
| 64 MiB | Ring | 2 | 2.8, 2.2 | 2.362 | 3.040 |
| 64 MiB | Ring | 4 | 0.4, 4.0 | 1.355 | 2.029 |
| 64 MiB | Ring | 8 | 5.7, 6.1 | 0.754 | 1.499 |
| 64 MiB | Ring | 16 | 4.2, 8.4 | 0.448 | 1.371 |
| 64 MiB | Ring | 32 | 7.9, 3.6 | 0.366 | 1.370 |

### Interpretation

- **At 1 MiB the GEMM's slowdown follows the collective's CTA count**, from about 6–8% at 2 CTAs to 14–16% at 32, and NVLS and Ring cost about the same at the same count. The earlier gap between NCCL and multimem is mostly NCCL's default CTA count.
- **During the GEMM, fewer CTAs cost the collective almost nothing**: its time is 1.22–1.33 ms at every count, because it waits for SMs either way. Alone, more CTAs make it faster (Ring 1 MiB: 0.155 ms at 2 CTAs, 0.033 ms at 32).
- **At 64 MiB the trend is the same but noisier**, and too few CTAs slow the collective even during the GEMM (2.4–3.0 ms at 2 CTAs against 1.3–1.4 at 8–16).
- **For a synthesis objective**: the CTA count is a decision variable with opposite best values alone (many) and during overlap (few), and its cost to compute is roughly proportional to the count.

## Reserving SMs for the collective

### Motivation

Next to a full-occupancy GEMM every collective call waits about one GEMM kernel for SMs. Confining the GEMM to 132 − k SMs with a CUDA green context leaves k SMs it can never take. This should remove the wait at the price of the GEMM's rate.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **SMs left free for the collective, k: 0 (no green context), 8, 16, 32** |
| Collectives | `symm_mem` multimem AllReduce and NCCL with default settings, 1 MiB and 64 MiB |
| GEMM | 60 bfloat16 8192³ products on the stream of `torch.cuda.green_contexts.GreenContext.create(num_sms=132 − k)` (a normal stream for k = 0) |
| Calls | 80 AllReduce calls, same count on every rank; the collectives run on their usual streams (NCCL on its internal stream), not in a green context |
| Repeats | 2 (`E4_PARTS=green`) |

### Method

2026-12-04, about 05:47–05:51 UTC; two launches, both complete. The GEMM's rate alone is measured on its own SMs for each k.

### Results

![Collective time during the GEMM and GEMM rate against SMs left free](results/2026-12-04/figures/corun_green.png)

Medians of 2 repeats:

| Size | Collective | Free SMs | GEMM alone (TFLOP/s) | GEMM with calls (TFLOP/s) | Call alone (ms) | Call during the GEMM (ms) |
|---|---|---|---|---|---|---|
| 1 MiB | Multimem | 0 | 735.3 | 675.9 | 0.016 | 1.201 |
| 1 MiB | Multimem | 8 | 653.9 | 637.0 | 0.016 | 0.018 |
| 1 MiB | Multimem | 16 | 605.6 | 601.6 | 0.015 | 0.016 |
| 1 MiB | Multimem | 32 | 577.5 | 561.0 | 0.016 | 0.017 |
| 1 MiB | NCCL | 0 | 735.3 | 641.7 | 0.036 | 1.279 |
| 1 MiB | NCCL | 8 | 653.9 | 583.5 | 0.033 | 1.366 |
| 1 MiB | NCCL | 16 | 605.6 | 553.3 | 0.034 | 1.385 |
| 1 MiB | NCCL | 32 | 577.5 | 550.3 | 0.032 | 0.074 |
| 64 MiB | Multimem | 0 | 686.5 | 685.9 | 0.258 | 1.259 |
| 64 MiB | Multimem | 8 | 645.4 | 606.7 | 0.258 | 0.265 |
| 64 MiB | Multimem | 16 | 622.2 | 619.6 | 0.259 | 0.263 |
| 64 MiB | Multimem | 32 | 568.4 | 573.7 | 0.258 | 0.261 |
| 64 MiB | NCCL | 0 | 686.5 | 691.3 | 0.324 | 1.276 |
| 64 MiB | NCCL | 8 | 645.4 | 612.5 | 0.345 | 1.426 |
| 64 MiB | NCCL | 16 | 622.2 | 606.5 | 0.341 | 1.439 |
| 64 MiB | NCCL | 32 | 568.4 | 547.4 | 0.337 | 0.419 |

### Interpretation

- **Reserving SMs removes the wait** once the reservation covers the collective's CTAs: 8 SMs suffice for multimem (1 MiB: 1.201 → 0.018 ms per call, the same as alone); NCCL at its default CTA count needs 32 (1 MiB: 0.074 ms).
- **The reservation costs the GEMM more than its share of SMs**: 124 SMs give 11% less than 132 (735 → 654 TFLOP/s) rather than 6%, probably because the GEMM's tiles divide less evenly over fewer SMs.
- **For a synthesis objective**, a collective's CTA count sets the SM reservation it needs to overlap compute without waiting, so few-CTA implementations (multimem, 2–8 CTAs) are worth more than their bandwidth alone suggests.
- **Limits:** one GEMM shape; GEMM tile effects not separated from the SM count; 2 repeats.

## Session log

| UTC time, 2026-12-04 (about) | GPUs | What ran | Deviations | Where |
|---|---|---|---|---|
| 04:38–04:50 | 0–7 | Size sweep and first co-run | Co-run deadlocked (unequal call counts); sweep recovered from the log | `results/2026-12-04/small.jsonl`, `corun_first_attempt.jsonl`, `run.err` |
| 04:50–04:51 | 0–7 | Co-run, 3 repeats with a fixed call count | | `results/2026-12-04/corun.jsonl`, `run_corun*.err` |
| 05:47–05:51 | 0–7 | SM reservation with green contexts, 2 repeats | | `results/2026-12-04/corun_green.jsonl`, `green_r*.log` |
| 05:17–05:29 | 0–7 | NCCL CTA count sweep, NVLS and Ring | First NVLS round failed (forced algorithm applied to the timing reduction) and was rerun after switching to all-gathers | `results/2026-12-04/corun_ctas.jsonl`, `ctas_logs/`, `ctas_run.log` |

## Files

| File | What it is |
|---|---|
| `run_small.py` | Size sweep and co-run (`E4_PARTS=size,corun` selects the parts; `E4_ARMS` selects implementations; `E4_TAG` labels NCCL settings) |
| `run_ctas.sh` | NCCL CTA count sweep |
| `make_figures.py` | Figure |
| `results/2026-12-04/` | Results and figure |
