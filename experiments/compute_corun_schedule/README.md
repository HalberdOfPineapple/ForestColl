# Collectives co-scheduled with compute under an SM budget (plan 05, direction B)

**Status (2026-12-05): done** (profiles, layer loop, and chains of collectives during compute; no planner was built). GPUs 0–7. Plan: [05_compute_corun_schedule.md](05_compute_corun_schedule.md). Series index: [PLANS.md](../PLANS.md). Setup and metric ids: [00_common_setup.md](../00_common_setup.md). Everything is **measured on this 8-GPU H100 server**; the column "predicted" is computed from measured profiles.

## Question and answer

**Question:** if a layer runs compute kernels and an AllGather at the same time, is there a best split of the GPU's SMs (streaming multiprocessors) between them, and does choosing it per workload beat the default (start both, reserve nothing)?

**Answer:** it depends on the workload. The default is the best choice when each layer has one AllGather started before its GEMMs, and it is beaten by up to 39% when many AllGathers are issued while compute is running.

- **Where the default is best.** One AllGather per layer, started before the layer's GEMMs (1, 4 or 16 square GEMMs with 256, 64 or 16 MiB): every reservation of 8, 16 or 32 SMs is 7–29% slower than the default. The AllGather gets SMs before the GEMMs start, so it never waits, and a square GEMM loses 17–37% from giving up 8 SMs.
- **Where the default loses.** A chain of AllGathers issued while compute kernels are already running: unreserved, each call waits for a running kernel to end (about 1.3–1.7 ms behind a square GEMM, 11–13 ms behind a 13 ms GEMM). With 4 SMs left free, a multimem AllGather runs at its alone time (0.09–0.78 ms) next to GEMMs.
- **Size of the gain.** Over the 7 chain workloads the best configuration takes 0.61–0.95 of the default's step time, and 0.72–0.97 of the best configuration that reserves nothing. The largest gain is with attention as compute and 64 AllGathers of 64 MiB per layer: 54.2 ms against 88.7 (default) and 74.8 (multimem, nothing reserved). With square GEMMs the gain from reserving is 3–5%.
- **What the best configuration looks like.** In 6 of 7 chain workloads: multimem AllGather with 4 or 8 SMs left free. 2 SMs are not enough for it, and 16 cost more than they give. NCCL's AllGather does not benefit from reservations up to 16 SMs.
- **What decides it**: whether collectives are issued while compute runs, how many per compute kernel, how long the compute kernels are, and how much the compute loses from a small reservation (attention: 4% for 4 SMs; square GEMM: 21%).
- **Prediction from profiles.** A simple rule built from three profiles picks a configuration within 4% of the measured best in 6 of 7 chain workloads (within 1% in 4), but its absolute step times are off by up to 54%. It ranks; it does not predict times.
- **Other results.** Overlap beats running the AllGather first by 26% in the communication-heavy single-AllGather loop. A GEMM profile of 40 kernels underestimates sustained time by about 10%.
- **Decision rule of the research plan:** direction B was to be pursued if a per-workload choice beats the fixed default by 5% or more. It does in all 7 chain workloads (5–39%; 8–39% in the 6 where the best uses multimem) and in none of the 3 single-AllGather workloads.

## Words used in this report

| Word in this report | Meaning | Id in [00_common_setup.md](../00_common_setup.md) |
|---|---|---|
| SM | Streaming multiprocessor, the unit of a GPU that runs kernel blocks; an H100 has 132 | |
| SMs left free, reserved | The compute kernels run in a green context (a CUDA context limited to a subset of SMs) with 132 − k SMs, so k SMs are never used by compute | |
| Multimem AllGather | PyTorch's `multimem_all_gather_out` on symmetric memory (each GPU multicast-stores its shard) | |
| NCCL AllGather | `all_gather_into_tensor` through NCCL 2.30.7, default settings (Ring, 24 channels) | |
| Layer, step | A layer is G GEMM kernels and one AllGather; a step is 8 layers | |
| Overlap, sequential | Overlap: the AllGather is started, then the GEMMs, then both are waited for. Sequential: the AllGather finishes before the GEMMs start | |
| Baseline | NCCL AllGather, overlap, no SMs reserved | |
| Step time | Wall time of 8 layers, maximum over the 8 ranks | H1 (time form) |

## Profiles: compute against its SMs, AllGather during compute

### Motivation

A planner needs, for each kernel, its time as a function of the SMs it gets, and for each collective, its time while compute runs on the remaining SMs.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured |
| **Controlled independent variable** | **SMs left free for the collective: 0, 8, 16, 32** |
| Compute kernels (bfloat16) | GEMM 8192 × 8192 × 8192; GEMM 4096 × 4096 × 16384; attention (`scaled_dot_product_attention`, batch 8, 16 heads, 2048 tokens, head size 64) |
| Collectives | Multimem and NCCL AllGather; 16, 64, 256 MiB of output per GPU |
| Processes | 8, one per GPU (`torchrun`); all ranks do the same thing at the same time |
| Repeats | 2 launches; values below are medians |
| Script | [`corun.py`](corun.py) with `E5_PART=profile` |

### Method

1. 2026-12-04, 23:40–23:41 UTC; both launches complete.
2. Compute alone: on a stream with 132 − k SMs, 5 kernels as warm-up, then 40 kernels timed with CUDA events; time per kernel, maximum over ranks.
3. AllGather alone: 5 calls as warm-up, then 30 calls one after the other, host wall time per call.
4. AllGather during compute: 60 square GEMM kernels are queued on the compute stream, then 30 AllGather calls are issued and waited for one by one; reported are the time per AllGather call and the GEMM time per kernel over the 60.

### Results

![Compute time against its SMs; AllGather time during a GEMM loop](results/2026-12-04/figures/profiles.png)

| Kernel (bfloat16) | 132 SMs (ms) | 124 SMs | 116 SMs | 100 SMs |
|---|---|---|---|---|
| GEMM 8192 × 8192 × 8192 | 1.446 | 1.693 (+17%) | 1.793 (+24%) | 1.904 (+32%) |
| GEMM 4096 × 4096 × 16384 | 0.708 | 0.968 (+37%) | 1.071 (+51%) | 1.021 (+44%) |
| Attention, batch 8, 16 heads, 2048 tokens, head size 64 | 0.303 | 0.302 (+-0%) | 0.337 (+11%) | 0.374 (+23%) |

| AllGather | Size per GPU | Alone (ms) | During the GEMM loop, 0 / 8 / 16 / 32 SMs left free (ms) | GEMM time per kernel during, 0 / 8 / 16 / 32 (ms) |
|---|---|---|---|---|
| multimem | 16 MiB | 0.067 | 1.234 / 0.077 / 0.089 / 0.076 | 1.53 / 1.76 / 1.83 / 1.94 |
| multimem | 64 MiB | 0.204 | 1.639 / 0.221 / 0.213 / 0.216 | 1.69 / 1.83 / 1.86 / 1.97 |
| multimem | 256 MiB | 0.743 | 1.512 / 0.756 / 0.754 / 0.750 | 1.59 / 1.83 / 1.87 / 2.00 |
| NCCL | 16 MiB | 0.102 | 1.481 / 1.592 / 1.459 / 0.229 | 1.60 / 1.85 / 1.88 / 2.11 |
| NCCL | 64 MiB | 0.248 | 1.520 / 1.891 / 1.907 / 0.547 | 1.60 / 1.84 / 1.90 / 2.02 |
| NCCL | 256 MiB | 0.784 | 1.641 / 2.017 / 2.002 / 1.534 | 1.66 / 1.87 / 1.92 / 2.10 |

### Interpretation

- **GEMM time is not proportional to SMs.** Proportional would be +6.5% for 8 SMs; measured is +17% (square) and +37% (tall). The kernels are probably tuned to the full SM count; this was not investigated.
- **With no reservation the AllGather waits for a GEMM kernel**: about 1.2–1.6 ms per call at every size, close to one GEMM kernel's time.
- **The multimem AllGather needs few SMs** (8 are enough at every size); NCCL's needs more than 16.
- **The AllGather also slows the GEMM a little**: 1.53–1.69 ms per kernel during, against 1.45 alone, with no reservation.

## Layer loop

### Motivation

Does any reservation, or the choice of AllGather, beat the default in a loop that looks like model layers?

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured; "predicted" computed from the profiles |
| **Controlled independent variable** | **Configuration: AllGather (NCCL or multimem) × arrangement (overlap with 0, 8, 16, 32 SMs reserved; sequential)** — 10 configurations |
| Workloads (per layer) | Communication-heavy: 1 square GEMM + 256 MiB AllGather. Balanced: 4 GEMMs + 64 MiB. Compute-heavy: 16 GEMMs + 16 MiB |
| Step | 8 layers; 4 steps per configuration, the first discarded, median of 3 |
| Repeats | 2 launches |
| Script | [`corun.py`](corun.py) with `E5_PART=loop`; analysis [`analyze.py`](analyze.py) |

### Method

1. 2026-12-04, 23:41–23:42 UTC; both launches complete.
2. Per layer and rank: start the AllGather, queue the G GEMM kernels on the compute stream, wait for both (overlap); or finish the AllGather first (sequential).
3. Prediction per layer from the profile medians: sequential = AllGather alone + G × GEMM on 132 SMs; overlap with k SMs reserved = max(G × GEMM on 132 − k SMs, AllGather time during GEMM with k reserved). Step = 8 layers.
4. "Median ÷ baseline" uses the median of the two launches.

### Results

![Step time per configuration: bars measured, dashes predicted](results/2026-12-04/figures/layer_loop.png)

| Workload (per layer) | AllGather | Arrangement | SMs left free | Step time, launch 1 / launch 2 (ms) | Median ÷ baseline | Predicted (ms) | Note |
|---|---|---|---|---|---|---|---|
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 0 | 12.48 / 13.41 | 0.958 | 12.10 | predicted best, measured best |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 0 | 13.76 / 13.29 | 1.000 | 13.13 | baseline |
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 8 | 15.39 / 15.10 | 1.127 | 13.55 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 8 | 16.25 / 16.24 | 1.201 | 16.13 |  |
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 16 | 14.57 / 15.26 | 1.103 | 14.34 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 16 | 15.66 / 15.70 | 1.160 | 16.02 |  |
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 32 | 16.06 / 16.10 | 1.189 | 15.23 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 32 | 17.90 / 17.02 | 1.291 | 15.23 |  |
| 1 GEMM + 256 MiB AllGather | multimem | sequential | 0 | 17.84 / 17.88 | 1.321 | 17.51 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | sequential | 0 | 18.04 / 18.29 | 1.343 | 17.84 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 0 | 55.88 / 56.54 | 1.015 | 46.27 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 0 | 54.38 / 56.41 | 1.000 | 46.27 | baseline, predicted best, measured best |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 8 | 60.15 / 59.18 | 1.077 | 54.19 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 8 | 59.75 / 58.96 | 1.072 | 54.19 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 16 | 59.25 / 59.68 | 1.073 | 57.37 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 16 | 60.47 / 59.32 | 1.081 | 57.37 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 32 | 63.08 / 63.15 | 1.139 | 60.92 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 32 | 64.57 / 65.90 | 1.178 | 60.92 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | sequential | 0 | 58.05 / 57.64 | 1.044 | 47.90 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | sequential | 0 | 56.12 / 57.04 | 1.021 | 48.25 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 0 | 214.51 / 213.62 | 0.993 | 185.08 | measured best |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 0 | 215.66 / 215.38 | 1.000 | 185.08 | baseline, predicted best |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 8 | 230.38 / 229.65 | 1.067 | 216.77 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 8 | 229.52 / 229.79 | 1.066 | 216.77 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 16 | 240.80 / 240.46 | 1.117 | 229.50 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 16 | 240.02 / 239.64 | 1.113 | 229.50 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 32 | 256.19 / 259.08 | 1.195 | 243.69 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 32 | 259.85 / 259.40 | 1.205 | 243.69 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | sequential | 0 | 216.13 / 214.81 | 1.000 | 185.61 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | sequential | 0 | 218.60 / 217.38 | 1.011 | 185.89 |  |

### Interpretation

- **No reservation is best in every workload**; each reservation level is slower than the default by 7–29%.
- **Multimem's small SM need does not pay off**, because the GEMM's loss from giving up even 8 SMs is larger than the AllGather time saved.
- **Overlap is worth 26% when the AllGather is as long as the compute**, and 1–2% when compute dominates.
- **Multimem or NCCL makes no clear difference with no reservation**: in the communication-heavy workload the launches read 12.48 and 13.41 ms (multimem) against 13.76 and 13.29 ms (NCCL).
- **The ranking by prediction is usable, the absolute values are not**: predicted steps range from 13% low to 2% high for the communication-heavy workload and are 14–17% low at no reservation for the other two.

## Why the prediction is low: GEMM time under sustained load

### Motivation

The compute-heavy step implies 1.68 ms per GEMM kernel, against 1.45 ms in the profile.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured |
| **Controlled independent variable** | **Position in a continuous run: 25 consecutive batches of 40 square GEMM kernels** |
| Processes | 8, one per GPU, nothing else running |
| Script | [`gemm_sustained.py`](gemm_sustained.py) |

### Method

2026-12-04, 23:57 UTC, one launch after an earlier one at 23:43 that overlapped a plan 06 run and is not used. Time per kernel of each batch on rank 0, by CUDA events.

### Results

| Batches (40 kernels each) | Time per kernel (ms) |
|---|---|
| 1 (includes start-up) | 3.42 |
| 2–4 | 1.49–1.53 |
| 5–13 | 1.54–1.61 |
| 14–17 | 1.71–1.94 |
| 18–25 | 1.55–1.61 |
| Mean of 2–25 | 1.61 |

No figure: one series of 25 values, in `results/2026-12-04/gemm_sustained.json`.

### Interpretation

- **The profile measured the fastest phase**: its 40 kernels after 5 warm-up kernels correspond to batch 2 here (1.45–1.49 ms). Under sustained load the kernel takes 1.55 ms, with a slower phase of about 0.3 s near 0.8 s into the run. The cause (clock or power management) was not looked at.
- **With 1.61 ms per kernel the compute-heavy prediction becomes 206 ms** (16 × 8 × 1.61) against 214–216 measured, 4% low instead of 14%.
- **A profile for planning must run as long as the workload it predicts.**

## Chains of AllGathers issued while compute runs

### Motivation

The layer loop above favoured the default in three ways: one AllGather per layer, started before the GEMMs, so it never waited behind a running kernel; the compute that loses most from giving up SMs; and no reservation below 8 SMs. This section removes those three choices to find where the default stops being the best.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured; "predicted" computed from the profiles of this section |
| **Controlled independent variable** | **SMs left free: 0, 2, 4, 8, 16** |
| Layer | N compute kernels are queued on the compute stream; then M AllGathers are issued one after the other, each starting when the previous has finished (as when each needs the previous result, or they become ready over time); the layer ends when both chains are done. A step is 4 layers |
| Workloads (N × compute + M × AllGather) | 8 × square GEMM 8192³ with 8 × 16 MiB, 32 × 16 MiB, 16 × 64 MiB; 32 × attention with 32 × 16 MiB, 64 × 64 MiB, 16 × 256 MiB; 2 × long GEMM 16384³ with 16 × 64 MiB |
| AllGather | NCCL 2.30.7 (default settings) or multimem |
| Arrangements | Overlap as above (10 configurations: 2 AllGathers × 5 reservations); sequential: all M AllGathers, then the N kernels, nothing reserved (2 configurations) |
| Default | NCCL, overlap, 0 SMs left free |
| Steps | 1 warm-up + 5 timed per configuration, median; 3 launches (a trial launch that ran the final code, and 2 more) |
| Script | [`corun2.py`](corun2.py), run order [`run_chain.sh`](run_chain.sh), analysis [`analyze_chain.py`](analyze_chain.py) |

### Method

1. 2026-12-05, 00:43–00:49 UTC: trial loop launch, then profile and loop launches 1 and 2; all complete, no errors.
2. Profiles (2 launches, medians). Compute alone: per kernel type and reservation, about 0.3 s of kernels as warm-up, then about 0.7 s timed with CUDA events. AllGather alone: 30 calls. AllGather during compute: a queue of kernels lasting about 0.45 s is started (300 square GEMMs, 1500 attention kernels or 40 long GEMMs), then 20 AllGather calls are issued and waited for one by one; in all 90 cells the compute queue was still running on every rank when the 20 calls ended.
3. Loop: per layer and rank, queue the N kernels, issue the M AllGathers one by one, wait for the compute stream. Step time is host wall time for 4 layers, maximum over ranks.
4. Prediction per layer for overlap with k SMs free, with t the compute time per kernel at k, d the AllGather time during that compute at k, and c the AllGather time alone: n = min(M, ⌊N·t ÷ d⌋) AllGathers finish while compute runs; layer = N·t if n = M, else N·t + (M − n)·c. Sequential: M·c + N·t at k = 0.

### Results

![Step time against the SMs left free, per workload](results/2026-12-05/figures/chain_loop.png)

Best configurations (measured, medians of 3 launches). All 84 configurations with per-launch values: [`results/2026-12-05/chain_report_tables.md`](results/2026-12-05/chain_report_tables.md).

| Workload per layer | Default (ms) | Best with nothing reserved | Best overall | Best overall ÷ default | Best overall ÷ best with nothing reserved | Predicted best | Its measured time ÷ measured best |
|---|---|---|---|---|---|---|---|
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | 54.7 | NCCL, overlap, 0 free (54.7 ms) | NCCL, overlap, 2 free (51.9 ms) | 0.95 | 0.95 | multimem, overlap, 0 free (56.9 ms) | 1.10 |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | 64.7 | multimem, overlap, 0 free (59.3 ms) | multimem, overlap, 8 free (57.4 ms) | 0.89 | 0.97 | multimem, overlap, 0 free (59.3 ms) | 1.03 |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | 63.9 | multimem, overlap, 0 free (60.9 ms) | multimem, overlap, 4 free (58.6 ms) | 0.92 | 0.96 | multimem, overlap, 0 free (60.9 ms) | 1.04 |
| 32 × attention + 32 × 16 MiB AllGather | 45.6 | multimem, overlap, 0 free (45.3 ms) | multimem, overlap, 8 free (42.7 ms) | 0.94 | 0.94 | multimem, overlap, 4 free (43.0 ms) | 1.01 |
| 32 × attention + 64 × 64 MiB AllGather | 88.7 | multimem, overlap, 0 free (74.8 ms) | multimem, overlap, 8 free (54.2 ms) | 0.61 | 0.72 | multimem, overlap, 4 free (54.5 ms) | 1.01 |
| 32 × attention + 16 × 256 MiB AllGather | 62.0 | multimem, overlap, 0 free (60.8 ms) | multimem, overlap, 8 free (50.3 ms) | 0.81 | 0.83 | multimem, overlap, 4 free (50.4 ms) | 1.00 |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | 117.0 | multimem, sequential, 0 free (115.5 ms) | multimem, overlap, 8 free (107.8 ms) | 0.92 | 0.93 | multimem, overlap, 4 free (108.0 ms) | 1.00 |

![Profiles: compute alone, and AllGather time while each kind of compute runs](results/2026-12-05/figures/chain_profiles.png)

Compute alone, sustained (measured):

| Kernel (bfloat16) | 132 SMs (ms) | 130 SMs | 128 SMs | 124 SMs | 116 SMs |
|---|---|---|---|---|---|
| GEMM 8192³ | 1.458 | 1.632 (+12%) | 1.765 (+21%) | 1.741 (+19%) | 1.796 (+23%) |
| attention | 0.312 | 0.319 (+2%) | 0.323 (+4%) | 0.330 (+6%) | 0.352 (+13%) |
| GEMM 16384³ | 13.017 | 12.948 (-1%) | 13.220 (+2%) | 13.266 (+2%) | 13.742 (+6%) |

AllGather time per call (measured), values for 0 / 2 / 4 / 8 / 16 SMs left free:

| AllGather | Size | Alone (ms) | During square GEMM, 0 / 2 / 4 / 8 / 16 SMs free (ms) | During attention | During long GEMM |
|---|---|---|---|---|---|
| multimem | 16 MiB | 0.085 | 1.26 / 1.34 / 0.10 / 0.10 / 0.10 | 0.97 / 0.83 / 0.66 / 0.59 / 0.65 | 11.24 / 11.42 / 0.09 / 0.09 / 0.10 |
| multimem | 64 MiB | 0.216 | 1.68 / 1.67 / 0.24 / 0.27 / 0.24 | 1.01 / 0.84 / 0.67 / 0.69 / 0.79 | 12.01 / 11.68 / 0.22 / 0.22 / 0.22 |
| multimem | 256 MiB | 0.748 | 1.53 / 1.84 / 0.78 / 0.78 / 0.77 | 1.70 / 1.61 / 1.29 / 1.36 / 1.37 | 13.43 / 13.33 / 0.76 / 0.76 / 0.76 |
| NCCL | 16 MiB | 0.115 | 1.53 / 1.61 / 1.61 / 1.52 / 1.42 | 0.95 / 0.88 / 0.84 / 0.83 / 0.89 | 12.13 / 12.04 / 11.84 / 12.08 / 12.38 |
| NCCL | 64 MiB | 0.266 | 1.61 / 1.66 / 1.83 / 1.84 / 1.90 | 1.02 / 1.01 / 0.98 / 1.07 / 1.19 | 13.34 / 13.36 / 12.36 / 12.62 / 13.12 |
| NCCL | 256 MiB | 0.789 | 1.70 / 1.84 / 2.00 / 1.91 / 2.04 | 1.76 / 1.53 / 1.65 / 1.60 / 1.77 | 13.53 / 13.58 / 13.77 / 13.95 / 14.49 |

### Interpretation

- **The default is not always the best.** In all 7 chain workloads another configuration is 5–39% faster. Against the best configuration that reserves nothing, reserving SMs gains 3–28%; the rest comes from the multimem AllGather.
- **Unreserved, an AllGather issued during compute waits for a kernel to end**: 1.3–1.7 ms behind a 1.5 ms GEMM and 11–13 ms behind a 13 ms GEMM, at every size.
- **4 SMs are the threshold for the multimem AllGather next to GEMMs**: 1.34 ms per call at 2 SMs free, 0.10 ms at 4 (16 MiB). NCCL's AllGather shows no such step up to 16 SMs.
- **How much the compute loses decides whether reserving pays.** In these sustained profiles attention loses 4% for 4 SMs (the 40-kernel profile of the first section showed 0% for 8) and the long GEMM 2%; the square GEMM loses 21%, which is why its gain from reserving is only 3–5%.
- **Attention is different from the GEMMs in one respect**: next to attention kernels the multimem AllGather stays at 0.6–0.7 ms per call (16 MiB) even with SMs left free, far above its 0.09 ms alone. In the loop the gain is nevertheless the largest there. The cause was not looked at.
- **The prediction ranks but does not predict**: it picks a configuration within 4% of the best in 6 of 7 workloads, yet for attention with 64 × 64 MiB it predicts 83.7 ms where 54.5 is measured, because the profiled AllGather time during attention is much higher than what the loop shows.
- **One unexplained value**: for 8 square GEMMs with 8 × 16 MiB, NCCL with 2 SMs free is 5% faster than the default in all 3 launches, although the GEMM alone is 12% slower on 130 SMs.
- **Limits.** Synthetic layers, one collective type, green contexts as the only way to reserve; no real model step was run.

## Not done

- **A planner (plan section E5.3)** was not built. The chain results show there is a choice to make (AllGather implementation and 0, 4 or 8 SMs), and that a rule from three profiles ranks the choices; a planner would need a better model of collective time during compute.
- **A real model step** (for example FSDP on a transformer block) was not run.

## Session log

| UTC time, 2026-12-04 | GPUs | What ran | Deviations | Where |
|---|---|---|---|---|
| 23:40–23:42 | 0–7 | Profile and loop, launch 1, then launch 2 | Started by `run_all.sh` after the first queue script failed to start (it waited on a finished process) | `results/2026-12-04/profile.jsonl`, `loop.jsonl`, `*_launch*.log` |
| 23:43 | 0–7 | GEMM sustained-load check | Overlapped a plan 06 run; not used | |
| 23:57 | 0–7 | GEMM sustained-load check | | `gemm_sustained.json` |
| 00:43–00:44 (2026-12-05) | 0–7 | Chain loop, trial launch | Used as a third launch: the code did not change afterwards | `results/2026-12-05/chain_loop_trial.jsonl` |
| 00:44–00:49 (2026-12-05) | 0–7 | Chain profiles and loops, launches 1 and 2 | | `results/2026-12-05/chain_profile.jsonl`, `chain_loop.jsonl`, `chain_*_launch*.log` |

No other user's process was on the GPUs.

## Files

| File | What it is |
|---|---|
| `corun.py` | Profiles and layer loop |
| `analyze.py` | Prediction, summaries, figures |
| `gemm_sustained.py` | Sustained-load check |
| `corun2.py`, `run_chain.sh`, `analyze_chain.py` | Chains of AllGathers during compute: runs and analysis |
| `results/2026-12-05/` | Chain experiment: raw records, logs, tables, figures |
| `run_all.sh` | Run order used on 2026-12-04 (`run_queue_b.sh` is the script that did not start) |
| `results/2026-12-04/` | Raw records, logs, summaries, `report_tables.md`, figures |
