# Plan 05: choosing a collective's implementation, CTA count and SM reservation together with compute (direction B)

**Question:** for a training-like step in which a collective overlaps with compute, can a choice made from measured profiles (implementation, SM reservation, overlap or not) beat NCCL's defaults, and by how much?

Written on 2026-12-04 about 23:00 UTC, before the runs. Research plan: [research_plan_v3.md](../../notes/research_plan_v3.md), direction B. Earlier data: [plan 03](../small_messages_corun/README.md).

## E5.1 Profiles

### Motivation

The inputs of the choice: how compute time depends on the SMs it gets, and how each collective's time depends on the SMs left free for it while compute runs.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **SMs given to compute: 132, 124, 116, 100** (green context), for three bfloat16 kernels: GEMM 8192³, GEMM 4096 × 4096 × 16384 (tall), scaled-dot-product attention (batch 8, 16 heads, 2048 tokens, head size 64) |
| Collectives | AllGather into a symmetric-memory buffer: `symm_mem` multimem AllGather and NCCL AllGather (default), 16 MiB, 64 MiB and 256 MiB per GPU output |
| Collective setting | Alone; and during the compute loop with 0, 8, 16, 32 SMs left free |
| Repeats | 2 launches |

### Procedure

1. Compute alone on each SM count: time per kernel (CUDA events over 40 kernels).
2. Each collective alone: time per call (30 calls).
3. Each collective during a compute loop, for each SM reservation: collective time per call and compute time per kernel.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Compute time per kernel against SMs | Grows as SMs shrink, by kernel-specific steps | Cost of a reservation per kernel type |
| H6 during compute against free SMs | Drops to the solo time once the reservation covers the collective's CTAs | CTA need per implementation |

## E5.2 A layer loop: predicted best choice against NCCL's default

### Motivation

A forward pass with parameter prefetch (FSDP style): while layer i computes, the parameters of layer i + 1 are all-gathered and must be there before layer i + 1 starts.

### Configuration

| Knob | Value |
|---|---|
| Workload | 8 layers; each layer = G compute kernels then needs the AllGather started at the layer's beginning |
| **Controlled independent variable** | **Configuration: implementation (NCCL default or multimem) × SMs left free (0, 8, 16, 32) × overlap (collective during compute) or sequential (collective first, then compute)** |
| Workload variants | Communication-heavy (G = 1 GEMM 8192³, 256 MiB AllGather), balanced (G = 4, 64 MiB), compute-heavy (G = 16, 16 MiB) |
| Baseline | NCCL default, no reservation, overlapped (what a framework does today) |
| Repeats | 3 passes over the loop per configuration, 2 launches |

### Procedure

1. Predict each configuration's step time from E5.1: per layer, sequential = collective alone + G × compute(132 SMs); overlapped with k free SMs = max(G × compute(132 − k), collective time measured during compute with k free).
2. Pick the configuration with the smallest predicted time per workload.
3. Measure every configuration; compare the predicted best with the measured best and with the baseline.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Step time of the predicted-best configuration ÷ baseline | Below 1 where waiting for SMs is on the critical path | Value of choosing jointly |
| Predicted ÷ measured step time | Near 1 | Whether the profiles are enough to choose |

## E5.3 A real model step

Not planned for this session: it needs a training script with FSDP on symmetric memory. It follows if E5.2 shows a gain.

## Notes added after the runs (2026-12-04, 23:58 UTC)

- **E5.3 (the planner) was not built**: in E5.2 the default configuration was the best in all three workloads, so there was no choice for a planner to make.
- **A sustained-load check of the GEMM was added** (`gemm_sustained.py`: 25 consecutive batches of 40 kernels on all 8 GPUs) after the predictions for compute-dominated workloads came out 14–17% low; it showed that the 40-kernel profile of E5.1 measures a faster phase than a long run.

## E5.4 When is the default not the best? Collective chains during compute

Added 2026-12-05 about 00:43 UTC, before running, after E5.2 found the default best in three workloads that favoured it.

### Motivation

In E5.2 the default (nothing reserved) won for three reasons that are properties of the test, not of the problem: each layer had one AllGather that was started *before* the layer's GEMMs, so it never waited behind a running kernel; the compute was the kernel that loses most from giving up SMs; and the smallest reservation was 8 SMs. The question is under which conditions the default stops being the best, and by how much.

A reservation trades two things: every compute kernel runs slower on fewer SMs, and every collective issued while compute is running no longer waits for a kernel to end (E5.1: about 1.5 ms per call unreserved). The default should lose when many collectives are issued while compute runs (so the wait is paid many times and the collectives become the longer chain), when compute kernels are long (longer waits), or when the compute loses little from a small reservation.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **SMs left free: 0, 2, 4, 8, 16**, for each workload below |
| Workload | Per layer: N compute kernels are queued on the compute stream, then M AllGathers are issued one after the other (each starts when the previous has finished, as when each needs the previous one's result or they arrive over time); the layer ends when both chains are done. A step is 4 layers |
| Workloads (compute, N, M, AllGather size) | Square GEMM 8192³: (8, 8, 16 MiB), (8, 32, 16 MiB), (8, 16, 64 MiB). Attention: (32, 32, 16 MiB), (32, 64, 64 MiB), (32, 16, 256 MiB). Long GEMM 16384³: (2, 16, 64 MiB) |
| AllGather | NCCL (default settings) or multimem |
| Reference arrangements | Default: overlap with 0 SMs free and NCCL. Sequential: all M AllGathers first, then the N kernels, nothing reserved |
| Steps | 1 warm-up + 5 timed per configuration, median; 2 launches |
| Profiles for the prediction | Compute alone per kernel type and reservation, timed over about 0.7 s after 0.3 s of warm-up (E5.2 showed 40 kernels are too few); AllGather time per call while a queue of each compute type is running, per reservation; AllGather alone |

### Procedure

1. Profiles (`corun2.py`, `E5_PART=profile`), then loops (`E5_PART=loop`), 2 launches each, 8 processes.
2. Prediction per layer, overlap with k SMs free: with t the compute time per kernel on 132 − k SMs, d the AllGather time during compute at k, and c the AllGather time alone: n = min(M, ⌊N·t ÷ d⌋) AllGathers finish while compute runs; layer time = N·t if n = M, otherwise N·t + (M − n)·c. Sequential: M·c + N·t at k = 0.
3. For each workload: measured best configuration, its gain over the default, and whether the prediction picks it.

### Privileged access

All 8 GPUs; green contexts (no privilege needed).

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Step time of the best reservation ÷ default | Below 1 for attention workloads with many AllGathers; about 1 or above for square GEMM | Whether the default is always the best |
| Predicted-best = measured-best | Yes if the three profiles are enough to plan with | Whether a planner can be built from profiles |
