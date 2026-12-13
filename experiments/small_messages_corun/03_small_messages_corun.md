# Plan 03: small messages and a co-running GEMM

**Question:** below the large-payload regime, which AllReduce implementation is fastest on one H100 box, and what does each cost a GEMM running at the same time?

Written on 2026-12-04 before the runs; a dated note marks the change after a deadlocked first attempt. Metric ids are in [00_common_setup.md](../00_common_setup.md).

## E3.1 Time per call against message size

### Motivation

Earlier runs in `~/nccl/experiments` covered 32 MiB and larger. A synthesizer that targets latency needs the crossovers between implementations at small sizes.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **AllReduce size per GPU: 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB, 16 MiB, 64 MiB, 256 MiB**, for each implementation |
| Implementations | NCCL (`torch.distributed.all_reduce`, NCCL 2.30.7 loaded at run time (`torch.cuda.nccl.version()` reports 2.29.7, the version torch was built against), NCCL's own algorithm choice), `symm_mem` one-shot, two-shot, multimem |
| Fixed | 8 GPUs, bfloat16, sum, one 256 MiB symmetric buffer per GPU |

### Procedure

1. Per size and implementation: barrier, 10 warm-up calls, barrier, 50 timed calls between CUDA events; maximum over ranks.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H6 | Multimem lowest at small sizes; one-shot falls behind as size grows | Latency regime of each implementation |

## E3.2 A GEMM next to AllReduce calls

### Motivation

In fused or overlapped training steps the collective shares the GPU with compute. Earlier series measured communication as the victim; this measures the GEMM.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Implementation, and AllReduce size 1 MiB or 64 MiB** |
| GEMM | 60 bfloat16 8192 × 8192 × 8192 products on a second stream |
| AllReduce | 80 calls of one size on the main stream, issued right after the GEMM loop starts; the same count on every rank |
| Repeats | 3 |

Dated note (2026-12-04): the first attempt issued calls until each rank's own GEMM finished, so ranks issued different numbers of collectives and the symmetric-memory kernels deadlocked (NCCL watchdog abort after 600 s). The fixed count of 80 replaced it.

### Procedure

1. GEMM alone; each implementation alone (50 calls); then together.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H7 | Larger for implementations with more CTAs | Which collective property costs compute |
| H6 during the GEMM | Higher than alone | Link-bound or SM-bound in co-run |

## E3.3 Collective CTA count and the GEMM's slowdown

Added 2026-12-04 about 05:16 UTC, before running, after E3.2 found that small NCCL calls cost the GEMM about twice what multimem calls cost.

### Motivation

Is the cost to compute set by how many SMs the collective occupies? NCCL lets the CTA count be pinned; NVLS and Ring differ in how many CTAs they need for full rate.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **NCCL CTAs: 2, 4, 8, 16, 32 (`NCCL_MIN_CTAS` = `NCCL_MAX_CTAS`)**, for **algorithm NVLS or Ring** (`NCCL_ALGO`) |
| Sizes | 1 MiB and 64 MiB |
| GEMM, calls | As E3.2: 60 bfloat16 8192³ products on a second stream; 80 AllReduce calls, same count on every rank |
| Repeats | 2 per setting |

### Procedure

1. One `torchrun` per (algorithm, CTAs, repeat), settings in rotated order; NCCL log (`NCCL_DEBUG=INFO`, subsystem `TUNING`) kept to confirm the algorithm and channel count.
2. Record AllReduce time alone and during the GEMM, and the GEMM's slowdown.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H7 against CTAs | Grows with CTAs if SM occupancy sets the cost | SM occupancy from other causes (launch pattern, memory traffic) |
| H6 alone against CTAs | Flat beyond the algorithm's need | The CTAs each algorithm needs |

## E3.4 Reserving SMs for the collective

Added 2026-12-04 about 05:46 UTC, before running, after E3.2 and E3.3 showed that next to a full-occupancy GEMM every collective call waits about one GEMM kernel for SMs.

### Motivation

If the GEMM is confined to 132 − k SMs (a CUDA green context), the k SMs it can never take are free for the collective. This should remove the wait at the price of the GEMM's own rate. The trade-off is what a synthesis objective with an SM budget needs.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **SMs left free for the collective, k: 0 (no green context), 8, 16, 32** |
| Collectives | `symm_mem` multimem AllReduce and NCCL (default settings), 1 MiB and 64 MiB |
| GEMM | 60 bfloat16 8192³ products on the green context's stream (or a normal stream for k = 0) |
| Calls | 80 AllReduce calls, same count on every rank |
| Repeats | 2 |

### Procedure

1. Per k: GEMM alone (on its SMs), each collective alone, then together.
2. Report the GEMM's rate against its full-GPU rate, and the collective's time per call during the GEMM.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H6 during the GEMM | Close to the time alone once k covers the collective's CTAs | SM wait from link contention |
| GEMM rate | About (132 − k)/132 of full rate alone; little extra loss together | Cost of the reservation |
