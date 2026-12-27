# Plan 09: how far are existing fused kernels from the lower bound?

**Question:** on one 8-GPU H100 server, how much of the time of an existing fused kernel (a matrix multiplication fused with an AllGather or a ReduceScatter) lies above a lower bound that no implementation can beat, and how does that share change with the work per byte of the matrix multiplication and with the payload size?

Written on 2026-12-19 about 21:30 UTC, before the runs. Research plan: [research_plan_v4.md](../../notes/research_plan_v4.md), step 1. One trial run of Flux's own benchmark (one shape, 10 calls) was made before this plan to check that Flux works here; it is described in the research plan and is not a result.

## Why this is measured first

A planner that chooses the communication schedule inside a fused kernel can only remove time that lies between the existing fused kernel and the lower bound. If that share is a few percent, no planner is worth building for one server. If it is large, the next step is to find out where it comes from.

## Words used in this plan

| Word | Meaning |
|---|---|
| GEMM | A dense matrix multiplication |
| AllGather | Each of 8 GPUs holds one piece; afterwards every GPU holds all 8 pieces |
| ReduceScatter | Each of 8 GPUs holds a full buffer; afterwards GPU r holds piece r of the element-wise sum of the 8 buffers |
| Payload | The bytes of the whole gathered buffer of one GPU: the AllGather output or the ReduceScatter input |
| Fused kernel | One operation that does the GEMM and the collective together, so that the GEMM works on some data while other data still moves |
| CTA | A thread block; a kernel with c CTAs occupies up to c of the GPU's 132 processing cores at a time |
| Arm | One way of doing the whole operation, or one part of it measured alone |
| Lower bound | The larger of two times measured alone: the GEMM with its input already on the GPU, and the collective. A fused operation must do both, so it cannot be faster than either |

## Arms

The same arms are used in both sub-experiments. "Collective" is the AllGather in E9.1 and the ReduceScatter in E9.2.

| Arm | What runs | Used for |
|---|---|---|
| Collective alone | NCCL's collective through PyTorch | Lower bound |
| GEMM alone, PyTorch | `torch.matmul` on data that is already on the GPU | Lower bound; first half or second half of the sequential arm |
| GEMM alone, Flux | Flux's GEMM kernel without communication, on data that is already on the GPU | Lower bound; shows whether Flux's GEMM is as fast as PyTorch's |
| Sequential | The collective and the PyTorch GEMM one after the other (AllGather then GEMM; GEMM then ReduceScatter), timed as one operation | What fusing gains |
| Split into pieces, not fused | PyTorch's symmetric-memory operator: the collective is split into one piece per GPU, and a GEMM on each piece runs while other pieces move | What overlap gains without a fused kernel. Run only if the operator works in this software environment |
| Fused | Flux's fused kernel with its default options | What a planner must beat |
| Collective of 16 bytes | NCCL's collective with a 16-byte piece per GPU | The fixed time of one collective call in this harness |

## E9.1 AllGather + GEMM

### Motivation

In a transformer layer run with tensor parallelism, the input activations are split by rows over the GPUs. Each GPU gathers all rows and multiplies them with its own slice of the weight matrix. The AllGather payload is (rows × hidden size), and the GEMM work per payload byte grows with the width of the GPU's weight slice.

Two things are unknown:

- Whether Flux's fused kernel is already close to the lower bound on H100.
- Whether the answer differs between shapes where the GEMM takes longer than the AllGather and shapes where the AllGather takes longer. A planner has different goals in the two cases: fewer cores taken from the GEMM in the first, a faster transfer in the second.

If the fused kernel is within 5% of the bound in every shape, the single-server case of the research plan is closed. If it is 10% or more above the bound in some shapes, those shapes are studied next.

### Configuration

All matrices are bfloat16. Per GPU: input piece (M ÷ 8) × K, weight slice n × K, output M × n.

| Knob | Value |
|---|---|
| **Controlled independent variable 1** | **Width of the weight slice per GPU, n: 1024, 2048, 4096** (GEMM work per payload byte) |
| **Controlled independent variable 2** | **Rows M: 2048, 8192, 32768** (payload 32, 128, 512 MiB) |
| Hidden size K | 8192 |
| **Controlled independent variable 3** | **NCCL CTA count: NCCL's own choice; 64 for both the lowest and highest allowed count** (affects the arms that use NCCL) |
| GPUs | All 8, one process per GPU |
| Flux options | Defaults: on this server every GPU copies each peer's piece directly, with device-to-device copies issued from the host |
| Calls | 10 warm-up calls, then 30 timed calls per arm |
| Launches | 3 per shape and NCCL setting; the order of the shapes is rotated between launches |

### Procedure

1. For each launch, start 8 processes, one per GPU, and create the buffers and kernels for one shape.
2. For each arm in turn, run 40 calls. Before each call the 8 processes meet at a barrier, and each waits until its GPU is idle. Each process then reads the host clock, issues the operation, waits until its GPU has finished, and reads the clock again.
3. The time of one call is the largest of the 8 processes' times, because the operation is complete when the slowest GPU is done.
4. Check once per launch that the fused result equals the sequential result.
5. Record the software versions and the NCCL setting with every launch.

### Privileged access

None. All 8 GPUs are used; the user confirmed on 2026-12-19 that no one else is using them.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Time of one operation (H14) for each arm | Sequential > fused > lower bound in every shape | Whether the harness orders the arms as theory requires |
| Share of sequential time saved by the fused kernel (H15) | 10–40%, largest where the two parts take about equally long | What fusing already gains |
| Share of fused time above the lower bound (H16) | Unknown; this is the question. Guess: small (under 10%) where the GEMM is the longer part and the payload is large; larger where the AllGather is the longer part and at 32 MiB | Whether a planner has anything to gain, and in which shapes |
| Time of the collective alone ÷ time of the GEMM alone | From about 0.3 (n = 4096) to above 1 (n = 1024) | Which of the two cases of the research plan a shape belongs to |
| Results equal (H9) | Equal within bfloat16 rounding in every launch | Valid runs from invalid ones |

## E9.2 GEMM + ReduceScatter

### Motivation

The second matrix multiplication of a tensor-parallel layer has the opposite order: each GPU multiplies its slice of the input, and the outputs of all GPUs are summed and split by rows. The collective can only start when output exists, so the fused kernel sends output tiles while later tiles are still being computed.

The transfer method differs from E9.1 (the kernel that computes also sends), so the distance to the bound may differ too. The same thresholds apply.

### Configuration

All matrices are bfloat16. Per GPU: input slice M × k, weight slice N × k, full output M × N, result (M ÷ 8) × N.

| Knob | Value |
|---|---|
| **Controlled independent variable 1** | **Width of the input slice per GPU, k: 1024, 2048, 4096** (GEMM work per payload byte) |
| **Controlled independent variable 2** | **Rows M: 2048, 8192, 32768** (payload 32, 128, 512 MiB) |
| Hidden size N | 8192 |
| **Controlled independent variable 3** | **NCCL CTA count: NCCL's own choice; 64** |
| GPUs, calls, launches | As E9.1 |
| Flux options | Defaults |

### Procedure

As E9.1, with the GEMM before the collective in the sequential arm.

### Privileged access

None.

### Metrics

As E9.1. Expected: the same ordering of arms; no guess for the share above the bound.

## E9.3 GEMM + ReduceScatter: where the 8 partial results are added

Added on 2026-12-19 about 22:15 UTC, after E9.1 and E9.2 and before the runs of E9.3.

### Motivation

In E9.2 Flux's fused kernel was slower than the sequential arm in all 9 shapes. Flux's source shows why this may be: for bfloat16 the kernel only delivers each GPU's partial output, and a separate step then adds the 8 partial results. Flux has a second variant that adds inside the kernel, but its kernel generator builds that variant only for float16.

bfloat16 is the usual data type for inference and for the forward pass of training, so it stays the reference. The float16 variant is still worth one measurement, because it is the only existing fused kernel that reduces inside the kernel. It shows whether the slow result of E9.2 comes from the separate adding step or from fusing a GEMM with a ReduceScatter as such.

If float16 with adding inside the kernel beats sequential, the method works on this server and what bfloat16 lacks is a way to add inside the kernel. If it does not, fusing this operation does not pay on this server with any existing kernel.

### Configuration

Shapes, calls and launches as E9.2.

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Data type and place of the addition: bfloat16 with a separate adding step; float16 with a separate adding step; float16 with adding inside the kernel** |
| Rows M | 2048, 8192, 32768 (payload 32, 128, 512 MiB) |
| Width of the input slice per GPU | 1024, 2048, 4096 |
| Hidden size | 8192 |
| NCCL CTA count | 64 in every launch (the faster setting for the sequential arm in all 9 shapes of E9.2) |
| Arms | Separate adding step: all 7 arms. Adding inside the kernel: collective alone, GEMM alone (PyTorch and Flux), sequential, fused |
| Launches | 3 per shape and variant, 81 in total; variants alternate within each shape |

### Procedure

As E9.2. The three variants of one shape run directly after each other, so that each float16 value has a bfloat16 value from the same minutes.

### Privileged access

None. All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Time of one operation (H14) per variant | float16 with a separate step about equal to bfloat16 with a separate step | Whether the data type alone changes anything |
| Share of sequential time saved (H15), float16 with adding inside the kernel | Unknown. Positive if the separate step is the cause of E9.2's result | The adding step from the method as such |
| Share of fused time above the lower bound (H16) | If positive saving: of the size seen for AllGather + GEMM (10–25%) | Whether this operation leaves more room than AllGather + GEMM |
| Results equal (H9) | Within 2% of the largest value | Valid runs |

## What this plan does not do

- It does not find out where the time above the bound comes from (cores taken from the GEMM, transfer speed, or delivery order). That is step 3 of the research plan and depends on this result.
- It does not tune Flux. Flux has no tuned settings for the H100 80 GB model and falls back to defaults; the report must say so.
- It uses NCCL's collectives for the lower bound. A multicast AllGather was faster than NCCL's at 32 MiB in an earlier series; if the 32 MiB shapes decide the answer, the bound must be repeated with it.

## Notes added after the runs

- 2026-12-19: both sub-experiments ran as planned, 108 launches. Report: [README.md](README.md).
- 2026-12-19: the expectation "sequential > fused" did not hold for GEMM + ReduceScatter (fused slower in 9 of 9 shapes) nor for AllGather + GEMM at 32 MiB (2 of 3 shapes). These are findings, not errors.
- 2026-12-19: the statement above that Flux "falls back to defaults" on H100 was not verified. Flux's source has tuned settings for A100 and H800 only; which settings it applied on this server was not checked.
- 2026-12-19: Flux's option that adds the 8 outputs inside the GEMM + ReduceScatter kernel accepts only float16 input, so it could not be part of E9.2. E9.3 was added to measure it.
- 2026-12-19: E9.3 ran as planned, 81 launches. float16 with adding inside the kernel is still slower than sequential in 9 of 9 shapes, so the separate adding step is not the main cause of E9.2's result. The expectation "float16 with a separate step about equal to bfloat16" held (within 3%).
