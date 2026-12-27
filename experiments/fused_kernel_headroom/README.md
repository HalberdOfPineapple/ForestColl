# How far existing fused kernels are from the lower bound (plan 09)

**Status (2026-12-19): run on 2026-12-19 on all 8 GPUs. 189 launches, 1,107 records, 0 failed launches, 0 results outside the tolerance.**

- 21:24–21:57 UTC: AllGather + GEMM and GEMM + ReduceScatter, 108 launches, 594 records.
- 22:14–22:45 UTC: Flux's variants of GEMM + ReduceScatter, 81 launches, 513 records.
- Plan: [09_fused_kernel_headroom.md](09_fused_kernel_headroom.md). Series setup: [00_common_setup.md](../00_common_setup.md). Research plan: [research_plan_v4.md](../../notes/research_plan_v4.md).

**Question:** on one 8-GPU H100 server, how much of the time of an existing fused kernel (a matrix multiplication fused with an AllGather or a ReduceScatter) lies above a lower bound that no implementation can beat, and how does that share change with the work per byte of the matrix multiplication and with the payload size?

**Answer: the two fused operations give opposite results. Flux's AllGather + GEMM is close to the bound from 128 MiB up, and what is left is mostly a fixed 0.1 ms per call. Flux's GEMM + ReduceScatter is slower than running the two parts one after the other in every shape and every variant measured.** [measured]

| Operation | Payload | Fused kernel (Flux): share of its time above the lower bound | Fused kernel: share of sequential time saved |
|---|---|---|---|
| AllGather + GEMM | 128 and 512 MiB | 8.6–22.7% | 11.0–38.7% |
| AllGather + GEMM | 32 MiB | 36.7–41.4% | −28.6% to +5.4% |
| GEMM + ReduceScatter, bfloat16 | 32, 128 and 512 MiB | 50.4–72.3% | −125.6% to −40.2% (slower than sequential) |
| GEMM + ReduceScatter, float16, the 8 outputs added inside the kernel | 32, 128 and 512 MiB | 45.1–69.5% | −106.1% to −32.2% (slower than sequential) |

- **AllGather + GEMM: the time above the bound is 0.099–0.129 ms in 7 of 9 shapes, from 32 MiB to 512 MiB.** It does not grow with the payload, so a faster transfer would not remove it. In the other 2 shapes most of the extra time is Flux's GEMM kernel, which is 8–9% slower there than PyTorch's.
- **GEMM + ReduceScatter: the fused kernel takes 1.4–2.3 times the sequential time, and the place where the 8 outputs are added is not the main cause.** Flux adds them in a separate step for bfloat16. Its float16 variant adds them inside the kernel; that is 6–8% faster at 128 and 512 MiB and still 1.3–2.1 times the sequential time.
- **In every variant the output leaves the computing kernel slowly:** at 107–200 GB/s, against 240–390 GB/s for NCCL's ReduceScatter alone. Why is not known.
- **PyTorch's operator, which splits the collective into pieces without a fused kernel, is slower than Flux for AllGather + GEMM in all 9 shapes** and slower than sequential for GEMM + ReduceScatter in all 9.
- **Consequence for the research plan:** for AllGather + GEMM on one server, a planner that only chooses how data moves has little to gain at 128 MiB and above. For GEMM + ReduceScatter the fastest existing way is the sequential arm, which is 26–49% above the bound, so that operation has the most room.

## Words used in this report

| Word | Meaning | Id in [the metric registry](../00_common_setup.md#metric-registry) |
|---|---|---|
| GEMM | A dense matrix multiplication | |
| AllGather | Each of 8 GPUs holds one piece; afterwards every GPU holds all 8 pieces | |
| ReduceScatter | Each of 8 GPUs holds a full buffer; afterwards GPU r holds piece r of the element-wise sum of the 8 buffers | |
| Collective | The AllGather or the ReduceScatter | |
| Payload | The bytes of the whole gathered buffer of one GPU: the AllGather output or the ReduceScatter input | |
| Shape | One combination of rows M and slice width (section "Shapes") | |
| Arm | One way of doing the whole operation, or one part of it measured alone (section "Arms") | |
| CTA | A thread block; a kernel with c CTAs occupies up to c of the GPU's 132 processing cores at a time | |
| Launch | One start of 8 processes, one per GPU, that measures one shape | |
| Variant | For GEMM + ReduceScatter: one data type together with the place where the 8 GPUs' outputs are added (a separate step after the kernel, or inside the kernel) | |
| Time of one operation | Host time of one call, largest of the 8 GPUs, median of 30 calls | H14 |
| Lower bound | The larger of two times measured alone: the GEMM with its input already on the GPU, and the collective | Part of H16 |
| Share of sequential time saved | (sequential − arm) ÷ sequential | H15 |
| Share of time above the bound | (arm − lower bound) ÷ arm | H16 |
| Results equal | The arm's result differs from the sequential result by at most 2% of the largest value | H9 |

## Background

### The two operations

A transformer layer that is split over 8 GPUs (tensor parallelism) contains two patterns of matrix multiplication with communication.

- **AllGather + GEMM.** The input rows are split over the GPUs. Each GPU gathers all rows from the others, then multiplies the full input with its own slice of the weight matrix. The GEMM needs the AllGather's output.
- **GEMM + ReduceScatter.** Each GPU multiplies its slice of the input with its slice of the weight. The 8 outputs must then be added, and each GPU keeps one eighth of the rows of the sum. The ReduceScatter needs the GEMM's output.

In both patterns one part needs the other's output, so the two parts cannot simply run at the same time. Overlap is possible only piece by piece: the GEMM works on the rows that have arrived while later rows still move, or the collective sends output tiles that are finished while later tiles are still computed.

### The hardware

The server has 8 NVIDIA H100 GPUs joined by one NVLink switch. Each GPU can send and receive 478 GB/s. Each GPU has 132 processing cores (SMs); a kernel occupies as many of them as it has thread blocks (CTAs).

### The implementations compared

| Implementation | How it works |
|---|---|
| NCCL | NVIDIA's collective library, used by PyTorch. Its AllGather and ReduceScatter are separate kernels that run before or after the GEMM |
| Flux (ByteDance, version 1.1.2) | A library of fused kernels. For AllGather + GEMM on a server with an NVLink switch, every GPU copies each peer's piece directly with device-to-device copies issued from the host, and the GEMM kernel waits for a flag per piece before it reads that piece. For GEMM + ReduceScatter with default options, the GEMM kernel writes each output tile into a buffer on the GPU that will keep those rows, and every GPU then adds the 8 partial results it received in a separate step. An option adds inside the kernel instead; Flux accepts it only for float16 input |
| PyTorch symmetric memory | Operators that split the collective into one piece per GPU and run a GEMM on each piece while other pieces move. No fused kernel is involved |

### The lower bound

A fused operation must still do all of the GEMM and all of the collective. It can therefore not be faster than the GEMM alone with its input already on the GPU, and not faster than the collective alone. The lower bound of a shape is the larger of these two measured times.

The bound may not be reachable. A GEMM cannot work on rows that have not arrived, so some waiting is unavoidable. The distance between a fused kernel and the bound is thus the most that any improvement can gain, not what an improvement will gain.

![Reference times of one shape](results/2026-12-19/figures/reference_times_example.png)

Figure 1: the reference times of one shape (AllGather + GEMM, 8192 rows, weight slice 4096 wide, 128 MiB payload). x = time of one call in ms (largest of 8 GPUs, median of 30 calls, median of 3 launches). Green = the collective, grey = the GEMM, orange = PyTorch's operator, blue = Flux's fused kernel. The dashed line is the lower bound of this shape, here the GEMM alone.

## Arms

| Arm | What runs |
|---|---|
| Collective alone | NCCL's AllGather or ReduceScatter, called through PyTorch |
| GEMM alone, PyTorch | PyTorch's matrix multiplication on data that is already on the GPU |
| GEMM alone, Flux | Flux's GEMM kernel without communication, on data that is already on the GPU |
| Sequential | The collective and PyTorch's GEMM one after the other, timed as one operation |
| Split into pieces | PyTorch's symmetric-memory operator |
| Fused | Flux's fused kernel with its default options |
| Collective of 16 bytes | NCCL's collective with a 16-byte piece per GPU: the fixed time of one collective call |

## Shapes

All matrices are bfloat16 (2 bytes per element). The hidden size is 8192 in every shape.

| | AllGather + GEMM | GEMM + ReduceScatter |
|---|---|---|
| Input per GPU | (M ÷ 8) rows × 8192 | M rows × k |
| Weight per GPU | n × 8192 | 8192 × k |
| GEMM per GPU | (M × 8192) times (8192 × n), result M × n | (M × k) times (k × 8192), result M × 8192 |
| Payload | M × 8192 × 2 bytes (the gathered input) | M × 8192 × 2 bytes (the full output) |
| "Slice width" in the tables | n | k |

M is 2048, 8192 or 32768 rows, which gives payloads of 32, 128 and 512 MiB. The slice width is 1024, 2048 or 4096. A wider slice means more GEMM work for the same payload.

## How each number is measured

1. **One call.** Before each call the 8 processes meet at a barrier, and each waits until its GPU is idle. Each process reads the host clock, issues the operation, waits until its GPU has finished all work, and reads the clock again. The time of the call is the largest of the 8 differences, because the operation is complete when the slowest GPU is done.
2. **One launch.** Each arm runs 10 warm-up calls and then 30 timed calls. The time of the launch is the median of the 30 timed calls.
3. **One table cell.** Each shape was launched 3 times with NCCL choosing its CTA count and 3 times with NCCL's CTA count fixed to 64. A cell is the median of the 3 launch times; brackets give the smallest and largest launch time.
4. **Fastest setting.** "Collective alone" and "Sequential" are the faster of the two NCCL settings. "GEMM alone" is the faster of PyTorch's GEMM and Flux's GEMM kernel.
5. **Lower bound** = the larger of "Collective alone" and "GEMM alone", in ms.
6. **Share of sequential time saved** = (Sequential − arm) ÷ Sequential, in percent. A negative value means the arm is slower than sequential.
7. **Share of time above the bound** = (arm − lower bound) ÷ arm, in percent. A value of 10% means that at most 10% of the arm's time could be removed by any improvement.

**Worked example** (AllGather + GEMM, 8192 rows, weight slice 4096, fused arm, first launch at 21:30:55 UTC):

| Step | Values | Result |
|---|---|---|
| First timed call, 8 processes | 0.801, 0.798, 0.799, 0.787, 0.780, 0.787, 0.802, 0.779 ms | The call took 0.802 ms (the largest) |
| This launch, 30 timed calls | Median of the 30 call times | 0.811 ms |
| The 3 launches | 0.811, 0.817, 0.816 ms | Cell: 0.816 (0.811–0.817) ms |
| Lower bound | Collective alone 0.397 ms, GEMM alone 0.716 ms | 0.716 ms (the larger) |
| Share of sequential time saved | Sequential 1.111 ms: (1.111 − 0.816) ÷ 1.111 | 26.6% |
| Share of time above the bound | (0.816 − 0.716) ÷ 0.816 | 12.2% |

## Harness

| Item | Setting |
|---|---|
| GPUs | All 8 H100, one process per GPU, started with PyTorch's launcher |
| Software | Python 3.11.17, PyTorch 2.14.1 (CUDA 13.2), NCCL 2.30.7, Flux 1.1.2 at commit 19831ca, NVSHMEM 3.4.5; driver 595.71.05 |
| Flux build | The kernel library was built on 2026-10-20. A small fix was needed to run on this PyTorch version: Flux wraps another GPU's memory as a local tensor, and PyTorch rejected that; the fix tells PyTorch which device to use. It does not change any kernel |
| Flux options | Defaults. For AllGather + GEMM, Flux chose the pattern in which every GPU copies from every peer |
| NCCL settings | NCCL's own CTA choice; and 64 CTAs as both the lowest and the highest allowed count |
| Calls | 10 warm-up and 30 timed calls per arm and launch |
| Launches | AllGather + GEMM and GEMM + ReduceScatter: 3 per shape and NCCL setting, 108 in total; the order of the shapes was rotated between the 3 rounds. The variants of GEMM + ReduceScatter: 81 more, described in their section |
| Arms per launch | NCCL's own choice: all 7 arms. 64 CTAs: only the 4 arms that use NCCL or PyTorch's GEMM |
| Valid run | The launch ends without error, and the results of the fused and split arms differ from the sequential result by at most 2% of the largest value |

**Result check.** In all 54 launches that include them, the fused arm and the split arm gave results within the tolerance.

- AllGather + GEMM: both arms are bit for bit equal to the sequential result in 27 of 27 launches.
- GEMM + ReduceScatter: neither arm is bit for bit equal in any launch. The largest difference is 0.001 where the largest value is 0.11. That is one or two steps of bfloat16 at that size, as expected when 8 terms are added in a different order.

**Cross-check against Flux's own benchmark.** Flux ships a benchmark that times back-to-back calls with GPU timers, a different method from the one used here. It was run once for one shape per operation (30 timed calls, values of GPU 0), with NCCL choosing its CTA count.

| Operation, shape | Arm | This harness (ms) | Flux's benchmark (ms) |
|---|---|---|---|
| AllGather + GEMM, 8192 rows, slice 4096 | Sequential | 1.151 | 1.129 |
| AllGather + GEMM, 8192 rows, slice 4096 | Fused | 0.816 | 0.768 |
| GEMM + ReduceScatter, 8192 rows, slice 4096 | Sequential | 1.201 | 1.104 |
| GEMM + ReduceScatter, 8192 rows, slice 4096 | Fused | 1.670 | 1.64 |

The two methods order the arms in the same way. This harness gives times that are 0.02–0.10 ms longer, as expected for calls that each start from idle GPUs and include the host's work.

## AllGather + GEMM

### Motivation

Flux's AllGather + GEMM is the existing fused kernel that a communication planner would have to beat. Nobody had measured on this server how much room it leaves.

Two outcomes were possible. If the fused kernel is within 5% of the lower bound in every shape, nothing is left to gain on one server and that case of the research plan is closed. If it is 10% or more above the bound in some shapes, those shapes show where to look next.

The answer may differ between shapes where the GEMM takes longer than the AllGather and shapes where the AllGather takes longer. In the first kind a planner would try to take fewer processing cores from the GEMM; in the second it would try to move data faster. The plan guessed a small distance (under 10%) for long GEMMs and large payloads, and a larger one for short GEMMs and at 32 MiB.

### Setup

| Knob | Value |
|---|---|
| **Controlled independent variable 1** | **Width of the weight slice per GPU: 1024, 2048, 4096** (GEMM work per payload byte) |
| **Controlled independent variable 2** | **Rows M: 2048, 8192, 32768** (payload 32, 128, 512 MiB) |
| **Controlled independent variable 3** | **NCCL CTA count: NCCL's own choice; 64** |
| Hidden size | 8192 |
| Data type | bfloat16 |
| GPUs | 8 |
| Arms | The 7 arms of the section "Arms" |
| Calls and launches | 10 warm-up and 30 timed calls; 3 launches per shape and NCCL setting; 54 launches |

### Method

1. For each launch, 8 processes were started, one per GPU, and the buffers and kernels for one shape were created.
2. The arms ran in a fixed order: collective of 16 bytes, collective alone, GEMM alone with PyTorch, GEMM alone with Flux, sequential, fused, split into pieces. Each arm ran 40 calls as described in "How each number is measured".
3. After the last call of the fused arm and of the split arm, each process compared that arm's result with the result of the sequential arm.
4. The shapes were visited in a rotated order in each of the 3 rounds. For each shape, the launch with NCCL's own CTA choice was followed by the launch with 64 CTAs.

There were no deviations from the plan.

### Results

![Time of each arm divided by the lower bound, AllGather + GEMM](results/2026-12-19/figures/time_over_bound_allgather.png)

Figure 2: AllGather + GEMM. x = shape (rows, width of the weight slice, payload). y = time of one operation ÷ lower bound of that shape; the dashed line at 1 is the bound. One bar per arm: grey = sequential (faster NCCL setting), orange = PyTorch's split operator, blue = Flux's fused kernel. Each bar is the median of 3 launches; the black line on a blue bar spans the smallest and largest launch.

Parts measured alone and the lower bound (ms, median of 3 launches):

| Rows M | Slice width | Payload (MiB) | Collective alone (ms) | GEMM alone (ms) | Collective ÷ GEMM | Lower bound (ms) |
|---|---|---|---|---|---|---|
| 2048 | 1024 | 32 | 0.148 | 0.068 | 2.17 | 0.148 |
| 2048 | 2048 | 32 | 0.149 | 0.109 | 1.37 | 0.149 |
| 2048 | 4096 | 32 | 0.152 | 0.196 | 0.77 | 0.196 |
| 8192 | 1024 | 128 | 0.399 | 0.200 | 1.99 | 0.399 |
| 8192 | 2048 | 128 | 0.399 | 0.367 | 1.09 | 0.399 |
| 8192 | 4096 | 128 | 0.397 | 0.716 | 0.55 | 0.716 |
| 32768 | 1024 | 512 | 1.376 | 0.721 | 1.91 | 1.376 |
| 32768 | 2048 | 512 | 1.377 | 1.438 | 0.96 | 1.438 |
| 32768 | 4096 | 512 | 1.385 | 3.063 | 0.45 | 3.063 |

Whole operation:

| Rows M | Slice width | Sequential (ms) | Split into pieces (ms) | Fused, Flux (ms) (min–max of 3 launches) | Fused: saved of sequential (%) | Fused: above bound (%) | Fused: above bound (ms) | Split: saved of sequential (%) | Split: above bound (%) |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 0.197 | 0.454 | 0.253 (0.250–0.257) | -28.6 | 41.4 | 0.105 | -130.8 | 67.3 |
| 2048 | 2048 | 0.243 | 0.436 | 0.255 (0.255–0.286) | -5.1 | 41.4 | 0.106 | -79.8 | 65.8 |
| 2048 | 4096 | 0.328 | 0.492 | 0.310 (0.308–0.338) | 5.4 | 36.7 | 0.114 | -50.0 | 60.1 |
| 8192 | 1024 | 0.575 | 0.694 | 0.512 (0.499–0.529) | 11.0 | 22.0 | 0.113 | -20.6 | 42.5 |
| 8192 | 2048 | 0.746 | 0.725 | 0.515 (0.515–0.518) | 30.9 | 22.7 | 0.117 | 2.9 | 45.0 |
| 8192 | 4096 | 1.111 | 0.953 | 0.816 (0.811–0.817) | 26.6 | 12.2 | 0.099 | 14.2 | 24.9 |
| 32768 | 1024 | 2.087 | 1.777 | 1.505 (1.499–1.520) | 27.9 | 8.6 | 0.129 | 14.9 | 22.6 |
| 32768 | 2048 | 2.782 | 1.906 | 1.706 (1.628–1.718) | 38.7 | 15.7 | 0.268 | 31.5 | 24.5 |
| 32768 | 4096 | 4.278 | 3.595 | 3.401 (3.390–3.420) | 20.5 | 9.9 | 0.337 | 16.0 | 14.8 |

The fused kernel against its own two parts. "Larger of the two parts" uses Flux's own GEMM kernel, not the fastest GEMM:

| Rows M | Slice width | Fused, Flux (ms) | GEMM alone, Flux (ms) | Collective alone (ms) | Fused − larger of the two parts (ms) |
|---|---|---|---|---|---|
| 2048 | 1024 | 0.253 | 0.098 | 0.148 | 0.105 |
| 2048 | 2048 | 0.255 | 0.109 | 0.149 | 0.106 |
| 2048 | 4096 | 0.310 | 0.196 | 0.152 | 0.114 |
| 8192 | 1024 | 0.512 | 0.201 | 0.399 | 0.113 |
| 8192 | 2048 | 0.515 | 0.367 | 0.399 | 0.117 |
| 8192 | 4096 | 0.816 | 0.787 | 0.397 | 0.028 |
| 32768 | 1024 | 1.505 | 0.759 | 1.376 | 0.129 |
| 32768 | 2048 | 1.706 | 1.567 | 1.377 | 0.139 |
| 32768 | 4096 | 3.401 | 3.315 | 1.385 | 0.086 |

Settings behind the fastest values (ms):

| Rows M | Slice width | Collective alone, NCCL's choice | Collective alone, 64 CTAs | Sequential, NCCL's choice | Sequential, 64 CTAs | GEMM alone, PyTorch | GEMM alone, Flux | Collective of 16 bytes |
|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 0.148 | 0.156 | 0.197 | 0.202 | 0.068 | 0.098 | 0.046 |
| 2048 | 2048 | 0.149 | 0.154 | 0.243 | 0.245 | 0.112 | 0.109 | 0.041 |
| 2048 | 4096 | 0.152 | 0.154 | 0.328 | 0.331 | 0.200 | 0.196 | 0.043 |
| 8192 | 1024 | 0.420 | 0.399 | 0.596 | 0.575 | 0.200 | 0.201 | 0.044 |
| 8192 | 2048 | 0.416 | 0.399 | 0.768 | 0.746 | 0.371 | 0.367 | 0.046 |
| 8192 | 4096 | 0.421 | 0.397 | 1.151 | 1.111 | 0.716 | 0.787 | 0.051 |
| 32768 | 1024 | 1.426 | 1.376 | 2.159 | 2.087 | 0.721 | 0.759 | 0.046 |
| 32768 | 2048 | 1.426 | 1.377 | 2.853 | 2.782 | 1.438 | 1.567 | 0.040 |
| 32768 | 4096 | 1.423 | 1.385 | 4.327 | 4.278 | 3.063 | 3.315 | 0.045 |

Observations:

- At 128 and 512 MiB the fused kernel is 8.6–22.7% above the lower bound and 11.0–38.7% faster than sequential, in all 6 shapes.
- At 32 MiB the fused kernel is 36.7–41.4% above the bound. It is slower than sequential in 2 of the 3 shapes and 5.4% faster in the third.
- The time above the bound, in ms, is 0.099–0.129 in 7 of the 9 shapes. The 2 exceptions are 32768 rows with slice widths 2048 (0.268 ms) and 4096 (0.337 ms).
- Flux's GEMM kernel alone is 5–10% slower than PyTorch's in the 4 shapes with the most GEMM work (0.787 against 0.716 ms; 0.759 against 0.721; 1.567 against 1.438; 3.315 against 3.063). In the smallest shape it is 44% slower (0.098 against 0.068 ms). In the other 4 shapes the two are within 3%.
- The fused kernel exceeds the larger of its own two parts by 0.028–0.139 ms in every shape.
- The collective alone is 3–6% faster with 64 CTAs than with NCCL's own choice at 128 and 512 MiB, and 1–5% slower at 32 MiB.
- PyTorch's split operator is slower than the fused kernel in all 9 shapes. It is slower than sequential in the 3 shapes at 32 MiB and at 8192 rows with slice width 1024. Its launches differ by up to a factor of 2 at 32 MiB (0.443–0.903 ms in one shape).
- The fused kernel's 3 launches agree within 3% in 5 shapes; in the other 4 the spread is 6–12% (the largest: 0.255–0.286 ms).

### Interpretation

- **The overlap itself is nearly complete.** In every shape the fused kernel takes only 0.03–0.14 ms more than the longer of its own two parts. When the AllGather is the longer part, the GEMM adds almost nothing; when the GEMM is the longer part, the AllGather adds almost nothing. This is the purpose of a fused kernel, and Flux achieves it on this server.
- **Most of what remains does not depend on the payload.** In 7 of 9 shapes the time above the bound is about 0.1 ms, whether 32 MiB or 512 MiB are moved. A cost that stays the same when the payload grows 16 times is a cost per call, not a limit of transfer speed. This is an inference from the sizes; the experiment did not measure what the 0.1 ms is spent on.
- **Why the share above the bound falls with payload.** A fixed 0.1 ms is 41% of a 0.25 ms operation at 32 MiB and 9% of a 1.5 ms operation at 512 MiB. This matches the plan's guess that small payloads leave more room.
- **In the two exceptions, the GEMM kernel explains most of the extra time.** At 32768 rows with slice width 4096, Flux's GEMM alone is 0.252 ms slower than PyTorch's, out of 0.337 ms above the bound. With slice width 2048 it is 0.129 ms slower, out of 0.268 ms. This part has nothing to do with communication.
- **What a communication planner could change here is small.** A planner chooses which instructions move the data and how many CTAs do it. In this operation, that choice can affect neither the GEMM kernel's own speed nor, at 128 MiB and above, more than the 0.1 ms per call. Whether a different transfer method would lower the 0.1 ms is not known.
- **The plan's guess for short GEMMs was wrong at large payloads.** The shapes where the AllGather is the longer part were expected to leave more room. At 512 MiB that shape leaves the least (8.6%), because the fused kernel finishes 0.129 ms after the collective alone would.

### Limits

- The lower bound uses NCCL's AllGather as "the collective alone". At 32 MiB an AllGather built on the switch's multicast instruction reached 330 GB/s in an earlier series on this server, against 226 GB/s for NCCL's here (payload ÷ time, two different timing methods).
- The bound at 32 MiB may therefore be too high, and the share above it too low, in the two shapes where the collective is the longer part.
- Flux's own transfer was not timed alone. The statement that overlap is nearly complete compares the fused kernel with NCCL's collective, not with Flux's copies.
- Every call starts from idle GPUs, so fixed costs count in full. In a model, calls follow each other closely; Flux's own benchmark, which times such calls, gives 0.05 ms less for the one shape checked.
- Flux's GEMM kernels are not tuned for this GPU model (see "Device and software state").
- One hidden size (8192), one data type, 8 GPUs. Compute was never limited by other work on the GPU, so nothing here shows what the fused kernel costs a neighbouring kernel in processing cores.
- 3 launches per cell. Differences under about 3% between arms are within the spread between launches.

## GEMM + ReduceScatter

### Motivation

The second pattern has the opposite order: the collective needs the GEMM's output. Flux handles it differently from AllGather + GEMM: the kernel that computes also sends its output tiles. The distance to the bound can therefore differ from the first pattern.

The same two outcomes and thresholds apply. The plan made no guess for the share above the bound, and expected the fused kernel to be faster than sequential in every shape.

### Setup

| Knob | Value |
|---|---|
| **Controlled independent variable 1** | **Width of the input slice per GPU: 1024, 2048, 4096** (GEMM work per payload byte) |
| **Controlled independent variable 2** | **Rows M: 2048, 8192, 32768** (payload 32, 128, 512 MiB) |
| **Controlled independent variable 3** | **NCCL CTA count: NCCL's own choice; 64** |
| Hidden size | 8192 |
| Data type | bfloat16 |
| GPUs | 8 |
| Arms | The 7 arms of the section "Arms"; in the sequential arm the GEMM runs first |
| Flux options | Defaults: the 8 partial results are added in a separate step after the kernel, in one sum |
| Calls and launches | 10 warm-up and 30 timed calls; 3 launches per shape and NCCL setting; 54 launches |

### Method

The same four steps as for AllGather + GEMM, in the same launches' order, alternating with them shape by shape. There were no deviations from the plan.

### Results

![Time of each arm divided by the lower bound, GEMM + ReduceScatter](results/2026-12-19/figures/time_over_bound_reducescatter.png)

Figure 3: GEMM + ReduceScatter. x = shape (rows, width of the input slice, payload). y = time of one operation ÷ lower bound of that shape; the dashed line at 1 is the bound. Bars, colours and aggregation as in Figure 2. The y scale is the same as in Figure 2.

Parts measured alone and the lower bound (ms, median of 3 launches):

| Rows M | Slice width | Payload (MiB) | Collective alone (ms) | GEMM alone (ms) | Collective ÷ GEMM | Lower bound (ms) |
|---|---|---|---|---|---|---|
| 2048 | 1024 | 32 | 0.140 | 0.074 | 1.90 | 0.140 |
| 2048 | 2048 | 32 | 0.136 | 0.119 | 1.15 | 0.136 |
| 2048 | 4096 | 32 | 0.139 | 0.206 | 0.67 | 0.206 |
| 8192 | 1024 | 128 | 0.382 | 0.223 | 1.71 | 0.382 |
| 8192 | 2048 | 128 | 0.385 | 0.392 | 0.98 | 0.392 |
| 8192 | 4096 | 128 | 0.383 | 0.760 | 0.50 | 0.760 |
| 32768 | 1024 | 512 | 1.376 | 0.797 | 1.73 | 1.376 |
| 32768 | 2048 | 512 | 1.376 | 1.564 | 0.88 | 1.564 |
| 32768 | 4096 | 512 | 1.382 | 3.186 | 0.43 | 3.186 |

Whole operation:

| Rows M | Slice width | Sequential (ms) | Split into pieces (ms) | Fused, Flux (ms) (min–max of 3 launches) | Fused: saved of sequential (%) | Fused: above bound (%) | Fused: above bound (ms) | Split: saved of sequential (%) | Split: above bound (%) |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 0.193 | 0.570 | 0.362 (0.358–0.372) | -87.7 | 61.3 | 0.222 | -195.7 | 75.4 |
| 2048 | 2048 | 0.239 | 0.967 | 0.390 (0.388–0.390) | -63.2 | 65.0 | 0.253 | -304.9 | 85.9 |
| 2048 | 4096 | 0.324 | 0.688 | 0.454 (0.452–0.456) | -40.2 | 54.7 | 0.248 | -112.3 | 70.1 |
| 8192 | 1024 | 0.583 | 0.908 | 1.287 (1.277–1.287) | -120.5 | 70.3 | 0.905 | -55.5 | 57.9 |
| 8192 | 2048 | 0.761 | 1.088 | 1.414 (1.411–1.438) | -85.9 | 72.3 | 1.023 | -43.0 | 64.0 |
| 8192 | 4096 | 1.141 | 1.466 | 1.670 (1.670–1.680) | -46.3 | 54.5 | 0.910 | -28.4 | 48.2 |
| 32768 | 1024 | 2.158 | 2.720 | 4.867 (4.863–4.871) | -125.6 | 71.7 | 3.491 | -26.1 | 49.4 |
| 32768 | 2048 | 2.845 | 3.401 | 5.349 (5.349–5.350) | -88.0 | 70.8 | 3.785 | -19.6 | 54.0 |
| 32768 | 4096 | 4.328 | 4.789 | 6.424 (6.423–6.433) | -48.4 | 50.4 | 3.238 | -10.6 | 33.5 |

The fused kernel against its own GEMM. The last two columns are payload ÷ time, in GB/s: for the time the fused kernel takes beyond Flux's GEMM alone, and for NCCL's ReduceScatter alone.

| Rows M | Slice width | Fused, Flux (ms) | GEMM alone, Flux (ms) | Fused − GEMM alone, Flux (ms) | Payload ÷ (fused − GEMM alone, Flux) (GB/s) | Payload ÷ collective alone (GB/s) |
|---|---|---|---|---|---|---|
| 2048 | 1024 | 0.362 | 0.074 | 0.288 | 116 | 240 |
| 2048 | 2048 | 0.390 | 0.119 | 0.271 | 124 | 246 |
| 2048 | 4096 | 0.454 | 0.206 | 0.248 | 135 | 242 |
| 8192 | 1024 | 1.287 | 0.223 | 1.063 | 126 | 351 |
| 8192 | 2048 | 1.414 | 0.392 | 1.023 | 131 | 349 |
| 8192 | 4096 | 1.670 | 0.760 | 0.910 | 147 | 350 |
| 32768 | 1024 | 4.867 | 0.855 | 4.013 | 134 | 390 |
| 32768 | 2048 | 5.349 | 1.617 | 3.732 | 144 | 390 |
| 32768 | 4096 | 6.424 | 3.333 | 3.091 | 174 | 388 |

Settings behind the fastest values (ms):

| Rows M | Slice width | Collective alone, NCCL's choice | Collective alone, 64 CTAs | Sequential, NCCL's choice | Sequential, 64 CTAs | GEMM alone, PyTorch | GEMM alone, Flux | Collective of 16 bytes |
|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 0.140 | 0.144 | 0.257 | 0.193 | 0.078 | 0.074 | 0.041 |
| 2048 | 2048 | 0.140 | 0.136 | 0.245 | 0.239 | 0.124 | 0.119 | 0.039 |
| 2048 | 4096 | 0.142 | 0.139 | 0.329 | 0.324 | 0.209 | 0.206 | 0.040 |
| 8192 | 1024 | 0.409 | 0.382 | 0.614 | 0.583 | 0.226 | 0.223 | 0.039 |
| 8192 | 2048 | 0.407 | 0.385 | 0.798 | 0.761 | 0.400 | 0.392 | 0.039 |
| 8192 | 4096 | 0.410 | 0.383 | 1.201 | 1.141 | 0.762 | 0.760 | 0.042 |
| 32768 | 1024 | 1.433 | 1.376 | 2.206 | 2.158 | 0.797 | 0.855 | 0.043 |
| 32768 | 2048 | 1.432 | 1.376 | 2.915 | 2.845 | 1.564 | 1.617 | 0.041 |
| 32768 | 4096 | 1.433 | 1.382 | 4.353 | 4.328 | 3.186 | 3.333 | 0.039 |

Observations:

- The fused kernel is slower than sequential in all 9 shapes, by 40.2–125.6% of the sequential time. Its 3 launches agree within 4% in every shape.
- PyTorch's split operator is slower than sequential in all 9 shapes, by 10.6–304.9%. It is faster than the fused kernel at 128 and 512 MiB and slower at 32 MiB.
- The fused kernel is 50.4–72.3% above the lower bound.
- The time the fused kernel takes beyond its own GEMM grows with the payload: 0.25–0.29 ms at 32 MiB, 0.91–1.06 ms at 128 MiB, 3.09–4.01 ms at 512 MiB. Dividing the payload by this time gives 116–174 GB/s. NCCL's ReduceScatter alone moves the same payload at 240–390 GB/s.
- Flux's own benchmark shows the same order for the one shape checked: fused 1.64 ms, sequential 1.10 ms (section "Harness").

### Interpretation

- **On this server, neither existing way of overlapping a GEMM with a ReduceScatter pays off.** Running NCCL's ReduceScatter after PyTorch's GEMM is the fastest of the three in every shape. This contradicts the plan's expectation that the fused kernel would be faster than sequential.
- **The result is not caused by the measuring method.** Flux's own benchmark, with a different timing method, gives the same order and nearly the same times.
- **The extra time behaves like a slow transfer, not like a fixed cost.** It grows in proportion to the payload, at a rate that corresponds to 116–174 GB/s, about half to a third of what NCCL's ReduceScatter reaches. In AllGather + GEMM the extra time was fixed; here it is not.
- **This section alone cannot say why.** Flux's source shows that for bfloat16 the kernel only delivers partial outputs, and each GPU then adds the 8 partial results in a separate step. The next section tests whether that step is the cause.
- **For bfloat16 on this server, the fastest existing way to do this operation is the sequential arm.** It is itself 26–49% above the lower bound, because nothing overlaps.

### Limits

- This section uses Flux's default options and bfloat16 only. The next section varies the data type and the place of the addition. The ring pattern for the adding step was not tested.
- Flux's source contains tuned settings for A100 and H800 GPUs with 4 or 8 GPUs, and none for H100. Which settings it applied here was not checked.
- The Flux build is patched to run on a newer PyTorch than it was written for. The patch does not touch kernels, and AllGather + GEMM behaves as its authors describe, but an effect on this operation cannot be excluded.
- The lower bound uses NCCL's ReduceScatter as "the collective alone".
- PyTorch's split operator varies by up to a factor of 2 between launches at 32 MiB (0.544–1.108 ms in one shape).
- One hidden size, one data type, 8 GPUs, 3 launches per cell.

## GEMM + ReduceScatter: where the 8 partial results are added

### Motivation

In the section before, Flux's fused kernel was slower than the sequential arm in all 9 shapes. Flux's source suggests one cause. For bfloat16 the kernel only delivers each GPU's partial output, and a separate step then adds the 8 partial results.

Flux has a second variant that adds inside the kernel, but its kernel generator builds that variant only for float16. bfloat16 is the usual data type for inference and for the forward pass of training, so it stays the reference. The float16 variant is still worth measuring: it is the only existing fused kernel that adds inside the kernel, and it separates two explanations.

If float16 with adding inside the kernel beats the sequential arm, the method works on this server, and bfloat16 only lacks a way to add inside the kernel. If it does not, the separate step is not the cause, and fusing this operation does not pay on this server with any existing kernel.

### Setup

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Variant: bfloat16 with a separate adding step; float16 with a separate adding step; float16 with adding inside the kernel** |
| Rows M | 2048, 8192, 32768 (payload 32, 128, 512 MiB) |
| Width of the input slice per GPU | 1024, 2048, 4096 |
| Hidden size | 8192 |
| NCCL CTA count | 64 in every launch, the faster setting for the sequential arm in all 9 shapes of the section before |
| Arms | Separate adding step: all 7 arms. Adding inside the kernel: collective alone, GEMM alone (PyTorch and Flux), sequential, fused |
| GPUs | 8 |
| Calls and launches | 10 warm-up and 30 timed calls; 3 launches per shape and variant; 81 launches |

### Method

1. The launches, calls and timing are those of "How each number is measured". Each launch measures one shape in one variant.
2. The three variants of one shape ran directly after each other, so each float16 value has a bfloat16 value from the same minutes. The shapes were visited in a rotated order in each of the 3 rounds.
3. Every number of a variant is computed from that variant's own launches: its sequential arm, its lower bound and its fused kernel all use the same data type.
4. After the last call of the fused arm, each process compared its result with the sequential result of the same launch.

There were no deviations from the plan. The plan for this part was written after the first two parts had run and before these launches.

### Results

![Fused time divided by sequential time for three variants of GEMM + ReduceScatter](results/2026-12-19/figures/reduction_options.png)

Figure 4: GEMM + ReduceScatter, Flux's fused kernel in three variants. x = shape (rows, width of the input slice, payload). y = time of the fused kernel ÷ time of the sequential arm of the same data type; the dashed line at 1 is the sequential arm. One bar per variant (legend), median of 3 launches; the black line spans the smallest and largest launch.

Times in ms, median of 3 launches. "Fused − GEMM alone, Flux" is the time the fused kernel takes beyond Flux's own GEMM kernel; the last column divides the payload by that time.

| Rows M | Slice width | Payload (MiB) | Variant | Sequential | Lower bound | Fused (min–max of 3 launches) | Fused ÷ sequential | Fused: saved of sequential (%) | Fused: above bound (%) | Fused − GEMM alone, Flux | Payload ÷ (fused − GEMM alone, Flux) (GB/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rows M | Slice width | Payload (MiB) | Variant | Sequential | Lower bound | Fused (min–max of 3 launches) | Fused ÷ sequential | Fused: saved of sequential (%) | Fused: above bound (%) | Fused − GEMM alone, Flux | Payload ÷ (fused − GEMM alone, Flux) (GB/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 32 | bfloat16, separate adding step | 0.193 | 0.138 | 0.360 (0.359–0.364) | 1.87 | -86.7 | 61.7 | 0.288 | 117 |
| 2048 | 1024 | 32 | float16, separate adding step | 0.199 | 0.138 | 0.363 (0.362–0.374) | 1.82 | -81.9 | 61.9 | 0.290 | 116 |
| 2048 | 1024 | 32 | float16, adding inside the kernel | 0.271 | 0.174 | 0.394 (0.382–0.399) | 1.46 | -45.6 | 55.7 | 0.313 | 107 |
| 2048 | 2048 | 32 | bfloat16, separate adding step | 0.240 | 0.140 | 0.393 (0.392–0.394) | 1.64 | -63.9 | 64.4 | 0.276 | 122 |
| 2048 | 2048 | 32 | float16, separate adding step | 0.245 | 0.141 | 0.392 (0.389–0.405) | 1.60 | -60.4 | 64.0 | 0.268 | 125 |
| 2048 | 2048 | 32 | float16, adding inside the kernel | 0.244 | 0.141 | 0.410 (0.410–0.410) | 1.68 | -68.3 | 65.6 | 0.290 | 116 |
| 2048 | 4096 | 32 | bfloat16, separate adding step | 0.323 | 0.205 | 0.451 (0.450–0.452) | 1.40 | -39.7 | 54.6 | 0.246 | 136 |
| 2048 | 4096 | 32 | float16, separate adding step | 0.327 | 0.209 | 0.458 (0.453–0.459) | 1.40 | -39.9 | 54.5 | 0.250 | 134 |
| 2048 | 4096 | 32 | float16, adding inside the kernel | 0.332 | 0.207 | 0.473 (0.473–0.488) | 1.43 | -42.6 | 56.2 | 0.266 | 126 |
| 8192 | 1024 | 128 | bfloat16, separate adding step | 0.593 | 0.390 | 1.292 (1.278–1.300) | 2.18 | -117.7 | 69.8 | 1.061 | 126 |
| 8192 | 1024 | 128 | float16, separate adding step | 0.595 | 0.385 | 1.291 (1.275–1.291) | 2.17 | -116.7 | 70.2 | 1.063 | 126 |
| 8192 | 1024 | 128 | float16, adding inside the kernel | 0.606 | 0.386 | 1.197 (1.190–1.217) | 1.97 | -97.4 | 67.7 | 0.968 | 139 |
| 8192 | 2048 | 128 | bfloat16, separate adding step | 0.772 | 0.390 | 1.419 (1.413–1.425) | 1.84 | -83.7 | 72.5 | 1.028 | 131 |
| 8192 | 2048 | 128 | float16, separate adding step | 0.819 | 0.410 | 1.419 (1.397–1.441) | 1.73 | -73.3 | 71.1 | 1.009 | 133 |
| 8192 | 2048 | 128 | float16, adding inside the kernel | 0.780 | 0.406 | 1.319 (1.315–1.322) | 1.69 | -69.1 | 69.2 | 0.913 | 147 |
| 8192 | 4096 | 128 | bfloat16, separate adding step | 1.152 | 0.749 | 1.672 (1.665–1.676) | 1.45 | -45.1 | 55.2 | 0.923 | 145 |
| 8192 | 4096 | 128 | float16, separate adding step | 1.167 | 0.788 | 1.703 (1.699–1.707) | 1.46 | -46.0 | 53.7 | 0.908 | 148 |
| 8192 | 4096 | 128 | float16, adding inside the kernel | 1.187 | 0.788 | 1.569 (1.567–1.573) | 1.32 | -32.2 | 49.8 | 0.746 | 180 |
| 32768 | 1024 | 512 | bfloat16, separate adding step | 2.158 | 1.374 | 4.868 (4.866–4.871) | 2.26 | -125.6 | 71.8 | 4.019 | 134 |
| 32768 | 1024 | 512 | float16, separate adding step | 2.191 | 1.375 | 4.881 (4.871–4.884) | 2.23 | -122.8 | 71.8 | 3.991 | 135 |
| 32768 | 1024 | 512 | float16, adding inside the kernel | 2.199 | 1.380 | 4.531 (4.500–4.559) | 2.06 | -106.1 | 69.5 | 3.672 | 146 |
| 32768 | 2048 | 512 | bfloat16, separate adding step | 2.861 | 1.548 | 5.358 (5.351–5.359) | 1.87 | -87.3 | 71.1 | 3.776 | 142 |
| 32768 | 2048 | 512 | float16, separate adding step | 2.913 | 1.681 | 5.388 (5.383–5.389) | 1.85 | -84.9 | 68.8 | 3.634 | 148 |
| 32768 | 2048 | 512 | float16, adding inside the kernel | 2.919 | 1.650 | 4.934 (4.917–4.935) | 1.69 | -69.0 | 66.6 | 3.200 | 168 |
| 32768 | 4096 | 512 | bfloat16, separate adding step | 4.291 | 3.262 | 6.419 (6.415–6.435) | 1.50 | -49.6 | 49.2 | 3.088 | 174 |
| 32768 | 4096 | 512 | float16, separate adding step | 4.467 | 3.348 | 6.585 (6.576–6.596) | 1.47 | -47.4 | 49.2 | 3.166 | 170 |
| 32768 | 4096 | 512 | float16, adding inside the kernel | 4.467 | 3.381 | 6.164 (6.154–6.172) | 1.38 | -38.0 | 45.1 | 2.687 | 200 |

Range over the 9 shapes:

| Variant | Fused ÷ sequential | Fused: above bound (%) | Payload ÷ (fused − GEMM alone, Flux) (GB/s) | Shapes where fused is faster than sequential |
|---|---|---|---|---|
| Variant | Fused ÷ sequential | Fused: above bound (%) | Payload ÷ (fused − GEMM alone, Flux) (GB/s) | Shapes where fused is faster than sequential |
|---|---|---|---|---|
| bfloat16, separate adding step | 1.40–2.26 | 49.2–72.5 | 117–174 | 0 of 9 |
| float16, separate adding step | 1.40–2.23 | 49.2–71.8 | 116–170 | 0 of 9 |
| float16, adding inside the kernel | 1.32–2.06 | 45.1–69.5 | 107–200 | 0 of 9 |

Result check, fused arm against the sequential result of the same launch:

| Variant | Launches checked | Within 2% of the largest value |
|---|---|---|
| Variant | Launches checked | Within 2% of the largest value |
|---|---|---|
| bfloat16, separate adding step | 27 | 27 |
| float16, separate adding step | 27 | 27 |
| float16, adding inside the kernel | 27 | 27 |

Observations:

- The fused kernel is slower than the sequential arm in all 9 shapes of all 3 variants.
- float16 with a separate adding step is within 3% of bfloat16 with a separate adding step in every shape (fused time).
- Adding inside the kernel, against a separate step, both in float16: the fused kernel is 6.4–8.4% faster in the 6 shapes at 128 and 512 MiB, and 3.2–8.6% slower in the 3 shapes at 32 MiB.
- The time beyond Flux's own GEMM corresponds to 107–200 GB/s in every variant. NCCL's ReduceScatter alone moves the same payloads at 240–390 GB/s (section "GEMM + ReduceScatter").
- That time shrinks by 13–27% when the GEMM work grows 4 times (slice width 1024 to 4096) at the same payload.
- The bfloat16 values repeat those of the section before within 1% (fused time, 9 shapes), although the launches are an hour apart and the NCCL setting differs.
- In one cell the sequential arm is out of line: 2048 rows, slice width 1024, float16 with adding inside the kernel, 0.271 ms against 0.193 and 0.199 ms in the other two variants. Its "saved" value (−45.6%) is less negative for that reason only.

### Interpretation

- **The separate adding step is not the main cause.** Removing it gains 6–8% at 128 and 512 MiB and nothing at 32 MiB. The fused kernel with adding inside the kernel still takes 1.32–2.06 times the sequential time, so the first explanation of the motivation is rejected.
- **The data type is not the cause either.** float16 and bfloat16 give the same times on the same path.
- **What is slow is getting the output out of the computing kernel.** In every variant the fused kernel takes the time of its GEMM plus a time in proportion to the payload, at 107–200 GB/s. A dedicated ReduceScatter kernel moves the same bytes about twice as fast.
- **The delivery is hardly overlapped with the GEMM.** If the two overlapped, a GEMM with 4 times the work would hide most of the delivery; here it hides 13–27% of it. In AllGather + GEMM, by contrast, the longer part hid the shorter one almost completely.
- **Why the delivery is slow was not measured.** The source shows that the computing kernel writes its output tiles to other GPUs' memory itself. Whether the limit is the number of threads that write, the instruction used, or Flux's settings (tuned for H800 and A100, not H100) is not known.
- **For this operation there is room, and one option does not close it.** The fastest existing way on this server is the sequential arm, 26–49% above the lower bound (section "GEMM + ReduceScatter").

### Limits

- The ring pattern for the adding step and Flux's kernel settings were not varied.
- A fused kernel that adds inside the kernel for bfloat16 does not exist in Flux, so the reference data type could not be measured on that path.
- The float16 comparison shows what the adding step costs, not what a bfloat16 kernel of the same design would cost; the two types behaved alike on the shared path.
- The lower bound may not be reachable: a ReduceScatter cannot send output that is not computed yet.
- 3 launches per cell; one cell has a sequential time that is out of line (see observations).

## Putting the parts together

| Operation | Fused kernel against sequential | Fused kernel against the lower bound | What the remaining time looks like |
|---|---|---|---|
| AllGather + GEMM (section "AllGather + GEMM") | Faster in 7 of 9 shapes, by up to 38.7% | 8.6–22.7% above at 128 and 512 MiB; 36.7–41.4% at 32 MiB | About 0.1 ms per call in 7 of 9 shapes; a slower GEMM kernel in the other 2 |
| GEMM + ReduceScatter, bfloat16 (section "GEMM + ReduceScatter") | Slower in 9 of 9 shapes, by 40.2–125.6% | 50.4–72.3% above | Grows with the payload, as a transfer at 116–174 GB/s would |
| GEMM + ReduceScatter, float16, adding inside the kernel (section "GEMM + ReduceScatter: where the 8 partial results are added") | Slower in 9 of 9 shapes, by 32.2–106.1% | 45.1–69.5% above | The same pattern, at 107–200 GB/s |

Against the plan's thresholds:

- **"Within 5% of the bound in every shape: close the single-server case."** Not met. No shape is within 5%.
- **"10% or more above the bound in some shapes: study those shapes next."** Met for 7 of 9 AllGather + GEMM shapes and for all GEMM + ReduceScatter shapes.

What the numbers say about a communication planner on one server:

- **AllGather + GEMM at 128 MiB and above leaves little for a planner.** The existing fused kernel already hides the shorter part behind the longer one. The 0.1 ms per call matters only where operations are short.
- **AllGather + GEMM at 32 MiB is open.** There the fused kernel is not faster than sequential, and a collective with a lower fixed cost could change that. The bound itself must first be repeated with the fastest known AllGather at that size.
- **GEMM + ReduceScatter is the operation with the most room.** No existing kernel overlaps it successfully on this server, so the best existing time is the sequential arm, 26–49% above the bound. Flux's kernel delivers its output at about half of NCCL's speed and hardly overlaps the delivery with the GEMM.
- **A transfer issued by the kernel that also computes can be costly.** That is the quantity the research plan wants to model. This result says the cost can be large; it does not say why.
- **Nothing here tests the case the research plan cares most about: compute that is short of processing cores.** In these runs the GEMM had the whole GPU. The cost of communication in processing cores shows only when another kernel needs them.

## What to expect in practice

- **Where these numbers apply.** One 8-GPU H100 server, operations that start from idle GPUs, hidden size 8192, bfloat16, the software versions listed.
- **Where they do not.** Several servers, where network cards and not NVLink limit the collective; GPUs that run other kernels at the same time; other GPU models, for which Flux has tuned settings.
- **Expected gain of a communication planner over Flux for AllGather + GEMM on one server:** at most 9–23% of the operation time at 128–512 MiB, and realistically less, since part of that is the GEMM kernel and the bound may not be reachable.

## Device and software state

- Before the session, all 8 GPUs showed 0% utilization, 0 MiB memory in use and no processes. The same held after the session, at 30–31 °C on the GPUs read.
- No clock, power or device setting was changed.
- Flux's shared-memory helper library was rebuilt on 2026-12-19 with the compatibility fix. The fix is recorded with the results. The previous library is kept outside the repository.
- Flux's source has tuned settings for A100 and H800 only.

## Session log

Times are UTC on 2026-12-19, from file timestamps and the session record.

| Time | GPUs | What ran | Records |
|---|---|---|---|
| 21:01 | 0–7 | Flux's own AllGather + GEMM benchmark; failed on every process when the fused kernel was created | None |
| 21:03 | None | Compatibility fix; Flux's helper library rebuilt | The fix |
| 21:04 | 0–7 | Flux's own AllGather + GEMM benchmark, trial shape 4096 × 12288 × 49152, 10 calls; passed its result check | 1 log |
| About 21:09–21:23 | 0–7 | Trials of this harness. Two launches gave no output and were stopped by their time limit (the launcher had been started without an explicit meeting address for the processes). One launch hung when a second GEMM + ReduceScatter kernel was created in the same process; one shape per launch from then on | Not kept |
| 21:21–21:22 | 0–7 | Flux's own benchmarks for the cross-check, 30 calls each | 2 logs |
| 21:24–21:57 | 0–7 | AllGather + GEMM and GEMM + ReduceScatter: 108 launches, all ended without error | 594 |
| 22:13–22:14 | 0–7 | Trial of the two float16 variants on one shape | Not kept |
| 22:14–22:45 | 0–7 | Variants of GEMM + ReduceScatter: 81 launches, all ended without error | 513 |

## Files

| File | Content |
|---|---|
| [09_fused_kernel_headroom.md](09_fused_kernel_headroom.md) | The plan |
| [fused_bench.py](fused_bench.py) | Times the arms for one shape in one launch (one process per GPU) |
| [run_headroom.py](run_headroom.py), [run_reduction_options.py](run_reduction_options.py) | Start the 108 launches of the first two parts and the 81 launches of the variants |
| [analyze.py](analyze.py), [analyze_reduction_options.py](analyze_reduction_options.py) | From recorded calls to the summary tables |
| [make_figures.py](make_figures.py) | Draws the four figures from the summaries |
| [results/2026-12-19/headroom.jsonl](results/2026-12-19/headroom.jsonl) | One record per launch and arm, with the time of every call on every process |
| [results/2026-12-19/arm_times.csv](results/2026-12-19/arm_times.csv) | Median, smallest and largest launch time per shape, arm and NCCL setting |
| [results/2026-12-19/headroom_summary.csv](results/2026-12-19/headroom_summary.csv) | One row per shape: parts, bound, arms, shares |
| [results/2026-12-19/reduction_options.jsonl](results/2026-12-19/reduction_options.jsonl), [reduction_options_summary.csv](results/2026-12-19/reduction_options_summary.csv), [reduction_options_tables.md](results/2026-12-19/reduction_options_tables.md) | Records, summary and generated tables of the variants of GEMM + ReduceScatter |
| [results/2026-12-19/report_tables.md](results/2026-12-19/report_tables.md) | The tables of this report as generated |
| [results/2026-12-19/figures/](results/2026-12-19/figures/) | The four figures |
| `results/2026-12-19/crosscheck/` | Output of Flux's own benchmarks (trial and cross-check). Local only: the repository ignores log files |
| [results/2026-12-19/flux_compatibility_fix.diff](results/2026-12-19/flux_compatibility_fix.diff) | The change made to Flux |
| [results/2026-12-19/versions.txt](results/2026-12-19/versions.txt), `session.txt`, `gpus_before.csv`, `gpus_after.csv` | Software versions, start and end of every launch, GPU state |
| `results/2026-12-19/raw/` | Full output of every launch. Local only |
