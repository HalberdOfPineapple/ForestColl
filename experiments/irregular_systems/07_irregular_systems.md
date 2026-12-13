# Plan 07: irregular systems (direction D)

**Question:** on systems that are not uniform (a server with a GPU out of service, mixed GPU generations, unequal NICs), what does NCCL achieve, and how far is it from a synthesized schedule?

Written on 2026-12-04. Research plan: [research_plan_v3.md](../../notes/research_plan_v3.md), direction D. **Status: not run. Both experiments need two or more servers; this machine has one.** The model side is done in [plan 01](../multimem_optimum/README.md#heterogeneous-systems-and-allgather-alone): for 8 + 7 GPUs with 400 Gb/s NICs it predicts 350 GB/s for the multimem-aware optimum against 281 GB/s for ForestColl's (1.245), certified by column generation.

## E7.1 An executor for tree schedules

### Motivation

No multi-server schedule can be measured without code that runs a set of trees: multimem and plain stores inside a server, RDMA between servers.

### Configuration

| Knob | Value |
|---|---|
| Input | Trees from `multimem_optimum/colgen.py` or `general_colgen.py`: per root, arcs (unicast, multicast, load-reduce) with shares |
| Inside a server | Kernels as in `common/mcmulti.cu` (multicast store, load-reduce, plain stores), fused per GPU where one thread can do a tree's reduce and broadcast steps in turn (plan 02: separate roles need about 30 times the CTAs) |
| Between servers | One-sided RDMA writes into registered GPU memory (GPUDirect), one queue pair per (GPU, peer GPU) used by the trees |
| Check | On one server: the executor running the single-server optimum must match NCCL's two-shot kernel (276 GB/s at 8 GPUs) |

### Procedure

1. Translate a tree set into per-GPU work lists (which bytes, which primitive, which peer).
2. Run the single-server check.
3. On two servers: correctness, then rates.

### Privileged access

Single-server check: all 8 GPUs. The rest: two servers with RDMA NICs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 of the single-server optimum through the executor | Within 2% of NCCL's kernel | Executor overhead from schedule quality |

## E7.2 NCCL and synthesized schedules on uneven servers

### Motivation

The model predicts gains over ForestColl on partial servers; whether there is a gain over NCCL is unknown.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **GPUs used on the second server: 8, 7, 6, 4** (first server 8) |
| Arms | NCCL default; NCCL with the algorithm forced (Ring, Tree, NVLS, NVLSTree); the synthesized schedule through the executor |
| Collectives, sizes | AllReduce, 64 MiB to 2 GiB per GPU |
| Also | Link counters on both servers; NIC counters; a NIC-load-next-to-multimem test (the model assumes independence) |

### Procedure

1. Check from the NCCL log which algorithm runs in each case.
2. Interleave arms, 5 repeats.
3. Compare with the model's predictions for each system (measured costs, measured NIC rate).

### Privileged access

Two H100 servers with one 400 Gb/s (or faster) NIC per GPU.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 per arm and system | Model: 285 GB/s (8 + 8) for the optimum against 277 for the hierarchical schedule; larger gaps on 8 + 7 if NCCL falls back to Ring | Whether irregular systems are where synthesis pays |
