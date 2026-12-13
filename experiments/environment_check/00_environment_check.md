# Plan 00: environment check

**Question:** does PyTorch symmetric memory with multicast work on this machine, so that later plans can use it?

Written on 2026-12-04 before the run.

## E0.1 Symmetric-memory rendezvous and the four multimem ops

### Motivation

Plan 03 compares PyTorch's symmetric-memory AllReduce ops with NCCL. They need a multicast-capable rendezvous on all 8 GPUs. A failure here would move plan 03 to NCCL only.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | None: pass or fail per op |
| GPUs | 0–7, one process per GPU (`torchrun --nproc-per-node 8`) |
| Buffer | 1 Mi elements, bfloat16, `symm_mem.empty` + `rendezvous` |
| Ops | `multimem_all_reduce_`, `one_shot_all_reduce`, `two_shot_all_reduce_`, `multimem_all_gather_out` |

### Procedure

1. Allocate and rendezvous; read the handle's `multicast_ptr` on every rank.
2. Run each op once with rank r holding r + 1; compare with the expected sum (or gathered values).
3. Record torch and NCCL versions.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Multicast pointer non-null on every rank | Yes | Multicast available from PyTorch or not |
| Correct elements (H9) per op | All correct | Op usable in plan 03 or not |
