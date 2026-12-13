# Environment check (plan 00)

**Status (2026-12-04): done.** Plan: [00_environment_check.md](00_environment_check.md). Series index: [PLANS.md](../PLANS.md).

## Question and answer

**Question:** does PyTorch symmetric memory with multicast work on this machine?

**Answer:** yes, on all 8 GPUs. Every rank's symmetric-memory handle has a non-null multicast pointer, and all four ops run and give correct results.

## Words used in this report

| Word in this report | Meaning | Id in [00_common_setup.md](../00_common_setup.md) |
|---|---|---|
| Op | One of PyTorch's symmetric-memory collectives | |
| Correct | Every element equals the expected value after one call | H9 |

## Symmetric-memory rendezvous and the four ops

### Motivation

Plan 03 needs these ops on 8 GPUs; a failure would restrict it to NCCL.

### Setup

| Setting | Value |
|---|---|
| GPUs | 0–7, all idle before the run |
| Software | torch 2.13.0+cu130, NCCL 2.30.7 loaded at run time (`torch.cuda.nccl.version()` reports 2.29.7, the version torch was built against) |
| Buffer | 1 Mi elements, bfloat16 |
| Launch | `torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port 29531 symm_mem_check.py` |

### Method

1. 2026-12-04, 03:11 UTC. One run.
2. A first launch without `--master-addr` timed out: the default rendezvous resolves the host name to an outside address. All later launches use 127.0.0.1.

### Results

| Op | Ran | Correct on all ranks |
|---|---|---|
| `multimem_all_reduce_` | yes | yes |
| `one_shot_all_reduce` | yes | yes |
| `two_shot_all_reduce_` | yes | yes |
| `multimem_all_gather_out` | yes | yes |

Multicast pointer non-null on all 8 ranks. No figure: every outcome is pass or fail.

### Interpretation

- **Plan 03 can compare all four implementations.**
- **Three NCCL versions are on the machine** (system 2.28.3; the one shipped with torch, 2.30.7 at run time although torch reports 2.29.7; in-tree 2.32.3). Plan 03 uses the one shipped with torch; plan 02 uses no NCCL.

## Session log

| UTC time, 2026-12-04 | GPUs | What ran | Deviations | Where |
|---|---|---|---|---|
| 03:06–03:11 | 0–7 | One failed launch (rendezvous timeout), one run | Rendezvous address set to 127.0.0.1 | `results/2026-12-04/e0_8gpu.json` |

## Files

| File | What it is |
|---|---|
| `symm_mem_check.py` | The check |
| `results/2026-12-04/e0_8gpu.json` | Output of the run |
