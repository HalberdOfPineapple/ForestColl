# Irregular systems (plan 07)

**Status (2026-12-04): not run.** Plan: [07_irregular_systems.md](07_irregular_systems.md). Series index: [PLANS.md](../PLANS.md).

## Question and answer

**Question:** on systems that are not uniform (a server with a GPU out of service, mixed GPU generations, unequal NICs), what does NCCL achieve, and how far is it from a synthesized schedule?

**Answer:** not answered. Both experiments of the plan need two or more servers, and this machine is one server. What exists is the model side, computed in [plan 01](../multimem_optimum/README.md#heterogeneous-systems-and-allgather-alone):

| System (model, idealized links) | ForestColl (GB/s) | ForestColl + Joint Planning (GB/s) | Multimem-aware optimum (GB/s) | Predicted gain over ForestColl + Joint Planning |
|---|---|---|---|---|
| 8 + 7 GPUs, 400 Gb/s NIC per GPU | 282.9 | 282.9 | 350.0 | 1.237 |
| 8 + 6 GPUs, 400 Gb/s NIC per GPU | 262.5 | 282.8 | 300.0 | 1.061 |
| 8 + 7 GPUs, 800 Gb/s NIC per GPU | 309.6 | 309.6 | 445.3 | 1.438 |

These are predictions against ForestColl, not against NCCL; what NCCL does on uneven servers is unknown.

## What is needed before running

| Need | State |
|---|---|
| Two H100 servers with RDMA NICs | Not available; rental decision in [research_plan_v3.md](../../notes/research_plan_v3.md) |
| An executor that runs a set of trees (multimem and plain stores inside a server, RDMA between servers) | Not started. Kernels for the in-server part exist in [`../common/mcmulti.cu`](../common/mcmulti.cu). Two findings constrain its design: a tree's reduce and broadcast steps should be done by the same threads in turn (separate roles need about 30 times the CTAs, [plan 02](../multicast_teams/README.md)), and plain NVLink stores should not be mixed into GPUs whose ports are saturated by multimem ([plan 06](../primitive_mixes/README.md)) |
| Measured NIC rate and a test of NIC traffic next to multimem | Needs the servers |

## Session log

No runs.
