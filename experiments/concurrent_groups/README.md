# Several communication groups sharing one NVLink domain (plan 04, direction A)

**Status (2026-12-04): done.** GPUs 0–7. Plan: [04_concurrent_groups.md](04_concurrent_groups.md). Series index: [PLANS.md](../PLANS.md). Setup and metric ids: [00_common_setup.md](../00_common_setup.md). Results are **measured on this 8-GPU H100 server** unless a section says "model".

## Question and answer

**Question:** when several groups of GPUs inside one NVLink domain run collectives at the same time, how much do they lose against running alone, and can a jointly planned schedule do better than each group using its own template?

**Answer:** on this server, no gain was found, and the multimem-based joint plan is slower than plain rings.

- **NCCL today (measured).** With tensor-parallel (TP) groups of 4 and data-parallel (DP) groups of 2, NCCL uses Ring for every group. For 256 MiB and 1 GiB, running the TP and DP collectives at the same time takes 0.92–1.05 of running them one after the other: the groups share the ports without a collision loss and without a gain. At 16 MiB, running them together takes only 0.33–0.42 of the sum, because small calls are not limited by the links.
- **Model.** A joint choice of primitives is predicted to help only when an allgather in one group overlaps a reduce-scatter in another and both groups are large: 1.05 for groups of 4 and 4, 1.32 for 8 and 8, 1.47 for 16 and 16 (measured costs). For TP 4 with DP 2, and for two AllReduces at any size, the predicted gain is 1.00.
- **Overlapping multimem teams cost more than their ports (measured).** When every GPU is in two different teams, the busiest port carries only 0.79–0.92 of what the cost model allows. The predicted-best joint plan for two layouts of 4-GPU teams (multicast AllGather on one, load-reduce ReduceScatter on the other) runs both collectives at 199–200 GB/s, where the model says 250. Ring-style plain stores on the same two layouts reach the equivalent of 233 GB/s. So the joint plan is 15% slower than independent rings here, not 2% faster.
- **Correction of plan 02.** Two teams sharing one GPU lose 4% (multicast store) and 7% (load-reduce) in one process; the 11–18% reported earlier came partly from running the teams as two processes.
- **Decision rule of the research plan:** direction A was to be pursued if concurrent groups lose 10% or more that a joint plan can remove. On this server they do not. The remaining case for A is large groups (8 and more), where the model predicts 1.3–1.5 but the overlap cost measured here (up to 21% of the port) would take much of it.

## Words used in this report

| Word in this report | Meaning | Id in [00_common_setup.md](../00_common_setup.md) |
|---|---|---|
| TP groups, DP groups | Tensor-parallel groups {0,1,2,3} and {4,5,6,7}; data-parallel groups {0,4}, {1,5}, {2,6}, {3,7}. Every GPU is in one of each | |
| B teams | A second layout of 4-GPU teams, {0,1,4,5} and {2,3,6,7}, so that every GPU is in one TP team and one B team | |
| Role | Multicast store (AllGather role), load-reduce (ReduceScatter role), fused two-shot AllReduce, or plain stores to one peer, as in [plan 06](../primitive_mixes/README.md) | |
| Ring step | Plain stores of 3/4 GiB to the next GPU of a 4-GPU team's ring: the port bytes of a Ring AllGather or ReduceScatter of 1 GiB | |
| Rate | Payload bytes of the role per GPU per second | H1 |
| Modelled wire load | Sum over roles of rate × wire bytes per payload byte on a port (costs in [plan 06](../primitive_mixes/README.md)); ceiling 420 GB/s | |
| Independent, joint plan | Independent: every collective uses the option that is fastest when it runs alone. Joint: the options are chosen together to finish all collectives first | M2 |

## Two teams sharing one GPU: one process or two

### Motivation

[Plan 02](../multicast_teams/README.md) measured an extra loss of 11–18% for two teams sharing GPU 0, with the teams as two processes. Two processes on one GPU take turns unless MPS is on, so the loss may not come from the links.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured |
| **Controlled independent variable** | **One process or two** for teams {0,1,2,3} and {0,4,5,6} |
| Roles | Multicast store; load-reduce |
| Fixed | 1 GiB per team, 32 CTAs × 512 threads/CTA per team, 2 s warm-up + 6 s window |
| Repeats | 2, order reversed |
| Script | [`run_shared_gpu.py`](run_shared_gpu.py); harness [`../common/mcmulti.cu`](../common/mcmulti.cu) |

### Method

1. 2026-12-04, 22:53–22:57 UTC; 16 runs, all valid.
2. Each team alone, both teams in one `mcmulti` process (two host threads, separate streams), and two `mcmulti` processes started together.

### Results

![Two teams sharing GPU 0, one process or two](results/2026-12-04/figures/shared_gpu.png)

Rates in GB/s, medians of 2 repeats:

| Role | Team {0,1,2,3} alone | Team {0,4,5,6} alone | Both in one process | Sum ÷ solo | Both as two processes | Sum ÷ solo |
|---|---|---|---|---|---|---|
| Multicast store | 372.1 | 372.1 | 179.2, 179.2 | 0.963 | 177.3, 175.1 | 0.947 |
| Load-reduce | 352.7 | 352.5 | 159.0, 167.9 | 0.927 | 155.8, 155.8 | 0.883 |

### Interpretation

- **In one process the two teams reach 96% (multicast store) and 93% (load-reduce) of one team's solo rate together**; as two processes 95% and 88%.
- **Part of plan 02's 11–18% was the measurement**: two processes, 8 CTAs and 1.5 s runs.
- **A loss of 4–7% remains** with only one shared GPU.

## NCCL: groups alone and at the same time

### Motivation

What a user gets today: each group calls NCCL on its own communicator, at the same time.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured |
| **Controlled independent variable** | **Which groups run: TP only, DP only, both at the same time** |
| Collectives | TP AllReduce with DP AllReduce; TP AllGather (output of the stated size) with DP ReduceScatter (input of the stated size) |
| Sizes | 16 MiB, 256 MiB, 1 GiB per GPU, float32 |
| NCCL | 2.30.7 (loaded with torch 2.13.0), default settings |
| Calls | 5 warm-up, 20 timed; both groups' calls issued with `async_op=True`, then both waited for; wall time, maximum over ranks |
| Repeats | 2 launches |
| Script | [`nccl_groups.py`](nccl_groups.py) with `torchrun --nproc-per-node 8` |

### Method

1. 2026-12-04, 23:29–23:30 UTC; both launches complete.
2. NCCL's log (`NCCL_DEBUG_SUBSYS=TUNING`) shows the algorithm: Ring, Simple protocol, 24 channels for every collective and size of 4 MiB and more, in TP and DP groups alike.
3. Reference for "one after the other": the sum of the two alone times.

### Results

![NCCL: TP and DP collectives alone and at the same time](results/2026-12-04/figures/nccl_groups.png)

| Size per GPU | Collectives | TP alone (ms; GB/s) | DP alone (ms; GB/s) | Both at the same time (ms) | Together ÷ (TP + DP alone) | Together ÷ slower one alone |
|---|---|---|---|---|---|---|
| 16 MiB | TP AllReduce, DP AllReduce | 0.388; 43 | 0.133; 126 | 0.170 | 0.33 | 0.44 |
| 16 MiB | TP AllGather, DP ReduceScatter | 0.184; 91 | 0.074; 227 | 0.107 | 0.42 | 0.58 |
| 256 MiB | TP AllReduce, DP AllReduce | 1.185; 227 | 0.898; 299 | 2.113 | 1.01 | 1.78 |
| 256 MiB | TP AllGather, DP ReduceScatter | 0.664; 404 | 0.572; 469 | 1.143 | 0.92 | 1.72 |
| 1024 MiB | TP AllReduce, DP AllReduce | 4.540; 237 | 3.289; 327 | 8.215 | 1.05 | 1.81 |
| 1024 MiB | TP AllGather, DP ReduceScatter | 2.479; 433 | 2.016; 533 | 4.287 | 0.95 | 1.73 |

### Interpretation

- **Large messages: no collision loss, no gain.** Together takes 0.92–1.05 of the sum of the alone times. Both groups use the same ports, and the ports are the limit.
- **Small messages overlap well** (0.33–0.42 of the sum at 16 MiB): there the time is launch and synchronization, not link bytes.
- **NCCL does not use multimem for groups of 4 here**: Ring AllReduce on a TP group runs at 237 GB/s at 1 GiB, below the two-shot kernel's 252 GB/s on 4 GPUs (plan 02).

## Roles on overlapping teams

### Motivation

Do rates follow the port model when every GPU is in two teams, for each pair of roles?

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured; "modelled wire load" computed from the measured rates |
| **Controlled independent variable** | **Pair of roles on two overlapping layouts** (table below) |
| Layouts | TP teams with DP teams; TP teams with B teams |
| Fixed | One process; 1 GiB per role and GPU (ring steps 3/4 GiB); 32 CTAs × 512 threads/CTA per role, fused AllReduce 8 CTAs; 2 s + 6 s; 2 repeats |
| Script | [`run_groups.py`](run_groups.py) |

### Method

1. 2026-12-04, 23:19–23:29 UTC; 44 runs, all valid.
2. Each role alone on its teams, then each pair.
3. The modelled wire load of the busiest port is computed as in [plan 06](../primitive_mixes/README.md).

### Results

![Roles on overlapping teams](results/2026-12-04/figures/groups.png)

| First role | Second role | First: alone → together (GB/s) | Second: alone → together (GB/s) | Busiest port (model) | Modelled wire load ÷ 420 GB/s | Raw link rate out / in on that GPU (GB/s) |
|---|---|---|---|---|---|---|
| multicast store, TP teams of 4 | plain stores between DP pairs | 372 → 267 | 342 → 67 | GPU 0 in | 0.91 | 348 / 395 |
| load-reduce, TP teams of 4 | plain stores between DP pairs | 354 → 222 | 342 → 62 | GPU 0 out | 0.78 | 355 / 340 |
| fused two-shot AllReduce, TP teams of 4 (8 CTAs) | plain stores between DP pairs | 251 → 97 | 342 → 194 | GPU 4 in | 0.91 | 402 / 407 |
| fused two-shot AllReduce, TP teams of 4 (8 CTAs) | fused two-shot AllReduce, DP teams of 2 (8 CTAs) | 251 → 143 | 214 → 75 | GPU 2 in | 0.92 | 406 / 412 |
| multicast store, TP teams of 4 | load-reduce, DP teams of 2 | 372 → 247 | 337 → 124 | GPU 2 in | 0.92 | 369 / 408 |
| multicast store, TP teams of 4 | multicast store, DP teams of 2 | 372 → 205 | 371 → 124 | GPU 6 in | 0.90 | 340 / 399 |
| load-reduce, TP teams of 4 | multicast store, DP teams of 2 | 354 → 203 | 371 → 135 | GPU 2 out | 0.79 | 367 / 369 |
| multicast store, TP teams of 4 | load-reduce, B teams of 4 | 372 → 200 | 352 → 199 | GPU 2 in | 0.80 | 370 / 390 |
| ring step in TP teams (plain stores, 3/4 GiB) | ring step in B teams (plain stores, 3/4 GiB) | 343 → 175 | 342 → 175 | GPU 0 out | 0.95 | 419 / 421 |
| multicast store, TP teams of 4 | multicast store, B teams of 4 | 372 → 158 | 372 → 158 | GPU 4 in | 0.86 | 313 / 391 |
| load-reduce, TP teams of 4 | load-reduce, B teams of 4 | 354 → 166 | 352 → 166 | GPU 4 out | 0.92 | 406 / 381 |

### Interpretation

- **Overlapping multimem teams do not fill their ports.** With every GPU in two different teams, the busiest port's modelled load is 0.79–0.92 of the ceiling; for roles on the *same* team it is 0.99–1.02 ([plan 06](../primitive_mixes/README.md)). It is lowest for a multicast store on one layout with a load-reduce on the other (0.79–0.80).
- **Multimem next to plain stores shows the same starvation as in plan 06**: plain stores between DP pairs get 62–67 GB/s next to a multicast store or load-reduce on TP teams.
- **The fused two-shot kernel at 8 CTAs loses to plain stores at 32 CTAs** (97 against 194 GB/s). So which traffic wins depends on the kernels (how many requests they keep in flight), not only on the primitive.

## Joint plan against independent templates (model)

### Motivation

Given per-role port costs, which choice of primitives per group finishes a set of concurrent collectives first, and how much better is it than each group's own best choice?

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed (model)** |
| **Controlled independent variable** | **Set of concurrent collectives**; in a second sweep, **the two group sizes** (2, 4, 8, 16) |
| Options per collective | Its multimem schedule (two-shot, multicast AllGather, load-reduce ReduceScatter) or its unicast schedule (ring-optimal), in any mix |
| Costs | Ideal (data bytes, 478 GB/s) and measured (wire bytes, 420 GB/s) |
| Script | [`joint_plan.py`](joint_plan.py) |

### Method

1. Every GPU is in one group of each kind, so one GPU's egress and ingress are the only constraints.
2. Each option costs (egress, ingress) bytes per payload byte on every member, for example multicast AllGather in a group of g: (1/g, 1); unicast AllGather: ((g − 1)/g, (g − 1)/g).
3. Independent: each collective takes the option with the smaller larger-direction cost when alone; the finish time is the larger summed direction ÷ capacity.
4. Joint: a linear program chooses the share of each option per collective to minimize the common finish time.

### Results

![Predicted speedup of the joint plan for an allgather overlapping a reduce-scatter, by group sizes](results/2026-12-04/figures/joint_plan_sizes.png)

TP groups of 4 with DP groups of 2, equal sizes:

| Costs | Concurrent collectives (TP groups of 4, DP groups of 2) | Sizes | Each group's best-alone choice | Joint plan's shares | Independent ÷ joint |
|---|---|---|---|---|---|
| ideal | TP allreduce + DP allreduce | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allreduce2 unicast 1.00 | 1.000 |
| ideal | TP allgather + DP reducescatter | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, reducescatter2 unicast 1.00 | 1.000 |
| ideal | TP reducescatter + DP allgather | 1 : 1 | unicast, unicast | reducescatter4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| ideal | TP allgather + DP allgather | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| ideal | TP allreduce + DP allgather | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allgather2 unicast 1.00 | 1.000 |
| ideal | TP allgather + TP reducescatter (one group, FSDP) | 1 : 1 | unicast, unicast | allgather4 multimem 1.00, reducescatter4 multimem 1.00 | 1.200 |
| ideal | TP allgather + DP allreduce | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allreduce2 unicast 1.00 | 1.000 |
| measured | TP allreduce + DP allreduce | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allreduce2 unicast 1.00 | 1.000 |
| measured | TP allgather + DP reducescatter | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, reducescatter2 unicast 1.00 | 1.000 |
| measured | TP reducescatter + DP allgather | 1 : 1 | unicast, unicast | reducescatter4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| measured | TP allgather + DP allgather | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| measured | TP allreduce + DP allgather | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allgather2 unicast 1.00 | 1.000 |
| measured | TP allgather + TP reducescatter (one group, FSDP) | 1 : 1 | unicast, unicast | allgather4 multimem 0.87, allgather4 unicast 0.13, reducescatter4 multimem 1.00 | 1.045 |
| measured | TP allgather + DP allreduce | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allreduce2 unicast 1.00 | 1.000 |

Group-size sweep, allgather in one group with reduce-scatter in the other, measured costs: 1.045 (4 and 4), 1.186 (4 and 8), 1.317 (8 and 8), 1.473 (16 and 16); with a group of 2 on either side 1.000. Two AllReduces, or an AllReduce with an AllGather: 1.000 at every size.

### Interpretation

- **Joint planning only helps when the two collectives load opposite directions**: an allgather by multicast (ingress) with a reduce-scatter by load-reduce (egress). Alone, each would choose unicast.
- **It needs large groups**: with groups of 2 multimem never pays, and with 4 and 4 the predicted gain is 4.5%.
- **These predictions use the port model**, which the next section shows is optimistic for overlapping teams.

## Running the joint plan

### Motivation

Check on hardware the only case on 8 GPUs where the model predicts a gain between two different layouts: an AllGather on TP teams of 4 with a ReduceScatter on B teams of 4.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured, compared with the model |
| **Controlled independent variable** | **Plan: joint (multicast store on TP teams + load-reduce on B teams) or independent (ring step in TP teams + ring step in B teams)** |
| Fixed | As in the overlapping-teams section (same runs) |
| Model, measured costs | Joint: 420 ÷ max(1.15/4 + 0.125 + 1.15 + 0.062/4, 1.15 + 1.15/4 + 0.239) = 250.5 GB/s for both collectives. Independent: 420 ÷ (2 × 0.75 × 1.14) = 245.6 GB/s. Predicted gain 1.02 |

### Method

A ring step moves 3/4 GiB per pass, which is the traffic of one Ring AllGather or ReduceScatter of 1 GiB; its collective-equivalent rate is its measured rate ÷ 0.75.

### Results

Same figure as the overlapping-teams section.

| Plan | AllGather (GB/s) | ReduceScatter (GB/s) | Model (GB/s) | Measured ÷ model |
|---|---|---|---|---|
| Joint: multicast store on TP teams + load-reduce on B teams | 199.8 | 198.5 | 250.5 | 0.80 |
| Independent: ring steps (174.9 GB/s of 3/4 GiB each) | 233.2 | 233.2 | 245.6 | 0.95 |

### Interpretation

- **The joint plan is 15% slower than the independent rings**, where the model predicted 2% faster.
- **The cause is the overlap cost of multimem teams**, which the port model does not contain; plain stores on two overlapping rings share the ports almost as modelled (0.95).
- **For the research plan**: a joint planner needs the overlap cost as an input, and with it the multimem options lose most of their predicted advantage on this hardware.

## Session log

| UTC time, 2026-12-04 | GPUs | What ran | Deviations | Where |
|---|---|---|---|---|
| 22:53–22:57 | 0–6 | Shared GPU, one or two processes | | `results/2026-12-04/shared_gpu.jsonl` |
| 22:58 | none | Joint-plan model | | `joint_plan.jsonl`, `joint_plan_sizes.jsonl` |
| 23:19–23:29 | 0–7 | Overlapping teams, 44 runs | | `groups.jsonl` |
| 23:29–23:30 | 0–7 | NCCL groups, 2 launches | | `nccl_groups.jsonl`, `nccl_groups_r*.log` |

No other process was on the GPUs at the start.

## Files

| File | What it is |
|---|---|
| `run_shared_gpu.py`, `run_groups.py` | Case lists for `../common/run_cases.py` |
| `nccl_groups.py` | NCCL on TP and DP groups |
| `joint_plan.py` | Model |
| `make_figures.py` | Figures, summaries; the tables of this report are in `results/2026-12-04/report_tables.md` |
| `run_queue_a.sh` | Run order used on 2026-12-04 |
| `results/2026-12-04/` | Raw records, summaries, figures |
