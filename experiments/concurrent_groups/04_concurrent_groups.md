# Plan 04: several communication groups sharing one NVLink domain (direction A)

**Question:** when several groups of GPUs inside one NVLink domain run collectives at the same time, how much do they lose against running alone, and can a jointly planned schedule do better than each group using its own template?

Written on 2026-12-04 about 22:55 UTC, before the runs. Research plan: [research_plan_v3.md](../../notes/research_plan_v3.md), direction A. Metric ids: [00_common_setup.md](../00_common_setup.md). Harness for multimem roles: [`../common/mcmulti.cu`](../common/mcmulti.cu) (one process, several teams at once).

Layouts on this 8-GPU server: tensor-parallel (TP) groups {0,1,2,3} and {4,5,6,7}; data-parallel (DP) groups {0,4}, {1,5}, {2,6}, {3,7}. Every GPU is in one TP group and one DP group.

## E4.0 Is the earlier "shared GPU" loss real?

### Motivation

Plan 02 found that two teams of 4 sharing GPU 0 lose 11–18% beyond an even split of GPU 0's port. Those teams were two processes. Two processes on one GPU take turns (time slicing) unless MPS is on, so the loss may come from process switching, not from the links.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **One process or two processes** for the two teams {0,1,2,3} and {0,4,5,6} |
| Fixed | AllGather role and ReduceScatter role, 1 GiB, 32 CTAs × 512 threads/CTA per team, 6 s window after 2 s warm-up |
| Repeats | 2 |

### Procedure

1. `mcmulti` with both teams in one process; then two `mcmulti` processes started together; each team alone as reference.

### Privileged access

GPUs 0–6.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 per team | Close to half the solo rate in one process if the earlier loss was time slicing | Link effect from process switching |

## E4.1 NCCL: groups alone and at the same time

### Motivation

What a user gets today: each group calls NCCL on its own communicator.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Which groups run: TP only, DP only, TP and DP at the same time** |
| Collectives | TP AllReduce with DP AllReduce; TP AllGather with DP ReduceScatter |
| Sizes | 16 MiB, 256 MiB, 1 GiB per GPU (float32) |
| NCCL | Loaded with torch (2.30.7), default algorithm and CTA choice; algorithm read from the NCCL log |
| Calls | 5 warm-up, 20 timed, `async_op=True` for both groups then wait for both |
| Repeats | 2 launches |

### Procedure

1. One process per GPU (`torchrun`), `dist.new_group` per group.
2. Time per call alone for TP and for DP; time per pair of calls together.
3. Compare together with the sum of the two alone times (running one after the other) and with the port-model prediction.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Time together ÷ (TP alone + DP alone) | About 1 if the groups share ports without extra loss; above 1 if they collide | Collision loss |

## E4.2 Multimem and plain-store roles on overlapping teams

### Motivation

The cost model for overlapping teams: do rates follow the ports' shares when every GPU is in two teams, for each pair of primitives?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Role pair (TP role with DP role)**: multicast AllGather, load-reduce ReduceScatter, fused two-shot AllReduce on TP teams; the same or plain-store transfers on DP teams |
| Fixed | One process, 1 GiB per team member, 32 CTAs × 512 threads/CTA per role, 6 s window after 2 s warm-up |
| Repeats | 2 |

### Procedure

1. Each role alone on its teams, then the pair together.
2. Prediction: with each role's per-GPU (egress, ingress) bytes per payload byte from plan 02, both roles running the same payload reach rate = 420 GB/s ÷ max(sum of egress, sum of ingress) under measured costs.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Measured rate ÷ predicted | 1 if overlapping teams cost only ports | Extra overlap cost per primitive pair |

## E4.3 Joint plan against independent templates (model)

### Motivation

Given the per-role port costs, which choice of primitives per group finishes a set of concurrent collectives first, and how much better is it than each group choosing its own best?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Set of concurrent collectives** on the TP4 × DP2 layout: AllReduce + AllReduce, AllGather + ReduceScatter, AllGather + AllGather, AllReduce + AllGather, equal sizes and 4:1 sizes |
| Options per collective | Multimem schedule or unicast schedule, any mix |
| Costs | Ideal and measured |

### Procedure

1. Small linear program ([`joint_plan.py`](joint_plan.py)): variables are the share of each collective done by each option and the finish time T; for every GPU direction, the summed load ≤ capacity × T; minimize T.
2. Independent templates: each collective takes the option that is fastest alone; both then share the ports.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Independent time ÷ joint time (M2) | Above 1 where the groups' best-alone choices load the same direction | Where joint planning matters |

## E4.4 Run the joint plan

### Motivation

Check on hardware the case of E4.3 with the largest predicted gain.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Plan: independent choice or joint choice** for that case |
| Fixed | `mcmulti`, 1 GiB, 32 CTAs × 512 threads/CTA per role, 2 repeats |

### Procedure

1. Run both plans; compare finish rates with the prediction.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 of each collective under each plan | Joint plan faster by the predicted factor | Model right or wrong for overlapping teams |
