# Plan 02: multicast teams on hardware

**Question:** which multicast teams can a schedule use on 8 × H100, what does each cost per port, and do schedules that the cost model predicts to be better actually run faster?

Written on 2026-12-04 while the experiments ran; dated notes mark where a result changed the design. Metric ids are in [00_common_setup.md](../00_common_setup.md). Harness: [`mcbench.cu`](mcbench.cu).

## E2.0 Calibration against NCCL

### Motivation

Every later comparison uses `mcbench`. It must match NCCL's multicast kernels before its numbers mean anything.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **CTAs per role: 4, 8, 16, 32** (512 threads/CTA); fused AllReduce also 2 and 1024 threads/CTA |
| Roles | AllGather (`multimem.st`), ReduceScatter (`multimem.ld_reduce`), both as separate kernels, fused two-shot |
| Fixed | 8 GPUs (fused also 4), 1 GiB, 20 passes (fused 200) |

### Procedure

1. Run each setting once; compare with NCCL's `AllGather_STMC` 373.6, `ReduceScatter_LDMC` 364.1 and the fused `AllReduce_RSxLDMC_AGxSTMC` 276.2 (8 GPUs) and 251.9 (4 GPUs) from `~/nccl/experiments`.
2. Check correct elements (H9) for every role.

### Privileged access

All 8 GPUs, free.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 | Within a few % of NCCL on a flat part of the CTA curve | Harness limit from a real effect |
| H9 | All correct | Broken kernel |

## E2.1 Self-excluding teams

### Motivation

On one domain, AllReduce with teams that exclude the issuer would need M/B instead of M(1 + 1/N)/B (12.5% at 8 GPUs). The CUDA documentation lets each device bind memory per offset range, so a team over all GPUs where GPU r leaves its own shard unbound might act as a self-excluding team.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Binding: full or self-excluding (GPU r binds every shard but its own)** |
| Also | API-only probe: can a GPU outside a team get access to the team's range? |
| Fixed | 8 GPUs, 256 MiB, minimum multicast granularity |

### Procedure

1. Correctness check of both roles with full binding, then with self-excluding binding (store first, then load-reduce alone).
2. Stop fault-inducing runs at the first sign of a disturbed fabric; check fabric state and rerun the full-binding check.
3. API probe ([`team_access_probe.cu`](team_access_probe.cu)): team of GPUs 1–7; map and set access from GPU 0.

### Privileged access

All 8 GPUs. A fault on a shared machine can disturb others; the user had allocated all GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H9, error codes | Correct or a fault | Self-exclusion usable or not |

## E2.2 Team size and concurrent teams

### Motivation

The model charges a team only its members' port bytes. Does that hold for teams smaller than the domain, and for several teams at once?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Team layout: one team of 8, 4 or 2; two disjoint teams of 4; four disjoint teams of 2; two teams of 4 sharing GPU 0** |
| Fixed | 1 GiB per team, 500 passes, 8 CTAs × 512 threads/CTA, one process per team started together |
| Repeats | 3, both roles |

### Procedure

1. Read data link counters (H2) before and after each case; per payload byte per GPU.
2. Compare each team's rate with its solo rate.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 per team | Disjoint teams at solo rate; teams sharing a GPU split it | Port-only cost from a shared switch limit |
| H2 | 1/g sent, 1 received (AllGather) | Cost model exact or not |

## E2.3 Multimem next to PCIe traffic

### Motivation

The model treats a GPU's NVLink and NIC ports as independent. NIC traffic crosses PCIe and HBM.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **PCIe load: off or on** (device→host and host→device copies on all 8 GPUs) |
| Fixed | Both roles, 8 GPUs, 1 GiB, 1600 passes, 8 CTAs × 512 threads/CTA |
| Pairs | 3 interleaved pairs per role |

### Procedure

1. Alone, then with the load started 1.5 s earlier; record the load's achieved rate (H8).

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 | Unchanged | Independent ports or a shared resource |
| H8 | Close to its solo rate | Real load or not |

## E2.4 Hybrid two-shot AllReduce predicted by the cost model

### Motivation

Added 2026-12-04 after [plan 01](../multimem_optimum/README.md) predicted, with measured costs, that the best single-box AllReduce sends 12–13% of the broadcast phase with plain stores, 1.2–2.4% faster than pure two-shot. This tests whether synthesis from measured costs finds real improvements.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Share f of the broadcast phase sent with plain stores: 0–0.3** |
| Also | GPU count 4, 6, 8; 8 and 16 CTAs × 512 threads/CTA; added after the first results, 32 and 64 CTAs |
| Fixed | 1 GiB, 300 passes, 3 repeats with the order of f rotated |

### Procedure

1. Correctness at f = 0, 0.12, 1.
2. Sweep; compare with the predicted curve.
3. Link data and raw counters (H2, H3) at f = 0, 0.12, 0.3; Nsight packet profile (H4) at f = 0 and 0.3.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 against f | Peak near f = 0.12 | Model right or wrong |
| H2, H3, H4, H5 | Data and packets as modelled | Which bytes the model misses |

## E2.5 Concurrent allgather and reduce-scatter: role layout

### Motivation

Added 2026-12-04. In port bytes an allgather and a reduce-scatter running together are the same problem as AllReduce (the FSDP pattern), but the first concurrent-roles runs were slower than the fused kernel.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Role layout: two kernels, one kernel with CTAs split between roles, fused two-shot; CTAs per role 2–64** |
| Fixed | 8 GPUs (also 4 and 6 at 8 CTAs per role), 1 GiB, 300 passes, 2 repeats |

### Procedure

1. Sweep; link counters and a packet profile for two kernels with 8 CTAs per role against fused.
2. Raw counters of the lightly used direction of single roles, to see what the raw counter counts.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 against CTAs per role | Close to fused if overlap is free | Layout cost from CTA count |
| H3, H5 | Same as fused | Hidden traffic or occupancy |

## E2.6 Which mix costs: plain stores with multicast stores alone

Added 2026-12-04 about 05:30 UTC, before running, after the hybrid two-shot (E2.4) lost more than modelled at every CTA count.

### Motivation

The hybrid mixes three operations: load-reduce, multicast store and plain stores to peers. Running the AllGather role alone with a share of plain stores removes the load-reduce. If the extra cost remains, the interaction is between plain stores and multicast stores; if it disappears, load-reduce is involved.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Unicast share f of the AllGather role: 0, 0.12, 0.3, 0.6, 1.0** |
| Fixed | 8 GPUs, 1 GiB, 300 passes, 8 and 32 CTAs × 512 threads/CTA, in-place AllGather (the issuer's own shard is already in place, so the unicast part writes only the 7 peers) |
| Repeats | 2, order of f rotated |

### Procedure

1. Correctness at f = 0.3 and 1.
2. Sweep; link data and raw counters at f = 0, 0.3, 1.
3. Prediction from the measured costs: egress = 1.15(1 − f)/n + 0.125(1 − f) + 1.14·f·(n − 1)/n, ingress = 1.15(1 − f) + 1.14·f·(n − 1)/n (plus small response terms), algBW = 420 ÷ max.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 against f | Model: slight rise up to f ≈ 0.5 then fall | Interaction of plain and multicast stores, or not |
| H3, H5 | Outside-packet bytes grow with f if the interaction is there | Same |

## E2.7 Plain stores and load-reduce in separate kernels

Added 2026-12-04 about 05:35 UTC, before running, after E2.6 showed that plain stores mixed with multicast stores alone behave as modelled.

### Motivation

The unmodelled cost needs plain stores and load-reduce traffic together. In the fused hybrid the same threads issue both. Running a ReduceScatter kernel next to an AllGather kernel that sends a share f with plain stores tests whether the cost needs same-thread interleaving or appears whenever the two kinds of traffic meet on the links.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Unicast share f: 0, 0.12, 0.3** |
| Arms | Two kernels (ReduceScatter role + AllGather role with plain stores), 64 CTAs per role; fused hybrid, 4 CTAs |
| Fixed | 8 GPUs, 1 GiB, 300 passes, 512 threads/CTA |
| Repeats | 2, order of f reversed in the second |

### Procedure

1. Sweep both arms; compare with the hybrid prediction (the same formula as E2.4).

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 against f, two kernels | Falls like the fused hybrid if the cost is on the links; follows the prediction if it needs same-thread interleaving | Where the interaction arises |

## E2.8 ReduceScatter role with a share of plain loads

Added 2026-12-04 about 05:37 UTC, before running, after E2.6 and E2.7 placed the unmodelled cost on plain stores meeting load-reduce traffic.

### Motivation

The mirror of E2.6: a ReduceScatter that computes a share f of its shard with plain loads from every peer (and a local add) instead of one `multimem.ld_reduce`. It avoids the issuer's own contribution crossing its link, so the model favours it as it favours the AllGather hybrid. It mixes plain loads, not plain stores, with load-reduce: is that safe?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Share f computed with plain loads: 0, 0.12, 0.3, 0.6, 1.0** |
| Fixed | 8 GPUs, 1 GiB, 300 passes, 8 and 32 CTAs × 512 threads/CTA |
| Repeats | 2, order of f reversed in the second |

### Procedure

1. Correctness at f = 0.3 and 1 (sum N(N+1)/2).
2. Sweep; prediction from the measured costs, with a plain load costing like a plain store in reverse (1.14 per byte at both ends).

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| H1 against f | Rises with f if plain loads mix safely with load-reduce | Which plain operation interacts with load-reduce |
