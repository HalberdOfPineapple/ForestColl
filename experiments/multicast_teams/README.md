# Multicast teams on hardware (plan 02)

**Status (2026-12-04): done.** GPUs 0–7. Plan: [02_multicast_teams.md](02_multicast_teams.md). Series index: [PLANS.md](../PLANS.md). Setup and metric ids: [00_common_setup.md](../00_common_setup.md).

## Question and answer

**Question:** which multicast teams can a schedule use on 8 × H100, what does each cost per port, and do schedules that the cost model predicts to be better actually run faster?

**Answer:** a GPU that issues a `multimem` operation must have memory bound at that address: leaving the issuer out of its team faults, and a GPU outside a team cannot get access. So the issuer always pays for its own piece. Within that rule, a team costs exactly its members' port bytes for teams of 2, 4 and 8, disjoint teams do not slow each other, and two teams sharing a GPU split its port. The extra 11–18% loss measured here for shared GPUs was partly an artifact of running the teams as two processes: in one process it is 4–7% ([plan 04](../concurrent_groups/README.md)). Moderate PCIe traffic does not disturb multimem. A hybrid AllReduce that the measured-cost model predicted 1.2–2.4% faster than NCCL's two-shot is at most 0.5% faster on hardware, at every CTA count tried: data and packet bytes are as modelled, and only raw link bytes outside every packet type grow. The same mix without load-reduce works as predicted: an AllGather that sends 60% of its data with plain stores reaches 397 GB/s against 396.8 predicted, 6% above NCCL's multicast AllGather but 4% below NCCL's Ring with 64 CTAs (about 414 GB/s), which is the model's own optimum for AllGather alone (all plain stores). Plain loads mixed with load-reduce also show no hidden cost (a ReduceScatter computing 60% with plain loads gains 3%), but plain loads alone reach only 344–354 GB/s against 421 predicted. So the unmodelled interaction needs plain stores and load-reduce traffic together; it appears on the links whenever they meet and is larger when they run in separate kernels (−19% at a 12% plain-store share) than when one thread interleaves them (−2%). Running allgather and reduce-scatter as two kernels or as split CTAs reaches the fused kernel's rate only with about 30 times the CTAs (64 per role against 4 fused).

## Words used in this report

| Word in this report | Meaning | Id in [00_common_setup.md](../00_common_setup.md) |
|---|---|---|
| Role | What a CTA does: AllGather role (load the local shard, `multimem.st` it) or ReduceScatter role (`multimem.ld_reduce` a shard, store the sum locally) | |
| Fused two-shot | One kernel: each thread load-reduces shard r of the input and stores the sum to every GPU's output | |
| Binding | Which memory each GPU attaches to which offset range of the multicast object | |
| algBW | Payload bytes per GPU per pass ÷ time per pass; for two roles at once, the payload of one role (AllReduce-equivalent) | H1 |
| Link data bytes, raw bytes per payload byte | `nvidia-smi nvlink -gt d` and `-gt r`, GPU 0 unless noted | H2, H3 |
| Packet bytes | Nsight Systems packet counters by type, median over 8 GPUs | H4 |
| Raw bytes outside every packet type | Raw bytes minus the sum of packet bytes, same direction | H5 |
| Correct elements | Element-by-element check after one pass | H9 |
| Unicast share f | Share of the broadcast phase's 512-byte warp chunks written with plain stores to each GPU instead of one `multimem.st` | |

## Calibration against NCCL

### Motivation

Every comparison in this report uses `mcbench`; it must match NCCL's multicast kernels.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **CTAs: 2–32**; 512 and 1024 threads/CTA for the fused kernel |
| GPUs | 0–7 (fused kernel also 0–3) |
| Payload, passes | 1 GiB; 20 passes (single roles), 200 (fused) |

### Method

1. 2026-12-04, about 03:20 (single roles) and 03:50 UTC (fused). One run per setting.
2. Correctness: 0 wrong elements for both roles and the fused kernel (sums equal 36 on 8 GPUs), also at f = 0.12 and 1.

### Results

![Single roles and fused two-shot against CTA count, with NCCL's rates](results/2026-12-04/figures/calibration.png)

| Arm | GPUs | 2 CTAs | 4 CTAs | 8 CTAs | 16 CTAs | 32 CTAs | NCCL |
|---|---|---|---|---|---|---|---|
| AllGather role (512 threads/CTA) | 8 | | 374.3 | 374.2 | 374.3 | 374.1 | `AllGather_STMC` 373.6 |
| ReduceScatter role (512 threads/CTA) | 8 | | 364.6 | 362.7 | 364.9 | 361.9 | `ReduceScatter_LDMC` 364.1 |
| Fused two-shot (512 threads/CTA) | 8 | 275.5 | 277.4 | 276.8 | 276.8 | 275.8 | `AllReduce_RSxLDMC_AGxSTMC` 276.2 |
| Fused two-shot (512 threads/CTA) | 4 | 200.6 | 251.1 | 252.2 | 252.1 | 251.8 | 251.9 |

### Interpretation

- **The harness matches NCCL within 0.5%** for every multicast kernel, and is flat from 4 CTAs × 512 threads/CTA.

## Self-excluding teams

### Motivation

Self-excluding teams would make AllReduce on one domain 12.5% faster at 8 GPUs ([plan 01](../multimem_optimum/README.md)). Binding is per device and per offset range, so a team where GPU r leaves its own shard unbound might behave as one.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Binding: full or self-excluding** |
| GPUs, payload | 0–7, 256 MiB, minimum multicast granularity (2 MiB) |
| API probe | [`team_access_probe.cu`](team_access_probe.cu): team = GPUs 1–7, GPU 0 outside; no kernels |

### Method

1. 2026-12-04, about 03:15–03:20 UTC. The first run used the recommended granularity (512 MiB), which inflated shards; all later runs use the minimum.
2. After the second fault the next run failed to bind; fault-inducing runs were stopped there.

### Results

| Run | Outcome |
|---|---|
| Full binding, both roles | 0 wrong elements; sums 36 |
| Self-excluding binding, store role first | `cudaErrorContained` after the store kernel |
| Self-excluding binding, load-reduce role alone | `cudaErrorContained` after the load-reduce kernel |
| Next run | `CUDA_ERROR_SYSTEM_NOT_READY` at `cuMulticastBindMem`, transient: fabric state "Completed / Success" afterwards, full binding passes again, no recovery action, no ECC errors |
| API probe | Adding GPU 0 to the full team: `CUDA_ERROR_UNKNOWN`. Mapping the range from GPU 0: success. Access for GPU 0: `CUDA_ERROR_ILLEGAL_STATE`; for member GPU 1: success |

No figure: every outcome is pass or fail.

### Interpretation

- **The issuer must have memory bound at the address it operates on**; both instructions fault otherwise.
- **A non-member cannot get access**, so issuing on behalf of a team one is not in is not possible either.
- **The model's H100 semantics follow**: the issuer pays ingress for its own multicast copy and egress for its own load-reduce contribution. Stack: CUDA 13.0, driver 595.71.05.

## Team size and concurrent teams

### Motivation

The model charges a team only its members' port bytes. Does that hold for smaller teams and for several teams at once?

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Team layout** (table below) |
| Per team | 1 GiB, 500 passes plus 2 warm-up, 8 CTAs × 512 threads/CTA; one process per team, started together (each runs about 1.5 s) |
| Repeats | 3, both roles |
| Script | [`run_teams.py`](run_teams.py), [`analyze_teams.py`](analyze_teams.py) |

### Method

1. 2026-12-04, about 03:24–03:33 UTC. 36 runs, all valid.
2. Data counters read before and after each case for the GPUs involved.

### Results

![algBW per team for each team layout](results/2026-12-04/figures/teams.png)

| Layout | AllGather algBW per team (GB/s) | ReduceScatter algBW per team (GB/s) | GPU 0 link data (sent, received) per payload byte, AllGather | Same, ReduceScatter |
|---|---|---|---|---|
| Team of 8 alone | 374.1 | 364.5 | (0.125, 1.000) | (1.000, 0.125) |
| Team of 4 alone | 373.9 | 356.0 | (0.250, 1.000) | (1.000, 0.250) |
| Team of 2 alone | 372.3 | 337.9 | (0.500, 1.000) | (1.000, 0.500) |
| Two disjoint teams of 4 | 373.9, 373.7 | 356.1, 356.3 | (0.250, 1.000) | (1.000, 0.250) |
| Four disjoint teams of 2 | 369.0–372.3 | 336.8–337.9 | (0.500, 1.000) | (1.000, 0.500) |
| Two teams of 4 sharing GPU 0 | 168.9, 165.4 | 149.9, 149.9 | (0.500, 2.000) | (2.000, 0.500) |

Medians of 3 repeats.

### Interpretation

- **Per-member byte counts are exact for every team size**, which is the cost model of plan 01.
- **Disjoint teams do not interfere**; the switch is not a shared bottleneck at these rates.
- **Multicast works at 2 GPUs** through the driver API, although NCCL turns it off there.
- **Load-reduce is slower in small teams** (338, 356, 365 GB/s for 2, 4, 8); multicast store is not.
- **A shared GPU's port splits between teams**, with an extra loss: the two teams together reach 334 GB/s against 374 (AllGather, −11%) and 300 against 365 (ReduceScatter, −18%).
- **Correction (2026-12-04, plan 04):** these teams ran as two processes, which take turns on the shared GPU, with 8 CTAs and 1.5 s runs. With both teams in one process, 32 CTAs and a 6 s window, the loss is 4% (AllGather) and 7% (ReduceScatter); as two processes 5.5% and 12%. See [plan 04](../concurrent_groups/README.md).

## Multimem next to PCIe traffic

### Motivation

The model treats NVLink and NIC ports as independent; NIC traffic crosses PCIe and HBM.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **PCIe load off or on** ([`pcie_load.cu`](pcie_load.cu): 64 MiB device→host and host→device copies at the same time on every GPU, pinned host memory) |
| Multimem | Both roles, 8 GPUs, 1 GiB, 1600 passes, 8 CTAs × 512 threads/CTA |
| Pairs | 3 interleaved pairs per role ([`run_pcie_interference.sh`](run_pcie_interference.sh)) |

### Method

2026-12-04, about 03:36 UTC. The load starts 1.5 s before the multimem run and runs 9 s; the multimem run takes about 5 s.

### Results

![Multimem algBW alone and with PCIe load](results/2026-12-04/figures/pcie.png)

| Role | Alone (GB/s), 3 pairs | With PCIe load (GB/s), 3 pairs | PCIe load per GPU per direction |
|---|---|---|---|
| AllGather | 374.4, 374.2, 374.3 | 374.3, 374.4, 374.2 | 10.8–11.9 GB/s (11.8–13.7 alone) |
| ReduceScatter | 364.9, 364.8, 364.7 | 365.6, 365.5, 365.5 | 11.8–12.3 GB/s |

### Interpretation

- **No measurable effect on multimem.**
- **Limit:** the PCIe load is about a quarter of a 400 Gb/s NIC (PCIe Gen4 ×16, pairs of GPUs share a switch), so interference at full NIC rate is not ruled out.

## Hybrid two-shot AllReduce predicted by the cost model

### Motivation

With measured costs, plan 01 predicts that the best single-box AllReduce sends 12–13% of the broadcast phase with plain stores: it avoids the issuer's own multicast copy and balances the receive direction (1.35 wire bytes per data byte in NCCL's kernel) against the send direction (1.26). Predicted gain over pure two-shot: 2.4% at 4 GPUs, 1.6% at 6, 1.2% at 8. NCCL does not use this schedule, so it tests whether synthesis from measured costs finds real improvements.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Unicast share f: 0, 0.04, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.30** |
| GPUs | 4 (0–3), 6 (0–5), 8 (0–7) |
| CTAs | 8 and 16 × 512 threads/CTA; added later at 8 GPUs: 32 and 64 × 512 for f = 0, 0.12, 0.3 |
| Payload, passes | 1 GiB, 300 passes, 5 warm-up |
| Repeats | 3, order of f rotated per repeat ([`run_hybrid.py`](run_hybrid.py)) |
| Prediction | Egress = 1.15 + 0.062/n + (1.15/n + 0.125)(1 − f) + 1.14·f·(n − 1)/n; ingress = 0.239 + 1.15/n + 1.15(1 − f) + 1.14·f·(n − 1)/n; algBW = 420 ÷ max |

### Method

1. 2026-12-04, about 03:52–04:09 UTC (sweep, 180 runs, all valid; largest range over repeats in a cell 1.0 GB/s), 04:10–04:11 (link counters, [`run_hybrid_links.py`](run_hybrid_links.py), 1500 passes, 3 interleaved repeats), 04:12–04:24 (packet profiles, [`hybrid_packets.py`](hybrid_packets.py)), 05:06 (32 and 64 CTAs).
2. The first packet analysis used the per-interval helper of `~/nccl` and was too slow for thousands of kernels; it was replaced by one SQL sum per GPU between its first kernel start and last kernel end.

### Results

![Measured and predicted hybrid AllReduce algBW against the unicast share](results/2026-12-04/figures/hybrid.png)

Median algBW (GB/s), 8 CTAs × 512 threads/CTA (16 CTAs within 1–3 GB/s):

| GPUs | f = 0 measured (predicted) | Best measured f | f = 0.12 measured (predicted) | f = 0.3 measured (predicted) |
|---|---|---|---|---|
| 4 | 252.2 (250.5) | 0.04: 253.4 (+0.47%) | 248.7 (255.9) | 227.5 (245.5) |
| 6 | 268.1 (265.7) | 0: 268.1 | 262.6 (269.8) | 229.5 (251.9) |
| 8 | 276.9 (274.0) | 0.04: 277.4 (+0.16%) | 271.6 (277.3) | 233.0 (255.3) |

More CTAs, 8 GPUs, 2 repeats: f = 0, 0.12, 0.3 give 275.8, 272.1, 235.0 GB/s at 32 CTAs and 273.8, 268.3, 235.4 at 64 CTAs.

Bytes per payload byte, 8 GPUs (link counters on GPU 0, identical over 3 repeats to 0.001; packet counters median of 8 GPUs):

| f | algBW (GB/s) | Data sent | Data received | Raw sent | Raw received | Received, all packet types | Received raw bytes outside every packet type |
|---|---|---|---|---|---|---|---|
| 0 | 277.0 | 1.125 | 1.125 | 1.517 | 1.532 | 1.522 | 0.010 |
| 0.12 | 271.8 | 1.215 | 1.110 | 1.553 | 1.560 | not profiled | |
| 0.3 | 233.2 | 1.350 | 1.087 | 1.762 | 1.778 | 1.476 | 0.302 |

### Interpretation

- **Pure two-shot is predicted within 1%** at 4, 6 and 8 GPUs: each primitive alone is modelled correctly.
- **The predicted gain does not appear** at any CTA count; the measured best share is 0–0.04 with at most +0.5%, and the loss beyond is about twice as steep as predicted.
- **Data bytes are exactly as modelled at every f** (for example 1.125 + 0.75·f sent), and so are the packet bytes. What grows is raw bytes outside every packet type on the receive side: 0.01 to 0.30 per payload byte. Throughput follows the raw receive bytes against about 420 GB/s (420 ÷ 1.778 = 236 GB/s against 233.2 measured).
- **Cause or symptom is open.** The raw counter also counts large non-packet traffic on lightly used directions (next section), so these bytes may fill link time while the link waits on something else. Either way, a model in data or packet bytes cannot predict the cost of mixing plain stores into multimem traffic; it needs a term measured on the mix itself.

## Concurrent allgather and reduce-scatter: role layout

### Motivation

In port bytes, an allgather and a reduce-scatter running together are AllReduce with equal shares (the FSDP pattern), but the first concurrent runs of the two roles were slower than the fused kernel.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Role layout: two kernels (one per role, separate streams), one kernel with CTAs split between roles, fused two-shot; CTAs per role 2–64** |
| Buffers | Two kernels and split kernel: each role on its own buffer and multicast object; fused: input and output buffers |
| Fixed | 8 GPUs (also 4 and 6 at 8 CTAs per role), 1 GiB (4 GPUs also 2 GiB), 300 passes, 512 threads/CTA, 2 repeats |
| Script | `mcbench --op ar`, `--op split`, `--op far`; [`run_roles_links.py`](run_roles_links.py); [`hybrid_packets.py`](hybrid_packets.py) with `ar` |

### Method

1. 2026-12-04, about 04:52–05:06 UTC (packet profile 04:56). Values in `results/2026-12-04/roles.jsonl`.
2. Link counters (1500 passes) and a packet profile for two kernels at 8 CTAs per role against fused at 4 CTAs.
3. Raw counters of single roles to see what the raw counter counts on a lightly used direction.

### Results

![Concurrent allgather and reduce-scatter against CTAs per role, with the fused kernel](results/2026-12-04/figures/roles.png)

AllReduce-equivalent algBW (GB/s), 8 GPUs, 1 GiB, 2 repeats:

| CTAs per role | Two kernels | One kernel, split CTAs |
|---|---|---|
| 2 | 200.8, 200.6 | |
| 4 | 217.9, 217.9 | 244.8, 244.4 |
| 8 | 235.5, 237.6 | 243.6, 242.6 |
| 16 | 227.4, 227.0 | 243.3, 243.6 |
| 32 | 238.9, 240.4 | 265.2, 265.4 |
| 48 | | 268.4, 268.6 |
| 64 | 275.5, 275.5 | 273.9, 273.9 |
| Fused, 4 CTAs | 277.3–277.5 (6 runs) | |

At 8 CTAs per role on 4 and 6 GPUs, two kernels and split CTAs are 15–16% below fused (4 GPUs: 210.5–213.9 against 251.0; 6 GPUs: 225.1–228.3 against 268.0). At 4 GPUs with 2 GiB and 32 CTAs per role, split CTAs reach 239.2 against 250.3–252.7 fused.

Bytes per payload byte, 8 GPUs:

| Arm | algBW | Data (sent, received) | Raw (sent, received) | Packet types, received | Packet types, sent |
|---|---|---|---|---|---|
| Two kernels, 8 CTAs per role | 233.7, 233.2 | 1.125, 1.125 | 1.715, 1.763 | 1.500 | 1.412 |
| Fused, 4 CTAs | 277.5, 277.5 | 1.125, 1.125 | 1.515, 1.531 | 1.522 | 1.421 |
| AllGather role alone | 374.3 | 0.125, 1.000 | 0.885, 1.133 | | |
| ReduceScatter role alone | 364.9 | 1.000, 0.125 | 1.159, 1.043 | | |

### Interpretation

- **Separating the roles costs CTAs, not rate.** With 64 CTAs per role (128 CTAs in all) both layouts come within 0.7–1.3% of the fused kernel's 4 CTAs. With 8 CTAs per role they are 12–16% slower at 4, 6 and 8 GPUs. This agrees with the earlier `~/nccl` harness, which ran 32 CTAs per role.
- **At 8 CTAs per role the data and packet bytes are the same as fused**; only raw bytes outside every packet type grow (0.29 sent, 0.23 received). Since separate roles recover with more CTAs, these bytes most likely fill link time while too few requests are in flight, not traffic that displaces data.
- **The raw counter is not a pure traffic count.** A lightly used direction shows 331–381 GB/s raw with 46–47 GB/s of data.
- **For synthesis:** overlapping two phases in a schedule is cheap in SMs only when one thread does both in turn (fused); as separate roles it needs about 30 times the CTAs.

## Which mix costs: plain stores with multicast stores alone

### Motivation

The hybrid AllReduce mixes load-reduce, multicast store and plain stores. Running the AllGather role alone with a share of plain stores removes the load-reduce: if the extra cost remains, it comes from plain stores with multicast stores.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Unicast share f of the AllGather role: 0, 0.12, 0.3, 0.6, 1.0** |
| Kernel | `mcbench --op agh`: in-place AllGather; a share of the 512-byte warp chunks (same hash as the hybrid) is written with plain stores to the 7 peers instead of one `multimem.st` |
| Fixed | 8 GPUs, 1 GiB, 300 passes, 8 and 32 CTAs × 512 threads/CTA |
| Repeats | 2, order of f reversed in the second ([`run_ag_hybrid.py`](run_ag_hybrid.py)) |
| Prediction | Egress = 1.15(1 − f)/n + 0.125(1 − f) + 1.14·f·(n − 1)/n; ingress = 1.15(1 − f) + 1.14·f·(n − 1)/n; algBW = 420 ÷ max |

### Method

1. 2026-12-04, about 05:31–05:34 UTC. Correctness: 0 wrong elements at f = 0, 0.3 and 1; the fused kernel unchanged after the rebuild (277.4 GB/s).
2. Link counters (1500 passes, 8 CTAs) at f = 0, 0.3 and 1.

### Results

![AllGather role with a share of plain stores, measured and predicted](results/2026-12-04/figures/ag_hybrid.png)

| f | Measured, 8 CTAs (2 repeats) | Measured, 32 CTAs (2 repeats) | Predicted | Link data (sent, received), GPU 0 | Link raw (sent, received) |
|---|---|---|---|---|---|
| 0 | 374.4, 374.4 | 374.2, 374.2 | 365.2 | 0.125, 1.000 | 0.885, 1.133 |
| 0.12 | 379.3, 379.5 | 379.2, 379.2 | 371.1 | | |
| 0.3 | 383.9, 384.6 | 387.2, 387.0 | 380.3 | 0.350, 0.962 | 0.961, 1.100 |
| 0.6 | 383.3, 382.9 | 396.6, 397.0 | 396.8 | | |
| 1.0 | 299.5, 299.4 | 353.2, 352.9 | 421.1 | 0.875, 0.875 | 1.279, 1.338 |

### Interpretation

- **Plain stores mixed with multicast stores behave as modelled.** The AllGather gets faster with f as predicted, up to 397 GB/s at f = 0.6 with 32 CTAs (prediction 396.8), 6% above NCCL's `AllGather_STMC` (373.6).
- **This is not faster than NCCL's best AllGather.** NCCL's Ring with 64 CTAs reaches about 414 GB/s at 2 GiB on 8 GPUs (362.3 GB/s busiest direction ÷ 0.875, `~/nccl/experiments` symmetric-multicast report). The model agrees: its optimum for AllGather alone is f = 1 (all plain stores, 421 GB/s), as ForestColl's argument says multicast cannot raise AllGather throughput. Intermediate f trades rate for CTAs (397 GB/s at 32 CTAs against Ring's 64).
- **Raw receive bytes fall with f** (1.133 to 1.100 at f = 0.3), unlike in the hybrid AllReduce, where they rose.
- **This harness's pure plain stores (f = 1) fall short of the prediction and of NCCL's Ring** (353 GB/s at 32 CTAs, 299 at 8), consistent with plain load/store needing many CTAs in `~/nccl/experiments`.
- **So the cost the model misses in the hybrid AllReduce needs load-reduce traffic and plain stores together.** Which part of that combination (read requests and plain writes on the same receive direction, or ordering between them) is not identified.

## Plain stores and load-reduce in separate kernels

### Motivation

The unmodelled cost needs plain stores and load-reduce traffic together. In the fused hybrid the same threads issue both. Running a ReduceScatter kernel next to an AllGather kernel that sends a share f with plain stores tests whether the cost needs same-thread interleaving or appears whenever the two kinds of traffic meet on the links.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Unicast share f: 0, 0.12, 0.3** |
| Arms | Two kernels on separate streams (`--op arh`: ReduceScatter role + AllGather role with plain stores), 64 CTAs per role; fused hybrid (`--op far`), 4 CTAs |
| Fixed | 8 GPUs, 1 GiB, 300 passes, 512 threads/CTA |
| Repeats | 2, order of f reversed in the second |
| Prediction | As for the fused hybrid (the plain-store part writes only the peers in both arms) |

### Method

2026-12-04, about 05:36–05:37 UTC. 12 runs, all valid. Values in `results/2026-12-04/arh.jsonl`.

### Results

![Plain stores with load-reduce traffic as separate kernels or fused, against the prediction](results/2026-12-04/figures/arh.png)

| f | Two kernels, 64 CTAs per role (2 repeats) | Fused, 4 CTAs (2 repeats) | Predicted |
|---|---|---|---|
| 0 | 275.0, 274.8 | 277.3, 277.3 | 274.0 |
| 0.12 | 222.0, 222.1 | 272.3, 272.4 | 277.3 |
| 0.3 | 199.9, 200.0 | 244.9, 244.8 | 255.3 |

### Interpretation

- **The cost arises on the links, not from same-thread interleaving.** With separate kernels it is much larger: a 12% plain-store share costs 19%, where the model predicts a 1% gain.
- **Per-thread interleaving softens it** (fused: −2% at f = 0.12).
- **The fused hybrid at f = 0.3 depends on the CTA count**: 244.9 GB/s at 4 CTAs against 233.0 at 8 and 235.0 at 32 (earlier sections).
- **For the synthesis model:** plain stores and load-reduce traffic on the same GPUs at the same time should be treated as a constraint to avoid, not as a small correction; plain stores with multicast stores alone are safe (previous section).

## ReduceScatter role with a share of plain loads

### Motivation

The mirror of the AllGather test: a ReduceScatter that computes a share f of its shard from plain loads of every GPU's input (the issuer's own from local memory) instead of one `multimem.ld_reduce`. It mixes plain loads, not plain stores, with load-reduce traffic.

### Setup

| Setting | Value |
|---|---|
| **Controlled independent variable** | **Share f computed with plain loads: 0, 0.12, 0.3, 0.6, 1.0** |
| Kernel | `mcbench --op rsh`: for a share of the 512-byte warp chunks (same hash), sum 8 plain 16-byte loads (one per GPU) instead of one `multimem.ld_reduce` |
| Fixed | 8 GPUs, 1 GiB, 300 passes, 512 threads/CTA |
| CTAs | 8 and 32 (all f); 64 and 128 (f = 0, 0.6, 1), added after the first results |
| Repeats | 2, order of f reversed in the second |
| Prediction | Egress = 1.15(1 − f) + 0.062(1 − f)/n + 1.14·f·(n − 1)/n; ingress = (1.15/n + 0.239)(1 − f) + 1.14·f·(n − 1)/n; algBW = 420 ÷ max |

### Method

2026-12-04, about 05:38–05:42 UTC. Correctness: sums equal 36 at f = 0, 0.3 and 1. Values in `results/2026-12-04/rs_hybrid.jsonl`.

### Results

![ReduceScatter role with a share of plain loads, measured and predicted](results/2026-12-04/figures/rs_hybrid.png)

| f | 8 CTAs | 32 CTAs | 64 CTAs | 128 CTAs | Predicted |
|---|---|---|---|---|---|
| 0 | 364.8, 364.6 | 364.4, 363.5 | 361.2, 361.6 | 359.7, 359.8 | 362.8 |
| 0.12 | 363.3, 363.3 | 367.4, 367.4 | | | 368.9 |
| 0.3 | 301.4, 301.3 | 370.4, 370.5 | | | 378.5 |
| 0.6 | 180.5, 180.3 | 376.2, 376.0 | 375.0, 373.9 | 375.9, 376.1 | 395.6 |
| 1.0 | 116.0, 115.9 | 353.8, 353.8 | 344.0, 343.7 | 343.5, 343.5 | 421.1 |

NCCL references (8 GPUs): `ReduceScatter_LDMC` 364.1 GB/s; Ring with 64 CTAs at 2 GiB about 415 GB/s (362.9 ÷ 0.875).

### Interpretation

- **Plain loads mix with load-reduce without a hidden cost.** With 32 or more CTAs the ReduceScatter gets faster with f, by 3% at f = 0.6 (376 GB/s), in the predicted direction.
- **The model overrates plain loads themselves.** Pure plain loads stay at 344–354 GB/s at every CTA count, against 421 predicted and NCCL's Ring at about 415. This harness issues the 8 loads of a chunk one after another and waits for them, so its loads have less in flight than NCCL's Ring; a measured plain-load cost is needed before the model can rank load-based schedules.
- **With few CTAs plain loads collapse** (116 GB/s at 8 CTAs, f = 1): each load waits for its data.

## Session log

| UTC time, 2026-12-04 (about) | GPUs | What ran | Deviations | Where |
|---|---|---|---|---|
| 03:14–03:20 | 0–7 | Correctness, self-excluding binding, API probe | Recommended granularity replaced by minimum; fault-inducing runs stopped after a transient bind error | (outcomes in this report) |
| 03:20 | 0–7 | Single-role calibration | | `calibration.jsonl` |
| 03:24–03:29 | 0–7 | Team layouts | Runs were about 1.5 s per process, shorter than the intended 6 s | `teams.jsonl` |
| 03:36 | 0–7 | PCIe interference pairs | | `pcie_interference.jsonl` |
| 03:50 | 0–3, 0–7 | Fused-kernel calibration | | `calibration.jsonl` (written at 05:07 from the printed values) |
| 03:52–04:08 | 0–3, 0–5, 0–7 | Hybrid sweep | | `hybrid.jsonl` |
| 04:10–04:24 | 0–7 | Hybrid link counters and packet profiles | Packet analysis rewritten as SQL sums | `hybrid_links.jsonl`; profiles in `/ephemeral/root/nsys/` |
| 04:52–05:06 | 0–7, 0–3, 0–5 | Role layouts, link counters, packet profile; hybrid at 32 and 64 CTAs | | `roles.jsonl`, `roles_cta32.log`, `hybrid_cta_check.log` |
| 05:31–05:34 | 0–7 | AllGather with plain stores, link counters | | `ag_hybrid.jsonl` |
| 05:36–05:37 | 0–7 | Plain stores and load-reduce in separate kernels | | `arh.jsonl` |
| 05:38–05:42 | 0–7 | ReduceScatter with plain loads | 64 and 128 CTAs added after the first sweep | `rs_hybrid.jsonl` |

No other process was on GPUs 0–7 at the start of any session.

## Files

| File | What it is |
|---|---|
| `mcbench.cu` | Harness (build: `nvcc -O3 -std=c++17 -arch=sm_90a -o bin/mcbench mcbench.cu -lcuda`) |
| `team_access_probe.cu` | API-only access probe |
| `run_teams.py`, `analyze_teams.py` | Team layouts |
| `pcie_load.cu`, `run_pcie_interference.sh` | PCIe load and interleaved pairs |
| `run_hybrid.py`, `run_hybrid_links.py`, `hybrid_packets.py` | Hybrid sweep, link counters, packet profiles |
| `run_roles_links.py` | Link counters for role layouts and single roles |
| `run_ag_hybrid.py` | AllGather with plain stores |
| (inline scripts logged in `results/2026-12-04/arh.log`, `rs_hybrid.log`) | Separate-kernel hybrid and ReduceScatter with plain loads |
| `make_figures.py` | All figures |
| `results/2026-12-04/` | Results (`calibration.jsonl` and `roles.jsonl` record values printed by single runs) and figures |
