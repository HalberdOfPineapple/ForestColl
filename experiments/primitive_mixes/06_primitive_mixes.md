# Plan 06: which mixes of primitives cost more than their parts (direction C)

**Question:** when two kinds of NVLink traffic run on the same GPUs at the same time, is the rate what the per-primitive port costs predict, and if not, which combination costs and where?

Written on 2026-12-04 about 22:55 UTC, before the runs. Research plan: [research_plan_v3.md](../../notes/research_plan_v3.md), direction C. Harness: [`../common/mcmulti.cu`](../common/mcmulti.cu).

Primitives (roles): multicast store (`ag`), load-reduce (`rs`), plain stores to one peer (`p2p`), plain loads from one peer (`p2pld`). Per payload byte of the role, measured costs from plan 02 and `~/nccl/experiments`: multicast store issuer egress 1.15/8, member ingress 1.15, member egress 0.125; load-reduce member egress 1.15, member ingress 0.239, issuer ingress 1.15/8; plain store or load 1.14 at both ends.

## E6.1 Pair matrix as separate kernels

### Motivation

Plan 02 found one pair (plain stores with load-reduce) far below the model and two pairs as modelled, with different harness code per pair. A uniform matrix on one harness shows which pairs interact.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Pair of roles** from {multicast store, load-reduce, plain store to the next GPU, plain load from the next GPU}: all 10 pairs including a role with itself |
| Fixed | Team of 8 (GPUs 0–7), one process, each role in its own kernel and stream on every GPU, 1 GiB per role, 6 s window after 2 s warm-up |
| CTAs | 32 × 512 threads/CTA per role; 64 for the pairs that fall short |
| Repeats | 2 |

### Procedure

1. Each role alone (rate, link data and raw bytes).
2. Each pair together: rate of each role; link data and raw counters.
3. Prediction: both roles move the same payload per pass; rate = 420 ÷ max over directions of (sum of the two roles' wire bytes per payload byte), capped by each role's solo rate.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Sum of the pair's rates ÷ predicted | 1 for pairs without interaction | Interacting pairs |
| H3 − H2 (raw minus data bytes) | Grows where the rate falls short | Whether hidden bytes mark the interaction |

## E6.2 Where the interaction arises

### Motivation

For plain stores with load-reduce: is it the plain writes arriving at GPUs that are being read (ingress carries read requests), or the plain writes leaving GPUs that send read replies (egress)?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Where the plain stores go relative to a load-reduce team {0,1,2,3}**: (a) from outsiders 4–7 into members 0–3; (b) from members 0–3 into outsiders 4–7; (c) between outsiders 4–7 only (control); (d) between members |
| Fixed | Load-reduce on team {0,1,2,3}, plain stores 1:1 pairs, 1 GiB, 32 CTAs × 512 threads/CTA, 2 repeats |
| Also | The same four placements against a multicast-store team (control: expected as modelled) |

### Procedure

1. Load-reduce alone, plain stores alone, then together for each placement.
2. Prediction from port costs as in E6.1.

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Measured ÷ predicted per placement | Below 1 only where the interaction is | Receive side from send side |

## E6.3 Rules for the cost model

### Motivation

Turn E6.1 and E6.2 into something a synthesizer can use.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | None: analysis of E6.1, E6.2 and plan 02's hybrid sweeps |

### Procedure

1. For each interacting pair, fit one extra cost per payload byte of the pair's overlap on the affected direction.
2. Re-predict plan 02's hybrid AllReduce sweep (fused and separate kernels) with the fitted term.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Re-predicted ÷ measured for the hybrid sweeps | Closer to 1 than the plain model | Whether one interaction term is enough |

## E6.4 Placement of plain loads

Added 2026-12-04 about 23:21 UTC, before running, after E6.2 found that plain stores are throttled across directions.

### Motivation

If the throttling comes from the direction opposite to the data, plain loads should show the mirror picture: a load's data flows from the partner to the loader, and its requests flow the other way.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Who loads from whom, relative to a multimem team {0,1,2,3}**: GPUs 4–7 load from the team; the team loads from GPUs 4–7 |
| Multimem role on the team | Load-reduce, or multicast store |
| Fixed | 1 GiB, 32 CTAs × 512 threads/CTA per role, 2 s + 6 s, 2 repeats |

### Procedure

1. Each placement alone, then with each multimem role (`run_pairs.py placement_loads`).

### Privileged access

All 8 GPUs.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Plain-load rate together ÷ alone | Low wherever one of the team's directions used by the load (data or requests) is saturated | Same-direction from opposite-direction throttling for loads |
