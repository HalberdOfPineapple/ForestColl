# Which mixes of primitives cost more than their parts (plan 06, direction C)

**Status (2026-12-04): done** (pair matrix, placement tests for plain stores and plain loads, rule check). GPUs 0–7. Plan: [06_primitive_mixes.md](06_primitive_mixes.md). Series index: [PLANS.md](../PLANS.md). Setup and metric ids: [00_common_setup.md](../00_common_setup.md). All results in this report are **measured on this 8-GPU H100 server**, except the "modelled wire load" columns, which are computed from measured rates and the per-primitive costs.

## Question and answer

**Question:** when two kinds of NVLink traffic run on the same GPUs at the same time, is the rate what the per-primitive port costs predict, and if not, which combination costs and where?

**Answer:** the total is as predicted, the split is not, and there is one effect no port model contains.

- **The port's capacity holds for every pair.** For all 10 pairs of roles, the wire bytes that the two roles put on the busiest port add up to 0.88–1.02 of the 420 GB/s ceiling, and the raw link counters read 408–423 GB/s. No pair loses capacity.
- **The split is not even: multimem wins.** Two roles of the same kind share evenly (two multicast stores 180.5 each, two plain stores 174.5 each, multicast store with load-reduce 273 and 270). But a multimem role next to a plain role keeps 297–325 GB/s while the plain stores or loads get 47–65 GB/s. Doubling the CTAs does not change this.
- **Plain stores are throttled across directions.** Plain stores from outside GPUs *into* a team that runs load-reduce get 35 GB/s (from 349 alone), although the team's ingress is about half empty; load-reduce is not slowed. Plain stores *out of* a team that runs multicast stores get 89 GB/s, although the team's egress is mostly idle. Plain stores among GPUs outside the team are unaffected (345 GB/s). So a plain transfer is throttled when the opposite direction of one of its two GPUs is saturated by multimem traffic.
- **One placement goes the other way.** Plain loads that GPUs outside the team pull out of a multicast-store team get 304 GB/s, and the multicast store falls from 372 to 188. In the other 9 placements where plain stores or loads touch a 4-GPU multimem team, the plain role gets 35–96 GB/s of its 344–372.
- **For a synthesizer:** multimem roles on the same team can be mixed with each other at their port costs. A port shared by multimem and plain traffic is not divided in proportion to demand, so plain NVLink transfers should not be planned through GPUs whose port is saturated by multimem in either direction. A single cap of this kind does not reproduce plan 02's hybrid AllReduce sweep, so the fused case needs its own measurement.

## Words used in this report

| Word in this report | Meaning | Id in [00_common_setup.md](../00_common_setup.md) |
|---|---|---|
| Role | One kind of traffic run by one kernel per GPU: multicast store (the AllGather role: `multimem.st` of the GPU's shard), load-reduce (the ReduceScatter role: `multimem.ld_reduce` of the GPU's shard), plain stores (ordinary stores of a whole buffer into one peer's memory), plain loads (ordinary loads of a whole buffer from one peer's memory) | |
| Rate | Payload bytes of the role per GPU per second, from the passes that end inside the measurement window | H1 |
| Team | The GPUs of one multicast object | |
| Modelled wire load | Sum over roles of (measured rate × wire bytes per payload byte of that role on that port); costs: multicast store 1.15/g at the issuer's egress, 1.15 at each member's ingress, 0.125 at each member's egress; load-reduce 1.15 at each member's egress, 0.239 at each member's ingress, 1.15/g at the issuer's ingress; plain store or load 1.14 at both ends (g = team size) | |
| Ceiling | 420 GB/s raw per NVLink direction, measured in `~/nccl/experiments` | |
| Raw, data link rate | `nvidia-smi nvlink -gt r` and `-gt d` differences of GPU 0 over the run ÷ 8 s (warm-up plus window) | H3, H2 |

## Harness

[`../common/mcmulti.cu`](../common/mcmulti.cu), written for this plan and plan 04. One process holds all roles. Each role has its own host thread, its own stream on every member GPU and its own buffers. A pass is one kernel per member GPU; the thread waits for all members, then starts the next pass. All roles run for 8 s; a role's rate counts the passes ending in the last 6 s, so roles of different speed stay concurrent during the whole measurement. Kernels are those of plan 02 (16-byte vectors, 8 in flight per thread). Alone, the roles reach 372 (multicast store), 360 (load-reduce), 343 (plain stores) and 335 GB/s (plain loads) at 32 CTAs, within 1% of plan 02's harness for the multimem roles.

[`../common/run_cases.py`](../common/run_cases.py) runs named cases and reads the link counters before and after; [`../common/analyze_cases.py`](../common/analyze_cases.py) takes medians over repeats and computes the modelled wire load of every GPU port.

## Pair matrix as separate kernels

### Motivation

Plan 02 found one mix far below the model (plain stores with load-reduce) and two as modelled, each with different kernel code. A uniform matrix on one harness shows which pairs interact and how.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured |
| **Controlled independent variable** | **Pair of roles**: all 10 pairs of {multicast store, load-reduce, plain stores, plain loads}, including a role with itself, plus each role alone |
| GPUs | 0–7; multimem roles on one team of 8; plain stores and loads go to or come from the next GPU (0→1, …, 7→0); the second copy of a plain role uses the previous GPU |
| Payload | 1 GiB per role and GPU per pass |
| CTAs | 32 × 512 threads/CTA per role; repeated with 64 |
| Window | 2 s warm-up, 6 s measured |
| Repeats | 2, case order reversed in the second |
| Script | [`run_pairs.py`](run_pairs.py) `pairs 32` and `pairs 64` |

### Method

1. 2026-12-04, 22:57–23:04 UTC (32 CTAs) and 23:11–23:18 (64 CTAs): 56 runs, all valid.
2. For each case: start one `mcmulti` process with both roles; read data and raw link counters before and after.
3. Rates: median of the 2 repeats. The repeats differ by at most 2% except for two multicast stores at 32 CTAs (174.2 and 186.8 GB/s each).
4. Modelled wire load: for every GPU and direction, add rate × cost over the roles; report the busiest port and its load ÷ 420.
5. During the first repeat at 32 CTAs, a 0.7 s timing check of the harness ran on the same GPUs by mistake. It most likely hit the case of two multicast stores, the only one whose repeats disagree (174.2 against 186.8 GB/s; 186.5 at 64 CTAs); its table value is the median, 180.5.

### Results

![Rates of each role per pair, and modelled wire load of the busiest port, 32 CTAs](results/2026-12-04/figures/pairs_c32.png)

![Same at 64 CTAs per role](results/2026-12-04/figures/pairs_c64.png)

| Roles | Rates at 32 CTAs per role (GB/s) | Rates at 64 CTAs per role (GB/s) | Busiest port (model) | Modelled wire load ÷ 420 GB/s (32 / 64 CTAs) | Raw link rate out / in, GPU 0 (GB/s, 32 CTAs) | Data link rate out / in (GB/s, 32 CTAs) |
|---|---|---|---|---|---|---|
| multicast store alone | 371.8 | 372.1 | GPU 0 in | 1.02 / 1.02 | 330 / 421 | 46 / 372 |
| load-reduce alone | 359.7 | 361.5 | GPU 0 out | 0.99 / 1.00 | 417 / 376 | 360 / 45 |
| plain stores alone | 343.3 | 358.9 | GPU 0 out | 0.93 / 0.97 | 409 / 412 | 343 / 343 |
| plain loads alone | 334.6 | 330.9 | GPU 1 out | 0.91 / 0.90 | 419 / 419 | 335 / 335 |
| multicast store + multicast store | 180.5, 180.5 | 186.5, 186.5 | GPU 0 in | 0.99 / 1.02 | 333 / 422 | 52 / 370 |
| multicast store + load-reduce | 272.8, 270.4 | 273.7, 273.7 | GPU 0 in | 0.99 / 1.00 | 414 / 422 | 305 / 307 |
| multicast store + plain stores | 305.4, 65.1 | 324.7, 46.5 | GPU 0 in | 1.01 / 1.01 | 355 / 422 | 104 / 371 |
| multicast store + plain loads | 307.3, 48.3 | 304.9, 50.9 | GPU 0 in | 0.97 / 0.97 | 341 / 418 | 87 / 356 |
| load-reduce + load-reduce | 181.7, 181.7 | 181.1, 181.1 | GPU 0 out | 1.00 / 1.00 | 421 / 379 | 363 / 45 |
| load-reduce + plain stores | 297.0, 51.8 | 298.4, 49.8 | GPU 0 out | 0.96 / 0.96 | 414 / 380 | 349 / 89 |
| load-reduce + plain loads | 310.6, 49.3 | 311.0, 48.3 | GPU 0 out | 0.99 / 0.99 | 423 / 392 | 360 / 88 |
| plain stores + plain stores | 174.5, 174.5 | 180.4, 180.4 | GPU 0 out | 0.95 / 0.98 | 417 / 418 | 349 / 349 |
| plain stores + plain loads | 163.1, 163.1 | 170.6, 170.6 | GPU 0 out | 0.89 / 0.93 | 408 / 411 | 326 / 326 |
| plain loads + plain loads | 161.5, 161.4 | 162.0, 162.0 | GPU 1 out | 0.88 / 0.88 | 417 / 416 | 323 / 323 |

### Interpretation

- **No pair loses port capacity.** The busiest port's modelled load is 0.88–1.02 of the ceiling in every pair, and the raw counter of that direction reads 408–423 GB/s. The lower values (0.88–0.93) are the pairs with plain loads, whose own wire cost is higher than the 1.14 assumed: alone, plain loads show 419 GB/s raw for 335 GB/s of data (1.25).
- **Like with like shares evenly; multimem with multimem shares evenly.** Multicast store with load-reduce gives 273 and 270 GB/s, each direction full (raw 414 and 422 GB/s).
- **Multimem against plain is uneven.** The multimem role keeps 81–87% of its solo rate, and the plain role gets 14–19% of its own. More CTAs for both do not help the plain role (46.5–50.9 GB/s at 64 CTAs).
- **This is what plan 02's hybrid kernels ran into**: a schedule that needs plain stores to keep pace with multimem traffic on the same GPUs cannot get the share the port model assumes.

## Where the plain stores are throttled

### Motivation

Is the plain traffic losing a contest for the same direction, or is there an effect across directions? Placing plain stores into or out of a multimem team separates the two.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured |
| **Controlled independent variable** | **Placement of plain stores relative to a multimem team on GPUs {0,1,2,3}**: from GPUs 4–7 into the team (4→0, 5→1, 6→2, 7→3); from the team to GPUs 4–7; among GPUs 4–7 (control); among the team (0→1→2→3→0) |
| Multimem role on the team | Load-reduce, or multicast store |
| Fixed | 1 GiB per role and GPU, 32 CTAs × 512 threads/CTA per role, 2 s + 6 s, 2 repeats |
| Script | [`run_pairs.py`](run_pairs.py) `placement 32` |

### Method

1. 2026-12-04, 23:04–23:11 UTC; 28 runs, all valid.
2. Each plain placement alone, each multimem team alone, then every combination.
3. For reading the table: a load-reduce team fills its members' *egress* (read replies) and leaves their ingress about half empty (read requests and a quarter of the sums: 0.53 wire bytes per payload byte). A multicast-store team fills its members' *ingress* and leaves their egress mostly idle (0.41 wire bytes per payload byte).

### Results

![Plain stores placed relative to a multimem team](results/2026-12-04/figures/placement.png)

| Multimem role on team {0,1,2,3} | Plain stores | Multimem rate (GB/s), alone → together | Plain-store rate (GB/s), alone → together | Ports the plain stores use, and their other traffic |
|---|---|---|---|---|
| load-reduce | from GPUs 4–7 into the team | 353 → 350 | 349 → 35 | Team ingress (holds only read requests and 1/4 of the sums); team egress is full of read replies |
| load-reduce | from the team to GPUs 4–7 | 353 → 277 | 348 → 76 | Team egress, shared with read replies |
| load-reduce | among GPUs 4–7 (control) | 353 → 352 | 345 → 345 | None of the team's ports |
| load-reduce | among the team's GPUs | 353 → 252 | 344 → 82 | Team egress (shared with read replies) and team ingress |
| multicast store | from GPUs 4–7 into the team | 372 → 290 | 349 → 85 | Team ingress, shared with multicast writes |
| multicast store | from the team to GPUs 4–7 | 372 → 335 | 348 → 89 | Team egress (holds only 1/4 of the stores and write responses); team ingress is full of multicast writes |
| multicast store | among GPUs 4–7 (control) | 372 → 372 | 345 → 345 | None of the team's ports |
| multicast store | among the team's GPUs | 372 → 282 | 344 → 89 | Team ingress (shared with multicast writes) and team egress |

### Interpretation

- **Same direction: the port is shared, multimem first.** Plain stores leaving a load-reduce team (egress against read replies) get 76 GB/s and take 75 GB/s from load-reduce; plain stores entering a multicast-store team (ingress against multicast writes) get 85 and take 82.
- **Opposite direction: plain stores are throttled although their own direction has room.** Into a load-reduce team: 35 GB/s, with load-reduce untouched (350). Out of a multicast-store team: 89 GB/s, with the multicast store down to 335. In both cases the direction the plain stores use carries far less than 420 GB/s.
- **The control rules out the harness**: with plain stores among GPUs 4–7, both roles keep their solo rates.
- **A possible reading**, not verified: a plain store needs some traffic in the opposite direction on its path (responses, flow-control credits), and multimem traffic that saturates that direction starves it. The counters available here cannot confirm this.

## Placement of plain loads

### Motivation

A plain load's data flows from the partner to the loading GPU and its requests flow the other way, the mirror of a plain store. If the throttling above depends on direction, loads should show it mirrored.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured |
| **Controlled independent variable** | **Who loads from whom, relative to a multimem team on GPUs {0,1,2,3}**: GPUs 4–7 load from the team's GPUs (4←0, 5←1, 6←2, 7←3); the team's GPUs load from GPUs 4–7 |
| Multimem role on the team | Load-reduce, or multicast store |
| Fixed | 1 GiB per role and GPU, 32 CTAs × 512 threads/CTA per role, 2 s + 6 s, 2 repeats |
| Script | [`run_pairs.py`](run_pairs.py) `placement_loads 32` |

### Method

1. 2026-12-04, 23:54–23:57 UTC; 12 runs, all valid; the two repeats differ by at most 1.4%.
2. A first run at 23:42–23:45 overlapped a GEMM timing check of plan 05 on the same GPUs (my scheduling mistake). It is kept as `placement_loads_overlapped.jsonl` and not used; its rates differ from the clean run by less than 0.5 GB/s.
3. Each placement alone, then with each multimem role.

### Results

![Plain loads placed relative to a multimem team](results/2026-12-04/figures/placement_loads.png)

| Multimem role on team {0,1,2,3} | Plain loads | Where the loads' data flows | Multimem: alone → together (GB/s) | Plain loads: alone → together (GB/s) | Modelled wire load of the busiest port ÷ 420 |
|---|---|---|---|---|---|
| Load-reduce | GPUs 4–7 load from the team | Out of the team (the direction load-reduce fills) | 353 → 265 | 372 → 96 | 1.00 |
| Load-reduce | Team loads from GPUs 4–7 | Into the team (requests go out of the team) | 353 → 339 | 372 → 96 | 0.94 |
| Multicast store | GPUs 4–7 load from the team | Out of the team (multicast stores fill the other direction) | 372 → 188 | 372 → 304 | 1.01 |
| Multicast store | Team loads from GPUs 4–7 | Into the team (the direction multicast stores fill) | 372 → 294 | 372 → 71 | 1.00 |

Multimem alone values are from the plain-store placement runs above.

### Interpretation

- **Three placements repeat the picture of plain stores**: the plain loads get 71–96 GB/s of their 372, whether their data shares the direction the multimem role fills or only their requests do.
- **The fourth is the reverse**: loads pulling data out of a multicast-store team take 304 GB/s and push the multicast store down to 188. The team's egress is then full (modelled load 1.01); a multicast store needs that direction for its own outgoing copy and its write responses (0.41 wire bytes per payload byte), and loses it to the load replies.
- **So "multimem wins" is not a law.** What holds in all 10 placements that touch the team is weaker: when two kinds of traffic meet on a saturated port, the split is far from proportional, and the loser can be traffic that needs only a small share of that port.

## Rule check against plan 02's hybrid AllReduce

### Motivation

Can one rule from the sections above ("plain traffic next to saturating multimem gets about 47–65 GB/s") reproduce the hybrid two-shot sweep of plan 02, which the port model missed?

### Setup

| Setting | Value |
|---|---|
| Kind of result | Computed from measured data |
| **Controlled independent variable** | **Cap on plain-store data per GPU: 47 or 65 GB/s** (the range measured on the team of 8) |
| Data | [plan 02's hybrid sweep](../multicast_teams/README.md), 8 GPUs, 8 CTAs × 512 threads/CTA, share f of the broadcast written with plain stores to the 7 peers |
| Script | [`refit_hybrid.py`](refit_hybrid.py) |

### Method

At AllReduce rate R each GPU sends f × 7/8 × R of plain data, so R(f) = min(port model, cap ÷ (f × 7/8)).

### Results

| f | Measured (GB/s) | Port model | With cap 47 GB/s | With cap 65 GB/s |
|---|---|---|---|---|
| 0 | 276.9 | 274.0 | 274.0 | 274.0 |
| 0.12 | 271.6 | 277.3 | 277.3 | 277.3 |
| 0.16 | 263.1 | 272.2 | 272.2 | 272.2 |
| 0.20 | 254.2 | 267.1 | 267.1 | 267.1 |
| 0.25 | 243.5 | 261.1 | 214.9 | 261.1 |
| 0.30 | 233.0 | 255.3 | 179.0 | 247.6 |

No figure: the table is the whole result.

### Interpretation

- **A single cap does not reproduce the sweep.** The measured rate falls gradually from f = 0.10, where neither cap binds; at f = 0.30 the lower cap is far too strict (179 against 233) and the higher one too loose.
- **In the fused kernel the plain stores get more than as a separate kernel** (at f = 0.30, 233 GB/s means 61 GB/s of plain data per GPU), probably because the same threads issue both kinds in turn.
- **So the usable result is a rule, not a formula**: keep plain NVLink transfers off GPUs whose port is saturated by multimem; if a schedule must mix them, measure that mix.
- **What a cost model for mixes would need**: per port, which kind of traffic gets served first when the port is full, and a term for the opposite direction of each transfer. This report gives the cases but not that model.

## Session log

| UTC time, 2026-12-04 | GPUs | What ran | Deviations | Where |
|---|---|---|---|---|
| 22:57–23:04 | 0–7 | Pair matrix, 32 CTAs, 2 repeats | A 0.7 s harness timing check overlapped one run of the first repeat (most likely two multicast stores) | `results/2026-12-04/pairs.jsonl` |
| 23:04–23:11 | 0–7 | Placement cases, 2 repeats | | `placement.jsonl` |
| 23:11–23:18 | 0–7 | Pair matrix, 64 CTAs, 2 repeats | | `pairs.jsonl` |
| 23:19 | none | Rule check | | `refit_hybrid.jsonl` |
| 23:42–23:45 | 0–7 | Plain-load placement, first run | Overlapped a GEMM timing check of plan 05; not used | `placement_loads_overlapped.jsonl` |
| 23:54–23:57 | 0–7 | Plain-load placement, 2 repeats | | `placement_loads.jsonl` |

No other process was on the GPUs at the start.

## Files

| File | What it is |
|---|---|
| `../common/mcmulti.cu`, `../common/run_cases.py`, `../common/analyze_cases.py`, `../common/case_figure.py` | Harness, runner, analysis, figure (shared with plan 04) |
| `run_pairs.py` | Case lists of the pair matrix and the placement test |
| `refit_hybrid.py` | Rule check |
| `make_figures.py`, `make_report_tables.py` | Figures, summaries and the tables of this report |
| `results/2026-12-04/` | Raw records (`pairs.jsonl`, `placement.jsonl`, `placement_loads.jsonl`), summaries, figures |
