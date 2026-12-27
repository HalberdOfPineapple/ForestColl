# Plan 01: optimal schedules with multimem in the optimization

**Question:** once multicast and load-reduce are primitives of the synthesis, what is the optimal AllReduce, how far are ForestColl, ForestColl with pruning, and the hierarchical schedule from it, and how can it be constructed?

Written on 2026-12-04 while the experiments ran: each sub-experiment was designed after the previous one's result. Dated notes mark where a result changed the design.

All sub-experiments are computations; none needs a GPU. Metric ids are in [00_common_setup.md](../00_common_setup.md).

## E1.1 The model against closed forms and ForestColl

### Motivation

The hyperarc program extends ForestColl's Appendix G linear program. Before its numbers mean anything, it must reproduce known results.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Semantics: none (ForestColl's model), H100, self-excluding**, on one domain of n = 2, 3, 4, 8 GPUs |
| Also | AllGather and ReduceScatter on one domain; 2 H100 boxes (B = 478, b = 50) against ForestColl's `binary_search` |
| Costs | Ideal |

### Procedure

1. Solve each case; compare with 2(n − 1)/n, min(2(n − 1)/n, 1 + 1/n) and 1 (time per byte with B = 1).
2. Run ForestColl's `OptimalBranchingsAlgo.binary_search` on the 2-box topology; compare its AllGather time with the program's.
3. In every multi-domain case, compare AllReduce without multimem with 2 × AllGather.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M1 against the closed forms | Equal | Model error from a real result |

## E1.2 One domain with every team size

### Motivation

H100 allows teams smaller than the domain (plan 02). Could a mix of small teams and unicast beat two-shot on one domain?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **n = 4, 5, 6, 8**, with every team size from 1 to n − 1 allowed |
| Semantics, costs | H100, ideal |

### Procedure

1. Solve; compare with 1 + 1/n; read which hyperarcs the solution uses.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M1 | 1 + 1/n if two-shot is optimal | Two-shot optimal or not |

## E1.3 Several domains, idealized links

### Motivation

Inside one domain NCCL already uses multimem. The question is whether a synthesizer that models multimem finds more across domains, and against which baseline.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **NIC bandwidth b (12.5–200 GB/s) and domain count k (2, 4, 8)** for H100 boxes (n = 8, B = 478); **ρ from 0.25 to 8** for n = 4, 8, 16, 32 (B = 1) |
| Also | NVL72-sized domains (n = 72, B = 900, k = 2, b = 50, 100); rail-only and non-blocking fabrics |
| Semantics | None, H100, self-excluding |
| Costs | Ideal |

### Procedure

1. Solve each case for the three semantics ([`run_grid.py`](run_grid.py), [`run_regime.py`](run_regime.py)).
2. Compute the hierarchical schedule's time max((1 + 1/n)/B, 2(k − 1)/(k·n·b)).
3. Compute M2 against ForestColl's optimum and against the hierarchical schedule.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M2 over ForestColl | Above 1 where NVLink binds, 1 where scale-out binds | Regimes where multimem matters |
| M2 over hierarchical | 1 where one tier binds | Where hand design is optimal |

## E1.4 Several domains, measured costs

### Motivation

Idealized links ignore that multimem's control packets cost more than Ring's. A rental decision needs realistic predictions.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **k = 2, 4, 8 and NIC line rate 400 Gb/s, 800 Gb/s, 1.6 Tb/s per GPU** |
| Costs | Measured, NVLink 420 GB/s raw, NIC 92% of line rate |
| Check | One box: predicted rates of the best unicast schedule and two-shot at 2–8 GPUs against NCCL's measured rates |
| Added 2026-12-04 after plan 02's hybrid result | The same cases with NVLink unicast removed |

### Procedure

1. Solve ([`run_measured.py`](run_measured.py)).
2. Compare the single-box predictions with the measured rates in `~/nccl/experiments`.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M1, M2 | Smaller gains than idealized | Robustness of the gain to realistic costs |

## E1.5 ForestColl with pruning

### Motivation

ForestColl's answer to switches that compute is to prune finished trees. How much of the gain does that recover?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Phase arrangement (sequential or overlapped) and pruning semantics (ideal or H100)**, for ForestColl's trees on 1, 2 and 4 H100 boxes, b = 25–200 |
| Trees | One tree per root (`fixed_K=1`) and ForestColl's optimal count |

### Procedure

1. Build ForestColl's trees with the repository's code ([`forestcoll_prune.py`](forestcoll_prune.py)).
2. Prune at every NVLink switch: one transfer into the switch per tree; the switch forwards to the tree's children (ideal) or to the whole domain including the issuer (H100). In-trees mirror.
3. Time = maximum port load ÷ capacity, per phase (sequential) or with both phases' loads added (overlapped).

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Pruned time ÷ multimem-aware optimum | Between 1 and ForestColl's ratio | How much of the gain pruning recovers |

2026-12-17: rerun with 1 to 10 trees per root and measured costs ([`run_pruning.py`](run_pruning.py)), because the first run used only one tree per root and ForestColl's best number. Result: with the number chosen after pruning, one tree per root comes within 4% of the optimum on 2 H100 servers with 400 Gb/s NICs and equals it on 4.

## E1.6 Greedy construction

### Motivation

The program gives capacities, not trees. Does ForestColl's tree packing, generalized to hyperarcs, build the schedule?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **System: 1, 2, 4 H100 boxes, 2 domains of 16; b = 50–200** |
| Construction | Integer capacities floor(K·c/((1 − ε)·x)); smallest K and ε that keep the flow condition; retries with more slack when stuck; option of one hub node per domain |

### Procedure

1. Solve the program; round; pack with [`hyper_trees.py`](hyper_trees.py).
2. Check every tree and the trees per root; compute the schedule time from port loads.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M3 | 1 + small rounding loss | Greedy construction works or not |

## E1.7 Exact construction by column generation

### Motivation

Added 2026-12-04 after the greedy got stuck on 4 boxes and a counterexample (E1.9) showed the bound need not be exact. Column generation optimizes over trees directly, so its value is the true optimum and its trees are a schedule.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **System**: symmetric (2, 4, 8 boxes; 2 domains of 16; ideal and measured costs) and heterogeneous (8 + 7, 8 + 6, NIC-less GPUs) |
| Pricing | Mixed-integer program, 120 s limit per call |

### Procedure

1. Run [`colgen.py`](colgen.py) (symmetric: one root's trees, translated) and [`general_colgen.py`](general_colgen.py) (heterogeneous: per-root trees).
2. Compare with the program's bound; record whether every pricing call was proven optimal.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M3 | 1 if the bound is exact | Bound exact or only an upper bound |

## E1.8 Closed forms

### Motivation

Added 2026-12-04 after E1.7 showed that the optimal schedules use only two tree types.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **All 164 solved cases of E1.3** |

### Procedure

1. Evaluate min over s of max(k·c·(1 − s)/B, (2(k − 1)(1 − s) + 2(N − 1)s)/b) / N with c = n + 1 (H100) and c = 2(n − 1) (none); compare with the program.
2. Write a proof sketch.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| Closed form ÷ M1 | 1 | Formula exact or not |

## E1.9 Exactness of the max-flow conditions

### Motivation

ForestColl's packing relies on an Edmonds-type theorem for ordinary arcs. The known extension to hyperarcs covers several tails and one head; a multicast has one tail and several heads.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Hyperarc shape: arbitrary multicasts or domain-wide teams**; 4–7 nodes, random instances |

### Procedure

1. Search for an instance where the cut condition holds and no packing exists ([`packing_bruteforce.py`](packing_bruteforce.py)).
2. Compute the fractional packing number against the cut value over random instances ([`gap_scan.py`](gap_scan.py), [`gap_scan_domains.py`](gap_scan_domains.py), [`gap_scan_domains_large.py`](gap_scan_domains_large.py)).

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M4 | Equal if the conditions are exact | Exact or not, by hyperarc shape |

## E1.10 Heterogeneous systems and allgather alone

### Motivation

Partial nodes and mixed hardware are where hand-designed schedules have no obvious form. Also: does multimem help allgather or reduce-scatter alone across domains?

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **System**: H100 box with an A100 box, with 4, 6 or 7-GPU boxes, with NIC-less GPUs, with unequal NICs; **root shares free or equal** |
| Also | AllGather and ReduceScatter on 2 and 4 H100 boxes |

### Procedure

1. Solve with [`general_lp.py`](general_lp.py) ([`run_hetero.py`](run_hetero.py)); certify with E1.7.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M2 | Above 1 where NVLink binds | Heterogeneous regimes |

2026-12-16: `general_lp.py` and `general_colgen.py` did not let two GPUs of one server exchange data through their NICs, although ForestColl's graph allows it. The baseline was therefore too slow on some unequal systems.

Both are fixed, and E1.10 was rerun with [`run_unequal.py`](run_unequal.py) against two baselines: ForestColl (main method, from its own code) and ForestColl + Joint Planning (its Appendix G).

## Addition (2026-12-09): store and draw the trees of the constructed schedules

Added 2026-12-09 about 01:45 UTC, before running.

### Motivation

The report states rates and describes the optimal trees in words, with trees stored for only three two-server systems. A reader cannot see the data paths the model produces. The trees are the synthesizer's actual output (the counterpart of ForestColl's spanning trees), so they should be stored for every system discussed and drawn directly from the stored output.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **System**: 2 H100 servers with b = 50, 100, 200; 4 H100 servers with b = 100, 200; 2 domains of 16 with b = 100; 2 servers with measured costs and b = 92; 8 + 7 GPUs with b = 50 |
| Construction | Column generation (`colgen.py` for equal domains; `general_colgen.py`, extended to record its trees, for 8 + 7) |
| Output | One JSON file per system under `results/2026-12-09/` with every tree of non-zero weight: its kind, weight, plain transfers, and the GPUs that issue a multicast or load-reduce |

### Procedure

1. Rerun column generation for each system and store the trees. Rates must equal those already reported.
2. Draw every tree from its JSON file with one script (`draw_trees.py`), without manual layout per tree.

### Privileged access

None; no GPU.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M3 (constructed ÷ bound) | 1.000000, as before | Whether the stored trees are the optimal schedule |

## Addition (2026-12-09, second): trees for the schedules of every section

Added 2026-12-09 about 02:30 UTC, before running, after the first addition showed trees only for the multimem-aware optimum.

### Motivation

Most sections compare several schedules by their rates alone: ForestColl's optimum, the hierarchical schedule, the multimem-aware optimum, ForestColl's trees before and after pruning, and the greedy construction.

A reader who sees only rates cannot tell what the schedules being compared look like, or why one is faster. Each of these schedules is a set of trees, so each can be stored and drawn like the optimum.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Schedule**, per system: ForestColl's optimum (column generation without multimem arcs); the hierarchical schedule (trees written down from its definition); the multimem-aware optimum; ForestColl's actual trees with one tree per root, before and after pruning under H100 rules; the greedy construction |
| Systems | One H100 server; 2 H100 servers with b = 25, 50, 100, 200; 4 H100 servers with b = 100, 200; measured costs on 2 servers with b = 46, 92, 184; 8 + 7 GPUs with b = 50; a server with two GPUs without NIC |
| Not included | 8 servers and 4 servers with b = 50: the pricing program needs minutes per round there (it hit its time limit in the earlier runs) |
| Output | `results/2026-12-09/schedules/*.json`, one file per system and schedule, all in one format |

### Procedure

1. `colgen.py --no-multimem` gives a schedule without multimem arcs; its rate must equal ForestColl's optimum from the program.
2. `export_schedules.py` writes the hierarchical trees from their definition and checks that their port loads give the formula's rate; exports ForestColl's own trees (`optimal_pipeline_spanning_trees`, one tree per root) and the same trees pruned by the rule of `forestcoll_prune.py`; and exports the trees of the greedy construction for 2 servers with b = 100.
3. `draw_trees.py` checks and draws all of them.

### Privileged access

None; no GPU.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M1 of each exported schedule | Equal to the rate reported for that schedule in its section | Whether the drawn trees are the schedules that were compared |

## Addition (2026-12-09, third): how the predicted gains depend on the parts of the cost model that are not validated

Added 2026-12-09 about 05:42 UTC, before running.

### Motivation

The gains in this plan are predictions of a cost model. Hardware tests on this server (plans 02, 04 and 06 of the series) showed where that model holds and where it does not, and two of its inputs for several servers were never measured: how much of its line rate a NIC delivers, and whether multimem keeps its one-server speed while the NICs are busy.

A reader deciding whether to pursue this needs to know which predictions rest on validated parts, and how fast the gains shrink if the unvalidated inputs are worse than assumed.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable 1** | **NIC efficiency: 60%, 70%, 80%, 92%, 100% of line rate** (assumed 92% elsewhere) |
| **Controlled independent variable 2** | **Multimem penalty: every wire cost of multicast store and load-reduce multiplied by 1.00, 1.05, 1.10, 1.15, 1.20, 1.30, 1.40** (a penalty of 1.20 means multimem reaches 1/1.2 of its measured one-server speed) |
| Systems | 2 and 4 H100 servers; NIC line rate 400 Gb/s, 800 Gb/s, 1.6 Tb/s per GPU |
| Costs | Measured costs, NVLink ceiling 420 GB/s |
| Script | `run_sensitivity.py` |

### Procedure

1. For each setting solve the program without multimem (ForestColl's optimum) and with multimem as H100 behaves; compute the hierarchical schedule from the one-server optimum under the same costs and the NIC limit.
2. Report the gain over ForestColl's optimum and over the hierarchical schedule, and the penalty at which the gain over ForestColl reaches 1.

### Privileged access

None; no GPU.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M2 against NIC efficiency | Rises as the NICs get weaker relative to their rating only where the NICs do not bind | How much the unmeasured NIC efficiency matters |
| M2 against multimem penalty | Falls to 1 at some penalty | How much loss of multimem speed the predicted gain survives |

## Addition (2026-12-09, fourth): the measured-cost predictions with the packet cost model of `~/nccl/experiments`

Added 2026-12-09 about 17:26 UTC, before running.

### Motivation

The "measured costs" of this plan are nine flat coefficients per payload byte, taken from raw link counters. The NCCL experiments this plan builds on have a more detailed model, which splits each direction's bytes into request data, request protocol, response data and response protocol with the parameters η, α, ρ_own, ρ_switch, r_st and r_ld.

The two are not the same thing, and the flat coefficients differ from the packet model in three places (the issuer's own read requests, the small responses to sums, and bytes outside the packet counters). The question is whether the predictions change when the program is given the packet model instead.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Cost model: the flat coefficients of this plan; the packet model; the packet model plus the measured bytes outside the packet counters** |
| Packet model parameters | From `~/nccl/experiments/h100x4/nvls/rca/multimem_contention` (4 GPUs, AllReduce): η = 0.125, α = 0.125, ρ_own = 0.25 per byte the issuer reads (0.062 per payload byte at 4 GPUs), ρ_switch = 0.231, r_st = 0.009, r_ld = 0.021; outside the packet counters 0.076 (sent) and 0.012 (received) per payload byte |
| Systems | One server of 4 and of 8 GPUs; 2, 4, 8 H100 servers with NICs of 400 Gb/s, 800 Gb/s, 1.6 Tb/s at 92% |
| Script | `run_packet_model.py` |

### Procedure

1. Express each cost model as the nine per-port coefficients the program uses, solve, and compare the predicted speeds and gains.

### Privileged access

None; no GPU.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M1 on one server against NCCL's measured 251.9 (4 GPUs) and 276.2 GB/s (8 GPUs) | Within a few percent for every cost model | Which cost model fits the one-server measurement |
| M2 across servers | Close to the flat-coefficient values | Whether the predictions depend on the simplification |

## Addition (2026-12-09, fifth): one cost model, and no 1.6 Tb/s NIC

Added 2026-12-09 about 18:10 UTC, before running.

### Motivation

Two choices of this plan made its results hard to read. First, three versions of the NVLink cost model were reported side by side; a reader needs one.

The packet cost model of `~/nccl/experiments` reproduces the packets measured on 4 and on 8 GPUs, so it becomes the single cost model for all "measured costs" results, and the flat coefficients used before are retired. Second, NIC speeds of 1.6 Tb/s per GPU (b = 200 GB/s) do not exist and are removed from every result.

### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **NIC line rate per GPU: 400 Gb/s and 800 Gb/s; number of H100 servers m = 2, 4, 8** |
| NVLink cost model | The packet cost model: η = 0.125, α = 0.125, ρ_own = 0.25 per byte the issuer reads, ρ_switch = 0.231, r_st = 0.009, r_ld = 0.021; ceiling 420 GB/s raw; plain NVLink transfers 1.14 |
| Reruns | `run_measured.py`, `closed_form_measured.py`, `run_sensitivity.py`, and the measured-cost trees (`colgen.py --cost measured`) |

### Procedure

1. `hyperarc_lp.py` derives its measured-cost coefficients from the six parameters.
2. Rerun the measured-cost predictions and everything that depends on them; write to `results/2026-12-09/`.

### Privileged access

None; no GPU.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M1, M2 | Within 0.003 of the earlier values in gain (shown by the fourth addition) | That retiring the flat coefficients changes no conclusion |

## E1.11 Joint Planning followed by multimem pruning

2026-12-24 UTC. Does letting ordinary reduction and broadcast trees differ improve the result of pruning a throughput-optimal joint plan on equal servers?

### Motivation

E1.5 selects among ordinary ForestColl trees. An ordinary joint plan can use different routes for broadcast and reduction.

If its network ports are already full, preserving those transfers during pruning should cap the gain. Changing the shares after pruning tests whether that constraint matters.

### Configuration

| Variable | Values |
|---|---|
| **Planning and pruning** | Ordinary Joint Planning, then standard pruning with fixed shares, then a separate test that refits shares on those same pruned trees |
| **Servers and NIC line rate per GPU** | 2, 4, 8 equal servers, 400 Gb/s and hypothetical 800 Gb/s H100 |
| Fixed | Eight GPUs per server, full network, H100 teams, measured packet costs, 420 GB/s NVLink per direction, NIC efficiency 92%, pipelined AllReduce |

### Procedure

1. Solve the joint tree allocation without multimem. Use trees with the fewest and most possible NIC transfers, and check the achieved rate against the unrestricted ordinary program.
2. Apply E1.5 pruning separately to each direction. Keep positive-weight trees, routes between servers and data shares fixed. Replay all roots and check port loads.
3. Separately optimize shares over the surviving pruned trees. Compare both rates with E1.5 and the integrated model. Check whether changing the ordinary optimum could improve the fixed-share result.

### Privileged access

None.

### Metrics

| Metric | Hypothesis |
|---|---|
| M1, M2 | If some NIC is full and pruning preserves its traffic, the fixed-share speed cannot rise. Refitting may help. |
| M3 | The constructed ordinary schedule should match the unrestricted bound. |

For the refit test, compare the solver’s choice with the average of that optimum and its direction-reversed counterpart. Both have the same ordinary port loads. The latter can retain more tree shapes in each direction.

## E1.12 Can a fixed set of trees certify the packet-model optimum?

### Motivation

F and G can reassign data after pruning but can lose an efficient point-to-point route. Test whether keeping both versions in both phases closes the remaining gap to the integrated optimizer. An independent bound must also rule out faster trees.

### Configuration

| Variable | Values |
|---|---|
| **Allowed tree versions** | Pruned only, or pruned and original together, plus NIC-only in each phase |
| Systems | E1.11 regular H100 cases, 2, 4 and 8 servers of 8 GPUs, full network, 400 and hypothetical 800 Gb/s NICs per GPU |
| Model | Same packet costs, whole-server switch operations, fractional tree rates, 420 GB/s per NVLink direction and 92% NIC efficiency |

### Procedure

1. Establish a bound by counting required network crossings and peer deliveries per phase and pricing their port usage.
2. Construct the three tree choices per phase for every root and check their port loads against the packet model.
3. Solve both allocations with rational arithmetic. Check a feasible rate and a matching bound, then compare with the stored E1.11 and integrated rates.

### Privileged access

None.

### Metrics

| Metric | Expected | Separates |
|---|---|---|
| M1, M2 | Keeping point-to-point trees may recover the two remaining gaps | Missed trees versus restricted tree shares |
| M3 | A feasible construction may reach the independent bound | Attainable throughput versus an upper bound alone |

## E1.13 Can the emitted schedule itself certify optimality?

### Motivation

A flow allocation need not determine a broadcast schedule. A floating-point tree search can stop early. Check the actual sequence of operations, then compare the best achievable rate with an independent upper bound.

Preserve a distinction between a saved allocation rounded to floating point and an exact allocation on the same trees.

### Configuration

| Variable | Setting |
|---|---|
| **Collective** | One-source broadcast, AllGather, ReduceScatter, AllReduce |
| Network | Full network of 2, 4 or 8 servers with 8 GPUs each, 400 or hypothetical 800 Gb/s per GPU, 92% NIC efficiency, 420 GB/s NVLink per direction |
| Costs | E1.11 packet model, whole-server groups, no latency or synchronization overhead |
| Other checks | Recorded regular AllReduce trees, five-node broadcast with overlapping groups and independent unit capacities |

### Procedure

1. Construct exact fractional streams and replay each operation in dependency order. Verify the port loads and completion of each result.
2. Check a matching rate bound with rational arithmetic independently of solver stopping conditions.
3. Audit saved integrated trees at their normalized shares and refit the same routes with exact rates. Exercise a general forwarding solver on the five-node example where the cut is loose.

### Privileged access

None.

### Metrics

| Metric | Expectation | What it separates |
|---|---|---|
| M1, M3 | A legal schedule may match a proven upper bound exactly | A schedule versus a flow relaxation or an early solver stop |
| M4 | The five-node forwarding rate should remain below the cut | An exact packing versus a loose multicast cut |

## E1.14 What throughput do the exact AllReduce schedules achieve against all ten references?

### Motivation

A solver can report a correct limit even if the routes it emits omit a transfer or charge the wrong GPU. Replay the actual routes at every root and find the first port that fills.

Compare this rate with the proof, the independent flow calculation and every approach in the regular-server study. Include the eight-server ForestColl runs needed for both pruning choices.

### Configuration

| Variable | Setting |
|---|---|
| **AllReduce approach** | Exact optimizer, ForestColl with and without pruning, joint planning before and after pruning with all three share rules, hierarchical reference, integrated flow bound, joint refit with both tree versions (A–J) |
| **Servers and NIC line rate per GPU** | 2, 4, 8 servers × 400 or hypothetical 800 Gb/s, 8 GPUs per server, full network |
| Port costs | E1.11 packet model, 420 GB/s NVLink and 92% of NIC line rate per direction, whole-server teams |
| ForestColl | Seed 0, fixed counts 1 through 10 and automatic search. Select before pruning from 1 through 9 or after pruning from all runs |
| Workload | One unit of payload per GPU, equal root shares, fractional chunks, steady state, no launch or synchronization time |

### Procedure

1. Generate the ForestColl candidates and replay both versions. If using a faster integer maximum-flow routine, check the tree counts and rates against the saved seed 0 results on two and four servers.
2. Recompute the joint plans, the hierarchical reference, the integrated flow bound and the joint refit. Check against published results where available.
3. Generate fresh exact schedules. Expand all root translations, check each operation and sum the wire bytes separately for every port. Divide each capacity by its load and take the minimum.
4. Compare the replay with the exact certificate, then report throughput and gains over each reference. Keep an upper bound separate from an achieved schedule rate.

### Privileged access

None.

### Metrics

| Metric | Expectation | What it separates |
|---|---|---|
| M1, M2 | The exact schedule may tie some refits and improve on fixed shares | Throughput in GB/s and gain over each reference |
| M3 | The replayed schedule may match the certified rate and the integrated flow bound | An achievable rate versus an upper bound |
