# Optimal schedules with multimem in the optimization (plan 01)

**Status (2026-12-27): done.** Plan: [01_multimem_optimum.md](01_multimem_optimum.md). Series index: [PLANS.md](../PLANS.md). Setup and metric ids: [00_common_setup.md](../00_common_setup.md).

**[Model]** The multi-server results are theoretical predictions. The inputs include measurements from one eight-GPU H100 server. All schedule generation and comparisons in this experiment run on the CPU.

[Milestones and open questions](ForestColl-01-Milestones.html) · [Illustrated experiment report](ForestColl-01-Phase-Walkthrough.html) · [All ten comparisons](ForestColl-01-Phase-Walkthrough.html#comparison)

## Question and answer

**Question:** once multicast and load-reduce are primitives of the synthesis, what is the optimal AllReduce, how far are ForestColl, ForestColl with pruning, and the hierarchical schedule from it, and how can it be constructed?

**[Model] The exact optimizer and the joint refit with both tree versions attain the same upper bound on all six regular systems.**

- **[The exact optimizer](OPTIMIZER.md) reaches the bound on all six regular systems.** The [comparison with ten references](#allreduce-throughput-against-all-ten-references) verifies each GPU’s transfers. At 400 Gb/s per GPU, the gains over ForestColl are 29.34%, 14.70% and 0% on two, four and eight servers.

- **[A joint refit with three trees per direction reaches a matching upper bound](#joint-refit-with-both-tree-versions-and-an-exact-packet-model-bound).** Retaining point-to-point and pruned routes closes both remaining gaps on the six regular packet-model systems.

- **The model reproduces what is known.** ForestColl's AllReduce linear program, extended with multicast and load-reduce, gives the textbook times on one server and ForestColl's own result on two servers.
- **One server: NCCL's two-shot schedule is optimal** under the model, even when every team size and unicast mixing are allowed. On this machine this agrees with measurement: the model's 275.1 GB/s against 276.2 GB/s measured for NCCL's AllReduce on symmetric memory.
- **The network can limit both schedules.** The eight-server model at 400 Gb/s gives 210.286 GB/s even for ForestColl. At the hypothetical 800 Gb/s per GPU, the exact optimizer gains 27.56% over ForestColl on eight servers.
- **Choosing the tree count after pruning can close most of the gap.** At 400 Gb/s the exact schedule gains 3.91% over this method on two servers and ties it on four and eight. With hypothetical 800 Gb/s NICs the gains are 27.91%, 23.90% and 21.59%.
- **[Model] Pruning an optimal ordinary joint plan leaves throughput unchanged when the data split stays fixed.** [Refitting the shares](#joint-planning-followed-by-multimem-pruning) on those pruned trees leaves only 0.65% for integrated optimization on two H100 servers and 0% on four and eight at 400 Gb/s per GPU with measured packet costs.
- **The hierarchical reference uses an optimized local stage.** The exact optimizer gains 2.79% over that reference on two servers at 400 Gb/s and ties it on four and eight. Using only two-shot locally raises the two-server gain to 3.91%.
- **Column generation builds the optimal schedule** for every system tried except one, where the run stopped 1% above the bound (8 + 6 GPUs at b = 100). On equal servers one to three tree shapes per root are enough. On two-level systems the optimum has a closed form with a proof sketch: multimem changes one coefficient, from 2(n − 1) to n + 1 NVLink port uses per domain.
- **The two small gains over the symmetric refit depend on the mixed traffic model.** Hardware tests show that point-to-point NVLink traffic can slow down next to multimem. Full-rate NIC traffic alongside multimem remains untested.
- **The model's bound is not exact in general.** A 5-node counterexample shows that for arbitrary multicast teams the program can overstate throughput, but no gap appeared for domain-wide teams in 300 non-trivial random instances.

## Words used in this report

| Word in this report | Meaning | Id in [00_common_setup.md](../00_common_setup.md) |
|---|---|---|
| Server | One 8-GPU H100 machine like this one: one NVLink domain (n = 8) with its own NVSwitch, connected to other servers by one NIC per GPU | |
| Domain | GPUs joined by one NVLink switch fabric, where multimem works. An H100 server is one domain of 8; an NVL72 rack is one domain of 72 | |
| n, m, N | GPUs per domain, number of domains (servers), all GPUs (N = m·n). m is an input that describes the system. It is not ForestColl's k, the number of trees per root, which is a result of the optimization and is called "trees per root" in this report | |
| B, b | NVLink and NIC bandwidth per GPU per direction, in GB/s. H100: B = 478 (18 links × 26.56 GB/s rating); NIC: b = 50 for 400 Gb/s, 100 for 800 Gb/s | |
| ρ | n·b/B: one domain's total NIC bandwidth against one GPU's NVLink bandwidth | |
| Program | The linear program described in [How the model works](#how-the-model-works) | |
| Predicted algBW | AllReduce payload bytes per GPU ÷ time, in GB/s, as computed by the program | M1 |
| ForestColl | Baseline 1: the main method of the ForestColl paper, without joint planning. On equal servers the program without multimem gives the same speed, so one number stands for both baselines ([checked](#the-two-baselines-and-what-is-new-here)) | M1 |
| ForestColl + Joint Planning | Baseline 2: the program without multicast and load-reduce, which is the linear program of the paper's Appendix G. It differs from ForestColl only on some unequal systems | M1 |
| Two-shot | The usual way to do an AllReduce with multimem inside one domain, in two steps ("shots") per chunk of data: first every GPU issues a load-reduce for its own slice and gets the finished sum of that slice; then every GPU issues a multicast store that writes its finished slice to all GPUs. The name comes from PyTorch's symmetric-memory code. NCCL has two multimem implementations of AllReduce: the older one, selected with `NCCL_ALGO=NVLS`, works on ordinary buffers and measured 270.3 GB/s on 8 GPUs of this server; the newer one runs when the buffers are registered as symmetric memory, its kernel is named `RSxLDMC_AGxSTMC` (reduce-scatter by load-reduce, allgather by multicast store), and it measured 276.2 GB/s. "NCCL's two-shot" in this report means the second one ([source](../../../nccl/experiments/h100-scale/allreduce/scalability/gpu_count_scaling/README.md) in `~/nccl/experiments`) | |
| Kernel | A program that runs on the GPU; here, the GPU code that issues the operations of a schedule | |
| H100 behaviour | On H100 the GPU that issues a multicast store must itself be in the team, so the switch also sends the write back to the sender, whose incoming port is loaded although it already has the data; a load-reduce likewise reads the sender's own memory through the switch. Measured in [plan 02](../multicast_teams/README.md): leaving the sender out makes the operation fail | |
| Hypothetical switch that skips the sender | A comparison case only, not real hardware: a multicast store that reaches just the other GPUs and a load-reduce that reads just the other GPUs. It shows how much the H100 behaviour costs | |
| Multimem-aware optimum | The program with multicast and load-reduce as H100 behaves | M1 |
| Gain | Ratio of two predicted rates, for example multimem-aware optimum ÷ ForestColl | M2 |
| Hierarchical schedule | Three pipelined stages. (1) Reduce-scatter inside each domain with load-reduce: GPU i ends with its domain's sum of slice i (1/n of the buffer). (2) For each GPU index i, an AllReduce of slice i among the m same-index GPUs of the m domains over their NICs, with the addition done locally on the GPUs; this is n independent AllReduces of m GPUs each. (3) Allgather inside each domain with multicast. Predicted speed = the smaller of B ÷ (1 + 1/n) and m·n·b ÷ (2(m − 1)): the first is stages 1 and 3 on NVLink (two-shot), the second is stage 2 on the NICs (the best AllReduce among m GPUs on 1/n of the buffer) | |
| Constructed ÷ bound | Time of a concrete set of trees (computed from their port loads) ÷ the program's optimum | M3 |
| Idealized costs | Every byte of data costs one byte on each port it uses; links deliver their full rating | |
| Measured costs | Each primitive costs the wire bytes measured on this server (headers, write responses, read requests) against a raw NVLink ceiling of 420 GB/s; NICs assumed at 92% of their rating | |

## Measured inputs and computed outputs

| Item | Kind | Source |
|---|---|---|
| NVLink rating 478 GB/s per direction | Vendor rating | `nvidia-smi nvlink -s`: 18 links × 26.562 GB/s |
| Multicast and load-reduce charge every team member, including the issuer | **Measured** on this server | [Plan 02](../multicast_teams/README.md): link counters for teams of 2, 4, 8; the issuer cannot be left out |
| Wire bytes per operation (the packet cost model: η = 0.125, α = 0.125, ρ_own = 0.25, ρ_switch = 0.231, r_st = 0.009, r_ld = 0.021; plain transfers 1.14) and the raw ceiling of 420 GB/s | **Measured** on this server | `~/nccl/experiments` (RCA plan 01 and its 8-GPU part) |
| NIC bandwidth and efficiency (50 and 100 GB/s, 92%) | **Assumed** | Not measured; no NIC on this machine was used |
| NIC traffic does not slow multimem | **Partly measured** | Plan 02: PCIe copies at about a quarter of a NIC's rate had no effect; full rate untested |
| Every multi-server rate in this report | **Computed** | The program; no multi-server measurement exists |
| One-server predictions against NCCL | **Computed, compared with measured** | Model 275.1 / 210.5 GB/s (two-shot / best schedule with plain transfers) against NCCL 276.2 / 207.7 measured |

## How the model works

The model is ForestColl's AllReduce linear program (Appendix G of the ForestColl paper) with two new kinds of arcs. Code: [`hyperarc_lp.py`](hyperarc_lp.py) for systems where all domains are equal, [`general_lp.py`](general_lp.py) for any system. Solver: SciPy's `linprog` with HiGHS.

**What an AllReduce schedule is in this model.** As in ForestColl, every GPU v is the root of two kinds of trees. Reduction trees carry partial sums of v's share of the buffer towards v; broadcast trees carry the finished sum from v to every GPU.

The trees of root v carry x bytes per second. The AllReduce of M bytes per GPU then takes M ÷ (N·x) seconds, so the predicted algBW is N·x.

**The arcs a tree may use.**

| Arc | Meaning on hardware | Port use per byte (idealized costs) |
|---|---|---|
| NVLink unicast u → v (same domain) | Plain stores from u into v's memory | 1 on u's NVLink egress, 1 on v's NVLink ingress |
| NIC unicast u → v (any two GPUs) | One RDMA transfer through the scale-out network (modelled as non-blocking) | 1 on u's NIC egress, 1 on v's NIC ingress |
| Multicast issuer → rest of its domain (broadcast trees) | One `multimem.st` by the issuer | 1 on the issuer's NVLink egress; 1 on the NVLink ingress of every domain GPU, the issuer included |
| Load-reduce rest of its domain → issuer (reduction trees) | One `multimem.ld_reduce` by the issuer | 1 on the NVLink egress of every domain GPU, the issuer included; 1 on the issuer's NVLink ingress |

**Variables.** The rate x; for every arc, a capacity reserved for broadcast trees and one reserved for reduction trees (bytes per second); for every multicast and load-reduce, how many bytes per second it carries.

**Constraints.**

1. *Port limits.* For every GPU and each of its four ports (NVLink out, NVLink in, NIC out, NIC in): the sum over all arcs of (arc's capacity × its port use on that port) ≤ B or b.
2. *Trees must fit (max-flow condition, as in ForestColl).* Add a super source s with an arc s → v of capacity x to every GPU v. In the network of broadcast capacities, every GPU t must be able to receive a flow of N·x from s.

   A multicast enters this network as one extra node h, with an arc issuer → h and arcs h → each member, all with the multicast's capacity; the smallest cut through h then equals the multicast's capacity, as a hyperarc should.

   The reduction network is the mirror (flow from t to s, load-reduce as members → h → issuer). Each flow condition is written as flow variables with conservation at every node, which keeps the whole problem linear.
3. *Symmetry (equal domains only).* Averaging any optimal schedule over the system's symmetries keeps it optimal, so `hyperarc_lp.py` gives all arcs of one class (for example "NIC to a GPU with the same index in another domain") one shared capacity, and writes the flow condition for one target GPU only.

**Objective.** Maximize N·x.

**Why the result is a bound and not always achievable.** For ordinary arcs, ForestColl uses a theorem (Edmonds; Bang-Jensen, Frank and Jackson) that turns the flow conditions into an exact statement: trees with these rates exist.

For multicast arcs that theorem is not proven, and section [Exactness](#exactness-of-the-max-flow-conditions) shows it can fail. So the program's value is an upper bound until a concrete set of trees meets it (sections [Greedy construction](#greedy-construction) and [Column generation](#exact-construction-by-column-generation)).

**Where a cost model enters, compared with ForestColl.** ForestColl's procedure has two steps: a binary search for the largest rate at which a max-flow test passes on the graph of edge capacities, and then the packing of spanning trees inside those capacities.

Its "cost" of a transfer is fixed: one byte of data uses one byte of the capacity of each edge on its path. A wire overhead could only enter as a smaller capacity of an edge.

In the program of this report the same two questions are asked, but the capacities are no longer given per edge. They are chosen by the program under one limit per port:

   for every GPU and each port direction: Σ over all arcs (data bytes per second reserved on the arc × wire bytes that arc puts on this port per data byte) ≤ ceiling of the port.

This limit is the only place where a cost model appears. With idealized costs every coefficient is 1 (or 0 where an arc does not touch the port). With measured costs the coefficients are those of the packet cost model (section [Several domains with measured costs](#several-domains-with-measured-costs)), and the ceiling is 420 GB/s of raw bytes instead of the rated 478.

The max-flow condition itself is unchanged and is always about data bytes: it asks whether trees carrying x data bytes per second per root fit into the reserved capacities.

So the cost model does not change the logic, it changes the outcome in three ways:

1. **The optimal rate.** More wire bytes per data byte on a port means less data fits through it.
2. **Which arcs are worth using.** The coefficients are relative prices. A multicast store costs its issuer 1.125 outgoing and every team member 1.134 incoming and 0.125 outgoing; a plain store costs 1.14 at each end; a NIC transfer costs 1 at each end of a different port.

   A different price list moves the optimum between tree shapes, for example how much data goes on trees of NIC transfers only (5.6% with idealized costs and 15.4% of the broadcast data with measured costs, on two servers with 800 Gb/s NICs).
3. **Broadcast and reduction stop being mirror images.** A multicast store and a load-reduce load the two directions differently under measured costs, so the best split between tree shapes differs for broadcast and for reduction.

The tree-packing step (greedy or column generation) uses the same coefficients when it adds up the port load of a tree, and is otherwise untouched.

Because capacities are shared per port and weighted, ForestColl's binary search with a plain max-flow test cannot be used as it is; the feasibility test for a rate becomes a linear program, which is why the search and the test are merged into one program here.

## How ForestColl is implemented and what was added

This section is for readers who do not know ForestColl's code. It describes the released implementation, why multicast does not fit into it, and what this study wrote instead. References to graph theory are given from memory and should be checked against the papers before being cited.

### ForestColl as released

The repository's implementation is one Python file, [`pipeline_allgather.py`](../../pipeline_allgather.py) (a parallel Java version is in `parallel/`). The entry point is `optimal_pipeline_spanning_trees(topo)`. Its input is a directed graph (networkx) whose nodes are GPUs and switches and whose edges carry a capacity. It runs four steps:

| Step | Function | What it does |
|---|---|---|
| 1. Find the optimal rate | `OptimalBranchingsAlgo.binary_search` (paper: Algorithm 1) | Adds a node `SOURCE` with an edge of capacity k to every GPU. A candidate (U, k) passes the test (`test`) if, with every link's capacity multiplied by U, a max-flow from `SOURCE` to every GPU is at least N·k. A binary search finds the smallest U that passes; the rate is k/U |
| 2. Remove the switches | `removeSwitchNodes` (paper: Algorithm 2, edge splitting) | Replaces every switch by direct GPU-to-GPU edges with the same flow values, and records in `edge_map` which physical path each new edge stands for. After this step a switch is only a relay |
| 3. Pack the trees | `BranchingGenerator.generate` (paper: Algorithm 4) | Every root starts with one tree of multiplicity k that contains only the root. Trees grow edge by edge. For a candidate edge, `test_edge` computes with one max-flow how many of the tree's k copies can take that edge without making any other tree impossible to finish; if only some can, the tree is split in two |
| 4. Map back and check | `mapBackSwitchNodes`, checks in `optimal_pipeline_spanning_trees` | Turns the direct edges back into physical paths through switches, verifies every tree and the load on every link |

The result is a set of broadcast trees for AllGather. ForestColl uses the same trees reversed for ReduceScatter, and combines both for AllReduce: each root passes a chunk on as soon as it is reduced (`to_xml.py`).

The two sets of trees are not chosen together. The paper's Appendix G gives a linear program for AllReduce on general topologies; that program is described in the paper but is not in the released code.

### The two baselines, and what is new here

This report compares against two baselines. Both come from the ForestColl paper, and neither uses multimem while choosing trees.

| Name | What it does | Source |
|---|---|---|
| **ForestColl** | Finds the best AllGather trees and reverses them for ReduceScatter. AllReduce runs both, so its speed is half of the best AllGather speed | Main method of the paper, and the released code |
| **ForestColl + Joint Planning** | Chooses the ReduceScatter trees and the AllGather trees of an AllReduce together, so that they share the links better | Linear program in Appendix G of the paper; not in the released code |

**The paper describes more than the released code contains:**

| Step | In the paper | In the released Python code | In the released Java code | Used in this study |
|---|---|---|---|---|
| Best AllGather speed, removal of switches, building trees | Main method (sections 5.2 to 5.4) | Yes, `pipeline_allgather.py` | Yes, a parallel version of the same steps | The Python code, unmodified |
| Fixed number of trees per root | Section 5.5 | Yes, `fixed_K` | Yes for the speed, `search_fixed_k` | The Python code, unmodified |
| AllReduce from the AllGather trees and the same trees reversed | Section 5.7 | Yes, `to_xml.py`: each root passes a chunk on as soon as it is reduced, so both halves overlap | No | Speed computed as half of the AllGather speed |
| Joint planning of both halves | Appendix G, as a way to find the best speed and to check the main method | No | No | Own code: `hyperarc_lp.py`, `general_lp.py` without multimem |
| Pruning for in-switch multicast and reduction | Section 5.6, after the trees are built | No | No | Own code: `run_pruning.py`, on trees from the released code |

Overlap is not the difference between the two baselines: both overlap the two halves. The difference is which trees are chosen. Overlapping ForestColl's own trees does not make them faster on any unequal system of this report; choosing the trees again does.

**Our Python programs are a new implementation, not a modified copy of the released code.** The only exception is the greedy construction (`hyper_trees.py`), a modified copy of ForestColl's tree building. The new programs differ in three ways:

- *Method.* ForestColl finds the speed by a binary search with max-flow tests. Our program writes the same flow condition as one linear program.
- *Limits.* ForestColl limits every link. Our program limits every GPU port, because a multicast uses several ports at once. Without multimem the two are the same.
- *Result.* The program gives a speed, not trees. The trees come from column generation, not from ForestColl's tree building.

**Check against the released code.** Without multimem, the program's AllGather speed equals that of ForestColl's unmodified binary search on 30 systems with equal servers ([`run_baseline_check.py`](run_baseline_check.py)) and 11 in the unequal-system sweep ([`run_unequal.py`](run_unequal.py)).

On equal servers both baselines also have the same AllReduce speed. Sections about equal servers therefore show one number, called "ForestColl". The section about unequal servers shows both.

**ForestColl + pruning** is a third comparison, in its own [section](#forestcolls-trees-with-in-switch-pruning). It is the part of ForestColl that does use multimem, but only after the trees are chosen.

| Part | From ForestColl | Added by this study |
|---|---|---|
| Schedule as a set of trees; best AllGather speed; building the trees | Yes | |
| Choosing the trees of both halves of an AllReduce together | Yes, Appendix G | Code for it |
| In-switch multicast and reduction | Only after the trees are chosen (section 5.6) | Options while the trees are chosen; code for the paper's pruning |
| Limit per GPU port, the rule that the issuer is in its own team, measured packet costs | | Yes |
| Building schedules that reach the speed of the joint program | Approximately, by rounding (Appendix G) | Column generation |
| Tree packing with multicast (greedy), closed formula, counterexample to exactness | | Yes |

### Why multicast does not fit

- **Limits sit on edges, not on ports.** In ForestColl every edge has its own capacity. A multicast uses the issuer's outgoing port once and the incoming port of every team member at the same time, and it shares those ports with every other transfer of those GPUs. That is a limit per port.
- **Step 2 removes the place where multicast happens.** After edge splitting only GPU-to-GPU capacities remain, each serving one receiver.
- **The two halves of AllReduce are planned separately.** Multicast loads incoming ports and load-reduce loads outgoing ports, so the gain appears only when a broadcast tree and a reduction tree share the ports in one plan.

### What this study wrote

| ForestColl | This study | Where |
|---|---|---|
| Input: graph with switch nodes and edge capacities | Input: m domains of n GPUs with port capacities B and b (`Topology`); switches are not nodes. The NVSwitch appears as arcs between every pair of GPUs of a domain plus one multicast and one load-reduce per issuer and team | `hyperarc_lp.py`: `unicastArcOrbits`, `hyperarcTeams`; `general_lp.py` for unequal systems |
| Step 1: binary search with a max-flow test, AllGather only | One linear program for both halves together, written from the paper's Appendix G: variables are the rate x and, per arc, a capacity for broadcast trees and one for reduction trees. Port limits from `portUsage`; the max-flow condition is written out as flow variables (`addFlowNetwork`) | `hyperarc_lp.py`: `solveCollective` |
| An edge is one arc of the flow network | A multicast is an extra node h with arcs issuer → h and h → each member, all with the multicast's capacity variable; load-reduce is the mirror | `hyperarc_lp.py`: `addFlowNetwork` |
| Step 2: edge splitting | Not needed, because switches are not nodes | |
| Step 3: `BranchingGenerator` | `HyperBranchingGenerator`, a modified copy: the network contains the nodes h; a tree is finished when it contains every GPU (the nodes h are optional); `test_edge` is replaced by a global max-flow check with a binary search on the multiplicity (`tryAmount`, `largestAmount`), because the original test assumes every node must be reached; entries into nodes h that a finished tree never used are given back (`releaseUnusedGadgets`); reduction trees are packed as broadcast trees on the reversed network | `hyper_trees.py` |
| No counterpart | Column generation: a master program over concrete trees and an integer program that finds the cheapest tree at given port prices | `colgen.py`, `general_colgen.py` |
| Step 4: check link loads | Compute every port's load from the trees and compare the schedule's time with the program's bound | `hyper_trees.py`: `portLoads`, `checkTree` |
| Output: XML for MSCCL | None: no schedule is executed | |

The lines that put a multicast into the flow network (`addFlowNetwork`, broadcast direction):

```python
gadget = ("h", hyperIndex)
variable = hyperarcCapacity[orbitName]           # bytes per second this multicast carries
edges.append((issuer, gadget, [(variable, 1.0)]))
for member in team:
    edges.append((gadget, member, [(variable, 1.0)]))
```

Every edge then gets a flow variable limited by its capacity, flow is conserved at every node, and the flow arriving at the target GPU must be at least N·x.

### The corresponding concepts in graph theory

- **Directed hypergraph.** An arc with several tails or several heads is a *hyperarc*. A multicast (one tail, several heads) is called an F-arc and a load-reduce (several tails, one head) a B-arc in the terminology of Gallo, Longo, Pallottino and Nguyen (1993).
- **Packing arborescences.** A broadcast tree is a spanning *arborescence* (a directed tree from a root). Edmonds' theorem (1973) says k arc-disjoint spanning arborescences exist exactly when every node set not containing the root is entered by at least k arcs. This is the max-flow condition, and ForestColl's steps 1 and 3 rest on it.
- **Optional nodes.** With switches, trees must reach the GPUs but not the switches. Bang-Jensen, Frank and Jackson (1995) extend Edmonds' theorem to this case under a degree condition on the optional nodes, roughly that such a node has at least as many incoming as outgoing arcs.

  A switch satisfies it. The node h of a multicast has one arc in and n arcs out and does not, which is consistent with the counterexample of the [Exactness](#exactness-of-the-max-flow-conditions) section.
- **Hypergraph version of Edmonds' theorem.** Frank, Király and Kriesell (2003) prove an Edmonds-type theorem for hyperarcs with one head and several tails, by reducing ("trimming") each hyperarc to one ordinary arc. Trimming is not possible for a multicast: its value is that one use serves several heads at once. After reversal, load-reduce is the same case.
- **Wireless broadcast.** The same kind of arc, one transmission received by several nodes, is studied in wireless networks as the "wireless broadcast advantage", with hypergraph models of capacity (for example Lun et al., 2006, on multicast in coded packet networks).
- **Cheapest tree.** Finding the cheapest spanning tree when hyperarcs are available contains the set cover problem (a root with one hyperarc per set), so it is NP-hard. This is why the pricing step of column generation is an integer program, while for ordinary arcs the cheapest arborescence is found in polynomial time (Chu–Liu/Edmonds).
- **Fractional tree packing by column generation** is the standard approach for packing Steiner trees; the scheme used here follows it.

## The model against closed forms and ForestColl

### Motivation

Every rate in this report is computed by a new linear program. No hardware with several servers is available to catch a mistake in it, so an error such as a miscounted port or a wrongly written flow condition would silently distort every comparison that follows.

The program is therefore first run on cases whose answers are known from independent sources. On one domain, textbook formulas give the time of the best schedule with plain transfers and of two-shot.

On two servers without multimem, ForestColl's published code gives the optimum. The same runs test an assumption ForestColl makes, that the best AllReduce is the best reduce-scatter followed by the best allgather, because later sections claim that multimem breaks it.

If any of these checks failed, none of the later numbers could be trusted.

### What is measured and where the expected values come from

The quantity is the speed of an AllReduce (algBW): the size M of one GPU's buffer divided by the time the AllReduce takes, in GB/s. Speeds in this section use the real NVLink speed of an H100, B = 478 GB/s per port and direction.

The expected speeds follow from counting the bytes that must pass through one port. The buffer is cut into n slices of M/n bytes, one per GPU.

| Operation | Bytes one port must carry | Fastest possible | For 8 GPUs, B = 478 GB/s |
|---|---|---|---|
| AllGather with plain transfers | Each GPU has its own slice and must receive the other n − 1: (n − 1)·M/n through its incoming port | B·n/(n − 1) | 546.3 GB/s |
| ReduceScatter with plain transfers | The mirror image: (n − 1)·M/n through each outgoing port | B·n/(n − 1) | 546.3 GB/s |
| AllReduce with plain transfers | A reduce-scatter, then an allgather: 2(n − 1)·M/n per port and direction | B·n/(2(n − 1)) | 273.1 GB/s |
| AllReduce with multimem as H100 behaves | Each GPU's memory is read once for each of the n slices, its own too (M bytes out), and it sends its finished slice once (M/n out); incoming is the mirror image: M + M/n per direction | B ÷ (1 + 1/n) | 424.9 GB/s |
| AllReduce on the hypothetical switch that skips the sender | The same without a GPU's own slice: M per direction | B | 478.0 GB/s |

The last check of this section divides an AllReduce time by an AllGather time. The reason: ForestColl builds an AllReduce as a reduce-scatter followed by an allgather and assumes this is the best possible. If so, the best AllReduce takes exactly twice as long as the best AllGather, and the ratio (AllReduce time) ÷ (2 × AllGather time) is 1.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Computed; one comparison with ForestColl's code |
| **Controlled independent variable** | **What the switch can do: no multimem (ForestColl's model); multimem as H100 behaves (the write also returns to its sender); multimem on a hypothetical switch that skips the sender** |
| Systems | One domain of n = 2, 3, 4, 8 GPUs (B = 1); two H100 servers (B = 478, b = 50) for the comparison with ForestColl's code |
| Costs | Idealized |
| Scripts | [`run_checks.py`](run_checks.py), [`forestcoll_prune.py`](forestcoll_prune.py) |

### Method

1. For each n and each of the three switch behaviours, build a single domain with no NICs, solve the program, and read its AllReduce speed N·x.
2. Compare with the speeds from the byte counts in the table above: B·n/(2(n − 1)) without multimem (what a ring achieves), B ÷ (1 + 1/n) with multimem as H100 behaves (two-shot), and B on the hypothetical switch that skips the sender. Also solve AllGather and ReduceScatter alone (only broadcast or only reduction trees) and compare with B·n/(n − 1).
3. Build two H100 servers as a networkx graph in ForestColl's own format: per server one NVSwitch node with edges GPU ↔ NVSwitch of capacity 478, and one shared IB switch node with edges GPU ↔ IB of capacity 50. Run ForestColl's `OptimalBranchingsAlgo.binary_search` on it and convert its result to an AllGather time; compare with the program's AllGather time on the same system.
4. In every multi-domain case of the later sections, divide the program's AllReduce time without multimem by twice its AllGather time.

### Results

![Best AllReduce speed on one server: the program against the speeds from the byte counts (left), and with every team size allowed against two-shot (right)](results/2026-12-04/figures/model_checks.png)

The bars show predicted AllReduce throughput in GB/s by GPU count. The marks in the left panel give the independent byte counts converted to throughput. The right panel compares all team sizes with two-shot.

| Case | Program | Expected |
|---|---|---|
| One domain of 2, 3, 4, 8 GPUs, no multimem: AllReduce speed | 478.0, 358.5, 318.7, 273.1 GB/s | B·n/(2(n − 1)): the same values |
| Same, multimem as H100 behaves | 478.0, 358.5, 382.4, 424.9 GB/s | The faster of plain transfers and two-shot's B ÷ (1 + 1/n): the same values |
| Same, hypothetical switch that skips the sender | 478.0 GB/s for all | B = 478.0 GB/s |
| One domain of 8 GPUs, AllGather alone and ReduceScatter alone, with or without multimem | 546.3 GB/s | B·n/(n − 1) = 546.3 GB/s |
| Two H100 servers, AllGather, no multimem | 563.2 GB/s | ForestColl's `binary_search`: 563.2 GB/s |
| Every multi-domain case: best AllReduce time without multimem ÷ (2 × best AllGather time) | 1.0000 | 1 if ForestColl's assumption holds |

### Interpretation

- **The program agrees with every known result**, including ForestColl's own code.
- **ForestColl's assumption that the best AllReduce is the best reduce-scatter plus the best allgather holds** on every system here, when switches do not compute.
- **The solver can choose separate sends when those are faster.** With two GPUs, multimem costs 1.5 wire bytes per payload byte because each GPU also sends and receives its own half through the switch. At idealized costs this gives 478 / 1.5 ≈ 319 GB/s, while a point-to-point exchange reaches 478 GB/s.

  So the program returns the plain exchange and the bars are equal. With 3 GPUs the two are tied; from 4 GPUs on multimem wins. This matches the measurement in `~/nccl/experiments` that Ring is fastest at 2 GPUs.

## One domain with every team size

### Motivation

NCCL's two-shot algorithm uses a single team: the whole server. Measurements on this server show that H100 also accepts smaller teams, for example a multicast to 4 of the 8 GPUs, and a smaller team loads fewer incoming ports. A schedule could combine teams of several sizes with plain transfers.

If such a combination were faster than two-shot, a synthesizer would already pay off inside a single server, on hardware that is available for testing. If two-shot is the best possible, the single-server case is closed and the only place where putting multimem into the synthesis can help is across servers.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Computed |
| **Controlled independent variable** | **GPUs per domain: n = 4, 5, 6, 8** |
| Allowed arcs | NVLink unicast between every pair, and multicast and load-reduce for every team (every subset of the other GPUs, issuer included), so 2^(n−1) teams per issuer |
| Switch behaviour, costs | Multimem as H100 behaves; idealized costs; B = 1 |

### Method

1. In `hyperarc_lp.py`, pass every team size 1 to n − 1; the program then creates one multicast and one load-reduce per (issuer, team), with one shared capacity per team size (by symmetry).
2. Solve and compare the AllReduce speed with two-shot's B ÷ (1 + 1/n).
3. Read which arcs carry non-zero capacity in the solution ([`run_checks.py`](run_checks.py), `results/2026-12-04/checks.jsonl`).

### Results

Right panel of the figure above. The program's best AllReduce speed is 382.4, 398.3, 409.7 and 424.9 GB/s for 4, 5, 6 and 8 GPUs (B = 478 GB/s), equal to two-shot's B ÷ (1 + 1/n) in every case. The solution uses only full-domain multicast and load-reduce, each at 1/(n + 1) of B per issuer.

### Interpretation

- **Under the model, two-shot is optimal on one domain** for n ≥ 3 among tree-based schedules, even with every team size and plain transfers allowed.
- **This agrees with measurement on this server**: NCCL's AllReduce on symmetric memory, which follows the two-shot pattern, runs at 276.2 GB/s, against 275.1 GB/s predicted with measured costs.

## Several domains with idealized links

### Motivation

Across servers, data must also cross the NICs, which are about ten times slower than NVLink, so the best schedule has to balance two kinds of ports. ForestColl balances them optimally but without multimem. The question is how much faster the optimum becomes when multimem is available to the optimizer.

Comparing with ForestColl alone would be misleading: a gain could simply mean that ForestColl does not know multimem, which an engineer can fix by hand with a hierarchical schedule (two-shot inside each server, a ring across servers).

The experiment therefore uses two baselines. A gain over ForestColl shows what its model misses; a gain over the hierarchical schedule shows what only a synthesizer would find.

It also asks for which hardware (NIC speed, number of servers, domain size) each gain appears, since that decides whether renting several servers to test it is worthwhile.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed predictions; no multi-server hardware** |
| **Controlled independent variable** | **NIC bandwidth b and number of servers m**: H100 servers (n = 8, B = 478) with b = 12.5, 25, 50, 100 GB/s and m = 2, 4, 8; separately **ρ = 0.25 to 8** for n = 4, 8, 16, 32 (B = 1, b = ρ/n) |
| Why the NIC speed is varied | What decides the result is the ratio ρ = n·b/B, and for H100 servers n and B are fixed, so ρ is moved through b. Only b = 50 GB/s (400 Gb/s per GPU, ρ = 0.84) is what H100 servers are sold with, to my knowledge; b = 100 (800 Gb/s) is not a real H100 configuration and is there to show the trend. A high ρ on real hardware comes from a large domain: NVL72-sized domains with 400 or 800 Gb/s NICs have ρ = 4 and 8 |
| Not a variable | ForestColl's number of trees per root: it comes out of the optimization (section [The schedules as trees](#the-schedules-as-trees)). m is the number of servers, an input |
| Also | NVL72-sized domains (n = 72, B = 900, m = 2, b = 50, 100); rail-only and non-blocking scale-out networks |
| Switch behaviour | No multimem; multimem as H100 behaves; hypothetical switch that skips the sender |
| Costs | Idealized |
| Scripts | [`run_grid.py`](run_grid.py), [`run_regime.py`](run_regime.py) |

### Method

1. For each system, build the arc list: NVLink unicast between every pair in a domain; NIC unicast between every pair of GPUs (non-blocking network) or only between GPUs with the same index in different domains (rail-only); one multicast and one load-reduce per GPU over the rest of its domain.
2. Solve the program three times: without multicast and load-reduce (ForestColl), with them as H100 behaves, and with them on the hypothetical switch that skips the sender.
3. Compute the hierarchical schedule's predicted speed as the smaller of two limits: B ÷ (1 + 1/n), which is two-shot inside a domain (stages 1 and 3), and m·n·b ÷ (2(m − 1)), which is stage 2: n independent AllReduces, one per GPU index, each among the m same-index GPUs over their NICs on 1/n of the buffer. The local addition of the received partial sums uses no port and has no term.
4. Report the predicted AllReduce speed (algBW) of each schedule, and the gains as ratios of speeds.
5. Rail-only and non-blocking networks gave identical results in every case, so the tables show the non-blocking network.

### Results

![Predicted speed of the multimem-aware optimum relative to ForestColl (top) and to the hierarchical schedule (bottom), against the ratio of NIC to NVLink bandwidth](results/2026-12-04/figures/regime_map.png)

Predicted AllReduce algBW (GB/s), idealized links:

| Domains | m | b (GB/s) | ρ | ForestColl | Hierarchical schedule | Multimem-aware optimum | Gain over ForestColl | Gain over hierarchical |
|---|---|---|---|---|---|---|---|---|
| H100 server | 2 | 25 | 0.42 | 200.0 | 200.0 | 200.0 | 1.000 | 1.000 |
| H100 server | 2 | 50 | 0.84 | 281.6 | 400.0 | 400.0 | 1.420 | 1.000 |
| H100 server | 2 | 100 | 1.67 | 308.3 | 424.9 | 449.9 | 1.459 | 1.059 |
| H100 server | 4 | 50 | 0.84 | 266.7 | 266.7 | 266.7 | 1.000 | 1.000 |
| H100 server | 4 | 100 | 1.67 | 298.3 | 424.9 | 435.4 | 1.459 | 1.025 |
| H100 server | 8 | 50 | 0.84 | 228.6 | 228.6 | 228.6 | 1.000 | 1.000 |
| H100 server | 8 | 100 | 1.67 | 293.6 | 424.9 | 428.5 | 1.459 | 1.008 |
| NVL72-sized | 2 | 50 | 4.00 | 478.3 | 887.7 | 906.6 | 1.895 | 1.021 |
| NVL72-sized | 2 | 100 | 8.00 | 503.5 | 887.7 | 931.8 | 1.851 | 1.050 |

A switch that did not send each write back to its sender, which H100 does not allow (plan 02), would raise the prediction by up to 11% (for example 499.5 against 449.9 GB/s at m = 2, b = 100).

### Interpretation

- **Where the NICs are the bottleneck, all three schedules are equally fast**: 2 servers with b = 25, 4 and 8 servers with b = 50. Multimem cannot help there.
- **Where NVLink is the bottleneck, the multimem-aware optimum is 1.42–1.46 times as fast as ForestColl** on H100 servers (2 servers with b = 50; 2, 4 and 8 servers with b = 100) and about 1.9 times on NVL72-sized domains.
- **The hierarchical schedule equals the optimum at b = 50 and is 1–6% behind at b = 100.** Of these, only b = 50 (400 Gb/s per GPU) is a real H100 configuration.
- **The map shows the general pattern**: the gain over ForestColl is zero below a threshold ratio, peaks near a ratio of 1 (1.16 for n = 4, 1.5 for n = 8, 1.72 for n = 16, 1.85 for n = 32), then declines slowly; more domains push the threshold up, because the NICs stay the bottleneck longer. The gain over the hierarchical schedule grows with the ratio but shrinks with the domain size.
- **Only two regions of the map correspond to hardware that exists**: H100 servers with 400 Gb/s NICs (n = 8, ratio 0.84, dashed line), where the hierarchical schedule is already optimal, and NVL72-sized domains with 400 or 800 Gb/s NICs (n = 72, ratio 4 to 8; the n = 32 panel is the closest one drawn), where the gain over ForestColl is about 1.9 and the gain over the hierarchical schedule is 2–5%.

  The large gains over the hierarchical schedule in the lower left panels (small domains at high ratios) would need NICs far faster than NVLink allows today.
- **All of this rests on idealized links.** The next section uses measured costs.

## Several domains with measured costs

### Motivation

The previous section counts one byte on the wire per byte of data. Measurements on this server show that this is not true. A link also carries headers, write responses and read requests; a multicast store and a load-reduce carry more of these than a plain store; and a link direction delivers 420 GB/s of raw bytes, not the rated 478.

These differences work against multimem, so the gains of the previous section could shrink or vanish. This section repeats the predictions with the wire cost that was measured. The cost model is the packet cost model built in `~/nccl/experiments`; nothing else is used for NVLink.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed predictions**; NVLink costs measured on this server; NIC efficiency assumed |
| **Controlled independent variable 1** | **NIC line rate per GPU: 400 Gb/s and 800 Gb/s.** What matters is the ratio ρ = n·b/B of NIC to NVLink bandwidth (0.88 and 1.75 here). 400 Gb/s is what H100 servers are sold with, to my knowledge. 800 Gb/s is not an H100 configuration and is included only to show what a larger ratio does |
| **Controlled independent variable 2** | **Number of H100 servers m = 2, 4, 8** |
| Not a variable | ForestColl's number of trees per root. It is a result of the optimization, reported as the shares of the trees in section [The schedules as trees](#the-schedules-as-trees) |
| NVLink cost model | The packet cost model (under Method); ceiling 420 GB/s of raw bytes per direction |
| NIC | b = 92% of line rate (46 and 92 GB/s), an assumption; one byte per byte at each end |
| Scripts | [`run_measured.py`](run_measured.py); costs in [`hyperarc_lp.py`](hyperarc_lp.py) (`COSTS["measured"]`, `portUsage`) |

### Method

**1. The wire cost of each collective, per direction.** The packet cost model of `~/nccl/experiments/h100x4/nvls/rca/multimem_contention` gives the bytes a GPU sends and receives for each byte of payload, S being the payload per GPU and N the number of GPUs.

Its parameters: η = 0.125 (16 header bytes per 128 data bytes), α = 0.125 (one write response per multicast packet), ρ_own = 0.25 (a GPU's own read requests, per byte it reads), ρ_switch (read requests the switch sends to a GPU: 0.154 for a reduce-scatter alone, 0.231 inside an AllReduce), r_st = 0.009 and r_ld = 0.021 (small responses).

| Collective and implementation | Direction | Wire bytes per payload byte | N = 8 | N = 4 | Measured, N = 8 / N = 4 |
|---|---|---|---|---|---|
| AllGather by multicast store | sent | (1 + η)/N + α | 0.266 | 0.406 | not read / 0.406 |
| | received | 1 + η + r_st | 1.134 | 1.134 | not read / 1.134 |
| ReduceScatter by load-reduce | sent | ρ_own/N + 1 + η | 1.156 | 1.188 | 1.156 / 1.187 |
| | received | ρ_switch + (1 + η)/N + r_ld, with ρ_switch = 0.154 | 0.316 | 0.456 | 0.311 / 0.456 |
| AllReduce by both (two-shot) | sent | (1 + η + ρ_own)/N + 1 + η + α | 1.422 | 1.594 | 1.421 / 1.594 |
| | received | 1 + η + ρ_switch + (1 + η)/N + r_st + r_ld, with ρ_switch = 0.231 | 1.527 | 1.667 | 1.522 / 1.667 |
| AllReduce by plain transfers (ring) | sent and received | 1.14 × 2(N − 1)/N | 1.995 | 1.710 | 1.996 and 1.992 / not read |

The speed of a collective is 420 GB/s divided by its larger direction. For the two-shot AllReduce on 8 GPUs that is 420 ÷ 1.527 = 275.1 GB/s (measured: 276.2); on 4 GPUs 420 ÷ 1.667 = 251.9 (measured: 251.9).

For plain transfers on 8 GPUs it is 420 ÷ 1.995 = 210.5 (measured for NCCL's Ring: 207.7). "Measured" bytes are packet counters from the 4-GPU and 8-GPU reports in `~/nccl/experiments`; "not read" means I did not take that number from the reports.

**2. How the program uses it.** The trees of a synthesized schedule are not whole collectives: one tree may contain a single multicast store by one GPU, a NIC transfer, and nothing else. The program therefore needs the cost of one operation, and gets it by splitting the formulas above into two kinds of terms:

- terms with 1/N are caused by a GPU's *own* operation: sending its data in a multicast store ((1 + η) per byte), or receiving the sum and sending its read requests in a load-reduce ((1 + η) received and ρ_own sent per byte);
- terms without 1/N are caused by *every* operation on the team, the GPU's own included: receiving a multicast store and acknowledging it ((1 + η + r_st) received and α sent per byte), or being read by a load-reduce ((1 + η) sent and ρ_switch + r_ld received per byte, with ρ_switch = 0.231).

When every GPU issues one multicast store and one load-reduce of S/N bytes on the same team, each GPU is charged the first kind once and the second kind N times, which gives back the AllReduce row of the table exactly.

A plain NVLink transfer is charged 1.14 at both ends, and a NIC transfer 1 at both ends. The program's limit for each NVLink port direction is: the sum of these charges over all operations of all trees ≤ 420 GB/s.

**3. Predictions.** For each system the program is solved without multimem (ForestColl) and with multimem as H100 behaves. The hierarchical schedule's speed is the smaller of the one-server optimum under the same costs and the NIC limit m·n·b ÷ (2(m − 1)).

**4. Check against a known weakness.** [Plan 02](../multicast_teams/README.md) found that plain NVLink stores mixed with load-reduce run far below this cost model. The program is therefore solved again with plain NVLink transfers forbidden, to see whether the predictions rely on that mix.

Run on 2026-12-09, 18:10 UTC, CPU only. An earlier run of this section (2026-12-04) used nine coefficients read from raw link counters instead of the packet model; the gains with the packet model differ from those by at most 0.003 (`results/2026-12-09/packet_model.jsonl` has the comparison).

### Results

![Predicted AllReduce speed for ForestColl, the hierarchical schedule and the multimem-aware optimum, measured costs](results/2026-12-09/figures/measured_cost.png)

Each panel represents one server count. The bars compare predicted GB/s for the three approaches at each NIC rate under the packet model.

Predicted AllReduce algBW (GB/s):

| H100 servers | NIC per GPU | Exists today | ForestColl | Hierarchical schedule | Multimem-aware optimum | Same without plain NVLink transfers | Gain over ForestColl | Gain over hierarchical |
|---|---|---|---|---|---|---|---|---|
| 2 | 400 Gb/s | yes | 221.0 | 278.1 | 285.9 | 284.0 | 1.29 | 1.03 |
| 2 | 800 Gb/s | not with H100 | 245.6 | 278.1 | 314.1 | 314.1 | 1.28 | 1.13 |
| 4 | 400 Gb/s | yes | 213.9 | 245.3 | 245.3 | 245.3 | 1.15 | 1.00 |
| 4 | 800 Gb/s | not with H100 | 237.6 | 278.1 | 304.0 | 304.0 | 1.28 | 1.09 |
| 8 | 400 Gb/s | yes | 210.3 | 210.3 | 210.3 | 210.3 | 1.00 | 1.00 |
| 8 | 800 Gb/s | not with H100 | 233.9 | 278.1 | 298.3 | 297.9 | 1.28 | 1.07 |

One server, for reference: the program's optimum is 278.1 GB/s on 8 GPUs (pure two-shot: 275.1) and 210.5 GB/s with plain transfers only.

**The trees under measured costs, next to the trees under idealized costs** (2 H100 servers; stored trees of section [The schedules as trees](#the-schedules-as-trees); wire bytes are per data byte the tree carries):

| Schedule | NIC | Costs | Broadcast trees: share, and what the tree is | Reduction trees | NVLink out / in / NIC load at the optimum | Speed (GB/s) |
|---|---|---|---|---|---|---|
| Multimem-aware optimum | 400 Gb/s | idealized | 100% hierarchical tree (out 2, in 16, NIC 1) | 100% hierarchical (out 16, in 2, NIC 1) | 450 of 478 / 450 of 478 / 50 of 50 | 400.0 |
| Multimem-aware optimum | 400 Gb/s | measured | 87.9% hierarchical (out 4.25, in 18.14, NIC 1); 8.0% plain NVLink stores in both servers (out 15.96, in 15.96, NIC 1); 4.1% NIC transfers only (NIC 15) | 100% hierarchical (out 18.50, in 6.28, NIC 1) | 420 of 420 / 420 of 420 / 46 of 46 | 285.9 |
| Multimem-aware optimum | 800 Gb/s | idealized | 94.4% hierarchical; 5.6% NIC only | 94.4% hierarchical; 5.6% NIC only | 478 of 478 / 478 of 478 / 100 of 100 | 449.9 |
| Multimem-aware optimum | 800 Gb/s | measured | 84.6% hierarchical; 15.4% NIC only | 96.2% hierarchical; 3.8% NIC only | 420 of 420 / 420 of 420 / 92 of 92 | 314.1 |
| ForestColl | 800 Gb/s | idealized | 54.4% plain NVLink in both servers (out 14, in 14, NIC 1); 45.6% plain NVLink in the root's server and NIC to each GPU of the other (out 7, in 7, NIC 8) | 100% plain NVLink in both servers | 478 of 478 / 478 of 478 / 100 of 100 | 308.3 |
| ForestColl | 800 Gb/s | measured | 71.5% plain NVLink in both servers (out 15.96, in 15.96, NIC 1); 28.5% NIC only (NIC 15) | 100% plain NVLink in both servers | 420 of 420 / 420 of 420 / 92 of 92 | 245.6 |

**How the tree of NIC transfers only is executed** (broadcast tree 3 of the multimem-aware optimum with 400 Gb/s NICs; it carries 4.1% of each root's slice). It is an ordinary relay over the scale-out network, with no multimem and no NVLink. For the root GPU 0 of server A (A0), the stored tree is, step by step:

| Step | Transfers over the NICs (sender → receivers) |
|---|---|
| 1 | A0 → B0, B5 |
| 2 | B5 → A5, A7 |
| 3 | A5 → B2, B7; A7 → B6 |
| 4 | B7 → A3, A4, A6; B6 → A1 |
| 5 | A3 → B1; A1 → B4 |
| 6 | B4 → A2 |
| 7 | A2 → B3 |

A GPU can forward only data it has received, which gives the order of the steps. The data is sent as a stream of chunks, so all 15 transfers are active at the same time on different chunks. Every transfer goes from one server to the other.

In the drawing of this tree each transfer is one line through the network band, which makes that drawing crowded; the page version of this report draws every tree a second time by steps. The reduction counterpart runs the same kind of tree inward: the GPUs farthest from the root send first, and every GPU adds what it receives to its own data before passing the sum on.

### Interpretation

- **The cost model reproduces the one-server measurements**: two-shot 275.1 GB/s predicted against 276.2 measured on 8 GPUs, 251.9 against 251.9 on 4 GPUs, and plain transfers 210.5 against 207.7. The parameters, measured on 4 GPUs, also give the packet counts measured on 8 GPUs.
- **For H100 servers as they exist, with 400 Gb/s NICs, the predicted gain over ForestColl without pruning is 1.29 on 2 servers, 1.15 on 4 and none on 8**, where the NICs are the bottleneck.

  The section on [pruning](#forestcolls-trees-with-in-switch-pruning) gives the gain over pruned trees, which can be much smaller. With idealized costs the gain on 2 servers was 1.42; multimem's control packets cost part of it.
- **The gain over the hand-designed hierarchical schedule is at most 3% for those systems.** At twice the NIC speed, which H100 does not have, it would be 7–13%.
- **Why the trees change, 1: NVLink becomes the scarce port.** With idealized costs the hierarchical tree pair puts 18 bytes on each NVLink direction per data byte, against a ceiling of 478.

  With measured costs it puts 22.75 on the outgoing and 24.42 on the incoming direction, against a ceiling of 420. NVLink can therefore carry 35% less data through these trees (478 ÷ 18 = 26.6 against 420 ÷ 24.42 = 17.2 GB/s per root), while a NIC loses only 8% (the assumed 92%).

  The optimum answers by moving data from NVLink to the NICs: with 800 Gb/s NICs the share on trees of NIC transfers only grows from 5.6% to 15.4% of the broadcast data. With 400 Gb/s NICs the idealized system is limited by the NICs alone (NVLink at 450 of 478) and needs one tree; under measured costs NVLink is full too, and the optimum starts to mix trees.
- **Why the trees change, 2: the two directions of a port are no longer loaded equally.** With idealized costs a broadcast tree (out 2, in 16) and a reduction tree (out 16, in 2) are mirror images, so the two directions fill up together and the same split serves both.

  With measured costs the broadcast tree costs out 4.25 and in 18.14, and the reduction tree out 18.50 and in 6.28: write responses and read requests add to the direction that carries no data.

  The incoming direction is now the fuller one (24.42 against 22.75), and the broadcast tree is its main user. So the optimum removes mostly broadcast data from NVLink (15.4%) and little reduction data (3.8%), until outgoing and incoming are equally full (21.39 wire bytes per data byte of a root on each).
- **Why the trees change, 3: a tree of plain NVLink stores appears with 400 Gb/s NICs.** To relieve the incoming direction when the NICs are already full, the optimum sends 8.0% of the broadcast data through plain stores, which load incoming less than a multicast store does (15.96 against 18.14) and use the outgoing direction, which has room.

  This is the mix of plain NVLink traffic with multimem that hardware tests showed the cost model gets wrong. Without it the predicted speed is 284.0 instead of 285.9 GB/s, so nothing depends on it, but that tree should not be trusted.
- **What does not change: ForestColl's second tree only looks different.** Under idealized costs the stored second tree uses plain NVLink in the root's server and NICs into the other server (out 7, in 7, NIC 8); under measured costs it is a tree of NIC transfers only (NIC 15).

  The first is exactly the average of the main tree (14, 14, 1) and the NIC-only tree (0, 0, 15), so the two mixes load every port identically and the solver may return either. The real change is the same as for the multimem-aware optimum: more data on the NICs (NIC uses per data byte of a root rise from 5.19 to 5.99).
- **In every row all three kinds of port are full at the optimum**, except the idealized 400 Gb/s case. That is what the optimization does: it mixes tree shapes until no port has room left.
- **Why the gain over ForestColl shrinks.** Per data byte, a multimem tree pair needs 18 NVLink bytes against 28 for plain transfers with idealized costs, a ratio of 1.56. With measured costs it is 24.42 against 31.92, a ratio of 1.31: the control packets of multimem take back part of its advantage.
- **Local point-to-point delivery matters in two systems.** Without it the prediction falls by at most 1.9 GB/s, enough to remove the small advantage over the symmetric refit.
- **Limits of the cost model.** Its parameters were measured on 4 GPUs. ρ_switch depends on what else runs (0.154 for a reduce-scatter alone, 0.231 inside an AllReduce); the program uses 0.231 for every load-reduce, which overcharges schedules in which load-reduce carries much more data than multicast store.

  Raw bytes that appear in no packet counter (0.076 sent and 0.012 received per payload byte in an AllReduce) are not charged; including them lowers the gain over ForestColl by 0.01–0.03.
- **Not validated:** real NIC efficiency, and NIC traffic at full rate alongside multimem. Both need multi-server hardware.

## ForestColl's trees with in-switch pruning

### Motivation

The ForestColl paper already has an answer for switches that can compute (its section 5.6): build the trees as usual, then prune them. Where a tree sends the same data through a switch to several GPUs, keep one transfer and let the switch fan it out. The paper describes this step, but the released code does not contain it.

If pruning recovered the gain predicted above, there would be no reason to put multimem into the optimization: ForestColl plus a post-processing step would be enough. This is the central question of the whole study, so it is tested with ForestColl's actual trees.

The answer can depend on how many trees per root ForestColl builds. The paper says that when the best number is too large, it tries numbers below 10 and keeps the fastest. A comparison with only one number could make ForestColl look weaker than it is.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed**: ForestColl's actual trees, evaluated in the port-cost model |
| **Controlled independent variable 1** | **Trees per root: 1 to 10, and the number ForestColl's search finds** |
| **Controlled independent variable 2** | **Pruning: none; as in section 5.6 of the paper; a stronger version that is not in the paper** |
| Systems | 2 and 4 H100 servers; 8 + 7, 8 + 6 and 8 + 4 GPUs; NICs of 400 and 800 Gb/s per GPU (800 Gb/s does not exist for H100) |
| Costs | Equal servers: idealized (b = 50, 100) and measured (b = 46, 92). Unequal servers: idealized only |
| Both halves of the AllReduce | Run at the same time, so their loads add up on every port |
| Scripts | [`run_pruning.py`](run_pruning.py), [`summarize_pruning.py`](summarize_pruning.py) |

### Method

1. Give each system to ForestColl's unmodified `optimal_pipeline_spanning_trees` with a fixed number of trees per root, or with its own search. With measured costs, the NVLink capacity is 420 ÷ 1.14, because a plain transfer costs 1.14 wire bytes per byte.
2. Prune each tree as the paper describes. Where a tree sends through one NVSwitch more than once, replace these transfers by one multicast store.

   On H100 it writes the whole server, the sender included. A single transfer through a switch stays a plain transfer.
3. Reverse the trees for ReduceScatter, with load-reduce in place of multicast. Add up the wire bytes of both halves on every port.

   The busiest port gives the speed. The script also checks that every tree still reaches every GPU.
4. Choose the number of trees per root in two ways. *Before pruning*: the number below 10 whose unpruned trees are fastest, as the paper does.

   *After pruning*: the number, out of all tried, that is fastest once pruned. The second way is better for ForestColl, but it is not in the paper.
5. The stronger version of pruning also removes every NIC transfer into a server that a multicast of the same tree already writes.

ForestColl's trees could depend on Python's hash seed. Three seeds gave the same speeds on 2 equal servers; the other systems were run with one seed.

### Results

![ForestColl with and without pruning, the hierarchical schedule and the multimem-aware optimum](results/2026-12-16/figures/pruning.png)

Predicted AllReduce algBW (GB/s); the number of trees per root is in parentheses:

| System, NIC per GPU | Costs | ForestColl | + pruning, count chosen before pruning (trees per root) | + pruning, count chosen after pruning (trees per root) | Hierarchical schedule | Multimem-aware optimum | Optimum ÷ pruned, chosen before | Optimum ÷ pruned, chosen after |
|---|---|---|---|---|---|---|---|---|
| 8 + 8 GPUs, 400 Gb/s | measured | 221.0 | 220.8 (3) | 275.1 (1) | 278.1 | 285.9 | 1.29 | 1.04 |
| 8 + 8 GPUs, 800 Gb/s | measured | 245.6 | 245.3 (1) | 245.6 (729) | 278.1 | 314.1 | 1.28 | 1.28 |
| 8 + 8 + 8 + 8 GPUs, 400 Gb/s | measured | 213.9 | 214.7 (7) | 245.3 (1) | 245.3 | 245.3 | 1.14 | 1.00 |
| 8 + 8 + 8 + 8 GPUs, 800 Gb/s | measured | 237.6 | 237.4 (5) | 245.3 (1) | 278.1 | 304.0 | 1.28 | 1.24 |
| 8 + 8 GPUs, 400 Gb/s | idealized | 281.6 | 285.7 (5) | 400.0 (1) | 400.0 | 400.0 | 1.40 | 1.00 |
| 8 + 8 GPUs, 800 Gb/s | idealized | 308.3 | 307.7 (5) | 400.0 (1) | 424.9 | 449.9 | 1.46 | 1.12 |
| 8 + 7 GPUs, 400 Gb/s | idealized | 282.9 | 291.7 (7) | 312.5 (5) | — | 350.0 | 1.20 | 1.12 |
| 8 + 7 GPUs, 800 Gb/s | idealized | 309.6 | 312.5 (5) | 375.0 (1) | — | 445.3 | 1.42 | 1.19 |
| 8 + 6 GPUs, 400 Gb/s | idealized | 262.5 | 262.5 (3) | 262.5 (3) | — | 300.0 | 1.14 | 1.14 |
| 8 + 6 GPUs, 800 Gb/s | idealized | 311.2 | 311.1 (4) | 350.0 (1) | — | 440.2 | 1.41 | 1.26 |
| 8 + 4 GPUs, 400 Gb/s | idealized | 150.0 | 150.0 (1) | 150.0 (1) | — | 200.0 | 1.33 | 1.33 |
| 8 + 4 GPUs, 800 Gb/s | idealized | 300.0 | 300.0 (1) | 300.0 (1) | — | 386.8 | 1.29 | 1.29 |
| 8 + 8 + 8 + 8 GPUs, 400 Gb/s | idealized | 266.7 | 266.7 (1) | 266.7 (1) | 266.7 | 266.7 | 1.00 | 1.00 |
| 8 + 8 + 8 + 8 GPUs, 800 Gb/s | idealized | 298.3 | 300.0 (3) | 320.0 (1) | 424.9 | 435.4 | 1.45 | 1.36 |

### Interpretation

- **Pruned ForestColl can come close to the optimum on real H100 servers.** With 400 Gb/s NICs and measured costs, one tree per root plus pruning reaches 275.1 GB/s on 2 servers, against 285.9 for the optimum (1.04), and equals the optimum on 4 servers (245.3). Against this schedule, most of the gain over unpruned ForestColl (1.29 and 1.15) disappears.
- **The paper's own way of choosing the number of trees does not find that schedule.** It picks the number that is fastest before pruning: 3 trees per root on 2 servers and 7 on 4. After pruning these reach 220.8 and 214.7 GB/s, so the gain stays at 1.29 and 1.14. On 2 servers one tree per root is the slowest choice before pruning and the fastest after it.
- **Why more trees per root make pruning useless.** ForestColl adds trees to use spare NIC bandwidth, so that NVLink and NICs are full at the same time.

  Pruning then frees NVLink only. The NICs stay full, and the speed does not change. With one tree per root, some NIC bandwidth is left, and pruning helps.
- **Whether one tree per root works depends on the system.** It equals the optimum with 400 Gb/s NICs and idealized costs. With 800 Gb/s NICs, or on unequal servers, the optimum is 1.12 to 1.36 times as fast as the best pruned schedule. ForestColl chooses the trees without knowing about multimem, so it cannot know which shape prunes well.
- **Stronger pruning leads to the hierarchical schedule.** On 2 equal servers, removing the extra NIC transfers leaves one NIC transfer and two multicasts per tree, which are the hierarchical schedule's trees. But the remaining transfers fall on a few NICs, so the speed improves only if they are also spread evenly. Choosing them evenly is a new optimization step, no longer only pruning.
- **The two halves must overlap.** If the AllGather starts only after the ReduceScatter has finished, pruning never helps: on H100 the pruned schedule then falls to 239.0 GB/s with idealized costs (earlier run, [`forestcoll_prune.py`](forestcoll_prune.py)).

## Joint Planning followed by multimem pruning

### Motivation

The tree-count sweep starts from ForestColl’s broadcast trees and reverses them for reduction. Joint Planning can choose different trees and shares for the two directions. Equal ordinary throughput alone does not tell us how well those trees will prune.

Does pruning an optimal ordinary joint plan free the limiting resource? If its NICs are already full, changing only local transfers cannot help. A second test allows a new division of data among the existing trees to isolate that effect.

### Setup

| Variable | Setting |
|---|---|
| **Planning decision** | Ordinary Joint Planning, pruning with fixed shares, or pruning and refitting shares on retained trees |
| **Ordinary optimum** | Solver allocation and a symmetric allocation averaging it with its direction-reversed copy |
| **Topology** | 2, 4 or 8 equal servers with eight H100 GPUs each, full network, 400 Gb/s or hypothetical 800 Gb/s per GPU |
| Cost and execution | Measured packet model, NVLink 420 GB/s per direction, NIC 92% of line rate, concurrent reduction and broadcast on separate chunks |
| Environment | CPU only, brev-4ieq2eav4, x86_64, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 |

### Method

1. Build two ordinary trees rooted at GPU 0 of server A. In the first, A0 sends to GPU 0 of each other server, then each server’s GPU 0 sends to its seven peers. In the second, A0 sends to the same remote leaders, then B0 serves the other GPUs on A and A0 serves all remaining remote GPUs via NICs.
2. Reverse the paths for reduction. Shift both server and GPU indices cyclically for every root. Optimize broadcast and reduction shares independently under the same port limits, using the ordinary costs and equal total rates for both phases.
3. Check the resulting speed against the unrestricted ordinary linear program. Also average the plan with its direction-reversed copy, a second ordinary optimum that can retain more routes in each phase.
4. Apply E1.5 pruning separately to each phase’s positive-share trees. In the first tree, each local fan-out becomes one multicast and the reverse becomes one load-reduce, leaving the NIC-only tree unchanged. Keep all NIC transfers and shares, then sum the loads across all roots on each port.
5. As a separate optimization, refit the shares on those retained trees using the pruned costs. No new paths are allowed. Compare with the integrated rates from E1.4. [Code](run_joint_pruning.py) · [Records including trees, shares and loads](results/2026-12-24/joint_pruning.jsonl)

**Why two tree shapes suffice before pruning.** An ordinary tree on N GPUs uses N − 1 transfers. At least m − 1 cross servers. After balancing over roots, the total cost depends only on the number of NIC transfers, since each other transfer costs 1.14 NVLink wire bytes per byte at each end.

Mixing trees with the minimum and maximum NIC counts realizes every intermediate average. This reasoning applies to ordinary costs on this full, uniform network. Pruning can distinguish other tree shapes with the same original cost.

### Results

![Predicted throughput after pruning joint plans](results/2026-12-24/figures/joint_pruning.png)

Each group shows one server count, with bar height giving payload bytes per GPU divided by modeled time in GB/s. Blue keeps shares fixed, green and purple refit shares for the solver and symmetric plans, and orange shows integrated optimization. The right panel is hypothetical for H100.

**[Model] Measured packet costs.** All rates in GB/s. The final column is 100 × (integrated ÷ symmetric refit − 1), computed before rounding.

| Servers | NIC per GPU | Ordinary joint | Fixed after pruning | Refit solver trees | Refit symmetric trees | Integrated | Gain over symmetric refit |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | 400 Gb/s | 221.0 | 221.0 | 284.0 | 284.0 | 285.9 | 0.65% |
| 4 | 400 Gb/s | 213.9 | 213.9 | 245.3 | 245.3 | 245.3 | 0% |
| 8 | 400 Gb/s | 210.3 | 210.3 | 210.3 | 210.3 | 210.3 | 0% |
| 2 | 800 Gb/s hypothetical | 245.6 | 245.6 | 306.8 | 314.1 | 314.1 | 0% |
| 4 | 800 Gb/s hypothetical | 237.6 | 237.6 | 302.9 | 304.0 | 304.0 | 0% |
| 8 | 800 Gb/s hypothetical | 233.9 | 233.9 | 297.9 | 297.9 | 298.3 | 0.14% |

### Interpretation

- **Fixed shares give no speedup in these six cases.** The ordinary allocations reach the network-only limit or the combined NIC and NVLink capacity limit. Both require full NIC use. Preserving NIC bytes per payload byte leaves that limit unchanged for any ordinary optimum here.
- **Refitting moves traffic back to NVLink.** On two servers at 400 Gb/s, the solver sends 9.50% of broadcast data via NIC-only trees. Pruning leaves NIC utilization at 100% while incoming NVLink use falls to 74.7%. Refitting cuts the NIC-only share to 4.22%, with all reduction data on the local tree.
- **Equivalent ordinary plans can differ after refitting.** On two servers with hypothetical 800 Gb/s NICs, the solver retains a NIC-only tree only for broadcast. The symmetric plan retains one for reduction too, raising the refit result from 306.8 to 314.1 GB/s.

### Limits

Refitting uses multimem costs to optimize shares, making it a stronger baseline than pruning alone. These are constructions for a uniform network with divisible traffic, not GPU timings or an exhaustive search over pruned plans. The model omits startup and dependence costs of NIC relays.

## Joint refit with both tree versions and an exact packet-model bound

### Motivation

F keeps only the routes already used in each direction. G allows their reverses but both methods can discard the original local point-to-point sends. Can retaining both versions eliminate the remaining gap without searching for new routes?

### Setup

| Variable | Setting |
|---|---|
| **Tree versions available in each phase** | G uses pruned routes and their reverses. J also keeps the point-to-point versions. |
| Topology | 2, 4 or 8 equal servers, 8 GPUs each, fully connected network without internal bottlenecks |
| Capacities per GPU per direction | NVLink 420 GB/s, NIC 46 or 92 GB/s effective at 400 or hypothetical 800 Gb/s |
| Operations | E1.11 packet costs, whole-server multicast and load-reduce including issuer, point-to-point local and network sends |
| Execution model | Fractional tree packing, overlapped reduction and broadcast, independently limited ports, no startup costs |

### Method

**[Model]** J chooses nonnegative rates for three trees per direction. The two phases process the same total amount. Each root can divide the result differently for broadcast than it did for reduction.

1. Send from the root to a leader on each other server. Each leader, including the root, multicasts locally.
2. Keep the same network sends but use separate sends to each local peer.
3. Use only NICs. Send to every remote GPU and use a remote leader to reach the root’s local peers.

Reverse paths for reduction, replacing multicast by load-reduce. Rotate each template across all roots by cyclic shifts of server and GPU indices. Pipeline reductions and broadcasts of different pieces subject to port budgets.

**Bound for all allowed trees.** For one byte and one phase let K, L and H count network sends, local sends and switch operations. Orient the tree outward for counting, reversing reduction paths while retaining reduction costs.

With m servers of n = 8 GPUs and N = mn, cuts around non-root servers require K ≥ m − 1. Cuts around non-root GPUs require K + L + (n − 1)H ≥ N − 1 because a group operation helps at most n − 1 other GPUs.

Give outgoing NVLink, incoming NVLink and NIC sends nonnegative prices α, β and γ per wire byte. The aggregate number of NIC receives equals the number of sends.

One local send costs P = 1.14(α + β). A multicast costs S_B = 2.125α + 9.072β and a load-reduce costs S_R = 9.250α + 3.141β.

After m − 1 mandatory network sends, at least N − m peer deliveries remain. For phase d, the remaining cost is at least (N − m) times the least unit price. Thus every tree costs at least C_d = (m − 1)γ + (N − m) min{γ, P, S_d / (n − 1)}.

Dividing total priced capacity by the minimum price per byte gives R ≤ N[B(α + β) + bγ] / (C_B + C_R) whenever the denominator is positive. Here B and b are the effective NVLink and NIC bandwidths per direction. Setting both NVLink prices to zero gives the network cut bound.

**Tightness**

Each choice inside the minimum has a corresponding complete tree above. Rotating equally over roots makes each port carry 1/N of the aggregate load of its kind. Thus feasible aggregate rates give feasible individual port loads.

The price bound normalized to C_B + C_R = 1 is the dual of the six-rate program.

[certify_refit.py](certify_refit.py) also checks equality directly with fractions. It verifies nonnegative prices, the minimum tree cost in each phase, feasible rates, balanced totals and equality with priced capacity.

The per-root replay checks the operation costs against E1.11. See [the worked certificate](ForestColl-01-Phase-Walkthrough.html#certificate) and [exact records](results/2026-12-27/refit_certificates.jsonl).

### Results

**[Model]** Packet costs, eight H100 GPUs per server, predicted AllReduce throughput in GB/s. I is the saved integrated flow bound. J and the independent upper bound agree as exact fractions.

An asterisk marks hypothetical 800 Gb/s NICs.

| Servers | NIC per GPU | G | J | I | Upper bound |
|---:|---:|---:|---:|---:|---:|
| 2 | 400 Gb/s | 284.028 | 285.867 | 285.867 | 285.867 |
| 4 | 400 Gb/s | 245.333 | 245.333 | 245.333 | 245.333 |
| 8 | 400 Gb/s | 210.286 | 210.286 | 210.286 | 210.286 |
| 2 | 800 Gb/s * | 314.103 | 314.103 | 314.103 | 314.103 |
| 4 | 800 Gb/s * | 303.971 | 303.971 | 303.971 | 303.971 |
| 8 | 800 Gb/s * | 297.898 | 298.306 | 298.306 | 298.306 |

![One optimal allocation for each phase on the six regular systems](results/2026-12-27/figures/refit_shares.png)

Each bar represents one complete block. Different optimal allocations can tie when only the network limits throughput.

### Interpretation

- **Keeping the unpruned version closes both gaps.** On two servers at 400 Gb/s, 7.96% of broadcast uses point-to-point local sends. On eight servers at hypothetical 800 Gb/s, 1.82% does so.
- **J and I attain the same model optimum in all six cases.** Extra tree search cannot improve this bound. This conclusion depends on equal domains, whole-server groups and the fractional two-phase model. It does not establish kernel performance or a theorem for arbitrary hypergraphs.


## Certifying a produced collective

### Motivation

A flow bound alone does not tell a GPU what to send. A tree search may also finish with only a subset of the useful routes. To certify an actual result, we need to verify its data dependencies, resource use and equality to a bound valid for every competing plan.

### Setup

| Variable | Setting |
|---|---|
| **Collective** | One-source broadcast, AllGather, ReduceScatter or AllReduce |
| Packet model | 2, 4 or 8 equal H100 servers, 8 GPUs each, full network, 420 GB/s NVLink and effective NIC rates of 46 or 92 GB/s per GPU per direction |
| Additional inputs | Two saved regular packet-model AllReduce exports and the five-node instance with overlapping groups |
| Execution | CPU only, exact rational rates, no startup or synchronization delays |

### Method

1. Generate a schedule of ordered transfers, including the issuer for each multicast or load-reduce. For simultaneous roots, apply all cyclic shifts of the server and GPU indices.
2. Replay every stream. Check that senders have data, partial sums cover each contribution once, and all destinations receive the result. Recalculate the traffic on each port from the steps.
3. For single-source broadcast, check both source cuts below. For simultaneous roots, check the port prices against the minimum cost per byte. For arbitrary multicast groups, check the minimum price over complete deliveries using a shortest path through sets of informed GPUs.
4. For each saved AllReduce export, first score its normalized proportions. Then refit only the listed routes and check whether they can achieve the optimum.

**Single-source proof.** Write L = B/a, where B is NVLink bandwidth and a is the local point-to-point wire cost. Sending any byte from the source costs at least a on its local output or one on its NIC. All bytes must also leave its server if another server exists.

Thus throughput is at most min(L + b, nb) for n GPUs per server, with effective NIC capacity b per GPU. Send n streams of rate t = min(b, L/(n−1)). Each GPU forwards one stream to the next server.

On each remote server, distribute each stream around a local chain starting at its receiving GPU.

On the source server, distribute streams 1 to n−1 by a chain starting at the source. Stream 0 goes directly to the next server. Each peer on the last server returns stream 0 to its counterpart on the source server.

Each local port carries at most (n−1)t payload bytes per second. Use spare NIC capacity for an additional chain of rate b−t. The achieved sum nt + b−t equals the upper bound.

[The verifier and proof guide](OPTIMIZER.md) covers the other collectives and the exact data format.

### Results

**[Model] Predicted throughput in GB/s.** A star marks hypothetical 800 Gb/s NICs on H100. Each cell gives the rate of an emitted schedule that exactly matches its bound before rounding. Broadcast counts one source message, AllGather counts the assembled array and the reduction collectives count one GPU’s input array.

| Servers | NIC per GPU | Broadcast | AllGather | ReduceScatter | AllReduce |
|---:|---:|---:|---:|---:|---:|
| 2 | 400 Gb/s | 368.000 | 442.049 | 442.049 | 285.867 |
| 4 | 400 Gb/s | 368.000 | 427.789 | 427.789 | 245.333 |
| 8 | 400 Gb/s | 368.000 | 420.571 | 420.571 | 210.286 |
| 2 | 800 Gb/s * | 460.421 | 491.116 | 491.116 | 314.103 |
| 4 | 800 Gb/s * | 460.421 | 475.273 | 475.273 | 303.971 |
| 8 | 800 Gb/s * | 460.421 | 467.729 | 467.729 | 298.306 |

![Constructed broadcast streams and total throughput](results/2026-12-27/figures/broadcast_streams.png)

The horizontal axis is broadcast payload per second in GB/s, with one row per NIC speed per GPU. Green segments show distinct streams, and the orange segment shows the extra NIC-only chain. The total at right counts the original message once.

### Interpretation

- **All 24 schedules reached matching bounds.** The [saved certificates](results/2026-12-27/optimal/index.json) use exact rates and can be replayed with `multimem_optimal.py verify`.
- **The original routes suffice in both saved two-server AllReduce exports.** Exact rates on those routes reach 285.867 and 314.103 GB/s. Normalizing the saved decimal shares alone leaves relative gaps below 2 × 10⁻¹⁶.
- **The five-node cut remains loose.** The exact forwarding schedule reaches 1.5 units/s against a cut of 2 units/s. The price check covers all complete deliveries in the specified graph.
- **The certificates concern the model.** They assume independent ports, arbitrarily divisible streams and no coding across buffer positions. They cannot certify GPU kernel speed or finite-message latency.

## AllReduce throughput against all ten references

### Motivation

A solver might report a limit even when its output lacks a transfer or overloads a GPU. Check the instructions it produced for every root. A feasible rate equal to the upper bound proves the schedule is optimal for this model.

The practical question for the optimizer is how much that guarantee changes throughput. Compare the emitted schedules against the original integrated search, the refits and simpler baselines under the same port limits.

### Setup

| Variable | Settings |
|---|---|
| **AllReduce method** | Exact optimizer and methods A–J below |
| **Network** | 2, 4 or 8 equal servers, eight GPUs each, 400 or hypothetical 800 Gb/s NIC per GPU, full connectivity |
| Packet costs | 420 GB/s NVLink and 46 or 92 GB/s effective NIC bandwidth per direction per GPU, whole-server teams |
| Workload | Equal payload per GPU and equal root shares, fractional pieces, steady state, one deterministic input per case |
| ForestColl | Hash seed 0, ten fixed counts and automatic search per network |
| Original integrated search | Up to 200 iterations, 120 seconds per search for a cheaper tree, one run per network |
| Execution | CPU only. No GPU kernels, warm-up or averaging over executions |

### Method

1. Generate the eleven ForestColl candidates on each network. The automatic result gives A. C selects among counts 1–9 with separate sends, while D selects among all eleven runs after pruning.
2. Use SciPy for bounded integer maximum flows and NetworkX for fractional flows. Check the tree count and every bandwidth field against all 44 overlapping seed-0 records from the two- and four-server experiments.
3. Recompute B and E–G on the joint plans and J on the combined tree set. For H take the smaller of the optimized local rate and the network ceiling. The literal two-shot local rate would be 275.117 GB/s instead of H’s 278.116 GB/s.
4. Run the original integrated search I and the exact optimizer separately. Expand every saved tree across every root. Track one bit per original input to check each sum, then verify that all GPUs receive the completed sum.
5. Normalize the route shares separately in reduction and broadcast. For each GPU port, add its wire bytes per payload byte across both phases. The smallest port capacity divided by its own load gives the replayed rate.
6. Check the replay against the exact price bound and the numerical flow bound. For I, separately check whether its original routes admit exact optimal shares.

On four servers at 400 Gb/s, each server first reduces locally. Three NIC sends carry partial sums to the root and three return the result to the other servers. Each server then multicasts the sum.

Rotating the root over 32 GPUs gives 6/32 = 0.1875 NIC bytes in each direction per payload byte per GPU. The NIC limit is 46/0.1875 = 245.333 GB/s. NVLink can sustain this rate.

### Results

**[Model] AllReduce throughput in GB/s per GPU with packet costs.** The first three columns use 400 Gb/s NICs and the last three use hypothetical 800 Gb/s NICs for H100. Each column heading gives the number of servers and NIC speed per GPU.

| Method | 2 × 400 | 4 × 400 | 8 × 400 | 2 × 800 | 4 × 800 | 8 × 800 |
|---|---:|---:|---:|---:|---:|---:|
| A · ForestColl | 221.025 | 213.895 | 210.286 | 245.558 | 237.637 | 233.865 |
| B · ForestColl + Joint Planning | 221.025 | 213.895 | 210.286 | 245.558 | 237.637 | 233.865 |
| C · ForestColl + Pruning (select before) | 220.800 | 214.667 | 210.286 | 245.333 | 237.419 | 234.182 |
| D · ForestColl + Pruning (select after) | 275.117 | 245.333 | 210.286 | 245.558 | 245.333 | 245.333 |
| E · Joint Planning + Pruning (fixed shares) | 221.025 | 213.895 | 210.286 | 245.558 | 237.637 | 233.865 |
| F · Joint Planning + Pruning (refit shares) | 284.028 | 245.333 | 210.286 | 306.838 | 302.901 | 297.898 |
| G · Joint Planning + Pruning (symmetric refit) | 284.028 | 245.333 | 210.286 | 314.103 | 303.971 | 297.898 |
| H · Hierarchical AllReduce | 278.116 | 245.333 | 210.286 | 278.116 | 278.116 | 278.116 |
| I · Multimem-integrated optimizer | 285.867 | 245.333 | 210.286 | 314.103 | 303.971 | 298.306 |
| J · Joint refit with both tree versions | 285.867 | 245.333 | 210.286 | 314.103 | 303.971 | 298.306 |
| **Exact optimizer · schedule replay** | **285.867** | **245.333** | **210.286** | **314.103** | **303.971** | **298.306** |
| Integrated flow upper bound | 285.867 | 245.333 | 210.286 | 314.103 | 303.971 | 298.306 |

![AllReduce throughput gain of the exact schedule over each reference](results/2026-12-27/figures/comparison.png)

Each cell shows 100 × (exact replay rate ÷ row rate − 1) for one network. Darker cells show larger gains. For example, on two servers with 400 Gb/s NICs, 285.867 GB/s divided by 221.025 GB/s gives a gain of 29.34% over ForestColl.

The [replay records](results/2026-12-27/comparison/replay.jsonl) contain the actual port loads. The [comparison records](results/2026-12-27/comparison/comparison.jsonl) include the exact rate on the search’s original routes and the normalized decimal rate. The full [instructions and saved schedules](OPTIMIZER.md#compare-the-actual-schedules-with-methods-aj) support independent checks.

### Interpretation

- **The exact optimizer reaches the upper bound on all six networks.** Every replay equals its exact certificate and the numerical flow bound agrees within a relative tolerance of 10⁻⁹. The two calculations share the packet cost model.
- **The original integrated search already found sufficient routes in all six runs.** Some tree searches hit their time limit. Keeping the same routes and using exact shares reaches the optimum even in those cases.
- **A broad search adds little once the shares can change.** The exact schedule gains at most 0.65% over G and ties J exactly. Local point-to-point broadcast alongside multicast closes the gaps at two servers with 400 Gb/s and eight with 800 Gb/s NICs.
- **The NICs determine when the simpler methods tie.** At 400 Gb/s, D reaches the minimum possible network load on four and eight servers. On eight servers even A reaches that limit.
- **The results concern steady-state bandwidth.** The simulation omits synchronization and launch time. Hardware contention between local sends and multimem could erase the two small gains over G.

## Greedy construction

### Motivation

The program returns a rate and a capacity for every arc, not a schedule. To run anything, the capacities must be turned into concrete trees. ForestColl does this with a greedy tree-packing algorithm that is guaranteed to succeed for ordinary arcs.

That guarantee is not known to hold for multicast arcs. The experiment extends ForestColl's algorithm to them and checks, system by system, whether it still produces trees that reach the program's rate. If it does, ForestColl's pipeline needs only a small extension; if not, a different construction is needed.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed** |
| **Controlled independent variable** | **System: 1, 2, 4 H100 servers; 2 domains of 16; b = 50–200** |
| Costs | Idealized, H100 behaviour |
| Script | [`hyper_trees.py`](hyper_trees.py) |

### Method

1. Solve the program for the system.
2. Turn capacities into whole numbers of trees, as ForestColl does: choose K trees per root, then give each arc floor(K·c ÷ ((1 − ε)·x)) trees, where c is the arc's capacity and x the rate.

   Try K = 1 to 40 and ε = 0, 0.005, 0.01, 0.02, 0.05 in order, and keep the first pair for which the max-flow condition still holds after rounding. ε > 0 aims slightly below the optimum, so that rounding down does not break the condition.
3. Pack the trees with a modified copy of ForestColl's `BranchingGenerator` (Algorithm 4 of the ForestColl paper):
   - Start one tree per root, holding only the root, with multiplicity K.
   - Grow trees one arc at a time, taking from each arc the largest multiplicity that keeps every unfinished tree completable. That is checked with the max-flow condition, for every GPU as target, using SciPy's max-flow.
   - If an arc takes only part of a tree's multiplicity, split the tree in two.
   - A tree can use multicast nodes and is complete when it reaches every GPU. Release unused multicast nodes once the tree is complete. ForestColl’s global test works here because, unlike the per-edge test, it permits optional nodes.
   - Optional: merge all multicasts of a domain into one node (`--hub`).
4. If a tree gets stuck (no arc can be added and some GPU is missing), retry with the next ε.
5. Check every tree (every node entered at most once, every GPU reachable from the root) and that every root has exactly K trees. Compute the schedule's time from its trees' port loads and divide by the program's optimum.
6. The first 4-server run used networkx's max-flow and did not finish one direction in 10 minutes; it was replaced by SciPy's max-flow.

### Results

![Constructed schedule time over the bound: greedy packing and column generation](results/2026-12-04/figures/construction.png)

The bars show each construction’s time divided by the lower bound for each network under idealized costs. A ratio of one means the construction reaches that bound.

| System | K | ε | Distinct trees per direction | Constructed ÷ bound | Failed attempts |
|---|---|---|---|---|---|
| 1 H100 server | 9 | 0 | 8 | 1.000 (two-shot) | none |
| 2 servers, b = 50 | 9 | 0.005 | 24 | 1.000 | none |
| 2 servers, b = 100 | 9 | 0.005 | 32 | 1.000 | none |
| 4 servers, b = 100, hub nodes | 20 | 0.05 | | 1.015 | stuck at ε = 0.02 |
| 2 domains of 16, b = 50 | 12 | 0.05 | | 1.020 | stuck at ε = 0.01 and 0.02 |
| 2 domains of 16, b = 100 | 12 | 0.05 | | 1.037 | stuck at ε = 0.01 and 0.02 |

### Interpretation

- **The greedy builds the optimal schedule on 1 and 2 servers**, including systems where the optimum beats the hierarchical schedule.
- **On larger systems it gets stuck** unless capacities get 5% slack, and then lands 1.5–3.7% above the bound. With ordinary arcs, ForestColl's theorem guarantees that every partial tree can be completed; with multicast arcs that guarantee is missing (see [Exactness](#exactness-of-the-max-flow-conditions)).

## Exact construction by column generation

### Motivation

The greedy construction got stuck on larger systems. That leaves two possibilities: the greedy is too simple, or the program's rate is not reachable by any set of trees, in which case the predictions above would be too optimistic.

Column generation settles this. It optimizes directly over concrete trees, adding one useful tree at a time, so its result is a schedule that exists.

If its rate equals the program's bound, the bound is the true optimum; if it is lower, the bound was wrong. It also shows what the optimal trees look like.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed** |
| **Controlled independent variable** | **System**: equal domains (2, 4, 8 H100 servers; 2 domains of 16; idealized and measured costs) and unequal ones (8 + 7, 8 + 6 GPUs, a server with two NIC-less GPUs) |
| Scripts | [`colgen.py`](colgen.py) (equal domains), [`general_colgen.py`](general_colgen.py) (any system) |

### Method

1. **Master problem.** Keep a list of candidate trees, each with its port use (for example "4 uses of NVLink egress, 18 of NVLink ingress, 1 of each NIC direction"). A linear program chooses a weight for each tree (bytes per second it carries) to maximize the total broadcast rate, subject to:
   - for every port, the sum of (tree weight × the tree's use of that port) ≤ the port's capacity;
   - for every root, its broadcast rate equals its reduction rate.
   With equal domains, one root's trees are shifted to every other root, as (domain, index) → (domain + a mod m, index + c mod n). That shift maps every GPU to every other, so one root's trees describe the whole schedule and each port carries the root's total use of that port type.
2. **Pricing problem.** The master's solution gives a price per port. Find the cheapest spanning tree from the root at those prices with a small mixed-integer program (SciPy `milp`, HiGHS, 120 s limit):
   - binary variables choose arcs and multicasts;
   - every GPU except the root is entered exactly once;
   - a flow of N − 1 units from the root keeps the tree connected;
   - a multicast's price is paid once if any member is reached through it.
   Reduction trees are found the same way with egress and ingress swapped.
3. If the cheapest tree is cheap enough to improve the master (its reduced cost is positive), add it and repeat; otherwise stop.
4. The final master value is a schedule that exists, built from concrete trees. When it equals the program's bound, the bound is the true optimum, even if a pricing call hit its time limit.
5. The first version used the wrong sign for the balance constraint's dual value and did not stop (200 iterations re-adding the same tree); fixed before the runs below.

### Results

Same figure as above (blue bars).

| Costs | System | Column generation ÷ bound | Iterations | Pricing proven optimal | Seconds |
|---|---|---|---|---|---|
| Idealized | 2 servers, b = 50 (`colgen_trees_2_50.json`) | 1.000000 | 1 | yes | 1.0 |
| Idealized | 2 servers, b = 100 | 1.000000 | 2 | yes | 0.5 |
| Idealized | 4 servers, b = 50 | 1.000000 | 1 | time limit hit | 255 |
| Idealized | 4 servers, b = 100 | 1.000000 | 2 | yes | 18 |
| Idealized | 2 domains of 16, b = 100 | 1.000000 | 2 | yes | 5.5 |
| Idealized | 8 servers, b = 100 | 1.000000 | 2 | yes | 68 |
| Measured (packet cost model, rerun 2026-12-09) | 2 servers, b = 46 | 1.000000 | 3 | yes | 1.1 |
| Measured | 2 servers, b = 92 | 1.000000 | 2 | yes | 0.4 |
| Measured | 4 servers, b = 46 | 1.000000 | 1 | time limit hit | 260 |
| Measured | 4 servers, b = 92 | 1.000000 | 2 | yes | 22.5 |
| Measured | 2 domains of 16, b = 92 | 1.000000 | 2 | yes | 3.8 |
| Measured | 8 servers, b = 92 | 1.000000 | 3 | time limit hit | 434 |
| Idealized | 2 servers (code for unequal systems) | 1.000000 | 99 | yes | 668 |
| Idealized | 8 + 7 GPUs, b = 50 | 1.000000 | 64 | yes | 379 |
| Idealized | 8 + 6 GPUs, b = 50 | 1.000000 | 46 | yes | 195 |
| Idealized | 8 + 7 GPUs, b = 100 (2026-12-16) | 1.000000 | 99 | yes | 2998 |
| Idealized | 8 + 4 GPUs, b = 100 (2026-12-16) | 1.000000 | 72 | yes | 1765 |
| Idealized | 8 + 6 GPUs, b = 100 (2026-12-16) | 1.010166, stopped at the limit of 100 iterations | 100 | yes | 2862 |
| Idealized | Server with two NIC-less GPUs + server | 1.000000 | 1 | yes | 41 |

The optimal trees on 2 H100 servers ([`results/2026-12-04/colgen_trees_2_50.json`](results/2026-12-04/)):

| b | Tree | Share | Structure | Port uses per unit of root rate |
|---|---|---|---|---|
| 50 | Broadcast | 1.0 | The root multicasts in its server; one NIC transfer to the same-index GPU of the other server, which multicasts there | NVLink out 2, in 16; NIC 1, 1 |
| 50 | Reduction | 1.0 | Mirror: load-reduce in each server, one NIC transfer | NVLink out 16, in 2; NIC 1, 1 |
| 100 | Broadcast | 0.944 | The same hierarchical multimem tree | NVLink out 2, in 16; NIC 1, 1 |
| 100 | Broadcast | 0.056 | A spanning tree of NIC transfers only, zig-zagging between the two servers, no NVLink | NIC 15, 15 |
| 100 | Reduction | 0.944 and 0.056 | Mirrors of the two | |

### Interpretation

- **The bound is the true optimum on every system where column generation finished**, equal and unequal domains, idealized and measured costs. The run for 8 + 6 GPUs at b = 100 stopped at its iteration limit with a schedule of 435.8 GB/s against a bound of 440.2 GB/s, so that bound is not confirmed.
- **Optimal schedules are small**: one to three tree shapes per root on equal domains.
- **The optimum sends part of the data on NIC-only trees to relieve NVLink** when NICs have spare bandwidth (5.6% of the data on 2 servers with b = 100). This is how it beats the hierarchical schedule.
- **Cost:** pricing is an integer program; at 64 GPUs a step takes minutes. For unequal systems, tens of iterations are needed.

## The schedules as trees

### Motivation

The sections of this report compare schedules by their rates: ForestColl, the hierarchical schedule, the multimem-aware optimum, ForestColl's own trees before and after pruning, and the greedy construction. A rate alone does not show what a schedule does or why it is faster than another.

Each schedule is a set of trees: for every root, which GPU sends to which, and where a multicast store or a load-reduce is issued. These trees are the actual output of a synthesizer, the counterpart of the spanning trees ForestColl outputs, and they are what an executor would have to turn into kernels.

A reader should be able to see these data paths for every schedule that is compared, and they should come from the stored output of the code, not from a drawing made by hand. Until this section, trees were stored for three two-server systems only, and only for the multimem-aware optimum.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed** (model output; no schedule was executed) |
| **Controlled independent variable** | **Schedule**, per system: ForestColl; hierarchical schedule; multimem-aware optimum; ForestColl's own trees with one tree per root, before and after pruning; greedy construction |
| Systems | One H100 server; 2 H100 servers with b = 25, 50, 100; 4 H100 servers with b = 100; 2 servers with measured costs and b = 46, 92; 2 domains of 16; one 8-GPU and one 7-GPU server; a server with two GPUs without NIC next to a full server |
| Not included | 8 servers, and 4 servers with b = 50: the pricing program needs minutes per round there |
| Scripts | [`run_trees.sh`](run_trees.sh), [`run_schedules.sh`](run_schedules.sh), [`colgen.py`](colgen.py) (new option `--no-multimem`), [`general_colgen.py`](general_colgen.py) (extended to record its trees), [`export_schedules.py`](export_schedules.py), [`draw_trees.py`](draw_trees.py) |

### Method

1. 2026-12-09, 01:52–02:13 UTC, CPU only. Every schedule was written to one JSON file under `results/2026-12-09/` (`trees_*.json` and `schedules/*.json`). Stored per tree: its kind (broadcast or reduction), its share of the root's data, its plain transfers as (sender, receiver) pairs, and the GPUs that issue a multicast store or load-reduce.
2. *Multimem-aware optimum*: column generation as in the previous section. `colgen.py` stores the trees of root (server A, GPU 0); on equal servers every other root uses the same trees shifted to its position. `general_colgen.py` stores the trees of every root.
3. *ForestColl*: the same column generation with the multicast and load-reduce arcs removed (`colgen.py --no-multimem`). Its rate was compared with the program's value without multimem.
4. *Hierarchical schedule*: its trees were written down from its definition (a multicast in the root's server, one NIC transfer to the same-index GPU of every other server, a multicast there), and the rate computed from their port uses was compared with the schedule's formula.
5. *ForestColl's own trees*: ForestColl's unmodified `optimal_pipeline_spanning_trees` with one tree per root (`fixed_K=1`), converted from its lists of physical paths. *Pruned*: the same trees with all transfers through one NVSwitch replaced by one multicast store, issued by the GPU through which the tree enters that server, as `forestcoll_prune.py` does.
6. *Greedy construction*: the trees and multiplicities returned by `hyper_trees.py` for 2 servers with b = 100 (9 trees per root).
7. A reduction tree is stored reversed, as an out-tree from its root, because that is how it is packed. A stored arc (a, b) then means that b sends its partial sum to a.
8. `draw_trees.py` checks every tree (every GPU except the root is entered exactly once, and every GPU is reachable from the root) and draws it with one layout rule: servers side by side, NVSwitch above a row of GPUs, the network as a band below with one lane per NIC transfer. No tree is laid out by hand. One SVG per tree is written to `results/2026-12-09/figures/trees/`.
9. For one server the construction was run with no NICs (`--b 0`). A first run with b = 50 gave a schedule 6.7% above the program's bound, because the program also allows NIC transfers between GPUs of the same server and `colgen.py` does not build those arcs.

### Results

How to read a figure: the black GPU is the root. In a broadcast tree the root's finished slice flows along the arrows to every GPU; in a reduction tree partial sums flow along the arrows to the root. A blue GPU issues a multicast store (broadcast) or a load-reduce (reduction) through its server's NVSwitch.

Solid blue arrows are GPUs the tree reaches that way; dashed ones are GPUs the hardware also writes to or reads from although the tree does not need them, which still costs their port. Green arcs are plain NVLink transfers and orange lines are NIC transfers.

**ForestColl, 2 H100 servers, b = 100** (308.3 GB/s): two broadcast tree shapes, carrying 54.4% and 45.6% of the root's data.

![ForestColl, broadcast tree 1](results/2026-12-09/figures/trees/forestcollopt_k2_n8_b100__root0_0__broadcast_1.svg)

![ForestColl, broadcast tree 2](results/2026-12-09/figures/trees/forestcollopt_k2_n8_b100__root0_0__broadcast_2.svg)

**Hierarchical schedule, same system** (424.9 GB/s): one tree.

![Hierarchical schedule, broadcast tree](results/2026-12-09/figures/trees/hierarchical_k2_n8_b100__root0_0__broadcast_1.svg)

**Multimem-aware optimum, same system** (449.9 GB/s): the hierarchical tree for 94.4% of the data and a tree of NIC transfers only for 5.6%.

![Multimem-aware optimum, broadcast tree 1](results/2026-12-09/figures/trees/optimum_k2_n8_b100__root0_0__broadcast_1.svg)

![Multimem-aware optimum, broadcast tree 2](results/2026-12-09/figures/trees/optimum_k2_n8_b100__root0_0__broadcast_2.svg)

The second broadcast tree uses NIC transfers between the two servers for every delivery. It carries 5.56% of the root’s output under idealized costs with hypothetical 800 Gb/s NICs.

![Multimem-aware optimum, reduction tree 1](results/2026-12-09/figures/trees/optimum_k2_n8_b100__root0_0__reduction_1.svg)

**ForestColl's own tree with one tree per root, 2 H100 servers, b = 100** (294.2 GB/s), and the same tree pruned (400.0 GB/s with the two halves overlapped, against 449.9 for the optimum):

![ForestColl's own tree](results/2026-12-09/figures/trees/forestcoll_k1tree_k2_n8_b100__root0_0__broadcast_1.svg)

![ForestColl's own tree, pruned](results/2026-12-09/figures/trees/forestcoll_pruned_k2_n8_b100__root0_0__broadcast_1.svg)

**One H100 server**: without multimem the root sends a plain store to each other GPU; with multimem it issues one multicast store.

![One server, no multimem](results/2026-12-09/figures/trees/forestcollopt_k1_n8_b50__root0_0__broadcast_1.svg)

![One server, multimem](results/2026-12-09/figures/trees/optimum_k1_n8_b50__root0_0__broadcast_1.svg)

**Four H100 servers, b = 100**, multimem-aware optimum, main tree (97.6%):

![Four servers, broadcast tree 1](results/2026-12-09/figures/trees/optimum_k4_n8_b100__root0_0__broadcast_1.svg)

**One 8-GPU and one 7-GPU server, b = 50**, multimem-aware optimum, root server A, GPU 0:

![8 + 7 GPUs, broadcast tree](results/2026-12-09/figures/trees/trees_ideal_8plus7_b50__root0_0__broadcast_1.svg)

![8 + 7 GPUs, reduction tree 1](results/2026-12-09/figures/trees/trees_ideal_8plus7_b50__root0_0__reduction_1.svg)

All 268 trees of the 28 schedules are in [`results/2026-12-09/figures/trees/`](results/2026-12-09/figures/trees/); every one passes the check. Shares are those of the first root.

| System | Schedule | Predicted algBW (GB/s) | Broadcast trees: shares | Reduction trees: shares | Trees stored |
|---|---|---|---|---|---|
| 1 H100 server | ForestColl (no multimem) | 273.1 | 100.0% | 100.0% | 2 for 1 root |
| 1 H100 server | Multimem-aware optimum | 424.9 | 100.0% | 100.0% | 2 for 1 root |
| 1 H100 server | ForestColl's own trees, one per root | 273.1 | 100.0% | as broadcast, reversed | 8 for 8 roots |
| 1 H100 server | ForestColl's own trees, pruned (as H100 behaves) | 424.9 | 100.0% | as broadcast, reversed | 8 for 8 roots |
| 2 H100 servers, NIC b = 25 GB/s | ForestColl (no multimem) | 200.0 | 100.0% | 100.0% | 2 for 1 root |
| 2 H100 servers, NIC b = 25 GB/s | Hierarchical schedule | 200.0 | 100.0% | 100.0% | 2 for 1 root |
| 2 H100 servers, NIC b = 25 GB/s | Multimem-aware optimum | 200.0 | 100.0% | 100.0% | 2 for 1 root |
| 2 H100 servers, NIC b = 50 GB/s | ForestColl (no multimem) | 281.6 | 88.0% + 12.0% | 100.0% | 3 for 1 root |
| 2 H100 servers, NIC b = 50 GB/s | Hierarchical schedule | 400.0 | 100.0% | 100.0% | 2 for 1 root |
| 2 H100 servers, NIC b = 50 GB/s | Multimem-aware optimum | 400.0 | 100.0% | 100.0% | 2 for 1 root |
| 2 H100 servers, NIC b = 50 GB/s | ForestColl's own trees, one per root | 273.1 | 100.0% | as broadcast, reversed | 16 for 16 roots |
| 2 H100 servers, NIC b = 50 GB/s | ForestColl's own trees, pruned (as H100 behaves) | 400.0 | 100.0% | as broadcast, reversed | 16 for 16 roots |
| 2 H100 servers, NIC b = 100 GB/s | ForestColl (no multimem) | 308.3 | 54.4% + 45.6% | 100.0% | 3 for 1 root |
| 2 H100 servers, NIC b = 100 GB/s | Hierarchical schedule | 424.9 | 100.0% | 100.0% | 2 for 1 root |
| 2 H100 servers, NIC b = 100 GB/s | Multimem-aware optimum | 449.9 | 94.4% + 5.6% | 94.4% + 5.6% | 4 for 1 root |
| 2 H100 servers, NIC b = 100 GB/s | ForestColl's own trees, one per root | 294.2 | 100.0% | as broadcast, reversed | 16 for 16 roots |
| 2 H100 servers, NIC b = 100 GB/s | ForestColl's own trees, pruned (as H100 behaves) | 400.0 | 100.0% | as broadcast, reversed | 16 for 16 roots |
| 2 H100 servers, NIC b = 100 GB/s | Greedy construction | 449.9 | 88.9% + 11.1% | 88.9% + 11.1% | 64 for 16 roots |
| 4 H100 servers, NIC b = 100 GB/s | ForestColl (no multimem) | 298.3 | 77.5% + 22.5% | 100.0% | 3 for 1 root |
| 4 H100 servers, NIC b = 100 GB/s | Hierarchical schedule | 424.9 | 100.0% | 100.0% | 2 for 1 root |
| 4 H100 servers, NIC b = 100 GB/s | Multimem-aware optimum | 435.4 | 97.6% + 2.4% | 97.6% + 2.4% | 4 for 1 root |
| 2 H100 servers, measured costs, NIC 400 Gb/s (b = 46 GB/s) | ForestColl (no multimem) | 221.0 | 90.5% + 9.5% | 100.0% | 3 for 1 root |
| 2 H100 servers, measured costs, NIC 400 Gb/s (b = 46 GB/s) | Multimem-aware optimum | 285.9 | 87.9% + 8.0% + 4.1% | 100.0% | 4 for 1 root |
| 2 H100 servers, measured costs, NIC 800 Gb/s (b = 92 GB/s) | ForestColl (no multimem) | 245.6 | 71.5% + 28.5% | 100.0% | 3 for 1 root |
| 2 H100 servers, measured costs, NIC 800 Gb/s (b = 92 GB/s) | Multimem-aware optimum | 314.1 | 84.6% + 15.4% | 96.2% + 3.8% | 4 for 1 root |
| 2 domains of 16 GPUs, NIC b = 100 GB/s | Multimem-aware optimum | 487.0 | 92.4% + 7.6% | 92.4% + 7.6% | 4 for 1 root |
| One 8-GPU and one 7-GPU H100 server, NIC b = 50 GB/s | Multimem-aware optimum | 350.0 | 100.0% | 85.4% + 12.7% + 1.3% + 0.7% | 59 for 15 roots |
| H100 server with two GPUs without NIC + full H100 server, NIC b = 50 GB/s | Multimem-aware optimum | 300.0 | 100.0% | 100.0% | 12 for 6 roots |

### Interpretation

- **The stored trees are the schedules that were compared**: every exported schedule has the rate reported for it in its section (for example 281.6, 400.0 and 400.0 GB/s for the three schedules on two servers with b = 50), and all 268 trees pass the check.
- **Why ForestColl is slower.** Its two tree shapes are both expensive: one fans out with plain stores inside both servers and crosses once (14 NVLink uses and 1 NIC use per byte), the other spares the second server's NVLink by sending to each of its GPUs directly over the NICs (7 NVLink uses, 8 NIC uses).

  It mixes them so that NVLink and NIC fill up together: 88% and 12% at b = 50, 54% and 46% at b = 100. The multimem-aware optimum's main tree does the same job with 2 outgoing and 16 incoming NVLink uses and 1 NIC use.
- **The hierarchical schedule is the optimum's main tree alone.** At b = 25 and 50 the two schedules are identical. At b = 100 the optimum adds a tree of NIC transfers only, which zig-zags between the servers and carries 5.6% of the data; that is where the hierarchical schedule falls behind.
- **Why pruning does not always recover the gain.** ForestColl's own tree alternates NVLink hops and NIC hops (11 NVLink uses and 4 NIC uses at b = 100). Pruning combines local hops into one multicast per server and keeps all four NIC transfers, where the optimum's main tree needs 1; the pruned schedule reaches 400.0 GB/s against 449.9.

  At b = 50 ForestColl's tree happens to cross between the servers only once, so pruning turns it into the hierarchical tree and reaches the optimum. Whether pruning works depends on a shape ForestColl chose without knowing about multimem.
- **The greedy construction finds the same main tree** (8 of every root's 9 trees) and a different second tree: a multicast in the root's server plus a direct NIC transfer to each GPU of the other server. Its schedule is 0.003% above the bound, so the optimum is not unique.
- **On the 8 + 7 system every root has its own trees, and more than needed**: 59 trees for 15 roots, some carrying under 2% of a root's data. The solver returns one optimal mix without trying to use few trees; reducing them was not done.
- **On the server with two GPUs without NIC, only 6 of 16 GPUs are roots** in the stored solution, because the program lets roots carry unequal shares of the buffer. A solution with equal shares has the same rate (section on heterogeneous systems).
- **These are data paths, not an executable schedule.** Missing are the split of the buffer into chunks, their timing, and the kernels.

## Closed forms

### Motivation

Column generation found that optimal schedules on equal servers use only two tree shapes. If that is always so, the optimum can be written as a formula.

A formula would be useful in three ways: predictions would no longer depend on a solver, anyone could evaluate a new system by hand, and it would show in one place exactly what multimem changes in the optimum.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed** (a formula, checked against the program, with a proof sketch) |
| **Controlled independent variable** | **All 164 solved cases** (regime map, H100 and NVL72 tables), with and without multimem |
| Scripts | Formula evaluated in [`make_figures.py`](make_figures.py) (`closedFormFigure`); measured-cost version in [`closed_form_measured.py`](closed_form_measured.py) |

### Method

1. For m equal domains of n ≥ 3 GPUs on a non-blocking network, a schedule that mixes hierarchical trees with share 1 − s and NIC-only trees with share s needs, for a buffer of M bytes per GPU, the time M·T(s), so its speed is 1 ÷ T(s), with

   T(s) = max( m·c·(1 − s)/B , (2(m − 1)(1 − s) + 2(N − 1)·s)/b ) / N,

where c is the NVLink port uses per domain of one broadcast-plus-reduction tree pair: c = n + 1 with H100 multimem (one multicast and one load-reduce, each touching the n domain GPUs plus the issuer once more) and c = 2(n − 1) without multimem (one unicast into each of the other n − 1 GPUs, in both trees).

The NIC term counts the m − 1 NIC transfers of a hierarchical tree pair and the N − 1 of a NIC-only tree, in both trees.
2. Take the best s: s = 0 if the NIC term is already the larger at s = 0, otherwise the s where the two terms are equal.
3. Compare with the program in all 164 cases, for both values of c.
4. Write the proof sketch below.
5. Measured costs: the costs differ between directions, so allow different NIC-only shares for broadcast (s_B) and reduction (s_R) and choose them with a 3-variable linear program; compare with the measured-cost predictions of the earlier section (rerun on 2026-12-09 with the packet cost model).

### Results

![The formula's predicted AllReduce speed against the program's, one dot per system](results/2026-12-04/figures/closed_form.png)

Each dot is one system; both axes give the predicted AllReduce speed as a multiple of the NVLink speed B. Dots on the diagonal mean the formula and the program agree.

Largest difference from the program: 9e-16 (multimem) and 3e-16 (no multimem) of the value, over 164 cases each. The figure shows the 132 cases of the ratio sweep.

**Proof sketch.**

1. *One tree pair.* By the shift symmetry, an optimal schedule is one root's broadcast and reduction trees shifted to all roots. Reduction trees mirror broadcast trees and can be paired, so each port direction carries the pair's total uses of that port type. The master becomes: maximize Σ w_T subject to Σ w_T·u_T ≤ B and Σ w_T·v_T ≤ b, with u_T and v_T a tree pair's NVLink and NIC port uses.
2. *Price any tree.* With prices α, β ≥ 0 per NVLink and NIC port use: every GPU but the root is entered once, and the arcs entering different domains are different arcs (a multicast reaches only its issuer's domain). Each non-root domain needs at least one NIC entry (2β).

   A domain's remaining GPUs cost at least min(α(n + 1), 2α(n − 1), 2β(n − 1)), and for n ≥ 3, 2α(n − 1) ≥ α(n + 1). So every tree costs at least 2β(m − 1) + m·min(α(n + 1), 2β(n − 1)), which is the cost of either the hierarchical tree or the NIC-only tree.
3. *Conclude.* For every price vector one of the two trees is cheapest, so the lower-left convex hull of the points (u_T, v_T) has exactly these two corners, and the optimum mixes them with share s. Without multimem, the same holds with 2α(n − 1) and the hierarchical unicast tree.

With measured costs (`results/2026-12-09/closed_form_measured.jsonl`), the same two tree types with separate shares reproduce the measured-cost prediction exactly in 4 of 6 cases. In the other two the program is 0.65% (2 servers, 400 Gb/s) and 0.14% (8 servers, 800 Gb/s) higher by adding trees with plain NVLink transfers; without plain NVLink transfers the formula equals the program in all 6.

The stored trees for 2 servers with 800 Gb/s NICs show why the shares differ (`results/2026-12-09/schedules/optimum_measured_k2_n8_b92.json`). The broadcast tree loads incoming ports far more than outgoing ones (NVLink out 4.25, in 18.1 wire bytes per data byte) and the reduction tree the reverse (out 18.5, in 6.3), so the shares on NIC-only trees are 15.4% for broadcast and 3.8% for reduction.

### Interpretation

- **On two-level systems the whole in-network gain is one coefficient**: multimem replaces 2(n − 1) NVLink port uses per domain and tree pair by n + 1. This is a statement about the model.
- **Not covered by the proof:** n ≤ 2, unequal domains, oversubscribed networks.

## Exactness of the max-flow conditions

### Motivation

The program relies on a max-flow condition: if enough capacity crosses every cut, trees with that rate exist. For ordinary arcs this is a theorem (Edmonds; Bang-Jensen, Frank and Jackson), and it is what makes ForestColl's result provably optimal.

Frank, Király and Kriesell extended it to arcs with several senders and one receiver. A multicast has one sender and several receivers, which no known result covers.

If the condition can fail for multicasts, the program can promise a rate that no schedule achieves, and a multimem-aware synthesizer would lose ForestColl's guarantee. The experiment looks for such failures, and separately for the only multicast shape NVLink offers, where the issuer reaches the rest of its domain.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed** (random small instances) |
| **Controlled independent variable** | **Multicast shape: arbitrary sets of heads, or the rest of the issuer's domain (the only shape NVLink offers)** |
| Instances | Random; node 0 is the root; each arc and multicast can be used once; 4–9 nodes |
| Scripts | [`packing_bruteforce.py`](packing_bruteforce.py), [`fractional_check.py`](fractional_check.py), [`gap_scan.py`](gap_scan.py), [`gap_scan_domains.py`](gap_scan_domains.py), [`gap_scan_domains_large.py`](gap_scan_domains_large.py), [`gap_scan_cg.py`](gap_scan_cg.py) |

### Method

1. For an instance, the *cut value* is the smallest number of arcs and multicasts that enter any set of nodes not containing the root. This is what the program's flow conditions see.

   The *fractional packing number* is the largest total weight of spanning trees from the root that fits the "each used at most once" limit. This is what a schedule can actually achieve. The conditions are exact when the two are equal.
2. *Counterexample search* (`packing_bruteforce.py`): random instances with 4–5 nodes and up to 8 random multicasts; for those with cut value ≥ 2, list every spanning tree and check whether two of them fit together. Stop at the first instance where they do not.
3. *Gap scans, small instances* (`gap_scan*.py`): compute both numbers by listing every spanning tree and solving a linear program over them. Shapes: arbitrary multicasts on 4–5 and 7 nodes; domain-wide multicasts on 6 nodes (domains of 3) and 7 nodes (domains of 3, 3, 1).
4. Most instances in step 3 had cut value 1, where the two numbers are always equal (a tree exists whenever every node is reachable), so they test nothing ([`gap_scan_cut_values.txt`](results/2026-12-04/gap_scan_cut_values.txt)).

   Added therefore (`gap_scan_cg.py`): denser instances, keeping only those with cut value ≥ 2, on 8 nodes (domains of 4 and 4) and 9 nodes (domains of 3, 3, 3). Listing every tree is too slow there, so the fractional packing number comes from column generation with the pricing program of `general_colgen.py`; it gives 1.5 on the counterexample, the same as the listing.
5. An earlier domain-shaped scan used domains of 2, where every multicast has one member and is just an ordinary arc; it is kept in [`gap_scan.txt`](results/2026-12-04/gap_scan.txt) but not used.

### Results

![Share of random instances where the cut value exceeds the fractional packing number](results/2026-12-04/figures/exactness.png)

**Counterexample** ([`counterexample.txt`](results/2026-12-04/counterexample.txt)): root 0; multicasts 0→{1,3,4}, 4→{1,2,3}, 1→{4}, 0→{2,4}, each usable once. Every node set without the root is entered at least twice (cut value 2), but at most 1.5 trees fit.

Node 3 can only be entered by the first two multicasts, so each tree takes one. The tree with 4→{1,2,3} can only reach node 4 through 0→{2,4}, which leaves the other tree no way into node 2.

| Instances | With a gap | Worst cut ÷ packing |
|---|---|---|
| Arbitrary multicasts, 4–5 nodes | 14 of 2,117 | 1.333 |
| Domain-wide teams, 6 nodes | 0 of 295 (only 10 with cut value ≥ 2) | — |
| Arbitrary multicasts, 7 nodes | 6 of 770 | 1.333 |
| Domain-wide teams, 7 nodes | 0 of 203 (only 5 with cut value ≥ 2) | — |
| Domain-wide teams, 8 nodes (4 + 4), cut value ≥ 2 only | 0 of 150 (cut values 2–3) | — |
| Domain-wide teams, 9 nodes (3 + 3 + 3), cut value ≥ 2 only | 0 of 150 (cut value 2) | — |
| Arbitrary multicasts, 8 nodes, cut value ≥ 2 only | 3 of 150 (cut values 2–5) | 1.333 |

### Interpretation

- **The program is an upper bound in general.** A constructed schedule is needed before calling it the optimum (rule 3 of the series); column generation provided one in every system where it was run, except 8 + 6 GPUs at b = 100.
- **Conjecture:** the conditions are exact when every multicast reaches the rest of its issuer's domain. Evidence: 0 gaps in 300 random instances with cut value 2–3, against 3 of 150 for arbitrary multicasts, plus every NVLink system of this report.

  A reformulation that may help a proof: all of a domain's multicasts can be merged into one hub node whose in-arcs come from the domain and whose out-arcs go to it.

## Heterogeneous systems and allgather alone

### Motivation

All systems so far consist of identical servers, where a good hand-designed schedule is easy to write. Real clusters also contain servers with a GPU out of service and servers of different generations. There the hierarchical schedule has no obvious form, so a synthesizer could matter most.

A second question concerns scope. ForestColl argues that in-switch computing cannot speed up an allgather through one switch. The experiment checks whether that still holds across servers, that is, whether the gain is specific to AllReduce.

### Setup

| Setting | Value |
|---|---|
| Kind of result | **Computed predictions; no multi-server hardware** |
| **Controlled independent variable** | **System**: an H100 server with an A100 server (no multimem, B = 300, b = 25), with a 4-, 6- or 7-GPU H100 server, with b = 50 and 100 on the two servers, with two NIC-less GPUs; **root shares free or equal** |
| Also | AllGather and ReduceScatter alone on 2 servers (b = 50, 100) and 4 servers (b = 100) |
| Costs | Idealized |
| Scripts | [`run_unequal.py`](run_unequal.py), [`general_lp.py`](general_lp.py); certified with [`general_colgen.py`](general_colgen.py) |

### Method

1. Describe each system by its domains: GPU count, B, b per GPU (0 for a NIC-less GPU), and whether multimem is available.
2. Solve the general program (`general_lp.py`). It has one capacity per arc (no symmetry), a separate rate x_v per root (AllReduce lets roots carry unequal shares, as in ForestColl's Appendix G), and the flow condition for every target GPU.

   Solve without multimem (ForestColl + Joint Planning), with H100 multimem, and with equal shares forced (x_v all equal). The scale-out network joins all NICs, so two GPUs of one server may also exchange data through their NICs, as in ForestColl's own graph.
3. Run ForestColl's unmodified `binary_search` on the same systems. Half of its AllGather speed is the baseline ForestColl. The script stops if the program's AllGather speed differs from it; it agreed on all 11 systems.
4. Certify selected cases with column generation for unequal systems.
5. AllGather and ReduceScatter alone: the symmetric program with only broadcast or only reduction trees, with and without multimem.

### Results

![Heterogeneous systems and partial servers](results/2026-12-16/figures/hetero.png)

The horizontal groups identify the systems. Each bar shows the predicted AllReduce rate in GB/s for one method under idealized costs.

Predicted AllReduce algBW (GB/s):

| System | ForestColl | ForestColl + Joint Planning | Multimem-aware optimum | Gain over ForestColl | Gain over ForestColl + Joint Planning |
|---|---|---|---|---|---|
| 8 + 8 GPUs, b = 50 | 281.6 | 281.6 | 400.0 | 1.420 | 1.420 |
| 8 + 8 GPUs, b = 100 | 308.3 | 308.3 | 449.9 | 1.459 | 1.459 |
| 8 + 7 GPUs, b = 50 | 282.9 | 282.9 | 350.0 | 1.237 | 1.237 |
| 8 + 6 GPUs, b = 50 | 262.5 | 282.8 | 300.0 | 1.143 | 1.061 |
| 8 + 4 GPUs, b = 50 | 150.0 | 200.0 | 200.0 | 1.333 | 1.000 |
| 8 + 7 GPUs, b = 100 | 309.6 | 309.6 | 445.3 | 1.438 | 1.438 |
| 8 + 6 GPUs, b = 100 | 311.2 | 311.2 | 440.2 | 1.414 | 1.414 |
| 8 + 4 GPUs, b = 100 | 300.0 | 314.0 | 386.8 | 1.289 | 1.232 |
| H100 server (b = 50) + A100 server (b = 25) | 173.3 | 175.0 | 175.0 | 1.010 | 1.000 |
| 8 + 8 GPUs, b = 50 and b = 100 | 281.6 | 289.0 | 400.0 | 1.420 | 1.384 |
| 8 + 8 GPUs, b = 50, two GPUs without NIC | 254.9 | 276.5 | 300.0 | 1.177 | 1.085 |

Forcing equal root shares gives the same speed in every row, for both columns computed by the program.

AllGather and ReduceScatter alone: identical with and without multimem in every case (for example 563.2 GB/s on 2 servers with b = 50).

### Interpretation

- **Where the weaker server's NICs are the bottleneck, the predicted gain is zero**, as in the low-ρ cases with equal servers.
- **Partial servers gain in the model**: over ForestColl + Joint Planning, 8 + 7 GPUs gain 1.237 (b = 50) and 1.438 (b = 100), both certified by column generation. For 8 + 6 GPUs at b = 100 the value in the table is a bound; the best schedule built so far reaches 435.8 GB/s, a gain of 1.400.
- **Part of the gain over ForestColl alone comes from joint planning, not from multimem.** With 8 + 4 GPUs at b = 50, joint planning raises 150 to 200 GB/s and multimem adds nothing. The 4-GPU server must receive 8 of 12 slices in the AllGather but needs to send only 4.

  ForestColl plans the AllGather alone, so extra sending costs it nothing, and its trees fill the outgoing direction of a NIC too. The reversed trees then fill the same NIC again. Joint planning avoids the extra sending.
- **Joint planning alone gains on 6 of the 11 systems**, by 1–33%, and nothing on the other five: 8 + 8 GPUs with equal NICs and 8 + 7 GPUs (b = 50 and 100), and 8 + 6 GPUs at b = 100.
- **Unequal root shares never helped** here, which was one of the two reasons for ForestColl's Appendix G program.
- **Multimem does not speed up allgather or reduce-scatter alone across servers either**, extending ForestColl's argument beyond one switch. The gain is specific to AllReduce and, by the same program, to an allgather and a reduce-scatter running at the same time (AllReduce with equal root shares, the FSDP pattern).

## Where the cost model holds, where it is wrong, and what gain to expect

### Motivation

Every gain in this report is a prediction of a cost model: each operation is charged a fixed number of wire bytes on each port it uses, the charges of different operations on one port simply add up, and a port carries at most its ceiling.

Hardware tests on this 8-GPU server, done in other plans of this series, checked parts of that model. Some parts hold to within 1%.

Others are wrong, in one case by a factor of five. Two inputs that matter for several servers were never measured at all.

The purpose of this section is to put those findings next to the predictions: for each mechanism, what was measured, whether the predicted optimal schedules depend on it, and how much of the predicted gain is left if the unmeasured inputs turn out worse than assumed. Without this a reader cannot tell which numbers of this report to rely on.

### Setup

| Setting | Value |
|---|---|
| Kind of result | Measured findings are quoted from plans 02, 04 and 06 of this series and from `~/nccl/experiments` (all on this 8-GPU H100 server); the sensitivity runs are **computed** |
| **Controlled independent variable 1** | **NIC efficiency: 60%, 70%, 80%, 92%, 100% of line rate** (92% is assumed elsewhere in this report) |
| **Controlled independent variable 2** | **Multimem penalty: every wire cost of multicast store and load-reduce multiplied by 1.00 to 1.60** (1.20 means multimem reaches 1/1.2 of the speed measured on one server) |
| Systems | 2 and 4 H100 servers; NIC line rate 400 Gb/s and 800 Gb/s per GPU |
| Costs | Measured costs, NVLink ceiling 420 GB/s |
| Script | [`run_sensitivity.py`](run_sensitivity.py) |

### Method

1. For each mechanism of the cost model, the measured evidence was collected from the reports of this series, and the stored trees of the predicted optimal schedules (section [The schedules as trees](#the-schedules-as-trees)) were inspected for whether they use that mechanism.
2. 2026-12-09, 05:41 UTC, CPU only: for each value of the two variables, the program was solved without multimem (ForestColl) and with multimem as H100 behaves, and the hierarchical schedule was computed as the slower of the one-server optimum under the same costs and the NIC limit.
3. The multimem penalty is applied to all nine wire costs of multicast store and load-reduce at once. It stands for any effect that would make multimem slower across servers than it was measured on one server, for example interference from NIC traffic.

### Results

**Mechanisms of the cost model against measurements.**

| Mechanism in the model | What was measured on this server | Verdict | Do the predicted optimal schedules depend on it? |
|---|---|---|---|
| A multicast store or load-reduce costs a fixed number of wire bytes per port; the sender is always a member of its team | Link counters for teams of 2, 4 and 8; leaving the sender out makes the operation fail ([plan 02](../multicast_teams/README.md)) | Holds | Yes |
| Load-reduce and multicast store on the same whole-server team share the ports as their costs say (the two-shot pattern) | Model 275.1 GB/s against 276.2 GB/s measured for NCCL's AllReduce on symmetric memory; as separate kernels the busiest port is at 0.99–1.02 of its ceiling ([plan 06](../primitive_mixes/README.md)) | Holds within 1–2% | Yes: this is the main tree of every predicted optimum |
| Plain NVLink transfers alone | Model 210.5 GB/s against 207.7 GB/s measured for NCCL's Ring; plain loads cost 1.25 wire bytes per byte where the model assumes 1.14 | Holds within 2% for stores, 10% optimistic for loads | ForestColl uses these transfers, as do two of the six exact schedules |
| Plain NVLink transfers and multimem on the same GPUs share a port in proportion to their costs | Plain stores or loads get 35–96 GB/s of about 350 next to a multimem role; a hybrid AllReduce predicted 1.2–2.4% faster than two-shot was at most 0.5% faster ([plans 02](../multicast_teams/README.md), [06](../primitive_mixes/README.md)) | **Wrong** | Yes for the small gains over G. Forbidding plain NVLink changes the predictions by at most 2 GB/s |
| A GPU can be in several multimem teams at once at the sum of their costs | With every GPU in two different teams the busiest port carries only 79–92% of what the costs allow; a jointly planned schedule ran 15% slower than rings ([plan 04](../concurrent_groups/README.md)) | **Wrong** by 8–21% | No: every predicted optimum uses one team per server, the whole server |
| A NIC delivers 92% of its line rate | Not measured; no NIC was used | Unknown | Yes, wherever the NICs carry data |
| Multimem keeps its one-server speed while the same GPUs send and receive over their NICs | PCIe copies at about a quarter of a NIC's rate had no effect on multimem ([plan 02](../multicast_teams/README.md)); full NIC rate was not tested | Unknown | Yes: every multi-server schedule does both at once |
| The three stages across servers can be pipelined at full rate | Not modelled; the model gives steady-state speed only | Unknown | Yes |
| The same costs apply to other NVLink generations | Measured on H100 only | Unknown | The NVL72-sized predictions |

**Predicted gains, collected.** Idealized costs / measured costs; "not computed" where a case was not run.

| System | NIC per GPU | Gain over ForestColl | Gain over ForestColl + pruning, best number of trees per root | Gain over the hierarchical schedule | Configuration exists today |
|---|---|---|---|---|---|
| 2 H100 servers | 400 Gb/s | 1.42 / 1.29 | 1.00 / 1.04 | 1.00 / 1.03 | yes |
| 2 H100 servers | 800 Gb/s | 1.46 / 1.28 | 1.12 / 1.28 | 1.06 / 1.13 | not with H100 |
| 4 H100 servers | 400 Gb/s | 1.00 / 1.15 | 1.00 / 1.00 | 1.00 / 1.00 | yes |
| 4 H100 servers | 800 Gb/s | 1.46 / 1.28 | 1.36 / 1.24 | 1.02 / 1.09 | not with H100 |
| 8 H100 servers | 400 Gb/s | 1.00 / 1.00 | not computed / 1.00 | 1.00 / 1.00 | yes |
| 8 H100 servers | 800 Gb/s | 1.46 / 1.28 | not computed / 1.22 | 1.01 / 1.07 | not with H100 |
| 2 NVL72-sized domains | 400, 800 Gb/s | 1.90, 1.85 / not computed | not computed | 1.02, 1.05 / not computed | yes (costs not measured) |
| 8 + 7 GPUs | 400, 800 Gb/s | 1.24, 1.44 / not computed | 1.12, 1.19 / not computed | no hierarchical schedule defined | 400 Gb/s: yes |

For comparison, the one measured gain of the same kind: on one server, NCCL's AllReduce on symmetric memory runs at 276.2 GB/s and NCCL's Ring at 207.7 GB/s, a factor of 1.33.

**Sensitivity of the gain over ForestColl** (measured costs):

![Predicted gain over ForestColl against NIC efficiency (left) and against a penalty on multimem (right), for 2 and 4 servers](results/2026-12-09/figures/sensitivity.png)

| System, NIC | NIC efficiency 60% | 70% | 80% | 92% | 100% |
|---|---|---|---|---|---|
| 2 servers, 400 Gb/s | 1.13 | 1.29 | 1.29 | 1.29 | 1.29 |
| 2 servers, 800 Gb/s | 1.29 | 1.29 | 1.29 | 1.28 | 1.27 |
| 4 servers, 400 Gb/s | 1.00 | 1.00 | 1.01 | 1.15 | 1.23 |
| 4 servers, 800 Gb/s | 1.28 | 1.28 | 1.28 | 1.28 | 1.27 |

| System, NIC | Multimem penalty 1.00 | 1.05 | 1.10 | 1.15 | 1.20 | 1.30 | 1.40 |
|---|---|---|---|---|---|---|---|
| 2 servers, 400 Gb/s | 1.29 | 1.24 | 1.19 | 1.15 | 1.11 | 1.03 | 1.00 |
| 2 servers, 800 Gb/s | 1.28 | 1.23 | 1.18 | 1.14 | 1.10 | 1.03 | 1.00 |
| 4 servers, 400 Gb/s | 1.15 | 1.15 | 1.15 | 1.14 | 1.10 | 1.03 | 1.00 |
| 4 servers, 800 Gb/s | 1.28 | 1.23 | 1.18 | 1.14 | 1.10 | 1.03 | 1.00 |

The gain over the hierarchical schedule at 92% NIC efficiency and no penalty is in the table of collected gains; with NIC efficiency between 60% and 100% it ranges over 1.00–1.04 (2 servers, 400 Gb/s) and 1.06–1.15 (2 servers, 800 Gb/s). A multimem penalty does not reduce it, because the hierarchical schedule pays the same penalty on all of its data (`results/2026-12-09/sensitivity.jsonl`).

### Interpretation

- **The small gains over the symmetric refit depend on mixing local sends with multimem.** This matters on two servers at 400 Gb/s and eight at 800 Gb/s. The tests with overlapping teams address a separate issue because all six exact schedules use one team per server.
- **What the predictions do rest on is unmeasured**: how much a NIC delivers, and whether multimem keeps its speed while the NICs of the same GPUs are busy.
- **The gain over ForestColl is not sensitive to NIC efficiency where NVLink is the bottleneck**: 1.27–1.29 for any efficiency between 60% and 100% with 800 Gb/s NICs. The systems with 400 Gb/s NICs sit at the edge of being limited by the NICs: with 2 servers the gain stays at 1.29 down to 70% and is 1.13 at 60%; with 4 servers it goes from 1.23 to 1.00 as the efficiency falls from 100% to 70%.
- **The gain over ForestColl falls by about 4–5 points for every 5% that multimem gets slower, and is gone at a penalty of about 1.35–1.40.** For scale: the losses measured on this server when multimem meets other traffic were 8–21% (overlapping teams). A loss of that size across servers (a penalty of 1.09–1.27) would leave a gain of roughly 1.05–1.20 instead of 1.28–1.29.
- **At 400 Gb/s per GPU the largest gain over the hierarchical reference is 2.79%.** This occurs on two servers. The exact optimizer ties that reference on four and eight servers.
- **The gain over ForestColl is of the size of the one such gain that has been measured**, 1.33 on one server. The prediction says that the known one-server advantage of multimem carries over to several servers, which ForestColl's model cannot express.
- **A larger gain over the hierarchical schedule, 7–13%, appears only with 800 Gb/s NICs, which H100 servers do not have.** It shows the trend with the ratio ρ and should not be read as achievable today.

  This part of the gain comes entirely from moving a few percent of the data onto trees of NIC transfers only, it rests on the unmeasured inputs more than the gain over ForestColl does, and it is the only part that needs a synthesizer and cannot be had from a hand-written schedule.
- **Where the baseline may be misjudged.** Plain loads cost more than the model assumes (1.25 against 1.14 wire bytes per byte), so a real ForestColl schedule could be somewhat slower than the ForestColl speed computed here, which would make the real gain larger, not smaller.
- **What would settle it**: two servers with NICs, and three measurements: the rate a NIC delivers from GPU memory; the two-shot rate while those NICs run at full rate; and the hierarchical schedule end to end.

## Session log

2026-12-27 03:53:37 UTC · E1.14 · CPU only on brev-4ieq2eav4, x86_64, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, NetworkX 3.7. Ran 66 ForestColl candidates, six original searches and six exact AllReduce comparisons. All 44 overlapping candidates matched and all six exact replays passed.

2026-12-27 03:22:52 UTC · E1.13 · CPU only, brev-4ieq2eav4, x86_64, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1. [run_optimal.py](run_optimal.py) emitted and verified 24 regular schedules, two legacy audits and one general broadcast. No rejected runs.

2026-12-27 00:22:58 UTC · E1.12 · CPU only on brev-4ieq2eav4, x86_64, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1. Checked all six certificates with `certify_refit.py`. The comparison reuses model results from 2026-12-09 and 2026-12-24.

2026-12-24 22:46:52 UTC · E1.11 ran six CPU model configurations using [run_joint_pruning.py](run_joint_pruning.py). [Interactive results](ForestColl-01-Phase-Walkthrough.html#joint).

| UTC time, 2026-12-04 (about) | What ran | Deviations | Where |
|---|---|---|---|
| 03:15–03:22 | Program checks, one-domain team sizes, H100 and NVL72 tables | | `results/2026-12-04/grid.jsonl` |
| 03:22–03:25 | ForestColl with pruning | | `prune.jsonl` |
| 03:28–04:09 | Greedy construction | First version stuck on one server (per-arc test), replaced by the global check; rounding without slack failed; networkx replaced by SciPy max-flow | `construct*.json*` |
| 03:30–03:51 | Heterogeneous systems, regime map | | `hetero.jsonl`, `regime.jsonl` |
| 03:39 | Measured-cost predictions | | `measured_cost.jsonl` |
| 03:40–03:45 | Counterexample search, gap scans | | `counterexample.txt`, `gap_scan*.txt`, `gap_scan_large.json` |
| 03:56–04:22 | Column generation, equal domains | Dual sign fixed after a run that did not stop | `colgen.jsonl`, `colgen_trees_2_50.json` |
| 04:25–04:40 | Closed forms checked | | (computed from `regime.jsonl`, `grid.jsonl`) |
| 04:37–04:56 | Column generation, unequal systems | | `general_colgen*.jsonl` |
| 05:09–05:10 | Checks, partial servers and gap scans rerun to record their outputs (same seeds, same numbers) | | `checks.jsonl`, `partial.jsonl`, `gap_scan*.txt` |
| 05:43–05:48 | Closed form under measured costs; 8-node gap scan (mostly cut value 1); scans with cut value ≥ 2 by column generation | A denser 8-node scan that listed every tree was stopped as too slow and replaced by column generation | `closed_form_measured.jsonl`, `colgen_trees_measured_2_92.json`, `gap_scan_8.json`, `gap_scan_cut_values.txt`, `gap_scan_cg.json` |
| 2026-12-09, 01:52–02:00 | Column generation rerun for 8 systems with trees stored; all trees checked and drawn | `general_colgen.py` extended to record trees | `results/2026-12-09/trees_*.json`, `trees_index.json`, `figures/trees/` |
| 2026-12-09, 02:07–02:13 | Trees of ForestColl, the hierarchical schedule, ForestColl's own trees before and after pruning, and the greedy construction exported, checked and drawn | One-server runs repeated with no NICs after the first gave a schedule 6.7% above the bound | `results/2026-12-09/schedules/`, `trees_index.json`, `figures/trees/` |
| 2026-12-09, 05:41 | Sensitivity of the predicted gains to NIC efficiency and to a penalty on multimem | | `results/2026-12-09/sensitivity.jsonl`, `figures/sensitivity.png` |
| 2026-12-09, 17:27 | Measured-cost predictions under three versions of the NVLink cost model, among them the packet cost model of `~/nccl/experiments` | | `results/2026-12-09/packet_model.jsonl` |
| 2026-12-09, 18:10–18:12 | Measured-cost predictions, closed form, sensitivity and measured-cost trees rerun with the packet cost model as the single NVLink cost model; every 1.6 Tb/s NIC case removed from results, figures and stored trees | The 2026-12-04 measured-cost results used flat coefficients from raw counters; gains differ by at most 0.003 | `results/2026-12-09/measured_cost.jsonl`, `closed_form_measured.jsonl`, `sensitivity.jsonl`, `schedules/`, `figures/`; removed files in `removed_1p6Tb/` |
| 2026-12-17, 02:04–02:58 | Unequal systems rerun against two baselines; both baselines checked with ForestColl's own code on 30 equal and 11 unequal systems; column generation for 8 + 7, 8 + 6 and 8 + 4 GPUs at b = 100. Run on the login node `alpha1` (x86_64, no GPU), Python 3.12.3, SciPy 1.18.1, NumPy 2.5.5, networkx 3.7 | `general_lp.py` and `general_colgen.py` had not allowed NIC transfers between GPUs of one server; fixed before these runs. The 2026-12-04 files `hetero.jsonl`, `partial.jsonl` and `general_colgen.jsonl` predate the fix. At b = 50, the column-generation schedules of 8 + 7, 8 + 6 and the server with two NIC-less GPUs stay optimal, because the bound did not change | `results/2026-12-16/` |
| 2026-12-17, 03:15–03:49 | ForestColl with pruning, 242 runs: 14 systems, 11 numbers of trees per root, three hash seeds on 2 equal servers. Same machine and software as the row above | 8 servers left out, because the login node gives about 2 CPU cores and these cases take hours. Unlike the 2026-12-04 run, a tree's single transfer through an NVSwitch stays a plain transfer | `results/2026-12-16/pruning.jsonl`, `pruning_summary.json` |

No GPU was used for any of these runs.

## Files

| File | What it is |
|---|---|
| `hyperarc_lp.py`, `general_lp.py` | Program (equal domains, any system); `COST_MODEL` selects idealized or measured costs |
| `run_checks.py`, `run_grid.py`, `run_regime.py`, `run_measured.py`, `run_unequal.py` | Sweeps |
| `run_baseline_check.py` | Compares both baselines with ForestColl's own code on equal servers |
| `run_hetero.py`, `run_partial.py` | Earlier sweeps of unequal systems, replaced by `run_unequal.py` |
| `run_pruning.py`, `summarize_pruning.py` | ForestColl's trees with pruning, 1 to 10 trees per root |
| `forestcoll_prune.py`, `run_prune_grid.sh`, `compare_prune.py` | Earlier run of pruning with one tree per root and ForestColl's best number |
| `hyper_trees.py`, `run_construct.sh`, `run_construct2.sh` | Greedy construction |
| `colgen.py`, `general_colgen.py`, `run_colgen.sh` | Column generation |
| `packing_bruteforce.py`, `fractional_check.py`, `gap_scan*.py`, `gap_scan_cg.py` | Exactness (listing all trees for small instances, column generation for larger ones) |
| `closed_form_measured.py` | Closed form with two NIC-only shares under measured costs |
| `run_trees.sh`, `run_schedules.sh`, `export_schedules.py`, `draw_trees.py` | Store the trees of every compared schedule and draw each from its JSON file |
| `run_packet_model.py` | Measured-cost predictions under three versions of the NVLink cost model, among them the packet cost model of `~/nccl/experiments` |
| [Milestone source](presentation/milestones.md) | Rebuild [the progress tracker](ForestColl-01-Milestones.html) with `uv run presentation/build_milestones.py` |
| [Report template](presentation/findings.template.html) | Rebuild [the illustrated report](ForestColl-01-Phase-Walkthrough.html) with `python presentation/build_findings.py` |
| `presentation/code_walkthrough/` | Illustrated walkthrough of ForestColl's code and of this study's code, with call chains: `trace_walkthrough.py` records real runs on a small system, `build_walkthrough.py` builds `index.html` from `template.html` |
| `run_sensitivity.py` | Sensitivity of the predicted gains to NIC efficiency and to a penalty on multimem |
| [run_comparison.py](run_comparison.py), [test_comparison.py](test_comparison.py) | ForestColl sweeps, original integrated search, expanded schedule replay and baseline comparisons |
| [Comparison data](results/2026-12-27/comparison) | All six exact schedules and search audits with raw port loads and rates |
| `make_figures.py` | All figures |
| `results/2026-12-04/`, `results/2026-12-09/`, `results/2026-12-16/` | Results and figures; the second holds the stored trees and their drawings, the third the unequal systems and the baseline check |
