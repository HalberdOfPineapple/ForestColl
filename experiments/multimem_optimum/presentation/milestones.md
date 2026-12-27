# Does ForestColl benefit from planning with multimem?

AllReduce adds the arrays from all GPUs and returns the sum to every GPU. We wrote a program that chooses which GPU sends each piece and when the switch should copy or sum it. We proved the resulting schedules reach the highest throughput our model allows on six networks.

**At 400 Gb/s per GPU, planning with multimem beats the fastest of the four ForestColl baselines by 29.34% on two servers and 14.29% on four. On eight servers they tie.** ForestColl already uses the network between eight servers as efficiently as possible.

### Main result · 400 Gb/s per GPU

[Model] Eight H100 GPUs per server. Values are predicted GB/s per GPU for large arrays. Higher is faster.

| AllReduce throughput per GPU | 2 servers | 4 servers | 8 servers |
|---|---:|---:|---:|
| ForestColl | 221.025 | 213.895 | 210.286 |
| ForestColl + Joint Planning | 221.025 | 213.895 | 210.286 |
| ForestColl + Pruning | 220.800 | 214.667 | 210.286 |
| ForestColl + Joint Planning + Pruning | 221.025 | 213.895 | 210.286 |
| Multimem-aware optimizer | 285.867 | 245.333 | 210.286 |

**Why three rows match.** Joint planning ties ForestColl on these equal servers. Letting the switch remove local transfers afterward leaves the network cards just as busy, so the whole operation takes the same time.

## The four ForestColl baselines

Consider a single position in the arrays. First the GPUs send their contributions toward a designated GPU, called the root. Then the root distributes the sum.

A **tree** specifies who sends to whom. A **point-to-point transfer** sends data from one GPU to one other GPU. If GPU 0 sends the same piece directly to GPUs 1, 2 and 3, that takes three point-to-point transfers.

With **multimem multicast**, GPU 0 sends the piece once and the switch makes the copies. In the other direction, **load-reduce** lets the switch combine the GPUs’ contributions into a sum. **Pruning** means choosing the tree first, then using these switch operations to remove repeated local transfers.

| Method | How it decides where data goes |
|---|---|
| ForestColl | Choose how to distribute a piece of the sum using point-to-point transfers. Reverse those paths to collect the inputs for that piece. |
| ForestColl + Joint Planning | Choose the collection and distribution paths together. They can differ. The planner uses only point-to-point transfers. |
| ForestColl + Pruning | Select the ForestColl schedule using point-to-point transfers. Then replace repeated local transfers with switch operations. |
| ForestColl + Joint Planning + Pruning | Finish both plans together using point-to-point transfers. Then prune the local transfers, keeping the amount of data assigned to each path. |
| Multimem-aware optimizer | Include the cost of switch operations while choosing paths and how much data to send along each one. For each piece, it can choose point-to-point transfers or a switch operation. |

[ForestColl §§5.5–5.7](../../../notes/papers/26_ForestColl_Throughput-Optimal_Collective_Heterogeneous_Network_Fabrics.pdf#page=9) describe schedule selection, switch processing and joint AllReduce planning. We used the released tree builder and implemented the paper’s joint planning and pruning ideas for H100. The last row is our proposed method.

## Important findings

The first five findings compare predicted AllReduce throughput per GPU for large arrays on servers with eight GPUs each. The sixth covers broadcast from one GPU. The last uses measurements from one H100 server.

### Most of the gain comes from changing how much data each route carries

On two servers at 400 Gb/s per GPU, the optimizer beat ForestColl + Joint Planning + Pruning by **29.34%**. To see how much of that gain required new routes, we kept the same pruned routes and changed only how much data each carried.

| How the planner assigns data to routes | AllReduce GB/s per GPU |
|---|---:|
| ForestColl + Joint Planning + Pruning · keep the original data split | 221.025 |
| Extra experiment · redistribute data over those same pruned routes | 284.028 |
| Multimem-aware optimizer · choose both routes and data split | 285.867 |

Redistributing data recovered **97.2% of the gap** between 221.025 and 285.867 GB/s. The optimizer was **0.65% faster** than that extra experiment.

Across all six networks, the optimizer’s largest advantage over redistribution alone was **2.37%**, on two servers at 800 Gb/s. We then let the planner use both the original and pruned routes in either direction. With that freedom it matched the optimum on **all six networks**.

[Joint planning experiment](../ForestColl-01-Phase-Walkthrough.html#joint) · [Two-server data split](../results/2026-12-24/joint_pruning.jsonl#L1) · [Rates on all six networks](../results/2026-12-27/comparison/comparison.jsonl) · [Results with both route versions](../results/2026-12-27/refit_certificates.jsonl)

### The network between servers determines when faster local transfers help

On eight servers with 400 Gb/s network cards, ForestColl already reached the network limit of **210.286 GB/s**. At a hypothetical 800 Gb/s per GPU, the best of the four baselines reached **234.182 GB/s** and the optimizer reached **298.306 GB/s**. Doubling network capacity opened up a **27.38%** advantage on the same eight servers.

[Server and network comparison](../ForestColl-01-Phase-Walkthrough.html#comparison) · [Eight-server rates](../results/2026-12-27/comparison/comparison.jsonl#L5-L6) · [Which connections filled up](../results/2026-12-27/comparison/replay.jsonl#L5-L6)

### The fastest schedule before pruning can lose after pruning

On two servers at 400 Gb/s, we tested plans with one to nine trees per root. The fastest plan before pruning used three trees per root and reached **220.800 GB/s** both before and after pruning. One tree per root started slower at **210.526 GB/s**, but reached **275.117 GB/s** after pruning.

ForestColl + Pruning chooses the tree count before applying multicast and load-reduce, so it kept the three-tree plan. Comparing the plans after pruning would have picked the one-tree plan.

[Tree-count experiment](../ForestColl-01-Phase-Walkthrough.html#pruning) · [Three-tree run](../results/2026-12-27/comparison/candidates.jsonl#L63) · [One-tree run](../results/2026-12-27/comparison/candidates.jsonl#L65)

### Pruning a joint plan saved local bandwidth without speeding up AllReduce

On two servers at 400 Gb/s, pruning reduced NVLink use from 100% to **73.5% for sending and 74.7% for receiving**. The network cards still ran at **100% in both directions**. Throughput stayed at **221.025 GB/s** because each network card still had to carry the same amount of data.

[Joint planning and pruning results](../ForestColl-01-Phase-Walkthrough.html#joint) · [Bandwidth use before and after pruning](../results/2026-12-24/joint_pruning.jsonl#L1)

### The original multimem search already found routes that can reach the optimum

On **three of six networks**, the original multimem optimizer hit a time limit while checking whether a faster route existed. Even so, its saved schedules matched the optimum to three decimal places on all six networks. On eight servers with hypothetical 800 Gb/s cards, both optimizers reached **298.306 GB/s**.

The difference was in the proof. The original optimizer stored each route’s share of the data as a decimal, leaving four schedules less than one byte per second below the bound. We kept the routes and calculated the shares as exact fractions, proving those routes can reach the limit on **all six networks**.

[All six search outcomes](../ForestColl-01-Phase-Walkthrough.html#search-runs) · [Eight-server search output](../results/2026-12-27/comparison/search_8_92.json) · [Proof for those routes](../results/2026-12-27/comparison/search_8_92.certificate.json)

### Multicast did not raise the speed limit for broadcast from one GPU

Point-to-point transfers alone reached **368 GB/s** with 400 Gb/s cards and **460.421 GB/s** with hypothetical 800 Gb/s cards on all three server counts. At the lower card speed the source server’s network cards filled up. At the higher speed the source GPU could send no faster.

[Broadcast construction](../ForestColl-01-Phase-Walkthrough.html#sourceRates) · [400 Gb/s schedule](../results/2026-12-27/optimal/broadcast_m2_b46.json) · [800 Gb/s schedule](../results/2026-12-27/optimal/broadcast_m2_b92.json) · [All six rates](../results/2026-12-27/optimal/index.json)

### Smaller teams worked on H100, but their speed depended on the operation

We measured one team at a time on a single H100 server. With two, four and eight GPUs, copying each GPU’s block to the whole team (AllGather with multicast) reached **372.3, 373.9 and 374.1 GB/s** per team. Summing the inputs and giving each GPU a different part of the sum (ReduceScatter with load-reduce) reached **337.9, 356.0 and 364.5 GB/s**.

The smaller teams copied data at nearly the same rate but combined inputs more slowly. Whether several smaller teams can speed up an eight-GPU AllReduce remains an open hardware question.

[Hardware experiment and setup](../../multicast_teams/README.md#team-size-and-concurrent-teams) · [Individual runs](../../multicast_teams/results/2026-12-04/teams.jsonl) · [How the medians were computed](../../multicast_teams/analyze_teams.py)

## 1. Why can pruning fall short?

**We proved that both pruning methods can miss the optimum.** The two-server example below uses 400 Gb/s network cards. On eight servers at the same network speed, both versions reach the optimum.

### ForestColl + Pruning · Which schedule gets selected?

ForestColl can construct several trees for each root. Following the paper’s option for keeping schedules small, we tried one through nine trees per root and selected the fastest schedule **before** pruning. Two of those runs explain why the order matters.

| Trees per root | Before pruning · GB/s | After pruning · GB/s | Decision at selection time |
|---:|---:|---:|---|
| 1 | 210.526 | 275.117 | Slower before pruning |
| 3 | 220.800 | 220.800 | Selected, winning the tie with 6 and 9 |

The one-tree schedule has spare network bandwidth. Removing local sends makes it faster. The three-tree schedule already fills the network cards, so removing local sends leaves its speed unchanged.

**The baseline result is 220.800 GB/s.** Choosing the winner after pruning would give 275.117 GB/s. That changes the selection rule.

<details>
<summary>Why even the best choice of a tree and its reverse is limited to 281.309 GB/s</summary>

Allow any number of trees and any split of the data. Require only that each piece use the same tree in reverse for reduction. Even that freedom gives at most 281.309 GB/s here, below the 285.867 GB/s achieved by choosing different routes for the two directions.

Use $m$ servers of $n=8$ GPUs, $N=mn$, local NVLink bandwidth $B=420$ GB/s and usable network card (NIC) bandwidth $b=46$ GB/s per GPU in each direction. A separate local transfer costs $a=1.14$ wire bytes per payload byte at each endpoint. The team size $t$ includes the GPU issuing the operation.

Write $X$ for AllReduce throughput in GB/s per GPU and $z$ for the average number of network sends per broadcast byte, weighted by the fraction of data on each tree. Reduction uses the same number. Reaching every server requires $z\ge m-1$.

Broadcast must reach $N-1$ other GPUs. NIC sends can reach at most $z$ of them on average. To bound what remains, add the NVLink **incoming** traffic of each local broadcast operation and its reverse across all GPUs.

| Matched operations | Incoming wire bytes for the pair | New broadcast recipients, at most |
|---|---:|---:|
| Local send and reverse send | $2a=2.28$ | 1 |
| Multicast and load-reduce on $t$ GPUs | $1.134t+1.125+0.252t$ | $t-1$ |
| Same pair on eight GPUs | $12.213$ | 7 |

Dividing by the number of new recipients gives a lower bound per local delivery. This ratio decreases with team size, so the cheapest possible charge is $h=12.213/7$. Repeated deliveries can only increase the traffic needed.

$$2Xz\le Nb,\qquad Xh(N-1-z)\le NB.$$

Divide the first inequality by two and the second by $h$, then add to eliminate $z$. The minimum number of server crossings gives the other limit.

$$X_{\rm reverse}^* = \min\left\{\frac{Nb}{2(m-1)},\ \frac{N}{N-1}\left(\frac{B}{h}+\frac b2\right)\right\}.$$

**Two trees and their reverses attain the bound.** One sends once to each remote server and multicasts locally. The other uses only NICs, including a remote relay back to the root’s local peers.

Set $z=Nb/(2X_{\rm reverse}^*)$ and place the fraction $(z-m+1)/(N-m)$ on the NIC-only tree in both phases. This interpolates between $m-1$ and $N-1$ NIC sends. Rotate the trees across all roots to distribute the loads evenly.

The pair of switch operations uses 11.375 outgoing and 12.213 incoming wire bytes per server per payload byte. Thus outgoing NVLink also fits. The construction attains the bound for the eight-GPU packet model with $m\ge2$.

[Per-tree traffic counts](../results/2026-12-27/refit_certificates.jsonl) · [Packet costs](../hyperarc_lp.py#L217-L269)

</details>

### ForestColl + Joint Planning + Pruning · What stays busy?

Each GPU has a local connection to the NVSwitch and a network interface card (NIC) for communication between servers. Consider the same two servers at the joint plan’s rate of 221.025 GB/s. The bars show how much bandwidth each connection uses at that rate.

| Bandwidth in use | Before pruning | After pruning |
|---|---:|---:|
| NVLink sending | 100% | 73.5% |
| NVLink receiving | 100% | 74.7% |
| NIC sending | 100% | 100% |
| NIC receiving | 100% | 100% |

**Pruning frees NVLink bandwidth but leaves both NIC directions full.** Every percentage increase in throughput would require the same percentage increase in NIC traffic. The fixed plan therefore stops at 221.025 GB/s.

The new optimizer moves some work back inside each server. It cuts network traffic per GPU from 0.2081 to 0.1609 bytes sent per byte of input. That lets the same network cards sustain 285.867 GB/s.

<details>
<summary>Check the calculation and the default ForestColl run</summary>

At 92% of a 400 Gb/s line rate, each NIC can send $400\times 0.92/8=46$ GB/s. The joint plan sends 3.32995 bytes across all 16 NICs for each input byte per GPU. Dividing by 16 gives 0.20812 per NIC.

Why must the joint plan fill the NICs? With only point-to-point transfers among $N$ GPUs, collecting and distributing a byte each require at least $N-1$ transfers. Total sending capacity therefore limits the rate to $N(B/a+b)/(2(N-1))$, with local bandwidth $B$, local cost $a$ and network bandwidth $b$ per GPU.

Here $N=16$, $B=420$, $a=1.14$ and $b=46$. The plan reaches the limit of 221.025 GB/s, which requires all sending capacity. Pruning leaves the NIC traffic per byte unchanged.

The NIC limit is $46/(3.32995/16)\approx221.025$ GB/s. The new plan needs only 0.16091425 bytes per NIC, so its limit rises to $46/0.16091425\approx285.867$ GB/s.

The default ForestColl run computes the tree count automatically. On this network it chose 3,937 trees per root and reached 221.025 GB/s before and after pruning. The small-tree search accounts for the slight difference between the ForestColl and ForestColl + Pruning rows.

</details>

[Released tree builder](../../../pipeline_allgather.py#L641) · [Pruning](../run_pruning.py#L52-L168) · [Selection](../summarize_pruning.py#L38-L59) · [Joint planning](../run_joint_pruning.py#L65-L110) · [Original runs](../results/2026-12-27/comparison/candidates.jsonl) · [Traffic counts](../results/2026-12-27/comparison/replay.jsonl)

## 2. How fast can one GPU broadcast?

**We derived the speed limit for broadcast and built a schedule that reaches it on equal servers.** Here a single GPU already has the message and sends it to everyone. The calculation covers only distribution, so the rates below differ from AllReduce rates.

Imagine drawing a boundary around the source. If a single multicast reaches three GPUs outside it, one copy of the message crosses the boundary. All three receivers still use bandwidth to accept their copies.

Two boundaries limit broadcast on our networks. Every distinct byte must leave the source GPU and must also leave its server. The lower limit determines the fastest rate.

| NIC per GPU | Source GPU can send | Source server can send | Best broadcast |
|---|---:|---:|---:|
| 400 Gb/s | 414.421 GB/s | 368 GB/s | 368 GB/s |
| 800 Gb/s, hypothetical | 460.421 GB/s | 736 GB/s | 460.421 GB/s |

Assuming each card delivers 92% of its rated speed, a 400 Gb/s NIC carries 46 GB/s. The eight NICs can carry $8\times46=368$ GB/s. **Point-to-point transfers alone reach both limits**, so multicast adds no throughput to this particular broadcast.

<details>
<summary>Derivation from ForestColl’s cut equation and the limit of the argument</summary>

In [ForestColl §4, equation (⋆)](../../../notes/papers/26_ForestColl_Throughput-Optimal_Collective_Heterogeneous_Network_Fabrics.pdf#page=5), AllGather distributes a different $M/N$-byte block from each GPU. A cut must carry the blocks originating inside it to any GPU outside. For single-source broadcast, one $M$-byte message must leave every set containing the source and missing a receiver.

A **cut** partitions the nodes into a set $S$ and everything outside. Suppose GPU 0 sends the same piece to GPUs 1, 2 and 3 outside $S$. One multicast carries one distinct piece across the cut, even though three receiving ports must accept a copy.

Let operation $j$ send from $u_j$ to receivers $D_j$ at payload rate $x_j$. Let $c_{pj}$ be the wire bytes it uses on port $p$ per payload byte and $b_p$ that port’s capacity. Let $S^c$ denote the nodes outside the cut.

$$\mathcal{F}=\left\{x\ge0:\ \sum_j c_{pj}x_j\le b_p\ \text{for each port }p\right\}, \qquad B_x^+(S)=\sum_{j:\ u_j\in S,\ D_j\cap S^c\ne\emptyset}x_j.$$

The set $\mathcal{F}$ contains allocations that fit every port. $B_x^+(S)$ counts an operation once whenever its sender is inside and at least one receiver is outside.

For source $r$ and GPU set $V_c$, every valid schedule satisfies $M\le T_{\rm comm}B_x^+(S)$ on every separating cut. Maximizing over feasible allocations gives the general bound for point-to-point sends and multicast.

$$R^*_{\rm broadcast}\le \max_{x\in\mathcal{F}}\ \min_{S:\ r\in S,\ V_c\cap S^c\ne\emptyset} B_x^+(S).$$

For equal-block AllGather, the left side of the traffic requirement becomes $(M/N)|S\cap V_c|$. This gives the paper’s numerator. Load-reduce combines different inputs and enters the separate reduction argument in [the AllReduce proof](../../../notes/optimality_proof.md#3-what-every-allreduce-must-do-for-one-buffer-position).

For $n$ GPUs per server and at least two servers, local sends provide $B/a=420/1.14$ payload GB/s after packet overhead. The source can also send $b$ GB/s by NIC. A local multicast uses at least the same sending bandwidth per distinct byte, so the two bounds give $R^*_{\rm broadcast}\le\min(B/a+b,nb)$.

![Broadcast rates for two servers](../results/2026-12-27/figures/broadcast_streams.png)

Each green segment shows one stream from a different sending GPU. The orange segment uses the remaining NIC capacity. The horizontal axis shows the combined message rate in GB/s.

With arbitrary multicast groups, the tightest cut can overestimate throughput. The [five-node example](../five_node_broadcast.json) permits 2 units/s across every cut, yet its [fastest verified forwarding schedule](../results/2026-12-27/optimal/five_node.json) delivers only 1.5 units/s.

</details>

[Proof of the broadcast limit](../OPTIMIZER.md#proof-for-a-single-source-on-regular-servers) · [Construction](../multimem_optimal.py#L175-L220) · [General broadcast proof and example](../ForestColl-01-Phase-Walkthrough.html#broadcast-bound)

## 3. What did we implement and prove?

**The optimizer produces two things for each network.** It lists the transfers for every piece of the array and calculates the fastest rate any schedule could achieve. A separate check verifies that the transfers deliver the right sum and achieve that bound.

### How the schedule changes on two servers

Compare ForestColl + Joint Planning + Pruning with the multimem-aware optimizer. In both schedules, each server sums its eight contributions through the switch, then one server sends its partial sum to the other. **The plans differ in how they return the completed sum.**

On two servers at 400 Gb/s, one option is to send the sum across servers once and finish locally. Another is to use the network cards for all 15 deliveries, even sending copies back to GPUs on the root’s own server. That leaves more work for the network cards.

| How the sum reaches every GPU | ForestColl + Joint Planning + Pruning | Multimem-aware optimizer |
|---|---:|---:|
| Cross once, then multicast on both servers | 90.50% | 87.94% |
| Cross once, then send one copy to each of seven local GPUs on each server | 0% | 7.96% |
| Use network cards for every delivery | 9.50% | 4.10% |

Each column divides the full output array among the three routes. **The optimizer cuts the fraction sent entirely over the network from 9.50% to 4.10%.** That frees enough network capacity to raise throughput from 221.025 to 285.867 GB/s.

### Why does the optimizer use point-to-point transfers for 7.96% of the output?

Follow one piece in the [saved schedule](../results/2026-12-27/comparison/allreduce_2_46.json). GPU 0 sends the piece over the network to GPU 8. Now one GPU on each server has it.

- **First server.** GPU 0 sends one copy over NVLink to each of the seven GPUs numbered 1–7.
- **Second server.** GPU 8 sends one copy over NVLink to each of the seven GPUs numbered 9–15.

That makes **seven point-to-point transfers per server**. With multicast, GPU 0 and GPU 8 would each send the piece to their local switch once and let the switch make the copies.

Why choose seven transfers? Multicast also delivers a copy to the GPU that issued it, which already has the piece. Point-to-point transfers skip that extra delivery, saving incoming bandwidth at the cost of more outgoing traffic.

The optimizer assigns 7.96% of the output to this route because that split fills both NVLink directions at the same time.

### How we know the rate is optimal

1. **Check the answer.** Trace each GPU’s input through the additions. Confirm each input appears once in the sum, then check that every GPU receives it.
2. **Check the speed.** Count bytes sent and received on every GPU connection. The busiest connection determines how fast the schedule can run.
3. **Rule out anything faster.** The proof bounds how much traffic any correct AllReduce must generate. The schedule reaches that limit exactly, using fractions so rounding cannot hide a gap.

<details>
<summary>Did the original multimem search miss the optimum?</summary>

Its routes were sufficient in all six runs. On three networks, a step that checks alternative routes hit its time limit. When we divided the data among those same routes using exact fractions, each result reached the proven limit.

[Search code](../colgen.py#L233-L319) · [Check of the original routes](../multimem_optimal.py#L306-L341) · [Results for all six searches](../ForestColl-01-Phase-Walkthrough.html#search-runs)

</details>

**The proof assumes identical servers.** Any GPU can reach any other by NIC without extra shared bottlenecks.

Data can be split arbitrarily and operations on different pieces can overlap. The model excludes compression, coding across array positions and synchronization delays.

[AllReduce proof](../../../notes/optimality_proof.md#4-upper-bound-for-every-schedule) · [Optimizer](../multimem_optimal.py#L132-L173) · [Verifier](../multimem_optimal.py#L242-L276) · [Two-server output](../results/2026-12-27/comparison/allreduce_2_46.json) · [Independent check](../run_comparison.py#L112-L182)

## 4. What happens with faster network cards?

**All six generated AllReduce schedules reached their proven limits.** At 400 Gb/s, adding servers reduces the advantage of planning with multimem. At 800 Gb/s, the network has enough capacity for local transfers to matter even with eight servers.

### Hypothetical H100 configuration · 800 Gb/s per GPU

[Model] Same eight GPUs per server. Values are predicted GB/s per GPU. Compare with the [400 Gb/s results](#main-result--400-gbs-per-gpu).

| AllReduce throughput per GPU | 2 servers | 4 servers | 8 servers |
|---|---:|---:|---:|
| ForestColl | 245.558 | 237.637 | 233.865 |
| ForestColl + Joint Planning | 245.558 | 237.637 | 233.865 |
| ForestColl + Pruning | 245.333 | 237.419 | 234.182 |
| ForestColl + Joint Planning + Pruning | 245.558 | 237.637 | 233.865 |
| Multimem-aware optimizer | 314.103 | 303.971 | 298.306 |

The gain over the fastest of the four baselines is 27.91% on two servers, 27.91% on four and 27.38% on eight. At 400 Gb/s on eight servers, the NICs alone cap AllReduce at 210.286 GB/s. ForestColl reaches that limit, so faster local operations cannot help.

<details>
<summary>Experiment settings and how to reproduce the comparison</summary>

The CPU experiment generated 11 ForestColl schedules per network using hash seed 0. The default search computed its own tree count. Ten additional runs fixed the count at 1 through 10, with counts 1 through 9 eligible for the paper’s small-tree selection.

Each GPU has 420 GB/s of NVLink bandwidth per direction. The model charges each transfer for the payload and the extra bytes sent by the hardware. NIC efficiency is assumed to be 92%, giving 46 or 92 GB/s per direction.

AllReduce throughput is one GPU’s input size divided by the time until all GPUs have the sum. The rates describe a continuous stream of large inputs. Percentage gain is $100\times(\text{optimizer rate}/\text{baseline rate}-1)$.

The independent check expanded every root’s transfers, covering 704 trees and 15,936 operations. The [saved results](../results/2026-12-27/optimal/index.json) also include 24 schedules across broadcast, AllGather, ReduceScatter and AllReduce.

</details>

[Comparison code](../run_comparison.py#L203-L324) · [Results](../results/2026-12-27/comparison/comparison.jsonl) · [Reproduction commands](../OPTIMIZER.md#compare-the-actual-schedules-with-methods-aj) · [Full experiment report](../ForestColl-01-Phase-Walkthrough.html)

## Design decisions and open questions

### Can a switch operation involve just two or four of the eight GPUs?

**Yes.** The hardware tests used teams of two, four and eight GPUs. A team is the group participating in one operation, including the GPU that issues it.

The proof allows smaller teams. On equal servers, a whole team can reach the proven limit even when smaller teams are allowed, so adding them cannot increase that limit. The optimizer currently uses all eight GPUs whenever it issues a switch operation.

<details>
<summary>Hardware results, implementation support and why whole teams suffice</summary>

**[Measured]** Experiment 02 used a single eight-H100 server. Each row below ran one team alone on a 1 GiB payload, with two warm-up passes and 500 timed passes per run. Values are the median of three runs in GB/s per team.

AllGather distributes a different block from each GPU to the entire team. ReduceScatter sums the inputs and leaves each GPU with a different part of the sum.

| Participating GPUs | AllGather using multicast | ReduceScatter using load-reduce |
|---|---:|---:|
| 0–1 | 372.3 | 337.9 |
| 0–3 | 373.9 | 356.0 |
| 0–7 | 374.1 | 364.5 |

These are separate operations on different participant sets. None measures an eight-GPU AllReduce built out of smaller teams. The experiment also ran two disjoint four-GPU teams and four disjoint pairs concurrently.

[Issuer access tests](../../multicast_teams/README.md#self-excluding-teams) · [Team setup in CUDA](../../multicast_teams/mcbench.cu#L403-L438) · [Team layouts](../../multicast_teams/run_teams.py) · [Measurements](../../multicast_teams/results/2026-12-04/teams.jsonl) · [Analysis](../../multicast_teams/README.md#team-size-and-concurrent-teams)

The [flow calculation](../hyperarc_lp.py#L84-L105) counts peers excluding the issuing GPU. Setting `teamSizes=[1,3,7]` allows teams of two, four and eight. The [schedule generator](../multimem_optimal.py#L53-L112) uses every GPU on the server.

A switch operation has a fixed cost for the issuing GPU plus a cost per team member. Each extra participant spreads the fixed cost over more useful recipients or contributors. [Lemma 1](../../../notes/optimality_proof.md#2-prices) gives the inequality, and [Theorem 2](../../../notes/optimality_proof.md#5-the-bound-is-reached) shows how to balance that traffic across GPUs.

If only smaller groups are legal, we need to specify which GPUs can participate together and construct a new schedule. Changing the number of GPUs per server would solve a different problem.

</details>

### Do we need to search for new routes?

**On these six networks, the existing routes suffice if we keep both their original and pruned versions.** In a separate experiment, we first let the planner redistribute data after pruning and use the pruned routes in either direction. That reached 284.028 GB/s on two servers at 400 Gb/s, leaving only 0.65% for the multimem-aware optimizer.

Allowing local point-to-point transfers alongside multicast closed the remaining gap in all six cases. The important change is deciding how much data to send on each route after accounting for the cost of switch operations.

[Evidence for changing the data split](../results/2026-12-27/refit_certificates.jsonl) · [Implementation](../certify_refit.py#L42-L117)

### Will the gain survive on hardware?

**The multi-server rates are predictions.** The next useful test is to run the four baselines and the new schedule on two servers with 400 Gb/s NICs, at several message sizes. That would show how much time the switch operations save after startup and synchronization.
