# Optimality of the AllReduce schedules produced with multicast and load-reduce

**Claim.** On $m$ equal servers, the schedules that the multimem-aware optimizer produces have the highest possible throughput under the port-cost model. No other schedule is faster, whether or not it uses multicast, and whether or not it is built from trees.

This is a statement about the model, not a measurement. The schedules and their predicted speeds are in [the report of plan 01](../experiments/multimem_optimum/README.md).

**Structure of the proof.**

1. Every correct AllReduce must spend a minimum cost per buffer byte, for any prices on the ports (Lemma 3). This gives an upper bound on the speed of every schedule (Theorem 1).
2. A mix of a few explicit trees reaches the smallest of these bounds (Theorem 2), so that bound is the optimum.
3. The optimizer's speed equals this optimum (Corollary 1).

## 1. Model

### System

There are $m \ge 1$ servers with $n \ge 2$ GPUs each, and $N = mn$. Every GPU has four ports: NVLink out and NVLink in, each with capacity $B$, and NIC out and NIC in, each with capacity $b$. Capacities are in wire bytes per second. The network between servers is non-blocking.

### Operations

The table gives the wire bytes that each operation puts on the ports per data byte. All coefficients are $\ge 0$. A *team* is a set $T$ of $t \ge 2$ GPUs of one server that contains the issuer $g$.

| Operation | Effect | Port use per data byte |
|---|---|---|
| Plain store $u \to v$, same server | $v$ receives a value from $u$ | $a$ on NVLink out of $u$; $a$ on NVLink in of $v$ |
| NIC transfer $u \to v$, any two GPUs | $v$ receives a value from $u$ | 1 on NIC out of $u$; 1 on NIC in of $v$ |
| Multicast by $g$ to team $T$ | Every GPU of $T \setminus \{g\}$ receives a value from $g$ | $\mu$ on NVLink out of $g$; for every member of $T$, $M_o$ on NVLink out and $M_i$ on NVLink in |
| Load-reduce by $g$ on team $T$ | $g$ receives the combined values of $T$ | $\Lambda_o$ on NVLink out and $\Lambda_i$ on NVLink in of $g$; for every member of $T$, $\lambda_o$ on NVLink out and $\lambda_i$ on NVLink in |

The two cost models of the study are:

| Costs | $a$ | $\mu$ | $M_o$ | $M_i$ | $\Lambda_o$ | $\Lambda_i$ | $\lambda_o$ | $\lambda_i$ |
|---|---|---|---|---|---|---|---|---|
| Idealized | 1 | 1 | 0 | 1 | 0 | 1 | 1 | 0 |
| Measured (packet cost model) | 1.14 | 1.125 | 0.125 | 1.134 | 0.25 | 1.125 | 1.125 | 0.252 |

**Condition (A).** For every team size $t \ge 2$, a multicast and a load-reduce each use, summed over the team, at least $a$ on NVLink out and at least $a$ on NVLink in:

$$\mu + tM_o \ge a,\quad tM_i \ge a,\quad \Lambda_o + t\lambda_o \ge a,\quad \Lambda_i + t\lambda_i \ge a.$$

All four left sides grow with $t$, so $t = 2$ is enough. For idealized costs they are 1, 2, 2, 1, against $a = 1$. For measured costs they are 1.375, 2.268, 2.5, 1.629, against $a = 1.14$. Condition (A) holds in both models.

### Schedules

A *schedule* is any finite collection of these operations, in any order and with any overlap in time, that performs an AllReduce of $P$ bytes per GPU. It may be asymmetric, may send data more than once, and need not consist of trees.

- **Correctness.** At the end, every GPU's result depends on the input of every GPU, at every buffer position.
- **No coding.** Each transferred data byte belongs to one buffer position. Positions are not compressed or coded together.
- **Causality.** An operation takes a positive time and sends only data that its senders hold when it starts.
- **Speed.** If the schedule takes time $\tau$, then algBW is $X = P/\tau$. On every port, the wire bytes are at most capacity $\times\ \tau$.

Computation inside a GPU and latency are free. This only helps competing schedules, so the upper bound stays valid.

## 2. Prices

Choose prices $p_o, p_i, q \ge 0$ per wire byte, the same on every GPU: $p_o$ for NVLink out, $p_i$ for NVLink in, and $q$ for each NIC direction. Per data byte, the operations then cost:

- plain store: $c_{st} = a(p_o + p_i)$
- NIC transfer: $2q$
- multicast to a team of $t$: $c_{mc}(t) = p_o(\mu + tM_o) + p_i\,tM_i$
- load-reduce on a team of $t$: $c_{lr}(t) = p_o(\Lambda_o + t\lambda_o) + p_i(\Lambda_i + t\lambda_i)$

Define the cheapest cost per sending GPU, $r$, and per receiving GPU, $s$, and the quantity $C$:

$$r = \min\left(\frac{c_{lr}(n)}{n-1},\ c_{st},\ 2q\right),\qquad s = \min\left(\frac{c_{mc}(n)}{n-1},\ c_{st},\ 2q\right),$$

$$C(p_o,p_i,q) = 4q(m-1) + m(n-1)(r+s).$$

**Lemma 1 (full teams are the cheapest).** For $2 \le t \le n$: $c_{mc}(t) \ge (t-1)\,s$ and $c_{lr}(t) \ge (t-1)\,r$.

*Proof.* Both costs have the form $\alpha + \gamma t$ with $\alpha, \gamma \ge 0$. Then $\frac{\alpha + \gamma t}{t-1} = \gamma + \frac{\alpha+\gamma}{t-1}$, which does not increase with $t$. So its value at $t$ is at least its value at $n$, which is at least $s$ or $r$ respectively. $\square$

## 3. What every AllReduce must do for one buffer position

Fix one buffer position and consider only the operations that carry it. Order them by finishing time, with ties in any order. By causality, an operation uses only results of operations that come earlier in this order.

For every GPU $g$, let $K_g$ be the set of GPUs whose input can have influenced what $g$ holds. At the start $K_g = \{g\}$. A store, NIC transfer or multicast adds the sender's set to the set of every receiver. A load-reduce adds the sets of all members to the issuer's set. The sets only grow, and correctness requires $K_g$ to contain all $N$ GPUs at the end.

Call $g$ *complete* when $K_g$ contains all $N$ GPUs. In each operation, the *senders* and *receivers* are:

| Operation | Senders | Receivers |
|---|---|---|
| Store or NIC transfer $u \to v$ | $u$ | $v$ |
| Multicast by $g$ to $T$ | $g$ | $T \setminus \{g\}$ |
| Load-reduce by $g$ on $T$ | $T \setminus \{g\}$ | $g$ |

If $u \in K_v$ and $u \ne v$, there is a chain of operations, in order, that leads from $u$ to $v$. Its first operation has $u$ as a sender. If $u$ and $v$ are in different servers, the chain contains a NIC transfer that leaves the server of $u$, because the other operations stay inside one server. Call a NIC transfer between two servers a *crossing*.

**Lemma 2 (splitting the sequence).** The sequence can be cut into a first part and a second part such that:

- (i) at least $N-1$ different GPUs are senders in the first part;
- (ii) at least $N-1$ different GPUs are receivers in the second part;
- (iii) the first part contains at least $m-1$ crossings.

There is also a cut with (i), (ii) and, instead of (iii):

- (iii′) the second part contains at least $m-1$ crossings.

For both cuts, (iv) the whole sequence contains at least $2(m-1)$ crossings.

*Proof of (i)–(iii).* Let $o^*$ be the first operation after which some GPU is complete, and let $R$ be the set of GPUs complete after $o^*$.

*Case 1: $R = \{\rho\}$.* Cut directly after $o^*$.

- (i) For every $u \ne \rho$ we have $u \in K_\rho$, so $u$ is a sender in the first part.
- (ii) Every GPU other than $\rho$ is still incomplete, so it must receive in the second part.
- (iii) For each of the $m-1$ servers without $\rho$, the input of one of its GPUs has reached $\rho$, so a crossing left that server. These crossings leave different servers, so they are different.

*Case 2: $|R| \ge 2$.* Only a multicast changes the sets of several GPUs, so $o^*$ is a multicast, with issuer $g$, and $R \subseteq T \setminus \{g\}$. The issuer $g$ is incomplete, because no GPU was complete before $o^*$ and $o^*$ does not change $K_g$. Cut directly before $o^*$, so that $o^*$ belongs to the second part.

- (i) Let $u \ne g$, and choose $\rho \in R$ with $\rho \ne u$, which is possible because $|R| \ge 2$. After $o^*$, $u \in K_\rho$. So before $o^*$, $u \in K_\rho$ or $u \in K_g$. Both $\rho$ and $g$ differ from $u$, so $u$ is a sender in the first part. This holds for all $N-1$ GPUs other than $g$.
- (ii) The GPUs of $R$ receive in $o^*$. All GPUs outside $R$ are incomplete after $o^*$ and must receive later. So all GPUs receive in the second part.
- (iii) Let $S$ be a server other than that of $g$, and let $u \in S$. The GPU $\rho$ chosen above is in the server of $g$. So before $o^*$ the input of $u$ had reached a GPU outside $S$, and a crossing had left $S$. This gives $m-1$ different crossings in the first part.

*Proof of (iii′).* Reverse the order of the sequence and the direction of every operation. A multicast becomes a load-reduce and the reverse. A chain from $u$ to $v$ becomes a chain from $v$ to $u$. In the original sequence chains exist for all ordered pairs, so they also exist in the reversed one, and (i)–(iii) apply to it. Reversal exchanges senders with receivers and the first part with the second part. Read in the original order, this is a cut with (i), (ii) and (iii′).

*Proof of (iv).* For $m = 1$ there is nothing to show. For $m \ge 2$, let $K_S$ be the union of $K_g$ over the GPUs $g$ of server $S$. Only a crossing can change $K_S$, and it changes it for one server only. At the start no $K_S$ contains all $N$ GPUs, and at the end all do. Let $S_0$ be the first server for which it does, through the crossing $e$. Up to and including $e$, the inputs of each of the other $m-1$ servers have reached $S_0$, so a crossing has left each of them. After $e$, each of these $m-1$ servers still lacks an input, so a crossing must enter each of them. These are $2(m-1)$ different crossings. $\square$

**Lemma 3 (minimum cost).** For all prices $p_o, p_i, q \ge 0$, every correct schedule spends at least $C(p_o,p_i,q)$ on every buffer position.

*Proof.* Take a cut from Lemma 2. Let $x_1$ and $x_2$ be the numbers of NIC transfers in the first and second part.

*First part.* Compare the cost of each operation with $r$ times its number of senders.

- A plain store has one sender and costs $c_{st} \ge r$.
- A multicast has one sender and costs at least $c_{st} \ge r$, by condition (A).
- A load-reduce on a team of $t$ has $t-1$ senders and costs at least $(t-1)r$, by Lemma 1.
- A NIC transfer has one sender and costs $2q = r + (2q - r)$, where $2q - r \ge 0$.

By (i) there are at least $N-1$ senders, so the first part costs at least $(N-1)r + (2q-r)x_1$.

*Second part.* The same argument with receivers, using Lemma 1 for multicasts and condition (A) for load-reduces, gives at least $(N-1)s + (2q-s)x_2$.

*NIC terms.* By (iv), $x_1 + x_2 \ge 2(m-1)$.

- If $s \ge r$, use the cut with (iii), so $x_1 \ge m-1$. Then $(2q-r)x_1 + (2q-s)x_2 = (2q-s)(x_1+x_2) + (s-r)x_1 \ge (m-1)\big[2(2q-s) + (s-r)\big] = (m-1)(4q-r-s)$.
- If $s < r$, use the cut with (iii′), so $x_2 \ge m-1$. Then $(2q-r)x_1 + (2q-s)x_2 = (2q-r)(x_1+x_2) + (r-s)x_2 \ge (m-1)(4q-r-s)$.

*Sum.* The total cost is at least

$$(N-1)(r+s) + (m-1)(4q-r-s) = 4q(m-1) + (N-m)(r+s) = C,$$

because $N - m = m(n-1)$. $\square$

## 4. Upper bound for every schedule

**Theorem 1.** For all prices $p_o,p_i,q \ge 0$ with $C(p_o,p_i,q) > 0$, every schedule satisfies

$$X \le \frac{N\,(p_oB + p_iB + 2qb)}{C(p_o,p_i,q)}.$$

*Proof.* By Lemma 3 and the no-coding assumption, the total priced port use is at least $P\,C$. By the port limits it is at most $\tau N(p_oB + p_iB + 2qb)$. Divide by $\tau C$ and use $X = P/\tau$. $\square$

## 5. The bound is reached

Consider three broadcast trees from a root GPU:

- **Multimem tree ($H$):** the root sends by NIC to one GPU of every other server; in every server, one GPU that holds the data multicasts to its whole server.
- **Plain NVLink tree ($L$):** the same NIC transfers; in every server, plain stores reach the other $n-1$ GPUs.
- **NIC-only tree ($F$):** $N-1$ NIC transfers reach all GPUs. For $m \ge 2$, transfers between servers are enough.

The three reduction trees are their reversals, with load-reduce in place of multicast. The table gives the total port use of each tree per data byte.

| Tree | NVLink out | NVLink in | NIC, each direction |
|---|---|---|---|
| Broadcast $H$ | $m(\mu + nM_o)$ | $mnM_i$ | $m-1$ |
| Reduction $H$ | $m(\Lambda_o + n\lambda_o)$ | $m(\Lambda_i + n\lambda_i)$ | $m-1$ |
| Broadcast or reduction $L$ | $m(n-1)a$ | $m(n-1)a$ | $m-1$ |
| Broadcast or reduction $F$ | 0 | 0 | $N-1$ |

At given prices, the cheapest of the three broadcast trees costs $2q(m-1) + m(n-1)s$, and the cheapest of the three reduction trees costs $2q(m-1) + m(n-1)r$. For $F$, this uses $N-1 = (m-1) + m(n-1)$. The two minima add up to $C$.

**Program (T).** Let $w_j$ and $v_j$ be the data bytes per second that each root puts on its broadcast and reduction trees of shape $j \in \{H, L, F\}$. Maximize $N\sum_j w_j$ subject to $w, v \ge 0$, $\sum_j w_j = \sum_j v_j$, and

$$\sum_j \big(w_j\,\mathrm{use}(\text{broadcast } j) + v_j\,\mathrm{use}(\text{reduction } j)\big) \le (B, B, b)$$

for NVLink out, NVLink in, and each NIC direction. Let $X^*$ be its optimal value.

**Theorem 2.** $X^*$ is the maximum throughput over all schedules, and a mix of at most these six tree shapes reaches it.

*Proof that $X^*$ can be reached.* Number the GPUs $(d, i)$ and give every GPU the trees of root $(0,0)$ shifted by $(d,i) \mapsto (d + d' \bmod m,\ i + i' \bmod n)$. Exactly one shift maps any given GPU to any other. So, over all $N$ shifts, every port of a given type carries exactly the total use of that type by one root's trees. The constraints of (T) therefore guarantee that every port stays within its capacity. Each root reduces and broadcasts the same share, so the trees form an AllReduce with rate $N\sum_j w_j$. All trees run as pipelines. The start-up time does not grow with $P$, so algBW approaches this rate for large $P$.

*Proof that nothing is faster.* (T) is feasible, since all rates can be 0. It is bounded, since every tree uses some port. By strong duality of linear programming, $X^*/N$ equals the minimum of $p_oB + p_iB + 2qb$ over prices $p_o, p_i, q \ge 0$ and a number $y$, the dual variable of $\sum w_j = \sum v_j$, subject to:

- cost of broadcast tree $j$ $\ge 1 - y$, for every $j$;
- cost of reduction tree $j$ $\ge y$, for every $j$.

A suitable $y$ exists exactly when the cheapest broadcast tree and the cheapest reduction tree together cost at least 1, that is, when $C(p_o,p_i,q) \ge 1$. So there are prices with $C \ge 1$ and $N(p_oB + p_iB + 2qb) = X^*$. By Theorem 1, every schedule has $X \le X^*/C \le X^*$. $\square$

**Corollary 1 (the optimizer's output).** A schedule produced by the optimizer for equal servers is optimal among all schedules if and only if its speed equals $X^*$. Column generation guarantees this equality whenever it stops after exact pricing.

*Proof.* The first sentence is Theorem 2. For the second: when exact pricing finds no improving tree, the master program's value is the maximum over all trees the optimizer may use. These include the six shapes above, so the value is at least $X^*$. By Theorem 2 it is at most $X^*$. $\square$

When pricing hits its time limit, the direct comparison with $X^*$ still decides. Section 7 makes this comparison for the recorded runs.

**Corollary 2 (multicast or not).** Schedules without multicast and load-reduce are included in Theorems 1 and 2. So if the optimum uses multicast, no schedule without it is faster. If the optimum does not use multicast on some system, no use of multicast would make it faster there.

## 6. Closed form for idealized costs

**Corollary 3.** With idealized costs, $m \ge 2$ and $n \ge 3$:

$$X^* = \min\left(\frac{Nb}{2(m-1)},\ \ \frac{N\,[\,2(n-1)B + (n+1)b\,]}{2(n+1)(N-1)}\right).$$

*Proof of the upper bound.* Use Theorem 1 twice.

- Prices $p_o = p_i = 0$, $q = 1$ give $r = s = 0$ and $C = 4(m-1)$. This is the first term.
- Prices $p_o = p_i = 2(n-1)$, $q = n+1$ give $\frac{c_{mc}(n)}{n-1} = \frac{c_{lr}(n)}{n-1} = 2(n+1) = 2q$ and $c_{st} = 4(n-1) \ge 2(n+1)$ for $n \ge 3$. So $r = s = 2(n+1)$ and $C = 4(n+1)(m-1) + 4(n+1)m(n-1) = 4(n+1)(N-1)$. This is the second term.

*Proof that it is reached.* A pair of multimem trees uses $m(n+1)$ on each NVLink direction and $2(m-1)$ on each NIC direction. A pair of NIC-only trees uses $2(N-1)$ on each NIC direction.

- If $b \le \frac{2(m-1)B}{m(n+1)}$, use only multimem trees with rate $\frac{b}{2(m-1)}$ per root. The NICs are full and NVLink is within its limit. The speed is the first term.
- Otherwise, use multimem trees with rate $h = \frac{B}{m(n+1)}$ and NIC-only trees with rate $f = \frac{b - 2(m-1)h}{2(N-1)} > 0$ per root. NVLink and the NICs are both full, and $N(h+f)$ is the second term. $\square$

In the first case the optimal schedule is the hierarchical schedule. In the second case, part of the data moves to NIC-only trees to relieve NVLink.

## 7. The schedules of the report

$X^*$ was computed in exact rational arithmetic, with a primal and a dual solution of equal value for each system. The last column compares it with the speed recorded for column generation in `experiments/multimem_optimum/results/`. All numbers are model predictions for $n$ GPUs per server.

| Costs | $m$ | $n$ | $B$ (GB/s) | $b$ (GB/s) | $X^*$, exact (GB/s) | $X^*$ (GB/s) | Relative difference from the recorded speed |
|---|---|---|---|---|---|---|---|
| Idealized | 2 | 8 | 478 | 100 | 60736/135 | 449.896 | < 1e-15 |
| Idealized | 2 | 8 | 478 | 200 (hypothetical NIC) | 67936/135 | 503.230 | < 1e-15 |
| Idealized | 4 | 8 | 478 | 50 | 800/3 | 266.667 | < 1e-15 |
| Idealized | 4 | 8 | 478 | 100 | 121472/279 | 435.384 | < 1e-15 |
| Idealized | 4 | 8 | 478 | 200 (hypothetical NIC) | 135872/279 | 486.996 | < 1e-15 |
| Idealized | 2 | 16 | 478 | 100 | 256640/527 | 486.983 | < 1e-15 |
| Idealized | 8 | 8 | 478 | 100 | 242944/567 | 428.473 | < 1e-15 |
| Measured | 2 | 8 | 420 | 46 | 56465216/197523 | 285.867 | < 1e-15 |
| Measured | 2 | 8 | 420 | 92 | 323490464/1029885 | 314.103 | < 1e-15 |
| Measured | 4 | 8 | 420 | 46 | 736/3 | 245.333 | < 1e-15 |
| Measured | 4 | 8 | 420 | 92 | 646980928/2128429 | 303.971 | < 1e-15 |
| Measured | 2 | 16 | 420 | 92 | 2931011392/8680341 | 337.661 | < 1e-15 |
| Measured | 8 | 8 | 420 | 92 | 81029808/271633 | 298.306 | < 1e-15 |

The recorded speeds are floating-point numbers, so this column is a numerical comparison. The exact value $X^*$ and its optimality do not depend on it.

Lemma 3 was also tested by exhaustive search. For one buffer position, the search found the cheapest correct AllReduce over all sequences of operations and all team sizes, without assuming trees. It matched $C$ exactly in all 360 cases: up to 4 GPUs, random integer prices, both cost models. This supports the lemma but is not part of the proof.

## 8. Unequal servers

Theorem 2 needs equal servers, because it shifts one root's trees to all GPUs. Two upper bounds still hold for every schedule. Parts (i) and (ii) of Lemma 2 do not use equal server sizes either.

**Proposition 1 (NIC limit of one server).** Let $m \ge 2$, and let $\beta_S$ be the total NIC capacity of server $S$ per direction. Then $X \le \beta_S$.

*Proof.* For every buffer position, the result in $S$ depends on inputs from outside, so at least one byte enters $S$ through its NICs. $\square$

**Proposition 2 (two servers, idealized costs).** Let the servers have $n_1, n_2 \ge 3$ GPUs, $N = n_1 + n_2$, and NIC capacity $b$ per GPU. If NIC transfers inside a server are not allowed, then

$$X \le \frac{1}{N-1}\left(\frac{n_1(n_1-1)}{n_1+1}B + \frac{n_2(n_2-1)}{n_2+1}B + \min(n_1,n_2)\,b\right).$$

*Proof.* Let server 2 be the smaller one. Set the price of both NVLink directions in server $d$ to $p_d = \frac{n_d-1}{n_d+1}$, the price of both NIC directions to 1 in server 2, and to 0 in server 1. Then every operation costs at least 1 per sender and at least 1 per receiver:

- Every NIC transfer connects the two servers, so it uses exactly one NIC port of server 2 and costs 1.
- A plain store costs $2p_d \ge 1$, because $n_d \ge 3$.
- A multicast or load-reduce on a team of $t$ costs $(t+1)p_d \ge t-1$, because $\frac{t+1}{t-1} \ge \frac{n_d+1}{n_d-1}$. It also costs at least $3p_d \ge 1$.

By (i) and (ii) of Lemma 2, every buffer position costs at least $2(N-1)$. The priced capacity per second is $2n_1p_1B + 2n_2p_2B + 2n_2b$. Divide as in Theorem 1. $\square$

| System (idealized costs, $B$ = 478 GB/s) | Upper bound (GB/s) | From | Recorded schedule (GB/s) |
|---|---|---|---|
| 8 + 7 GPUs, $b$ = 50 | 350 | Proposition 1 | 350.000 |
| 8 + 6 GPUs, $b$ = 50 | 300 | Proposition 1 | 300.000 |
| Server with two GPUs without NIC + full server, $b$ = 50 | 300 | Proposition 1 | 300.000 |
| 8 + 7 GPUs, $b$ = 100, no NIC transfers inside a server | 441.694 | Proposition 2 | 441.694 |

The recorded schedules reach these bounds to floating-point precision. The bounds are proved; that the schedules reach them is checked numerically only. The last row is optimal only among schedules without NIC transfers inside a server. `general_lp.py` had this restriction until 2026-12-16. Without it, column generation builds a faster schedule of 445.266 GB/s, which meets the program's bound. That shows it is the best among tree schedules; this document does not prove it for all schedules.

## 9. What is not proved

- **Other topologies.** For an arbitrary topology, column generation with exact pricing proves optimality among tree schedules only. Whether the max-flow condition is always exact for domain-wide multicasts remains a conjecture.
- **Other schedules of the report.** The result applies to the optimizer's schedules, not to the greedy construction or to ForestColl's trees with pruning.
- **Real hardware.** The proof takes the cost coefficients and port ceilings as given. A different coefficient can change which schedule is optimal. Latency, chunk size and synchronization are not modelled, so the result concerns throughput for large buffers.
- **Coding or compression** across buffer positions is excluded.
