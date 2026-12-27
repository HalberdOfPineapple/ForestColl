# Certified multimem schedules

The optimizer emits a schedule and a mathematical upper bound for the same model. **Verification requires exact equality of the feasible rate and the bound.** A solver timeout, a small numerical gap or a cut value alone cannot pass this test.

## Quick start

Run from `experiments/multimem_optimum`. The exact CLI needs only Python 3.10+ and the files in this directory. The existing floating-point search, experiment runner and tests use the ForestColl environment.

```bash
python3 multimem_optimal.py solve broadcast --servers 2 --gpus 8 --nvlink 420 --nic 46 --root 0 > broadcast.json
python3 multimem_optimal.py verify broadcast.json
python3 multimem_optimal.py solve allreduce --servers 2 --nvlink 420 --nic 46 > allreduce.json
python3 multimem_optimal.py verify allreduce.json
python3 multimem_optimal.py audit results/2026-12-09/schedules/optimum_measured_k2_n8_b46.json > audited.json
python3 multimem_optimal.py verify audited.json
python3 multimem_optimal.py graph five_node_broadcast.json > graph.json
python3 multimem_optimal.py verify graph.json
```

The first command takes **effective GB/s in each direction per GPU**. A 400 Gb/s NIC at the assumed 92% efficiency gives 46 GB/s.

The packet model is called `measured` in the code. Use `--cost ideal` for payload-only costs. Both are predictions.

The existing column generator can also emit an audited result with `python colgen.py --k 2 --n 8 --B 420 --b 46 --cost measured --certificate-output new.json`.

Its stdout retains the floating-point result. The certificate path must be new. The direct solver skips the mixed-integer search entirely on equal servers.

### Which command answers which question?

| Question | Command | Proof |
|---|---|---|
| Can one GPU distribute the same array to all peers? | `solve broadcast` | Source and server cuts plus a matching construction |
| Can every GPU distribute its own equally sized block? | `solve allgather` | A broadcast cost bound summed over all roots |
| Can every GPU collect its block of element-wise sums? | `solve reducescatter` | The corresponding bound for reduction |
| Can every GPU obtain the full sum? | `solve allreduce` | Joint port prices and a matching reduction and broadcast schedule |
| Can an arbitrary set of multicast groups deliver one stream? | `graph FILE` | Exact fractional packing with a cheapest-delivery check |
| Do these saved AllReduce routes suffice? | `audit FILE` | Replay, score the original proportions, then solve on just these routes and compare with the system optimum |

## What the verifier checks

The regular model has m equal servers, n ≥ 2 GPUs per server and N = mn. Each GPU has independent NVLink send and receive capacities B, and NIC send and receive capacities b.

The network is nonblocking and any pair of GPUs can communicate by NIC. For multiple servers, b must be positive. Each server supports a whole-server multicast and load-reduce with issuer participation.

All streams can be divided arbitrarily. Transfers obey data dependencies. The model charges only port traffic with [the established ideal or packet costs](hyperarc_lp.py).

It excludes coding across positions, compression, startup and synchronization costs. Real kernels can be slower. Changing the topology, semantics or cost coefficients requires a new proof.

A GPU has ID server × n + local index. Each stream has a rate in GB/s as a fraction and an ordered list of steps.

A step is `["nic", u, v]`, `["nvlink", u, v]`, `["multicast", issuer]` or `["load_reduce", issuer]`. Group membership follows from the issuer’s server. Reduction steps are already in execution order.

For an individual broadcast, `rotate` is false. The listed steps run at the listed rates from the selected source.

For the other collectives, `rotate` is true. Each stream represents N copies of the root-0 plan at 1/N of its listed rate.

For root (d,i), shift every (a,j) to ((a+d) mod m, (j+i) mod n). The shifts act transitively and exactly once, so summing the base plan’s port loads by type and dividing by N gives each GPU's load.

Every broadcast sender must hold the piece when sending. For reduction, each GPU starts with one contribution. A send combines its partial sum with the receiver’s and consumes the sender’s copy.

A load-reduce consumes the participating partial sums and keeps their sum at the issuer. Inputs are disjoint by induction. Only the intended root may survive, so nothing was omitted or counted twice.

Divide a root's block into stream fractions in listed order. In AllReduce, intersect the reduction and broadcast intervals to form chunks.

Each chunk uses its assigned reduction stream first and its assigned broadcast stream second. The block boundaries can differ between phases.

In steady state, stage j of every stream can carry the chunk from j pipeline periods ago. Fractional bandwidth reservations keep every port feasible.

Filling and draining the pipeline takes a fixed number of periods for a fixed set of streams. The certified rate is the large-buffer limit.

The verifier reads the model from the certificate. Check that it matches the intended hardware and operation set.

It verifies the schedule, prices and throughput, independent of the search. Audit metadata is informational. To verify the relation to a legacy file, rerun `audit` on that file.

## Proof for a single source on regular servers

Let a denote the wire cost of a local send at each endpoint and L = B/a. A broadcast uses point-to-point sends and multicast. The source must send every distinct byte at least once.

Each local send costs a on its output and a multicast costs at least a there, including the issuer’s member traffic. The source can therefore emit at most L + b useful GB/s. If m ≥ 2 every byte must also leave its server, whose n NICs send at most nb GB/s.

**The optimum is min(L + b, nb) for m ≥ 2.** For one server only the first bound applies. These statements require the full NIC fabric described above.

For a proof of attainability take source (0,0) and set t = min(b, L/(n−1)). Send n distinct streams of rate t, numbered 0 through n−1.

1. For every stream i > 0, distribute it along the local chain 0 → 1 → … → n−1 on server 0. Stream 0 starts at the source and skips this step.
2. For each i, send from GPU i on server 0 to GPU i on server 1. Repeat to the next server until reaching server m−1. Every remote server distributes stream i along the cyclic local chain starting at i, stopping after n−1 hops.
3. For stream 0 only, each GPU j > 0 on the last server sends to GPU j on server 0. This reaches the peers skipped in step 1.

Each GPU sends and receives at most (n−1)t on local links and at most t through its NIC. Use remaining NIC bandwidth b−t for one additional chain visiting every GPU once, cycling servers before advancing the GPU index.

The sum is nt + b−t = min(nb, L+b). With one server, run two chains at L and b over the two independent resources.

In these cases unicast already attains the bound. The optimizer need not issue a multicast to certify optimality in a model that permits it.

## Proof for simultaneous roots

Give NVLink sends, NVLink receives and NIC sends nonnegative prices α, β, γ per wire byte. NIC receives have the same total load as sends.

For each phase d, let P be the price of one local send, and S_d the aggregate price of its whole-server switch operation including the issuer. Let K, U and H count the network sends, local sends and switch operations per piece.

The cuts around servers require K ≥ m−1. Cuts around GPUs require K + U + (n−1)H ≥ N−1. Reverse the arrows for reduction counting, preserving actual port costs.

After the mandatory m−1 crossings, each of the remaining N−m deliveries costs at least min(γ, P, S_d/(n−1)). The lower bound on cost per byte in phase d is

    C_d = (m−1)γ + (N−m) min(γ, P, S_d/(n−1)).

Consequently, throughput times the sum of the required phase costs cannot exceed N[B(α+β)+bγ]. Only the broadcast term applies to AllGather and only reduction to ReduceScatter. Both terms apply to AllReduce.

The [existing AllReduce proof](../../notes/optimality_proof.md) also establishes the combined bound for interleaved uncoded operations under its hypotheses. Its prices correspond to α = p_o, β = p_i, γ = 2q.

Each choice attaining the minimum has a complete tree of that cost. Use one network entry per remote server followed by either a group operation or local point-to-point sends, or send entirely over NICs. For reduction reverse the tree.

The three possible phase prices are exactly the costs of those trees. For AllReduce a column pairs any broadcast and reduction trees. Any two nonnegative vectors with the same sum can be paired by splitting streams, so this does not restrict achievable shares.

The dual of the rate packing problem minimizes priced capacity subject to the cheapest complete column costing at least one. The preceding argument covers every legal tree.

The solver obtains rational prices, and the verifier recomputes the lower cost formula and checks equality with the achieved rate. In particular the bound does not depend on the subset of routes searched by the old optimizer.

## Arbitrary groups and shared capacities

See [five_node_broadcast.json](five_node_broadcast.json) for the input format. Nodes are integers starting at 0. By default all nodes are destinations.

Set `targets` to a list of IDs when the graph includes relays. Each operation has one informed sender, a receiver list, and a sparse map of resource costs per byte.

Put the same resource name in all operations sharing a port, with its budget in `resources`. Account for issuer and receiver costs explicitly.

Each operation must have positive cost on at least one resource. Output steps are zero-based operation indices.

For any nonnegative prices, a state is the set of nodes already holding one piece. Each permitted operation adds its receivers if its sender is informed.

Nonnegative costs let us omit operations adding no receivers. Every legal delivery appears as a path to a state containing all targets. A shortest path therefore finds the minimum price over all complete deliveries.

The solver starts without columns. It solves the restricted fractional packing exactly, adds a delivery costing less than one at its current dual prices, and repeats until none exists. Each addition is new and there are finitely many useful paths.

The verifier independently checks the listed rates and loads and reruns the shortest-path test.

A price of at least one per delivery bounds every attainable rate by the priced capacity. Equal feasible rate certifies optimality. An unreachable target gives rate zero.

The informed-set search can visit exponentially many states. Use it for small general graphs.

The regular construction avoids that search. Neither approach models network coding or finite-message GPU execution.

## Checking old outputs

`audit` accepts the full-fabric regular AllReduce JSON from `colgen.py` with `trees`. It reconstructs the actual paths, orders them, reverses reduction edges and recomputes loads.

It rejects malformed or incomplete routes. A flow allocation or summary row without trees is insufficient.

- `normalizedRate` is the maximum rate at the saved proportions, normalized separately for each phase to remove sum drift of at most 10⁻⁹. All comparisons after parsing are exact.
- `originalSharesExact` requires the saved shares to sum exactly to one and attain the optimum. `normalizedOptimal` tests the normalized proportions.
- `originalTreesSuffice` tests the best split on just the saved routes. When true the output certificate uses those routes with exact shares. Otherwise the output is a replacement schedule and `bestRateOnOriginalTrees` records the restricted optimum.

To reproduce the audit and system sweep, use `python run_optimal.py results/YYYY-MM-DD/optimal` with a new directory. Run `python -m unittest -v test_multimem_optimal` for correctness and rejection tests.

## Compare the actual schedules with methods A–J

Run the [AllReduce comparison](README.md#allreduce-throughput-against-all-ten-references) from this directory in the ForestColl environment. Pick a new output directory. The run uses the CPU and takes several minutes because the original mixed-integer search has a 120-second limit per tree search.

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_comparison.py results/$(date -u +%F)/comparison-rerun --workers 12
python -m unittest test_comparison test_multimem_optimal
```

The runner imports the upstream ForestColl algorithm. During candidate generation only, SciPy computes maximum flow for bounded integer graphs.

NetworkX handles fractional capacities. The runner checks the 44 overlapping seed-0 candidates against the December 16 archive, including tree counts and all four bandwidth fields.

| Output under [comparison](results/2026-12-27/comparison) | What to inspect |
|---|---|
| [environment.json](results/2026-12-27/comparison/environment.json), [candidates.jsonl](results/2026-12-27/comparison/candidates.jsonl) | Software, host, seed and the 66 ForestColl candidates |
| [allreduce_2_46.json](results/2026-12-27/comparison/allreduce_2_46.json) | Exact output for two servers and 46 GB/s effective NIC bandwidth per GPU. The other five files follow the same naming convention. |
| [replay.jsonl](results/2026-12-27/comparison/replay.jsonl) | Wire bytes on every GPU port from the expanded schedules, limiting ports, shares for the joint plans and the separate flow calculation |
| [search_2_46.json](results/2026-12-27/comparison/search_2_46.json), [search_2_46.certificate.json](results/2026-12-27/comparison/search_2_46.certificate.json) | Original column generation output and the audit of those specific trees |
| [comparison.jsonl](results/2026-12-27/comparison/comparison.jsonl) | All ten reference rates, exact schedule rate, gain in percent over each reference and the gap for the original search |

The comparison uses the original proportions for method I after normalizing each phase to one. It separately tests whether an exact split on those trees can attain the upper bound. The replay reads only the stream steps and relative shares, expands every root and uses a bit per input GPU to detect omitted or duplicate contributions.

The reported speeds are steady-state predictions with packet costs. The data include no multi-server kernel timings.
