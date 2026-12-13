# Collective Synthesis with NVLS and Symmetric Memory: Research Questions and Preliminary Experiments
 
Draft of 2026-12-03. Starting point: ForestColl (NSDI '26) and the question of how NVLink SHARP (NVLS) and symmetric memory change the way collective synthesis should be modelled.
 
## 1. Motivation
 
ForestColl turns "synthesize a collective schedule" into "pack spanning trees into a graph with capacities". Its model has one resource, the bandwidth of a directed point-to-point link, and it treats a switch as passive wiring that is removed before trees are built. In-network multicast and aggregation appear only at the end, as a pruning pass over finished trees.
 
NVLS and symmetric memory do not fit that model cleanly:
 
- **The switch computes.** With NVLS, one multimem store reaches many GPUs and one multimem load-reduce pulls a reduction of many buffers. The primitive is a hyperedge that touches one port on one side and many ports on the other. Edge-disjoint tree packing has no native way to count it.
- **Communication is one-sided.** With symmetric memory, peer buffers are mapped into each GPU's virtual address space. A schedule is a set of loads and stores against addresses, with barriers or signal pads for synchronization, in place of matched send/recv pairs.
- **Inside one NVLink domain the throughput problem is nearly trivial.** The topology is a star with uniform ports. The bottleneck cut is a single GPU's port, and one multimem operation already meets it. What remains to optimize there is latency, SM usage and memory traffic, which ForestColl explicitly leaves to the implementation.
- **The collective is no longer a standalone operation.** Fused compute-communication kernels make the unit of synthesis a kernel, and a bandwidth-only graph cannot express contention between compute and communication for SMs and HBM.
 
The gap this plan aims at: recent systems that use these primitives are hand-designed or template-derived, and none has a model that says what is optimal. That is the piece ForestColl supplied for point-to-point links.
 
## 2. Adjacent work
 
Positioning below rests on summaries of these papers, not full reads. Read each one before relying on any novelty claim.
 
| Paper | What it does | What it leaves open |
|---|---|---|
| TIDE, "The Endgame of FSDP Communication" (arXiv 2610.38228) | Zero-copy FSDP collectives on copy engines, NVSwitch multicast and RDMA, evaluated on 64 GPUs | Patterns are fixed (Bruck recursive doubling, Latin-square placement). No lower bounds. Multimem is characterized empirically, with no formal cost model. |
| "Every μs Matters" (arXiv 2607.16100) | Barrier-free low-latency AllReduce kernels inside one scale-up domain, on GB200 NVL72 | Kernel selection is empirical. A performance model is left to future work. Multi-node is out of scope. |
| Purlin (arXiv 2609.36954) | Derives orchestration from layout specifications at compile time, with hardware-specific copy and reduce primitives | Does not search for schedules. Does not model NVLS, which it exposes only as an alternative reduction path. Beyond 8-GPU domains is future work. |
| DySHARP (arXiv 2605.05607) | In-switch computing for MoE with dynamic multimem addressing | Not read. Abstract mentions directional bandwidth imbalance between dispatch and combine, which is close to RQ2. |
| flash-comm (arXiv 2611.06634) | Self-synchronizing collectives for distributed LLM decoding on symmetric memory | Not read. |
| "Demystifying NVSHMEM" (arXiv 2606.05951, HOTI '26) | System-level study of symmetric memory and device-initiated operations | Not read. Useful background for E1. |
 
## 3. Research questions
 
### RQ1. What resources does each primitive consume?
 
A multimem store or load-reduce touches one sender port, the switch, and many receiver ports at once, plus memory on each side. The question is whether a small model predicts throughput: per-GPU NVLink egress, per-GPU NVLink ingress, HBM read bandwidth, HBM write bandwidth, and SM time. Or whether something else saturates first, such as the switch itself.
 
### RQ2. Do the lower bounds change once the primitive is a hyperedge?
 
ForestColl argues that multicast leaves the allgather bound unchanged, since each GPU must still receive N−1 shards. Allreduce is less obvious. A back-of-envelope accounting for a two-phase multimem allreduce, with buffer size M, N GPUs and port bandwidth B per direction:
 
| Per GPU | Egress | Ingress |
|---|---|---|
| Phase 1: each GPU load-reduces its own M/N shard | about M (it is a source for every reader) | M/N |
| Phase 2: each GPU multicast-stores its reduced shard | M/N | about M |
 
If this holds, the two phases load opposite directions of the port. Run back to back they cost about 2M/B. Overlapped, the bound would be near M(1+1/N)/B.
 
**Status: hypothesis.** The arithmetic assumes a multimem load pulls from every group member and that port bandwidth is symmetric. Neither is verified. RQ1 has to confirm both, and DySHARP should be read first to see how much of this it already covers.
 
### RQ3. Does a two-level decomposition keep optimality?
 
Treat each NVLink domain as one supernode whose internal step is a one-shot NVLS operation, and run ForestColl's cut analysis and tree packing only on the scale-out graph between domains. Is the optimum the same as on the full graph? For which collectives? If it is not, what does a counterexample look like?
 
### RQ4. When throughput is not the binding constraint, what is?
 
A relay GPU in a tree spends SMs and memory traffic that a direct load from the owner's buffer does not. TIDE reports that NCCL's default reduce-scatter slowed a concurrent GEMM by 69%, and that remote HBM reads disturb compute more than inbound writes. That suggests push and pull have different costs, which a synthesis objective should include.
 
### RQ5. Which model parameters are invisible from end-to-end timing?
 
This links the synthesis question to intra-kernel probing. If the RQ1 model needs quantities that only per-operation latency inside a kernel can reveal, then the model motivates the probing and the probing validates the model.
 
## 4. Preliminary experiments
 
### E0. Environment check
 
- **Time:** about a day.
- **Goal:** confirm the H100×8 instance can run the experiments at all.
- **Steps:** enable NVLS in NCCL (`NCCL_NVLS_ENABLE`) and check the debug log. Allocate a PyTorch symmetric-memory tensor, rendezvous, and check that the handle has a non-null multicast pointer. Check whether per-link NVLink traffic counters are readable from inside the VM.
- **If it fails:** E1 and E2 need different hardware. E3 is unaffected.
 
### E1. Primitive characterization (RQ1)
 
- **Setup:** minimal kernels using the NCCL device API or NVSHMEM for four primitives: unicast store, unicast load, multimem store, multimem load-reduce.
- **Sweep:** transfer size, number of CTAs, fan-out (2 to 8 group members), number of concurrent groups.
- **Measure:** achieved GB/s, and per-direction link counters if E0 found them.
- **Key tests:**
  - Does a multicast store to 7 peers cost the sender 1× or 7× egress?
  - Does a load-reduce cost each source 1× egress?
  - Do two disjoint multicast groups interfere with each other?
- **Outcome:** either a table of per-primitive resource costs, or evidence that port capacity is not what saturates.
 
### E2. Directional overlap in allreduce (RQ2)
 
- **Setup:** a two-phase multimem allreduce in three variants: phases sequential, phases overlapped on disjoint chunks, and stock NCCL as a baseline.
- **Sweep:** 1 MB to 1 GB.
- **Outcome:** if the overlapped variant approaches M(1+1/N)/B, the hyperedge bound is real and there is a concrete result. If it does not, E1's data should say which resource blocks it.
 
### E3. Offline bound study (RQ3)
 
- **Hardware:** none.
- **Setup:** reimplement ForestColl's Step 1, the maxflow binary search (Algorithm 1 in the paper), with a graph library. Build synthetic topologies: k domains of 8 or 72 GPUs behind one NVSwitch each, joined by a rail or fat-tree scale-out network.
- **Steps:**
  1. Compute x* on the full graph.
  2. Compute x* on the contracted supernode graph and compare.
  3. Replace the switch's edges with hyperedges that use E1's measured costs, and recompute for allreduce.
- **Outcome:** a statement of when decomposition is lossless, with counterexamples where it is not.
 
### E4. Crossover prediction (RQ4, RQ5)
 
- **Setup:** PyTorch's symmetric-memory ops (`one_shot_all_reduce`, `two_shot_all_reduce_`, `multimem_all_reduce_`, `multimem_all_gather_out`) and NCCL.
- **Sweep:** 1 KB to 1 GB, each run alone and with a GEMM running concurrently.
- **Steps:** measure where one variant overtakes another. Then try to predict those crossover sizes using only E1's parameters.
- **Outcome:** a model that predicts crossovers, plus the list of parameters that cannot be fitted from end-to-end numbers. That list is the answer to RQ5.
 
## 5. Order and decision points
 
1. Run E0. Then run E1 and E3 in parallel, since E3 needs no hardware.
2. If E1 gives a clean port-capacity model, run E2. A positive E2 points to a theory-led paper: hyperedge lower bounds plus synthesis.
3. If E1 shows that memory or SM effects dominate, skip to E4. That points to a measurement-led paper where the cost model and the probing are the contribution.
 
## 6. Risks
 
- **Scale.** One 8-GPU domain cannot test anything across domains. RQ3 stays analytical until multi-node or NVL72 access is available.
- **Overlap with recent work.** This area moved fast in the second half of 2026. The papers in Section 2 need a full read before committing.
- **The RQ2 arithmetic.** It is a hypothesis built on unverified assumptions about multimem semantics. E1 exists to check them.
- **API churn.** `torch.distributed._symmetric_memory` is marked alpha, and the NCCL device API has changed across 2.28 to 2.31. Pin versions at E0.
 
## Sources
 
- Zhao et al., "ForestColl: Throughput-Optimal Collective Communications on Heterogeneous Network Fabrics", NSDI 2026. https://www.usenix.org/conference/nsdi26/presentation/zhao-liangyu
- "The Endgame of FSDP Communication: Layout-Aware Collectives on Copy Engines, RDMA, and NVSwitch" (TIDE). https://arxiv.org/pdf/2610.38228
- "Every μs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives". https://arxiv.org/html/2607.16100
- "Purlin: Separating Orchestration from the Datapath of Collectives". https://arxiv.org/pdf/2609.36954
- "Accelerating MoE with Dynamic In-Switch Computing on Multi-GPUs" (DySHARP). https://arxiv.org/html/2605.05607v1
- "flash-comm: Self-Synchronizing Collective Communication". https://arxiv.org/html/2611.06634
- "Demystifying NVSHMEM". https://arxiv.org/html/2606.05951v1
- PyTorch SymmetricMemory announcement. https://dev-discuss.pytorch.org/t/pytorch-symmetricmemory-harnessing-nvlink-programmability-with-ease/2798
- PyTorch Symmetric Memory documentation. https://docs.pytorch.org/docs/main/symmetric_memory.html
- NCCL device API documentation. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html
- NCCL 2.27 release blog (symmetric memory, NVLink and IB SHARP). https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27
 