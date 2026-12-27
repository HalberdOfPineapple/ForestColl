# Can changing routes or row owners help after optimizing execution order?

Reuse [01](../multimem_optimum/README.md) for switch semantics, [10](../allgather_routes/README.md) and [11](../eight_gpu_allgather/README.md) for standalone route evidence, and [12](../fused_row_waits/README.md) and [13](../streaming_allgather/README.md) for consumer waits. The new CPU search tests discrete dependencies missing from those comparisons.

## E14.1 Which GPU should forward a piece?

### Motivation

A GPU may finish its input late or need one remote piece early. Direct delivery can change order, but only forwarding can share the load of sending a late piece.

### Configuration

| Choice | Values |
|---|---|
| **Routing** | Direct only, balanced trees, unrestricted trees, full multicast alone |
| Fabric | Four GPUs, one send and one receive per GPU per step, idealized data only |
| Data | One equal piece per GPU, every other GPU needs a copy |
| Dependencies | GPU 0 produces at step 0 or 2. GPU 1 has 0 or 3 steps of independent work after receiving piece 0. Omit the already studied case with neither delay. |

### Procedure

Search increasing completion times. A balanced tree set sends three copies per GPU in total, the minimum possible peak send volume for twelve unicast transfers. Try all legal orders, allow forwarding only after receipt, and let full multicast occupy all receive ports for one step.

### Privileged access

None

### Metrics

| Metric | Expected outcome | What it separates |
|---|---|---|
| [M5](../00_common_setup.md) | Forwarding may help with late production | Order alone versus changing senders |

## E14.2 Who should normalize a row?

### Motivation

The owner collects a sum, normalizes the row and distributes it. A busy owner may delay the last row even when communication is balanced.

### Configuration

| Choice | Values |
|---|---|
| **Ownership** | One row per GPU or any assignment |
| Data and operations | Four equal rows on four GPUs. Each full group reduction or multicast takes one exclusive communication step. Normalization takes two steps per row on its owner. |
| Compute availability | All free or GPU 3 busy until step 4 or 8. Compute overlaps communication. |

### Procedure

Enumerate owner sequences in reduction order. Move reductions ahead of broadcasts because swapping an earlier broadcast with a later reduction cannot delay the final broadcast when all broadcasts use the same resource and have no successors. Start computation as soon as each owner is free and broadcast in completion order.

### Privileged access

None

### Metrics

| Metric | Expected outcome | What it separates |
|---|---|---|
| [M5](../00_common_setup.md) | Uneven ownership may help under large delays | Placement versus ordering with the same two-shot communication |

## Decisions after the CPU search

1. Compare the best schedules with direct and multicast alternatives. Retain counterexamples and cases with no benefit.
2. Check whether existing traces support the required delays. Reuse [05](../compute_corun_schedule/README.md) for resource sharing and [09](../fused_kernel_headroom/README.md) for the existing fused baselines. Skip new GPU tests unless a plausible gap remains.
3. Test only the missing comparison on hardware, using the same workload and resources for both schedules. Require correct outputs and a repeatable reduction in layer time before developing a larger solver.
