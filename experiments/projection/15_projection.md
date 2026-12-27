# Does starting normalization before the projection finishes save layer time?

## E15.1 Which complete chain should we optimize?

### Motivation

The earlier standalone runs omit the residual, normalization and final distribution. The saved traces lack per-group completion times. Split the actual work into contiguous row groups to measure the cost and benefit directly.

### Configuration

| Choice | Values |
|---|---|
| **Implementation** | Matrix multiply with NCCL sum then local normalization, ThunderKittens fused sum then local normalization, ThunderKittens remote additions then multicast normalization, or local matrix multiply then switch reduction and multicast normalization |
| **Group count and timing** | One group, two or four groups in sequence or on overlapping streams for the switch path |
| Data | Eight H100 GPUs, bfloat16, 16384 rows, 8192 output columns, 1024 input columns per GPU. Same residual and scale on each GPU, epsilon 0.00001. Replicate only normalized output. |
| Timing | CUDA graphs, randomized batches, new output allocation outside timing, include resets for additive writes |

### Procedure

1. Compare complete outputs with a reference that sums local matrix products in float32. Reject nonfinite results or relative root mean square error above 0.02. Vary inputs between confirmation runs.
2. Search using three rounds. Compare the same groups with and without overlap to isolate scheduling from smaller matrix operations.
3. Evaluate the most informative alternatives on fresh inputs. Change one assumption based on observed results before expanding the workload set.

### Privileged access

None

### Metrics

| Metric | Expected outcome | What it separates |
|---|---|---|
| [H20](../00_common_setup.md) | Smaller groups may hide switch time | Screening |
| H18, H21 | An advantage should persist on fresh inputs | Full chain latency and paired savings |
| H22 | Small differences due to reduction order | Numerical error |

2026-12-23: The first screen found that four overlapping groups nearly tied one group. Test whether giving the communication stream higher priority changes the result. Include eight groups to test the cost of finer splitting and compare with fused ThunderKittens AllReduce using 16, 32 or 48 communication blocks.

2026-12-23: The strongest fused sum in the screen used the largest communication allocation tested. Extend that comparison and cap the number of concurrent switch blocks per group. This tests whether leaving room for matrix multiplication restores overlap at four groups.

2026-12-23: A cap of 32 blocks beat the unbounded launch in the screen. Compare a fixed cap with removing it for the final group when no matrix multiplication remains.

Check 16, 24 and 32 blocks and eight groups. Include a serial capped control and extend ThunderKittens tuning to 88 and 96 communication blocks.

2026-12-23: Freeze four overlapping groups and 32 blocks for confirmation. Include one group with the same cap, four serial groups, the unrestricted overlap, NCCL and the best screened ThunderKittens AllReduce.

Evaluate transfer to a second projection with four times as many input columns per GPU (4096). Tune the competing AllReduce independently there and retain the frozen candidate.

## E15.2 What if the next layer also needs the updated residual?

### Motivation

2026-12-23: The one-output comparison favors computing on an owner because only the normalized output must travel. A residual connection may require every GPU to keep the sum before normalization as well.

### Configuration

| Choice | Values |
|---|---|
| **Distribution** | Owner multicasts both outputs, or AllReduce then local normalization writes both |
| Fixed | Original 1024 local input columns, same bfloat16 outputs and FP32 normalization arithmetic. Frozen four groups and 32 blocks against the tuned 80-block ThunderKittens chain and NCCL. |

### Procedure

Keep the residual input immutable. Include both output writes in each timed call. Compare both tensors with the same reference and tolerance as E15.1 on fresh inputs.

### Privileged access

None

### Metrics

| Metric | Expected outcome | What it separates |
|---|---|---|
| H18, H21 | The second multicast may reverse the ranking | Sensitivity to the required outputs |
| H22 | Both outputs should pass | Numerical correctness |

2026-12-23: Dual multicast lost to local normalization. For a matched comparison, use identical groups, overlap and switch reduction. Compare normalizing on owners against multicasting the reduced matrix once and normalizing locally on each GPU.

Keep the 32-block communication cap. Local normalization uses one block per row. Include the one-output case to test whether the better placement changes with the required outputs.

## E15.3 Can a residual remain on its owner between projections?

### Motivation

2026-12-23: Replicating the updated residual reversed the ranking. Test whether ownership can survive a second operation that consumes it.

### Configuration

| Choice | Values |
|---|---|
| **Residual storage** | Replicated with ThunderKittens or owner multicast, or local only on the same owner in each group |
| Chain | Two projections with separate weights, each with 1024 input columns per GPU and 8192 output columns. Every GPU copies its column slice from the first normalized result for the second matrix multiplication. |
| Boundary | Same replicated initial residual and replicated final normalized output. The second operation consumes the first updated residual. Discard the last residual. |

### Procedure

Time both projections together including the intermediate copy. Match row ownership across projections.

Compare the final result against two reference projections including intermediate bfloat16 rounding. Check intermediate residual rows on each owner.

### Privileged access

None

### Metrics

| Metric | Expected outcome | What it separates |
|---|---|---|
| H18, H21 | Keeping the residual with the same owner may recover the advantage | Whether downstream use permits less communication |
| H22 | Both the intermediate shard and the final tensor should pass | Incorrect ownership or missing transfers |

2026-12-23: The two-projection result favors retaining the residual. Test a stronger baseline on fresh data.

Pick ThunderKittens with local normalization for the first operation returning both tensors and the capped owner implementation for the second operation returning one tensor. This baseline uses the best measured standalone choices with replicated intermediates.

2026-12-23: Keeping owners fixed saved a median of 122 microseconds per chain against the mixed comparison. Rotate ownership by one GPU in the second projection and read the previous owner's residual directly over NVLink. Hold the row groups and block count fixed and compare against unchanged ownership and the mixed reference.
