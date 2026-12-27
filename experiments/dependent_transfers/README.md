# Can routing or row ownership shorten a layer after optimizing order?

**[model] In the idealized search, balanced forwarding matched unrestricted forwarding and multicast in every case. Flexible ownership helped only when one GPU was busy for the entire time needed by the flexible schedule.** Neither observation predicts an H100 speedup.

| Term | Meaning | Metric |
|---|---|---|
| Completion | Last required transfer or computation finish, in steps from time zero | [M5](../00_common_setup.md) |

Four GPUs share a switch. Each step moves one equal piece per participating port in the idealized data-only model. A multicast sends one piece to the whole group, while a group reduction returns a sum to one GPU.

## E14.1 AllGather

### Motivation

Each GPU needs the other three pieces. A late producer may lack time to send three copies.

A forwarding GPU can help, but a switch can also duplicate the data. Compare both before building a forwarding kernel.

### Setup

| Choice | Values |
|---|---|
| **Delivery** | Direct from source, balanced forwarding with three sends per GPU, unrestricted forwarding, or multicast alone |
| Ports | One send and one receive per step per GPU. Multicast occupies every receive port. |
| Dependency | GPU 0 releases piece 0 at time 0 or 2. GPU 1 starts zero or three steps of independent work on receipt. All other pieces start ready. |

### Method

Search increasing finish times, starting at the larger of three steps and release plus one transfer plus dependent work. Enumerate simultaneous sends from existing copies and allow idle ports. Reject states that miss the consumer deadline or lack receive slots for missing pieces.

### Results

[model] Idealized completion in steps. The first two columns specify the input timing in steps.

| Release | Work | Direct | Balanced | Unrestricted | Multicast |
|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 4 | 4 | 4 | 4 |
| 2 | 0 | 5 | 4 | 4 | 4 |
| 2 | 3 | 6 | 6 | 6 | 6 |

![AllGather completion](results/2026-12-23/figures/gather.png)

For release at step 2 and no dependent work, the saved schedules deliver piece 0 as follows. Other pieces move concurrently on available ports.

| Step ending | Direct | Balanced | Unrestricted | Multicast |
|---|---|---|---|---|
| 3 | 0 → 1 | 0 → 3 | 0 → 1 | 0 → all |
| 4 | 0 → 2 | 0 → 1 and 3 → 2 | 0 → 2 and 1 → 3 | Complete |
| 5 | 0 → 3 | Complete | Complete | Complete |

### Interpretation

- **Forwarding saves one step over direct sends in the middle case.** The source has only two remaining sends by step four. A recipient supplies the third copy.
- **Multicast ties the best unicast schedule.** These cases give no reason to replace multicast on this evidence alone.

## E14.2 Reduction, row normalization and multicast

### Motivation

An owner collects a row sum and scales the row using its root mean square. The owner then multicasts the result.

An ordering change might hide a busy owner. Changing ownership is useful only if the delay remains after ordering.

### Setup

| Choice | Values |
|---|---|
| **Ownership** | One row per GPU or any assignment |
| Work | Four equal rows. Each reduction and multicast takes one exclusive communication step. Normalization takes two compute steps per row on its owner. |
| Availability | GPU 3 cannot normalize until step 0, 4 or 8. Its communication remains available. Other GPUs start free. |

### Method

Enumerate owner sequences for four reductions. Moving a reduction ahead of a broadcast can only advance its computation, and broadcasts have no successors. Start each normalization at the later of reduction completion and owner availability, then broadcast in readiness order.

### Results

[model] Idealized completion in steps. Busy time applies only to GPU 3.

| Busy time (steps) | Equal ownership | Unrestricted ownership |
|---:|---:|---:|
| 0 | 8 | 8 |
| 4 | 8 | 8 |
| 8 | 11 | 8 |

![Row completion](results/2026-12-23/figures/normalize.png)

At eight busy steps each row goes from all GPUs to its owner and back to all GPUs. The table gives finish steps for the saved schedules.

| Row | Reduction ends | Equal owner | Compute ends | Broadcast ends | Flexible owner | Compute ends | Broadcast ends |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0 | 3 | 5 | 0 | 3 | 5 |
| 1 | 2 | 1 | 4 | 6 | 0 | 5 | 6 |
| 2 | 3 | 2 | 5 | 7 | 0 | 7 | 8 |
| 3 | 4 | 3 | 10 | 11 | 1 | 6 | 7 |

### Interpretation

- **Equal ownership hides four busy steps.** The final reduction finishes just as GPU 3 becomes available.
- **A longer delay exposes the owner.** With eight busy steps, GPU 3 finishes normalization at step ten and the last multicast at step eleven. Flexible ownership fills all eight communication slots.

## Limits and next decision

The model omits launch costs, packet overhead, memory traffic and interference. It excludes mixed multicast and unicast schedules and assumes independent communication during computation. Balanced send volume alone does not identify the fastest standalone tree.

No hardware gain is established. Look for natural delays in a real workload before building a placement kernel.

## Session log and files

2026-12-23 10:42:40 UTC on brev-4ieq2eav4, forestcoll Python, CPU only. [Plan](14_dependent_transfers.md) · [Search](search.py) · [Schedules](results/2026-12-23/search.json) · [Figures](make_figures.py).
