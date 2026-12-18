# Common setup of the multimem synthesis series

Shared by every plan and report in this series ([PLANS.md](PLANS.md)). Metric ids defined here are stable; reports name each metric in words and may give its id once in parentheses.

## Machine and software

| Item | Value |
|---|---|
| GPUs | 8 × NVIDIA H100 80 GB HBM3, one NVLink domain (NVLink 4, 18 links × 26.562 GB/s = 478 GB/s per GPU per direction, "the link rating"), all pairs NV18 |
| Host | 2 × Xeon Platinum 8481C; GPUs 0–3 on socket 0, 4–7 on socket 1; PCIe Gen4 ×16 per GPU |
| Driver, CUDA | 595.71.05, CUDA 13.0 (`nvcc` 13.0.88), fabric state "Completed / Success" |
| Python environment | `/opt/sglang/bin/python`: torch 2.13.0+cu130 with NCCL 2.30.7 loaded at run time (`torch.cuda.nccl.version()` reports 2.29.7, the version torch was built against), NumPy, SciPy 1.18.1 (HiGHS), networkx 3.x, matplotlib 3.11 |
| Other NCCL builds on the machine | system 2.28.3; `~/nccl` in-tree 2.32.3 (used by the earlier `~/nccl/experiments` series, not here) |
| Profiler | Nsight Systems 2026.4.1 with the packet metric set `~/nccl/experiments/h100x4/nvls/common/nsys/nvlink_packets.config` |
| Shared machine | Other users share the machine. Before every GPU session `nvidia-smi` showed no processes on GPUs 0–7; the user allocated all 8 GPUs for 2026-12-04 until 14:00 UTC |

## Harnesses

| Harness | Where | What it does |
|---|---|---|
| `mcbench` | [multicast_teams/mcbench.cu](multicast_teams/mcbench.cu) | One process drives N GPUs with the CUDA driver API: one multicast object over the team, `multimem.st` (AllGather role), `multimem.ld_reduce` (ReduceScatter role), both as separate kernels, one kernel with CTAs split between roles, or a fused two-shot AllReduce with an optional share of plain stores. 16-byte `.v4.f32` instructions, 8 in flight per thread per loop step, warp-contiguous addresses |
| `mcmulti` | [common/mcmulti.cu](common/mcmulti.cu) with [common/run_cases.py](common/run_cases.py), [common/analyze_cases.py](common/analyze_cases.py) | One process runs several roles at once, each on its own team with its own host thread and streams: multicast store, load-reduce, fused two-shot AllReduce, plain stores, plain loads. All roles run for a fixed time (2 s warm-up, 6 s window); a role's rate counts the passes ending in the window. Used by plans 04 and 06 |
| Hyperarc program | [multimem_optimum/hyperarc_lp.py](multimem_optimum/hyperarc_lp.py), [general_lp.py](multimem_optimum/general_lp.py) | ForestColl's AllReduce linear program (its Appendix G) extended with multicast and load-reduce hyperarcs |
| Column generation | [multimem_optimum/colgen.py](multimem_optimum/colgen.py), [general_colgen.py](multimem_optimum/general_colgen.py) | Exact tree packing: master program over trees, cheapest-tree pricing as a mixed-integer program |
| ForestColl | [`pipeline_allgather.py`](../pipeline_allgather.py) in this repo | Used unchanged: `OptimalBranchingsAlgo`, `optimal_pipeline_spanning_trees` |

## Words used across the series

| Word | Meaning |
|---|---|
| Server (also "box") | One 8-GPU H100 machine like this one, with its own NVSwitch and one NIC per GPU to the scale-out network. Only one server was available; every multi-server result is a model prediction |
| Domain | GPUs joined by one NVLink switch fabric, where multimem works; n GPUs per domain, k domains, N = k·n GPUs. An H100 server is one domain of 8; an NVL72 rack is one domain of 72 |
| B, b | NVLink and NIC capacity per GPU per direction |
| ρ | n·b/B: one domain's total scale-out bandwidth against one GPU's NVLink bandwidth |
| Team | The GPUs bound to one multicast object |
| Issuer | The GPU that executes a `multimem` instruction |
| H100 semantics | A team is a whole domain and includes the issuer; the issuer pays ingress for its own multicast copy and egress for its own load-reduce contribution |
| Self-excluding team | Hypothetical semantics: the team excludes the issuer |
| Hyperarc | A multicast (issuer → team) or load-reduce (team → issuer) used as one arc of a tree |
| Payload, M | AllReduce buffer bytes per GPU; for AllGather the output, for ReduceScatter the input |
| Two-shot | AllReduce in which GPU r load-reduces shard r and multicasts the sum (NCCL's `AllReduce_RSxLDMC_AGxSTMC`) |
| Hierarchical schedule | Two-shot inside each domain, ring across domains on the NIC rails, all three stages pipelined |

## Metric registry

Hardware metrics (measured):

| Id | Metric | Instrument and window |
|---|---|---|
| H1 | AllReduce or role rate, algBW: payload bytes per GPU ÷ time per pass (GB/s) | Host wall time from a common start until every GPU's stream is done (`mcbench`); CUDA events around back-to-back calls, maximum over ranks (torch) |
| H2 | Link data bytes per payload byte, per GPU and direction | `nvidia-smi nvlink -gt d`, summed over 18 links, read before and after one run, divided by payload bytes of all passes including warm-up |
| H3 | Link raw bytes per payload byte | Same with `-gt r` |
| H4 | Packet bytes per payload byte, by type (request or response; protocol or user data) and direction | Nsight Systems GPU metrics at 10 kHz, samples between a GPU's first kernel start and last kernel end |
| H5 | Raw bytes outside every packet type per payload byte | H3 − sum of H4 on the same direction |
| H6 | Time per call (µs) | CUDA events around 50 calls after 10 warm-up calls |
| H7 | GEMM slowdown (%) | 1 − GEMM TFLOP/s with collective calls alongside ÷ alone |
| H8 | PCIe copy rate per GPU per direction (GB/s) | Bytes copied ÷ wall time in `pcie_load` |
| H9 | Correct elements | Element-by-element check after one pass with known inputs |
| H10 | NIC rate from GPU memory per GPU per direction (GB/s) | `ib_write_bw --use_cuda` between two servers, one pair or all 8 pairs at once (plan 08) |
| H11 | Two-shot rate with all NICs busy ÷ two-shot rate alone | H1 of two-shot in both arms, NIC load from `ib_write_bw` (plan 08) |
| H12 | Measured gain: ratio of two schedules' AllReduce rates (H1) in the same executor and job | Compared with the predicted gain M2 (plan 08) |
| H13 | Measured ÷ predicted AllReduce rate of one schedule | H1 ÷ (1 ÷ M1) under measured costs with the measured NIC rate (plan 08) |

Model metrics (computed):

| Id | Metric |
|---|---|
| M1 | Optimal time per byte of an AllReduce (or AllGather, ReduceScatter) under a semantics and cost setting; algBW = 1 ÷ M1 |
| M2 | Gain: ratio of two M1 values (for example ForestColl ÷ the multimem-aware optimum) |
| M3 | Constructed schedule time ÷ the program's bound |
| M4 | Cut value and fractional packing number of a small instance |

## Cost settings of the model

| Setting | Port cost per payload byte |
|---|---|
| Ideal | Data bytes only: unicast 1 at sender egress and receiver ingress; multicast 1 at issuer egress and 1 at every member's ingress; load-reduce 1 at every member's egress and 1 at issuer ingress (issuer counted as member under H100 semantics) |
| Measured | Wire bytes from `~/nccl/experiments` (RCA plan 01 and its 8-GPU part) against a raw NVLink ceiling of 420 GB/s: plain store 1.14 at both ends; multicast 1.15 at issuer egress and member ingress plus 0.125 write responses on member egress; load-reduce 1.15 replies on member egress, 0.239 read requests on member ingress, 1.15 into the issuer, 0.062 out of the issuer. NIC at 92% of line rate |

## Run rules

- Interleave arms and repeats in one session where the design compares arms; rotate the order of a swept value across repeats.
- Every throughput comparison states CTAs × threads/CTA, payload, passes and GPU set.
- Raw records stay under `results/<date>/`; Nsight reports are in `/ephemeral/root/nsys/` (not in the repository). Binaries (`bin/`) are not versioned.
- Never commit; the user reviews and commits.
