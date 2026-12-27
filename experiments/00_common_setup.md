# Common setup of the multimem synthesis series

Shared by every plan and report in this series ([PLANS.md](PLANS.md)). Metric ids defined here are stable; reports name each metric in words and may give its id once in parentheses.

## Machine and software

| Item | Value |
|---|---|
| GPUs | 8 × NVIDIA H100 80 GB HBM3, one NVLink domain (NVLink 4, 18 links × 26.562 GB/s = 478 GB/s per GPU per direction, "the link rating"), all pairs NV18 |
| Host | 2 × Xeon Platinum 8481C; GPUs 0–3 on socket 0, 4–7 on socket 1; PCIe Gen4 ×16 per GPU |
| Driver, CUDA | 595.71.05, CUDA 13.0 (`nvcc` 13.0.88), fabric state "Completed / Success" |
| Python environment | `/opt/sglang/bin/python`: torch 2.13.0+cu130 with NCCL 2.30.7 loaded at run time (`torch.cuda.nccl.version()` reports 2.29.7, the version torch was built against), NumPy, SciPy 1.18.1 (HiGHS), networkx 3.x, matplotlib 3.11 |
| Python environment for fused kernels (plan 09) | conda environment `flux` (Python 3.11.17): torch 2.14.1+cu132 with NCCL 2.30.7, Flux 1.1.2 (commit 19831ca, kernel library built 2026-10-20, with a compatibility fix for this torch version recorded in plan 09's results), NVSHMEM 3.4.5 |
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
| Fused-kernel harness | [fused_kernel_headroom/fused_bench.py](fused_kernel_headroom/fused_bench.py) with [run_headroom.py](fused_kernel_headroom/run_headroom.py), [analyze.py](fused_kernel_headroom/analyze.py) | One process per GPU under `torchrun`. Times a collective alone, a GEMM alone, both one after the other, PyTorch's symmetric-memory operator and Flux's fused kernel for one shape per launch, every call from idle GPUs (H14) |

## Words used across the series

| Word | Meaning |
|---|---|
| Server | One 8-GPU H100 machine like this one, with its own NVSwitch and one NIC per GPU to the scale-out network. Only one server was available; every multi-server result is a model prediction |
| Domain | GPUs joined by one NVLink switch fabric, where multimem works; n GPUs per domain, m domains, N = m·n GPUs. An H100 server is one domain of 8; an NVL72 rack is one domain of 72 |
| B, b | NVLink and NIC capacity per GPU per direction |
| ρ | n·b/B: one domain's total scale-out bandwidth against one GPU's NVLink bandwidth |
| Team | The GPUs bound to one multicast object |
| Issuer | The GPU that executes a `multimem` instruction |
| H100 semantics | A team is a whole domain and includes the issuer; the issuer pays ingress for its own multicast copy and egress for its own load-reduce contribution |
| Team without the issuer | Hypothetical semantics: the team excludes the issuer |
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
| H14 | Time of one operation (ms): a collective, a GEMM, or both together | Before each call all processes meet at a barrier and each waits until its GPU is idle. Host clock from issuing the operation until the GPU has finished; the largest value of the 8 processes is the time of the call. Median of 30 calls after 10 warm-up calls (plan 09) |
| H15 | Share of sequential time saved by a fused kernel (%) | (H14 of collective and GEMM one after the other − H14 of the fused kernel) ÷ H14 of the sequential arm (plan 09) |
| H16 | Share of fused time above the lower bound (%) | (H14 of the fused kernel − lower bound) ÷ H14 of the fused kernel. Lower bound: the larger of H14 of the GEMM alone with its input already on the GPU and H14 of the collective alone, each at its fastest measured setting (plan 09) |
| H17 | In-place AllGather time (µs) and algBW (GB/s) | Each GPU reads the global timer on its first and last timed block boundaries. Take the longest GPU span divided by 30 passes after 10 warm-ups. Divide gathered bytes per GPU by that time in seconds and by one billion. Report medians across rounds. |
| H18 | Fused or control operation time (ms) | Each GPU times 20 calls after 5 warm-ups with CUDA events. Divide the longest GPU time by 20 and take the median over rounds. |
| H19 | Row wait (µs) | Sum the durations of remote input waits on one compute block using the GPU global timer. Report the maximum across compute blocks and GPUs for a diagnostic call. |
| H20 | Search time per operation (ms) | Largest GPU event span across eight ranks divided by 10 calls after 3 warm-ups. Median of three randomized batches. |
| H21 | Time saved against a reference (%) | Within each evaluation round compute 100 × (1 − candidate H18 batch time ÷ reference H18 batch time). Report median and range across ten rounds, with count of positive rounds. |
| H22 | Relative root mean square error | Square root of summed squared differences divided by square root of summed squared reference values, over all output elements on each GPU. Report the largest ratio across GPUs. |

Model metrics (computed):

| Id | Metric |
|---|---|
| M1 | Reciprocal of optimal algBW for the specified collective, semantics and cost setting. Report algBW = 1 ÷ M1 in GB/s |
| M2 | Gain: ratio of two M1 values (for example ForestColl ÷ the multimem-aware optimum) |
| M3 | Constructed schedule time ÷ the program's bound |
| M4 | Cut value and fractional packing number of a small instance |
| M5 | Completion step in an idealized discrete schedule. Latest required transfer or dependent computation finish, measured in steps from time zero. Lower is better. |

## Cost settings of the model

| Setting | Port cost per payload byte |
|---|---|
| Ideal | Data bytes only: unicast 1 at sender egress and receiver ingress; multicast 1 at issuer egress and 1 at every member's ingress; load-reduce 1 at every member's egress and 1 at issuer ingress (issuer counted as member under H100 semantics) |
| Measured | Wire bytes from `~/nccl/experiments` (RCA plan 01 and its 8-GPU part) against a raw NVLink ceiling of 420 GB/s: plain store 1.14 at both ends; multicast 1.125 at issuer egress, 1.134 at member ingress and 0.125 at member egress. Load-reduce 1.125 at member egress, 0.252 at member ingress, 1.125 at issuer ingress and 0.25 at issuer egress. See [packet costs](multimem_optimum/hyperarc_lp.py). NIC at 92% of line rate |

## Run rules

- Interleave arms and repeats in one session where the design compares arms; rotate the order of a swept value across repeats.
- Every throughput comparison states CTAs × threads/CTA, payload, passes and GPU set.
- Raw records stay under `results/<date>/`; Nsight reports are in `/ephemeral/root/nsys/` (not in the repository). Binaries (`bin/`) are not versioned.
- Never commit; the user reviews and commits.
