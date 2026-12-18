# Plan 08: the synthesized schedules on several H100 servers

**Status (2026-12-13): proposed, not run.** Written on `alpha1` (Empire AI Alpha cluster). Report: `README.md` in this directory once results exist. Series index: [PLANS.md](../PLANS.md). Metric ids: [00_common_setup.md](../00_common_setup.md).

## Common question

**On real H100 servers joined by NICs, how fast are the AllReduce schedules of [plan 01](../multimem_optimum/README.md) (ForestColl's optimum, the hierarchical schedule, the multimem-aware optimum), and do the measured speeds and their ratios agree with the model's predictions?**

Plan 01 predicts, under measured costs and NICs assumed at 92% of line rate, that the multimem-aware optimum is 1.29 times as fast as ForestColl's optimum on 2 H100 servers with 400 Gb/s NICs, 1.15 times on 4 and no faster on 8; and that the hierarchical schedule is within 3% of the optimum on these systems [model]. The report names three measurements that would settle these predictions: the rate a NIC delivers from GPU memory; the two-shot rate while the same GPUs' NICs run at full rate; and the hierarchical schedule end to end. This plan makes those three measurements, then runs the synthesized schedules themselves.

## Where this plan runs

| Item | Value | Checked |
|---|---|---|
| Cluster | Empire AI Alpha, Slurm 23.02.8, partition `alpha`, account `co_jlin4_agenticllm` | 2026-12-13, `sinfo`, `scontrol` |
| Servers | 18 H100 servers `alphagpu01`–`alphagpu18`: 8 × H100 80 GB HBM3, 96 CPUs, 1.9 TB RAM, x86_64. The same partition also holds 6 H200 servers (`alphagpu19`–`24`) and 4 RTX PRO 6000 servers (`alphagpu51`–`54`, no NVSwitch, no multimem); every job must ask for `gpu:nvidia_h100_80gb_hbm3:8` | 2026-12-13 |
| NICs per server, line rate, rail wiring, GPUDirect RDMA, fabric manager and multicast support | **Unknown.** The login node cannot see them; E8.0 records them | not yet |
| Software | GPU work runs in the NGC PyTorch image `nvcr.io/nvidia/pytorch:25.06-py3` (CUDA 12.9, its own NCCL and HPC-X Open MPI), with Apptainer 1.6.0. Alpha has no Pyxis, so Slurm cannot start containers itself; batch scripts call `apptainer exec --nv` per task. The image is pulled and MSCCL++ and `nccl-tests` are built inside it on `alpha1`, which has the same architecture (x86_64) as the H100 servers; no job is needed to build. Inventory tools run on the host: `perftest` 26.01 (`ib_write_bw`), `ibstat`, `nvidia-smi`. Slurm's default MPI plugin is `pmix`; whether the image's MPI starts under it is checked in E8.0 | 2026-12-13 |
| Billing | Partition weight 12 per GPU, 1 per CPU: one exclusive server is 8 × 12 + 96 = 192 billing units per hour. SU rate on Alpha not checked | 2026-12-13 |
| Load | On 2026-12-13 most H100 servers were partly allocated ("mixed"). Exclusive multi-server jobs may wait | 2026-12-13 |

Two differences from the server where plans 00–07 ran must be checked before any number is compared with the series: a different driver and NCCL version, and possibly different NIC hardware. E8.0 repeats the one-server two-shot measurement so that the series' one-server results can be compared with this cluster.

## Words used in this plan

The words of [CLAUDE.md](../../CLAUDE.md) and [00_common_setup.md](../00_common_setup.md) apply (server, domain, m, n, N, B, b, algBW, two-shot, hierarchical schedule). Added here:

| Word | Meaning |
|---|---|
| Executor | The program that runs a schedule on the GPUs. Here: NCCL for its own algorithms, and MSCCL++ for every schedule this study synthesizes |
| MSCCL++ | Microsoft's GPU communication library ([github.com/microsoft/mscclpp](https://github.com/microsoft/mscclpp)). It offers three kinds of channels: memory channels (plain NVLink loads and stores between GPUs of one server), port channels (RDMA over the NICs, driven by a CPU proxy thread), and switch channels (multimem: multicast store and load-reduce through the NVSwitch). Its Python language (`mscclpp.language`) describes a schedule as chunk operations on these channels and compiles it to a JSON execution plan that its executor runs |
| Execution plan | The JSON file the MSCCL++ executor reads: for every GPU, which thread block does which chunk operation on which channel, in which order |
| Translator | The script this plan adds (`schedule_to_mscclpp.py`) that turns a stored schedule of plan 01 (trees with their shares) into an MSCCL++ program |

## Why MSCCL++, and what else was considered

| Option | Runs multimem | Runs NIC transfers | Runs arbitrary trees | Verdict |
|---|---|---|---|---|
| NCCL algorithms (Ring, Tree, NVLS, NVLSTree, symmetric-memory kernels) | yes | yes | no: fixed algorithms | Baselines only. NCCL's NVLS + Tree across servers is close to the hierarchical schedule, so it is a strong baseline that needs no new code |
| MSCCL (`msccl-executor-nccl`, the runtime of ForestColl's XML output, [`to_xml.py`](../../to_xml.py)) | no | yes | yes, plain transfers only | Optional: runs ForestColl's own trees exactly as the paper did, but cannot run any multimem schedule; based on an old NCCL, CUDA 13 support unknown |
| MSCCL++ execution plans from its Python language | yes (switch channels) | yes (port channels) | yes | **Main executor**: every schedule of plan 01, ForestColl's included, runs in the same runtime, so ratios between schedules are not ratios between runtimes |
| Own CUDA kernels (extend [`mcmulti.cu`](../common/mcmulti.cu) with `ibverbs`) | yes | needs an RDMA proxy written from scratch | yes | Fallback if the MSCCL++ language cannot express a needed tree; much more work |

## Sub-experiments

### E8.0 The cluster's hardware and the one-server reference

#### Motivation

Every prediction of plan 01 assumes a server like the one of plans 00–07 (NVLink 4 at 478 GB/s per direction, multimem working, one 400 Gb/s NIC per GPU). None of this is known yet for the Alpha servers. If a server has fewer NICs than GPUs, the system is not the one the schedules were synthesized for, and the trees must be synthesized again. If multicast objects cannot be created (fabric manager not running, or multicast disabled by the administrators), no multimem schedule can run and the plan stops here.

The one-server two-shot rate decides whether the packet cost model of `~/nccl` still applies: the series measured 276.2 GB/s for NCCL's AllReduce on symmetric memory on 8 GPUs. A different value means a different driver or firmware behaves differently, and the cost model must be checked again before multi-server predictions are compared with anything.

#### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | None (an inventory, and one reference measurement) |
| Servers | 1, exclusive, H100 |
| Recorded | `nvidia-smi -q` (driver, fabric state, multicast support), `nvidia-smi topo -m` (GPU–NIC affinity), `nvidia-smi nvlink -s` (link rating), `ibstat`, `ibv_devinfo -v` (NICs, port rates, link layer), `lspci` NIC entries, `systemctl is-active nvidia-fabricmanager`, `lsmod` (`nvidia_peermem`), NCCL version, MSCCL++ version |
| Reference runs | [`environment_check/symm_mem_check.py`](../environment_check/symm_mem_check.py) (PyTorch symmetric memory and multimem ops); `nccl-tests` `all_reduce_perf` on 8 GPUs with NCCL's Ring, NVLS, and symmetric-memory registration (`-R 2`), 1 GiB, 20 iterations after 5 warm-up |

#### Procedure

1. `sbatch slurm/e8_0_probe_node.sbatch` (one exclusive H100 server, QoS `test`, 30 minutes).
2. Copy the inventory into `00_common_setup.md` as a second machine.
3. Compare the reference rates with the series' 276.2 (symmetric memory) and 207.7 (Ring) GB/s.

#### Privileged access

None. Reading `nvidia-smi`, `ibstat` and module lists needs no root. If the fabric manager is not active or multicast is disabled, ask the administrators (sysadmin@empireai.edu); do not work around it.

#### Metrics

| Metric (id) | Expected | Separates |
|---|---|---|
| AllReduce rate, algBW (H1), NCCL symmetric memory, 8 GPUs, 1 GiB | 270–280 GB/s | same NVLink behaviour as the series' server / different behaviour |
| AllReduce rate (H1), NCCL Ring | 200–210 GB/s | same / different plain-transfer cost |
| Correct elements (H9) of the multimem ops | all correct | multimem usable / not usable |
| NICs per server and line rate | 8 × 400 Gb/s (hypothesis) | the system of plan 01 / a different system that needs new schedules |

### E8.1 What a NIC delivers from GPU memory

#### Motivation

The model assumes each NIC delivers 92% of its line rate. Plan 01's sensitivity runs show that on 2 servers with 400 Gb/s NICs the predicted gain over ForestColl's optimum stays at 1.29 down to 70% efficiency, but on 4 servers it falls from 1.23 to 1.00 as the efficiency falls from 100% to 70%. The real efficiency therefore decides whether the 4-server prediction can show any gain at all.

The rate must be measured from GPU memory (GPUDirect RDMA), on all 8 NICs at once, because that is how every schedule uses them. A single NIC alone can be faster than 8 NICs together if PCIe switches or the CPU root complex are shared.

#### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Number of GPU–NIC pairs active at once: 1, 8** |
| Also | Message size 1 MiB to 1 GiB; memory GPU (`--use_cuda`) and host for comparison |
| Servers | 2, exclusive |
| Tool | `ib_write_bw` from `perftest` (GPU memory, one QP per pair, each GPU paired with the NIC `nvidia-smi topo -m` shows as nearest), and `nccl-tests` `sendrecv_perf` across the two servers |

#### Procedure

`sbatch slurm/e8_1_nic_rate.sbatch`. One run of each arm, arms interleaved, three repeats.

#### Privileged access

None, if GPUDirect RDMA is enabled (`nvidia_peermem` loaded or dma-buf support). If it is not, record it and stop: the schedules would then stage through host memory, which no model of this series describes.

#### Metrics

| Metric (id) | Expected | Separates |
|---|---|---|
| NIC rate from GPU memory per GPU per direction (H10, new) | 44–48 GB/s for 400 Gb/s NICs | the model's 92% (46 GB/s) holds / is optimistic |
| Same with 8 pairs at once | equal to 1 pair | NICs independent / a shared PCIe or CPU limit |

2026-12-14: E8.1 extended before its first run, because the MSCCL++ smoke tests on Alpha (jobs 276331, 276359) ran far below the NIC rate, and every later result depends on knowing which layer loses the rate. Changes:

- **Three tools on the same GPU pairs**, so a shortfall can be assigned to a layer: raw verbs (`ib_write_bw`, `ib_read_bw`, `ib_write_lat` with `--use_cuda`), NCCL (`sendrecv_perf`, one pair and 8 pairs at once), and MSCCL++ port channels ([`plans/port_pairs.py`](plans/port_pairs.py), the runtime of E8.4).
- **Memory registration.** Alpha's H100 servers have no DMA-BUF. perftest and NCCL register `cudaMalloc`-type memory through `nvidia_peermem`; MSCCL++ registers cuMem memory (multicast-capable) through `nvidia_peermem` with our patch. One `--use_cuda_dmabuf` attempt records that DMA-BUF is unavailable. Host memory is a reference for the NIC alone.
- **NIC choice.** MSCCL++ by default gives local rank i the i-th verbs device, whatever the PCIe distance. [`nic_affinity.py`](nic_affinity.py) pairs each GPU with its nearest InfiniBand NIC from `nvidia-smi topo -m`. MSCCL++ runs with both choices; perftest runs GPU 0 also with a far NIC, to show what a wrong choice costs.
- **Also varied:** message size (perftest 2 B to 8 MiB; NCCL 1 MiB to 1 GiB; MSCCL++ 1 MiB, 64 MiB, 1 GiB), one or both directions, 1 or 4 queue pairs (perftest) and 1 or 4 port channels per GPU (MSCCL++), every GPU alone (to find a slow NIC).
- **Repeats:** perftest 3, NCCL and MSCCL++ 2, interleaved. QoS `priority`, 90 minutes, 2 exclusive servers.

Added metric expectations: MSCCL++ port-channel rate with the nearest NIC within 10% of perftest's GPU-memory rate at 64 MiB and above (hypothesis; separates "the runtime is fit for E8.4" from "the runtime loses rate"); the default NIC choice slower for the GPUs whose i-th device is not their nearest NIC.

### E8.2 Multimem next to busy NICs

#### Motivation

Every multi-server schedule of plan 01 runs multimem inside a server while the same GPUs send and receive over their NICs. Plan 02 tested this only with PCIe copies at about a quarter of a NIC's rate. Plan 01 shows the predicted gain falls by about 4–5 points for every 5% that multimem slows down, and is gone at a slowdown of about 1.35–1.40.

If two-shot keeps its one-server rate while the NICs run at full rate, the main untested assumption of the cost model holds. If it slows down, the slowdown factor is the "multimem penalty" of plan 01's sensitivity section, and the predictions can be read off that table.

#### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **NIC load next to two-shot: none; all 8 NICs at full rate in both directions** |
| Fixed | Two-shot AllReduce on 8 GPUs (MSCCL++ switch-channel AllReduce, and [`mcmulti`](../common/mcmulti.cu) fused two-shot for comparison with the series), 1 GiB; NIC load from `ib_write_bw --use_cuda` between the two servers, one pair per GPU |
| Servers | 2, exclusive |

#### Procedure

`sbatch slurm/e8_2_multimem_with_nic.sbatch`. Start the NIC traffic, wait until it reports its rate, run two-shot, stop the traffic. Alternate the two arms, five repeats.

#### Privileged access

None.

#### Metrics

| Metric (id) | Expected | Separates |
|---|---|---|
| Two-shot rate (H1) with and without NIC load; their ratio (H11, new) | ratio ≥ 0.95 (hypothesis) | the cost model's "ports add up independently" holds / a multimem penalty that must enter the model |
| NIC rate during two-shot (H10) | equal to E8.1 | NIC traffic unaffected / also slowed |

### E8.3 Baselines from NCCL on 2, 4 and 8 servers

#### Motivation

Before any synthesized schedule runs, the best schedule NCCL already ships sets the bar. NCCL's NVLS algorithm across servers does in-server multimem and a tree across servers, which is close to the hierarchical schedule. If NCCL already reaches plan 01's predicted optimum, the synthesizer has nothing to win on H100 servers in practice, whatever the model says about ForestColl.

#### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable 1** | **Number of servers m = 2, 4, 8** (8 only if the queue allows; plan 01 predicts no gain there, so it is a check that the NICs then limit every schedule equally) |
| **Controlled independent variable 2** | **NCCL algorithm: Ring, Tree, NVLS, NVLSTree, default choice; with and without symmetric-memory registration** |
| Fixed | NCCL 2.28.9 (system), `nccl-tests` `all_reduce_perf`, 8 GPUs per server, message sizes 64 MiB to 4 GiB, 20 iterations after 5 warm-up, out-of-place; NCCL's protocol left at its default |

#### Procedure

`sbatch --nodes=<m> slurm/e8_3_nccl_baselines.sbatch` for m = 2, then 4, then 8. Each job loops over the algorithms in rotated order and records `NCCL_DEBUG=INFO` output (chosen algorithm, channels) and the topology NCCL detects (`NCCL_TOPO_DUMP_FILE`).

#### Privileged access

None.

#### Metrics

| Metric (id) | Expected (model, plan 01, measured costs, 400 Gb/s) | Separates |
|---|---|---|
| AllReduce rate (H1) at the largest size, per algorithm and m | NVLS / NVLSTree near the hierarchical schedule's 278.1 (m = 2), 245.3 (m = 4), 210.3 (m = 8) GB/s; Ring near ForestColl's optimum or below | NCCL already at the predicted optimum / room left for a synthesizer |

### E8.4 The synthesized schedules in one executor

#### Motivation

This is the measurement plan 01 could not make. Its schedules are sets of trees with shares of each root's data. To run them, each must be turned into chunk operations: how the buffer is cut into chunks, which thread block of which GPU handles which chunk on which channel, and how the reduction and broadcast halves of the AllReduce are pipelined.

The comparison that matters is the ratio between schedules run by the same executor, against the predicted ratio. Absolute rates will be lower than predicted (kernel overheads, proxy threads, synchronization), and a constant loss is acceptable; a loss that differs between schedules changes the conclusion.

#### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Schedule**: ForestColl's optimum (trees from `colgen.py --no-multimem`), ForestColl's own trees with one tree per root, the hierarchical schedule, the multimem-aware optimum; all from plan 01's stored schedules, **synthesized again with the NIC rate measured in E8.1** |
| Also varied | m = 2, 4 servers; message size 256 MiB to 4 GiB |
| Fixed | MSCCL++ executor (version recorded), 8 GPUs per server, NVLink ceiling and costs of `hyperarc_lp.COSTS["measured"]`; NIC b from E8.1 |
| Translation knobs, chosen once in a pilot and then fixed | chunk granularity (shares rounded to multiples of 1/64 of a root's slice; error reported), thread blocks per tree, pipeline depth (number of chunks in flight per tree) |

#### Procedure

1. Re-run column generation for the systems of this cluster with the measured b (`run_colgen_measured.sh` with new arguments); store under `results/<date>/schedules/`.
2. Translate each schedule with `schedule_to_mscclpp.py` into an MSCCL++ program and compile it to an execution plan. Check every plan in a one-server dry run where possible, and on 2 servers for correctness (H9) before timing.
3. `sbatch --nodes=<m> slurm/e8_4_mscclpp_schedules.sbatch`, all schedules of one m in one job, order rotated across repeats.
4. Pilot first (2 servers, one size), to fix the translation knobs; record the pilot as such.

How each tree is expressed in MSCCL++ (to be confirmed against the installed version's language reference):

| Tree element (plan 01 export) | MSCCL++ operation |
|---|---|
| Multicast store by GPU v in its server (broadcast tree) | switch channel over the server's 8 GPUs, broadcast of v's chunk |
| Load-reduce by GPU v (reduction tree) | switch channel, reduce into v's chunk |
| Plain NVLink transfer u → v | memory channel put (broadcast) or get and reduce (reduction) |
| NIC transfer u → v | port channel put, with signal and wait; on the reduction side the receiver adds the received chunk to its own |
| Share of the root's data | number of chunks of the root's slice assigned to that tree |
| Tree order | operations of a tree issued in breadth-first order, a receiver waits on the signal of its sender before forwarding |

#### Privileged access

None.

#### Metrics

| Metric (id) | Expected (hypothesis) | Separates |
|---|---|---|
| AllReduce rate (H1) per schedule | below the model's prediction by a similar factor for all schedules | the model ranks schedules correctly / the executor favours some |
| Measured gain (H12, new): ratio of two schedules' rates; compared with the predicted gain (M2) | 2 servers: optimum ÷ ForestColl's optimum ≈ 1.29; optimum ÷ hierarchical ≈ 1.03 | prediction confirmed / not |
| Measured ÷ predicted rate (H13, new) per schedule | similar across schedules | where the model is wrong, if it is |
| Correct elements (H9) | all | the translation is correct |

### E8.5 (optional) ForestColl's own trees in ForestColl's executor

#### Motivation

E8.4 runs ForestColl's trees in MSCCL++. A reader may object that ForestColl was published with MSCCL, and that its trees could run differently there. This optional run removes that objection: ForestColl's unmodified XML ([`to_xml.py`](../../to_xml.py)) in `msccl-executor-nccl`, on the same servers.

#### Configuration

| Knob | Value |
|---|---|
| **Controlled independent variable** | **Executor: MSCCL with ForestColl's XML; MSCCL++ with the translated trees** |
| Fixed | The same trees, m = 2 |

#### Procedure

Build `msccl-executor-nccl` only if E8.4 shows a ForestColl result that is unexpectedly far from its prediction. If it does not build with CUDA 13, record that and skip.

#### Privileged access

None.

#### Metrics

| Metric (id) | Expected | Separates |
|---|---|---|
| AllReduce rate (H1), both executors | within 5% | MSCCL++ fair to ForestColl / not |

## Order and cost

| Step | Servers | Wall time asked | QoS | Billing units (192 per server-hour) | Depends on |
|---|---|---|---|---|---|
| Pull image and build (login node, no job) | 0 | — | — | 0 | — |
| E8.0 | 1 | 0.5 h | `test` | ≤ 96 | install |
| E8.1 | 2 | 0.5 h | `test` | ≤ 192 | E8.0 shows NICs and GPUDirect RDMA |
| E8.2 | 2 | 0.5 h | `test` | ≤ 192 | E8.1 |
| E8.3 | 2, 4, (8) | 1 h each | `test` | ≤ 384, 768, (1536) | E8.0 |
| E8.4 pilot | 2 | 2 h | `test` | ≤ 768 | translator written, E8.1 |
| E8.4 | 2, 4 | 2 h each | `test` or `standard` | ≤ 768, 1536 | pilot |

Wall times are upper limits; jobs end when their runs end. Before submitting, check each request with `srun --test-only`. A job asks for whole servers (`--exclusive`), because a partial server shares its NVSwitch and NICs with other users' jobs and the measurements would mean nothing.

## Files

| File | What it does |
|---|---|
| [`setup/env.sh`](setup/env.sh) | Host side: image path, build directory, bind paths, `runInContainer`; sourced by every script |
| [`setup/install_x86_64.sh`](setup/install_x86_64.sh) | `pull` the image, `build` the software inside it; run once on `alpha1` |
| [`setup/build_in_container.sh`](setup/build_in_container.sh) | Inside the image: venv on top of the image's Python, `nccl-tests`, MSCCL++; writes `versions.txt` |
| [`setup/in_container.sh`](setup/in_container.sh) | Inside the image: removes host paths, sets the plan's paths, runs the command |
| [`setup/container_exec.sh`](setup/container_exec.sh) | Starts one command in the image; used as the task command under `srun` |
| [`slurm/e8_0_probe_node.sbatch`](slurm/e8_0_probe_node.sbatch) | E8.0 |
| [`slurm/e8_1_nic_rate.sbatch`](slurm/e8_1_nic_rate.sbatch) | E8.1 |
| [`slurm/e8_3_nccl_baselines.sbatch`](slurm/e8_3_nccl_baselines.sbatch) | E8.3 |
| `slurm/e8_2_multimem_with_nic.sbatch`, `slurm/e8_4_mscclpp_schedules.sbatch`, `schedule_to_mscclpp.py` | Not written yet: they depend on the MSCCL++ version installed and on E8.0 |
