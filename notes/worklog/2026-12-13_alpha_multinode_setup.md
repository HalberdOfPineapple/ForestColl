# Worklog 2026-12-13 to 12-17: preparing multi-server runs on Alpha, the DMA-BUF problem, and the first rate checks

## Goal

Run the AllReduce schedules synthesized in `experiments/multimem_optimum/README.md` (plan 01) on real multi-server H100 hardware, on the Empire AI Alpha cluster. Each run should report algBW, the measured data rate on every NVLink and NIC port, and how close those port rates come to the physical link rates. This day covered the preparation: the container image, the builds (MSCCL++, nccl-tests), the batch scripts, the schedule reader, and two-server smoke tests. The smoke tests found a platform limit, described in detail [below](#the-dma-buf-problem).

## Status at the end of the day

| Item | State |
|---|---|
| Container image (NGC `pytorch:25.06-py3`: CUDA 12.9, NCCL 2.27.3, HPC-X Open MPI 4.1.7) | Built, 13.4 GB, `$PROJECT_DIR/wli10/containers/amd64/pytorch_25.06-py3.sif` |
| MSCCL++ | Since 12-14: git submodule `third_party/mscclpp` of ForestColl, the user's fork `HalberdOfPineapple/mscclpp`, branch `multimem-synthesis` (v0.10.0 + 3 patch commits, head `5021b19b`, pushed). Build `third_party/mscclpp/build-x86_64-pt2506/` (job 277027) |
| nccl-tests (`826b3e6`) | `~/nccl-tests/build-x86_64-pt2506/` |
| Python venv over the image | `~/ForestColl/.venv-x86_64-pt2506/` (gitignored), versions in `eval-state/versions.txt` |
| Host InfiniBand / NUMA dev files the image lacks | `~/arch/x86_64/hostdev-ubuntu2404/` |
| Schedule reader and per-port load model | `experiments/multinode_eval/schedule_model.py`, reproduces plan 01's predicted algBW for every stored schedule |
| Batch scripts | `experiments/multinode_eval/slurm/`: build, smoke tests, diagnostics, E8.0, E8.1, E8.1a, E8.3 (E8.0 and E8.3 not yet submitted) |
| NCCL across two servers in the image | Works (job 275318) |
| MSCCL++ across two servers | Failed on 12-13 (the DMA-BUF problem). **Works since 12-14** with three patches, now in `third_party/mscclpp`, branch `multimem-synthesis` (see [Update 12-14](#update-2026-12-14-mscclpp-works-across-servers)) |
| NIC rate test E8.1 (2 whole servers) | Job 277068, submitted 12-14 17:34 UTC, still waiting on 12-17 (estimated start 12-18 15:03 UTC) |
| NIC rate test E8.1 on 4 GPUs per server | Done, job 280898, see [below](#update-2026-12-17-nic-rate-on-4-gpus-per-server) |
| Rate check on 2 GPUs per server (E8.1a) | Done, job 277307, see [below](#update-2026-12-14-evening-is-the-allreduce-rate-reasonable) |
| Measurement jobs (E8.0, E8.3, E8.4) | Not submitted |

## Alpha facts learned

- **Login node `alpha1`** limits each user to 2 CPUs and 8 GB RAM, and has no `/dev/fuse`, so it cannot run Apptainer images. Builds belong on compute nodes.
- **Slurm start estimates are very pessimistic.** Every request was estimated to start around 05:00 UTC, but CPU-only and partial-GPU jobs started within seconds.
- **Partition `alpha`** has 18 servers with 8 × H100 (`alphagpu01-18`), 6 with 8 × H200 (`alphagpu19-24`) and 4 RTX PRO 6000 nodes. A submit filter sends `--gres=gpu:1` to the RTX nodes. QoS `test`, `standard` and `priority` preempt QoS `burst`. Full H100 servers were mostly held by `burst` jobs, so I used partial requests (4 GPUs per server) that preempt nobody. Taking whole servers would preempt other users and needs the user's approval.
- **Containers:** Apptainer 1.6.0 at `/cm/shared/apps/apptainer/1.6.0` (no Pyxis). Each `srun` task gets its own Apptainer instance, but all instances on a server share the host `/tmp` and see each other's `/proc`.
- **Storage:** home and `$PROJECT_DIR` are VAST NFS, `/ddn` is Lustre over InfiniBand, and each GPU node has about 833 GB free local NVMe. The image is copied to node-local `/tmp` at job start, so no network filesystem traffic happens during timing.
- **H100 servers (`alphagpu05`, `alphagpu06`)** have 8 InfiniBand NICs at 400 Gb/s (`mlx5_0-2`, `mlx5_4-8`), one per GPU, plus 2 Ethernet NICs. This matches plan 01's "400 Gb/s per GPU" case. Driver: NVIDIA **proprietary** kernel module 580.196.11, with `nvidia_peermem` loaded.

## Timeline (UTC; job times from `sacct`)

| Time | Job | What happened |
|---|---|---|
| 12-13, before 23:50 | — | First image build on `alpha1` stalled for about 1.5 h: `mksquashfs` started about 585 threads inside the 2-CPU, 8 GB per-user limit. A probe job on a `grace` node failed because `grace` (aarch64) has no Apptainer. Apptainer cache and temp files moved to Lustre `/ddn/scratch` |
| 23:50–23:59 | 275278 | Build job on `alphagpu20` (CPU only): image built in about 6 min; venv and nccl-tests built; MSCCL++ failed, "IBVerbs not found" (the image has no ibverbs headers) |
| 12-14 00:00–00:04 | 275284 | Build with host ibverbs/mlx5/numa dev files copied in, and `MSCCLPP_GPU_ARCHS=90` (MSCCL++ ignores `CMAKE_CUDA_ARCHITECTURES`): success |
| 00:08–00:09 | 275294 | Smoke test, 4 × H200 on one server: GPUs visible, PyTorch symmetric memory correct, NCCL AllReduce correct, MSCCL++ plan generated; MSCCL++ executor aborted with "DMABUF is required but is not supported in this platform" |
| 00:16–00:22 | 275301, 275303, 275317 | MSCCL++ moved from `$PROJECT_DIR` to `~/mscclpp` and rebuilt. Two failures (venv check, stale CMake cache in `~/mscclpp/build/`), then success |
| 00:22–00:25 | 275318 | **Two-server smoke test**, 4 + 4 H100 on `alphagpu05`/`06`: NCCL AllReduce across servers correct (busBW 209 GB/s as printed by nccl-tests); MSCCL++ AllGather failed with a unix-socket error; MSCCL++ SendRecv failed with the DMA-BUF error |
| 00:27–00:30 | 275365 | Diagnostic job: GPU attributes queried (DMA-BUF 0, multicast 1, GPUDirect RDMA 1); Apptainer instances share `/tmp` and `/proc`; both MSCCL++ plans rerun with debug logging |
| 00:32–00:34 | 275382 | Peermem test: NCCL with `NCCL_CUMEM_ENABLE=1 NCCL_DMABUF_ENABLE=0` works; MSCCL++ with an opt-in patch that tries `nvidia_peermem` for cuMem memory fails, "ibv_reg_mr failed (errno 14, Bad address)" |
| 00:35–00:36 | 275388 | Patch reverted (kept as `git stash` in `~/mscclpp`), clean rebuild of v0.10.0: success |
| 06:11–06:15 | 276100 | First test of option 0 (`gpuDirectRDMACapable`), 2 + 2 H100 on `alphagpu13`/`15`, QoS `priority`. Probe: `GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED` = 1 on all GPUs. SendRecv and AllGather failed with the unix-socket error, which led to the real cause (zero ClusterUUID, [below](#why-the-runs-failed-with-a-socket-error)). The multimem AllReduce plan failed with "Invalid operation type: glre" |
| 06:20–06:21 | 276330 | Rebuild with all three patches: success |
| 06:37–07:02 | 276331 | 2 + 2 H100 on `alphagpu13`/`17`. **SendRecv across servers passed the correctness check over InfiniBand**, with 64 MB cuMem buffers registered through `nvidia_peermem`. Rank 0 then hung and the job reached its time limit |
| 07:59–08:04 | 276359 | 2 + 2 H100 on `alphagpu13`/`18`, per-run time limit 180 s. **Hierarchical AllReduce with multimem and InfiniBand passed** at 1 MB and 256 MB; AllGather passed; SendRecv passed its correctness check, then rank 0 hung in the timing loop again |

| 17:15–17:22 | 277027 | MSCCL++ moved into ForestColl as submodule `third_party/mscclpp`; rebuild there: success |
| from 18:00 | 277068 | E8.1 on 2 whole servers submitted (QoS `priority`); pending, because every H100 server runs at least one job that cannot be preempted (`standard`, `priority`, `long`) |
| 20:02–20:04 | 277306 | E8.1a on 2 GPUs per server, cancelled by me after 2 minutes: `nic_affinity.py` paired the GPUs with the wrong NICs (see below) |
| 20:03–20:40 | 277307 | E8.1a resubmitted with the parser fixed, on `alphagpu01`/`08`: 2 rounds, every run correct and finished |
| 12-15 to 12-16 | 277068 | Still pending. Slurm's start estimate moved from 12-15 07:40 to 12-15 18:25, then 12-16 03:11, then 12-18 15:03; two single-server jobs with higher priority moved ahead of it. Removing `--exclusive` with `scontrol update` was refused ("Access/permission denied") |
| 12-16 17:40 | 280898 | E8.1 submitted with 4 GPUs per server, not exclusive (`e8_1_nic_rate.sbatch` made independent of the GPU count) |
| 12-17 01:57–02:52 | 280898 | Ran on `alphagpu04`/`06`, finished |
Raw outputs of the smoke and diagnostic jobs are in `experiments/multinode_eval/results/smoke/job<id>/`.

## The DMA-BUF problem

### What MSCCL++ needs

A multimem + NIC schedule from plan 01 uses two kinds of operation on the same data buffer:

- **multimem** inside a server: multicast store and load-reduce through the NVSwitch. The buffer must be allocated with the CUDA virtual memory API (`cuMemCreate`, here called a *cuMem buffer*) and bound to a multicast object. MSCCL++ calls this a switch channel.
- **RDMA** between servers: the NIC reads or writes GPU memory directly (GPUDirect RDMA). The NIC must register the buffer first. MSCCL++ calls this a port channel.

MSCCL++ allocates every buffer of an execution plan as a cuMem buffer, so one buffer can serve both roles.

### Why registration fails on Alpha

![How GPU memory reaches the NIC](figures/dmabuf_memory_paths.svg)

A NIC can register GPU memory in two ways:

- **DMA-BUF:** the GPU driver exports the memory as a Linux DMA-BUF file descriptor, and the NIC driver imports it (`ibv_reg_dmabuf_mr`). This works for cuMem buffers, but the GPU driver must support it. On Alpha's H100 servers `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` is 0 on every GPU. The proprietary NVIDIA kernel module is installed, and DMA-BUF export generally needs the open kernel module. NCCL's log line "GPU Direct RDMA (DMABUF) enabled for HCA …" only means the NIC side supports DMA-BUF; it says nothing about the GPU.
- **nvidia_peermem:** the NIC driver asks the GPU driver to pin the memory behind a GPU pointer (`ibv_reg_mr`). This works for `cudaMalloc` memory, which is what NCCL uses for its internal buffers. Stock MSCCL++ refuses to try it for cuMem buffers and throws "DMABUF is required". With a patch that let it try, `ibv_reg_mr` returned EFAULT (Bad address).

So on Alpha, **a buffer that can join a multicast object cannot be registered with the NIC by MSCCL++**, and every MSCCL++ plan that uses a port channel fails.

### Why the runs failed with a socket error

![Failure chain of the socket error](figures/ipc_domain_failure_chain.svg)

On 12-13 I explained the AllGather's unix-socket error as a result of the missing NIC registration. Job 276100 showed this was wrong: the error came back after NIC registration was fixed. The real cause is how MSCCL++ decides which ranks share an NVLink domain. Each rank computes an "IPC domain hash" from the NVLink fabric info that NVML reports (cluster UUID and clique id), and falls back to a hash of the host name when there is no fabric info. Alpha's H100 servers report fabric state "Completed" but with an all-zero cluster UUID and clique 0, on every server. So every rank on every server gets the same hash, MSCCL++ treats both servers as one NVLink domain, and the executor imports the remote buffer through CUDA IPC. CUDA IPC asks the buffer owner's unix socket in `/tmp`, which exists only on the other server, hence "connect() failed". The fix ignores an all-zero cluster UUID.

### Why NCCL works on the same servers

NCCL copies user data into its own internal buffers and registers those with the NIC. In job 275382 NCCL also worked with its internal buffers allocated through cuMem (`NCCL_CUMEM_ENABLE=1`) and DMA-BUF disabled. So peermem *can* pin some cuMem memory on Alpha.

Reading the code afterwards shows one difference: NCCL sets `prop.allocFlags.gpuDirectRDMACapable = 1` when it calls `cuMemCreate` (`~/nccl/src/include/alloc.h:330`), and MSCCL++ v0.10.0 does not (`~/mscclpp/src/core/gpu_utils.cc`, `gpuCallocPhysical`). CUDA requires this flag for GPUDirect RDMA on cuMem memory. My first peermem patch changed only `ib.cc`, not the allocation, so job 275382 did not test this. Jobs 276331 and 276359 confirmed it (see below).

### Ways forward

![Ways forward](figures/dmabuf_options.svg)

| Option | What it takes | Cost | Keeps one runtime for all schedules |
|---|---|---|---|
| 0. Set `gpuDirectRDMACapable` in MSCCL++'s cuMem allocation and let `ib.cc` use peermem | About 10 lines plus one two-server job | Small | Yes |
| A. Admins switch the H100 servers to the open kernel module (DMA-BUF) | An email to sysadmin@empireai.edu | Not under our control | Yes |
| B. Staging buffers in MSCCL++: `cudaMalloc` buffers for port channels, cuMem buffers for switch channels | C++ work in MSCCL++'s executor and plan format | Large; the extra copy also costs NVLink time | Yes |
| C. Own multimem kernels (`experiments/common/mcmulti.cu`) plus NCCL send/recv for the NIC hops | A new harness | Medium | No |

Option 0 worked (jobs 276331 and 276359), so options A, B and C are not needed.

## Update 2026-12-14: MSCCL++ works across servers

Three patches on branch `alpha-peermem-vmm` of `~/mscclpp` (from v0.10.0, not committed; each result directory has the diff as `mscclpp_patch.diff`):

| Patch | Files | Why |
|---|---|---|
| Allocate cuMem buffers with `gpuDirectRDMACapable = 1` when the GPU reports `GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED`; let `IbMr` register such buffers through `nvidia_peermem` (`ibv_reg_mr`) when DMA-BUF is not available | `gpu_utils.cc`, `ib.cc` | The DMA-BUF problem above |
| Ignore an all-zero NVLink cluster UUID when computing the IPC domain hash | `utils_internal.cc` | The socket error above |
| Add a standalone multimem load-reduce operation (`glre`) to the executor, and make the Python DSL emit it in the executor's format | `execution_common.hpp`, `execution_plan.cc`, `execution_kernel.hpp`, `operations.py` | v0.10.0's executor knew only the fused load-reduce + multicast store (`glres`); the hierarchical AllReduce needs the reduced shard in a local buffer before it goes to the NIC |

Test plan: `experiments/multinode_eval/plans/hier_allreduce_nvls_port.py`. On each server, every GPU load-reduces two shards through the server's multicast object (multimem), sends one of them to the same-numbered GPU on the other server over InfiniBand, adds the shard it receives, writes the sum into the peer's multicast-bound input buffer with InfiniBand, and both shards are then multicast-stored to all GPUs of the server. So the NIC both reads from and writes into buffers that are bound to a multicast object.

Results of job 276359 (2 + 2 H100, `alphagpu13`/`18`, float16, in place, 5 iterations per CUDA graph, 5 graph launches; raw outputs in `experiments/multinode_eval/results/smoke/job276359/`). "Correct" means MSCCL++'s verification kernel checked every element of every rank and found no error. The times are smoke-test numbers only: other jobs shared the servers, only 2 of 8 GPUs per server were used, and the plans were not tuned.

| Plan | Size per rank | Correct | Time per run (all ranks) | algBW |
|---|---|---|---|---|
| Hierarchical AllReduce, multimem + InfiniBand | 1 MiB | yes | 112 µs | 9.4 GB/s |
| Hierarchical AllReduce, multimem + InfiniBand | 256 MiB | yes | 22.6 ms | 11.9 GB/s |
| MSCCL++ example AllGather, 2 servers | 64 MiB output | yes | 1.95 ms | 34.4 GB/s |
| MSCCL++ example SendRecv, 2 servers | 64 MiB | yes | 2.82 ms (ranks 1–3) | 23.8 GB/s |

Findings:

- **[measured] On Alpha, MSCCL++ can register multicast-capable cuMem buffers with the NIC through `nvidia_peermem`**, once the buffers are allocated with `gpuDirectRDMACapable`. DMA-BUF is not needed. The 256 MiB AllReduce registered 256 MiB buffers on every rank.
- **[measured] A schedule that mixes multimem and InfiniBand on the same buffers runs and gives correct results** on two servers.
- **[measured] The SendRecv example hangs on rank 0 in the timing loop**, after its correctness check passed, in both jobs where it ran (276331, 276359). The Python stack shows rank 0 waiting for its GPU (`end.synchronize()` in `bench_time`); ranks 1–3 finished. The AllReduce and AllGather plans exited cleanly, so this is not a general shutdown problem. Not yet explained.

## Update 2026-12-14 (evening): is the AllReduce rate reasonable?

The hierarchical AllReduce of job 276359 reached 11.9 GB/s at 256 MiB, far below what two servers should give. Job 277307 (E8.1a, `slurm/e8_1a_hier_check.sbatch`) measures the same 2 + 2 GPUs with three tools, to find which layer loses the rate. It runs on 2 GPUs per server, so other jobs share the servers: the numbers below are preliminary. Each arm ran twice, interleaved; the table gives both rounds (`experiments/multinode_eval/results/2026-12-14/e8_1a_job277307/`, parsed by `analyze_nic_rate.py` into `summary.json`). Every MSCCL++ run passed executor_test's element check.

**What to expect [model, idealized].** With n = 2 GPUs per server, each GPU must send half the buffer over its NIC (S/2) and receive as much. At the measured NIC rate of 48.7 GB/s, no AllReduce can exceed algBW = S ÷ (S/2 ÷ 48.7) ≈ 97 GB/s on these 4 GPUs. The test plan runs its steps one after another, so it should reach less.

**MSCCL++ picks the wrong NIC by default.** MSCCL++ gives local rank i the i-th InfiniBand device in the system's list (`mlx5_0`, `mlx5_1`, …), whatever the PCIe distance. A partial allocation got physical GPUs 2 and 3, whose NICs on the same PCIe switch are `mlx5_2` and `mlx5_4`, so MSCCL++ used `mlx5_0` and `mlx5_1` (other PCIe switches, same CPU socket). On a whole server it would be worse: the device list contains `mlx5_3` and `mlx5_9`, which are Ethernet ports, so GPU 3 would get an Ethernet port. The fix needs no code: set `MSCCLPP_HCA_DEVICES` to the nearest NIC of each GPU, as `nic_affinity.py` computes from `nvidia-smi topo -m`. NCCL chooses the nearest NIC by itself (it used `mlx5_2` and `mlx5_4` here).

**Results, rounds 1 and 2** (GB/s per GPU per direction for the transfers; algBW for the AllReduces; "a / b" = round 1 / round 2):

| What | Nearest NIC | NIC chosen by MSCCL++ by default |
|---|---|---|
| perftest `ib_write_bw`, GPU memory, 8 MiB messages, GPU 0 alone | 49.1 / 48.8 | 24.8 / 24.8 |
| perftest, both pairs at once (GPU 0, GPU 1) | 48.7, 48.7 / 48.9, 48.9 | — |
| perftest, host memory | 46.9 / 47.0 | — |
| MSCCL++ port channels, both pairs at once, 1 channel, 64 MiB | 47.4 / 47.4 | 18.7 / 17.5 |
| same, 256 MiB | 45.0 / 47.9 | 18.7 / 17.7 |
| MSCCL++ port channels, 4 channels, 64 MiB | 48.4 / 48.4 | 17.7 / 15.1 |
| same, 256 MiB | 49.0 / 49.0 | 17.6 / 16.7 |
| Hierarchical AllReduce (multimem + NIC), 1 thread block, 64 MiB | 15.2 / 15.2 | 12.1 / 11.9 |
| same, 256 MiB | 14.4 / 14.6 | 11.7 / 11.7 |
| same, 1 GiB | 14.6 / 14.6 | 11.7 / 11.8 |
| Hierarchical AllReduce, 4 thread blocks (`--instances 4`), 64 MiB | 41.0 / 41.0 | 25.2 / 25.2 |
| same, 256 MiB | 37.8 / 39.8 | 23.1 / 23.0 |
| same, 1 GiB | 39.9 / 39.8 | 23.6 / 23.5 |
| NCCL AllReduce, Ring, 64 / 256 / 1024 MiB | 59.4, 63.9, 64.3 / 59.3, 63.3, 64.1 | |
| NCCL AllReduce, Tree, 64 / 256 / 1024 MiB | 50.9, 86.5, 90.3 / 51.2, 86.3, 90.5 | |

Findings (preliminary):

- **[measured] GPUDirect RDMA through `nvidia_peermem` reaches the line rate.** 49 GB/s is 98% of 400 Gb/s, from GPU memory, with both pairs at once. Registering memory with peermem instead of DMA-BUF costs nothing in transfer rate.
- **[measured] MSCCL++ port channels also reach it (45–49 GB/s), once each GPU uses its nearest NIC.** With MSCCL++'s default NIC choice they reach 18 GB/s. The runtime itself is fit for E8.4.
- **[measured] The 11.9 GB/s of job 276359 had two causes:** the wrong NIC, and a plan that ran everything on one thread block. With the nearest NIC and 4 thread blocks the same AllReduce reaches 38–41 GB/s.
- **[measured] It is still below NCCL's Tree (90 GB/s at 1 GiB, 93% of the 97 GB/s limit).** NCCL's Tree shows the limit can almost be reached on these servers. The remaining gap of the test plan is in its structure: its steps are not pipelined, so the NIC is idle while the GPU runs multimem, and the other way round. The synthesized schedules must pipeline their chunks to compete.

Problems met in this step:

- **`nic_affinity.py` paired GPUs with the wrong NICs at first.** `nvidia-smi topo -m` underlines its header with terminal escape codes, so the first column name was not recognised and every column shifted by one. Found 2 minutes into job 277306 by reading the pairing; fixed by removing the escape codes; job resubmitted.
- **NCCL's log lines break into its result rows** when `NCCL_DEBUG=INFO`, which first made the parser read busBW as algBW. Fixed in `analyze_nic_rate.py`. Future scripts should send NCCL's log to a separate file (`NCCL_DEBUG_FILE`).

## Update 2026-12-17: NIC rate on 4 GPUs per server

Job 277068 (E8.1 on two whole servers) waited more than two days without starting, so the same script ran with 4 GPUs per server as job 280898 on `alphagpu04` and `alphagpu06`, 12-17 01:57–02:52 UTC. Other jobs used the remaining 4 GPUs of each server, so the numbers are preliminary in the same sense as E8.1a. Results: `experiments/multinode_eval/results/2026-12-17/e8_1_job280898/`, parsed by `analyze_nic_rate.py` into `summary.json`. GPU g of one server is paired with GPU g of the other; each GPU uses the NIC on its own PCIe switch (PIX) on both servers:

| GPU (job-local index) | `alphagpu04`: NIC, CPU socket | `alphagpu06`: NIC, CPU socket |
|---|---|---|
| 0 | mlx5_2, 0 | mlx5_0, 0 |
| 1 | mlx5_4, 0 | mlx5_1, 0 |
| 2 | mlx5_5, 1 | mlx5_2, 0 |
| 3 | mlx5_6, 1 | mlx5_4, 0 |

Results [measured], GB/s per GPU, 3 rounds for perftest and 2 for NCCL and MSCCL++ (range over rounds):

| What | Rate (GB/s) |
|---|---|
| perftest RDMA write, 8 MiB, GPU 0 or 1 alone, nearest NIC | 49.0–49.1 |
| perftest, GPU 0 and 1 at the same time (GPU 2 and 3 failed, see below) | 49.0–49.1 each |
| perftest, both directions at once, GPU 0 and 1 at the same time | 97.0–97.1 each (sum of both directions) |
| perftest, 4 queue pairs, GPU 0 | 49.4 |
| perftest RDMA read, GPU 0 | 44.9 |
| perftest from host memory (peak of size sweep) | 46.6–46.8 |
| MSCCL++ port channels, 4 pairs at once, nearest NIC, 1 GiB, 1 / 4 channels | 47.6–48.0 / 48.2–49.1 (slowest rank) |
| MSCCL++ port channels, GPU 0 alone, nearest NIC, 1 GiB, 1 / 4 channels | 48.0 / 49.2 |
| MSCCL++ port channels, 4 pairs at once, default NIC, 64 MiB, 1 / 4 channels | 10.2–10.3 / 10.6–11.3; 1 GiB did not finish within 240 s |
| NCCL `sendrecv_perf`, GPU 0 alone, 1 GiB | 22.4–22.8 |
| NCCL `sendrecv_perf`, 4 pairs at once, 1 GiB | 22.3–22.8 each |

Findings:

- **The NIC path delivers line rate from GPU memory, also with four NICs busy at once.** perftest reaches 49.1 GB/s (98% of 400 Gb/s) per GPU, and MSCCL++ with four pairs at once reaches 47.6–49.1 GB/s on its slowest rank, including the two GPUs on socket 1 of `alphagpu04`. This repeats the E8.1a result on twice as many NICs.
- **MSCCL++'s default NIC choice is wrong on these servers, and worse than in E8.1a.** By default local rank i uses the i-th verbs device, here mlx5_0–mlx5_3. mlx5_3 is the Ethernet (RoCE) port, so the pair on GPU 3 crosses to a different network; the slowest pair limits all four to 10–11 GB/s, and the 1 GiB runs did not finish. Every MSCCL++ job must set `MSCCLPP_HCA_DEVICES` from `nic_affinity.py`.
- **NCCL point-to-point reaches only about half the NIC rate (22.4–22.8 GB/s) on the correct NIC with GPU-direct RDMA.** The log shows NIC 2 on `alphagpu04` and NIC 0 on `alphagpu06`, both `GDRDMA`. Since NCCL's AllReduce reached 90 GB/s in E8.1a on the same kind of servers, this is NCCL's point-to-point configuration, not the hardware. A likely cause, not yet tested: NCCL opens only a few channels per network peer for send/receive (`NCCL_NCHANNELS_PER_NET_PEER`). It matters only if NCCL send/receive is used as a baseline.
- **Not measured yet:** the cost of a NIC on the other CPU socket, perftest on GPU 2 and 3, and latency (all lost to script errors, below). The oddity that MSCCL++ with 4 channels and 4 pairs gives only 5.6 GB/s at 1 MiB, against 21–23 GB/s for one pair, is unexplained.

Problems met in this step:

- **Binding perftest to the NIC's NUMA node failed on socket 1.** On a shared server Slurm gave the job CPUs on socket 0 only, so `numactl --cpunodebind=1` failed and every perftest on mlx5_5 and mlx5_6 (GPU 2, GPU 3 and the far-NIC test) did not run. Fixed in `e8_1_nic_rate.sbatch`: bind only when the job owns CPUs on that node, otherwise run unbound and record it.
- **perftest has no GPU-memory latency test with plain RDMA write.** Fixed: `ib_write_lat` now uses `--write_with_imm`.

## Other problems met, briefly

- **The image build on the login node was slow** because of the per-user CPU and memory limit. Fix: build in a CPU-only compute job, which started at once despite Slurm's estimate.
- **MSCCL++ was first placed under `$PROJECT_DIR`.** It belongs in home with the other repositories, which are edited often (`~/mscclpp`, build trees named `build-x86_64-<image>`, following `~/.claude/CLAUDE.md`).
- **"busBW" from nccl-tests is the wrong metric here.** Its factor 2(N−1)/N fits a ring AllReduce only. The plan now uses a per-port load factor: for each NVLink and NIC port, the bytes the schedule moves through that port per byte of payload. Multiplied by algBW, it gives the port's required data rate, which can be compared with NVLink and IB hardware counters. `schedule_model.py` computes it from the stored trees.
- **`pkill -f` matched its own shell** and killed it. Kill by PID instead.

## Open items

- E8.1 on 2 whole servers (job 277068, pending since 12-14): 8 NICs at once. The 4-GPU run (job 280898) still lacks the far-NIC cost and latency; the fixed script can measure them.
- Find why NCCL send/receive reaches only 22–23 GB/s per NIC, if NCCL send/receive becomes a baseline.
- Set `MSCCLPP_HCA_DEVICES` from `nic_affinity.py` in every MSCCL++ job script.
- Explain the SendRecv hang on rank 0 of MSCCL++'s example plan (does not affect the port-channel plan `plans/port_pairs.py`).
- Write the translator from plan-01 trees to MSCCL++ execution plans, with pipelined chunks and several thread blocks per GPU; the E8.4 batch script with counter snapshots.
- Update `experiments/multinode_eval/08_multinode_eval.md`: make E8.4 the main experiment, use the per-port load factor instead of busBW, and record the Alpha findings above. Add the metric to `experiments/00_common_setup.md`.
