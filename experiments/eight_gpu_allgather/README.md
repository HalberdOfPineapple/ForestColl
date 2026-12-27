# How many blocks should move data on eight H100 GPUs?

**[Measured] Direct sends won standalone AllGather at low block counts and Ring won at the highest count after chunk tuning. In ThunderKittens, adding senders slowed the smaller fused operation even when the compute block count stayed fixed.** Compute work per block explains part of the pattern. The order in which input rows arrive also matters.

[Plan 11](11_eight_gpu_allgather.md) · [Metric registry](../00_common_setup.md) · 2026-12-21 UTC · H100 GPUs 0–7 · 585 standalone and 240 fused or control batches · no rejected batches or incorrect checked elements. One launcher attempt ended before any measurements.

| Question | Result | Implication |
|---|---|---|
| Does the route matter with identical unicast instructions? | At 512 MiB and 256 KiB chunks, Direct led by 486.04 µs at 8 blocks. Ring led by 840.92 µs at 32 blocks | Choose the route together with the block budget |
| Does the busiest compute block gain a tile at the predicted split? | At global dimension 16,384 the maximum goes from 8 to 9 tiles. Preloaded compute took 0.1898 ms longer with 127 than with 128 compute blocks | Include whole tiles when estimating compute time |
| Can that explain the whole slowdown? | With 124 compute blocks at the same shape, 8 senders took 0.5238 ms longer than 2 | Also test when the needed rows become usable |

Differences above are medians of five within-round differences. Standalone uses single-destination writes and the fused kernel uses switch multicast. No comparison here measures a fused speedup from swapping in Ring or ForestColl.

## Background and measurements

Each GPU starts with a different group of input rows. AllGather copies all groups to every GPU.

A matrix multiplication (GEMM) can start on local rows while the remote rows are still arriving. A fused kernel assigns both tasks to different thread blocks on the same GPU.

| Word | Meaning | Metric |
|---|---|---|
| Block | A group of threads scheduled together on one streaming multiprocessor (SM) | |
| Payload | Complete gathered input on one GPU, including its own rows | |
| Standalone time | Longest GPU span from earliest timed block start to latest block finish on that GPU, divided by 30 passes | H17 |
| Algorithmic bandwidth (algBW) | Payload bytes per GPU divided by seconds per pass and by one billion, in GB/s | H17 |
| Operation time | Longest CUDA event duration among the eight GPUs divided by 20 calls, in ms | H18 |
| Row wait | Sum of time spent waiting for remote row groups by one input loader, largest sum across blocks and GPUs in one diagnostic call, in µs | H19 |
| Correctness | Count of words or tensor elements unequal to the reference | H9 |

A round contains one batch for every configuration in random order. For differences, subtract the two times within each round and then take the median. Ranges give the minimum and maximum observed differences.

| Example | Calculation |
|---|---|
| First standalone batch, Ring, 32 MiB, 4 blocks, 64 KiB chunks | 26,530,208 ns ÷ 30 ÷ 1,000 = 884.34 µs per pass |
| Bandwidth of that batch | 33,554,432 bytes ÷ 884.34 µs ÷ 1,000 = 37.94 GB/s |
| First fused batch, delayed input, dimension 16,384 and 8 senders | GPU 4 had the largest average at 3.0336 ms per call |

### Shared setup

| Item | Value |
|---|---|
| Host | brev-4ieq2eav4, one server, eight H100 80 GB GPUs, every pair connected through NVSwitch with 18 NVLink links |
| Device order | GPUs 0–7 in PCI bus order, driver 595.71.05 |
| Standalone | Python 3.12.16, CuPy 14.3.0, CUDA runtime reported by CuPy 13.5, NetworkX 3.7, one process |
| Fused | Python 3.12.3, PyTorch 2.13.0+cu130, reported NCCL 2.29.7, CUDA compiler 13.0.88, one process per GPU |
| Isolation | The standalone and fused runs used separate processes at different times. No clocks or power limits changed |

## E11.1 — Standalone AllGather routes

### Motivation

On [four GPUs](../allgather_routes/README.md), a source could either write directly to three peers or let its neighbors forward the data. Direct won with few blocks. Ring won with many.

On eight GPUs a piece can traverse seven hops, and each relay waits for it before forwarding it. Direct avoids this dependency but must serve seven peers. The four-GPU measurements cannot tell which cost grows faster.

### Setup

| Setting | Values |
|---|---|
| **Route** | Direct, Ring, ForestColl with default tree count and equal capacity in each direction between each GPU and one switch |
| **Blocks per GPU** | 2, 4, 8, 16, 32 in the main run. 8, 16, 32 in a new process for confirmation |
| **Output per GPU** | 32, 128, 512 MiB, including a local piece of 4, 16, 64 MiB respectively |
| **Chunk per send** | 64 or 128 KiB at 32 MiB. 64 or 256 KiB at larger sizes. Confirmation uses the larger choice |
| Fixed execution | GPUs 0–7, 256 threads per block, 16 bytes per thread per copy step, one signal per chunk per edge |
| Timing | Five rounds per process, 10 warm-up and 30 timed passes per batch, in-place data |

### Method

1. Generate a tree for every source. Verify that each destination has exactly one path from that source. ForestColl returned one tree per source (k = 1).
2. Run the sources concurrently. Split each piece into chunks and distribute consecutive chunk indices cyclically among blocks. At 32 MiB a 4 MiB piece divided into 128 KiB chunks gives all 32 blocks work.
3. Blocks work concurrently on different chunk indices. Each block sends in order of increasing hop distance and waits for a completion signal before forwarding. It finishes all incoming transfers for the current index before advancing.
4. Synchronize corresponding blocks across GPUs before reusing each pass's buffers. Time the passes inside the kernel. Compare all output words with their expected positions combined with a fresh random value after each batch.
5. Choose each route's faster chunk by median time over rounds one and two. Evaluate the chosen sizes on rounds three to five. Compare routes at a common chunk size in the separate confirmation run.

![Broadcast trees for the three schedules](results/2026-12-21/figures/trees.png)

Figure: each column highlights the GPU that starts with the piece. Each arrow represents a single GPU-to-GPU send. Blue shows Direct, orange Ring and green ForestColl.

| GPU 1's piece | Transfers |
|---|---|
| Direct | GPU 1 writes separately to every peer |
| Ring | 1 → 2 → 3 → 4 → 5 → 6 → 7 → 0 |
| ForestColl | 1 → 0 and 1 → 2 → 3 → 4 → 5 → 6 → 7 |

### Results

![AllGather bandwidth by block count](results/2026-12-21/figures/rates.png)

Figure: in each payload panel, x shows blocks per GPU on a doubling scale and y shows algBW in GB/s. Blue circles show Direct, orange squares Ring and green triangles ForestColl. Points show medians and lines show the full range of the three evaluation rounds.

**[Measured] Main evaluation after chunk tuning.** Each route cell gives chunk in KiB / time in µs / algBW in GB/s. Differences are in µs with the observed range in brackets. Negative values favor the named route over Direct.

| MiB | Blocks | Direct | Ring | ForestColl | Ring − Direct | ForestColl − Direct |
|---|---|---|---|---|---|---|
| 32 | 2 | 64 / 865.24 / 38.78 | 128 / 1389.31 / 24.15 | 128 / 1586.94 / 21.14 | 524.33 [521.74, 528.65] | 719.37 [711.59, 728.93] |
| 32 | 4 | 64 / 475.91 / 70.51 | 128 / 709.60 / 47.29 | 128 / 806.45 / 41.61 | 233.48 [232.22, 234.92] | 330.55 [326.81, 331.38] |
| 32 | 8 | 128 / 265.85 / 126.22 | 128 / 372.03 / 90.19 | 128 / 423.15 / 79.30 | 107.37 [98.37, 115.75] | 158.25 [148.80, 166.87] |
| 32 | 16 | 64 / 210.46 / 159.43 | 128 / 198.18 / 169.32 | 128 / 233.34 / 143.80 | -13.25 [-19.27, -12.28] | 21.50 [14.79, 22.88] |
| 32 | 32 | 64 / 157.16 / 213.50 | 128 / 118.67 / 282.76 | 128 / 158.44 / 211.78 | -38.49 [-38.92, -36.73] | 5.19 [1.28, 6.76] |
| 128 | 2 | 64 / 3825.07 / 35.09 | 256 / 4968.02 / 27.02 | 256 / 6034.29 / 22.24 | 1145.19 [1140.80, 1146.95] | 2209.22 [2208.37, 2212.65] |
| 128 | 4 | 64 / 2041.84 / 65.73 | 256 / 2520.80 / 53.24 | 256 / 3017.57 / 44.48 | 479.33 [466.80, 479.53] | 975.73 [970.25, 1014.70] |
| 128 | 8 | 64 / 1114.12 / 120.47 | 256 / 1275.53 / 105.22 | 256 / 1534.88 / 87.44 | 160.53 [159.17, 163.44] | 420.77 [419.47, 422.90] |
| 128 | 16 | 64 / 660.64 / 203.16 | 256 / 659.98 / 203.37 | 256 / 837.67 / 160.23 | -0.66 [-1.98, 7.62] | 185.21 [157.54, 187.90] |
| 128 | 32 | 64 / 519.69 / 258.27 | 256 / 374.60 / 358.30 | 256 / 496.62 / 270.26 | -145.12 [-151.87, -145.09] | -24.22 [-32.67, -23.07] |
| 512 | 2 | 64 / 15241.77 / 35.22 | 256 / 19762.84 / 27.17 | 256 / 23993.23 / 22.38 | 4521.07 [4512.69, 4598.57] | 8751.46 [8746.42, 8827.28] |
| 512 | 4 | 64 / 8110.48 / 66.19 | 256 / 9962.41 / 53.89 | 256 / 11982.20 / 44.81 | 1851.93 [1849.34, 1853.22] | 3871.72 [3840.96, 3875.10] |
| 512 | 8 | 64 / 4398.65 / 122.05 | 256 / 5020.56 / 106.93 | 256 / 6046.87 / 88.78 | 621.92 [618.57, 625.69] | 1648.23 [1641.88, 1667.91] |
| 512 | 16 | 256 / 2561.96 / 209.55 | 256 / 2585.36 / 207.66 | 256 / 3113.12 / 172.45 | 22.52 [-62.45, 34.04] | 547.45 [470.19, 558.94] |
| 512 | 32 | 256 / 2283.22 / 235.14 | 256 / 1476.21 / 363.68 | 256 / 1720.75 / 312.00 | -808.87 [-932.03, -806.00] | -576.90 [-687.49, -521.69] |

**[Measured] Fresh comparison at the same chunk size for all routes.** Each route column gives median algBW in GB/s across five rounds. The difference column gives median Ring time minus Direct time and its range.

| MiB | Blocks | Direct | Ring | ForestColl | Ring − Direct (µs) |
|---|---|---|---|---|---|
| 32 | 8 | 122.46 | 89.91 | 79.01 | 99.26 [94.88, 99.84] |
| 32 | 16 | 137.58 | 169.20 | 143.54 | -45.52 [-52.13, -30.76] |
| 32 | 32 | 171.97 | 282.81 | 207.13 | -73.31 [-86.03, -69.36] |
| 128 | 8 | 104.47 | 105.20 | 87.43 | -7.63 [-9.03, -3.55] |
| 128 | 16 | 178.52 | 202.99 | 160.41 | -90.63 [-106.21, -61.54] |
| 128 | 32 | 194.76 | 358.04 | 280.05 | -306.70 [-337.32, -221.26] |
| 512 | 8 | 118.32 | 106.87 | 89.02 | 486.04 [478.41, 505.98] |
| 512 | 16 | 209.25 | 207.48 | 172.08 | 26.50 [-30.03, 36.72] |
| 512 | 32 | 230.57 | 362.34 | 310.26 | -840.92 [-928.88, -761.31] |

### Interpretation

- **The reversal survives fixed chunks at 32 and 512 MiB.** At each payload all five confirmation rounds favor Direct at eight blocks and Ring at 32. A uniform change to link capacity preserves equal port loads for these schedules and cannot explain the reversal.
- **Chunk tuning changes the 128 MiB answer.** At eight blocks Ring narrowly led with a shared 256 KiB chunk. Allowing Direct to use 64 KiB put it ahead in all three main evaluation rounds. At 16 blocks the tuned range includes both signs.
- **At 512 MiB the choice is uncertain at 16 blocks.** Both processes recorded wins for each route. The measurements support a change between eight and 32 blocks without identifying an exact transition.
- **The default ForestColl trees never led after tuning.** They combine multiple destinations with waits for forwarding. Each route sends seven pieces per GPU. The timing does not isolate peer selection, signaling or waiting as the cause.

## E11.2 — Separating compute assignment from input delivery

### Motivation

The H100 ThunderKittens kernel assigns a fixed pool of blocks to senders and compute. A sender uses the Tensor Memory Accelerator to copy a rectangular input tile and issue a multicast store. NVSwitch delivers it to every GPU, including the sender.

A compute block works on local rows first. Before a remote group is usable, every worker assigned to that group must signal completion. More senders change both the signal count and the distribution of compute tiles.

### Setup

| Setting | Values |
|---|---|
| **Shape** | Square input A of dimension 16,384 or 32,768. Each GPU holds a column slice of B of width 2,048 or 4,096 respectively |
| Gathered input per GPU | 512 MiB or 2 GiB respectively, bfloat16 inputs and outputs |
| **Block setting** | 2, 4, 5 or 8. Original split uses that many senders and the remaining blocks for compute |
| **Variant** | Original, Matched, Preloaded, Fixed, Scratch, Delayed and sequential reference, defined below |
| Fixed execution | H100 GPUs 0–7, 132 blocks of 384 threads in the ThunderKittens main kernel. Each output tile covers 128 rows and 256 columns |
| Timing | Five shuffled rounds per shape, 5 warm-up and 20 timed calls per batch. The shapes ran in increasing order |

| Variant | Compute blocks | Senders | What the compute blocks read |
|---|---|---|---|
| Original | 132 minus setting | Setting | Original ThunderKittens input order |
| Matched | 132 minus setting | Setting | Same order through the code used for the controls |
| Preloaded | 132 minus setting | None | Complete input with no row waits |
| Fixed | 124 | Setting | Normal order. Unused blocks return immediately. At 8 senders this is Matched |
| Scratch | 124 | Setting | Complete input with no row waits. Senders multicast to a separate buffer |
| Delayed | 132 minus setting | Setting | Each GPU sends its first group of 256 rows last |
| Sequential | Library defaults | Library defaults | NCCL AllGather finishes before PyTorch GEMM starts |

### Method

1. Generate local rows and weights using the GPU number as the random seed. Compute the complete reference input and output using sequential execution. Invalidate output and missing input regions before each correctness trial.
2. Check all gathered elements and output elements on all GPUs before timing each batch. For Scratch, check the separate multicast destination. For Preloaded, copy the complete input before timing.
3. Assign consecutive output tiles cyclically to compute blocks. At dimension 16,384 there are 128 × 8 = 1,024 tiles per GPU. After eight rounds 128 blocks have finished all tiles, while 127 blocks have eight tiles left.
4. Compare Original and Preloaded across that change. Compare Fixed and Scratch while varying only the number of active senders within each variant.
5. Compare Delayed with Matched. For example, GPU 0 computes local rows first, then needs rows from GPU 1. Delayed sends all later groups before that group, so GPU 0 can wait despite receiving other data.
6. In a separate instrumented call per setting, record the block, SM, row group and timestamps around each remote wait. Sum the waits per block and take the largest sum. These traces use separate code and are excluded from timing.

### Results

![Time of fused and control operations](results/2026-12-21/figures/fused.png)

Figure: x shows the block setting and y shows milliseconds per operation. Blue circles show Original, green triangles Preloaded, orange squares Fixed and purple diamonds Delayed. Each panel starts at zero and shows five-round medians with bars spanning all rounds.

**[Measured] Times and waits.** Dimension is the side of A and Split is the block setting above. Original through Delayed give median operation times in ms. Wait and Delayed wait give the maximum accumulated loader wait in µs for Matched and Delayed, each from one separate diagnostic call.

| Dimension | Split | Original | Matched | Preloaded | Fixed | Scratch | Delayed | Wait | Delayed wait |
|---|---|---|---|---|---|---|---|---|---|
| 16384 | 2 | 1.8167 | 1.8275 | 1.5953 | 1.7121 | 1.7790 | 2.7355 | 748.5 | 1456.7 |
| 16384 | 4 | 1.8605 | 1.8261 | 1.5295 | 1.8532 | 1.9022 | 2.8582 | 442.7 | 1302.0 |
| 16384 | 5 | 2.0810 | 2.0692 | 1.7190 | 2.0340 | 1.7384 | 2.9959 | 531.5 | 1277.0 |
| 16384 | 8 | 2.2109 | 2.2520 | 1.7614 | 2.2520 | 1.7197 | 3.0226 | 666.4 | 1278.1 |
| 32768 | 2 | 13.5231 | 13.6032 | 13.1195 | 14.0973 | 13.9805 | 17.2035 | 18.6 | 4607.1 |
| 32768 | 4 | 13.5820 | 13.6247 | 13.1287 | 14.1097 | 14.5604 | 25.8609 | 18.8 | 4290.4 |
| 32768 | 5 | 13.9606 | 13.7683 | 13.4941 | 14.2726 | 14.0591 | 26.9613 | 18.0 | 4354.5 |
| 32768 | 8 | 14.0698 | 14.1517 | 13.7220 | 14.1517 | 14.2971 | 27.1917 | 18.0 | 4408.3 |

The sequential medians were 2.8389 ms at dimension 16,384 and 18.1109 ms at dimension 32,768. Two senders gave the lowest Original median at both sizes.

**[Measured] Selected paired changes.** Each row subtracts the earlier setting from the later setting within a round. A positive difference means the later setting took longer. The [full table](results/2026-12-21/fused/tables.md) includes every comparison.

| Dimension | Comparison | Median (ms) | Min (ms) | Max (ms) |
|---|---|---|---|---|
| 16384 | original 8 − 2 | 0.3830 | 0.3650 | 0.6193 |
| 16384 | original 5 − 4 | 0.2531 | 0.1685 | 0.2950 |
| 16384 | preload 8 − 2 | 0.1476 | -0.0204 | 0.2355 |
| 16384 | preload 5 − 4 | 0.1898 | 0.0589 | 0.2404 |
| 16384 | fixed 8 − 2 | 0.5238 | 0.4183 | 0.6162 |
| 16384 | scratch 8 − 2 | 0.0326 | -0.1444 | 0.0510 |
| 16384 | delayed − matched at 8 | 0.7894 | 0.6403 | 0.8200 |
| 32768 | original 8 − 2 | 0.6617 | 0.1356 | 0.8229 |
| 32768 | original 5 − 4 | 0.4348 | -0.3816 | 1.0217 |
| 32768 | preload 8 − 2 | 0.6969 | 0.6025 | 0.7776 |
| 32768 | preload 5 − 4 | 0.3654 | -0.0174 | 0.5508 |
| 32768 | fixed 8 − 2 | 0.2010 | -0.2170 | 1.7744 |
| 32768 | scratch 8 − 2 | 0.2115 | -0.5366 | 0.4882 |
| 32768 | delayed − matched at 8 | 12.8688 | 9.6963 | 14.3401 |

### Interpretation

- **The predicted compute step appeared at the smaller shape.** The Preloaded and Original differences from four to five blocks were positive in every round. The compute mapping changed in both cases. This supports including discrete tile counts when estimating compute time.
- **The compute step is insufficient.** With 124 compute blocks, moving from two to eight senders cost time in all five rounds at the smaller shape. Removing the dependency on arriving rows in Scratch gave differences of both signs. Scratch also changes the destination address and memory reuse.
- **The larger shape behaves differently.** Preloaded consistently slowed from setting two to eight. The maximum tile count increased from 32 to 34. With fixed compute capacity the paired differences spanned both signs, so the same sender penalty is unproven here.
- **Delivery order matters at both sizes.** Delaying the first group slowed every matched pair. This deliberately poor order demonstrates sensitivity. It gives no estimate of how much a better order could save over the original.
- **The largest wait does not explain the entire timing change.** At dimension 32,768 with eight senders, the delayed trace showed 4.41 ms of maximum accumulated waiting while the median paired slowdown was 12.87 ms. These come from separate executions. The additional delay remains unexplained.

## Where the measurements apply

For a standalone operation, select a route and chunk size together. For fused GEMM, first estimate whole output tiles per compute block and measure the effect of waiting for the next group of rows. The best measured static split is the baseline a new delivery order must beat.

The standalone executor writes one peer at a time. ThunderKittens uses multicast and has no forwarding tree in this test. These results establish no gain from adding a new constraint to ForestColl or from changing the fused route.

## Limits

- Only one server and one ForestColl packing per topology were tested. The standalone kernel waits after each chunk index. An executor that overlaps more indices could rank the same trees differently.
- Correctness was checked at standalone batch end and before each fused timing batch. The repeated calls reuse the same inputs. These checks cannot exclude every transient error.
- Preloaded retains kernel setup and final synchronization. Scratch changes memory placement as well as input dependence. Neither isolates the cost of one individual hardware unit.
- The instrumented kernel spilled registers to local memory while the timed kernels did not. Each trace samples one call and measures the input loader, which can overlap other work. The maximum wait cannot be added to compute time.
- Five rounds characterize short-term variation. The larger shape always ran second. No inference here requires comparing absolute timing across the two harnesses.

## Session log

| UTC on 2026-12-21 | Work on GPUs 0–7 | Outcome |
|---|---|---|
| 16:27:26–16:28:47 | Standalone main process | 90 configurations × 5 rounds |
| 16:28:51–16:29:06 | Fresh standalone comparison | 27 configurations × 5 rounds |
| Between confirmation and fused setup | Dynamic rendezvous stopped before workers started | No samples. The next launch used a fixed loopback address |
| 16:30:14–16:31:15 | Fused and control measurements, then diagnostics for each shape | 24 configurations × 5 rounds × 2 shapes, plus 16 diagnostic calls across the two shapes |

## Files and reproduction

| Files | Contents |
|---|---|
| [Route driver](../allgather_routes/run.py) and [kernel](../allgather_routes/routes.cu) | Shared four- and eight-GPU executor |
| [Main setup](results/2026-12-21/main/setup.json), [records](results/2026-12-21/main/batches.jsonl), [tables](results/2026-12-21/main/tables.md) | Trees, send order, timing spans and fixed-chunk rates |
| [Confirmation setup](results/2026-12-21/confirm/setup.json), [records](results/2026-12-21/confirm/batches.jsonl), [comparison](results/2026-12-21/confirm/comparison.md) | Fresh process using the larger chunk |
| [Extension builder](build.py) and [fused driver](fused.py) | Original H100 source with separate controls built under the ignored bin directory |
| [Fused setup](results/2026-12-21/fused/setup.json), [records](results/2026-12-21/fused/times.jsonl), [traces](results/2026-12-21/fused), [tables](results/2026-12-21/fused/tables.md) | ThunderKittens revision and source digest, per-GPU times, errors, diagnostic arrays and paired differences |
| [Figures and tables](make_figures.py) and [confirmation analysis](../allgather_routes/confirm.py) | Analysis from saved measurements |

From this directory in the forestcoll environment, reproduce the tables and figures without GPUs.

```bash
python ../allgather_routes/confirm.py results/2026-12-21/confirm
python make_figures.py results/2026-12-21
```

For a new eight-GPU allocation set OUT to a new absolute results directory and TK_ROOT to the ThunderKittens checkout recorded in the fused setup. Run the first two measurements from the shared route directory using the forestcoll environment.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
cd ../allgather_routes
python run.py "${OUT:?}/main"
python run.py "$OUT/confirm" --confirm --seed 20261222
cd ../eight_gpu_allgather
```

Use the PyTorch environment for the build and fused run. Choose an available local port.

```bash
python build.py
OMP_NUM_THREADS=1 torchrun --master-addr=127.0.0.1 --master-port=29531 --nproc-per-node=8 fused.py "${OUT:?}/fused"
```
