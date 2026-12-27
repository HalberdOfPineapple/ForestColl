# When does Ring beat direct AllGather on four H100 GPUs?

**[Measured] Direct won with 2–8 communication blocks per GPU. Ring won with 32 at every tested payload.** With 16 blocks and 256 KiB chunks, Ring won at 32 MiB and Direct won at 128 and 512 MiB. The default ForestColl trees never won after chunk tuning.

[Plan 10](10_allgather_routes.md) · [Series setup](../00_common_setup.md) · 2026-12-21 UTC · GPUs 4–7 · 450 main batches and 135 confirmation batches · 0 rejected batches and 0 incorrect output words at batch end.

| Gathered output per GPU | Fastest at 8 blocks | Fastest at 16 blocks | Fastest at 32 blocks |
|---|---|---|---|
| 32 MiB | Direct | Ring | Ring |
| 128 MiB | Direct | Direct | Ring |
| 512 MiB | Direct | Direct | Ring |

These winners agree between the main evaluation after tuning and a fresh run with 256 KiB chunks for all routes. The counts refer to thread blocks launched by the kernel. We did not measure how many physical processing units ran them.

## Words and measurements

| Word | Meaning | Metric |
|---|---|---|
| AllGather | Every GPU starts with its own piece in its final position and receives all other pieces | |
| Payload | Size of the complete output on one GPU, including the local piece | |
| Thread block (CTA) | Threads that execute together on a streaming multiprocessor (SM) | |
| Chunk | Part of a source piece that one block sends to one peer before signaling completion | |
| Time per pass | Longest timed span across GPUs divided by the number of timed AllGathers, in microseconds (µs) | H17 |
| Algorithmic bandwidth (algBW) | Payload bytes per GPU divided by seconds per pass and by one billion, in GB/s | H17 |
| Paired difference | Time for the indicated route minus Direct time in the same randomized round. Negative means faster than Direct | H17 |
| Correct output | Every 32-bit word equals its position in the full output combined with a batch-specific value by bitwise exclusive OR | H9 |

Each GPU reads its own global timer. Its span runs from the earliest block start after warm-up to the latest block finish. We use the longest span so a faster GPU cannot hide a slower one.

| Worked example from the first batch | Value |
|---|---|
| Ring on GPUs 4–7, 4 blocks × 256 threads, 64 KiB chunks, 32 MiB output | 10 warm-up and 30 timed passes |
| Spans on GPUs 4, 5, 6 and 7 (ns) | 23,557,248 / 23,559,616 / 23,559,168 / 23,556,800 |
| Time per pass | 23,559,616 ÷ 30 ÷ 1,000 = 785.32 µs |
| algBW | 33,554,432 ÷ 785.32 ÷ 1,000 = 42.73 GB/s |

## How the schedules run

The GPUs communicate through one NVSwitch over NVLink. Each arrow below is a unicast transfer. The sender reads local memory and writes one peer's memory.

Switch multicast would deliver a single store to a whole team and would change the instructions being compared.

ForestColl takes a graph of link capacities and builds broadcast trees. A tree gives each destination one path from the source.

Here each GPU has the same capacity to and from the switch. The default solver produced one tree per source (k = 1). We used the returned paths in our CUDA kernel.

![All four source trees for each route](results/2026-12-21/figures/trees.png)

Figure: columns identify the source GPU and rows identify Direct in blue, Ring in orange and ForestColl in green. The colored node owns the piece. Arrows are the sends generated for that source, with no aggregation.

| Route | What happens to one chunk from GPU 5 | What a relay must wait for |
|---|---|---|
| Direct | GPU 5 writes to GPUs 4, 6 and 7 | No relay |
| Ring | GPU 5 → 6 → 7 → 4 | GPU 6 waits for 5, then GPU 7 waits for 6 |
| ForestColl | GPU 5 writes to 4 and 6. GPU 6 forwards to 7 | GPU 6 waits for 5 |

All sources run concurrently, and each block works on a different chunk index. For that index it sends the three transfers assigned to its GPU, starting with the shortest distance from the source. Before moving on, it waits for the three incoming chunks for that index.

Different blocks can be at different hops at once. A single block does not overlap successive chunk indices. Each GPU sends and receives three pieces in total, or 75% of the gathered payload per direction.

## E10.1 — Changing the number of communication blocks

### Motivation

In the [earlier NCCL measurements](../../../nccl/experiments/h100-scale/allgather_reducescatter/scalability/symmetric_multicast/README.md), the fastest implementation changed with block count. Those kernels used different transfer instructions. That makes it difficult to tell how much the route itself matters.

Direct avoids waiting to forward data. Ring only writes to one neighbor, which may help when many blocks issue stores together. If their order changes at fixed chunk size in one kernel, a planner needs more information than the total number of bytes sent by each GPU.

### Setup

| Setting | Values |
|---|---|
| **Route** | Direct, Ring, ForestColl with default solver options |
| **Thread blocks per GPU** | 2, 4, 8, 16, 32 in the main run. 8, 16, 32 in confirmation |
| **AllGather payload per GPU** | 32, 128, 512 MiB. Each source contributes 8, 32, 128 MiB respectively |
| **Chunk per send** | 64 and 256 KiB in the main run. 256 KiB in confirmation |
| Machine | brev-4ieq2eav4, H100 80 GB HBM3 GPUs 4–7, all pairs NV18, CPU socket 1 |
| Other activity | GPUs 0 and 1 were busy before the run. The switch fabric is shared |
| Software | Driver 595.71.05, CUDA driver API 13.2, CuPy reported runtime 13.5, CuPy 14.3.0, Python 3.12.16, NetworkX 3.7 |
| Execution | One process, one persistent kernel per GPU per batch, 256 threads per block, 16 bytes per thread per copy step |
| Timing | Five shuffled rounds per run, 10 warm-up passes then 30 timed passes per batch, no GEMM |
| Data | One buffer per GPU, same source data for all passes in a batch, new values each batch |

### Method

1. Generate all paths and verify that each source reaches every GPU exactly once. Sort sends by hop distance, then source GPU and destination GPU.
2. Fill each GPU's local piece and invalidate the remote pieces. Launch the same kernel on all four GPUs. Assign consecutive chunks cyclically to the blocks.
3. After each send, all threads in the block meet. One thread publishes the pass number to the receiver with system-wide memory ordering. A relay waits for that number before reading the data.
4. Corresponding blocks on all GPUs meet before each pass to prevent premature overwrites. Timing starts just after the first timed meeting and includes the remaining meetings. It ends after the final incoming transfers.
5. Compare every output word after the batch. Exclude setup, kernel launch and output validation from timing.
6. For each payload, route and block count, choose the chunk size with the lower median time in rounds one and two. Evaluate that choice on rounds three through five. Compute paired differences before taking their median and range.
7. Repeat the comparison around the observed reversal in a new process with a new shuffle and a common chunk size. Keep all five confirmation rounds separate from tuning.

### Results

![Measured AllGather bandwidth after chunk tuning](results/2026-12-21/figures/rates.png)

Figure: each panel fixes the output size, x shows blocks per GPU on a doubling scale and y shows payload bytes divided by time in GB/s. Circles are Direct, squares Ring and triangles ForestColl. Marks show the median of three evaluation rounds and vertical lines show their full range.

**[Measured] Main run after tuning.** Each route cell gives chosen chunk size in KiB / median time in µs / algBW in GB/s. The last two columns show the median paired difference in µs with the minimum and maximum in brackets. The [fixed chunk results](results/2026-12-21/main/tables.md) also give five-round medians for both chunk sizes.

| MiB | Blocks | Direct | Ring | ForestColl | Ring − Direct | ForestColl − Direct |
|---|---|---|---|---|---|---|
| 32 | 2 | 64 / 832.77 / 40.29 | 256 / 1077.18 / 31.15 | 256 / 1254.81 / 26.74 | 243.98 [243.37, 245.91] | 422.04 [420.97, 423.49] |
| 32 | 4 | 256 / 448.17 / 74.87 | 256 / 545.03 / 61.56 | 256 / 632.76 / 53.03 | 96.83 [96.69, 101.13] | 184.42 [183.61, 187.75] |
| 32 | 8 | 256 / 229.80 / 146.01 | 256 / 282.12 / 118.94 | 256 / 321.13 / 104.49 | 52.32 [50.35, 52.98] | 91.32 [89.92, 92.25] |
| 32 | 16 | 64 / 168.11 / 199.60 | 256 / 145.21 / 231.08 | 256 / 182.01 / 184.35 | -23.75 [-24.42, -7.73] | 15.92 [13.75, 29.08] |
| 32 | 32 | 256 / 139.99 / 239.69 | 256 / 88.44 / 379.39 | 256 / 123.24 / 272.27 | -50.32 [-52.90, -46.72] | -14.98 [-17.86, -11.93] |
| 128 | 2 | 64 / 4161.58 / 32.25 | 256 / 4651.40 / 28.86 | 256 / 5705.46 / 23.52 | 490.70 [482.32, 490.93] | 1543.87 [1536.67, 1545.08] |
| 128 | 4 | 64 / 2147.35 / 62.50 | 256 / 2346.18 / 57.21 | 256 / 2858.32 / 46.96 | 201.20 [196.00, 203.64] | 710.97 [708.02, 745.14] |
| 128 | 8 | 256 / 1106.55 / 121.29 | 256 / 1187.44 / 113.03 | 256 / 1446.52 / 92.79 | 81.54 [80.88, 88.34] | 339.97 [337.13, 339.98] |
| 128 | 16 | 256 / 579.47 / 231.62 | 256 / 609.00 / 220.39 | 256 / 775.51 / 173.07 | 29.41 [15.82, 33.77] | 195.79 [182.47, 196.04] |
| 128 | 32 | 256 / 522.08 / 257.08 | 256 / 334.36 / 401.42 | 256 / 502.14 / 267.29 | -185.70 [-200.15, -184.18] | -19.93 [-38.96, -10.41] |
| 512 | 2 | 64 / 16636.70 / 32.27 | 256 / 18526.22 / 28.98 | 256 / 22742.63 / 23.61 | 1889.52 [1877.51, 1900.26] | 6105.93 [6087.64, 6112.07] |
| 512 | 4 | 64 / 8545.34 / 62.83 | 256 / 9363.25 / 57.34 | 256 / 11397.53 / 47.10 | 832.24 [771.48, 855.42] | 2852.85 [2810.46, 2866.52] |
| 512 | 8 | 256 / 4400.68 / 122.00 | 256 / 4720.91 / 113.72 | 256 / 5769.59 / 93.05 | 320.06 [317.16, 325.77] | 1370.02 [1341.95, 1373.10] |
| 512 | 16 | 256 / 2241.44 / 239.52 | 256 / 2412.26 / 222.56 | 256 / 3093.42 / 173.55 | 170.81 [132.52, 175.25] | 851.98 [804.56, 860.86] |
| 512 | 32 | 256 / 2307.16 / 232.70 | 256 / 1308.81 / 410.20 | 256 / 1953.90 / 274.77 | -998.16 [-1038.76, -997.11] | -351.49 [-400.49, -204.60] |

**[Measured] Fresh run at 256 KiB per send.** Route columns show median algBW in GB/s. The last column gives the median paired time difference and its full range over five rounds.

| MiB | Blocks | Direct | Ring | ForestColl | Ring − Direct (µs) |
|---|---|---|---|---|---|
| 32 | 8 | 146.19 | 119.76 | 104.24 | 50.72 [50.43, 52.16] |
| 32 | 16 | 218.83 | 233.33 | 183.03 | -11.04 [-14.06, -3.39] |
| 32 | 32 | 254.53 | 374.27 | 277.94 | -42.56 [-45.60, -38.33] |
| 128 | 8 | 121.32 | 113.09 | 93.00 | 82.07 [79.31, 89.83] |
| 128 | 16 | 231.36 | 220.08 | 172.52 | 29.73 [19.14, 31.68] |
| 128 | 32 | 262.59 | 403.76 | 265.96 | -179.09 [-206.06, -169.15] |
| 512 | 8 | 122.22 | 113.98 | 93.94 | 317.00 [311.29, 329.08] |
| 512 | 16 | 240.66 | 223.16 | 173.94 | 173.42 [130.40, 177.92] |
| 512 | 32 | 235.11 | 412.86 | 269.82 | -983.10 [-1046.34, -965.47] |

### Interpretation

- **The fastest route depends on block count.** In the fresh run, every paired difference favored Direct at eight blocks and Ring at 32. Changing a single common link speed in a throughput model cannot distinguish routes with the same total bytes per port.
- **Payload matters near the change of winner.** At 16 blocks the sign differs between 32 and 128 MiB. The sign stayed consistent across all five confirmation rounds within each payload. The exact transition remains unknown.
- **Direct avoids relay waits but sends to more peers.** At 512 MiB, Direct stopped gaining between 16 and 32 blocks while Ring continued to improve. The timers do not identify whether waiting, memory traffic or peer selection caused the difference.
- **Chunk size changes the result too.** At 32 MiB and 16 blocks, the five-round main medians favor Direct at 64 KiB and Ring at 256 KiB. More frequent signaling is one possible cost of smaller chunks.
- **The tested ForestColl trees combine forwarding and multiple destinations.** GPU 7 sends its own piece to GPUs 4 and 6 and forwards other pieces to GPU 4. At 32 blocks these trees beat Direct in the main evaluation but still trail Ring. The solver optimizes link use and does not choose this kernel's send order.

## What the result supports

**[Measured] A choice between two existing routes is useful on this executor.** At 512 MiB and 32 blocks in confirmation, switching from Direct to Ring saved a median 983.10 µs per pass. At eight blocks that same switch cost 317.00 µs. A planner for this kernel should at least consider block count and payload.

The equal-capacity graph correctly accounts for the useful bytes on each port. It gives no reason to prefer one of these routes. Before extending the optimizer, test whether a simple choice between Direct and Ring still helps when the communication runs alongside matrix multiplication.

## Limits

- This measures repeated in-place transfers with warm buffers. The timing excludes launch and includes synchronization between passes. The final check can detect missing pieces but cannot detect every transient failure within a batch.
- This executor uses one fixed order per GPU and waits after each chunk index. Ring and ForestColl may benefit differently from overlapping more transfers. The result does not measure NCCL or the original paper's runtime.
- Only two chunk sizes and one default ForestColl packing were tested. The observed benefit applies to the tested choices. No fused kernel, eight-GPU run or multi-server speedup was measured.
- The reported ranges describe the observed rounds. Both runs shared a server and took place minutes apart. They do not estimate variation across days.

## Session log

| UTC on 2026-12-21 | Activity | Outcome |
|---|---|---|
| 06:27:53–06:29:10 | Main process, GPUs 4–7, shuffle seed 20261221 | 90 configurations × 5 rounds, all passed |
| 06:29:27–06:29:38 | Confirmation process, GPUs 4–7, shuffle seed 20261222 | 27 configurations × 5 rounds, all passed |

## Files and reproduction

| File | Contents |
|---|---|
| [Driver](run.py) and [CUDA kernel](routes.cu) | Generate trees, run the schedule and check outputs |
| [Main setup](results/2026-12-21/main/setup.json) and [batches](results/2026-12-21/main/batches.jsonl) | Physical device order, paths, send order, seeds, timers and wrong words |
| [Confirmation setup](results/2026-12-21/confirm/setup.json) and [batches](results/2026-12-21/confirm/batches.jsonl) | Same fields for the fresh process |
| [Main analysis](make_figures.py) and [confirmation analysis](confirm.py) | Generate [tables](results/2026-12-21/main/tables.md), figures and [confirmation comparison](results/2026-12-21/confirm/comparison.md) |

Run the analysis in this directory with the forestcoll environment. It reads saved data without using GPUs.

```bash
python make_figures.py results/2026-12-21/main
python confirm.py results/2026-12-21/confirm
```

For a new allocation, set CUDA_VISIBLE_DEVICES to four available GPUs in PCI bus order and choose a new output directory. The driver refuses to overwrite existing records.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
: "${output_dir:?Choose a new results directory}"
python run.py "$output_dir/main"
python run.py "$output_dir/confirm" --confirm --seed 20261222
```
