LOOP
| Workload per layer | AllGather | Arrangement | SMs left free | Step time per launch (ms) | Median (ms) | ÷ default | Predicted (ms) | Note |
|---|---|---|---|---|---|---|---|---|
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | NCCL | overlap | 0 | 54.7 / 55.5 / 54.3 | 54.7 | 1.00 | 47.1 | default |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | NCCL | overlap | 2 | 51.9 / 52.4 / 51.7 | 51.9 | 0.95 | 52.2 | measured best |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | NCCL | overlap | 4 | 68.1 / 70.0 / 64.9 | 68.1 | 1.25 | 56.5 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | NCCL | overlap | 8 | 60.9 / 61.5 / 60.7 | 60.9 | 1.11 | 55.7 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | NCCL | overlap | 16 | 62.6 / 62.4 / 61.5 | 62.4 | 1.14 | 57.5 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | multimem | overlap | 0 | 56.3 / 57.0 / 56.9 | 56.9 | 1.04 | 46.6 | predicted best |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | multimem | overlap | 2 | 53.9 / 53.9 / 54.0 | 53.9 | 0.99 | 52.2 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | multimem | overlap | 4 | 57.4 / 56.4 / 55.8 | 56.4 | 1.03 | 56.5 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | multimem | overlap | 8 | 58.6 / 58.8 / 58.7 | 58.7 | 1.07 | 55.7 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | multimem | overlap | 16 | 59.3 / 59.5 / 59.0 | 59.3 | 1.08 | 57.5 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | NCCL | sequential | 0 | 57.2 / 56.9 / 56.2 | 56.9 | 1.04 | 50.3 |  |
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | multimem | sequential | 0 | 56.4 / 56.4 / 56.0 | 56.4 | 1.03 | 49.4 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | NCCL | overlap | 0 | 65.2 / 63.9 / 64.7 | 64.7 | 1.00 | 58.2 | default |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | NCCL | overlap | 2 | 65.1 / 65.9 / 62.5 | 65.1 | 1.01 | 63.3 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | NCCL | overlap | 4 | 70.5 / 70.7 / 70.6 | 70.6 | 1.09 | 67.6 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | NCCL | overlap | 8 | 68.8 / 69.3 / 68.0 | 68.8 | 1.06 | 66.3 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | NCCL | overlap | 16 | 73.3 / 72.8 / 73.2 | 73.2 | 1.13 | 67.6 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | multimem | overlap | 0 | 59.3 / 59.4 / 59.3 | 59.3 | 0.92 | 54.5 | predicted best |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | multimem | overlap | 2 | 59.8 / 60.0 / 59.3 | 59.8 | 0.93 | 60.0 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | multimem | overlap | 4 | 57.9 / 57.9 / 58.5 | 57.9 | 0.90 | 56.5 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | multimem | overlap | 8 | 57.8 / 57.4 / 57.0 | 57.4 | 0.89 | 55.7 | measured best |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | multimem | overlap | 16 | 60.5 / 61.3 / 60.6 | 60.6 | 0.94 | 57.5 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | NCCL | sequential | 0 | 66.2 / 65.1 / 63.6 | 65.1 | 1.01 | 61.4 |  |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | multimem | sequential | 0 | 60.0 / 59.7 / 60.3 | 60.0 | 0.93 | 57.5 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | NCCL | overlap | 0 | 64.1 / 63.2 / 63.9 | 63.9 | 1.00 | 56.2 | default |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | NCCL | overlap | 2 | 63.0 / 63.3 / 62.1 | 63.0 | 0.99 | 61.8 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | NCCL | overlap | 4 | 67.0 / 66.7 / 66.8 | 66.7 | 1.04 | 66.1 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | NCCL | overlap | 8 | 66.3 / 66.7 / 66.5 | 66.5 | 1.04 | 65.3 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | NCCL | overlap | 16 | 68.1 / 67.5 / 66.9 | 67.5 | 1.06 | 67.0 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | multimem | overlap | 0 | 61.0 / 60.9 / 60.7 | 60.9 | 0.95 | 55.3 | predicted best |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | multimem | overlap | 2 | 60.8 / 60.2 / 60.5 | 60.5 | 0.95 | 60.0 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | multimem | overlap | 4 | 58.3 / 58.6 / 58.6 | 58.6 | 0.92 | 56.5 | measured best |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | multimem | overlap | 8 | 58.6 / 59.0 / 57.8 | 58.6 | 0.92 | 55.7 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | multimem | overlap | 16 | 60.3 / 60.3 / 60.1 | 60.3 | 0.94 | 57.5 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | NCCL | sequential | 0 | 66.7 / 66.8 / 66.5 | 66.7 | 1.04 | 63.7 |  |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | multimem | sequential | 0 | 64.1 / 64.4 / 64.1 | 64.1 | 1.00 | 60.5 |  |
| 32 × attention + 32 × 16 MiB AllGather | NCCL | overlap | 0 | 44.3 / 46.5 / 45.6 | 45.6 | 1.00 | 50.1 | default |
| 32 × attention + 32 × 16 MiB AllGather | NCCL | overlap | 2 | 47.2 / 47.3 / 46.9 | 47.2 | 1.03 | 50.5 |  |
| 32 × attention + 32 × 16 MiB AllGather | NCCL | overlap | 4 | 48.6 / 48.4 / 48.6 | 48.6 | 1.07 | 50.6 |  |
| 32 × attention + 32 × 16 MiB AllGather | NCCL | overlap | 8 | 51.3 / 50.1 / 48.4 | 50.2 | 1.10 | 51.5 |  |
| 32 × attention + 32 × 16 MiB AllGather | NCCL | overlap | 16 | 48.5 / 47.6 / 48.4 | 48.4 | 1.06 | 54.3 |  |
| 32 × attention + 32 × 16 MiB AllGather | multimem | overlap | 0 | 45.3 / 45.3 / 45.2 | 45.3 | 0.99 | 47.5 |  |
| 32 × attention + 32 × 16 MiB AllGather | multimem | overlap | 2 | 48.2 / 48.8 / 47.6 | 48.2 | 1.06 | 47.6 |  |
| 32 × attention + 32 × 16 MiB AllGather | multimem | overlap | 4 | 43.0 / 43.2 / 42.9 | 43.0 | 0.94 | 47.2 | predicted best |
| 32 × attention + 32 × 16 MiB AllGather | multimem | overlap | 8 | 42.8 / 42.3 / 42.7 | 42.7 | 0.94 | 47.4 | measured best |
| 32 × attention + 32 × 16 MiB AllGather | multimem | overlap | 16 | 46.7 / 47.8 / 46.9 | 46.9 | 1.03 | 50.2 |  |
| 32 × attention + 32 × 16 MiB AllGather | NCCL | sequential | 0 | 59.2 / 54.6 / 54.8 | 54.8 | 1.20 | 54.8 |  |
| 32 × attention + 32 × 16 MiB AllGather | multimem | sequential | 0 | 48.0 / 48.3 / 48.1 | 48.1 | 1.06 | 50.9 |  |
| 32 × attention + 64 × 64 MiB AllGather | NCCL | overlap | 0 | 85.9 / 91.0 / 88.7 | 88.7 | 1.00 | 98.5 | default |
| 32 × attention + 64 × 64 MiB AllGather | NCCL | overlap | 2 | 87.9 / 91.8 / 88.5 | 88.5 | 1.00 | 98.3 |  |
| 32 × attention + 64 × 64 MiB AllGather | NCCL | overlap | 4 | 87.1 / 92.0 / 90.9 | 90.9 | 1.03 | 98.9 |  |
| 32 × attention + 64 × 64 MiB AllGather | NCCL | overlap | 8 | 89.7 / 90.5 / 93.5 | 90.5 | 1.02 | 100.8 |  |
| 32 × attention + 64 × 64 MiB AllGather | NCCL | overlap | 16 | 91.5 / 91.1 / 91.7 | 91.5 | 1.03 | 103.6 |  |
| 32 × attention + 64 × 64 MiB AllGather | multimem | overlap | 0 | 74.6 / 75.6 / 74.8 | 74.8 | 0.84 | 87.5 |  |
| 32 × attention + 64 × 64 MiB AllGather | multimem | overlap | 2 | 75.3 / 76.0 / 75.3 | 75.3 | 0.85 | 85.7 |  |
| 32 × attention + 64 × 64 MiB AllGather | multimem | overlap | 4 | 54.1 / 55.1 / 54.5 | 54.5 | 0.61 | 83.7 | predicted best |
| 32 × attention + 64 × 64 MiB AllGather | multimem | overlap | 8 | 54.1 / 58.1 / 54.2 | 54.2 | 0.61 | 84.6 | measured best |
| 32 × attention + 64 × 64 MiB AllGather | multimem | overlap | 16 | 54.0 / 54.8 / 54.4 | 54.4 | 0.61 | 88.3 |  |
| 32 × attention + 64 × 64 MiB AllGather | NCCL | sequential | 0 | 105.5 / 106.2 / 106.2 | 106.2 | 1.20 | 108.1 |  |
| 32 × attention + 64 × 64 MiB AllGather | multimem | sequential | 0 | 89.4 / 89.7 / 89.2 | 89.4 | 1.01 | 95.3 |  |
| 32 × attention + 16 × 256 MiB AllGather | NCCL | overlap | 0 | 61.8 / 62.1 / 62.0 | 62.0 | 1.00 | 74.7 | default |
| 32 × attention + 16 × 256 MiB AllGather | NCCL | overlap | 2 | 62.7 / 62.6 / 62.3 | 62.6 | 1.01 | 72.3 |  |
| 32 × attention + 16 × 256 MiB AllGather | NCCL | overlap | 4 | 65.6 / 65.2 / 65.2 | 65.2 | 1.05 | 72.9 |  |
| 32 × attention + 16 × 256 MiB AllGather | NCCL | overlap | 8 | 63.9 / 64.3 / 64.2 | 64.2 | 1.03 | 73.8 |  |
| 32 × attention + 16 × 256 MiB AllGather | NCCL | overlap | 16 | 65.8 / 66.1 / 65.8 | 65.9 | 1.06 | 76.6 |  |
| 32 × attention + 16 × 256 MiB AllGather | multimem | overlap | 0 | 60.8 / 60.8 / 60.6 | 60.8 | 0.98 | 72.9 |  |
| 32 × attention + 16 × 256 MiB AllGather | multimem | overlap | 2 | 60.9 / 60.9 / 60.8 | 60.8 | 0.98 | 70.7 |  |
| 32 × attention + 16 × 256 MiB AllGather | multimem | overlap | 4 | 50.4 / 50.3 / 50.5 | 50.4 | 0.81 | 65.3 | predicted best |
| 32 × attention + 16 × 256 MiB AllGather | multimem | overlap | 8 | 50.2 / 50.5 / 50.3 | 50.3 | 0.81 | 69.2 | measured best |
| 32 × attention + 16 × 256 MiB AllGather | multimem | overlap | 16 | 51.6 / 51.5 / 51.9 | 51.7 | 0.83 | 69.0 |  |
| 32 × attention + 16 × 256 MiB AllGather | NCCL | sequential | 0 | 86.7 / 87.5 / 87.2 | 87.2 | 1.41 | 90.5 |  |
| 32 × attention + 16 × 256 MiB AllGather | multimem | sequential | 0 | 86.2 / 85.9 / 85.7 | 85.9 | 1.38 | 87.9 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | NCCL | overlap | 0 | 116.2 / 117.4 / 117.0 | 117.0 | 1.00 | 120.1 | default |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | NCCL | overlap | 2 | 116.7 / 118.0 / 116.6 | 116.6 | 1.00 | 119.6 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | NCCL | overlap | 4 | 129.9 / 126.6 / 132.4 | 129.9 | 1.11 | 120.7 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | NCCL | overlap | 8 | 127.1 / 127.5 / 127.6 | 127.5 | 1.09 | 121.0 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | NCCL | overlap | 16 | 132.9 / 131.3 / 131.8 | 131.8 | 1.13 | 124.8 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | multimem | overlap | 0 | 116.6 / 116.0 / 115.4 | 116.0 | 0.99 | 116.2 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | multimem | overlap | 2 | 117.1 / 116.6 / 116.6 | 116.6 | 1.00 | 115.7 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | multimem | overlap | 4 | 108.0 / 108.0 / 107.7 | 108.0 | 0.92 | 105.8 | predicted best |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | multimem | overlap | 8 | 107.4 / 108.1 / 107.8 | 107.8 | 0.92 | 106.1 | measured best |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | multimem | overlap | 16 | 113.6 / 112.1 / 112.2 | 112.1 | 0.96 | 109.9 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | NCCL | sequential | 0 | 118.7 / 118.7 / 118.9 | 118.7 | 1.01 | 121.2 |  |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | multimem | sequential | 0 | 115.2 / 116.0 / 115.5 | 115.5 | 0.99 | 118.0 |  |

BEST
| Workload per layer | Default (ms) | Best with nothing reserved | Best overall | Best overall ÷ default | Best overall ÷ best with nothing reserved | Predicted best | Its measured time ÷ measured best |
|---|---|---|---|---|---|---|---|
| 8 × GEMM 8192³ + 8 × 16 MiB AllGather | 54.7 | NCCL, overlap, 0 free (54.7 ms) | NCCL, overlap, 2 free (51.9 ms) | 0.95 | 0.95 | multimem, overlap, 0 free (56.9 ms) | 1.10 |
| 8 × GEMM 8192³ + 32 × 16 MiB AllGather | 64.7 | multimem, overlap, 0 free (59.3 ms) | multimem, overlap, 8 free (57.4 ms) | 0.89 | 0.97 | multimem, overlap, 0 free (59.3 ms) | 1.03 |
| 8 × GEMM 8192³ + 16 × 64 MiB AllGather | 63.9 | multimem, overlap, 0 free (60.9 ms) | multimem, overlap, 4 free (58.6 ms) | 0.92 | 0.96 | multimem, overlap, 0 free (60.9 ms) | 1.04 |
| 32 × attention + 32 × 16 MiB AllGather | 45.6 | multimem, overlap, 0 free (45.3 ms) | multimem, overlap, 8 free (42.7 ms) | 0.94 | 0.94 | multimem, overlap, 4 free (43.0 ms) | 1.01 |
| 32 × attention + 64 × 64 MiB AllGather | 88.7 | multimem, overlap, 0 free (74.8 ms) | multimem, overlap, 8 free (54.2 ms) | 0.61 | 0.72 | multimem, overlap, 4 free (54.5 ms) | 1.01 |
| 32 × attention + 16 × 256 MiB AllGather | 62.0 | multimem, overlap, 0 free (60.8 ms) | multimem, overlap, 8 free (50.3 ms) | 0.81 | 0.83 | multimem, overlap, 4 free (50.4 ms) | 1.00 |
| 2 × GEMM 16384³ + 16 × 64 MiB AllGather | 117.0 | multimem, sequential, 0 free (115.5 ms) | multimem, overlap, 8 free (107.8 ms) | 0.92 | 0.93 | multimem, overlap, 4 free (108.0 ms) | 1.00 |

COMPUTE
| Kernel (bfloat16) | 132 SMs (ms) | 130 SMs | 128 SMs | 124 SMs | 116 SMs |
|---|---|---|---|---|---|
| GEMM 8192³ | 1.458 | 1.632 (+12%) | 1.765 (+21%) | 1.741 (+19%) | 1.796 (+23%) |
| attention | 0.312 | 0.319 (+2%) | 0.323 (+4%) | 0.330 (+6%) | 0.352 (+13%) |
| GEMM 16384³ | 13.017 | 12.948 (-1%) | 13.220 (+2%) | 13.266 (+2%) | 13.742 (+6%) |

DURING
| AllGather | Size | Alone (ms) | During square GEMM, 0 / 2 / 4 / 8 / 16 SMs free (ms) | During attention | During long GEMM |
|---|---|---|---|---|---|
| multimem | 16 MiB | 0.085 | 1.26 / 1.34 / 0.10 / 0.10 / 0.10 | 0.97 / 0.83 / 0.66 / 0.59 / 0.65 | 11.24 / 11.42 / 0.09 / 0.09 / 0.10 |
| multimem | 64 MiB | 0.216 | 1.68 / 1.67 / 0.24 / 0.27 / 0.24 | 1.01 / 0.84 / 0.67 / 0.69 / 0.79 | 12.01 / 11.68 / 0.22 / 0.22 / 0.22 |
| multimem | 256 MiB | 0.748 | 1.53 / 1.84 / 0.78 / 0.78 / 0.77 | 1.70 / 1.61 / 1.29 / 1.36 / 1.37 | 13.43 / 13.33 / 0.76 / 0.76 / 0.76 |
| NCCL | 16 MiB | 0.115 | 1.53 / 1.61 / 1.61 / 1.52 / 1.42 | 0.95 / 0.88 / 0.84 / 0.83 / 0.89 | 12.13 / 12.04 / 11.84 / 12.08 / 12.38 |
| NCCL | 64 MiB | 0.266 | 1.61 / 1.66 / 1.83 / 1.84 / 1.90 | 1.02 / 1.01 / 0.98 / 1.07 / 1.19 | 13.34 / 13.36 / 12.36 / 12.62 / 13.12 |
| NCCL | 256 MiB | 0.789 | 1.70 / 1.84 / 2.00 / 1.91 / 2.04 | 1.76 / 1.53 / 1.65 / 1.60 / 1.77 | 13.53 / 13.58 / 13.77 / 13.95 / 14.49 |

profile cells where the compute queue ended before the 20 calls on some rank: 0 of 90: []
