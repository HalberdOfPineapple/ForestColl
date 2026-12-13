LOOP
| Workload (per layer) | AllGather | Arrangement | SMs left free | Step time, launch 1 / launch 2 (ms) | Median ÷ baseline | Predicted (ms) | Note |
|---|---|---|---|---|---|---|---|
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 0 | 12.48 / 13.41 | 0.958 | 12.10 | predicted best, measured best |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 0 | 13.76 / 13.29 | 1.000 | 13.13 | baseline |
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 8 | 15.39 / 15.10 | 1.127 | 13.55 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 8 | 16.25 / 16.24 | 1.201 | 16.13 |  |
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 16 | 14.57 / 15.26 | 1.103 | 14.34 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 16 | 15.66 / 15.70 | 1.160 | 16.02 |  |
| 1 GEMM + 256 MiB AllGather | multimem | overlap | 32 | 16.06 / 16.10 | 1.189 | 15.23 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | overlap | 32 | 17.90 / 17.02 | 1.291 | 15.23 |  |
| 1 GEMM + 256 MiB AllGather | multimem | sequential | 0 | 17.84 / 17.88 | 1.321 | 17.51 |  |
| 1 GEMM + 256 MiB AllGather | NCCL | sequential | 0 | 18.04 / 18.29 | 1.343 | 17.84 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 0 | 55.88 / 56.54 | 1.015 | 46.27 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 0 | 54.38 / 56.41 | 1.000 | 46.27 | baseline, predicted best, measured best |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 8 | 60.15 / 59.18 | 1.077 | 54.19 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 8 | 59.75 / 58.96 | 1.072 | 54.19 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 16 | 59.25 / 59.68 | 1.073 | 57.37 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 16 | 60.47 / 59.32 | 1.081 | 57.37 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | overlap | 32 | 63.08 / 63.15 | 1.139 | 60.92 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | overlap | 32 | 64.57 / 65.90 | 1.178 | 60.92 |  |
| 4 GEMMs + 64 MiB AllGather | multimem | sequential | 0 | 58.05 / 57.64 | 1.044 | 47.90 |  |
| 4 GEMMs + 64 MiB AllGather | NCCL | sequential | 0 | 56.12 / 57.04 | 1.021 | 48.25 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 0 | 214.51 / 213.62 | 0.993 | 185.08 | measured best |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 0 | 215.66 / 215.38 | 1.000 | 185.08 | baseline, predicted best |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 8 | 230.38 / 229.65 | 1.067 | 216.77 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 8 | 229.52 / 229.79 | 1.066 | 216.77 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 16 | 240.80 / 240.46 | 1.117 | 229.50 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 16 | 240.02 / 239.64 | 1.113 | 229.50 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | overlap | 32 | 256.19 / 259.08 | 1.195 | 243.69 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | overlap | 32 | 259.85 / 259.40 | 1.205 | 243.69 |  |
| 16 GEMMs + 16 MiB AllGather | multimem | sequential | 0 | 216.13 / 214.81 | 1.000 | 185.61 |  |
| 16 GEMMs + 16 MiB AllGather | NCCL | sequential | 0 | 218.60 / 217.38 | 1.011 | 185.89 |  |

COMPUTE
| Kernel (bfloat16) | 132 SMs (ms) | 124 SMs | 116 SMs | 100 SMs |
|---|---|---|---|---|
| GEMM 8192 × 8192 × 8192 | 1.446 | 1.693 (+17%) | 1.793 (+24%) | 1.904 (+32%) |
| GEMM 4096 × 4096 × 16384 | 0.708 | 0.968 (+37%) | 1.071 (+51%) | 1.021 (+44%) |
| Attention, batch 8, 16 heads, 2048 tokens, head size 64 | 0.303 | 0.302 (+-0%) | 0.337 (+11%) | 0.374 (+23%) |

COLLECTIVE
| AllGather | Size per GPU | Alone (ms) | During the GEMM loop, 0 / 8 / 16 / 32 SMs left free (ms) | GEMM time per kernel during, 0 / 8 / 16 / 32 (ms) |
|---|---|---|---|---|
| multimem | 16 MiB | 0.067 | 1.234 / 0.077 / 0.089 / 0.076 | 1.53 / 1.76 / 1.83 / 1.94 |
| multimem | 64 MiB | 0.204 | 1.639 / 0.221 / 0.213 / 0.216 | 1.69 / 1.83 / 1.86 / 1.97 |
| multimem | 256 MiB | 0.743 | 1.512 / 0.756 / 0.754 / 0.750 | 1.59 / 1.83 / 1.87 / 2.00 |
| NCCL | 16 MiB | 0.102 | 1.481 / 1.592 / 1.459 / 0.229 | 1.60 / 1.85 / 1.88 / 2.11 |
| NCCL | 64 MiB | 0.248 | 1.520 / 1.891 / 1.907 / 0.547 | 1.60 / 1.84 / 1.90 / 2.02 |
| NCCL | 256 MiB | 0.784 | 1.641 / 2.017 / 2.002 / 1.534 | 1.66 / 1.87 / 1.92 / 2.10 |
