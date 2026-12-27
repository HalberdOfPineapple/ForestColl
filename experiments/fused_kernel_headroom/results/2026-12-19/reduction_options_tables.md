Fused kernel (Flux) per variant, times in ms:

| Rows M | Slice width | Payload (MiB) | Variant | Sequential | Lower bound | Fused (min–max of 3 launches) | Fused ÷ sequential | Fused: saved of sequential (%) | Fused: above bound (%) | Fused − GEMM alone, Flux | Payload ÷ (fused − GEMM alone, Flux) (GB/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 32 | bfloat16, separate adding step | 0.193 | 0.138 | 0.360 (0.359–0.364) | 1.87 | -86.7 | 61.7 | 0.288 | 117 |
| 2048 | 1024 | 32 | float16, separate adding step | 0.199 | 0.138 | 0.363 (0.362–0.374) | 1.82 | -81.9 | 61.9 | 0.290 | 116 |
| 2048 | 1024 | 32 | float16, adding inside the kernel | 0.271 | 0.174 | 0.394 (0.382–0.399) | 1.46 | -45.6 | 55.7 | 0.313 | 107 |
| 2048 | 2048 | 32 | bfloat16, separate adding step | 0.240 | 0.140 | 0.393 (0.392–0.394) | 1.64 | -63.9 | 64.4 | 0.276 | 122 |
| 2048 | 2048 | 32 | float16, separate adding step | 0.245 | 0.141 | 0.392 (0.389–0.405) | 1.60 | -60.4 | 64.0 | 0.268 | 125 |
| 2048 | 2048 | 32 | float16, adding inside the kernel | 0.244 | 0.141 | 0.410 (0.410–0.410) | 1.68 | -68.3 | 65.6 | 0.290 | 116 |
| 2048 | 4096 | 32 | bfloat16, separate adding step | 0.323 | 0.205 | 0.451 (0.450–0.452) | 1.40 | -39.7 | 54.6 | 0.246 | 136 |
| 2048 | 4096 | 32 | float16, separate adding step | 0.327 | 0.209 | 0.458 (0.453–0.459) | 1.40 | -39.9 | 54.5 | 0.250 | 134 |
| 2048 | 4096 | 32 | float16, adding inside the kernel | 0.332 | 0.207 | 0.473 (0.473–0.488) | 1.43 | -42.6 | 56.2 | 0.266 | 126 |
| 8192 | 1024 | 128 | bfloat16, separate adding step | 0.593 | 0.390 | 1.292 (1.278–1.300) | 2.18 | -117.7 | 69.8 | 1.061 | 126 |
| 8192 | 1024 | 128 | float16, separate adding step | 0.595 | 0.385 | 1.291 (1.275–1.291) | 2.17 | -116.7 | 70.2 | 1.063 | 126 |
| 8192 | 1024 | 128 | float16, adding inside the kernel | 0.606 | 0.386 | 1.197 (1.190–1.217) | 1.97 | -97.4 | 67.7 | 0.968 | 139 |
| 8192 | 2048 | 128 | bfloat16, separate adding step | 0.772 | 0.390 | 1.419 (1.413–1.425) | 1.84 | -83.7 | 72.5 | 1.028 | 131 |
| 8192 | 2048 | 128 | float16, separate adding step | 0.819 | 0.410 | 1.419 (1.397–1.441) | 1.73 | -73.3 | 71.1 | 1.009 | 133 |
| 8192 | 2048 | 128 | float16, adding inside the kernel | 0.780 | 0.406 | 1.319 (1.315–1.322) | 1.69 | -69.1 | 69.2 | 0.913 | 147 |
| 8192 | 4096 | 128 | bfloat16, separate adding step | 1.152 | 0.749 | 1.672 (1.665–1.676) | 1.45 | -45.1 | 55.2 | 0.923 | 145 |
| 8192 | 4096 | 128 | float16, separate adding step | 1.167 | 0.788 | 1.703 (1.699–1.707) | 1.46 | -46.0 | 53.7 | 0.908 | 148 |
| 8192 | 4096 | 128 | float16, adding inside the kernel | 1.187 | 0.788 | 1.569 (1.567–1.573) | 1.32 | -32.2 | 49.8 | 0.746 | 180 |
| 32768 | 1024 | 512 | bfloat16, separate adding step | 2.158 | 1.374 | 4.868 (4.866–4.871) | 2.26 | -125.6 | 71.8 | 4.019 | 134 |
| 32768 | 1024 | 512 | float16, separate adding step | 2.191 | 1.375 | 4.881 (4.871–4.884) | 2.23 | -122.8 | 71.8 | 3.991 | 135 |
| 32768 | 1024 | 512 | float16, adding inside the kernel | 2.199 | 1.380 | 4.531 (4.500–4.559) | 2.06 | -106.1 | 69.5 | 3.672 | 146 |
| 32768 | 2048 | 512 | bfloat16, separate adding step | 2.861 | 1.548 | 5.358 (5.351–5.359) | 1.87 | -87.3 | 71.1 | 3.776 | 142 |
| 32768 | 2048 | 512 | float16, separate adding step | 2.913 | 1.681 | 5.388 (5.383–5.389) | 1.85 | -84.9 | 68.8 | 3.634 | 148 |
| 32768 | 2048 | 512 | float16, adding inside the kernel | 2.919 | 1.650 | 4.934 (4.917–4.935) | 1.69 | -69.0 | 66.6 | 3.200 | 168 |
| 32768 | 4096 | 512 | bfloat16, separate adding step | 4.291 | 3.262 | 6.419 (6.415–6.435) | 1.50 | -49.6 | 49.2 | 3.088 | 174 |
| 32768 | 4096 | 512 | float16, separate adding step | 4.467 | 3.348 | 6.585 (6.576–6.596) | 1.47 | -47.4 | 49.2 | 3.166 | 170 |
| 32768 | 4096 | 512 | float16, adding inside the kernel | 4.467 | 3.381 | 6.164 (6.154–6.172) | 1.38 | -38.0 | 45.1 | 2.687 | 200 |

Parts alone per variant, times in ms:

| Rows M | Slice width | Variant | Collective alone | GEMM alone, PyTorch | GEMM alone, Flux | Split into pieces (PyTorch) |
|---|---|---|---|---|---|---|
| 2048 | 1024 | bfloat16, separate adding step | 0.138 | 0.078 | 0.072 | 0.593 |
| 2048 | 1024 | float16, separate adding step | 0.138 | 0.081 | 0.073 | 0.597 |
| 2048 | 1024 | float16, adding inside the kernel | 0.174 | 0.109 | 0.081 | not run |
| 2048 | 2048 | bfloat16, separate adding step | 0.140 | 0.124 | 0.118 | 0.586 |
| 2048 | 2048 | float16, separate adding step | 0.141 | 0.128 | 0.124 | 0.651 |
| 2048 | 2048 | float16, adding inside the kernel | 0.141 | 0.123 | 0.120 | not run |
| 2048 | 4096 | bfloat16, separate adding step | 0.140 | 0.209 | 0.205 | 0.697 |
| 2048 | 4096 | float16, separate adding step | 0.138 | 0.212 | 0.209 | 0.684 |
| 2048 | 4096 | float16, adding inside the kernel | 0.138 | 0.213 | 0.207 | not run |
| 8192 | 1024 | bfloat16, separate adding step | 0.390 | 0.230 | 0.230 | 0.927 |
| 8192 | 1024 | float16, separate adding step | 0.385 | 0.228 | 0.227 | 0.928 |
| 8192 | 1024 | float16, adding inside the kernel | 0.386 | 0.233 | 0.229 | not run |
| 8192 | 2048 | bfloat16, separate adding step | 0.389 | 0.406 | 0.390 | 1.077 |
| 8192 | 2048 | float16, separate adding step | 0.408 | 0.444 | 0.410 | 1.120 |
| 8192 | 2048 | float16, adding inside the kernel | 0.383 | 0.413 | 0.406 | not run |
| 8192 | 4096 | bfloat16, separate adding step | 0.385 | 0.762 | 0.749 | 1.496 |
| 8192 | 4096 | float16, separate adding step | 0.385 | 0.788 | 0.795 | 1.482 |
| 8192 | 4096 | float16, adding inside the kernel | 0.384 | 0.788 | 0.823 | not run |
| 32768 | 1024 | bfloat16, separate adding step | 1.374 | 0.804 | 0.849 | 2.733 |
| 32768 | 1024 | float16, separate adding step | 1.375 | 0.832 | 0.890 | 2.739 |
| 32768 | 1024 | float16, adding inside the kernel | 1.380 | 0.837 | 0.859 | not run |
| 32768 | 2048 | bfloat16, separate adding step | 1.381 | 1.548 | 1.582 | 3.411 |
| 32768 | 2048 | float16, separate adding step | 1.375 | 1.681 | 1.754 | 3.458 |
| 32768 | 2048 | float16, adding inside the kernel | 1.376 | 1.650 | 1.734 | not run |
| 32768 | 4096 | bfloat16, separate adding step | 1.373 | 3.262 | 3.331 | 4.791 |
| 32768 | 4096 | float16, separate adding step | 1.377 | 3.348 | 3.419 | 4.916 |
| 32768 | 4096 | float16, adding inside the kernel | 1.374 | 3.381 | 3.477 | not run |

Range over the 9 shapes per variant:

| Variant | Fused ÷ sequential | Fused: above bound (%) | Payload ÷ (fused − GEMM alone, Flux) (GB/s) | Shapes where fused is faster than sequential |
|---|---|---|---|---|
| bfloat16, separate adding step | 1.40–2.26 | 49.2–72.5 | 117–174 | 0 of 9 |
| float16, separate adding step | 1.40–2.23 | 49.2–71.8 | 116–170 | 0 of 9 |
| float16, adding inside the kernel | 1.32–2.06 | 45.1–69.5 | 107–200 | 0 of 9 |

Result checks (fused arm against the sequential result):

| Variant | Launches checked | Within 2% of the largest value |
|---|---|---|
| bfloat16, separate adding step | 27 | 27 |
| float16, separate adding step | 27 | 27 |
| float16, adding inside the kernel | 27 | 27 |
