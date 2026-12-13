SHARED
| Role | Team {0,1,2,3} alone | Team {0,4,5,6} alone | Both in one process | Sum ÷ solo | Both as two processes | Sum ÷ solo |
|---|---|---|---|---|---|---|
| Multicast store | 372.1 | 372.1 | 179.2, 179.2 | 0.963 | 177.3, 175.1 | 0.947 |
| Load-reduce | 352.7 | 352.5 | 159.0, 167.9 | 0.927 | 155.8, 155.8 | 0.883 |

PAIRS
| First role | Second role | First: alone → together (GB/s) | Second: alone → together (GB/s) | Busiest port (model) | Modelled wire load ÷ 420 GB/s | Raw link rate out / in on that GPU (GB/s) |
|---|---|---|---|---|---|---|
| multicast store, TP teams of 4 | plain stores between DP pairs | 372 → 267 | 342 → 67 | GPU 0 in | 0.91 | 348 / 395 |
| load-reduce, TP teams of 4 | plain stores between DP pairs | 354 → 222 | 342 → 62 | GPU 0 out | 0.78 | 355 / 340 |
| fused two-shot AllReduce, TP teams of 4 (8 CTAs) | plain stores between DP pairs | 251 → 97 | 342 → 194 | GPU 4 in | 0.91 | 402 / 407 |
| fused two-shot AllReduce, TP teams of 4 (8 CTAs) | fused two-shot AllReduce, DP teams of 2 (8 CTAs) | 251 → 143 | 214 → 75 | GPU 2 in | 0.92 | 406 / 412 |
| multicast store, TP teams of 4 | load-reduce, DP teams of 2 | 372 → 247 | 337 → 124 | GPU 2 in | 0.92 | 369 / 408 |
| multicast store, TP teams of 4 | multicast store, DP teams of 2 | 372 → 205 | 371 → 124 | GPU 6 in | 0.90 | 340 / 399 |
| load-reduce, TP teams of 4 | multicast store, DP teams of 2 | 354 → 203 | 371 → 135 | GPU 2 out | 0.79 | 367 / 369 |
| multicast store, TP teams of 4 | load-reduce, B teams of 4 | 372 → 200 | 352 → 199 | GPU 2 in | 0.80 | 370 / 390 |
| ring step in TP teams (plain stores, 3/4 GiB) | ring step in B teams (plain stores, 3/4 GiB) | 343 → 175 | 342 → 175 | GPU 0 out | 0.95 | 419 / 421 |
| multicast store, TP teams of 4 | multicast store, B teams of 4 | 372 → 158 | 372 → 158 | GPU 4 in | 0.86 | 313 / 391 |
| load-reduce, TP teams of 4 | load-reduce, B teams of 4 | 354 → 166 | 352 → 166 | GPU 4 out | 0.92 | 406 / 381 |

NCCL
| Size per GPU | Collectives | TP alone (ms; GB/s) | DP alone (ms; GB/s) | Both at the same time (ms) | Together ÷ (TP + DP alone) | Together ÷ slower one alone |
|---|---|---|---|---|---|---|
| 16 MiB | TP AllReduce, DP AllReduce | 0.388; 43 | 0.133; 126 | 0.170 | 0.33 | 0.44 |
| 16 MiB | TP AllGather, DP ReduceScatter | 0.184; 91 | 0.074; 227 | 0.107 | 0.42 | 0.58 |
| 256 MiB | TP AllReduce, DP AllReduce | 1.185; 227 | 0.898; 299 | 2.113 | 1.01 | 1.78 |
| 256 MiB | TP AllGather, DP ReduceScatter | 0.664; 404 | 0.572; 469 | 1.143 | 0.92 | 1.72 |
| 1024 MiB | TP AllReduce, DP AllReduce | 4.540; 237 | 3.289; 327 | 8.215 | 1.05 | 1.81 |
| 1024 MiB | TP AllGather, DP ReduceScatter | 2.479; 433 | 2.016; 533 | 4.287 | 0.95 | 1.73 |

JOINT
| Costs | Concurrent collectives (TP groups of 4, DP groups of 2) | Sizes | Each group's best-alone choice | Joint plan's shares | Independent ÷ joint |
|---|---|---|---|---|---|
| ideal | TP allreduce + DP allreduce | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allreduce2 unicast 1.00 | 1.000 |
| ideal | TP allgather + DP reducescatter | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, reducescatter2 unicast 1.00 | 1.000 |
| ideal | TP reducescatter + DP allgather | 1 : 1 | unicast, unicast | reducescatter4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| ideal | TP allgather + DP allgather | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| ideal | TP allreduce + DP allgather | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allgather2 unicast 1.00 | 1.000 |
| ideal | TP allgather + TP reducescatter (one group, FSDP) | 1 : 1 | unicast, unicast | allgather4 multimem 1.00, reducescatter4 multimem 1.00 | 1.200 |
| ideal | TP allgather + DP allreduce | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allreduce2 unicast 1.00 | 1.000 |
| measured | TP allreduce + DP allreduce | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allreduce2 unicast 1.00 | 1.000 |
| measured | TP allgather + DP reducescatter | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, reducescatter2 unicast 1.00 | 1.000 |
| measured | TP reducescatter + DP allgather | 1 : 1 | unicast, unicast | reducescatter4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| measured | TP allgather + DP allgather | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allgather2 unicast 1.00 | 1.000 |
| measured | TP allreduce + DP allgather | 1 : 1 | multimem, unicast | allreduce4 multimem 1.00, allgather2 unicast 1.00 | 1.000 |
| measured | TP allgather + TP reducescatter (one group, FSDP) | 1 : 1 | unicast, unicast | allgather4 multimem 0.87, allgather4 unicast 0.13, reducescatter4 multimem 1.00 | 1.045 |
| measured | TP allgather + DP allreduce | 1 : 1 | unicast, unicast | allgather4 unicast 1.00, allreduce2 unicast 1.00 | 1.000 |
