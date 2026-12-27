| Mode | 2 blocks | 6 blocks | 8 blocks | 8 minus 2 (ms) |
|---|---|---|---|---|
| Live input | 1.8693 | 2.0824 | 2.2129 | 0.3470 [0.2891, 0.4738] |
| Separate, wait | 1.8367 | 1.8959 | 2.2196 | 0.3732 [0.2898, 0.6333] |
| Separate, no wait | 1.8235 | 1.8334 | 1.8473 | 0.0102 [-0.1231, 0.1267] |
| One worker | 1.9232 | 1.8782 | 2.0416 | 0.1227 [0.0339, 0.1373] |
| Pause polling | 1.8638 | 1.9033 | 2.2227 | 0.3673 [0.2960, 0.4663] |

| Mode | 2 blocks | 6 blocks | 8 blocks |
|---|---|---|---|
| Live input | 242.3 | 242.8 | 560.4 |
| Separate, wait | 165.3 | 258.9 | 557.7 |
| One worker | 411.6 | 161.8 | 426.2 |
| Pause polling | 172.7 | 437.8 | 577.2 |

| Comparison | Median [min, max] (ms) | Positive rounds |
|---|---|---|
| Original time | 1.8287 [1.7318, 1.8627] | 10 |
| Extra sender penalty with waits | 0.4257 [0.1631, 0.6574] | 10 |
| Six workers, six blocks minus two | 0.0270 [-0.0922, 0.3423] | 6 |
| One worker minus three, eight blocks | -0.1746 [-0.2504, -0.1313] | 0 |
| Pause minus live, eight blocks | 0.0078 [-0.0792, 0.0597] | 6 |
| Live input 2 minus original | 0.0517 [-0.1189, 0.1145] | 9 |
| Live input 6 minus original | 0.2688 [0.0401, 0.7075] | 10 |
| Live input 8 minus original | 0.3871 [0.3549, 0.4931] | 10 |
| Pause polling 2 minus original | 0.0475 [-0.1138, 0.1175] | 8 |
| Pause polling 6 minus original | 0.1090 [-0.0103, 0.4082] | 9 |
| Pause polling 8 minus original | 0.4133 [0.3525, 0.4491] | 10 |
| One worker 2 minus original | 0.0992 [0.0740, 0.2827] | 10 |
| One worker 6 minus original | 0.0579 [-0.0431, 0.3697] | 9 |
| One worker 8 minus original | 0.2158 [0.1699, 0.3370] | 10 |
