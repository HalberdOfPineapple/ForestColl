| Signal method | 2 senders (ms) | 8 senders (ms) | 8 minus 2 (ms) |
|---|---|---|---|
| Every worker | 1.8386 | 2.2396 | 0.4310 [0.3325, 0.6301] |
| Count then signal all workers | 1.7924 | 2.1745 | 0.3651 [0.2446, 0.5589] |
| Count then signal once | 1.8044 | 2.3456 | 0.5465 [0.3421, 0.6642] |

| Combined minus comparison | 2 senders (ms) | 8 senders (ms) |
|---|---|---|
| counted | 0.0449 [-0.1462, 0.4217] | 0.1929 [0.0483, 0.3098] |
| live | -0.0155 [-0.1122, 0.2852] | 0.0928 [-0.0399, 0.2907] |
