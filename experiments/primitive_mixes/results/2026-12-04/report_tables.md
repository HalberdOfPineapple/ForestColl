PAIRS
| Roles | Rates at 32 CTAs per role (GB/s) | Rates at 64 CTAs per role (GB/s) | Busiest port (model) | Modelled wire load ÷ 420 GB/s (32 / 64 CTAs) | Raw link rate out / in, GPU 0 (GB/s, 32 CTAs) | Data link rate out / in (GB/s, 32 CTAs) |
|---|---|---|---|---|---|---|
| multicast store alone | 371.8 | 372.1 | GPU 0 in | 1.02 / 1.02 | 330 / 421 | 46 / 372 |
| load-reduce alone | 359.7 | 361.5 | GPU 0 out | 0.99 / 1.00 | 417 / 376 | 360 / 45 |
| plain stores alone | 343.3 | 358.9 | GPU 0 out | 0.93 / 0.97 | 409 / 412 | 343 / 343 |
| plain loads alone | 334.6 | 330.9 | GPU 1 out | 0.91 / 0.90 | 419 / 419 | 335 / 335 |
| multicast store + multicast store | 180.5, 180.5 | 186.5, 186.5 | GPU 0 in | 0.99 / 1.02 | 333 / 422 | 52 / 370 |
| multicast store + load-reduce | 272.8, 270.4 | 273.7, 273.7 | GPU 0 in | 0.99 / 1.00 | 414 / 422 | 305 / 307 |
| multicast store + plain stores | 305.4, 65.1 | 324.7, 46.5 | GPU 0 in | 1.01 / 1.01 | 355 / 422 | 104 / 371 |
| multicast store + plain loads | 307.3, 48.3 | 304.9, 50.9 | GPU 0 in | 0.97 / 0.97 | 341 / 418 | 87 / 356 |
| load-reduce + load-reduce | 181.7, 181.7 | 181.1, 181.1 | GPU 0 out | 1.00 / 1.00 | 421 / 379 | 363 / 45 |
| load-reduce + plain stores | 297.0, 51.8 | 298.4, 49.8 | GPU 0 out | 0.96 / 0.96 | 414 / 380 | 349 / 89 |
| load-reduce + plain loads | 310.6, 49.3 | 311.0, 48.3 | GPU 0 out | 0.99 / 0.99 | 423 / 392 | 360 / 88 |
| plain stores + plain stores | 174.5, 174.5 | 180.4, 180.4 | GPU 0 out | 0.95 / 0.98 | 417 / 418 | 349 / 349 |
| plain stores + plain loads | 163.1, 163.1 | 170.6, 170.6 | GPU 0 out | 0.89 / 0.93 | 408 / 411 | 326 / 326 |
| plain loads + plain loads | 161.5, 161.4 | 162.0, 162.0 | GPU 1 out | 0.88 / 0.88 | 417 / 416 | 323 / 323 |

PLACEMENT
| Multimem role on team {0,1,2,3} | Plain stores | Multimem rate (GB/s), alone → together | Plain-store rate (GB/s), alone → together | Ports the plain stores use, and their other traffic |
|---|---|---|---|---|
| load-reduce | from GPUs 4–7 into the team | 353 → 350 | 349 → 35 | Team ingress (holds only read requests and 1/4 of the sums); team egress is full of read replies |
| load-reduce | from the team to GPUs 4–7 | 353 → 277 | 348 → 76 | Team egress, shared with read replies |
| load-reduce | among GPUs 4–7 (control) | 353 → 352 | 345 → 345 | None of the team's ports |
| load-reduce | among the team's GPUs | 353 → 252 | 344 → 82 | Team egress (shared with read replies) and team ingress |
| multicast store | from GPUs 4–7 into the team | 372 → 290 | 349 → 85 | Team ingress, shared with multicast writes |
| multicast store | from the team to GPUs 4–7 | 372 → 335 | 348 → 89 | Team egress (holds only 1/4 of the stores and write responses); team ingress is full of multicast writes |
| multicast store | among GPUs 4–7 (control) | 372 → 372 | 345 → 345 | None of the team's ports |
| multicast store | among the team's GPUs | 372 → 282 | 344 → 89 | Team ingress (shared with multicast writes) and team egress |
