# Plan 12 — Why can extra senders slow AllGather with fixed compute work?

2026-12-21 UTC before the GPU run. [Shared metrics](../00_common_setup.md) · [Earlier measurements](../eight_gpu_allgather/README.md)

## E12.1 — Waiting for arriving rows

### Motivation

The earlier control preloaded the input and moved multicast writes to another buffer. It also removed the waits. That left two changes that could explain the difference.

Keep both buffers and restore only the row waits. If the slowdown returns, test whether polling less often or changing the number of workers issuing copies helps.

### Configuration

| Setting | Values |
|---|---|
| **Sender blocks per GPU** | 2, 6 and 8 |
| **Destination and wait** | Live input with waits, separate buffer with waits, separate buffer without waits |
| **Worker count and polling** | Three workers per sender by default. Also test live input with one worker or with a requested 256 ns pause between failed polls |
| Fixed | GPUs 0–7, dimension 16,384, local width 2,048, bfloat16, 124 compute blocks, 384 threads per block, one process per GPU |
| Reference | Original ThunderKittens at 2 senders and 130 compute blocks |
| Timing | 10 shuffled rounds, 5 warm-up and 20 timed calls per batch |

### Procedure

1. Run all arms in a shared control kernel apart from the original reference. Match six workers using two blocks of three or six blocks of one.
2. Invalidate missing rows and outputs before checking each batch against sequential execution. Preload valid compute inputs whenever sending to a separate buffer.
3. Compare the change from two to eight senders within each round. Subtract the change without waits from the change with waits in the separate buffer arms.
4. Time loader waits in separate calls. Compare any promising intervention with the original two-sender reference before claiming a gain.

### Privileged access

None.

### Metrics

| Measurement | Expectation | What it separates |
|---|---|---|
| Time per operation (H18) | Restoring waits may restore the penalty | Dependency on completion signals versus destination |
| Accumulated loader wait (H19) | Slower delivery may increase measured waits | Waiting versus elapsed operation time |
| Correctness (H9) | Exact input and output | Missing writes or wrong results |

## E12.2 — Does combining completion signals help?

2026-12-21 after E12.1 — Reducing workers also reduced signals. Keep the worker assignment fixed and change only how workers announce completion.

### Motivation

Each worker signals the same row counter on every GPU. More updates can cause contention. Fewer workers may also change when the last copy finishes.

If a local count followed by one multicast signal helps, compare against both the unmodified signal path and a version with the same local count that still sends every signal.

### Configuration

| Setting | Values |
|---|---|
| **Signal method** | Every worker, every worker with a local count, last worker only with a local count |
| **Sender blocks** | 2 or 8 with three workers each |
| Fixed | Live input, 124 compute blocks, same shape, hardware, launch and timing as E12.1 |

### Procedure

1. Keep every transfer and its assignment fixed. In the counted variants every worker increments a local counter after completing its last store for the group.
2. In the combined variant only the last worker signals the group. The receiver waits for one signal.
3. Compare all three variants in ten shuffled rounds with the same input and output checks.

### Privileged access

None.

### Metrics

| Measurement | Expectation | What it separates |
|---|---|---|
| Operation time (H18) | Fewer remote signals may help with eight senders | Cost of signaling versus worker count |
| Correctness (H9) | Exact input and output | Premature signals |
