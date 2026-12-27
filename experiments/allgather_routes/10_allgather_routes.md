# Plan 10 — Does the fastest AllGather route depend on the number of communication blocks?

Written before measurement on 2026-12-21 UTC. [Research question](../../notes/gpt_research_plan.md) · [Metric definitions](../00_common_setup.md)

## E10.1 — Direct sends, Ring and ForestColl on four H100 GPUs

### Motivation

AllGather gives each GPU the input pieces of every GPU. The NCCL measurements changed both the way a piece travels and the instructions that move it. We need to know whether changing only its path can change the winner.

With direct sends each GPU writes its own data to three peers. Ring forwards incoming data to one neighbor, where the next relay may have to wait. ForestColl can combine both patterns while keeping the same total bytes per GPU.

### Configuration

| Setting | Values |
|---|---|
| **Route** | Direct, Ring, default ForestColl on four equal links to one switch |
| **Communication thread blocks per GPU** | 2, 4, 8, 16, 32, each with 256 threads |
| **AllGather output per GPU** | 32, 128, 512 MiB, equal input pieces already in place |
| **Chunk per block per send** | 64 and 256 KiB for every route |
| Hardware | H100 GPUs 4–7 on one server, one host process, no concurrent compute on these GPUs |
| Movement | Aligned 16-byte thread copies to peer memory, one completion signal per send |
| Timing | Five randomized rounds, 10 warm-up and 30 timed passes per configuration per round |

### Procedure

1. Generate the trees, verify coverage, and order each sender's transfers by hop distance from the source.
2. Assign successive chunks cyclically to blocks. Only the corresponding block on a peer can forward that chunk. Synchronize corresponding blocks before reusing buffers.
3. Initialize each source with distinct data and clear remote pieces. Compare every output word with its expected value after each batch. Reject errors.
4. Compare routes at fixed chunk size. Select a chunk size per route with the first two rounds and compare those choices on the last three. Report paired differences and repeat any apparent reversal separately before claiming one.

### Privileged access

None.

### Metrics

| Metric | Expected outcome | What it separates |
|---|---|---|
| AllGather time and algBW (H17) | Direct may lead when relay waits are expensive | A ranking change at fixed chunk size versus a benefit from chunk tuning |
| Correct elements (H9) | Every word matches | Missing or misplaced pieces |
