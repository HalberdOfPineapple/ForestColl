"""Two-server hierarchical AllReduce in the MSCCL++ DSL, written as a functional test of
GPUDirect RDMA on multicast-bound memory.

Every GPU's input buffer is bound to its server's multicast object (switch channel) AND read and
written by the NIC (port channel). That combination is what plan 01's multimem + NIC schedules
need, and what failed on Alpha without DMA-BUF (see notes/worklog/2026-12-13_alpha_multinode_setup.md).

Layout: 2 servers x n GPUs, N = 2n ranks, rank r = s*n + g (server s, local GPU g). The buffer has
N chunks. Chunk c is finished at local GPU c mod n: by server 0 if c < n, else by server 1.
For rank r: ownChunk = s*n + g (this server finishes it), otherChunk = (1-s)*n + g (the other does).

  1. Intra-server barrier (memory channels).
  2. Multimem load-reduce of ownChunk and otherChunk over the server -> partial sums in input.
  3. Port channel: put the partial of otherChunk from input (NIC reads multicast-bound memory)
     into the peer GPU's scratch (rank (1-s)*n + g, same local index).
  4. Wait; add the peer's partial of ownChunk from scratch -> full sum of ownChunk in input.
  5. Port channel: put the full ownChunk into the peer's input (NIC writes multicast-bound memory).
  6. Wait for the peer's full otherChunk.
  7. Multimem store of ownChunk and otherChunk to the whole server.
  8. Intra-server barrier.

Usage: python hier_allreduce_nvls_port.py --name hier_ar --gpus_per_node 4 > plan.json
"""

import argparse

from mscclpp.language.channel import MemoryChannel, PortChannel, SwitchChannel
from mscclpp.language.collectives import AllReduce
from mscclpp.language.general import JSON
from mscclpp.language.program import CollectiveProgram
from mscclpp.language.rank import Buffer, Rank
from mscclpp.language.internal.types import BufferType, SyncType

SERVERS = 2


def buildProgram(name, gpus_per_server, num_threads_per_block, instances):
    num_ranks = SERVERS * gpus_per_server
    collective = AllReduce(num_ranks, 1, True)
    with CollectiveProgram(
        name,
        collective,
        num_ranks,
        protocol="Simple",
        num_threads_per_block=num_threads_per_block,
        use_double_scratch_buffer=False,
        instances=instances,
    ):
        def rankOf(server, gpu):
            return server * gpus_per_server + gpu

        scratch = {rank: Buffer(rank, 1) for rank in range(num_ranks)}
        switch_channels = [
            SwitchChannel(rank_list=[rankOf(s, g) for g in range(gpus_per_server)], buffer_type=BufferType.input)
            for s in range(SERVERS)
        ]
        memory_channels = {}
        port_channels = {}
        for s in range(SERVERS):
            for g in range(gpus_per_server):
                rank = rankOf(s, g)
                for peer_gpu in range(gpus_per_server):
                    if peer_gpu != g:
                        memory_channels[(rankOf(s, peer_gpu), rank)] = MemoryChannel(rankOf(s, peer_gpu), rank)
                port_channels[rank] = PortChannel(rankOf(1 - s, g), rank)

        def serverBarrier(data_sync_signal, data_sync_wait):
            for s in range(SERVERS):
                for g in range(gpus_per_server):
                    for peer_gpu in range(gpus_per_server):
                        if peer_gpu != g:
                            memory_channels[(rankOf(s, peer_gpu), rankOf(s, g))].signal(
                                tb=0, data_sync=data_sync_signal, relaxed=True
                            )
            for s in range(SERVERS):
                for g in range(gpus_per_server):
                    for peer_gpu in range(gpus_per_server):
                        if peer_gpu != g:
                            memory_channels[(rankOf(s, peer_gpu), rankOf(s, g))].wait(
                                tb=0, data_sync=data_sync_wait, relaxed=True
                            )

        # 1. Every GPU of the server has its input ready.
        serverBarrier(SyncType.none, SyncType.after)

        for s in range(SERVERS):
            for g in range(gpus_per_server):
                rank = rankOf(s, g)
                own_chunk = rankOf(s, g)
                other_chunk = rankOf(1 - s, g)
                peer = rankOf(1 - s, g)
                input_buffer = Rank(rank).get_input_buffer()
                peer_input = Rank(peer).get_input_buffer()
                switch = switch_channels[s].at_rank(rank)
                port = port_channels[rank]

                # 2. Server-local partial sums by multimem load-reduce.
                for chunk in (own_chunk, other_chunk):
                    switch.reduce(buffer_offset=chunk, size=1, dst_chunk=input_buffer[chunk : chunk + 1], tb=0)
                # 3. Handshake, then send the partial of the chunk the other server finishes.
                port.signal(tb=0, data_sync=SyncType.before)
                port.wait(tb=0, data_sync=SyncType.after)
                port.put_with_signal(scratch[peer][0:1], input_buffer[other_chunk : other_chunk + 1], tb=0)
                # 4. Full sum of the chunk this server finishes.
                port.wait(tb=0, data_sync=SyncType.after)
                Rank(rank).reduce(input_buffer[own_chunk : own_chunk + 1], [scratch[rank][0:1]], tb=0)
                # 5. Send the full sum straight into the peer's multicast-bound input.
                port.put_with_signal(peer_input[own_chunk : own_chunk + 1], input_buffer[own_chunk : own_chunk + 1], tb=0)
                # 6. Receive the full sum of the other chunk.
                port.wait(tb=0, data_sync=SyncType.after)
                # 7. Multimem store of both finished chunks to the server.
                for chunk in (own_chunk, other_chunk):
                    switch.broadcast(src_chunk=input_buffer[chunk : chunk + 1], buffer_offset=chunk, size=1, tb=0)

        # 8. Every GPU of the server has finished.
        serverBarrier(SyncType.before, SyncType.none)

        print(JSON())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", type=str, default="hier_allreduce_nvls_port")
    parser.add_argument("--gpus_per_node", type=int, required=True)
    parser.add_argument("--num_threads_per_block", type=int, default=1024)
    parser.add_argument(
        "--instances", type=int, default=1,
        help="copies of the program, each on its own thread blocks and channels, each handling 1/instances of every chunk",
    )
    args = parser.parse_args()
    buildProgram(args.name, args.gpus_per_node, args.num_threads_per_block, args.instances)


if __name__ == "__main__":
    main()
