"""Cross-server point-to-point over MSCCL++ port channels: the NIC rate MSCCL++ delivers.

Two servers with n GPUs each, N = 2n ranks, rank r = s*n + g (server s, local GPU g). Every rank
sends its whole input buffer to the same local GPU on the other server (rank (r + n) mod N) and
receives that GPU's input into its output buffer. So every GPU's NIC sends and receives the full
buffer at the same time, like one step of a hierarchical schedule. With --gpus_per_node 1 it is a
single pair.

The buffer is split into --channels chunks. Chunk k goes through its own port channel, driven by
thread block k, so --channels is the number of RDMA writes in flight per GPU.

Per channel and iteration:
  1. signal the peer, wait for its signal: the peer has started this iteration, so its output
     buffer (written by step 2) is no longer being checked from the previous iteration;
  2. put chunk k of the input into chunk k of the peer's output, with a signal;
  3. wait for the peer's chunk k.

executor_test.py checks the result as collective "sendrecv" with --split_mask n-1: rank r must
hold the data of rank (r - n) mod N, which is the same peer.

Usage: python port_pairs.py --name port_pairs --gpus_per_node 8 --channels 4 > plan.json
"""

import argparse

from mscclpp.language.channel import PortChannel
from mscclpp.language.collectives import SendRecv
from mscclpp.language.general import JSON
from mscclpp.language.program import CollectiveProgram
from mscclpp.language.rank import Rank
from mscclpp.language.internal.types import SyncType

SERVERS = 2


def buildProgram(name, gpus_per_server, channels, num_threads_per_block):
    num_ranks = SERVERS * gpus_per_server
    collective = SendRecv(num_ranks, channels, False)
    with CollectiveProgram(
        name,
        collective,
        num_ranks,
        protocol="Simple",
        num_threads_per_block=num_threads_per_block,
        use_double_scratch_buffer=False,
        min_message_size=0,
        max_message_size=2**64 - 1,
    ):
        def peerOf(rank):
            return (rank + gpus_per_server) % num_ranks

        # Both ends create their channels to each other in the same order, so channel k of one
        # end matches channel k of the other.
        port_channels = {
            rank: [PortChannel(peerOf(rank), rank) for _ in range(channels)] for rank in range(num_ranks)
        }
        for rank in range(num_ranks):
            input_buffer = Rank(rank).get_input_buffer()
            peer_output = Rank(peerOf(rank)).get_output_buffer()
            for k in range(channels):
                channel = port_channels[rank][k]
                channel.signal(tb=k, data_sync=SyncType.none)
                channel.wait(tb=k, data_sync=SyncType.after)
                channel.put_with_signal(peer_output[k : k + 1], input_buffer[k : k + 1], tb=k)
                channel.wait(tb=k, data_sync=SyncType.after)
        print(JSON())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="port_pairs")
    parser.add_argument("--gpus_per_node", type=int, required=True)
    parser.add_argument("--channels", type=int, default=1, help="port channels (and thread blocks) per GPU")
    parser.add_argument("--num_threads_per_block", type=int, default=1024)
    args = parser.parse_args()
    buildProgram(args.name, args.gpus_per_node, args.channels, args.num_threads_per_block)


if __name__ == "__main__":
    main()
