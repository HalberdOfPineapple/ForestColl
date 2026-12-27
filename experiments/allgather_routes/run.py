"""Run from this directory with four or eight visible peer GPUs in PCI bus order."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import cupy as cp
import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline_allgather import optimal_pipeline_spanning_trees

peers = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
if peers not in (4, 8):
    raise ValueError("Expose four or eight GPUs")
ranks = range(peers)


def routes():
    graph = nx.DiGraph()
    for rank in ranks:
        graph.add_edge(rank, peers, capacity=1)
        graph.add_edge(peers, rank, capacity=1)
    (_, k), (trees, weights) = optimal_pipeline_spanning_trees(graph, list(ranks))
    assert k == 1 and all(weight == 1 for weight in weights.values())
    paths = {
        'Direct': [[(r, (r + step) % peers) for step in range(1, peers)] for r in ranks],
        'Ring': [[((r + i) % peers, (r + i + 1) % peers) for i in range(peers - 1)] for r in ranks],
        'ForestColl': [[(p[0][0], p[-1][1]) for p in trees[r, 0]] for r in ranks],
    }
    orders = {}
    for name, forest in paths.items():
        sends = [[] for _ in ranks]
        for root, edges in enumerate(forest):
            tree = nx.DiGraph(edges)
            depth = nx.single_source_shortest_path_length(tree, root)
            assert nx.is_arborescence(tree) and set(depth) == set(ranks)
            for src, dst in edges:
                sends[src].append((depth[src], root, dst))
        assert all(len(row) == peers - 1 for row in sends)
        orders[name] = [[(root, dst) for _, root, dst in sorted(row)] for row in sends]
    return paths, orders


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(orders):
    kernel = cp.RawKernel(Path('routes.cu').read_text(), 'gather', options=(f'-DPEERS={peers}',))
    buffers = []
    flags = []
    for rank in ranks:
        with cp.cuda.Device(rank):
            kernel.compile()
            for peer in ranks:
                if peer != rank:
                    cp.cuda.runtime.deviceEnablePeerAccess(peer)
            buffers.append(cp.empty(512 * 2**18, dtype=cp.int32))
            flags.append(cp.empty(peers * (32 + 2048), dtype=cp.int32))
    devices = []
    for rank in ranks:
        with cp.cuda.Device(rank):
            pointers = [cp.asarray([a.data.ptr for a in arrays], dtype=cp.uint64)
                        for arrays in (buffers, flags)]
            sends = {name: cp.asarray(order[rank], dtype=cp.int32) for name, order in orders.items()}
            devices.append((pointers, sends, cp.empty(64, dtype=cp.uint64)))
    return kernel, buffers, flags, devices


def batch(state, payload, blocks, chunk, route, seed):
    kernel, buffers, flags, devices = state
    words = payload * 2**18
    piece = words // peers
    arguments = []
    for rank in ranks:
        with cp.cuda.Device(rank):
            flags[rank].fill(0)
            buffers[rank][:words].fill(-1)
            start = rank * piece
            buffers[rank][start:start + piece] = cp.arange(start, start + piece, dtype=cp.int32) ^ seed
            pointers, sends, times = devices[rank]
            arguments.append((*pointers, sends[route], np.int32(rank), np.int32(piece // 4),
                              np.int32(chunk * 64), times))
    for rank in ranks:
        cp.cuda.Device(rank).synchronize()
    for rank in ranks:
        with cp.cuda.Device(rank):
            kernel((blocks,), (256,), arguments[rank])
    spans = []
    wrong = []
    for rank in ranks:
        with cp.cuda.Device(rank):
            stamps = devices[rank][2][:2 * blocks].get()
            spans.append(int(stamps[blocks:].max() - stamps[:blocks].min()))
            expected = cp.arange(words, dtype=cp.int32) ^ seed
            wrong.append(int(cp.count_nonzero(buffers[rank][:words] != expected)))
    return dict(span_ns=spans, wrong=wrong, us=max(spans) / 30000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=20261221)
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    paths, orders = routes()
    args.output.mkdir(parents=True, exist_ok=False)
    meta = dict(start=now(), host=platform.node(), python=sys.version, cupy=cp.__version__,
                networkx=nx.__version__, driver=cp.cuda.runtime.driverGetVersion(),
                runtime=cp.cuda.runtime.runtimeGetVersion(), visible=os.environ['CUDA_VISIBLE_DEVICES'],
                bus=[cp.cuda.Device(r).pci_bus_id for r in ranks], seed=args.seed,
                revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                paths=paths, sends=orders)
    (args.output / 'setup.json').write_text(json.dumps(meta, indent=2))
    state = prepare(orders)
    rng = random.Random(args.seed)
    grid = list(product([32, 128, 512], [2, 4, 8, 16, 32], [64, 256], orders))
    if args.confirm:
        grid = list(product([32, 128, 512], [8, 16, 32], [256], orders))
    # The smallest eight-GPU piece has only 16 chunks at 256 KiB.
    if peers == 8:
        grid = [(size, count, 128 if size == 32 and chunk == 256 else chunk, route)
                for size, count, chunk, route in grid]
    with (args.output / 'batches.jsonl').open('x') as out:
        for repeat in range(1, 6):
            rng.shuffle(grid)
            for payload, blocks, chunk, route in grid:
                seed = rng.randrange(1 << 29)
                result = batch(state, payload, blocks, chunk, route, seed)
                row = dict(utc=now(), repeat=repeat, MiB=payload, blocks=blocks, KiB=chunk,
                           route=route, seed=seed, **result)
                print(json.dumps(row), file=out, flush=True)
                if any(result['wrong']):
                    raise RuntimeError(row)
            print(now(), repeat, flush=True)


if __name__ == '__main__':
    main()
