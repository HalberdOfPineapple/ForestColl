"""Analyze the eight-GPU data with the same route estimator as plan 10."""
import json
from pathlib import Path
from statistics import median
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location('routes', Path(__file__).resolve().parents[1] / 'allgather_routes/make_figures.py')
routes = module_from_spec(spec)
spec.loader.exec_module(routes)
counts = [2, 4, 5, 8]
modes = ['original', 'matched', 'preload', 'fixed', 'scratch', 'delayed']


def draw_trees(paths, dest):
    fig, axes = plt.subplots(3, 8, figsize=(14, 5))
    for row, (name, color) in enumerate(routes.colors.items()):
        for root, edges in enumerate(paths[name]):
            ax = axes[row, root]
            graph = nx.DiGraph(edges)
            pos = nx.circular_layout(range(8))
            nx.draw_networkx(graph, pos, ax=ax, node_size=188, font_size=8,
                             edge_color=color, arrowsize=12,
                             node_color=[color if j == root else '#e6edf4' for j in graph])
            ax.set(xlim=(-1.26, 1.26), ylim=(-1.26, 1.26))
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f'GPU {root}')
            if root == 0:
                ax.text(-.02, .5, name, ha='right', color=color, transform=ax.transAxes)
    fig.tight_layout(pad=.4)
    fig.savefig(dest / 'trees.png', dpi=145)
    plt.close(fig)


def waits(folder, dim, mode, count):
    maxima = []
    for rank in range(8):
        with np.load(folder / f'trace_{dim}_{rank}.npz') as traces:
            block, sm, group, start, stop = traces[f'{mode}_{count}'].T
        assert np.all(start > 0) and np.all(stop >= start)
        sums = np.bincount(block, weights=stop - start)
        maxima.append(max(sums) / 1000)
    return max(maxima)


def fused(folder, dest):
    values = {}
    for r in map(json.loads, (folder / 'times.jsonl').read_text().splitlines()):
        assert not any(r['wrong_input'] + r['wrong_output'])
        key = r['dim'], r['mode'], r['blocks'], r['repeat']
        values[key] = max(r['ms'])
    assert len(values) == 240
    lines = ['| Dimension | Split | Original | Matched | Preloaded | Fixed | Scratch | Delayed | Wait | Delayed wait |',
             '|---|---|---|---|---|---|---|---|---|---|']
    diffs = ['| Dimension | Comparison | Median (ms) | Min (ms) | Max (ms) |', '|---|---|---|---|---|']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, dim in zip(axes, (16384, 32768)):
        def samples(mode, count):
            if mode == 'fixed' and count == 8:
                mode = 'matched'
            return np.array([values[dim, mode, count, i] for i in range(1, 6)])
        for count in counts:
            cells = [str(dim), str(count)] + [f'{median(samples(m, count)):.4f}' for m in modes]
            cells.extend(f'{waits(folder, dim, m, count):.1f}' for m in ('matched','delayed'))
            lines.append('| ' + ' | '.join(cells) + ' |')
        for mode in modes:
            for lo, hi in [(2, 8), (4, 5)]:
                delta = samples(mode, hi) - samples(mode, lo)
                diffs.append(f'| {dim} | {mode} {hi} − {lo} | {median(delta):.4f} | {min(delta):.4f} | {max(delta):.4f} |')
        for n in counts:
            delta = samples('delayed', n) - samples('matched', n)
            diffs.append(f'| {dim} | delayed − matched at {n} | {median(delta):.4f} | {min(delta):.4f} | {max(delta):.4f} |')
        seq = median(samples('sequential', 0))
        print(dim, 'sequential', seq)
        for mode, color, marker in [('original','#176aaa','o'), ('preload','#15845c','^'),
                                     ('fixed','#c4520d','s'), ('delayed','#843ca3','D')]:
            data = np.array([samples(mode, n) for n in counts])
            med = np.median(data, axis=1)
            ax.errorbar(counts, med, yerr=[med-data.min(1), data.max(1)-med], marker=marker,
                        label=mode.capitalize(), color=color, lw=1.2, capsize=3, ms=5)
        ax.set(title=f'Global dimension {dim:,}', xlabel='Block setting', xticks=counts, ylim=(0, None))
        ax.grid(axis='y', alpha=.25)
        ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Time per operation (ms)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='upper center', frameon=False)
    fig.tight_layout(rect=(0,0,1,.9))
    fig.savefig(dest / 'fused.png', dpi=140)
    (folder / 'tables.md').write_text('\n'.join(lines) + '\n\n' + '\n'.join(diffs) + '\n')


if __name__ == '__main__':
    root = Path(sys.argv[1])
    dest = root / 'figures'
    dest.mkdir(exist_ok=True)
    routes.analyze(root / 'main', dest)
    draw_trees(json.loads((root / 'main/setup.json').read_text())['paths'], dest)
    fused(root / 'fused', dest)
