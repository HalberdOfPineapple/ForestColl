"""Compute paired comparisons and draw measured rates and all twelve paths."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import networkx as nx

colors = {'Direct': '#176aaa', 'Ring': '#c4520d', 'ForestColl': '#15845c'}
blocks = [2, 4, 8, 16, 32]
sizes = [32, 128, 512]


def rate(size, us):
    return size * 2**20 / (1000 * us)


def draw_trees(paths, destination):
    fig, axes = plt.subplots(3, 4, figsize=(10, 5.5))
    for row, (route, color) in enumerate(colors.items()):
        for root, edges in enumerate(paths[route]):
            ax = axes[row, root]
            tree = nx.DiGraph(edges)
            positions = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (0, 0)}
            nx.draw_networkx(tree, positions, ax=ax, node_size=570,
                             node_color=[color if i == root else '#e9eff3' for i in tree],
                             labels={i: str(i + 4) for i in tree}, font_weight='bold',
                             font_color='black', edge_color=color, arrowsize=17)
            ax.set(xlim=(-.3, 1.3), ylim=(-.3, 1.3))
            if row == 0:
                ax.set_title(f'Source GPU {root + 4}')
            if root == 0:
                ax.text(-.05, .5, route, transform=ax.transAxes, ha='right', color=color)
    fig.tight_layout()
    fig.savefig(destination / 'trees.png', dpi=140)
    plt.close(fig)


def analyze(record, destination):
    times = {}
    chunk_sizes = {}
    for line in (record / 'batches.jsonl').read_text().splitlines():
        row = json.loads(line)
        assert not any(row['wrong'])
        key = tuple(row[field] for field in ('MiB', 'blocks', 'route', 'KiB', 'repeat'))
        chunk_sizes.setdefault(row['MiB'], set()).add(row['KiB'])
        times[key] = max(row['span_ns']) / 30000
    assert len(times) == 450
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    lines = []
    for ax, size in zip(axes, sizes):
        for count in blocks:
            selected = {}
            values = {}
            for route in colors:
                def samples(chunk):
                    return [times[size, count, route, chunk, r] for r in range(1, 6)]
                best = min(sorted(chunk_sizes[size]), key=lambda chunk: median(samples(chunk)[:2]))
                selected[route] = best
                values[route] = samples(best)[2:]
            def display(route):
                med = median(values[route])
                return f'{selected[route]} / {med:.2f} / {rate(size, med):.2f}'
            def paired(route):
                diff = [x - y for x, y in zip(values[route], values['Direct'])]
                return f'{median(diff):.2f} [{min(diff):.2f}, {max(diff):.2f}]'
            cells = [str(size), str(count)] + [display(r) for r in colors]
            cells.extend(paired(r) for r in ('Ring', 'ForestColl'))
            lines.append('| ' + ' | '.join(cells) + ' |')
            for route, color in colors.items():
                speeds = [rate(size, t) for t in values[route]]
                ax.vlines(count, min(speeds), max(speeds), color=color, lw=1)
                ax.scatter(count, median(speeds), color=color, label=route if count == 2 else None,
                           marker={'Direct':'o','Ring':'s','ForestColl':'^'}[route], s=29)
        ax.set_xscale('log', base=2)
        ax.set_xticks(blocks, labels=blocks)
        ax.set(title=f'{size} MiB per GPU', xlabel='Thread blocks per GPU')
        ax.grid(axis='y', alpha=.25)
        ax.spines[['right', 'top']].set_visible(False)
    axes[0].set_ylabel('AllGather algBW (GB/s)')
    axes[0].set_ylim(0, 50 * (1 + int(axes[0].get_ylim()[1] / 50)))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(destination / 'rates.png', dpi=140)
    plt.close(fig)
    fixed = []
    for size in sizes:
        for count in blocks:
            for chunk in sorted(chunk_sizes[size]):
                rates = [rate(size, median(times[size, count, r, chunk, i] for i in range(1, 6))) for r in colors]
                fixed.append('| ' + ' | '.join([str(size), str(count), str(chunk)] +
                                              [f'{v:.2f}' for v in rates]) + ' |')
    (record / 'tables.md').write_text('| MiB | Blocks | Direct | Ring | ForestColl | Ring − Direct | ForestColl − Direct |\n|---|---|---|---|---|---|---|\n' +
                                     '\n'.join(lines) + '\n\n| MiB | Blocks | KiB | Direct | Ring | ForestColl |\n|---|---|---|---|---|---|\n' +
                                     '\n'.join(fixed) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('record', type=Path)
    record = parser.parse_args().record
    destination = record.parent / 'figures'
    destination.mkdir(exist_ok=True)
    draw_trees(json.loads((record / 'setup.json').read_text())['paths'], destination)
    analyze(record, destination)
