"""Summarize within-round contrasts, independent of the instrumented calls."""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
folder = root / 'main'
figures = root / 'figures'
figures.mkdir(exist_ok=True)
names = {'live': 'Live input', 'gated': 'Separate, wait', 'scratch': 'Separate, no wait',
         'single': 'One worker', 'pause': 'Pause polling'}
counts = [2, 6, 8]
times = {}
for row in map(json.loads, (folder / 'times.jsonl').read_text().splitlines()):
    assert not any(row['wrong_input'] + row['wrong_output'])
    times[row['mode'], row['blocks'], row['repeat']] = max(row['ms'])
assert len(times) == 160


def samples(mode, n):
    return np.array([times[mode, n, i] for i in range(1, 11)])


def wait_us(mode, n):
    largest = 0
    for gpu in range(8):
        with np.load(folder / f'trace_16384_{gpu}.npz') as trace:
            block, sm, group, begin, end = trace[f'{mode}_{n}'].T
        assert min(begin) > 0 and min(end - begin) >= 0
        largest = max(largest, max(np.bincount(block, weights=end - begin)))
    return largest / 1000


def summary(x):
    return f'{np.median(x):.4f} [{min(x):.4f}, {max(x):.4f}]'


base = samples('original', 2)
lines = ['| Mode | 2 blocks | 6 blocks | 8 blocks | 8 minus 2 (ms) |', '|---|---|---|---|---|']
wait_lines = ['| Mode | 2 blocks | 6 blocks | 8 blocks |', '|---|---|---|---|']
diffs = {}
fig, ax = plt.subplots(figsize=(9, 4))
for i, (mode, label) in enumerate(names.items()):
    y = np.array([samples(mode, n) for n in counts])
    diffs[mode] = y[-1] - y[0]
    med = np.median(y, axis=1)
    lines.append('| ' + ' | '.join([label, *[f'{x:.4f}' for x in med], summary(diffs[mode])]) + ' |')
    if mode != 'scratch':
        waits = [f'{wait_us(mode, n):.1f}' for n in counts]
        wait_lines.append('| ' + ' | '.join([label, *waits]) + ' |')
    ax.errorbar(np.arange(3) + (i - 2) * .12, med, yerr=[med-y.min(1), y.max(1)-med],
                fmt='o', capsize=3, label=label, lw=1.2)
ax.set(xticks=range(3), xticklabels=counts, xlabel='Sender blocks per GPU',
       ylabel='Operation time (ms)', ylim=(0, None), xlim=(-.5, 2.5))
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=.25)
ax.legend(loc='center left', bbox_to_anchor=(1, .5), frameon=False)
fig.tight_layout()
fig.savefig(figures / 'controls.png', dpi=145)
lines.extend(['', *wait_lines, ''])
contrasts = {
    'Original time': base,
    'Extra sender penalty with waits': diffs['gated'] - diffs['scratch'],
    'Six workers, six blocks minus two': samples('single', 6) - samples('live', 2),
    'One worker minus three, eight blocks': samples('single', 8) - samples('live', 8),
    'Pause minus live, eight blocks': samples('pause', 8) - samples('live', 8),
}
for mode in ('live', 'pause', 'single'):
    for n in counts:
        contrasts[f'{names[mode]} {n} minus original'] = samples(mode, n) - base
lines.extend(['| Comparison | Median [min, max] (ms) | Positive rounds |', '|---|---|---|'])
for name, values in contrasts.items():
    lines.append(f'| {name} | {summary(values)} | {sum(values > 0)} |')
(folder / 'tables.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))

folder = root / 'signals'
times = {}
for row in map(json.loads, (folder / 'times.jsonl').read_text().splitlines()):
    assert not any(row['wrong_input'] + row['wrong_output'])
    times[row['mode'], row['blocks'], row['repeat']] = max(row['ms'])
assert len(times) == 60
fig, ax = plt.subplots(figsize=(8, 3.5))
table = ['| Signal method | 2 senders (ms) | 8 senders (ms) | 8 minus 2 (ms) |', '|---|---|---|---|']
for i, (mode, label) in enumerate([('live', 'Every worker'), ('counted', 'Count then signal all workers'),
                                   ('combined', 'Count then signal once')]):
    data = np.array([samples(mode, n) for n in (2, 8)])
    med = np.median(data, axis=1)
    table.append(f'| {label} | {med[0]:.4f} | {med[1]:.4f} | {summary(data[1]-data[0])} |')
    ax.errorbar(np.arange(2)+(i-1)*.15, med, yerr=[med-data.min(1),data.max(1)-med],
                fmt='o', capsize=3, label=label, lw=1.2)
ax.set(xticks=[0,1], xticklabels=[2,8], xlabel='Sender blocks per GPU', ylabel='Operation time (ms)',
       ylim=(0,None), xlim=(-.4,1.4))
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='center left',bbox_to_anchor=(1,.5),frameon=False)
fig.tight_layout()
fig.savefig(figures / 'signals.png', dpi=145)
table.extend(['', '| Combined minus comparison | 2 senders (ms) | 8 senders (ms) |','|---|---|---|'])
for other in ('counted', 'live'):
    table.append('| ' + other + ' | ' + ' | '.join(summary(samples('combined', n) - samples(other, n))
                                                  for n in (2, 8)) + ' |')
(folder / 'tables.md').write_text('\n'.join(table) + '\n')
print('\n'.join(table))
