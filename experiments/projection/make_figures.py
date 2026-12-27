import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from summarize import read

folder = Path(__file__).parent / 'results/2026-12-23'
(folder / 'figures').mkdir(exist_ok=True)
names = {'p4_32': 'Overlapped, 32 blocks', 's4_32': 'Serial, 32 blocks',
         's1_32': 'One group, 32 blocks', 'p4': 'Overlapped, uncapped',
         'nccl': 'NCCL + local norm'}
for name in ['confirm', 'transfer']:
    data, _ = read(folder / (name + '.jsonl'))
    order = sorted(data, key=lambda k: statistics.median(data[k]))
    fig, ax = plt.subplots(figsize=(7, 3.3), layout='constrained')
    labels = [names[k] if k in names else 'TK AllReduce, ' + k[2:] + ' blocks' for k in order]
    bars = ax.barh(labels, [statistics.median(data[k]) for k in order],
                   color=['#057868' if k == 'p4_32' else '#47678a' for k in order])
    ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set_xlim(0, ax.get_xlim()[1]*1.13)
    ax.invert_yaxis()
    inner = 1024 if name == 'confirm' else 4096
    ax.set(xlabel='Median time per call (ms)', title=f'Projection with {inner:,} input columns per GPU')
    fig.savefig(folder / 'figures' / (name+'.png'))

fig, ax = plt.subplots(figsize=(7.5, 3.5), layout='constrained')
for idx, name in enumerate(['place1', 'place2']):
    data, _ = read(folder / (name + '.jsonl'))
    keys = ['p4_32', 'l4_32', 'ar80']
    bars = ax.bar([i+0.36*idx for i in range(3)], [statistics.median(data[k]) for k in keys],
                  0.36, color=['#057868', '#47678a'][idx],
                  label=['Normalized output only', 'Also return updated residual'][idx])
    ax.bar_label(bars, fmt='%.3f', padding=2)
ax.set_xticks([0.18, 1.18, 2.18], ['Owner normalization', 'Local normalization', 'TK + local normalization'])
ax.set_ylim(0, ax.get_ylim()[1]*1.25)
ax.set_ylabel('Median time per call (ms)')
ax.legend(ncol=2, loc='upper center')
fig.savefig(folder / 'figures' / 'placement.png')

data, _ = read(folder / 'mixed.jsonl')
fig, ax = plt.subplots(figsize=(7.5, 2.7), layout='constrained')
keys = ['private', 'mixed', 'ar80']
bars = ax.barh(['Keep residual on owner', 'Best per operation', 'ThunderKittens twice'],
               [statistics.median(data[k]) for k in keys], color=['#057868', '#47678a', '#47678a'])
ax.bar_label(bars, fmt='%.3f', padding=3)
ax.set_xlim(0, ax.get_xlim()[1]*1.12)
ax.invert_yaxis()
ax.set_xlabel('Median time for two projections (ms)')
fig.savefig(folder / 'figures' / 'chain.png')
