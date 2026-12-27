"""Generate the initial study figures and exact tables from the recorded batches."""
import json
from pathlib import Path
from statistics import median
import sys

import matplotlib.pyplot as plt


from choices import read
from progress import display, savings

root = Path(sys.argv[1])
dest = root / 'figures'
dest.mkdir(exist_ok=True)
lines = ['| Width | Process | Original | Candidate | Matched | Sequential | Saved vs original (%) |',
         '|---|---|---|---|---|---|---|']
fig, ax = plt.subplots(figsize=(8, 3.4))
for i, (folder, stage) in enumerate([('anchor', 'evaluation'), ('narrow', 'evaluation'), ('narrow', 'repeat'),
                                     ('study_20261222_171519', 'evaluation'),
                                     ('study_20261222_171519', 'repeat')]):
    p = root / folder
    choices = json.loads((p / 'choices.json').read_text())
    data = read(p / (stage + '.jsonl'), list(choices.values()), 10)
    width = json.loads((p / 'job.json').read_text())['shape'][2]
    medians = []
    for j, key in enumerate(('original', 'candidate', 'matched', 'sequential')):
        samples = data[tuple(choices[key])]
        m = median(samples)
        medians.append(f'{m:.4f}')
        if j < 3:
            ax.errorbar(i+(j-1)*.16, m, yerr=[[m-min(samples)], [max(samples)-m]],
                        fmt='o', color=['#176aaa', '#14865c', '#c8500c'][j], capsize=4,
                        label=key.capitalize() if i == 0 else None)
    gain = savings(data, choices, 'candidate', 'original')
    lines.append('| ' + ' | '.join([str(width), stage, *medians, display(gain)]) + ' |')
ax.set(xticks=range(5), xticklabels=['2,048','512','512 repeat','1,024','1,024 repeat'], xlabel='Output columns per GPU',
       ylabel='Time per call (ms)', xlim=(-.45, 4.45), ylim=(0,2.25))
ax.grid(axis='y', alpha=.22)
ax.legend(loc='lower center', ncol=3, frameon=False)
ax.spines[['right','top']].set_visible(False)
fig.tight_layout()
fig.savefig(dest / 'early.png', dpi=135)
p = root / 'factors'
choices = json.loads((p / 'choices.json').read_text())
data = read(p / 'evaluation.jsonl', list(choices.values()), 10)
lines.extend(['', '| Parts | Groups | Time (ms) | Saved vs original with two senders (%) |',
              '|---|---|---|---|'])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9,3.6), sharey=True)
for i, parts in enumerate((1,4)):
    for j, groups in enumerate((1,4)):
        name = f'parts{parts}_groups{groups}'
        samples = data[tuple(choices[name])]
        m = median(samples)
        gain = savings(data, choices, name, 'original_2')
        lines.append(f'| {parts} | {groups} | {m:.4f} | {display(gain)} |')
        bx.errorbar(i+(j-.5)*.22, m, yerr=[[m-min(samples)], [max(samples)-m]], fmt='o',
                    color=['#c8500c','#14865c'][j], capsize=4,
                    label=['One group','Four groups'][j] if not i else None)
lines.extend(['', '| Original senders | Median (ms) | Min (ms) | Max (ms) |', '|---|---|---|---|'])
for name, config in choices.items():
    if name.startswith('original'):
        v = data[tuple(config)]
        m = median(v)
        lines.append(f'| {config[0]} | {m:.4f} | {min(v):.4f} | {max(v):.4f} |')
        ax.errorbar(config[0], m, yerr=[[m-min(v)], [max(v)-m]], fmt='.', color='#176aaa')
ax.set_xscale('log', base=2)
ax.set_xticks([1,2,4,8,16,32,64], labels=[1,2,4,8,16,32,64])
ax.set(xlabel='Sender blocks in original', ylabel='Time per call (ms)', ylim=(0,None))
bx.set(xticks=[0,1], xticklabels=['One part','Four parts'], xlim=(-.5,1.5),
       xlabel='Modified kernel with four senders')
bx.legend(loc='lower center', frameon=False)
for panel in (ax,bx):
    panel.grid(axis='y', alpha=.22)
    panel.spines[['right','top']].set_visible(False)
fig.tight_layout()
fig.savefig(dest / 'factors.png', dpi=135)
(root / 'initial_tables.md').write_text('\n'.join(lines)+'\n')
