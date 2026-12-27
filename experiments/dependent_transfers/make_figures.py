import json
from pathlib import Path

import matplotlib.pyplot as plt

folder = Path(__file__).parent / 'results/2026-12-23'
data = json.loads((folder / 'search.json').read_text())
(folder / 'figures').mkdir(exist_ok=True)
for name, title, xlabel in [
    ('gather', 'AllGather with dependent work', 'Release time and dependent work (steps)'),
    ('normalize', 'Row normalization', 'GPU 3 busy time (steps)'),
]:
    cases = {case.split(' ', 1)[1].replace(' ', ', '): plans
             for case, plans in data.items() if case.startswith(name)}
    policies = list(next(iter(cases.values())))
    fig, ax = plt.subplots(figsize=(6, 3.3), layout='constrained')
    width = 0.8 / len(policies)
    for i, policy in enumerate(policies):
        ax.bar([j + (i - (len(policies) - 1) / 2) * width for j in range(len(cases))],
               [plans[policy]['steps'] for plans in cases.values()], width,
               label='Unrestricted' if policy == 'free' else policy.capitalize())
    ax.set_xticks(range(len(cases)), cases.keys())
    ax.set(xlabel=xlabel, ylabel='Completion (steps)', title=title + ' · idealized model')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(ncol=len(policies), loc='upper center', fontsize=8)
    fig.savefig(folder / 'figures' / (name + '.png'))
