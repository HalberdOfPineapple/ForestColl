"""Reconstruct the running evidence table from complete studies only."""
import json
from pathlib import Path
from statistics import median
import sys

from choices import read, select


def load(path):
    return json.loads(path.read_text())


def savings(data, choices, a, b):
    x, y = [data[tuple(choices[label])] for label in (a, b)]
    ratios = [100 * (1 - i / j) for i, j in zip(x, y)]
    return median(ratios), min(ratios), max(ratios), sum(v > 0 for v in ratios)


def display(values):
    m, lo, hi, wins = values
    return f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}] · {wins}/10'


def passes(values):
    return values[0] >= 3 and values[-1] >= 9


def collect(root):
    for p in sorted(root.glob('*/summary.json'), key=lambda x: load(x)['end']):
        folder = p.parent
        job = load(folder / 'job.json')
        choices = load(folder / 'choices.json')
        assert all(list(c) == choices[label] for label, c in select(folder / 'search.jsonl').items())
        for stage in ('evaluation', 'repeat'):
            if stage not in load(p):
                continue
            data = read(folder / (stage + '.jsonl'), list(choices.values()), 10)
            yield folder, job, choices, stage, data


def report(root):
    lines = ['# Eight-GPU exploration log', '', (root / 'status.txt').read_text().strip(), '']
    rows = []
    transfers = []
    seen = set()
    stable = []
    changes = []
    pending = []
    for folder, job, choices, stage, data in collect(root):
        shape = tuple(job['shape'])
        first = shape not in seen
        seen.add(shape)
        ms = {k: median(data[tuple(v)]) for k, v in choices.items()}
        gain = savings(data, choices, 'candidate', 'original')
        ref = savings(data, choices, 'candidate', 'matched')
        schedule = '/'.join(map(str, choices['candidate']))
        link = f'[{folder.name} {stage}]({folder.name}/{stage}.jsonl)'
        dims = ' × '.join(map(str, shape))
        rows.append(f"| {link} | {dims} | {choices['original'][0]} | {schedule} | {ms['original']:.4f} | {ms['candidate']:.4f} | {display(gain)} | {ref[0]:+.2f} |")
        if stage == 'repeat':
            if passes(gain):
                stable.append(f'{dims} ({folder.name}, {gain[0]:+.2f}%)')
            else:
                changes.append(folder.name)
        if first and 'transfer' in choices:
            source = load(folder / 'prediction.json')['source']
            two = savings(data, choices, 'transfer', 'two')
            tuned = savings(data, choices, 'transfer', 'original')
            transfers.append(f'| {dims} | {source} | {display(two)} | {display(tuned)} |')
    for folder in sorted(root.glob('study_*')):
        if not (folder / 'summary.json').exists():
            pending.append(folder.name)
    lines += [f'**{len(seen)} distinct shapes evaluated.** {len(stable)} studies met the gain criterion in both evaluation and repeat. Each revisit counts as another study of the same shape.', '',
              '## Next decisions', '',
              '- Revisit gains at another time and compare the individual schedule changes.',
              *[f'- Passed twice at {item}.' for item in stable],
              '- Treat these failed repetitions as unstable. ' + (', '.join(changes) or 'None recorded.'),
              '- If earlier signals help only at narrow output widths, estimate a width threshold at fixed input dimensions. Compare it with the nearest-shape choice below.',
              '- If the modified kernel loses against the original despite beating its matched control, check the cost of the modified loop before expanding the search.', '',
              '## Completed studies', '',
              'Shape gives input rows × inner dimension × local output columns. Schedule gives sender blocks / workers per block / parts per row group / concurrent row groups.', '', 'Times are medians in ms over ten rounds. Original blocks were selected by a separate search.', '',
              'Savings are 100 × (1 − candidate time ÷ reference time) within a round. The table gives median [min, max] in percent and wins.', '', 'Matched uses the same sender and worker counts with one whole group at a time. Positive means faster. A repeat requires at least 3% median savings and nine wins over the tuned original.', '',
              '| Recorded batch file | Shape | Original blocks | Schedule | Original ms | Candidate ms | Saved vs original (%) | Saved vs matched (%) |',
              '|---|---|---|---|---|---|---|---|', *rows, '',
              '## Transfer before tuning', '',
              'Only first encounters with a prediction saved before the search appear here. A positive number favors the copied schedule. The two references are the original kernel with two senders and the original tuned on this shape.', '',
              '| New shape | Earlier study | Saved vs two (%) | Saved vs tuned (%) |', '|---|---|---|---|', *transfers, '',
              'Unfinished or excluded folders are absent from the comparisons. ' + (', '.join(pending) or 'None.'), '']
    tmp = root / 'progress.tmp'
    tmp.write_text('\n'.join(lines))
    tmp.replace(root / 'progress.md')


if __name__ == '__main__':
    report(Path(sys.argv[1]))
