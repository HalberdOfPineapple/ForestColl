"""Summarize the fresh fixed-chunk batches separately from tuning."""
import json
from pathlib import Path
from statistics import median
import sys

folder = Path(sys.argv[1])
rows = [json.loads(line) for line in (folder / 'batches.jsonl').read_text().splitlines()]
assert len(rows) == 135 and all(not any(row['wrong']) for row in rows)
times = {(r['MiB'], r['blocks'], r['route'], r['repeat']): r['us'] for r in rows}
lines = ['| MiB | Blocks | Direct | Ring | ForestColl | Ring − Direct (µs) |',
         '|---|---|---|---|---|---|']
for size in (32, 128, 512):
    for blocks in (8, 16, 32):
        values = [[times[size, blocks, route, i] for i in range(1, 6)]
                  for route in ('Direct', 'Ring', 'ForestColl')]
        delta = [r - d for r, d in zip(values[1], values[0])]
        rates = [f'{size * 2**20 / median(v) / 1000:.2f}' for v in values]
        cells = [str(size), str(blocks), *rates,
                 f'{median(delta):.2f} [{min(delta):.2f}, {max(delta):.2f}]']
        lines.append('| ' + ' | '.join(cells) + ' |')
(folder / 'comparison.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
print(rows[0]['utc'], rows[-1]['utc'])
