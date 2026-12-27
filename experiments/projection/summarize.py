import json
import statistics
import sys
from pathlib import Path


def read(path):
    times = {}
    worst = 0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert row['ok'] and len(row['stats']) == 8
        worst = max(worst, max(max(pair[1:]) for pair in row['stats']))
        values = times.setdefault(row['case'], [])
        assert row['rep'] == len(values)
        values.append(max(pair[0] for pair in row['stats']))
    assert all(len(v) == (3 if row['phase'] == 'search' else 10) for v in times.values())
    return times, worst


def paired(a, b):
    changes = [100*(1-x/y) for x, y in zip(a, b, strict=True)]
    return (statistics.median(changes), min(changes), max(changes), sum(x>0 for x in changes))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        times, worst = read(Path(name))
        print(name, 'worst', worst)
        best = min(times, key=lambda k: statistics.median(times[k]))
        for label in sorted(times, key=lambda k: statistics.median(times[k])):
            print(label, round(statistics.median(times[label]), 5),
                  [round(v, 2) for v in paired(times[best], times[label])])
