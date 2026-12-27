"""Schedules use (sender blocks, workers per block, parts, concurrent groups)."""
import json
from statistics import median

original = [(n, 0, 1, 1) for n in (1, 2, 3, 4, 5, 6, 8, 12, 16)]
sequential = (0, 0, 1, 1)


def search_grid():
    whole = [(n, w, 1, 1) for n in (1, 2, 3, 4, 6, 8) for w in (1, 2, 3)]
    parts = [(n, w, p, 1) for n in (1, 2, 4, 8) for w in (1, 3) for p in (2, 4, 8)]
    groups = [(n, 3, p, g) for n in (2, 4, 8) for g in (2, 4)
              if n % g == 0 for p in (1, 4)]
    return original + whole + parts + groups


def read(path, grid, rounds):
    data = {tuple(c): {} for c in grid}
    for row in map(json.loads, path.read_text().splitlines()):
        config = tuple(row['config'])
        assert not any(row['errors']) and len(row['ms']) == 8 and min(row['ms']) > 0
        assert row['round'] not in data[config]
        data[config][row['round']] = max(row['ms'])
    assert all(set(s) == set(range(rounds)) for s in data.values())
    return {c: [s[i] for i in range(rounds)] for c, s in data.items()}


def select(path):
    data = read(path, search_grid(), 3)

    def best(options):
        return min(options, key=lambda x: median(data[x]))

    modified = [c for c in data if c[1]]
    winner = best(modified)
    return dict(original=best(original), candidate=winner,
                whole=best(c for c in modified if c[2:] == (1, 1)),
                parts=best(c for c in modified if c[2] > 1 and c[3] == 1),
                groups=best(c for c in modified if c[3] > 1),
                matched=(*winner[:2], 1, 1), sequential=sequential)
