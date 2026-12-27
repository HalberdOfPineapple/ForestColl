"""Exact small-instance search. Time is in idealized transfer steps."""
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

GPUS = range(4)
FULL = 15


def gather(policy, release, tail):
    initial = tuple(1 << g for g in GPUS)

    def choices(have, sent, time):
        # Enumerate all matchings, including deliberate idle ports.
        def match(dst, used, batch):
            if dst == 4:
                yield tuple(batch)
                return
            for piece in GPUS:
                bit = 1 << piece
                if have[dst] & bit or (piece == 0 and time < release):
                    continue
                for src in GPUS:
                    if src in used or not have[src] & bit:
                        continue
                    if policy == 'direct' and src != piece:
                        continue
                    if policy == 'balanced' and sent[src] == 3:
                        continue
                    yield from match(dst + 1, used | {src}, batch + [(src, dst, piece)])
            yield from match(dst + 1, used, batch)

        if policy == 'multicast':
            for piece in GPUS:
                if piece == 0 and time < release:
                    continue
                if any(not h & (1 << piece) for h in have):
                    yield tuple((piece, dst, piece) for dst in GPUS if dst != piece)
            yield ()
        else:
            yield from match(0, set(), [])

    for limit in itertools.count(max(3, release + 1 + tail)):
        @lru_cache(None)
        def visit(time, have, sent):
            if min(have) == FULL:
                return ()
            if time >= limit - tail and not have[1] & 1:
                return None
            if any(4 - h.bit_count() > limit - time for h in have):
                return None
            for batch in choices(have, sent, time):
                after = list(have)
                counts = list(sent)
                for src, dst, piece in batch:
                    after[dst] |= 1 << piece
                    if policy == 'balanced':
                        counts[src] += 1
                suffix = visit(time + 1, tuple(after), tuple(counts))
                if suffix is not None:
                    return (batch,) + suffix
            return None

        schedule = visit(0, initial, (0,) * 4)
        if schedule is not None:
            return dict(steps=limit, schedule=schedule)


def normalize(policy, busy):
    def simulate(owners):
        free = [0, 0, 0, busy]
        ready = []
        for row, gpu in enumerate(owners):
            free[gpu] = max(row + 1, free[gpu]) + 2
            ready.append((free[gpu], row))
        time = 4
        broadcasts = []
        for finish, row in sorted(ready):
            time = max(time, finish) + 1
            broadcasts.append((row, time))
        return dict(steps=time, owners=owners, ready=ready, broadcasts=broadcasts)

    assignments = (itertools.permutations(GPUS) if policy == 'equal'
                   else itertools.product(GPUS, repeat=4))
    return min(map(simulate, assignments), key=lambda result: result['steps'])


if __name__ == '__main__':
    with Path(sys.argv[1]).open('x') as output:
        results = {}
        for release, tail in [(0, 3), (2, 0), (2, 3)]:
            results[f'gather {release} {tail}'] = {
                p: gather(p, release, tail)
                for p in ('direct', 'balanced', 'free', 'multicast')}
        for busy in (0, 4, 8):
            results[f'normalize {busy}'] = {
                p: normalize(p, busy) for p in ('equal', 'free')}
        json.dump(results, output, indent=2)
        for case, plans in results.items():
            print(case, {p: r['steps'] for p, r in plans.items()})
