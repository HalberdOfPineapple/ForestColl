"""Local finite queue. One eight-GPU study per slot, no device reservation."""
from datetime import datetime, timezone
from itertools import product
import json
from math import log2
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from run_job import now, require_idle, study

campaign = Path(sys.argv[1])
deadline = datetime.fromisoformat(sys.argv[2]).timestamp()
slot = 24 * 60
anchor = (16384, 16384, 2048)
narrow = (16384, 16384, 512)


def load(path):
    return json.loads(path.read_text())


def history():
    past = {}
    for path in sorted(campaign.glob('*/summary.json'), key=lambda p: load(p)['end']):
        folder = path.parent
        shape = tuple(load(folder / 'job.json')['shape'])
        past.setdefault(shape, []).append(folder)
    return past


def predict(shape, past):
    def distance(other):
        return sum(abs(log2(a / b)) for a, b in zip(shape, other))
    nearest = min(past, key=distance)
    source = past[nearest][0]
    return dict(source=source.name, shape=nearest, distance=distance(nearest),
                config=load(source / 'choices.json')['candidate'])


def next_shape(past, failures):
    # Hold the two calibration studies fixed. Spread the other dimensions over time.
    grid = list(product([8192, 16384, 32768], [8192, 16384, 32768],
                        [512, 1024, 2048, 4096, 8192]))
    random.Random(13013).shuffle(grid)
    order = [(16384, 16384, w) for w in [1024, 4096, 8192]] + [(32768, 32768, 4096)] + grid
    slots = sum(map(len, past.values()))
    unseen = [s for s in order if s not in past and failures.get(s, 0) < 2]
    if unseen and slots % 5 != 4:
        return min(unseen, key=lambda s: failures.get(s, 0))
    eligible = [s for s in past if failures.get(s, 0) < 2]
    if not eligible:
        return unseen[0] if unseen else None
    # Revisit anchors, then favor promising or inconclusive results for stability.
    for focus in [narrow, anchor]:
        if focus in eligible and len(past[focus]) < 2:
            return focus

    def priority(s):
        last = load(past[s][-1] / 'summary.json')
        gain, _, _, wins = last['evaluation']['saved']['original']
        return (len(past[s]), -(gain >= 3 and wins >= 7), -gain)
    return min(eligible, key=priority)


def publish(state):
    print(now(), state, flush=True)
    tmp = campaign / 'status.tmp'
    tmp.write_text(f'{now()} {state}\n')
    tmp.replace(campaign / 'status.txt')
    try:
        subprocess.run([os.environ['ANALYSIS_PYTHON'], '-B', 'progress.py', campaign],
                       check=True, timeout=60)
    except (subprocess.SubprocessError, OSError) as error:
        print(now(), 'Progress update failed', error, flush=True)


def main():
    failures = {}
    consecutive = 0
    next_start = time.time()
    while time.time() < deadline - 180:
        if (campaign / 'STOP').exists():
            publish('Stopped by request')
            return
        if time.time() < next_start:
            time.sleep(min(60, next_start - time.time()))
            continue
        past = history()
        shape = next_shape(past, failures)
        if shape is None:
            break
        try:
            require_idle()
        except (BlockingIOError, subprocess.SubprocessError) as exc:
            publish(str(exc))
            next_start = time.time() + 180
            continue
        stamp = datetime.now(timezone.utc)
        folder = campaign / stamp.strftime('study_%Y%m%d_%H%M%S')
        os.environ.pop('STUDY_PREDICTION', None)
        if shape not in past and len(past) >= 6:
            os.environ['STUDY_PREDICTION'] = json.dumps(predict(shape, past))
        next_start = time.time() + slot
        publish(f'Running {folder.name} on idle GPUs 0–7, shape {shape}')
        try:
            study(folder, shape, int(stamp.timestamp()) % 1000000000, deadline)
        except BlockingIOError as exc:
            publish(f'Interrupted by occupancy, exclude partial study. {exc}')
            next_start = time.time() + 180
            continue
        except Exception as exc:
            consecutive += 1
            failures[shape] = failures.get(shape, 0) + 1
            publish(f'Excluded {folder.name} after {exc!r}')
            if consecutive >= 3:
                publish('Stopped after three consecutive errors. Inspect the stage logs.')
                return
            continue
        consecutive = 0
        publish(f'Finished {folder.name}. Next slot at {datetime.fromtimestamp(next_start, timezone.utc)}')
    publish('Allocation window closed. No further launches.')


if __name__ == '__main__':
    main()
