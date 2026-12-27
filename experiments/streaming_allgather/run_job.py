"""Run one bounded shape study, releasing CUDA contexts between stages."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time
from statistics import median

from choices import read, select


def now():
    return datetime.now(timezone.utc).isoformat()


def available():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15)
    return {int(i): (u.strip(), mem.strip()) for i, u, mem in
            (line.split(',') for line in rows.splitlines())}


def require_idle():
    usage = available()
    if usage != {i: ('0', '0') for i in range(8)}:
        raise BlockingIOError(f'Waiting for GPUs 0–7. Current usage {usage}')
    return usage


def launch(folder, stage, deadline):
    # Each torchrun owns a new process group, so a timeout cannot kill unrelated work.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    args = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1',
            f'--master-port={port}', '--nproc-per-node=8', 'bench.py', str(folder), stage]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
               CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1')
    timeout = min(600, deadline - time.time() - 15)
    if timeout < 30:
        raise TimeoutError('Allocation ending')
    with open(folder / (stage + '.log'), 'x') as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except BaseException:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
    if code:
        raise RuntimeError(f'{stage} exited with {code}, see {folder}')


def compare(folder, stage):
    choices = json.loads((folder / 'choices.json').read_text())
    data = read(folder / (stage + '.jsonl'), set(map(tuple, choices.values())), 10)
    times = {label: data[tuple(config)] for label, config in choices.items()}
    contrasts = {}
    for label in ('original', 'matched', 'whole', 'sequential'):
        ratios = [100 * (1 - new / ref) for new, ref in zip(times['candidate'], times[label])]
        contrasts[label] = [median(ratios), min(ratios), max(ratios), sum(v > 0 for v in ratios)]
    return dict(ms={k: median(v) for k, v in times.items()}, saved=contrasts)


def study(folder, shape, seed, deadline):
    usage = require_idle()
    root = Path(os.environ['TK_ROOT'])
    source = root / 'kernels/parallel/ag_gemm/ag_gemm_h100.cu'
    job = dict(start=now(), host=platform.node(), shape=shape, seed=seed, usage=usage,
               python=sys.version, driver=subprocess.check_output(
                   ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines()[0],
               tk_revision=subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip(),
               hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [source, Path('bin/_C.so'), Path('bench.py'), Path('choices.py'), Path('build.py')]})
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'job.json').write_text(json.dumps(job, indent=2))
    prior = folder / 'prediction.json'
    if os.environ.get('STUDY_PREDICTION'):
        prior.write_text(os.environ['STUDY_PREDICTION'])
    launch(folder, 'search', deadline)
    choices = select(folder / 'search.jsonl')
    if prior.exists():
        choices['transfer'] = json.loads(prior.read_text())['config']
        choices['two'] = (2, 0, 1, 1)
    (folder / 'choices.json').write_text(json.dumps(choices, indent=2))
    print(now(), folder, choices, flush=True)
    require_idle()
    launch(folder, 'evaluation', deadline)
    result = dict(evaluation=compare(folder, 'evaluation'))
    gain, _, _, wins = result['evaluation']['saved']['original']
    if gain >= 3 and wins >= 9:
        require_idle()
        launch(folder, 'repeat', deadline)
        result['repeat'] = compare(folder, 'repeat')
    result['end'] = now()
    (folder / 'summary.json').write_text(json.dumps(result, indent=2))
    print(now(), result, flush=True)


if __name__ == '__main__':
    study(Path(sys.argv[1]), list(map(int, sys.argv[2:5])), int(sys.argv[5]), float(sys.argv[6]))
