"""Replay the four fixed assignments and denser original sweep on an allocation."""
import json
from pathlib import Path
import sys
from statistics import median
import hashlib
import subprocess
import os
import platform

from choices import read
from run_job import launch, now, require_idle

folder = Path(sys.argv[1])
deadline = float(sys.argv[2])
p = Path('results/2026-12-22/narrow/job.json')
job = json.loads(p.read_text())
root = Path(os.environ['TK_ROOT'])
source = root / 'kernels/parallel/ag_gemm/ag_gemm_h100.cu'
for path in (source, Path('bench.py'), Path('choices.py'), Path('build.py')):
    if hashlib.sha256(path.read_bytes()).hexdigest() != job['hashes'][path.name]:
        raise ValueError(f'Implementation changed since initial study: {path}')
job.update(start=now(), host=platform.node(), python=sys.version, seed=13700, usage=require_idle(),
           driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                           '--format=csv,noheader'], text=True).splitlines()[0],
           tk_revision=subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip())
job['hashes']['_C.so'] = hashlib.sha256(Path('bin/_C.so').read_bytes()).hexdigest()
folder.mkdir(parents=True, exist_ok=False)
(folder / 'job.json').write_text(json.dumps(job, indent=2))
grid = {f'original_{n}': [n, 0, 1, 1] for n in [*range(1, 17), 24, 32, 48, 64]}
grid.update({f'parts{p}_groups{g}': [4, 3, p, g] for p in [1, 4] for g in [1, 4]})
(folder / 'choices.json').write_text(json.dumps(grid, indent=2))
launch(folder, 'evaluation', deadline)
data = read(folder / 'evaluation.jsonl', list(grid.values()), 10)
print({key: round(median(values), 4) for key, values in data.items()})
