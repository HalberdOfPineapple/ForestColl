"""E1.13. Reproduce and verify certificates in a new output directory, CPU only."""
from datetime import datetime, timezone
from fractions import Fraction as Q
import json
from pathlib import Path
import platform
import sys

import numpy
import scipy

from multimem_optimal import PHASES, System, audit, optimize, verify, solve_graph, verify_graph

HERE = Path(__file__).resolve().parent


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(host=platform.node(), cpu=platform.machine(), python=platform.python_version(),
               numpy=numpy.__version__, scipy=scipy.__version__, gpu="none")
    start = datetime.now(timezone.utc).isoformat()
    records = []

    def save(name, result, check, source=None):
        path = folder / (name + ".json")
        path.write_text(json.dumps(result, indent=2) + "\n")
        rate = check(json.loads(path.read_text()))
        records.append(dict(file=path.name, source=source, exact=str(rate), rate=float(rate),
                            recordedUTC=datetime.now(timezone.utc).isoformat()))

    inputs = HERE/'results/2026-12-09/schedules'
    for b in (46, 92):
        path = inputs/f"optimum_measured_k2_n8_b{b}.json"
        original = json.loads(path.read_text(), parse_float=str)
        checked = audit(original)
        save(f"audit_b{b}", checked, verify, str(path.relative_to(HERE)))
        print(path.name, "original trees sufficient", checked["audit"]["originalTreesSuffice"])
    prior = HERE/'results/2026-12-27/refit_certificates.jsonl'
    for row in map(json.loads, prior.read_text().splitlines()):
        m = row["servers"]
        b = row["nicGbps"]*92//800
        model = System(m, 8, 420, b)
        for collective in PHASES:
            result = optimize(model, collective)
            save(f"{collective}_m{m}_b{b}", result, verify)
            if collective == "allreduce" and Q(result["rate"]) != Q(row["full"]["rate"]):
                raise ValueError("does not match E1.12")
        print(m, b, [round(r["rate"], 6) for r in records[-len(PHASES):]])
    graph = json.loads((HERE/'five_node_broadcast.json').read_text())
    save("five_node", solve_graph(graph), verify_graph, "five_node_broadcast.json")
    summary = dict(startUTC=start, environment=env, records=records)
    (folder/'index.json').write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
