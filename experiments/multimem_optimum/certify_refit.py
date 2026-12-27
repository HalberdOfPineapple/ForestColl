"""E1.12. Exact certificates for regular whole-server AllReduce.

Run python certify_refit.py results/YYYY-MM-DD/refit_certificates.jsonl.
Column entries are total wire bytes over all GPUs per root payload byte.
See README.md for the reduction from arbitrary trees to these columns.
"""
import json
import platform
import sys
from datetime import datetime, timezone
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path

import numpy
import scipy
from run_joint_pruning import COST, replay

ROOT = Path(__file__).resolve().parent
PORTS = ('nvl_out', 'nvl_in', 'nic_out', 'nic_in')


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def solve(matrix, rhs):
    """Small square system over the rationals. Skip singular bases."""
    rows = [list(map(Q, row)) + [Q(v)] for row, v in zip(matrix, rhs, strict=True)]
    for i in range(len(rows)):
        pivot = next((j for j in range(i, len(rows)) if rows[j][i]), None)
        if pivot is None:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for j, row in enumerate(rows):
            if i != j:
                rows[j] = [x - row[i]*y for x, y in zip(row, rows[i])]
    return [row[-1] for row in rows]


def tree_costs(m):
    # One copy per root, rotated over all 8m GPUs. Reverse only the paths,
    # since load-reduce has its own packet costs.
    c = {key: Q(str(value)).limit_denominator(10**6) for key, value in COST.items()}
    def local(outgoing, incoming):
        return (m*outgoing, m*incoming, m-1)
    plain = local(7*c['unicastOut'], 7*c['unicastIn'])
    network = (0, 0, 8*m-1)
    costs = {
        'B_switch': local(c['mcIssuerOut'] + 8*c['mcMemberOut'], 8*c['mcMemberIn']),
        'B_plain': plain, 'B_nic': network,
        'R_switch': local(8*c['lrMemberOut'] + c['lrIssuerOut'], c['lrIssuerIn'] + 8*c['lrMemberIn']),
        'R_plain': plain, 'R_nic': network,
    }
    for name, vector in costs.items():
        phase, kind = name.split('_')
        usage = replay(m, 'network' if kind == 'nic' else 'local',
                       'pruned' if kind == 'switch' else 'unpruned', phase == 'R')
        for port, value in zip(PORTS, (*vector, vector[2]), strict=True):
            assert abs(usage[port] - float(value)) < 1e-8
    return costs


def certify(costs, capacities):
    # Three aggregate budgets and equality of the broadcast and reduction rates.
    names = list(costs)
    columns = [(*costs[k], 1 if k.startswith('B') else -1) for k in names]
    objective = [int(k.startswith('B')) for k in names]
    for i in range(3):
        columns.append(tuple(int(i == j) for j in range(4)))
        objective.append(0)
    rhs = [*capacities, 0]
    for indices in combinations(range(len(columns)), 4):
        basis = [columns[j] for j in indices]
        rates = solve(zip(*basis), rhs)
        if rates is None or min(rates) < 0:
            continue
        prices = solve(basis, [objective[j] for j in indices])
        if any(dot(col, prices) < v for col, v in zip(columns, objective)):
            continue
        solution = dict(zip(indices, rates))
        tree_rates = [solution.get(j, Q(0)) for j in range(len(names))]
        speed = dot(tree_rates, objective[:len(names)])
        loads = [dot(row, tree_rates) for row in zip(*costs.values())]
        assert all(x <= y for x, y in zip(loads, capacities))
        assert sum(tree_rates) == 2*speed and speed > 0
        # A nonnegative price per port gives a lower bound on the cost of
        # any tree pair. Normalize so every pair costs at least one.
        port_prices = prices[:3]
        assert min(port_prices) >= 0
        minima = [min(dot(costs[k], port_prices) for k in names if k.startswith(phase))
                  for phase in ('B', 'R')]
        assert sum(minima) == 1 and dot(capacities, port_prices) == speed
        return dict(rate=str(speed), GBps=float(speed), prices=list(map(str, port_prices)),
                    phaseMinima=list(map(str, minima)), loads=list(map(str, loads)),
                    shares={k: str(v/speed) for k, v in zip(names, tree_rates)})
    raise RuntimeError('No primal and dual certificate found')


def main(path):
    env = dict(host=platform.node(), cpu=platform.machine(), python=platform.python_version(),
               numpy=numpy.__version__, scipy=scipy.__version__, gpu='none')
    start = datetime.now(timezone.utc).isoformat()
    rows = []
    for line in (ROOT/'results/2026-12-24/joint_pruning.jsonl').read_text().splitlines():
        record = json.loads(line)
        m = record['servers']
        speed = int(record['nicGbps'])
        capacities = [8*m*Q(str(record['capacities'][port])) for port in PORTS[:3]]
        assert record['capacities']['nic_in'] == record['capacities']['nic_out']
        costs = tree_costs(m)
        restricted = certify({k:v for k,v in costs.items() if 'plain' not in k}, capacities)
        full = certify(costs, capacities)
        prior = record['variants']['symmetric']['refit']['algBW']
        assert abs(restricted['GBps']-prior) < 1e-7
        assert abs(full['GBps']-record['integrated']) < 1e-7
        rows.append(dict(servers=m, nicGbps=speed, portOrder=PORTS[:3], capacities=capacities,
                         costs=costs, restricted=restricted, full=full, integrated=record['integrated'],
                         environment=env, startUTC=start, recordedUTC=datetime.now(timezone.utc).isoformat()))
        print(m, speed, restricted['GBps'], full['GBps'], full['shares'])
    assert len(rows) == 6
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as output:
        for row in rows:
            print(json.dumps(row, default=str), file=output)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
