"""CPU-only tests: python -m unittest -v test_multimem_optimal."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import unittest

from scipy.optimize import linprog

from exact_packing import dot, pack, solve_graph, verify_graph
from multimem_optimal import PHASES, System, audit, optimize, replay, verify

HERE = Path(__file__).resolve().parent


class BroadcastTests(unittest.TestCase):
    def test_cut_gap(self):
        graph = json.loads((HERE/'five_node_broadcast.json').read_text())
        result = solve_graph(graph)
        self.assertEqual(verify_graph(result), Q(3, 2))
        # An unused delivery can invalidate a seemingly valid upper bound.
        result['model']['operations'].append(dict(sender=0, receivers=[1,2,3,4], cost={'C':1}))
        with self.assertRaisesRegex(ValueError, "cheaper"):
            verify_graph(result)
        self.assertEqual(verify_graph(solve_graph(graph)), Q(5, 2))

    def test_shared_resource(self):
        graph = dict(nodes=3, source=0, resources={'port':60}, operations=[
            dict(sender=0, receivers=[i], cost={'port':1}) for i in [1,2]])
        self.assertEqual(verify_graph(solve_graph(graph)), 30)
        graph['operations'].append(dict(sender=0, receivers=[1,2], cost={'port':1}))
        result = solve_graph(graph)
        self.assertEqual(verify_graph(result), 60)
        result['streams'][0]['rate'] = '61'
        with self.assertRaisesRegex(ValueError, 'capacity'):
            verify_graph(result)

    def test_unreachable_and_relay(self):
        graph = dict(nodes=4, source=2, resources={'a':3}, operations=[
            dict(sender=2, receivers=[1], cost={'a':1}),
            dict(sender=1, receivers=[0], cost={'a':1})])
        self.assertEqual(verify_graph(solve_graph(graph)), 0)
        graph['targets'] = [0]
        result = solve_graph(graph)
        self.assertEqual(verify_graph(result), Q(3,2))
        result['streams'][0]['steps'].reverse()
        with self.assertRaisesRegex(ValueError, 'sender'):
            verify_graph(result)

    def test_simplex_against_scipy(self):
        rng = random.Random(720)
        for _ in range(40):
            caps = [rng.randrange(8) for _ in range(4)]
            columns = [[rng.randrange(6) for _ in caps] for _ in range(10)]
            columns = [c for c in columns if any(c)]
            rates, prices = pack(caps, columns)
            self.assertEqual(sum(rates), dot(caps, prices))
            self.assertTrue(all(dot(prices,c) >= 1 for c in columns))
            numerical = linprog([-1]*len(columns), list(zip(*columns)), caps)
            self.assertAlmostEqual(sum(rates), -numerical.fun)


class ScheduleTests(unittest.TestCase):
    def test_single_source(self):
        for m, n, b, model in product([1,2,4], [2,3,8], [1,46,92,600], ['ideal','measured']):
            s = System(m,n,420,b,model)
            local = Q(420) if model=='ideal' else Q(42000,114)
            expected = local+b if m==1 else min(local+b,n*b)
            self.assertEqual(verify(optimize(s, 'broadcast', root=m*n-1)),expected)

    def test_all_collectives(self):
        for collective, model, b in product(PHASES, ['ideal','measured'], [0,46]):
            system = System(1 if b==0 else 2,8,420,b,model)
            plan = optimize(system, collective)
            self.assertGreater(verify(json.loads(json.dumps(plan))),0)

    def test_analytic_ideal(self):
        for m, n, b in product([2,4,8], [3,8], [10,50,100,500]):
            N = m*n
            closed = min(Q(N*b,2*(m-1)), Q(N*(2*(n-1)*478+(n+1)*b),2*(n+1)*(N-1)))
            self.assertEqual(verify(optimize(System(m,n,478,b,'ideal'))),closed)

    def test_prior_certificates(self):
        with (HERE/'results/2026-12-27/refit_certificates.jsonl').open() as records:
            for row in map(json.loads, records):
                system = System(row['servers'],8,420,row['nicGbps']*Q(92,800))
                self.assertEqual(verify(optimize(system)),Q(row['full']['rate']))

    def test_individual_ports_by_explicit_rotation(self):
        s = System(2,8,420,46)
        plan = optimize(s)
        loads = [[Q(0)]*4 for _ in range(s.N)]
        for root in range(s.N):
            def shift(g):
                return ((g//s.n+root//s.n)%s.m)*s.n + (g+root)%s.n
            for stream in plan['streams']:
                steps = [[op,*map(shift,ids)] for op,*ids in stream['steps']]
                use = replay(s,stream['phase'],steps,root)
                for gpu, cost in enumerate(use):
                    for p,v in enumerate(cost):
                        loads[gpu][p] += Q(stream['rate'])*v/s.N
        self.assertEqual(loads, [[420,420,46,46]]*16)

    def test_bad_witness(self):
        result = optimize(System(2,8,420,46))
        for key, value in [('prices',['0','0','0']),('rate','1000'),('rotate',False)]:
            copy = deepcopy(result)
            copy[key] = value
            with self.assertRaises(ValueError):
                verify(copy)
        result['model']['B'] = '419'
        with self.assertRaisesRegex(ValueError,'overload'):
            verify(result)

    def test_invalid_operations(self):
        s = System(2,2,420,46)
        for phase, steps in [
            ('broadcast',[['nvlink',0,2]]),
            ('broadcast',[['nic',1,2]]),
            ('broadcast',[['multicast',0]]),
            ('reduction',[['load_reduce',0],['load_reduce',0]]),
            ('reduction',[['nic',0,2],['nic',2,0]]),
        ]:
            with self.assertRaises(ValueError):
                replay(s,phase,steps)

    def test_legacy_refit_and_fallback(self):
        path = HERE/'results/2026-12-09/schedules/optimum_measured_k2_n8_b46.json'
        record = json.loads(path.read_text(),parse_float=str)
        full = audit(record)
        self.assertTrue(full['audit']['originalTreesSuffice'])
        self.assertFalse(full['audit']['originalSharesExact'])
        self.assertEqual(verify(full), Q(56465216,197523))
        record['trees'] = [t for t in record['trees'] if t['tree']['hyperarcs']]
        for t in record['trees']:
            t['shareOfRootRate'] = 1
        other = audit(record)
        self.assertFalse(other['audit']['originalTreesSuffice'])
        self.assertLess(Q(other['audit']['bestRateOnOriginalTrees']), verify(other))
        record['trees'][0]['tree']['unicast'] = []
        with self.assertRaises(ValueError):
            audit(record)


if __name__ == '__main__':
    unittest.main()
