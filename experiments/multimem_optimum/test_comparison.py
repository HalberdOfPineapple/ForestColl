"""Checks for the CPU-only AllReduce baseline comparison."""
from fractions import Fraction as Q
import random
import unittest

import networkx as nx

from multimem_optimal import System, optimize, verify
from run_comparison import SYSTEMS, integer_flow, replay_all_roots


class ComparisonTests(unittest.TestCase):
    def test_integer_flow_matches_networkx(self):
        rng = random.Random(3294)
        for _ in range(100):
            graph = nx.DiGraph()
            graph.add_nodes_from(range(10))
            for u in graph:
                for v in graph:
                    if u != v and rng.random() < 0.3:
                        graph.add_edge(u, v, capacity=rng.randrange(20))
            # As in the switch removal algorithm, missing capacities are infinite.
            graph.add_edge(0, 1)
            graph.add_edge(2, 9)
            graph[0][1].pop("capacity", None)
            graph[2][9].pop("capacity", None)
            self.assertEqual(integer_flow(graph, 0, 9), nx.maximum_flow_value(graph, 0, 9))

    def test_all_root_loads(self):
        for m, b in SYSTEMS:
            with self.subTest(servers=m, nic=b):
                plan = optimize(System(m, 8, 420, b))
                replay = replay_all_roots(plan["streams"], m, b)
                self.assertEqual(Q(replay["rate"]), verify(plan))
                loads = replay["wireBytesPerPayloadByte"]
                self.assertEqual(len(loads), 8*m)
                self.assertTrue(all(row == loads[0] for row in loads))
                self.assertEqual(Q(loads[0]["nic_out"])*verify(plan), b)

    def test_relative_shares(self):
        streams = optimize(System(2, 8, 420, 46))["streams"]
        original = replay_all_roots(streams, 2, 46)
        for stream in streams:
            stream["rate"] = str(Q(stream["rate"])*(11 if stream["phase"] == "broadcast" else 7))
        self.assertEqual(replay_all_roots(streams, 2, 46), original)
        streams[0]["rate"] = str(2*Q(streams[0]["rate"]))
        self.assertLess(replay_all_roots(streams, 2, 46)["GBps"], original["GBps"])

    def test_reject_incomplete_broadcast_and_double_reduction(self):
        for phase in ("broadcast", "reduction"):
            streams = optimize(System(4, 8, 420, 46))["streams"]
            steps = next(s["steps"] for s in streams if s["phase"] == phase)
            if phase == "broadcast":
                steps.pop()
            else:
                steps.insert(0, steps[0])
            with self.assertRaises(AssertionError):
                replay_all_roots(streams, 4, 46)


if __name__ == "__main__":
    unittest.main()
