"""Larger test of the conjecture: with multicast hyperarcs that cover the rest
of the issuer's domain (plus arbitrary unicast arcs), the cut value equals the
fractional packing number of spanning out-arborescences.

7 nodes, root 0. Domains {0,1,2}, {3,4,5}, {6} (node 6 has no multicast).
Compared with arbitrary multicast hyperarcs on the same node count.
Writes results/2026-12-04/gap_scan_large.json.
"""
import json
import random
import sys

from fractional_check import fractionalPacking, minCut

NODE_COUNT = 7
DOMAINS = [[0, 1, 2], [3, 4, 5], [6]]
DOMAIN_OF = {node: index for index, domain in enumerate(DOMAINS) for node in domain}


def domainInstance(rng):
    hyperarcs = []
    for _ in range(rng.randint(6, 11)):
        tail = rng.randrange(NODE_COUNT)
        if rng.random() < 0.55:
            head = rng.choice([node for node in range(1, NODE_COUNT) if node != tail])
            hyperarcs.append((tail, (head,)))
        else:
            team = tuple(node for node in DOMAINS[DOMAIN_OF[tail]] if node != tail and node != 0)
            hyperarcs.append((tail, team) if team else (tail, (rng.choice([n for n in range(1, NODE_COUNT) if n != tail]),)))
    return hyperarcs


def arbitraryInstance(rng):
    hyperarcs = []
    for _ in range(rng.randint(6, 11)):
        tail = rng.randrange(NODE_COUNT)
        others = [node for node in range(1, NODE_COUNT) if node != tail]
        hyperarcs.append((tail, tuple(sorted(rng.sample(others, rng.randint(1, 3))))))
    return hyperarcs


def scan(generator, trials, seed):
    rng = random.Random(seed)
    total = 0
    gaps = []
    for _ in range(trials):
        hyperarcs = generator(rng)
        cut = minCut(NODE_COUNT, hyperarcs)
        if cut == 0:
            continue
        total += 1
        packing = fractionalPacking(NODE_COUNT, hyperarcs)
        if cut > packing + 1e-6:
            gaps.append({"ratio": cut / packing, "hyperarcs": hyperarcs})
    return total, gaps


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    domainTotal, domainGaps = scan(domainInstance, trials, 21)
    arbitraryTotal, arbitraryGaps = scan(arbitraryInstance, trials, 22)
    summary = {"domainInstances": domainTotal, "domainGaps": len(domainGaps), "domainWorst": max([g["ratio"] for g in domainGaps], default=1.0),
               "domainExamples": domainGaps[:3],
               "arbitraryInstances": arbitraryTotal, "arbitraryGaps": len(arbitraryGaps),
               "arbitraryWorst": max([g["ratio"] for g in arbitraryGaps], default=1.0)}
    json.dump(summary, open("results/2026-12-04/gap_scan_large.json", "w"), indent=1)
    print(json.dumps({key: value for key, value in summary.items() if key != "domainExamples"}))
