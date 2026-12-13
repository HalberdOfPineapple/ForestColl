"""Larger test of the conjecture (domain-wide teams make the max-flow
conditions exact): 8 nodes in two domains of 4 (root 0 in the first),
unicast arcs and multicasts to the rest of the issuer's domain, 14-24
hyperarcs so that cut values reach 2-4. Also arbitrary multicasts on the same
node count for comparison. Writes results/2026-12-04/gap_scan_8_dense.json.
"""
import json
import random
import sys

from fractional_check import fractionalPacking, minCut

NODE_COUNT = 8
DOMAINS = [[0, 1, 2, 3], [4, 5, 6, 7]]
DOMAIN_OF = {node: index for index, domain in enumerate(DOMAINS) for node in domain}


def domainInstance(rng):
    hyperarcs = []
    for _ in range(rng.randint(14, 24)):
        tail = rng.randrange(NODE_COUNT)
        if rng.random() < 0.5:
            hyperarcs.append((tail, (rng.choice([node for node in range(1, NODE_COUNT) if node != tail]),)))
        else:
            hyperarcs.append((tail, tuple(node for node in DOMAINS[DOMAIN_OF[tail]] if node != tail and node != 0)))
    return hyperarcs


def arbitraryInstance(rng):
    hyperarcs = []
    for _ in range(rng.randint(14, 24)):
        tail = rng.randrange(NODE_COUNT)
        others = [node for node in range(1, NODE_COUNT) if node != tail]
        hyperarcs.append((tail, tuple(sorted(rng.sample(others, rng.randint(1, 3))))))
    return hyperarcs


def scan(generator, trials, seed):
    rng = random.Random(seed)
    total = 0
    gaps = []
    cutValues = {}
    for _ in range(trials):
        hyperarcs = generator(rng)
        cut = minCut(NODE_COUNT, hyperarcs)
        if cut == 0:
            continue
        total += 1
        cutValues[cut] = cutValues.get(cut, 0) + 1
        packing = fractionalPacking(NODE_COUNT, hyperarcs)
        if cut > packing + 1e-6:
            gaps.append({"ratio": cut / packing, "hyperarcs": hyperarcs})
    return total, gaps, cutValues


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    domainTotal, domainGaps, domainCuts = scan(domainInstance, trials, 31)
    arbitraryTotal, arbitraryGaps, arbitraryCuts = scan(arbitraryInstance, trials, 32)
    summary = {"domainInstances": domainTotal, "domainGaps": len(domainGaps), "domainCutValues": domainCuts,
               "domainWorst": max([g["ratio"] for g in domainGaps], default=1.0), "domainExamples": domainGaps[:3],
               "arbitraryInstances": arbitraryTotal, "arbitraryGaps": len(arbitraryGaps), "arbitraryCutValues": arbitraryCuts,
               "arbitraryWorst": max([g["ratio"] for g in arbitraryGaps], default=1.0)}
    json.dump(summary, open("results/2026-12-04/gap_scan_8_dense.json", "w"), indent=1)
    print(json.dumps({key: value for key, value in summary.items() if "Examples" not in key}))
