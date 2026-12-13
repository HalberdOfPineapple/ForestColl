"""Structured instances shaped like our topologies: root 0 is a GPU of domain A;
domains A = {0,1,2} and C = {3,4,5}. Hyperarcs: unicast arcs between random
pairs, and multicast hyperarcs whose head set is the issuer's whole domain
minus the issuer (the only multicast shape H100 NVLS offers). Does the cut
value ever exceed the fractional packing number?"""
import random

from fractional_check import fractionalPacking, minCut

RESULT_LINES = []
rng = random.Random(11)
domains = [[0, 1, 2], [3, 4, 5]]
domainOf = {node: index for index, domain in enumerate(domains) for node in domain}
nodeCount = 6
gaps = 0
total = 0
worst = (1.0, None)
for trial in range(1500):
    hyperarcs = []
    for _ in range(rng.randint(4, 9)):
        tail = rng.randrange(nodeCount)
        if rng.random() < 0.5:
            head = rng.choice([node for node in range(1, nodeCount) if node != tail])
            hyperarcs.append((tail, (head,)))
        else:
            team = tuple(node for node in domains[domainOf[tail]] if node != tail and node != 0)
            if team:
                hyperarcs.append((tail, team))
    cut = minCut(nodeCount, hyperarcs)
    if cut == 0:
        continue
    total += 1
    ratio = cut / fractionalPacking(nodeCount, hyperarcs)
    if ratio > 1 + 1e-6:
        gaps += 1
        if ratio > worst[0]:
            worst = (ratio, hyperarcs)
RESULT_LINES.append(f"domain-team instances: {gaps}/{total} have cut > fractional packing; worst {worst[0]:.3f} {worst[1]}")

open("results/2026-12-04/gap_scan_domains.txt", "w").write("\n".join(RESULT_LINES) + "\n")
print("\n".join(RESULT_LINES))
