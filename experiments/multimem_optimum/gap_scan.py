"""How often, and by how much, the cut value exceeds the fractional packing
number on random small multicast-hyperarc instances. Also a structured family:
'domain' hyperarcs (head set = all other nodes of a domain) plus unicast arcs."""
import random
import sys

from fractional_check import fractionalPacking, minCut
from packing_bruteforce import randomInstance

RESULT_LINES = []
rng = random.Random(7)
worst = (1.0, None)
gaps = 0
total = 0
for trial in range(3000):
    nodeCount = rng.choice([4, 5])
    hyperarcs = randomInstance(rng, nodeCount, rng.randint(4, 8), 3)
    cut = minCut(nodeCount, hyperarcs)
    if cut == 0:
        continue
    total += 1
    packing = fractionalPacking(nodeCount, hyperarcs)
    ratio = cut / packing
    if ratio > 1 + 1e-6:
        gaps += 1
        if ratio > worst[0]:
            worst = (ratio, hyperarcs)
RESULT_LINES.append(f"random multicast hyperarcs: {gaps}/{total} instances have cut > fractional packing; worst ratio {worst[0]:.3f} {worst[1]}")

# Structured: root 0 plus two 'domains' {1,2} and {3,4}; every node has unicast arcs to random others;
# multicast hyperarcs only to the whole rest of the issuer's domain (plus root domain {0}).
domains = [[0], [1, 2], [3, 4]]
domainOf = {node: index for index, domain in enumerate(domains) for node in domain}
gaps = 0
total = 0
for trial in range(3000):
    hyperarcs = []
    for _ in range(rng.randint(3, 8)):
        if rng.random() < 0.5:
            tail = rng.randrange(5)
            head = rng.choice([node for node in range(1, 5) if node != tail])
            hyperarcs.append((tail, (head,)))
        else:
            tail = rng.randrange(1, 5)
            team = tuple(node for node in domains[domainOf[tail]] if node != tail)
            if team:
                hyperarcs.append((tail, team))
    cut = minCut(5, hyperarcs)
    if cut == 0:
        continue
    total += 1
    if cut / fractionalPacking(5, hyperarcs) > 1 + 1e-6:
        gaps += 1
RESULT_LINES.append(f"domain-structured (teams of 2): {gaps}/{total} instances have a gap")

open("results/2026-12-04/gap_scan.txt", "w").write("\n".join(RESULT_LINES) + "\n")
print("\n".join(RESULT_LINES))
