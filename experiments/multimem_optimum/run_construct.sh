#!/bin/bash
# Hyperarc tree construction on H100-box topologies; one JSON line per case.
P=/opt/sglang/bin/python
for spec in "2 100" "2 200" "4 100" "4 200"; do
  set -- $spec
  timeout 5400 $P hyper_trees.py --k $1 --n 8 --b $2 >> results/2026-12-04/construct.jsonl || echo "{\"k\":$1,\"b\":$2,\"status\":\"timeout_or_error\"}" >> results/2026-12-04/construct.jsonl
done
