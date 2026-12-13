#!/bin/bash
# Hyperarc tree construction, larger cases (SciPy max-flow).
P=/opt/sglang/bin/python
for spec in "4 8 100" "2 16 50" "2 16 100"; do
  set -- $spec
  timeout 7200 $P hyper_trees.py --k $1 --n $2 --b $3 >> results/2026-12-04/construct.jsonl || echo "{\"k\":$1,\"n\":$2,\"b\":$3,\"status\":\"timeout_or_error\"}" >> results/2026-12-04/construct.jsonl
done
