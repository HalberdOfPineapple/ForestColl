#!/bin/bash
# Column generation on multi-box cases, ideal and measured costs.
P=/opt/sglang/bin/python
for cost in ideal measured; do
  for spec in "2 8 478 100" "2 8 478 200" "4 8 478 50" "4 8 478 100" "4 8 478 200" "2 16 478 100" "8 8 478 100"; do
    set -- $spec
    B=$3; [ $cost = measured ] && B=420
    b=$4; [ $cost = measured ] && b=$(/opt/sglang/bin/python -c "print(0.92*$4)")
    timeout 5400 $P colgen.py --k $1 --n $2 --B $B --b $b --cost $cost >> results/2026-12-04/colgen.jsonl || echo "{\"k\":$1,\"n\":$2,\"b\":$b,\"cost\":\"$cost\",\"status\":\"timeout_or_error\"}" >> results/2026-12-04/colgen.jsonl
  done
done
