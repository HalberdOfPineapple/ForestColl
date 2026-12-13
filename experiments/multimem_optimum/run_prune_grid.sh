#!/bin/bash
# ForestColl + pruning on H100-box topologies; one JSON line per case.
P=/opt/sglang/bin/python
OUT=results/2026-12-04/prune.jsonl
for spec in "2 50 1" "2 100 1" "2 200 1" "2 50 0" "2 100 0" "4 50 1" "4 100 1" "4 200 1" "2 25 1" "4 25 1"; do
  set -- $spec
  if [ "$3" = "0" ]; then fk=""; else fk="--fixed-k $3"; fi
  timeout 3000 $P forestcoll_prune.py --k $1 --n 8 --B 478 --b $2 $fk >> $OUT || echo "{\"k\":$1,\"b\":$2,\"fixedK\":\"$3\",\"status\":\"timeout_or_error\"}" >> $OUT
done
