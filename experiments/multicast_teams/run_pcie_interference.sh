#!/bin/bash
# Interleaved pairs: multimem role alone (H), then with PCIe load on all 8 GPUs (P).
OUT=results/2026-12-04/pcie_interference.jsonl
for repeat in 1 2 3; do
  for op in ag rs; do
    r=$(./bin/mcbench --gpus 0,1,2,3,4,5,6,7 --bytes $((1<<30)) --op $op --ctas 8 --iters 1600)
    echo "{\"pair\":$repeat,\"arm\":\"alone\",\"op\":\"$op\",\"mcbench\":$r}" >> $OUT
    ./bin/pcie_load --gpus 0,1,2,3,4,5,6,7 --seconds 9 > /tmp/claude-0/s/825874588830/scratchpad/pcie_$repeat_$op.json &
    loadPid=$!
    sleep 1.5
    r=$(./bin/mcbench --gpus 0,1,2,3,4,5,6,7 --bytes $((1<<30)) --op $op --ctas 8 --iters 1600)
    wait $loadPid
    echo "{\"pair\":$repeat,\"arm\":\"with_pcie\",\"op\":\"$op\",\"mcbench\":$r,\"pcie\":$(cat /tmp/claude-0/s/825874588830/scratchpad/pcie_$repeat_$op.json)}" >> $OUT
  done
done
