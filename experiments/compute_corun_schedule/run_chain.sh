#!/bin/bash
# Plan 05 E5.4 GPU runs: profiles then loops, 2 launches each.
cd "$(dirname "$0")"
mkdir -p results/2026-12-05
export XDG_CACHE_HOME=/ephemeral/root/cache
port=30030
for launch in 1 2; do
  for part in profile loop; do
    port=$((port+1))
    E5_PART=$part E5_LAUNCH=$launch timeout 1500 /opt/sglang/bin/torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port $port corun2.py > results/2026-12-05/chain_${part}_launch$launch.log 2>&1
    echo "$(date -u +%H:%M:%S) $part launch $launch exit $?" >> results/2026-12-05/chain_queue.log
  done
done
