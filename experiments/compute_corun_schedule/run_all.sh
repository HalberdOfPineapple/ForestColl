#!/bin/bash
# Plan 05 GPU runs (profiles, then layer loop; 2 launches each), then the plan 06 plain-load follow-up.
cd "$(dirname "$0")"
mkdir -p results/2026-12-04
export XDG_CACHE_HOME=/ephemeral/root/cache
port=30010
for launch in 1 2; do
  for part in profile loop; do
    port=$((port+1))
    E5_PART=$part E5_LAUNCH=$launch timeout 1200 /opt/sglang/bin/torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port $port corun.py > results/2026-12-04/${part}_launch$launch.log 2>&1
    echo "$part launch $launch exit $?" >> results/2026-12-04/queue.log
  done
done
cd ../primitive_mixes && /opt/sglang/bin/python run_pairs.py placement_loads 32 > results/2026-12-04/run_loads.log 2>&1
echo "all done" >> ../compute_corun_schedule/results/2026-12-04/queue.log
