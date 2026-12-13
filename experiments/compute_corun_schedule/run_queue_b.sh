#!/bin/bash
# Plan 05 GPU runs, started after the plan 04 queue has finished.
cd "$(dirname "$0")"
mkdir -p results/2026-12-04
until ! pgrep -f "[r]un_queue_a.sh" > /dev/null; do sleep 5; done
export XDG_CACHE_HOME=/ephemeral/root/cache
port=30010
for launch in 1 2; do
  for part in profile loop; do
    port=$((port+1))
    E5_PART=$part E5_LAUNCH=$launch timeout 1200 /opt/sglang/bin/torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port $port corun.py > results/2026-12-04/${part}_launch$launch.log 2>&1
    echo "$part launch $launch exit $?" >> results/2026-12-04/queue.log
  done
done
