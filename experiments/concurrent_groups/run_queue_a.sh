#!/bin/bash
# Plan 04 GPU runs, started after the plan 06 job has finished.
cd "$(dirname "$0")"
until ! pgrep -f "[r]un_pairs.py" > /dev/null; do sleep 5; done
/opt/sglang/bin/python run_groups.py > results/2026-12-04/groups.log 2>&1
export XDG_CACHE_HOME=/ephemeral/root/cache NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING
for r in 1 2; do
  timeout 900 /opt/sglang/bin/torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port 2991$r nccl_groups.py > results/2026-12-04/nccl_groups_r$r.log 2>&1
  echo "nccl_groups repeat $r exit $?" >> results/2026-12-04/groups.log
done
