#!/bin/bash
# E3.3: NCCL AllReduce next to a GEMM at pinned CTA counts, NVLS and Ring.
export XDG_CACHE_HOME=/ephemeral/root/cache E4_PARTS=corun E4_ARMS=nccl NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING
mkdir -p results/2026-12-04/ctas_logs
port=29600
for repeat in 1 2; do
  for algo in NVLS Ring; do
    for ctas in $( [ $repeat = 1 ] && echo "2 4 8 16 32" || echo "32 16 8 4 2" ); do
      port=$((port+1))
      NCCL_ALGO=$algo NCCL_MIN_CTAS=$ctas NCCL_MAX_CTAS=$ctas E4_TAG="$algo,$ctas,$repeat" timeout 600 /opt/sglang/bin/torchrun --nproc-per-node 8 --master-addr 127.0.0.1 --master-port $port run_small.py > results/2026-12-04/ctas_logs/${algo}_${ctas}_r${repeat}.log 2>&1
      echo "$algo ctas=$ctas repeat=$repeat exit $?"
    done
  done
done
