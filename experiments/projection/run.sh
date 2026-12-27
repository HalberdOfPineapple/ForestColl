#!/bin/bash
set -eu
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo 'GPUs occupied, skipping'
    exit 1
fi
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec timeout 240 torchrun --master-addr=127.0.0.1 --master-port=29615 --nproc-per-node=8 bench.py "$@"
