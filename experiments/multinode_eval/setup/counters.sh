#!/usr/bin/env bash
# Snapshot the physical link counters of this server into <out_dir>/<label>_<host>.txt.
#   NVLink: nvidia-smi nvlink -gt d (data) and -gt r (raw), per GPU and link, cumulative KiB.
#   NIC:    port_xmit_data / port_rcv_data of every InfiniBand port, cumulative, in units of
#           4 bytes (the InfiniBand standard), plus the extended 64-bit counters if present.
# Run once per server on the host (not in the image), before and after a measured run:
#   srun --ntasks-per-node=1 --ntasks=<servers> bash setup/counters.sh <out_dir> <label>
set -u
OUT_DIR="$1"
LABEL="$2"
HOST="$(hostname -s)"
FILE="$OUT_DIR/${LABEL}_${HOST}.txt"
mkdir -p "$OUT_DIR"
{
    echo "# host=$HOST label=$LABEL utc_ns=$(date -u +%s%N)"
    echo "## nvlink data"
    nvidia-smi nvlink -gt d
    echo "## nvlink raw"
    nvidia-smi nvlink -gt r
    echo "## nic"
    for port_dir in /sys/class/infiniband/*/ports/*; do
        device="$(basename "$(dirname "$(dirname "$port_dir")")")"
        port="$(basename "$port_dir")"
        for counter in port_xmit_data port_rcv_data; do
            value="$(cat "$port_dir/counters/$counter" 2>/dev/null)"
            echo "$device $port $counter $value"
        done
        rate="$(cat "$port_dir/rate" 2>/dev/null)"
        echo "$device $port rate $rate"
    done
} > "$FILE" 2>&1
