#!/bin/bash
# Plan 06 follow-up, after the plan 05 queue.
cd "$(dirname "$0")"
until ! pgrep -f "[r]un_queue_b.sh" > /dev/null; do sleep 5; done
/opt/sglang/bin/python run_pairs.py placement_loads 32 > results/2026-12-04/run_loads.log 2>&1
