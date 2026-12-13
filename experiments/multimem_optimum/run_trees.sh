#!/bin/bash
# Store the trees of the constructed schedules (plan addition of 2026-12-09). CPU only.
cd "$(dirname "$0")"
out=results/2026-12-09
py=/opt/sglang/bin/python
$py colgen.py --k 2 --n 8 --b 50  > $out/trees_ideal_k2_n8_b50.json
$py colgen.py --k 2 --n 8 --b 100 > $out/trees_ideal_k2_n8_b100.json
$py colgen.py --k 2 --n 8 --B 420 --b 92 --cost measured > $out/trees_measured_k2_n8_b92.json
$py colgen.py --k 2 --n 16 --b 100 > $out/trees_ideal_k2_n16_b100.json
$py colgen.py --k 4 --n 8 --b 100 > $out/trees_ideal_k4_n8_b100.json
$py general_colgen.py h100_box_plus_7gpu_box_b50 > $out/trees_ideal_8plus7_b50.json
echo done $(date -u +%H:%M:%S) > $out/run_trees.done
