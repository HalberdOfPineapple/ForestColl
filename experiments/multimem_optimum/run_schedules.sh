#!/bin/bash
# Trees for the schedules of every section (plan addition of 2026-12-09, second). CPU only.
cd "$(dirname "$0")"
out=results/2026-12-09/schedules
py=/opt/sglang/bin/python
log=$out/run.log
$py export_schedules.py hierarchical >> $log 2>&1
$py export_schedules.py forestcoll >> $log 2>&1
run() { name=$1; shift; timeout 900 $py colgen.py "$@" > $out/$name.json 2>> $log; echo "$(date -u +%H:%M:%S) $name exit $?" >> $log; }
run optimum_k1_n8_b50        --k 1 --n 8 --b 0
run forestcollopt_k1_n8_b50  --k 1 --n 8 --b 0 --no-multimem
for b in 25 50 100; do
  run optimum_k2_n8_b$b       --k 2 --n 8 --b $b
  run forestcollopt_k2_n8_b$b --k 2 --n 8 --b $b --no-multimem
done
for b in 46 92; do
  run optimum_measured_k2_n8_b$b       --k 2 --n 8 --B 420 --b $b --cost measured
  run forestcollopt_measured_k2_n8_b$b --k 2 --n 8 --B 420 --b $b --cost measured --no-multimem
done
for b in 100; do
  run optimum_k4_n8_b$b       --k 4 --n 8 --b $b
  run forestcollopt_k4_n8_b$b --k 4 --n 8 --b $b --no-multimem
done
$py export_schedules.py greedy >> $log 2>&1
timeout 900 $py general_colgen.py h100_box_with_two_nicless_gpus > $out/optimum_nicless.json 2>> $log; echo "$(date -u +%H:%M:%S) nicless exit $?" >> $log
echo "$(date -u +%H:%M:%S) all done" >> $log
touch $out/run.done
