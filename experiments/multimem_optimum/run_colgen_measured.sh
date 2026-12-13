#!/bin/bash
# Column generation under measured costs (packet cost model), equal domains. CPU only.
cd "$(dirname "$0")"
out=results/2026-12-09/colgen_measured.jsonl
: > $out
py=/opt/sglang/bin/python
for args in "--k 2 --n 8 --b 46" "--k 2 --n 8 --b 92" "--k 4 --n 8 --b 92" "--k 2 --n 16 --b 92" "--k 4 --n 8 --b 46" "--k 8 --n 8 --b 92"; do
  timeout 1500 $py colgen.py $args --B 420 --cost measured | $py -c "import sys,json; d=json.load(sys.stdin); d.pop('trees',None); print(json.dumps(d))" >> $out
done
touch results/2026-12-09/colgen_measured.done
