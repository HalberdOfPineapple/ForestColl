"""Compare ForestColl + pruning (results/prune.jsonl) with the LP optimum (results/grid.jsonl)."""
import json
lp = {}
for line in open('results/2026-12-04/grid.jsonl'):
    d = json.loads(line)
    if d['family'] == 'h100_box' and d['fabric'] == 'full':
        lp[(d['k'], d['b'], d['collective'], d['semantics'])] = d['timePerByte']
print(f"{'k':>2}{'b':>6}{'fixK':>5}{'trees':>6} | {'FC sched':>9}{'LP none':>8} | {'seq h100':>9}{'ovl ideal':>10}{'ovl h100':>9} | {'LP h100':>8}{'LP selfx':>9} | {'ovl/LP h100':>11}")
for line in open('results/2026-12-04/prune.jsonl'):
    d = json.loads(line)
    if 'forestcoll' not in d:
        print(d)
        continue
    k, b = d['k'], float(d['b'])
    print(f"{k:>2}{b:>6.0f}{str(d['fixedK']):>5}{d['treesPerRoot']:>6} | {d['forestcoll']*1e3:>9.3f}{lp[(k,b,'allreduce','none')]*1e3:>8.3f} | "
          f"{d['pruned_sequential_h100']*1e3:>9.3f}{d['pruned_overlapped_ideal']*1e3:>10.3f}{d['pruned_overlapped_h100']*1e3:>9.3f} | "
          f"{lp[(k,b,'allreduce','h100')]*1e3:>8.3f}{lp[(k,b,'allreduce','self_excluding')]*1e3:>9.3f} | {d['pruned_overlapped_h100']/lp[(k,b,'allreduce','h100')]:>11.3f}")
