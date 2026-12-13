"""Link data and raw counters (GPU 0) around one mcbench run per arm: used for the
concurrent-roles comparison (arms ar, far) and single roles (ag, rs). Edit the arm list below."""
import json, re, subprocess, sys
def read(kind):
    text = subprocess.run(["nvidia-smi", "nvlink", "-gt", kind], capture_output=True, text=True).stdout
    totals = {}; gpu = None
    for line in text.splitlines():
        m = re.match(r"GPU (\d+):", line)
        if m: gpu = int(m.group(1)); totals[gpu] = [0, 0]; continue
        c = re.search(r"(Tx|Rx): (\d+) KiB", line)
        if c and gpu is not None: totals[gpu][0 if c.group(1) == "Tx" else 1] += int(c.group(2))
    return totals
for op, ctas in (("ag", 8), ("rs", 8)):
    d0, r0 = read("d"), read("r")
    out = subprocess.run(["./bin/mcbench", "--gpus", "0,1,2,3,4,5,6,7", "--bytes", str(1 << 30), "--op", op, "--ctas", str(ctas), "--iters", "1500", "--warmup", "5"], capture_output=True, text=True).stdout
    res = json.loads(out.strip().splitlines()[-1])
    d1, r1 = read("d"), read("r")
    payloadKiB = 1505 * res["payloadBytes"] / 1024
    g = 0
    print(op, ctas, res["algBandwidthGBs"], "per payload byte GPU0: data tx %.3f rx %.3f raw tx %.3f rx %.3f" % tuple(
        (x1 - x0) / payloadKiB for x0, x1 in ((d0[g][0], d1[g][0]), (d0[g][1], d1[g][1]), (r0[g][0], r1[g][0]), (r0[g][1], r1[g][1]))))
