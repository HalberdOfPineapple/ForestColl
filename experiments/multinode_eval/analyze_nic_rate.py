"""Parse the raw outputs of one E8.1 run (slurm/e8_1_nic_rate.sbatch) into summary.json.

Usage: python analyze_nic_rate.py <results/<date>/e8_1_job<id>>

All rates are GB/s (10^9 bytes per second) of payload per GPU per direction, the unit of algBW.
perftest reports Gb/s and is divided by 8. NCCL's sendrecv_perf algbw is already GB/s.
MSCCL++'s executor_test prints a time per run; the rate is the buffer size divided by that time
(its own "GB/s" column is GiB/s and is not used).

Output keys (an interface: do not rename):
  perftest: {label: {"rows": [{"bytes", "gbit_avg", "gbit_peak", "gbyte_avg"}], "side": ...}}
  perftest_latency: {label: [{"bytes", "t_typical_us", "t_avg_us", "t_p99_us"}]}
  nccl: {label: {"rank_rows": [{"bytes", "time_us", "algbw_gbyte"}], "net": [NCCL NET lines]}}
  mscclpp: {label: {"bytes", "time_us_per_rank": [...], "gbyte_per_s": slowest rank, "status"}}
  errors: [text]
"""

import json
import re
import sys
from pathlib import Path

SIZE_SUFFIX = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}


def numericRows(text, min_fields):
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < min_fields:
            continue
        try:
            rows.append([float(f) for f in fields[:min_fields]])
        except ValueError:
            continue
    return rows


def parsePerftestBw(path):
    # Columns: #bytes #iterations BW_peak[Gb/s] BW_average[Gb/s] MsgRate[Mpps]
    rows = []
    for size, _iters, peak, avg, _rate in numericRows(path.read_text(errors="replace"), 5):
        rows.append({"bytes": int(size), "gbit_peak": peak, "gbit_avg": avg, "gbyte_avg": avg / 8.0})
    return rows


def parsePerftestLat(path):
    # Columns: #bytes #iterations t_min t_max t_typical t_avg t_stdev 99% 99.9%  (usec)
    rows = []
    for fields in numericRows(path.read_text(errors="replace"), 9):
        rows.append({"bytes": int(fields[0]), "t_typical_us": fields[4], "t_avg_us": fields[5], "t_p99_us": fields[7]})
    return rows


def parseNccl(path):
    raw = path.read_text(errors="replace")
    # With NCCL_DEBUG=INFO, log lines are printed in the middle of a result row: remove them and
    # their newline, so each row is whole again.
    text = re.sub(r"[A-Za-z][\w.-]*:\d+:\d+ \[\d+\] NCCL (?:INFO|WARN)[^\n]*\n", "", raw)
    rows = []
    for line in text.splitlines():
        fields = line.split()
        # size count type redop root | time algbw busbw #wrong (out-of-place) | the same (in-place)
        if len(fields) >= 12 and fields[0].isdigit() and fields[2] in ("float", "half", "int8", "bfloat16"):
            rows.append({
                "bytes": int(fields[0]),
                "time_us": float(fields[5]),
                "algbw_gbyte": float(fields[6]),
                "busbw_gbyte": float(fields[7]),
                "inplace_time_us": float(fields[9]),
                "inplace_algbw_gbyte": float(fields[10]),
            })
        elif len(fields) >= 5 and fields[0].isdigit() and fields[2] in ("float", "half", "int8", "bfloat16"):
            rows.append({"bytes": int(fields[0]), "unparsed_row": line.strip()})
    net = [line.strip() for line in raw.splitlines() if "NET/IB" in line and ("Using" in line or "GPU Direct" in line or "GDR" in line)]
    return {"rank_rows": rows, "net": net[:40]}


def parseMscclpp(path, size_bytes):
    text = path.read_text(errors="replace")
    times = [float(m.group(1)) for m in re.finditer(r"Execution time: ([0-9.]+) us", text)]
    status = "ok"
    if "Fatal Python error" in text or "Assertion" in text:
        status = "failed"
    elif not times:
        status = "no_result"
    slowest = max(times) if times else None
    devices = sorted(set(re.findall(r"IBConnection via (\S+)", text)))
    return {
        "bytes": size_bytes,
        "time_us_per_rank": times,
        "gbyte_per_s": size_bytes / (slowest * 1e3) if slowest else None,
        "status": status,
        "ib_devices": devices,
    }


def main():
    run_dir = Path(sys.argv[1])
    summary = {"run_dir": str(run_dir), "perftest": {}, "perftest_latency": {}, "nccl": {}, "mscclpp": {}, "errors": []}
    for path in sorted(run_dir.glob("perftest_*_client.txt")):
        label = path.name[len("perftest_") : -len("_client.txt")]
        if "_lat_" in label:
            summary["perftest_latency"][label] = parsePerftestLat(path)
            continue
        rows = parsePerftestBw(path)
        side = "client"
        if not rows:
            server = run_dir / f"perftest_{label}_server.txt"
            if server.exists():
                rows = parsePerftestBw(server)
                side = "server"
        summary["perftest"][label] = {"rows": rows, "side": side}
        if not rows:
            tail = path.read_text(errors="replace").strip().splitlines()[-3:]
            summary["errors"].append(f"perftest {label}: no result: {' | '.join(tail)}")
    for path in sorted(run_dir.glob("nccl_*.txt")):
        summary["nccl"][path.stem[len("nccl_") :]] = parseNccl(path)
    for path in sorted(run_dir.glob("mscclpp_*.txt")):
        match = re.match(r"mscclpp_(.+)_([0-9]+)([KMG])$", path.stem)
        if not match:
            continue
        size_bytes = int(match.group(2)) * SIZE_SUFFIX[match.group(3)]
        result = parseMscclpp(path, size_bytes)
        summary["mscclpp"][f"{match.group(1)}_{match.group(2)}{match.group(3)}"] = result
        if result["status"] != "ok":
            summary["errors"].append(f"mscclpp {path.stem}: {result['status']}")
    out = run_dir / "summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
