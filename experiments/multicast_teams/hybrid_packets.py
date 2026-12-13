"""E3c packet anatomy: NVLink packet bytes per payload byte of the hybrid
AllReduce kernel, per packet type and direction, at a given unicast share.

Profiles one mcbench run under Nsight Systems with the packet metric set of
~/nccl/experiments/h100x4/nvls/common/nsys/nvlink_packets.config, keeps only
GPU-metric samples inside fusedAllReduceKernel, and divides by payload bytes
(number of fused kernels of that GPU x payload). Reuses the sqlite helpers of
nsys_link_bytes.py from that harness.

Usage: hybrid_packets.py <unicastPerMille> <output directory>
"""
import json
import os
import sqlite3
import subprocess
import sys

NVLS_COMMON = "/root/nccl/experiments/h100x4/nvls/common"
sys.path.insert(0, os.path.join(NVLS_COMMON, "scripts"))
from nsys_link_bytes import gpu_of_metric_type, metric_types  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAYLOAD = 1 << 30


KERNEL_PATTERN = "%fusedAllReduceKernel%"


def kernelIntervals(connection):
    """{GPU uuid: [(start, end)]} of the measured kernels (KERNEL_PATTERN)."""
    uuidOfDevice = {device: uuid for device, uuid in connection.execute("SELECT cuDevice, uuid FROM TARGET_INFO_GPU")}
    query = ("SELECT k.deviceId, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL AS k "
             "JOIN StringIds AS s ON s.id = k.shortName WHERE s.value LIKE ? ORDER BY k.start")
    result = {}
    for device, start, end in connection.execute(query, (KERNEL_PATTERN,)):
        result.setdefault(uuidOfDevice[device], []).append((start, end))
    return result


def main():
    global KERNEL_PATTERN
    perMille = int(sys.argv[1])
    outputDirectory = sys.argv[2]
    # optional third argument "ar": the concurrent-roles arm (two kernels per pass, 8 CTAs each)
    operation = sys.argv[3] if len(sys.argv) > 3 else "far"
    kernelsPerPass = 1
    ctas = "8"
    if operation == "ar":
        KERNEL_PATTERN = "%RoleKernel%"
        kernelsPerPass = 2
    os.makedirs(outputDirectory, exist_ok=True)
    report = os.path.join(outputDirectory, f"hybrid_f{perMille}" if operation == "far" else "concurrent_roles")
    command = ["nsys", "profile", "--force-overwrite=true", "--trace=cuda", "--gpu-metrics-devices=all",
               f"--gpu-metrics-set=file:{NVLS_COMMON}/nsys/nvlink_packets.config", "--gpu-metrics-frequency=10000",
               "-o", report, os.path.join(HERE, "bin", "mcbench"), "--gpus", "0,1,2,3,4,5,6,7", "--bytes", str(PAYLOAD),
               "--op", operation, "--ctas", ctas, "--threads", "512", "--iters", "300", "--warmup", "5",
               "--unicast-permille", str(perMille)]
    if not os.path.exists(report + ".sqlite"):
        subprocess.run(command, check=True, capture_output=True)
    if not os.path.exists(report + ".sqlite"):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", report + ".sqlite", report + ".nsys-rep"],
                   check=True, capture_output=True)
    connection = sqlite3.connect(report + ".sqlite")
    intervals = kernelIntervals(connection)
    # Kernels run back to back, so sum every sample between a GPU's first kernel start and last kernel
    # end in SQL (the per-interval helper is too slow for thousands of kernels).
    types = metric_types(connection)
    gpuOfType = gpu_of_metric_type(connection)
    sums = {}
    for (typeId, metricId), (direction, key) in types.items():
        uuid = gpuOfType[typeId]
        if uuid not in intervals:
            continue
        start = intervals[uuid][0][0]
        end = intervals[uuid][-1][1]
        value = connection.execute("SELECT SUM(value) FROM GPU_METRICS WHERE typeId = ? AND metricId = ? AND timestamp BETWEEN ? AND ?",
                                   (typeId, metricId, start, end)).fetchone()[0] or 0
        sums.setdefault(uuid, {}).setdefault(direction, {})[key] = sums.get(uuid, {}).get(direction, {}).get(key, 0) + value
    rows = {}
    for uuid, directions in sums.items():
        kernelCount = len(intervals.get(uuid, []))
        payloadBytes = kernelCount // kernelsPerPass * PAYLOAD
        rows[uuid] = {direction: {key: value / payloadBytes for key, value in keys.items()} for direction, keys in directions.items()}
        rows[uuid]["kernels"] = kernelCount
    with open(report + "_packets.json", "w") as output:
        json.dump(rows, output, indent=1)
    # median over GPUs of each packet type per direction
    keys = sorted({(direction, key) for row in rows.values() for direction in ("sent", "received") for key in row.get(direction, {})})
    summary = {}
    for direction, key in keys:
        values = sorted(row[direction][key] for row in rows.values() if key in row.get(direction, {}))
        summary[f"{direction}_{key}"] = round(values[len(values) // 2], 4)
    print(json.dumps({"operation": operation, "unicastPerMille": perMille, "gpus": len(rows), "medianPerPayloadByte": summary}))


if __name__ == "__main__":
    main()
