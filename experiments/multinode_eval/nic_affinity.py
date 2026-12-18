"""Pair every GPU of this server with its nearest InfiniBand NIC, from `nvidia-smi topo -m`.

Runs on the host with the system Python (standard library only). Writes JSON to stdout:
  host, nics: [{name, link_layer, rate, state, numa_node}], gpus: [{gpu, nic, path, numa_node}],
  ib_device_order (the order libibverbs lists devices, which MSCCL++ uses by default:
  local rank i -> i-th device), nic_for_gpu (space-separated, for perftest),
  mscclpp_hca_devices (comma-separated, for MSCCLPP_HCA_DEVICES), topo_m (the raw matrix).

Nearness, best first: PIX (same PCIe switch), PXB, PHB, NODE, SYS. Only NICs whose port 1 has
link layer InfiniBand and state ACTIVE are candidates. Two GPUs that would get the same NIC is
reported as an error in "problems", not silently resolved.
"""

import json
import os
import re
import socket
import subprocess
import sys

PATH_RANK = {"X": -1, "PIX": 0, "PXB": 1, "PHB": 2, "NODE": 3, "SYS": 4}
SYSFS_IB = "/sys/class/infiniband"


def readSysfs(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


def listNics():
    nics = []
    for name in sorted(os.listdir(SYSFS_IB)):
        port = os.path.join(SYSFS_IB, name, "ports", "1")
        nics.append({
            "name": name,
            "link_layer": readSysfs(os.path.join(port, "link_layer")),
            "rate": readSysfs(os.path.join(port, "rate")),
            "state": readSysfs(os.path.join(port, "state")),
            "numa_node": readSysfs(os.path.join(SYSFS_IB, name, "device", "numa_node")),
        })
    return nics


def ibDeviceOrder():
    """Device order as libibverbs reports it (ibv_devices), which MSCCL++ indexes by local rank."""
    try:
        out = subprocess.run(["ibv_devices"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    names = []
    for line in out.splitlines():
        fields = line.split()
        if fields and fields[0].startswith("mlx5"):
            names.append(fields[0])
    return names


def parseTopo(text):
    """Return (column names, {row name: {column name: path}}, {NICk: device name})."""
    # nvidia-smi underlines the header with terminal escape codes (ESC[4m ... ESC[0m); drop them,
    # or the first column name is not recognised and every column shifts by one.
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    header = lines[0].split()
    # Header ends with "CPU Affinity NUMA Affinity GPU NUMA ID"; keep only GPU/NIC columns.
    columns = [name for name in header if name.startswith(("GPU", "NIC")) and name[3:].isdigit()]
    matrix = {}
    legend = {}
    for line in lines[1:]:
        fields = line.split()
        if fields[0].startswith(("GPU", "NIC")) and fields[0][3:].isdigit():
            matrix[fields[0]] = dict(zip(columns, fields[1 : 1 + len(columns)]))
        elif fields[0].startswith("NIC") and fields[0].endswith(":"):
            legend[fields[0].rstrip(":")] = fields[1]
    return columns, matrix, legend


def main():
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=True).stdout
    columns, matrix, legend = parseTopo(topo)
    nics = listNics()
    usable = {n["name"] for n in nics if n["link_layer"] == "InfiniBand" and (n["state"] or "").endswith("ACTIVE")}
    numa_of = {n["name"]: n["numa_node"] for n in nics}
    gpus = []
    problems = []
    for row in sorted((r for r in matrix if r.startswith("GPU")), key=lambda r: int(r[3:])):
        candidates = []
        for column, path in matrix[row].items():
            if column.startswith("NIC") and legend.get(column) in usable and path in PATH_RANK:
                candidates.append((PATH_RANK[path], legend[column], path))
        if not candidates:
            problems.append(f"{row}: no usable InfiniBand NIC")
            continue
        best_rank, nic, path = min(candidates)
        gpus.append({"gpu": int(row[3:]), "nic": nic, "path": path, "numa_node": numa_of.get(nic)})
    chosen = [g["nic"] for g in gpus]
    if len(set(chosen)) != len(chosen):
        problems.append(f"two GPUs share a nearest NIC: {chosen}")
    json.dump({
        "host": socket.gethostname(),
        "nics": nics,
        "ib_device_order": ibDeviceOrder(),
        "gpus": gpus,
        "nic_for_gpu": " ".join(chosen),
        "mscclpp_hca_devices": ",".join(chosen),
        "problems": problems,
        "topo_m": topo,
    }, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
