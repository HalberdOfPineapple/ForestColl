"""Report what GPU-to-NIC (RDMA) registration this node supports. Run inside the image, one
process per node. MSCCL++ registers cuMem-allocated buffers (needed for multicast) with the
NIC only through DMA-BUF, which needs both a GPU that reports DMA_BUF_SUPPORTED and a
libibverbs with ibv_reg_dmabuf_mr. Plain cudaMalloc buffers can instead use nvidia_peermem.
Prints one JSON object.
"""
import ctypes
import json
import socket

from cuda.bindings import driver


def check(result):
    """cuda-bindings return (error,), (error, value) or (error, value, ...)."""
    error = result[0]
    if error != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {error}")
    if len(result) == 1:
        return None
    if len(result) == 2:
        return result[1]
    return result[1:]


def gpuAttributes():
    check(driver.cuInit(0))
    count = check(driver.cuDeviceGetCount())
    rows = []
    for ordinal in range(count):
        device = check(driver.cuDeviceGet(ordinal))
        name = check(driver.cuDeviceGetName(64, device)).split(b"\0")[0].decode()
        def attribute(which):
            return check(driver.cuDeviceGetAttribute(which, device))
        rows.append({
            "gpu": ordinal,
            "name": name,
            "dmaBufSupported": attribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED),
            "multicastSupported": attribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED),
            "gpuDirectRdmaSupported": attribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED),
            # Needed for peermem on cuMem (multicast-capable) memory: allocFlags.gpuDirectRDMACapable.
            "gpuDirectRdmaWithVmmSupported": attribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED),
        })
    return rows


def verbsHasDmabuf():
    try:
        library = ctypes.CDLL("libibverbs.so.1")
    except OSError as error:
        return f"libibverbs.so.1 not loadable: {error}"
    return hasattr(library, "ibv_reg_dmabuf_mr")


def readFile(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError as error:
        return f"unreadable: {error}"


def loadedModules():
    text = readFile("/proc/modules")
    names = [line.split()[0] for line in text.splitlines() if line]
    return sorted(name for name in names if name.startswith(("nvidia", "ib_", "mlx5", "rdma")))


if __name__ == "__main__":
    print(json.dumps({
        "host": socket.gethostname(),
        "driverVersionText": readFile("/proc/driver/nvidia/version"),
        "kernelModules": loadedModules(),
        "libibverbsHasRegDmabufMr": verbsHasDmabuf(),
        "gpus": gpuAttributes(),
    }, indent=1))
