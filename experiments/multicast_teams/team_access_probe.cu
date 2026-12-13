// API-only probe (no kernels): can a GPU outside a multicast team map or get
// access to that team's multicast address range?
#include <cuda.h>
#include <cstdio>
static const char* errorName(CUresult code) { const char* name = nullptr; cuGetErrorName(code, &name); return name; }
int main() {
    cuInit(0);
    const int teamSize = 7;          // GPUs 1..7 form the team; GPU 0 is the outsider
    const int outsiderDevice = 0;
    CUcontext contexts[8];
    for (int device = 0; device < 8; ++device) { CUdevice handle; cuDeviceGet(&handle, device); cuDevicePrimaryCtxRetain(&contexts[device], handle); }
    cuCtxSetCurrent(contexts[1]);
    CUmulticastObjectProp prop = {};
    prop.numDevices = teamSize;
    prop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
    prop.size = 2ull << 20;
    size_t granularity = 0;
    cuMulticastGetGranularity(&granularity, &prop, CU_MULTICAST_GRANULARITY_MINIMUM);
    prop.size = granularity;
    CUmemGenericAllocationHandle multicastHandle;
    printf("create: %s (granularity %zu)\n", errorName(cuMulticastCreate(&multicastHandle, &prop)), granularity);
    CUdevice outsider; cuDeviceGet(&outsider, outsiderDevice);
    for (int device = 1; device <= teamSize; ++device) { CUdevice handle; cuDeviceGet(&handle, device); cuMulticastAddDevice(multicastHandle, handle); }
    CUmemAllocationProp allocationProp = {};
    allocationProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    allocationProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    for (int device = 1; device <= teamSize; ++device) {
        cuCtxSetCurrent(contexts[device]);
        allocationProp.location.id = device;
        CUmemGenericAllocationHandle physical;
        cuMemCreate(&physical, granularity, &allocationProp, 0);
        CUresult bindResult = cuMulticastBindMem(multicastHandle, 0, physical, 0, granularity, 0);
        if (bindResult != CUDA_SUCCESS) printf("bind dev %d: %s\n", device, errorName(bindResult));
    }
    printf("extra add of outsider after team full: %s\n", errorName(cuMulticastAddDevice(multicastHandle, outsider)));
    cuCtxSetCurrent(contexts[outsiderDevice]);
    CUdeviceptr base;
    cuMemAddressReserve(&base, granularity, granularity, 0, 0);
    printf("map from outsider context: %s\n", errorName(cuMemMap(base, granularity, 0, multicastHandle, 0)));
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access.location.id = outsiderDevice;
    printf("set access for outsider: %s\n", errorName(cuMemSetAccess(base, granularity, &access, 1)));
    access.location.id = 1;
    printf("set access for member 1: %s\n", errorName(cuMemSetAccess(base, granularity, &access, 1)));
    return 0;
}
