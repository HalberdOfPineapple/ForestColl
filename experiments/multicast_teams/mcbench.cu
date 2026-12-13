// mcbench: multimem (NVLS) group-structure benchmark, one process driving N GPUs.
//
// Question it serves: can a multicast group exclude the GPU that issues the
// operation, and does that lower the link bytes per payload byte as the
// hyperedge model predicts?
//
// Mechanism under test ("self-excluding binding"): one multicast object over
// all N GPUs. The payload buffer is split into N shards. In the normal
// ("full") binding every GPU binds every shard range. In the self-excluding
// binding GPU r binds every shard range except its own shard r. GPU r only
// ever issues multimem operations on shard r, so if the switch skips members
// that have no memory bound at an address, GPU r's multimem.st reaches the
// other N - 1 GPUs and its multimem.ld_reduce sums the other N - 1 GPUs.
//
// Operations (one per run):
//   ag : AllGather role. GPU r loads its local shard r and multimem.st's it.
//   rs : ReduceScatter role. GPU r multimem.ld_reduce's shard r and writes
//        the sum to a local output (adding its own local shard when self-excluding).
//   ar : both roles at once on separate CTAs and separate buffers (steady state
//        of a pipelined two-shot AllReduce).
//   check : correctness of ag and rs under the chosen binding.
//
// Output: one JSON object on stdout. Keys are an interface read by run_e3.py.

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CHECK_DRV(call)                                                                 \
    do {                                                                                \
        CUresult resultCode = (call);                                                   \
        if (resultCode != CUDA_SUCCESS) {                                               \
            const char* errorName = nullptr;                                            \
            cuGetErrorName(resultCode, &errorName);                                     \
            fprintf(stderr, "driver error %s at %s:%d\n", errorName, __FILE__, __LINE__); \
            printf("{\"status\":\"driver_error\",\"error\":\"%s\",\"line\":%d}\n", errorName, __LINE__); \
            exit(2);                                                                    \
        }                                                                               \
    } while (0)

#define CHECK_RT(call)                                                                  \
    do {                                                                                \
        cudaError_t errorCode = (call);                                                 \
        if (errorCode != cudaSuccess) {                                                 \
            fprintf(stderr, "runtime error %s at %s:%d\n", cudaGetErrorName(errorCode), __FILE__, __LINE__); \
            printf("{\"status\":\"runtime_error\",\"error\":\"%s\",\"line\":%d}\n", cudaGetErrorName(errorCode), __LINE__); \
            exit(3);                                                                    \
        }                                                                               \
    } while (0)

constexpr int kVectorsPerThreadStep = 8;  // 16-byte memory instructions in flight per thread per loop step

struct Options {
    std::vector<int> deviceIds;
    size_t payloadBytes = 512ull << 20;  // buffer size per GPU
    std::string operation = "ag";
    bool excludeSelf = false;
    int ctasPerRole = 8;
    int threadsPerCta = 512;
    int iterations = 20;
    int warmupIterations = 3;
    int unicastPerMille = 0;  // fused AllReduce: share of broadcast chunks sent by unicast stores, in 1/1000
};

// ---------------------------------------------------------------- device code

__device__ __forceinline__ void multimemStoreVector(float* multicastAddress, float4 value) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(multicastAddress),
                 "f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w)
                 : "memory");
}

__device__ __forceinline__ float4 multimemLoadReduceVector(const float* multicastAddress) {
    float4 value;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(value.x), "=f"(value.y), "=f"(value.z), "=f"(value.w)
                 : "l"(multicastAddress)
                 : "memory");
    return value;
}

// AllGather role: read the local shard, multicast-store it to the same offset.
__global__ void allGatherRoleKernel(const float4* localShard, float* multicastShard, size_t vectorCount) {
    const size_t threadCount = (size_t)gridDim.x * blockDim.x;
    const size_t firstVector = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stepVectors = threadCount * kVectorsPerThreadStep;
    for (size_t base = firstVector; base < vectorCount; base += stepVectors) {
        float4 values[kVectorsPerThreadStep];
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex < vectorCount) values[slot] = localShard[vectorIndex];
        }
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex < vectorCount) multimemStoreVector(multicastShard + vectorIndex * 4, values[slot]);
        }
    }
}

// ReduceScatter role: multicast load-reduce the shard; when the issuing GPU is
// excluded from the binding, add its own local shard afterwards.
__global__ void reduceScatterRoleKernel(const float* multicastShard, const float4* localShard, float4* localOutput,
                                        size_t vectorCount, bool addLocalShard) {
    const size_t threadCount = (size_t)gridDim.x * blockDim.x;
    const size_t firstVector = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stepVectors = threadCount * kVectorsPerThreadStep;
    for (size_t base = firstVector; base < vectorCount; base += stepVectors) {
        float4 sums[kVectorsPerThreadStep];
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex < vectorCount) sums[slot] = multimemLoadReduceVector(multicastShard + vectorIndex * 4);
        }
        if (addLocalShard) {
#pragma unroll
            for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
                size_t vectorIndex = base + (size_t)slot * threadCount;
                if (vectorIndex < vectorCount) {
                    float4 own = localShard[vectorIndex];
                    sums[slot].x += own.x;
                    sums[slot].y += own.y;
                    sums[slot].z += own.z;
                    sums[slot].w += own.w;
                }
            }
        }
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex < vectorCount) localOutput[vectorIndex] = sums[slot];
        }
    }
}

// Fused two-shot AllReduce (the structure of NCCL's AllReduce_RSxLDMC_AGxSTMC):
// GPU r load-reduces shard r of the input over the team and writes the sum to
// shard r of every GPU's output. A share of the 512-byte warp chunks (chosen
// by a fixed hash, so the share is spread over the whole shard) is written with
// plain stores to each GPU's output instead of one multimem.st. The issuer's
// own copy is then a local store, so the multicast copy into the issuer's own
// memory is saved, at the cost of N - 1 stores on its outgoing link.
struct PeerShards {
    float4* shard[8];  // shard r of each GPU's output, unicast addresses
};

__global__ void fusedAllReduceKernel(const float* inputMulticastShard, float* outputMulticastShard, PeerShards peers,
                                     int gpuCount, size_t vectorCount, int unicastPerMille) {
    const size_t threadCount = (size_t)gridDim.x * blockDim.x;
    const size_t firstVector = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stepVectors = threadCount * kVectorsPerThreadStep;
    for (size_t base = firstVector; base < vectorCount; base += stepVectors) {
        float4 sums[kVectorsPerThreadStep];
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex < vectorCount) sums[slot] = multimemLoadReduceVector(inputMulticastShard + vectorIndex * 4);
        }
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex >= vectorCount) continue;
            size_t warpChunk = vectorIndex / 32;  // uniform across the warp
            bool useUnicast = (int)((warpChunk * 389u) % 1000u) < unicastPerMille;
            if (useUnicast) {
                for (int peer = 0; peer < gpuCount; ++peer) peers.shard[peer][vectorIndex] = sums[slot];
            } else {
                multimemStoreVector(outputMulticastShard + vectorIndex * 4, sums[slot]);
            }
        }
    }
}

// One kernel, roles split by CTA: the first half of the CTAs run the
// ReduceScatter role, the second half the AllGather role (same work and
// buffers as the "ar" arm, which runs the two roles as separate kernels).
__global__ void splitRolesKernel(const float* reduceMulticastShard, const float4* reduceLocalShard, float4* reduceOutput,
                                 const float4* gatherLocalShard, float* gatherMulticastShard, size_t vectorCount, int ctasPerRole) {
    const bool isReduceRole = blockIdx.x < ctasPerRole;
    const size_t roleBlock = isReduceRole ? blockIdx.x : blockIdx.x - ctasPerRole;
    const size_t threadCount = (size_t)ctasPerRole * blockDim.x;
    const size_t firstVector = roleBlock * blockDim.x + threadIdx.x;
    const size_t stepVectors = threadCount * kVectorsPerThreadStep;
    for (size_t base = firstVector; base < vectorCount; base += stepVectors) {
        float4 values[kVectorsPerThreadStep];
        if (isReduceRole) {
#pragma unroll
            for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
                size_t vectorIndex = base + (size_t)slot * threadCount;
                if (vectorIndex < vectorCount) values[slot] = multimemLoadReduceVector(reduceMulticastShard + vectorIndex * 4);
            }
#pragma unroll
            for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
                size_t vectorIndex = base + (size_t)slot * threadCount;
                if (vectorIndex < vectorCount) reduceOutput[vectorIndex] = values[slot];
            }
        } else {
#pragma unroll
            for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
                size_t vectorIndex = base + (size_t)slot * threadCount;
                if (vectorIndex < vectorCount) values[slot] = gatherLocalShard[vectorIndex];
            }
#pragma unroll
            for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
                size_t vectorIndex = base + (size_t)slot * threadCount;
                if (vectorIndex < vectorCount) multimemStoreVector(gatherMulticastShard + vectorIndex * 4, values[slot]);
            }
        }
    }
}

// AllGather role with a share of plain stores (E2.6): a share of the 512-byte
// warp chunks (same hash as the fused kernel) is written with plain stores to
// the 7 peers' buffers instead of one multimem.st; in-place, so the issuer's
// own shard is already in place.
__global__ void allGatherHybridKernel(const float4* localShard, float* multicastShard, PeerShards peers, int gpuCount,
                                      int selfIndex, size_t vectorCount, int unicastPerMille) {
    const size_t threadCount = (size_t)gridDim.x * blockDim.x;
    const size_t firstVector = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stepVectors = threadCount * kVectorsPerThreadStep;
    for (size_t base = firstVector; base < vectorCount; base += stepVectors) {
        float4 values[kVectorsPerThreadStep];
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex < vectorCount) values[slot] = localShard[vectorIndex];
        }
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex >= vectorCount) continue;
            size_t warpChunk = vectorIndex / 32;
            bool useUnicast = (int)((warpChunk * 389u) % 1000u) < unicastPerMille;
            if (useUnicast) {
                for (int peer = 0; peer < gpuCount; ++peer)
                    if (peer != selfIndex) peers.shard[peer][vectorIndex] = values[slot];
            } else {
                multimemStoreVector(multicastShard + vectorIndex * 4, values[slot]);
            }
        }
    }
}

// ReduceScatter role with a share of plain loads (E2.8): a share of the 512-byte
// warp chunks is summed from plain loads of every GPU's shard (the issuer's own
// from local memory) instead of one multimem.ld_reduce.
struct PeerInputs {
    const float4* shard[8];  // shard r of each GPU's input, unicast addresses
};

__global__ void reduceScatterHybridKernel(const float* multicastShard, PeerInputs inputs, float4* localOutput, int gpuCount,
                                          size_t vectorCount, int unicastPerMille) {
    const size_t threadCount = (size_t)gridDim.x * blockDim.x;
    const size_t firstVector = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stepVectors = threadCount * kVectorsPerThreadStep;
    for (size_t base = firstVector; base < vectorCount; base += stepVectors) {
        float4 sums[kVectorsPerThreadStep];
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex >= vectorCount) continue;
            size_t warpChunk = vectorIndex / 32;
            bool useLoads = (int)((warpChunk * 389u) % 1000u) < unicastPerMille;
            if (useLoads) {
                float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int peer = 0; peer < gpuCount; ++peer) {
                    float4 part = inputs.shard[peer][vectorIndex];
                    total.x += part.x;
                    total.y += part.y;
                    total.z += part.z;
                    total.w += part.w;
                }
                sums[slot] = total;
            } else {
                sums[slot] = multimemLoadReduceVector(multicastShard + vectorIndex * 4);
            }
        }
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex < vectorCount) localOutput[vectorIndex] = sums[slot];
        }
    }
}

__global__ void fillKernel(float* data, size_t count, float value) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; index < count; index += stride) data[index] = value;
}

// ---------------------------------------------------------------- host side

struct SymmetricBuffer {
    // One physical allocation per GPU, a unicast mapping of each, and one
    // multicast object over all GPUs mapped at multicastBase.
    std::vector<CUmemGenericAllocationHandle> physicalHandles;
    std::vector<CUdeviceptr> unicastBases;
    CUmemGenericAllocationHandle multicastHandle = 0;
    CUdeviceptr multicastBase = 0;
    size_t bytes = 0;
};

static Options parseOptions(int argc, char** argv) {
    Options options;
    for (int argIndex = 1; argIndex < argc; ++argIndex) {
        std::string key = argv[argIndex];
        auto nextValue = [&]() -> std::string {
            if (argIndex + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", key.c_str());
                exit(1);
            }
            return argv[++argIndex];
        };
        if (key == "--gpus") {
            std::string list = nextValue();
            size_t start = 0;
            while (start < list.size()) {
                size_t comma = list.find(',', start);
                if (comma == std::string::npos) comma = list.size();
                options.deviceIds.push_back(std::stoi(list.substr(start, comma - start)));
                start = comma + 1;
            }
        } else if (key == "--bytes") {
            options.payloadBytes = std::stoull(nextValue());
        } else if (key == "--op") {
            options.operation = nextValue();
        } else if (key == "--exclude-self") {
            options.excludeSelf = std::stoi(nextValue()) != 0;
        } else if (key == "--ctas") {
            options.ctasPerRole = std::stoi(nextValue());
        } else if (key == "--threads") {
            options.threadsPerCta = std::stoi(nextValue());
        } else if (key == "--iters") {
            options.iterations = std::stoi(nextValue());
        } else if (key == "--unicast-permille") {
            options.unicastPerMille = std::stoi(nextValue());
        } else if (key == "--warmup") {
            options.warmupIterations = std::stoi(nextValue());
        } else {
            fprintf(stderr, "unknown option %s\n", key.c_str());
            exit(1);
        }
    }
    if (options.deviceIds.empty()) {
        for (int device = 0; device < 8; ++device) options.deviceIds.push_back(device);
    }
    return options;
}

static std::vector<CUcontext> createContexts(const Options& options) {
    // Primary contexts so that the runtime API (kernel launches, events) and
    // the driver API (virtual memory, multicast) share one context per GPU.
    std::vector<CUcontext> contexts;
    for (int deviceId : options.deviceIds) {
        CUdevice device;
        CHECK_DRV(cuDeviceGet(&device, deviceId));
        CUcontext context;
        CHECK_DRV(cuDevicePrimaryCtxRetain(&context, device));
        contexts.push_back(context);
        CHECK_RT(cudaSetDevice(deviceId));
        CHECK_RT(cudaFree(0));
    }
    return contexts;
}

static size_t roundUp(size_t value, size_t multiple) { return (value + multiple - 1) / multiple * multiple; }

// Allocate the per-GPU buffers, create the multicast object and bind each
// GPU's memory shard by shard. With excludeSelf, GPU r skips shard r.
static SymmetricBuffer createSymmetricBuffer(const Options& options, const std::vector<CUcontext>& contexts,
                                             size_t requestedBytes, bool excludeSelf, size_t* shardBytesOut) {
    const int gpuCount = (int)options.deviceIds.size();
    SymmetricBuffer buffer;

    CUmulticastObjectProp multicastProp = {};
    multicastProp.numDevices = gpuCount;
    multicastProp.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
    size_t multicastGranularity = 0;
    multicastProp.size = requestedBytes;
    CHECK_DRV(cuMulticastGetGranularity(&multicastGranularity, &multicastProp, CU_MULTICAST_GRANULARITY_MINIMUM));

    CUmemAllocationProp allocationProp = {};
    allocationProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    allocationProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    allocationProp.location.id = options.deviceIds[0];
    allocationProp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    size_t allocationGranularity = 0;
    CHECK_DRV(cuMemGetAllocationGranularity(&allocationGranularity, &allocationProp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));

    size_t alignment = multicastGranularity > allocationGranularity ? multicastGranularity : allocationGranularity;
    size_t shardBytes = roundUp((requestedBytes + gpuCount - 1) / gpuCount, alignment);
    buffer.bytes = shardBytes * gpuCount;
    *shardBytesOut = shardBytes;

    multicastProp.size = buffer.bytes;
    CHECK_DRV(cuMulticastCreate(&buffer.multicastHandle, &multicastProp));
    for (int deviceId : options.deviceIds) {
        CUdevice device;
        CHECK_DRV(cuDeviceGet(&device, deviceId));
        CHECK_DRV(cuMulticastAddDevice(buffer.multicastHandle, device));
    }

    std::vector<CUmemAccessDesc> accessForAll(gpuCount);
    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        accessForAll[gpu].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        accessForAll[gpu].location.id = options.deviceIds[gpu];
        accessForAll[gpu].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }

    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        CHECK_DRV(cuCtxSetCurrent(contexts[gpu]));
        allocationProp.location.id = options.deviceIds[gpu];
        CUmemGenericAllocationHandle physicalHandle;
        CHECK_DRV(cuMemCreate(&physicalHandle, buffer.bytes, &allocationProp, 0));
        CUdeviceptr unicastBase;
        CHECK_DRV(cuMemAddressReserve(&unicastBase, buffer.bytes, alignment, 0, 0));
        CHECK_DRV(cuMemMap(unicastBase, buffer.bytes, 0, physicalHandle, 0));
        CHECK_DRV(cuMemSetAccess(unicastBase, buffer.bytes, accessForAll.data(), gpuCount));
        for (int shard = 0; shard < gpuCount; ++shard) {
            if (excludeSelf && shard == gpu) continue;
            CHECK_DRV(cuMulticastBindMem(buffer.multicastHandle, shard * shardBytes, physicalHandle, shard * shardBytes,
                                         shardBytes, 0));
        }
        buffer.physicalHandles.push_back(physicalHandle);
        buffer.unicastBases.push_back(unicastBase);
    }

    CHECK_DRV(cuCtxSetCurrent(contexts[0]));
    CHECK_DRV(cuMemAddressReserve(&buffer.multicastBase, buffer.bytes, multicastGranularity, 0, 0));
    CHECK_DRV(cuMemMap(buffer.multicastBase, buffer.bytes, 0, buffer.multicastHandle, 0));
    CHECK_DRV(cuMemSetAccess(buffer.multicastBase, buffer.bytes, accessForAll.data(), gpuCount));
    return buffer;
}

struct Workspace {
    SymmetricBuffer gatherBuffer;   // used by the AllGather role
    SymmetricBuffer reduceBuffer;   // used by the ReduceScatter role
    std::vector<float*> reduceOutputs;  // local output of the ReduceScatter role, one shard per GPU
    size_t shardBytes = 0;
    std::vector<cudaStream_t> gatherStreams;
    std::vector<cudaStream_t> reduceStreams;
};

static Workspace createWorkspace(const Options& options, const std::vector<CUcontext>& contexts) {
    Workspace workspace;
    const int gpuCount = (int)options.deviceIds.size();
    bool isFused = options.operation == "far" || options.operation == "check_far" || options.operation == "split" || options.operation == "arh";
    bool needGather = isFused || options.operation == "agh" || options.operation == "check_agh" || options.operation == "ag" || options.operation == "ar" || options.operation == "check" || options.operation == "check_ag";
    bool needReduce = isFused || options.operation == "rsh" || options.operation == "check_rsh" || options.operation == "rs" || options.operation == "ar" || options.operation == "check" || options.operation == "check_rs";
    if (needGather) workspace.gatherBuffer = createSymmetricBuffer(options, contexts, options.payloadBytes, options.excludeSelf, &workspace.shardBytes);
    if (needReduce) workspace.reduceBuffer = createSymmetricBuffer(options, contexts, options.payloadBytes, options.excludeSelf, &workspace.shardBytes);
    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
        float* output = nullptr;
        if (needReduce) CHECK_RT(cudaMalloc(&output, workspace.shardBytes));
        workspace.reduceOutputs.push_back(output);
        cudaStream_t gatherStream;
        cudaStream_t reduceStream;
        CHECK_RT(cudaStreamCreateWithFlags(&gatherStream, cudaStreamNonBlocking));
        CHECK_RT(cudaStreamCreateWithFlags(&reduceStream, cudaStreamNonBlocking));
        workspace.gatherStreams.push_back(gatherStream);
        workspace.reduceStreams.push_back(reduceStream);
    }
    return workspace;
}

// Fill GPU r's whole buffer with value (r + 1), so that a full-group sum of a
// shard is N(N+1)/2 and an AllGather leaves shard s holding s + 1 everywhere.
static void fillBuffers(const Options& options, const SymmetricBuffer& buffer) {
    for (int gpu = 0; gpu < (int)options.deviceIds.size(); ++gpu) {
        CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
        fillKernel<<<512, 512>>>((float*)buffer.unicastBases[gpu], buffer.bytes / sizeof(float), (float)(gpu + 1));
        CHECK_RT(cudaDeviceSynchronize());
    }
}

static void launchGatherRole(const Options& options, const Workspace& workspace, int gpu) {
    size_t shardOffset = gpu * workspace.shardBytes;
    const float4* localShard = (const float4*)(workspace.gatherBuffer.unicastBases[gpu] + shardOffset);
    float* multicastShard = (float*)(workspace.gatherBuffer.multicastBase + shardOffset);
    allGatherRoleKernel<<<options.ctasPerRole, options.threadsPerCta, 0, workspace.gatherStreams[gpu]>>>(
        localShard, multicastShard, workspace.shardBytes / 16);
}

static void launchGatherHybrid(const Options& options, const Workspace& workspace, int gpu) {
    size_t shardOffset = gpu * workspace.shardBytes;
    PeerShards peers = {};
    for (int peer = 0; peer < (int)options.deviceIds.size(); ++peer)
        peers.shard[peer] = (float4*)(workspace.gatherBuffer.unicastBases[peer] + shardOffset);
    allGatherHybridKernel<<<options.ctasPerRole, options.threadsPerCta, 0, workspace.gatherStreams[gpu]>>>(
        (const float4*)(workspace.gatherBuffer.unicastBases[gpu] + shardOffset), (float*)(workspace.gatherBuffer.multicastBase + shardOffset),
        peers, (int)options.deviceIds.size(), gpu, workspace.shardBytes / 16, options.unicastPerMille);
}

static void launchReduceHybrid(const Options& options, const Workspace& workspace, int gpu) {
    size_t shardOffset = gpu * workspace.shardBytes;
    PeerInputs inputs = {};
    for (int peer = 0; peer < (int)options.deviceIds.size(); ++peer)
        inputs.shard[peer] = (const float4*)(workspace.reduceBuffer.unicastBases[peer] + shardOffset);
    reduceScatterHybridKernel<<<options.ctasPerRole, options.threadsPerCta, 0, workspace.reduceStreams[gpu]>>>(
        (const float*)(workspace.reduceBuffer.multicastBase + shardOffset), inputs, (float4*)workspace.reduceOutputs[gpu],
        (int)options.deviceIds.size(), workspace.shardBytes / 16, options.unicastPerMille);
}

static void launchReduceRole(const Options& options, const Workspace& workspace, int gpu) {
    size_t shardOffset = gpu * workspace.shardBytes;
    const float* multicastShard = (const float*)(workspace.reduceBuffer.multicastBase + shardOffset);
    const float4* localShard = (const float4*)(workspace.reduceBuffer.unicastBases[gpu] + shardOffset);
    reduceScatterRoleKernel<<<options.ctasPerRole, options.threadsPerCta, 0, workspace.reduceStreams[gpu]>>>(
        multicastShard, localShard, (float4*)workspace.reduceOutputs[gpu], workspace.shardBytes / 16, options.excludeSelf);
}

// Fused AllReduce: input = reduceBuffer (load-reduce), output = gatherBuffer.
static void launchFusedAllReduce(const Options& options, const Workspace& workspace, int gpu) {
    size_t shardOffset = gpu * workspace.shardBytes;
    PeerShards peers = {};
    for (int peer = 0; peer < (int)options.deviceIds.size(); ++peer)
        peers.shard[peer] = (float4*)(workspace.gatherBuffer.unicastBases[peer] + shardOffset);
    fusedAllReduceKernel<<<options.ctasPerRole, options.threadsPerCta, 0, workspace.reduceStreams[gpu]>>>(
        (const float*)(workspace.reduceBuffer.multicastBase + shardOffset),
        (float*)(workspace.gatherBuffer.multicastBase + shardOffset), peers, (int)options.deviceIds.size(),
        workspace.shardBytes / 16, options.unicastPerMille);
}

static void synchronizeAll(const Options& options) {
    for (int deviceId : options.deviceIds) {
        CHECK_RT(cudaSetDevice(deviceId));
        CHECK_RT(cudaDeviceSynchronize());
    }
}

// Correctness: after one gather pass every GPU's shard s must hold s + 1
// (with excludeSelf the issuing GPU's own shard is never written, and it
// already holds s + 1). After one reduce pass GPU r's output must hold
// N(N+1)/2 with either binding.
static std::string runCorrectnessCheck(const Options& options, const Workspace& workspace, bool checkGather, bool checkReduce) {
    const int gpuCount = (int)options.deviceIds.size();
    long long gatherWrong = -1;
    long long reduceWrong = -1;
    float reduceFirstValue = 0;
    float expectedSum = gpuCount * (gpuCount + 1) / 2.0f;
    if (checkGather) {
    // Gather: start from a poisoned buffer except each GPU's own shard.
    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
        fillKernel<<<512, 512>>>((float*)workspace.gatherBuffer.unicastBases[gpu], workspace.gatherBuffer.bytes / 4, -1.0f);
        fillKernel<<<512, 512>>>((float*)(workspace.gatherBuffer.unicastBases[gpu] + gpu * workspace.shardBytes),
                                 workspace.shardBytes / 4, (float)(gpu + 1));
        CHECK_RT(cudaDeviceSynchronize());
    }
    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
        launchGatherRole(options, workspace, gpu);
    }
    synchronizeAll(options);
    gatherWrong = 0;
    std::vector<float> host(workspace.gatherBuffer.bytes / 4);
    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
        CHECK_RT(cudaMemcpy(host.data(), (void*)workspace.gatherBuffer.unicastBases[gpu], workspace.gatherBuffer.bytes,
                            cudaMemcpyDeviceToHost));
        size_t perShard = workspace.shardBytes / 4;
        for (size_t index = 0; index < host.size(); ++index) {
            float expected = (float)(index / perShard + 1);
            if (host[index] != expected) ++gatherWrong;
        }
    }
    }
    if (checkReduce) {
    // Reduce.
    fillBuffers(options, workspace.reduceBuffer);
    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
        launchReduceRole(options, workspace, gpu);
    }
    synchronizeAll(options);
    reduceWrong = 0;
    std::vector<float> hostShard(workspace.shardBytes / 4);
    for (int gpu = 0; gpu < gpuCount; ++gpu) {
        CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
        CHECK_RT(cudaMemcpy(hostShard.data(), workspace.reduceOutputs[gpu], workspace.shardBytes, cudaMemcpyDeviceToHost));
        if (gpu == 0) reduceFirstValue = hostShard[0];
        for (float value : hostShard)
            if (value != expectedSum) ++reduceWrong;
    }
    }
    char text[256];
    snprintf(text, sizeof(text), "\"gatherWrongElements\":%lld,\"reduceWrongElements\":%lld,\"reduceFirstValueGpu0\":%g,\"reduceExpected\":%g",
             gatherWrong, reduceWrong, reduceFirstValue, expectedSum);
    return text;
}

// Timing: all GPUs launch `iterations` passes back to back; the run time is
// the wall time from the common start until every GPU has finished.
static double runTimedPasses(const Options& options, const Workspace& workspace, int iterations) {
    const int gpuCount = (int)options.deviceIds.size();
    bool runGather = options.operation == "ag" || options.operation == "ar";
    bool runReduce = options.operation == "rs" || options.operation == "ar";
    synchronizeAll(options);
    auto startTime = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            if (options.operation == "far") {
                launchFusedAllReduce(options, workspace, gpu);
                continue;
            }
            if (options.operation == "agh") {
                launchGatherHybrid(options, workspace, gpu);
                continue;
            }
            if (options.operation == "rsh") {
                launchReduceHybrid(options, workspace, gpu);
                continue;
            }
            if (options.operation == "arh") {
                // E2.7: ReduceScatter role and AllGather role with plain stores as two kernels on separate streams.
                launchReduceRole(options, workspace, gpu);
                launchGatherHybrid(options, workspace, gpu);
                continue;
            }
            if (options.operation == "split") {
                size_t shardOffset = gpu * workspace.shardBytes;
                splitRolesKernel<<<2 * options.ctasPerRole, options.threadsPerCta, 0, workspace.reduceStreams[gpu]>>>(
                    (const float*)(workspace.reduceBuffer.multicastBase + shardOffset),
                    (const float4*)(workspace.reduceBuffer.unicastBases[gpu] + shardOffset), (float4*)workspace.reduceOutputs[gpu],
                    (const float4*)(workspace.gatherBuffer.unicastBases[gpu] + shardOffset),
                    (float*)(workspace.gatherBuffer.multicastBase + shardOffset), workspace.shardBytes / 16, options.ctasPerRole);
                continue;
            }
            if (runGather) launchGatherRole(options, workspace, gpu);
            if (runReduce) launchReduceRole(options, workspace, gpu);
        }
    }
    synchronizeAll(options);
    auto endTime = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(endTime - startTime).count();
}

int main(int argc, char** argv) {
    Options options = parseOptions(argc, argv);
    CHECK_DRV(cuInit(0));
    std::vector<CUcontext> contexts = createContexts(options);
    Workspace workspace = createWorkspace(options, contexts);
    const int gpuCount = (int)options.deviceIds.size();

    std::string gpuList;
    for (int gpu = 0; gpu < gpuCount; ++gpu) gpuList += (gpu ? "," : "") + std::to_string(options.deviceIds[gpu]);

    printf("{\"status\":\"ok\",\"op\":\"%s\",\"excludeSelf\":%d,\"gpus\":\"%s\",\"gpuCount\":%d,"
           "\"payloadBytes\":%zu,\"shardBytes\":%zu,\"ctasPerRole\":%d,\"threadsPerCta\":%d,",
           options.operation.c_str(), options.excludeSelf ? 1 : 0, gpuList.c_str(), gpuCount,
           workspace.shardBytes * gpuCount, workspace.shardBytes, options.ctasPerRole, options.threadsPerCta);

    if (options.operation == "check_rsh") {
        fillBuffers(options, workspace.reduceBuffer);
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            launchReduceHybrid(options, workspace, gpu);
        }
        synchronizeAll(options);
        long long wrong = 0;
        float expectedSum = gpuCount * (gpuCount + 1) / 2.0f;
        std::vector<float> host(workspace.shardBytes / 4);
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            CHECK_RT(cudaMemcpy(host.data(), workspace.reduceOutputs[gpu], workspace.shardBytes, cudaMemcpyDeviceToHost));
            for (float value : host)
                if (value != expectedSum) ++wrong;
        }
        printf("\"unicastPerMille\":%d,\"reduceHybridWrongElements\":%lld}\n", options.unicastPerMille, wrong);
        return 0;
    }
    if (options.operation == "check_agh") {
        // Poison every GPU's buffer except its own shard (value r + 1); after one pass shard s must hold s + 1 everywhere.
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            fillKernel<<<512, 512>>>((float*)workspace.gatherBuffer.unicastBases[gpu], workspace.gatherBuffer.bytes / 4, -1.0f);
            fillKernel<<<512, 512>>>((float*)(workspace.gatherBuffer.unicastBases[gpu] + gpu * workspace.shardBytes), workspace.shardBytes / 4, (float)(gpu + 1));
            CHECK_RT(cudaDeviceSynchronize());
        }
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            launchGatherHybrid(options, workspace, gpu);
        }
        synchronizeAll(options);
        long long wrong = 0;
        std::vector<float> host(workspace.gatherBuffer.bytes / 4);
        size_t perShard = workspace.shardBytes / 4;
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            CHECK_RT(cudaMemcpy(host.data(), (void*)workspace.gatherBuffer.unicastBases[gpu], workspace.gatherBuffer.bytes, cudaMemcpyDeviceToHost));
            for (size_t index = 0; index < host.size(); ++index)
                if (host[index] != (float)(index / perShard + 1)) ++wrong;
        }
        printf("\"unicastPerMille\":%d,\"gatherHybridWrongElements\":%lld}\n", options.unicastPerMille, wrong);
        return 0;
    }
    if (options.operation == "check_far") {
        // Inputs: GPU r holds r + 1; outputs poisoned. One pass; every output element must be N(N+1)/2.
        fillBuffers(options, workspace.reduceBuffer);
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            fillKernel<<<512, 512>>>((float*)workspace.gatherBuffer.unicastBases[gpu], workspace.gatherBuffer.bytes / 4, -1.0f);
            CHECK_RT(cudaDeviceSynchronize());
        }
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            launchFusedAllReduce(options, workspace, gpu);
        }
        synchronizeAll(options);
        long long wrong = 0;
        float expectedSum = gpuCount * (gpuCount + 1) / 2.0f;
        std::vector<float> host(workspace.gatherBuffer.bytes / 4);
        for (int gpu = 0; gpu < gpuCount; ++gpu) {
            CHECK_RT(cudaSetDevice(options.deviceIds[gpu]));
            CHECK_RT(cudaMemcpy(host.data(), (void*)workspace.gatherBuffer.unicastBases[gpu], workspace.gatherBuffer.bytes, cudaMemcpyDeviceToHost));
            for (float value : host)
                if (value != expectedSum) ++wrong;
        }
        printf("\"unicastPerMille\":%d,\"fusedWrongElements\":%lld,\"expected\":%g}\n", options.unicastPerMille, wrong, expectedSum);
        return 0;
    }
    if (options.operation == "check" || options.operation == "check_ag" || options.operation == "check_rs") {
        bool checkGather = options.operation != "check_rs";
        bool checkReduce = options.operation != "check_ag";
        printf("%s}\n", runCorrectnessCheck(options, workspace, checkGather, checkReduce).c_str());
        return 0;
    }
    bool usesBoth = options.operation == "ar" || options.operation == "far" || options.operation == "split" || options.operation == "arh";
    if (options.operation == "ag" || options.operation == "agh" || usesBoth) fillBuffers(options, workspace.gatherBuffer);
    if (options.operation == "rs" || options.operation == "rsh" || usesBoth) fillBuffers(options, workspace.reduceBuffer);
    runTimedPasses(options, workspace, options.warmupIterations);
    double seconds = runTimedPasses(options, workspace, options.iterations);
    double payload = (double)workspace.shardBytes * gpuCount;
    // algBW: payload bytes per GPU per pass / time per pass. For "ar" one pass
    // of both roles is the work of one AllReduce of the payload.
    double algBandwidthGBs = payload * options.iterations / seconds / 1e9;
    printf("\"unicastPerMille\":%d,\"iterations\":%d,\"seconds\":%.6f,\"algBandwidthGBs\":%.3f}\n", options.unicastPerMille, options.iterations, seconds, algBandwidthGBs);
    return 0;
}
