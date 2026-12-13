// mcmulti: several multimem / plain-transfer roles at once, in ONE process.
//
// Why one process: two processes on the same GPU take turns (time slicing)
// unless MPS is on, so concurrency between teams must be measured inside one
// process. Each entry of --spec is one role on one team; every entry has its
// own host thread, its own stream on each member GPU and its own buffers.
// All entries run for the same wall-clock window; an entry's rate is counted
// from the passes that end inside the window, so entries of different speed
// stay concurrent for the whole measurement.
//
// --spec "op:gpus[:key=value...];op:gpus..."   keys: ctas, threads, dst, mib
//   ag     multicast AllGather role: member i multimem.st's shard i (team = gpus)
//   rs     load-reduce ReduceScatter role: member i multimem.ld_reduce's shard i
//   far    fused two-shot AllReduce: ld_reduce shard i, multimem.st the sum
//   p2p    plain stores: gpus[i] writes its whole buffer into dst[i]'s memory
//   p2pld  plain loads:  gpus[i] reads a whole buffer from dst[i]'s memory
// Payload per pass and member: the team buffer (ag, rs, far) or the whole
// buffer (p2p, p2pld); default 1 GiB (mib=1024).
// Kernels are the same as in multicast_teams/mcbench.cu (16-byte vectors,
// 8 in flight per thread, warp-contiguous addresses).
// Output: one JSON object. Keys are an interface for the run scripts.

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define CHECK_DRV(call)                                                                              \
    do {                                                                                             \
        CUresult resultCode = (call);                                                                \
        if (resultCode != CUDA_SUCCESS) {                                                            \
            const char* errorName = nullptr;                                                         \
            cuGetErrorName(resultCode, &errorName);                                                  \
            printf("{\"status\":\"driver_error\",\"error\":\"%s\",\"line\":%d}\n", errorName, __LINE__); \
            exit(2);                                                                                 \
        }                                                                                            \
    } while (0)

#define CHECK_RT(call)                                                                               \
    do {                                                                                             \
        cudaError_t errorCode = (call);                                                              \
        if (errorCode != cudaSuccess) {                                                              \
            printf("{\"status\":\"runtime_error\",\"error\":\"%s\",\"line\":%d}\n", cudaGetErrorName(errorCode), __LINE__); \
            exit(3);                                                                                 \
        }                                                                                            \
    } while (0)

constexpr int kVectorsPerThreadStep = 8;
constexpr int kMaxGpus = 8;

// ---------------------------------------------------------------- device code

__device__ __forceinline__ void multimemStoreVector(float* address, float4 value) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(address), "f"(value.x), "f"(value.y),
                 "f"(value.z), "f"(value.w)
                 : "memory");
}

__device__ __forceinline__ float4 multimemLoadReduceVector(const float* address) {
    float4 value;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(value.x), "=f"(value.y), "=f"(value.z), "=f"(value.w)
                 : "l"(address)
                 : "memory");
    return value;
}

// mode 0: plain copy source -> destination (p2p, p2pld; one side is peer memory)
// mode 1: plain load from source, multimem.st to destination (ag)
// mode 2: multimem.ld_reduce from source, plain store to destination (rs)
// mode 3: multimem.ld_reduce from source, multimem.st to destination (far)
__global__ void roleKernel(const float* source, float* destination, size_t vectorCount, int mode) {
    const size_t threadCount = (size_t)gridDim.x * blockDim.x;
    const size_t firstVector = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stepVectors = threadCount * kVectorsPerThreadStep;
    const bool reduceLoad = mode >= 2;
    const bool multicastStore = mode == 1 || mode == 3;
    for (size_t base = firstVector; base < vectorCount; base += stepVectors) {
        float4 values[kVectorsPerThreadStep];
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex >= vectorCount) continue;
            if (reduceLoad) {
                values[slot] = multimemLoadReduceVector(source + vectorIndex * 4);
            } else {
                values[slot] = ((const float4*)source)[vectorIndex];
            }
        }
#pragma unroll
        for (int slot = 0; slot < kVectorsPerThreadStep; ++slot) {
            size_t vectorIndex = base + (size_t)slot * threadCount;
            if (vectorIndex >= vectorCount) continue;
            if (multicastStore) {
                multimemStoreVector(destination + vectorIndex * 4, values[slot]);
            } else {
                ((float4*)destination)[vectorIndex] = values[slot];
            }
        }
    }
}

__global__ void fillKernel(float* data, size_t count, float value) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; index < count; index += stride) data[index] = value;
}

// ---------------------------------------------------------------- host side

struct TeamBuffer {
    std::vector<CUdeviceptr> unicastBases;  // one mapping per member, readable and writable by every member
    CUdeviceptr multicastBase = 0;
    size_t shardBytes = 0;
};

struct Entry {
    std::string operation;
    std::vector<int> gpus;
    std::vector<int> partners;  // dst= for p2p / p2pld
    int ctas = 32;
    int threadsPerCta = 512;
    size_t payloadBytes = 1ull << 30;
    // filled at setup
    std::vector<const float*> sources;
    std::vector<float*> destinations;
    std::vector<size_t> vectorCounts;
    std::vector<cudaStream_t> streams;
    int mode = 0;
    // filled by the run
    std::vector<double> passEndSeconds;
};

static std::vector<CUcontext> gContexts(kMaxGpus);
static std::atomic<bool> gStart{false};
static std::chrono::steady_clock::time_point gStartTime;

static size_t roundUp(size_t value, size_t multiple) { return (value + multiple - 1) / multiple * multiple; }

static std::vector<int> parseIntList(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) values.push_back(std::stoi(item));
    return values;
}

static std::vector<Entry> parseSpec(const std::string& spec, size_t defaultBytes) {
    std::vector<Entry> entries;
    std::stringstream entryStream(spec);
    std::string entryText;
    while (std::getline(entryStream, entryText, ';')) {
        if (entryText.empty()) continue;
        Entry entry;
        entry.payloadBytes = defaultBytes;
        std::stringstream fieldStream(entryText);
        std::string field;
        int fieldIndex = 0;
        while (std::getline(fieldStream, field, ':')) {
            if (fieldIndex == 0) {
                entry.operation = field;
            } else if (fieldIndex == 1) {
                entry.gpus = parseIntList(field);
            } else {
                size_t equals = field.find('=');
                std::string key = field.substr(0, equals);
                std::string value = field.substr(equals + 1);
                if (key == "ctas") entry.ctas = std::stoi(value);
                else if (key == "threads") entry.threadsPerCta = std::stoi(value);
                else if (key == "dst") entry.partners = parseIntList(value);
                else if (key == "mib") entry.payloadBytes = std::stoull(value) << 20;
            }
            ++fieldIndex;
        }
        entries.push_back(entry);
    }
    return entries;
}

// Memory on `ownerDevice`, mapped once and accessible from every device in `accessDevices`.
static CUdeviceptr allocateShared(int ownerDevice, size_t bytes, const std::vector<int>& accessDevices,
                                  CUmemGenericAllocationHandle* handleOut = nullptr) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = ownerDevice;
    CHECK_DRV(cuCtxSetCurrent(gContexts[ownerDevice]));
    CUmemGenericAllocationHandle handle;
    CHECK_DRV(cuMemCreate(&handle, bytes, &prop, 0));
    CUdeviceptr base;
    CHECK_DRV(cuMemAddressReserve(&base, bytes, 2ull << 20, 0, 0));
    CHECK_DRV(cuMemMap(base, bytes, 0, handle, 0));
    std::vector<CUmemAccessDesc> access(accessDevices.size());
    for (size_t index = 0; index < accessDevices.size(); ++index) {
        access[index].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[index].location.id = accessDevices[index];
        access[index].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    CHECK_DRV(cuMemSetAccess(base, bytes, access.data(), access.size()));
    if (handleOut) *handleOut = handle;
    return base;
}

static void fillBuffer(int device, CUdeviceptr base, size_t bytes, float value) {
    CHECK_RT(cudaSetDevice(device));
    fillKernel<<<256, 512>>>((float*)base, bytes / 4, value);
    CHECK_RT(cudaDeviceSynchronize());
}

// One multicast object over the team, every member binding its whole buffer.
static TeamBuffer createTeamBuffer(const std::vector<int>& team, size_t requestedBytes) {
    TeamBuffer buffer;
    const size_t granularity = 2ull << 20;
    buffer.shardBytes = roundUp((requestedBytes + team.size() - 1) / team.size(), granularity);
    const size_t bytes = buffer.shardBytes * team.size();
    CUmulticastObjectProp multicastProp = {};
    multicastProp.numDevices = team.size();
    multicastProp.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
    multicastProp.size = bytes;
    CUmemGenericAllocationHandle multicastHandle;
    CHECK_DRV(cuMulticastCreate(&multicastHandle, &multicastProp));
    for (int device : team) {
        CUdevice handle;
        CHECK_DRV(cuDeviceGet(&handle, device));
        CHECK_DRV(cuMulticastAddDevice(multicastHandle, handle));
    }
    for (int device : team) {
        CUmemGenericAllocationHandle physical;
        buffer.unicastBases.push_back(allocateShared(device, bytes, team, &physical));
        CHECK_DRV(cuMulticastBindMem(multicastHandle, 0, physical, 0, bytes, 0));
        fillBuffer(device, buffer.unicastBases.back(), bytes, 1.0f);
    }
    CHECK_DRV(cuCtxSetCurrent(gContexts[team[0]]));
    CHECK_DRV(cuMemAddressReserve(&buffer.multicastBase, bytes, granularity, 0, 0));
    CHECK_DRV(cuMemMap(buffer.multicastBase, bytes, 0, multicastHandle, 0));
    std::vector<CUmemAccessDesc> access(team.size());
    for (size_t index = 0; index < team.size(); ++index) {
        access[index].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[index].location.id = team[index];
        access[index].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    CHECK_DRV(cuMemSetAccess(buffer.multicastBase, bytes, access.data(), access.size()));
    return buffer;
}

// Allocate an entry's buffers and decide, per member, the kernel's source, destination and size.
static void setupEntry(Entry& entry) {
    const size_t memberCount = entry.gpus.size();
    const std::string& op = entry.operation;
    if (op == "ag" || op == "rs" || op == "far") {
        TeamBuffer input = createTeamBuffer(entry.gpus, entry.payloadBytes);
        TeamBuffer output;
        if (op == "far") output = createTeamBuffer(entry.gpus, entry.payloadBytes);
        entry.payloadBytes = input.shardBytes * memberCount;
        entry.mode = op == "ag" ? 1 : (op == "rs" ? 2 : 3);
        for (size_t member = 0; member < memberCount; ++member) {
            const size_t offset = member * input.shardBytes;
            const int device = entry.gpus[member];
            if (op == "ag") {
                entry.sources.push_back((const float*)(input.unicastBases[member] + offset));
                entry.destinations.push_back((float*)(input.multicastBase + offset));
            } else if (op == "rs") {
                entry.sources.push_back((const float*)(input.multicastBase + offset));
                entry.destinations.push_back((float*)allocateShared(device, input.shardBytes, {device}));
            } else {
                entry.sources.push_back((const float*)(input.multicastBase + offset));
                entry.destinations.push_back((float*)(output.multicastBase + offset));
            }
            entry.vectorCounts.push_back(input.shardBytes / 16);
        }
    } else if (op == "p2p" || op == "p2pld") {
        entry.payloadBytes = roundUp(entry.payloadBytes, 2ull << 20);
        entry.mode = 0;
        for (size_t member = 0; member < memberCount; ++member) {
            const int device = entry.gpus[member];
            const int partner = entry.partners[member];
            CUdeviceptr local = allocateShared(device, entry.payloadBytes, {device});
            CUdeviceptr remote = allocateShared(partner, entry.payloadBytes, {device, partner});
            fillBuffer(device, local, entry.payloadBytes, 1.0f);
            fillBuffer(partner, remote, entry.payloadBytes, 1.0f);
            if (op == "p2p") {
                entry.sources.push_back((const float*)local);
                entry.destinations.push_back((float*)remote);
            } else {
                entry.sources.push_back((const float*)remote);
                entry.destinations.push_back((float*)local);
            }
            entry.vectorCounts.push_back(entry.payloadBytes / 16);
        }
    } else {
        printf("{\"status\":\"bad_operation\",\"operation\":\"%s\"}\n", op.c_str());
        exit(1);
    }
    for (int device : entry.gpus) {
        CHECK_RT(cudaSetDevice(device));
        cudaStream_t stream;
        CHECK_RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        entry.streams.push_back(stream);
    }
}

// One pass = the entry's kernel on every member; the thread waits for all members before the next pass.
static void runEntry(Entry* entry, double totalSeconds) {
    while (!gStart.load()) std::this_thread::yield();
    const size_t memberCount = entry->gpus.size();
    while (true) {
        for (size_t member = 0; member < memberCount; ++member) {
            CHECK_RT(cudaSetDevice(entry->gpus[member]));
            roleKernel<<<entry->ctas, entry->threadsPerCta, 0, entry->streams[member]>>>(
                entry->sources[member], entry->destinations[member], entry->vectorCounts[member], entry->mode);
        }
        for (size_t member = 0; member < memberCount; ++member) {
            CHECK_RT(cudaSetDevice(entry->gpus[member]));
            CHECK_RT(cudaStreamSynchronize(entry->streams[member]));
        }
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - gStartTime).count();
        entry->passEndSeconds.push_back(elapsed);
        if (elapsed >= totalSeconds) break;
    }
}

int main(int argc, char** argv) {
    std::string spec;
    double warmupSeconds = 2.0;
    double windowSeconds = 6.0;
    size_t defaultBytes = 1ull << 30;
    for (int argIndex = 1; argIndex + 1 < argc; argIndex += 2) {
        std::string key = argv[argIndex];
        std::string value = argv[argIndex + 1];
        if (key == "--spec") spec = value;
        else if (key == "--warmup-s") warmupSeconds = std::stod(value);
        else if (key == "--window-s") windowSeconds = std::stod(value);
        else if (key == "--mib") defaultBytes = std::stoull(value) << 20;
    }
    CHECK_DRV(cuInit(0));
    for (int device = 0; device < kMaxGpus; ++device) {
        CUdevice handle;
        CHECK_DRV(cuDeviceGet(&handle, device));
        CHECK_DRV(cuDevicePrimaryCtxRetain(&gContexts[device], handle));
        CHECK_RT(cudaSetDevice(device));
        CHECK_RT(cudaFree(0));
    }
    std::vector<Entry> entries = parseSpec(spec, defaultBytes);
    for (Entry& entry : entries) setupEntry(entry);

    std::vector<std::thread> threads;
    for (Entry& entry : entries) threads.emplace_back(runEntry, &entry, warmupSeconds + windowSeconds);
    gStartTime = std::chrono::steady_clock::now();
    gStart.store(true);
    for (std::thread& thread : threads) thread.join();

    printf("{\"status\":\"ok\",\"warmupSeconds\":%.1f,\"windowSeconds\":%.1f,\"entries\":[", warmupSeconds, windowSeconds);
    for (size_t index = 0; index < entries.size(); ++index) {
        const Entry& entry = entries[index];
        // Rate from the first to the last pass that ends inside the window.
        double firstEnd = -1, lastEnd = -1;
        long passesInWindow = 0;
        for (double end : entry.passEndSeconds) {
            if (end < warmupSeconds || end > warmupSeconds + windowSeconds) continue;
            if (firstEnd < 0) firstEnd = end;
            lastEnd = end;
            ++passesInWindow;
        }
        double rate = passesInWindow > 1 ? (passesInWindow - 1) * (double)entry.payloadBytes / (lastEnd - firstEnd) / 1e9 : 0.0;
        std::string gpuList, partnerList;
        for (size_t member = 0; member < entry.gpus.size(); ++member) gpuList += (member ? "," : "") + std::to_string(entry.gpus[member]);
        for (size_t member = 0; member < entry.partners.size(); ++member) partnerList += (member ? "," : "") + std::to_string(entry.partners[member]);
        printf("%s{\"op\":\"%s\",\"gpus\":\"%s\",\"dst\":\"%s\",\"ctas\":%d,\"threadsPerCta\":%d,\"payloadBytes\":%zu,"
               "\"passesTotal\":%zu,\"passesInWindow\":%ld,\"algBandwidthGBs\":%.3f}",
               index ? "," : "", entry.operation.c_str(), gpuList.c_str(), partnerList.c_str(), entry.ctas, entry.threadsPerCta,
               entry.payloadBytes, entry.passEndSeconds.size(), passesInWindow, rate);
    }
    printf("]}\n");
    return 0;
}
