// pcie_load: keep each listed GPU's PCIe link busy in both directions, as a
// stand-in for NIC traffic (GPUDirect RDMA reads and writes GPU memory over
// PCIe). Each GPU copies device->host and host->device concurrently on two
// streams, into pinned host memory on the GPU's own NUMA node is not enforced;
// the host buffers are allocated by the thread that drives the GPU.
// Prints one JSON line with per-GPU achieved GB/s per direction.

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#define CHECK_RT(call)                                                                       \
    do {                                                                                     \
        cudaError_t errorCode = (call);                                                      \
        if (errorCode != cudaSuccess) {                                                      \
            fprintf(stderr, "runtime error %s at line %d\n", cudaGetErrorName(errorCode), __LINE__); \
            exit(3);                                                                         \
        }                                                                                    \
    } while (0)

struct GpuResult {
    double toHostGBs = 0;
    double toDeviceGBs = 0;
};

static void driveGpu(int deviceId, size_t chunkBytes, double durationSeconds, GpuResult* result) {
    CHECK_RT(cudaSetDevice(deviceId));
    void* deviceSource = nullptr;
    void* deviceDestination = nullptr;
    void* hostSource = nullptr;
    void* hostDestination = nullptr;
    CHECK_RT(cudaMalloc(&deviceSource, chunkBytes));
    CHECK_RT(cudaMalloc(&deviceDestination, chunkBytes));
    CHECK_RT(cudaMallocHost(&hostSource, chunkBytes));
    CHECK_RT(cudaMallocHost(&hostDestination, chunkBytes));
    cudaStream_t toHostStream;
    cudaStream_t toDeviceStream;
    CHECK_RT(cudaStreamCreateWithFlags(&toHostStream, cudaStreamNonBlocking));
    CHECK_RT(cudaStreamCreateWithFlags(&toDeviceStream, cudaStreamNonBlocking));
    const int copiesPerBatch = 16;
    long long toHostCopies = 0;
    long long toDeviceCopies = 0;
    auto startTime = std::chrono::steady_clock::now();
    double elapsedSeconds = 0;
    while (elapsedSeconds < durationSeconds) {
        for (int copy = 0; copy < copiesPerBatch; ++copy) {
            CHECK_RT(cudaMemcpyAsync(hostDestination, deviceSource, chunkBytes, cudaMemcpyDeviceToHost, toHostStream));
            CHECK_RT(cudaMemcpyAsync(deviceDestination, hostSource, chunkBytes, cudaMemcpyHostToDevice, toDeviceStream));
        }
        CHECK_RT(cudaStreamSynchronize(toHostStream));
        CHECK_RT(cudaStreamSynchronize(toDeviceStream));
        toHostCopies += copiesPerBatch;
        toDeviceCopies += copiesPerBatch;
        elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    }
    result->toHostGBs = toHostCopies * (double)chunkBytes / elapsedSeconds / 1e9;
    result->toDeviceGBs = toDeviceCopies * (double)chunkBytes / elapsedSeconds / 1e9;
}

int main(int argc, char** argv) {
    std::vector<int> deviceIds;
    double durationSeconds = 8.0;
    size_t chunkBytes = 64ull << 20;
    for (int argIndex = 1; argIndex < argc; ++argIndex) {
        std::string key = argv[argIndex];
        if (key == "--gpus" && argIndex + 1 < argc) {
            std::string list = argv[++argIndex];
            size_t start = 0;
            while (start < list.size()) {
                size_t comma = list.find(',', start);
                if (comma == std::string::npos) comma = list.size();
                deviceIds.push_back(std::stoi(list.substr(start, comma - start)));
                start = comma + 1;
            }
        } else if (key == "--seconds" && argIndex + 1 < argc) {
            durationSeconds = std::stod(argv[++argIndex]);
        }
    }
    std::vector<GpuResult> results(deviceIds.size());
    std::vector<std::thread> threads;
    for (size_t index = 0; index < deviceIds.size(); ++index) {
        threads.emplace_back(driveGpu, deviceIds[index], chunkBytes, durationSeconds, &results[index]);
    }
    for (auto& thread : threads) thread.join();
    printf("{\"gpus\":[");
    for (size_t index = 0; index < deviceIds.size(); ++index) {
        printf("%s{\"gpu\":%d,\"toHostGBs\":%.2f,\"toDeviceGBs\":%.2f}", index ? "," : "", deviceIds[index],
               results[index].toHostGBs, results[index].toDeviceGBs);
    }
    printf("]}\n");
    return 0;
}
