// One writer per flag. A system-scope release publishes the whole block's stores.
__device__ void publish(int *flag, int epoch) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(flag), "r"(epoch) : "memory");
}

__device__ void await_epoch(const int *flag, int epoch) {
    int value;
    do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(flag) : "memory");
    } while (value < epoch);
}

__device__ unsigned long long timer_ns() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

extern "C" __global__ void gather(
    int4 **data, int **flags, const int2 *sends, int rank, int piece, int chunk,
    unsigned long long *times) {
    const int lane = threadIdx.x;
    const int block = blockIdx.x;
    const int chunks = piece / chunk;
    const int base = PEERS * gridDim.x;
    int *local = flags[rank];
    for (int epoch = 1; epoch <= 40; ++epoch) {
        // All consumers of this block's chunks must finish before any overwrite.
        if (lane == 0) {
            for (int peer = 0; peer < PEERS; ++peer)
                publish(flags[peer] + PEERS * block + rank, epoch);
            for (int peer = 0; peer < PEERS; ++peer)
                await_epoch(local + PEERS * block + peer, epoch);
            if (epoch == 11) times[block] = timer_ns();
        }
        __syncthreads();
        for (int c = block; c < chunks; c += gridDim.x) {
            for (int edge = 0; edge < PEERS - 1; ++edge) {
                const int2 send = sends[edge];
                const int root = send.x;
                const int dest = send.y;
                const int index = base + PEERS * c + root;
                if (lane == 0 && root != rank) await_epoch(local + index, epoch);
                __syncthreads();
                const int offset = root * piece + c * chunk;
                for (int i = lane; i < chunk; i += blockDim.x)
                    data[dest][offset + i] = data[rank][offset + i];
                __syncthreads();
                if (lane == 0) publish(flags[dest] + index, epoch);
            }
            // Wait for leaf deliveries too, before advertising completion.
            if (lane == 0) {
                for (int root = 0; root < PEERS; ++root)
                    if (root != rank) await_epoch(local + base + PEERS * c + root, epoch);
            }
            __syncthreads();
        }
    }
    if (lane == 0) times[gridDim.x + block] = timer_ns();
}
