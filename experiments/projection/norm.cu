#include <cuda_bf16.h>
#include <cuda_runtime.h>
using bf = __nv_bfloat16;

__device__ float warp_sum(float x) {
    for (int d=16; d; d/=2) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// One block per row. Each thread processes four vectors of eight values.
template<int mode>
__global__ void normalize(const bf *x, const bf *residual, const bf *weight, bf *out, int rows, bf *extra) {
    constexpr int width = 8192;
    int t = threadIdx.x;
    for (int rid=blockIdx.x; rid<rows; rid+=gridDim.x) {
    int row = rid * width;
    float values[4][8];
    float sum = 0;
    __shared__ float sums[8];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int index = row + (t + 256*i)*8;
        uint4 a;
        if constexpr (mode >= 2) {
            asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "l"(x+index) : "memory");
        } else a = *reinterpret_cast<const uint4*>(x+index);
        uint4 b = *reinterpret_cast<const uint4*>(residual+index);
        #pragma unroll
        for (int j=0; j<8; ++j) {
            float v = float(reinterpret_cast<bf*>(&a)[j]) + float(reinterpret_cast<bf*>(&b)[j]);
            values[i][j] = v;
            sum += v*v;
        }
    }
    sum = warp_sum(sum);
    if (t%32 == 0) sums[t/32] = sum;
    __syncthreads();
    float scale = rsqrtf(warp_sum(t%32 < 8 ? sums[t%32] : 0.f)/width + 1.e-5f);
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int col = (t + 256*i)*8;
        uint4 w = *reinterpret_cast<const uint4*>(weight+col);
        #ifdef TWO_OUTPUTS
        uint4 saved;
        #pragma unroll
        for (int j=0; j<8; ++j)
            reinterpret_cast<bf*>(&saved)[j] = bf(values[i][j]);
        if constexpr (mode == 0 || mode == 3) *reinterpret_cast<uint4*>(extra+row+col) = saved;
        else asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
            :: "l"(extra+row+col),"r"(saved.x),"r"(saved.y),"r"(saved.z),"r"(saved.w) : "memory");
        #endif
        uint4 result;
        #pragma unroll
        for (int j=0; j<8; ++j)
            reinterpret_cast<bf*>(&result)[j] = bf(values[i][j]*scale*float(reinterpret_cast<bf*>(&w)[j]));
        if constexpr (mode == 0) *reinterpret_cast<uint4*>(out+row+col) = result;
        else asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
            :: "l"(out+row+col),"r"(result.x),"r"(result.y),"r"(result.z),"r"(result.w) : "memory");
    }
    __syncthreads();
    }
}

extern "C" void run(int cap, int mode, int rows, bf *x, bf *r, bf *w, bf *out, cudaStream_t stream, bf *extra) {
    if (mode == 0) normalize<0><<<min(rows,cap),256,0,stream>>>(x,r,w,out,rows,extra);
    if (mode == 1) normalize<1><<<min(rows,cap),256,0,stream>>>(x,r,w,out,rows,extra);
    if (mode == 3) normalize<3><<<min(rows,cap),256,0,stream>>>(x,r,w,out,rows,extra);
    if (mode == 2) normalize<2><<<min(rows,cap),256,0,stream>>>(x,r,w,out,rows,extra);
}

extern "C" int outputs() {
#ifdef TWO_OUTPUTS
    return 2;
#else
    return 1;
#endif
}

// One multicast of the reduced matrix followed by local work on all GPUs.
__global__ void distribute(const uint4 *x, uint4 *out, int count) {
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i<count; i+=gridDim.x*blockDim.x) {
        uint4 a;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
            : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "l"(x+i) : "memory");
        asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
            :: "l"(out+i),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w) : "memory");
    }
}

extern "C" void distribute_sum(int cap, int rows, uint4 *x, uint4 *out, cudaStream_t stream) {
    distribute<<<cap,256,0,stream>>>(x,out,rows*1024);
}
