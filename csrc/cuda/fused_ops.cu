#include "paged_attention.cuh"

#include <cmath>

namespace rescueserve::cuda {

namespace {

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    if (wid == 0) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
        }
    }
    return val;
}

__global__ void fused_rmsnorm_kernel(
    const half* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ out,
    int32_t hidden_size,
    float eps) {
    const int row = blockIdx.x;
    const half* x_row = x + static_cast<size_t>(row) * hidden_size;
    half* out_row = out + static_cast<size_t>(row) * hidden_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = __half2float(x_row[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);

    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float scale = inv_rms;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = __half2float(x_row[i]) * scale * __half2float(weight[i]);
        out_row[i] = __float2half(v);
    }
}

__global__ void fused_swiglu_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int32_t num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    const float g = __half2float(gate[idx]);
    const float u = __half2float(up[idx]);
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2half(silu * u);
}

} // namespace

void launch_fused_rmsnorm(
    const half* x,
    const half* weight,
    half* out,
    int32_t num_tokens,
    int32_t hidden_size,
    float eps,
    cudaStream_t stream) {
    const int threads = min(256, ((hidden_size + 31) / 32) * 32);
    fused_rmsnorm_kernel<<<num_tokens, threads, 0, stream>>>(x, weight, out, hidden_size, eps);
}

void launch_fused_swiglu(
    const half* gate,
    const half* up,
    half* out,
    int32_t num_elements,
    cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = (num_elements + threads - 1) / threads;
    fused_swiglu_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, num_elements);
}

} // namespace rescueserve::cuda
