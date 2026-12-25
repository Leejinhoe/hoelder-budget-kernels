// Groups of up to 1280: d / 128 blocks are cut into k = ceil(blocks / 10) groups of wb = ceil(blocks / k) blocks (the last one may be shorter).
#pragma once
#include <cuda_runtime.h>
namespace hbs { static cudaStream_t stream = 0; }      // every kernel is launched here; torch sets it while it records a CUDA graph.  Never changes a bit
namespace hbw {
__host__ __device__ __forceinline__ int wb(int d) { const int b = d / 128, k = (b + 9) / 10; return (b + k - 1) / k; }
// carries are multiples of 2^U, so at most 2^(U-1) stays in the running sum when a group starts and a group may use ||x_g|| ||w_g|| <= 2^24 - 2^(U-1)
__host__ __device__ __forceinline__ int uof(int d) { const int k = (d / 128 + 9) / 10; return k <= 8 ? 20 : k <= 16 ? 21 : 22; }
// sqrt(2^24 - 2^(U-1)) - sqrt(1280)/2 - 2 (grid rounding, FP16 rounding of the at most 3 entries above 2048), rounded down
__host__ __device__ __forceinline__ float gof(int d) { const int u = uof(d); return u == 20 ? 4011.f : u == 21 ? 3946.f : 3811.f; }
}
