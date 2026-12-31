// Log-probabilities of chosen tokens with one fixed order of additions, the same on every GPU.
//   The order is the one that vLLM 0.35's Triton kernel has on L4, A100 and H100: on Blackwell Triton adds two numbers at a time (add.f32x2), which changes the order and so the last bit.
//   1,024 logits are one block: a thread adds 8 of them as ((0+1)+(2+3)) + ((4+5)+(6+7)) - bf16 logits: 8 neighbours, FP32 logits: 4 neighbours and the 4 that lie 512 further, as Triton lays them out - 32 lanes are joined 16, 8, 4, 2, 1 apart, 4 warps as (0+2)+(1+3), and the blocks are added in order.
//   G groups of 4 warps take blocks in turn; the block sums wait in shared memory and are added in order at the end, so G is a speed choice only.
#pragma once
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
namespace hbl {
constexpr int MAXB = 1024;      // up to 1,048,576 tokens in the vocabulary
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float ln(float s) {      // logf of the CUDA maths library, written out so that no compiler version can change it
  const bool sm = s < 1.17549435e-38f; const float x = sm ? s * 8388608.f : s; const int k = (__float_as_int(x) - 1059760811) & (int)0xff800000; const float m = __int_as_float(__float_as_int(x) - k), e = __fmaf_rn((float)k, 1.1920928955078125e-7f, sm ? -23.f : 0.f), f = m - 1.f;
  const uint32_t C[8] = {0x3E1039F6u, 0xBDF8CDCCu, 0x3E0F2955u, 0xBE2AD8B9u, 0x3E4CED0Bu, 0xBE7FFF22u, 0x3EAAAA78u, 0xBF000000u}; float p = __uint_as_float(0xBE055027u);
  #pragma unroll
  for (int i = 0; i < 8; ++i) p = __fmaf_rn(p, f, __uint_as_float(C[i]));
  p = f * p; p = __fmaf_rn(p, f, f); const float r = __float_as_uint(x) >= 0x7f800000u ? __fmaf_rn(x, INFINITY, INFINITY) : __fmaf_rn(e, __uint_as_float(0x3F317218u), p); return x == 0.f ? -INFINITY : r; }
template <int G, class T> __global__ void __launch_bounds__(G * 128) tlp(float* __restrict__ O, const T* __restrict__ L, long sL, const long* __restrict__ I, long sI, int K, int V) {
  constexpr bool B16 = sizeof(T) == 2; __shared__ float SM[G * 4], SW[MAXB][4], SE; const int t = threadIdx.x, lane = t & 31, w = t >> 5, u = t & 127; const T* row = L + blockIdx.x * sL; const bool al = !((uintptr_t)row & (B16 ? 7 : 15)); float mx = -INFINITY;
  auto one = [&](long i) { if constexpr (B16) return __uint_as_float((uint32_t)row[i] << 16); else return row[i]; };
  auto four = [&](int i, float out) { if (i + 3 < V && al) { if constexpr (B16) { const uint2 x = *reinterpret_cast<const uint2*>(row + i); return make_float4(__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xffff0000u), __uint_as_float(x.y << 16), __uint_as_float(x.y & 0xffff0000u)); } else return *reinterpret_cast<const float4*>(row + i); }
    return make_float4(i < V ? one(i) : out, i + 1 < V ? one(i + 1) : out, i + 2 < V ? one(i + 2) : out, i + 3 < V ? one(i + 3) : out); };
  for (int i = t * 4; i < V; i += G * 512) { const float4 a = four(i, -INFINITY); mx = fmaxf(mx, fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w))); }
  #pragma unroll
  for (int l = 16; l; l >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, l));
  if (!lane) SM[w] = mx; __syncthreads();
  #pragma unroll
  for (int i = 0; i < G * 4; ++i) mx = fmaxf(mx, SM[i]);
  for (int n = t >> 7; n * 1024 < V; n += G) { float4 a[2]; float h[2];
    #pragma unroll
    for (int q = 0; q < 2; ++q) a[q] = four(n * 1024 + (B16 ? u * 8 + q * 4 : u * 4 + q * 512), -INFINITY);      // a token that is not there: exp(-inf) = 0
    #pragma unroll
    for (int q = 0; q < 2; ++q) h[q] = (ex2((a[q].x - mx) * 1.44269504f) + ex2((a[q].y - mx) * 1.44269504f)) + (ex2((a[q].z - mx) * 1.44269504f) + ex2((a[q].w - mx) * 1.44269504f));
    float s = h[0] + h[1];
    #pragma unroll
    for (int l = 16; l; l >>= 1) s += __shfl_xor_sync(0xffffffffu, s, l);
    if (!lane) SW[n][w & 3] = s; }
  __syncthreads();
  if (!t) { float se = 0.f; for (int n = 0; n * 1024 < V; ++n) se += (SW[n][0] + SW[n][2]) + (SW[n][1] + SW[n][3]); SE = ln(se); }
  __syncthreads(); const float ls = SE; const long* id = I + blockIdx.x * sI; float* o = O + (long)blockIdx.x * K;
  for (int j = t; j < K; j += G * 128) o[j] = (one(id[j]) - mx) - ls;
}
}  // namespace hbl
extern "C" int hb_tlp(float* O, const void* L, int b16, long sL, const long* I, long sI, int n, int K, int V, void* s) {      // O [n, K], L [n, V] bf16 or FP32 with row step sL, I [n, K] with row step sI
  if (n < 1 || K < 1) return 0; if (V > hbl::MAXB * 1024) return -2;
  if (b16) hbl::tlp<4><<<n, 512, 0, (cudaStream_t)s>>>(O, (const uint16_t*)L, sL, I, sI, K, V); else hbl::tlp<4><<<n, 512, 0, (cudaStream_t)s>>>(O, (const float*)L, sL, I, sI, K, V); return cudaGetLastError(); }
