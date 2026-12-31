// HB linear layer for Hopper: same specification and same bits as hb_linear_wide.cu; only data movement (TMA) and the product instruction (wgmma) differ.
// Build: nvcc -arch=sm_90a -I cutlass/include -std=c++17 --fmad=false.  Instruction wrappers come from CUTLASS / CuTe (BSD-3-Clause, Copyright NVIDIA).
// A block computes M = 64 G rows and N columns.  One warp only issues copies; G warpgroups multiply.  The d inputs arrive in steps of 64, ST steps are in flight.
// Every partial sum inside a group is an integer of size <= 2^24, so the order in which wgmma adds is free; at the end of a group each thread takes the carry out, exactly as in linear().
#include <cuda_runtime.h>
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <utility>
#include <type_traits>
#include "cutlass/cutlass.h"
#include "cutlass/arch/barrier.h"
#include "cute/tensor.hpp"
#include "cute/arch/mma_sm90_gmma.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "hb_wide.h"
namespace hb90 {
using Map = CUtensorMap; using CB = cutlass::arch::ClusterBarrier; using TB = cutlass::arch::ClusterTransactionBarrier;
__device__ __forceinline__ float fz(float x) { return fabsf(x) < 7.888609052210118e-31f ? 0.f : x; }
__device__ __forceinline__ uint32_t tobf(float x) { const uint32_t a = __float_as_uint(fz(x)); return (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
template <int N, size_t... I> __device__ __forceinline__ void fma16(uint64_t a, uint64_t b, float (&S)[N / 2], std::index_sequence<I...>) { using namespace cute::SM90::GMMA; constexpr Major K = Major::K;
  if constexpr (N == 256) MMA_64x256x16_F32F16F16_SS<K, K>::fma(a, b, S[I]...); else if constexpr (N == 192) MMA_64x192x16_F32F16F16_SS<K, K>::fma(a, b, S[I]...); else if constexpr (N == 128) MMA_64x128x16_F32F16F16_SS<K, K>::fma(a, b, S[I]...); else if constexpr (N == 96) MMA_64x96x16_F32F16F16_SS<K, K>::fma(a, b, S[I]...); else if constexpr (N == 32) MMA_64x32x16_F32F16F16_SS<K, K>::fma(a, b, S[I]...); else MMA_64x64x16_F32F16F16_SS<K, K>::fma(a, b, S[I]...); }
template <int G> __device__ __forceinline__ void meet() { if constexpr (G == 1) asm volatile("barrier.sync.aligned 1, 128;\n" ::: "memory"); else asm volatile("barrier.sync.aligned 1, 256;\n" ::: "memory"); }      // the multiplying warps only
// 128-byte swizzled rows of 64 FP16 values: the layout a TMA box is written in and wgmma reads
__device__ __forceinline__ uint64_t desc(uint32_t p) { return (uint64_t(0x40000040u) << 32) | (1u << 16) | (p >> 4); }

// Rounds and packs the two results of a thread in one row: H, S = the exact sum, f = row scale times column scales.  Same bits as fz and tobf on every number, with a third of the instructions:
//  a sum is an integer, so a result that is not zero is at least as large as its scale, and nothing is set to zero unless a scale is below 2^-100 (RARE); the hardware rounds two results to BF16 at once, to nearest even
__device__ __forceinline__ uint32_t bf2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
template <int U, bool RARE> __device__ __forceinline__ uint32_t out2(uint32_t H, const float* S, int h, float u, const float2 w) { float x[2];
  #pragma unroll
  for (int e = 0; e < 2; ++e) { const float f = u * (e ? w.y : w.x); x[e] = __fmaf_rn(__uint_as_float(__byte_perm(H, 0x4b000000u, 0x7640 + h * 2 + e)) - 8388736.f, (float)(1 << U), S[e]) * (RARE ? fz(f) : f); if (RARE) x[e] = fz(x[e]); }
  return bf2(x[0], x[1]); }
template <int K> __device__ __forceinline__ bool tiny(const float2 (&w)[K], float u0, float u1) { int a = __float_as_int(w[0].x);      // some scale may be below 2^-100: the smallest column scale, three at a time (all scales are >= 0)
  #pragma unroll
  for (int j = 0; j < K; ++j) a = min(min(a, __float_as_int(w[j].x)), __float_as_int(w[j].y)); const float b = __int_as_float(a); return !(b * u0 >= 7.888609052210118e-31f && b * u1 >= 7.888609052210118e-31f); }
// The copy warp puts the scales of the tile (N columns, then M rows) next to the inputs while the products run, so the rounding step at the end does not wait for global memory.  Nothing is stored for places outside the matrix; their scale is 1
template <int M, int N> __device__ __forceinline__ void scales(float* q, const float* SW, const float* SX, int j0, int i0, int m, int n) { const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int i = 0; i < N / 128; ++i) { const int c = i * 128 + lane * 4; if (c < N) reinterpret_cast<float4*>(q + c)[0] = j0 + c < m ? *reinterpret_cast<const float4*>(SW + j0 + c) : make_float4(1.f, 1.f, 1.f, 1.f); }
  if constexpr (N % 128) { const int c = N / 128 * 128 + lane * 4; if (c < N) reinterpret_cast<float4*>(q + c)[0] = j0 + c < m ? *reinterpret_cast<const float4*>(SW + j0 + c) : make_float4(1.f, 1.f, 1.f, 1.f); }
  #pragma unroll
  for (int i = 0; i < (M + 31) / 32; ++i) { const int c = i * 32 + lane; if (c < M) q[N + c] = i0 + c < n ? SX[i0 + c] : 1.f; } }
// CL = 2: two blocks one above the other need the same weights; each loads half and the copy engine writes it into both.  CARRY = false is for timing only (wrong results)
// RW: input rows a block loads.  wgmma always multiplies 64 rows; with RW < 64 the other rows are read from wherever the descriptor points and thrown away, which leaves room for more weight steps in flight
template <int G, int N, int ST, int U, int CL, bool CARRY, int RW> __global__ void __launch_bounds__(G * 128 + 32, 1) lin(const __grid_constant__ Map TX, const __grid_constant__ Map TW, const float* __restrict__ SX, const float* __restrict__ SW, uint16_t* __restrict__ Y, int n, int m, int d) {
  constexpr int M = RW, SA = M * 128, SB = N * 128, SS = SA + SB, NJ = N / 8; extern __shared__ __align__(1024) char sm[]; uint64_t *full = reinterpret_cast<uint64_t*>(sm + ST * SS), *empty = full + ST; float* sq = reinterpret_cast<float*>(empty + ST);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, i0 = blockIdx.x * M, j0 = blockIdx.y * N, T = d / 64, rk = CL > 1 ? (int)cute::block_rank_in_cluster() : 0;
  if (!tid) { for (int s = 0; s < ST; ++s) { CB::init(full + s, 1); CB::init(empty + s, G * CL); } cutlass::arch::fence_barrier_init(); }
  if constexpr (CL > 1) { cute::cluster_arrive_relaxed(); cute::cluster_wait(); } else __syncthreads();
  auto release = [&](int s) { if constexpr (CL > 1) for (int c = 0; c < CL; ++c) CB::arrive(empty + s, c, 1); else CB::arrive(empty + s); };
  if (w == 4 * G) {
    auto load = [&](int k) { const int s = k & (ST - 1); if (k >= ST) CB::wait(empty + s, (k / ST - 1) & 1); TB::arrive_and_expect_tx(full + s, SS);
      cute::SM90_TMA_LOAD_2D::copy(&TX, full + s, 0, sm + s * SS, k * 64, i0); 
      if constexpr (CL > 1) cute::SM90_TMA_LOAD_MULTICAST_2D::copy(&TW, full + s, (uint16_t)3, 0, sm + s * SS + SA + rk * (SB / 2), k * 64, j0 + rk * (N / 2)); else cute::SM90_TMA_LOAD_2D::copy(&TW, full + s, 0, sm + s * SS + SA, k * 64, j0); };
    if (T <= ST) scales<M, N>(sq, SW, SX, j0, i0, m, n); __syncwarp();      // the last inputs of the tile are announced after the scales are in place, so whoever has seen them may read the scales
    if (!lane) for (int k = 0; k < min(ST, T); ++k) load(k);
    if (T > ST) { scales<M, N>(sq, SW, SX, j0, i0, m, n); __syncwarp(); if (!lane) for (int k = ST; k < T; ++k) load(k); }
    if constexpr (CL > 1) { cute::cluster_arrive(); cute::cluster_wait(); } return; }
  const int g = w >> 2, wl = w & 3, gr = lane >> 2, t = lane & 3, R = CARRY ? hbw::wb(d) * 2 : T; const bool lead = !(tid & 127); const uint32_t base = cute::cast_smem_ptr_to_uint(sm);
  constexpr float C0 = 12583040.f * (1 << U); float S[N / 2]; uint32_t H[NJ];
  #pragma unroll
  for (int i = 0; i < N / 2; ++i) S[i] = 0.f;
  #pragma unroll
  for (int j = 0; j < NJ; ++j) H[j] = 0x80808080u;
  for (int k0 = 0; k0 < T; k0 += R) { const int e = min(T, k0 + R);
    for (int k = k0; k < e; ++k) { const int s = k & (ST - 1); CB::wait(full + s, (k / ST) & 1); const uint64_t a = desc(base + s * SS + g * 8192) & (RW == 8 ? 0xffffffffull : ~0ull) | (1ull << 62), b = desc(base + s * SS + SA);
      cute::warpgroup_arrive();
      fma16<N>(a, b, S, std::make_index_sequence<N / 2>{}); fma16<N>(a + 2, b + 2, S, std::make_index_sequence<N / 2>{}); fma16<N>(a + 4, b + 4, S, std::make_index_sequence<N / 2>{}); fma16<N>(a + 6, b + 6, S, std::make_index_sequence<N / 2>{});
      cute::warpgroup_commit_batch(); cute::warpgroup_wait<1>(); if (lead && k > k0) release((k - 1) & (ST - 1)); }
    cute::warpgroup_wait<0>(); if (lead) release((e - 1) & (ST - 1));
    if (e < T)
      #pragma unroll
      for (int j = 0; j < NJ; ++j) { uint32_t b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const float x = S[j * 4 + i] + C0; b[i] = __float_as_uint(x); S[j * 4 + i] -= x - C0; }
        H[j] += __byte_perm(__byte_perm(b[0], b[1], 0x0040), __byte_perm(b[2], b[3], 0x0040), 0x5410) - 0x80808080u; } }
  if constexpr (CL > 1) cute::cluster_arrive();      // nothing is sent to the neighbour after this
  meet<G>();      // the other warpgroup may still read the last step
  uint32_t* z = reinterpret_cast<uint32_t*>(sm); const int r0 = g * 64 + wl * 16 + gr; const float u0 = r0 < RW ? sq[N + r0] : 1.f, u1 = r0 + 8 < RW ? sq[N + r0 + 8] : 1.f;
  if (r0 < RW)
  #pragma unroll
  for (int j1 = 0; j1 < NJ; j1 += 4) { float2 sw[4];      // a few column scales at a time: the sums already fill most registers
    #pragma unroll
    for (int j = 0; j < 4; ++j) sw[j] = reinterpret_cast<const float2*>(sq + (j1 + j) * 8)[t];
    auto fill = [&](auto rare) {
      #pragma unroll
      for (int j = j1; j < j1 + 4; ++j)
        #pragma unroll
        for (int h = 0; h < (RW == 8 ? 1 : 2); ++h) z[(r0 + h * 8) * (N / 2) + ((j * 4 + t) ^ ((gr & (NJ - 1)) << 2))] = out2<U, rare.value>(H[j], S + j * 4 + h * 2, h, h ? u1 : u0, sw[j - j1]); };
    if (tiny(sw, u0, u1)) fill(std::true_type{}); else fill(std::false_type{}); }
  meet<G>();
  #pragma unroll
  for (int q = 0; q < (RW * NJ + G * 128 - 1) / (G * 128); ++q) { const int e = q * G * 128 + tid, r = e / NJ, c = e % NJ; if (e < RW * NJ && i0 + r < n && j0 + c * 8 < m) *reinterpret_cast<uint4*>(Y + (long)(i0 + r) * m + j0 + c * 8) = reinterpret_cast<const uint4*>(z)[r * NJ + (c ^ (r & 7 & (NJ - 1)))]; }
  if constexpr (CL > 1) cute::cluster_wait();
}
static bool tmap(Map* o, const void* p, int rows, int d, int box) {
  static auto f = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled"));
  const cuuint64_t dim[2] = {(cuuint64_t)d, (cuuint64_t)rows}, st[1] = {(cuuint64_t)d * 2}; const cuuint32_t bx[2] = {64, (cuuint32_t)box}, es[2] = {1, 1};
  return f && f(o, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(p), dim, st, bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS; }
template <int G, int N, int ST, int U, int CL = 1, bool CARRY = true, int RW = G * 64> static int go(const void* X, const float* SX, const void* W, const float* SW, uint16_t* Y, int n, int m, int d) {
  Map a, b; if (d % 128 || d > 40960 || m % 8) return -2; if (!tmap(&a, X, n, d, RW) || !tmap(&b, W, m, d, N / CL)) return -5; auto* f = lin<G, N, ST, U, CL, CARRY, RW>; constexpr int s = ST * (RW + N) * 128 + 16 * ST + (N + RW) * 4; static_assert(s <= 232448); static bool once = false;
  if (!once) { if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, s)) return -6; once = true; }
  const dim3 gd(((n + RW - 1) / RW + CL - 1) / CL * CL, (m + N - 1) / N), bd(G * 128 + 32);
  if constexpr (CL == 1) f<<<gd, bd, s, hbs::stream>>>(a, b, SX, SW, Y, n, m, d);
  else { cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1; cudaLaunchConfig_t c = {}; c.gridDim = gd; c.blockDim = bd; c.dynamicSmemBytes = s; c.stream = hbs::stream; c.attrs = at; c.numAttrs = 1; if (cudaLaunchKernelEx(&c, f, a, b, SX, SW, Y, n, m, d)) return (int)cudaGetLastError(); }
  return (int)cudaGetLastError(); }
}
extern "C" void hb_stream(void* s) { hbs::stream = (cudaStream_t)s; }
extern "C" int hb_lin90(const void* X, const float* SX, const void* W, const float* SW, uint16_t* Y, int n, int m, int d, int k) {      // k: shape; all shapes give the same bits
  const int u = hbw::uof(d);
#define A_ (X, SX, W, SW, Y, n, m, d)
#define GO(U) switch (k) { case 0: return hb90::go<2, 256, 4, U> A_; case 1: return hb90::go<2, 128, 4, U> A_; case 2: return hb90::go<1, 256, 4, U> A_; case 3: return hb90::go<1, 128, 8, U> A_; case 4: return hb90::go<1, 64, 8, U> A_; \
    case 5: return hb90::go<2, 256, 4, U, 2> A_; case 6: return hb90::go<2, 128, 4, U, 2> A_; case 7: return hb90::go<1, 256, 4, U, 2> A_; case 8: return hb90::go<2, 192, 4, U> A_; case 9: return hb90::go<2, 192, 4, U, 2> A_; \
    case 10: return hb90::go<1, 64, 16, U, 1, true, 8> A_; case 11: return hb90::go<1, 32, 32, U, 1, true, 8> A_; case 12: return hb90::go<1, 96, 16, U, 1, true, 8> A_; case 13: return hb90::go<1, 64, 16, U, 1, true, 32> A_; case 14: return hb90::go<1, 96, 8, U, 1, true, 32> A_; }
  if (u == 20) { GO(20) } else if (u == 21) { GO(21) } else { GO(22) }
#ifdef TIMING
  if (k == 20) return hb90::go<2, 256, 4, 20, 1, false> A_; if (k == 21) return hb90::go<2, 256, 4, 20, 2, false> A_;
#endif
  return -2; }
