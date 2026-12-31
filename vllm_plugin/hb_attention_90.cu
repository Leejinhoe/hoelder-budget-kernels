// HB prompt attention for Hopper: the arithmetic (query grid, weights, flush, final rounding) is the text of hb_att.h / hb_paged.cu; only the loads (TMA) and the two products (wgmma) are new.
// Build: nvcc -arch=sm_90a -I cutlass/include -std=c++17 --fmad=false.  Instruction wrappers come from CUTLASS / CuTe (BSD-3-Clause, Copyright NVIDIA).
// 64 G query rows per block = G warpgroups of 64.  AHEAD: the scores of the next tile are multiplied while a warpgroup works on this one (needs 255 registers, so G = 2).
// Without AHEAD three warpgroups fit, and while one waits for the multiplier the other two compute.  All shapes give the same bits.
#include "hb_fus.h"
#include <cuda.h>
#include <dlfcn.h>
#include <utility>
#include <type_traits>
#include "cutlass/cutlass.h"
#include "cutlass/arch/barrier.h"
#include "cute/tensor.hpp"
#include "cute/arch/mma_sm90_gmma.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
struct Seq { const int *qs, *len, *bt; int n, nb; };
#ifndef XK
#define XK 4      // fewer steps: timing only
#endif
namespace hba {
using namespace hb; using Map = CUtensorMap; using CB = cutlass::arch::ClusterBarrier; using TB = cutlass::arch::ClusterTransactionBarrier; using cute::SM90::GMMA::Major; using cute::SM90::GMMA::ScaleOut;
constexpr int ST_ = 4, SL = 33 * 1024, QA = ST_ * SL; __host__ __device__ constexpr int sa(int G) { return QA + G * 16384; } __host__ __device__ constexpr int ba(int G) { return sa(G) + G * 256; } __host__ __device__ constexpr int smt(int G) { return ba(G) + 16 * ST_; }      // a slot: 64 keys, 64 values, their scales
__device__ __forceinline__ uint64_t dsc(uint32_t lo) { uint64_t r; asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(0x40000040u)); return r; }      // only the low word of a descriptor changes: no 64-bit additions
constexpr uint64_t HI = uint64_t(0x40000040u) << 32;      // 128-byte swizzle, 1024 bytes from 8 rows to the next 8
// 1/x, sqrt(x) and x/4088 without the library's out-of-line path (a call anywhere in the kernel makes the compiler run the products one by one).  Correctly rounded wherever they are used: hb90_prove() compares every float of the ranges with the library.
__device__ __forceinline__ float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return __fmaf_rn(y, __fmaf_rn(-x, y, 1.f), y); }      // 2^-100 <= x <= 2^120
__device__ __forceinline__ float root(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); const float s = x * y; return __fmaf_rn(__fmaf_rn(-s, s, x), .5f * y, s); }      // 1 <= x < 2^10
__device__ __forceinline__ float d4088(float x) { constexpr float c = 1.f / 4088.f; const float q = x * c; return __fmaf_rn(__fmaf_rn(-4088.f, q, x), c, q); }      // 1 <= x < 2^5
// scale_rows<16, 0> of hb_att.h with these three.  A row of zeros gives NaN or something tiny before the last line and the floor 2^-100 after it, as there.
__device__ __forceinline__ uint32_t bf2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }      // two numbers rounded to BF16, to nearest even, and packed
__device__ __forceinline__ float scale16(const uint2 (&x)[16], int lane) { constexpr int N = 16; float e[N], n[N];
  #pragma unroll
  for (int i = 0; i < N; ++i) { const uint32_t a = x[i].x & 0x7fff7fffu, b = x[i].y & 0x7fff7fffu; e[i] = __uint_as_float(max(max(a >> 16, a & 0xffffu), max(b >> 16, b & 0xffffu)) << 16); }
  const float big = join<N, 16>(e, lane, [](float p, float q) { return __uint_as_float(max(__float_as_uint(p), __float_as_uint(q))); }); const int eo = min(max((int)(__float_as_uint(big) >> 23), 1), 253);
  #pragma unroll
  for (int i = 0; i < N; ++i) { const float s = __int_as_float((254 - __shfl_sync(0xffffffffu, eo, i * (32 / N))) << 23), a = bf(x[i].x & 0xffff) * s, b = bf(x[i].x >> 16) * s, c = bf(x[i].y & 0xffff) * s, d = bf(x[i].y >> 16) * s; n[i] = (a * a + b * b) + (c * c + d * d); }
  return fmaxf(d4088(root(join<N, 16>(n, lane, [](float p, float q) { return p + q; }))) * __int_as_float(eo << 23), 7.888609052210118e-31f); }
__global__ void prove(unsigned long long* c, uint32_t lo, uint32_t hi, int what) { unsigned long long bad = 0; for (unsigned long long u = (unsigned long long)lo + blockIdx.x * 256ull + threadIdx.x; u < hi; u += gridDim.x * 256ull) { const float x = __uint_as_float((uint32_t)u); const float a = what == 0 ? 1.f / x : what == 1 ? sqrtf(x) : x / 4088.f, b = what == 0 ? rcp(x) : what == 1 ? root(x) : d4088(x); bad += __float_as_uint(a) != __float_as_uint(b); } if (bad) atomicAdd(c, bad); }
template <size_t... I> __device__ __forceinline__ void pS(uint64_t a, uint64_t b, float (&S)[8][4], ScaleOut z, std::index_sequence<I...>) { cute::SM90::GMMA::MMA_64x64x16_F32F16F16_SS<Major::K, Major::K>::fma(a, b, S[I >> 2][I & 3]..., z); }
template <size_t... I> __device__ __forceinline__ void pT(const uint32_t (&A)[4], uint64_t b, float (&T)[8][4], ScaleOut z, std::index_sequence<I...>) { cute::SM90::GMMA::MMA_64x64x16_F32F16F16_RS<Major::K, Major::MN>::fma(A[0], A[1], A[2], A[3], b, T[I >> 2][I & 3]..., z); }
// The first product of a sum writes its registers instead of adding to them.  CuTe's wrapper declares them as read, which would keep 96 dead values alive and spill the running sums to memory.
__device__ __forceinline__ void pS0(uint64_t a, uint64_t b, float (&S)[8][4]) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n" : "=f"(S[0][0]), "=f"(S[0][1]), "=f"(S[0][2]), "=f"(S[0][3]), "=f"(S[1][0]), "=f"(S[1][1]), "=f"(S[1][2]), "=f"(S[1][3]), "=f"(S[2][0]), "=f"(S[2][1]), "=f"(S[2][2]), "=f"(S[2][3]), "=f"(S[3][0]), "=f"(S[3][1]), "=f"(S[3][2]), "=f"(S[3][3]), "=f"(S[4][0]), "=f"(S[4][1]), "=f"(S[4][2]), "=f"(S[4][3]), "=f"(S[5][0]), "=f"(S[5][1]), "=f"(S[5][2]), "=f"(S[5][3]), "=f"(S[6][0]), "=f"(S[6][1]), "=f"(S[6][2]), "=f"(S[6][3]), "=f"(S[7][0]), "=f"(S[7][1]), "=f"(S[7][2]), "=f"(S[7][3]) : "l"(a), "l"(b)); }
__device__ __forceinline__ void pT0(const uint32_t (&A)[4], uint64_t b, float (&T)[8][4]) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n" : "=f"(T[0][0]), "=f"(T[0][1]), "=f"(T[0][2]), "=f"(T[0][3]), "=f"(T[1][0]), "=f"(T[1][1]), "=f"(T[1][2]), "=f"(T[1][3]), "=f"(T[2][0]), "=f"(T[2][1]), "=f"(T[2][2]), "=f"(T[2][3]), "=f"(T[3][0]), "=f"(T[3][1]), "=f"(T[3][2]), "=f"(T[3][3]), "=f"(T[4][0]), "=f"(T[4][1]), "=f"(T[4][2]), "=f"(T[4][3]), "=f"(T[5][0]), "=f"(T[5][1]), "=f"(T[5][2]), "=f"(T[5][3]), "=f"(T[6][0]), "=f"(T[6][1]), "=f"(T[6][2]), "=f"(T[6][3]), "=f"(T[7][0]), "=f"(T[7][1]), "=f"(T[7][2]), "=f"(T[7][3]) : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "l"(b)); }
// weights() of hb_att.h; the only change: rintf(y) is taken from k = y + 1.5 2^23, which holds the same integer (ties to even in both), instead of the slow rounding instruction
template <bool DG> __device__ __forceinline__ void weights90(float (&S)[8][4], uint32_t (&PA)[4][4], float (&r)[2], float (&kap)[2], float (&Z)[2], float (&M)[2], const float (&qa)[2], const float (&be)[16], int t, int base, const int (&row)[2]) {
  auto add = [](float a, float b) { return a + b; }; auto mx = [](float a, float b) { return fmaxf(a, b); };
  float m[2], d[2], s[2], gg[2];
  #pragma unroll
  for (int ri = 0; ri < 2; ++ri) { float v[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) v[q] = !DG || base + (q >> 1) * 8 + 2 * t + (q & 1) <= row[ri] ? S[q >> 1][ri * 2 + (q & 1)] : -1e30f;
    m[ri] = tree<16>(v, mx); }
  #pragma unroll
  for (int l = 1; l < 4; l <<= 1) { const float a = __shfl_xor_sync(0xffffffffu, m[0], l), b = __shfl_xor_sync(0xffffffffu, m[1], l); m[0] = fmaxf(m[0], a); m[1] = fmaxf(m[1], b); }
  #pragma unroll
  for (int ri = 0; ri < 2; ++ri) { m[ri] = ceilf(m[ri] * qa[ri]); float v[16], u[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
      float& x = S[q >> 1][ri * 2 + (q & 1)]; const float y = fmaxf(__fmaf_rn(x, qa[ri], -m[ri]), -60.f);
      const float k = y + 12582912.f, f = y - (k - 12582912.f); float p = __fmaf_rn(P3, f, P2); p = __fmaf_rn(p, f, P1); p = __fmaf_rn(p, f, 1.f); p = __int_as_float(__float_as_int(p) + (__float_as_int(k) << 23));
      if (DG && base + (q >> 1) * 8 + 2 * t + (q & 1) > row[ri]) p = 0.f;
      v[q] = p; x = p * be[q]; u[q] = x; }
       // p >= 2^-60 and beta >= 2^-40: no product is subnormal
    d[ri] = tree<16>(v, add); s[ri] = tree<16>(u, SOP); }
  #pragma unroll
  for (int l = 1; l < 4; l <<= 1) { const float a = __shfl_xor_sync(0xffffffffu, d[0], l), b = __shfl_xor_sync(0xffffffffu, d[1], l), c = __shfl_xor_sync(0xffffffffu, s[0], l), e = __shfl_xor_sync(0xffffffffu, s[1], l); d[0] += a; d[1] += b; s[0] = SSH(s[0], c); s[1] = SSH(s[1], e); }
  #pragma unroll
  for (int ri = 0; ri < 2; ++ri) {      // 1/s from integer and fused operations only: no division routine, relative error below 1e-5, the same on every IEEE machine
    float g = __int_as_float(0x7ef311c7 - __float_as_int(s[ri])); g = __fmaf_rn(g, __fmaf_rn(-s[ri], g, 1.f), g); g = __fmaf_rn(g, __fmaf_rn(-s[ri], g, 1.f), g); gg[ri] = g * GNUM; }
  #pragma unroll
  for (int kk = 0; kk < 4; ++kk)
    #pragma unroll
    for (int e = 0; e < 4; ++e) { const int c = 2 * kk + (e >> 1), i = (e & 1) * 2; PA[kk][e] = h2u(__floats2half2_rn(S[c][i] * gg[e & 1], S[c][i + 1] * gg[e & 1])); }      // rounded to the integer grid by the conversion
  #pragma unroll
  for (int ri = 0; ri < 2; ++ri) { const float mn = fmaxf(M[ri], m[ri]), dq = p2m(m[ri] - mn); r[ri] = p2m(M[ri] - mn < -100.f ? -100.f : M[ri] - mn); kap[ri] = (s[ri] * KNUM) * dq; Z[ri] = __fmaf_rn(Z[ri], r[ri], d[ri] * dq); M[ri] = mn; }
}
template <int G, bool AHEAD, int LA> __global__ void __launch_bounds__(G * 128, 1) attn(const __grid_constant__ Map TK, const __grid_constant__ Map TV, const uint4* __restrict__ Q, const uint4* __restrict__ ST, uint16_t* __restrict__ O, const Seq sq, int H, int KV, float c0) {
  extern __shared__ __align__(1024) char sm[];
  int it = gridDim.y - 1 - blockIdx.y, sid = -1, p0 = 0, p1 = 0, m0 = 0; for (int s = 0; s < sq.n; ++s) { const int q = sq.qs[s + 1] - sq.qs[s]; if (q < 2) continue; p1 = sq.len[s]; p0 = p1 - q; const int f = p0 / (64 * G), c = (p1 - 1) / (64 * G) - f + 1; if (it < c) { sid = s; m0 = (f + it) * 64 * G; break; } it -= c; }
  if (sid < 0) return;
  int a0 = 0, a1 = G - 1; while (m0 + 64 * a0 + 64 <= p0) ++a0; while (m0 + 64 * a1 >= p1) --a1;      // the warpgroups that have rows
  const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gp = w >> 2, rg = w & 3, g = lane >> 2, t = lane & 3, me = m0 / B + a1, mt = m0 / B + gp;
  const long t0 = (long)sq.qs[sid] - p0, hk = h / (H / KV); const int* bt = sq.bt + (long)sid * sq.nb; uint64_t *full = reinterpret_cast<uint64_t*>(sm + ba(G)), *empty = full + ST_; const uint32_t base = sadr(sm);
  if (!tid) { for (int s = 0; s < ST_; ++s) { CB::init(full + s, 1); CB::init(empty + s, a1 - a0 + 1); } cutlass::arch::fence_barrier_init(); }
  __syncthreads();
  // no separate copy warp: with 256 threads each has 255 registers.  The first thread of the first active warpgroup issues tile n + LA when it starts tile n; LA = 2 leaves the other warpgroups one tile of slack
  // the copies of a tile are shared out: warp i of the first active warpgroup issues copy i.  Their bytes may arrive before the first thread has announced them; the phase ends only when its arrival and all bytes are in
  auto fetch = [&](int n) { const int s = n & (ST_ - 1); if (gp != a0 || n > me) return; if (n >= ST_) CB::wait(empty + s, (n / ST_ - 1) & 1);      // the whole warp waits: one thread looping alone would break the warp-wide instructions that follow
    if (!lane) { const long o = ((long)bt[n] * KV + hk) * B; char* p = sm + s * SL;
      if (!rg) { TB::arrive_and_expect_tx(full + s, SL); asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(sadr(p + 32768)), "l"(ST + o), "r"(1024), "r"(sadr(full + s)) : "memory"); }
      if (rg < 2) cute::SM90_TMA_LOAD_2D::copy(&TK, full + s, 0, p + rg * 8192, rg * 64, (int)o); else cute::SM90_TMA_LOAD_2D::copy(&TV, full + s, 0, p + rg * 8192, (rg - 2) * 64, (int)o); } };
  for (int n = 0; n < LA; ++n) fetch(n);
  if (gp < a0 || gp > a1) return;
  const int row[2] = {m0 + gp * 64 + rg * 16 + g, m0 + gp * 64 + rg * 16 + g + 8}; float qa[2]; const uint32_t qb = base + QA + gp * 16384;
  { char* W = sm + QA + gp * 16384 + rg * 16 * 128; float* qs = reinterpret_cast<float*>(sm + sa(G)) + gp * 64 + rg * 16; const int r0 = m0 + gp * 64 + rg * 16;      // the query rows are put on their grids here, once
    const uint2* qg = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(Q) + (long)h * D) + lane; uint2 x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = qg[(t0 + min(max(r0 + i, p0), p1 - 1)) * H * 32];
    const float p = scale16(x, lane), ip = rcp(p); if (!(lane & 1)) qs[lane >> 1] = p;
    #pragma unroll
    for (int i = 0; i < 16; ++i) reinterpret_cast<uint2*>(W + (lane >> 4) * 8192 + i * 128)[(lane & 15) ^ ((i & 7) << 1)] = toh(x[i], __shfl_sync(0xffffffffu, ip, i * 2));
    if (gp == 0) asm volatile("barrier.sync.aligned 1, 128;\n" ::: "memory"); else if (gp == 1) asm volatile("barrier.sync.aligned 2, 128;\n" ::: "memory"); else asm volatile("barrier.sync.aligned 3, 128;\n" ::: "memory");
    qa[0] = qs[g] * c0; qa[1] = qs[g + 8] * c0; }
 
  float acc[16][4], NX[8][4], Z[2] = {0.f, 0.f}, M[2] = {-1e9f, -1e9f}; const bool lead = !(tid & 127);
  #pragma unroll
  for (int i = 0; i < 64; ++i) acc[i >> 2][i & 3] = 0.f;
  auto scores = [&](int n, float (&S)[8][4]) { const int s = n & (ST_ - 1); CB::wait(full + s, (n / ST_) & 1); const uint32_t a = (1u << 16) | (qb >> 4), b = (1u << 16) | ((base + s * SL) >> 4); cute::warpgroup_arrive();
    #pragma unroll
    for (int k = 0; k < XK * 2; ++k) { const uint32_t o = (k >> 2) * 512 + (k & 3) * 2; if (!k) pS0(dsc(a), dsc(b), S); else pS(dsc(a + o), dsc(b + o), S, ScaleOut::One, std::make_index_sequence<32>{}); }
    cute::warpgroup_commit_batch(); };
  // one tile: NX holds its scores.  Once they are multiplied by alpha (into S), the products of the next tile are started into NX and run while this tile's weights are computed
  auto step = [&](int n, auto last) { const int s = n & (ST_ - 1); const float4* SF = reinterpret_cast<const float4*>(sm + s * SL + 32768); float S[8][4], T[8][4], be[16], r[2], kap[2]; uint32_t PA[4][4];
    fetch(n + LA); if constexpr (!AHEAD) { scores(n, NX); cute::warpgroup_wait<0>(); }
    #pragma unroll
    for (int q = 0; q < 16; ++q) { const float2 f = *reinterpret_cast<const float2*>(SF + (q >> 1) * 8 + 2 * t + (q & 1)); be[q] = f.y; S[q >> 1][q & 1] = NX[q >> 1][q & 1] * f.x; S[q >> 1][2 + (q & 1)] = NX[q >> 1][2 + (q & 1)] * f.x; }
    if constexpr (AHEAD && !last.value) scores(n + 1, NX);
    weights90<last.value>(S, PA, r, kap, Z, M, qa, be, t, n * B, row);
    // sum of weights times values, 64 features at a time: 32 result registers instead of 64, so nothing spills
    #pragma unroll
    for (int i = 0; i < 16; ++i) cute::warpgroup_fence_operand(PA[i >> 2][i & 3]);
    auto mix = [&](int half) { const uint32_t b = (1u << 16) | ((base + s * SL + 16384 + half * 8192) >> 4); cute::warpgroup_arrive();
      #pragma unroll
      for (int k = 0; k < XK; ++k) if (!k) pT0(PA[0], dsc(b), T); else pT(PA[k], dsc(b + k * 128), T, ScaleOut::One, std::make_index_sequence<32>{});
      cute::warpgroup_commit_batch(); cute::warpgroup_wait<0>(); };
    auto put = [&](int half) {
      #pragma unroll
      for (int ri = 0; ri < 2; ++ri) if (r[ri] != 1.f) {        // a power of two; the branch is the specification's condition for the flush
        #pragma unroll
        for (int i = half * 8; i < half * 8 + 8; ++i) { acc[i][2 * ri] = fz(acc[i][2 * ri] * r[ri]); acc[i][2 * ri + 1] = fz(acc[i][2 * ri + 1] * r[ri]); } }
      #pragma unroll
      for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[half * 8 + i][e] = __fmaf_rn(T[i][e], kap[e >> 1], acc[half * 8 + i][e]); };
    mix(0); put(0); mix(1); if (lead) CB::arrive(empty + s); put(1); };
  if constexpr (AHEAD) { scores(0, NX); cute::warpgroup_wait<0>(); }
  #pragma unroll 1
  for (int n = 0; n < mt; ++n) step(n, std::false_type{});
  step(mt, std::true_type{});
  #pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    if (row[ri] < p0 || row[ri] >= p1) continue; const float iz = rcp(Z[ri]); uint32_t* o = reinterpret_cast<uint32_t*>(O + ((t0 + row[ri]) * H + h) * D);
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i * 4 + t] = bf2(fz(acc[i][ri * 2] * iz), fz(acc[i][ri * 2 + 1] * iz));
  }
}
static bool tmap(Map* o, const void* p) {
  static auto f = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled"));
  const cuuint64_t dim[2] = {128, 0x7fffffc0}, st[1] = {256}; const cuuint32_t bx[2] = {64, 64}, es[2] = {1, 1};
  return f && f(o, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(p), dim, st, bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS; }
}
extern "C" int hb90_stream(void* s) { hbs::stream = (cudaStream_t)s; return 0; }
static int V90 = -1; extern "C" void hb90_shape(int v) { V90 = v; }      // for tests; -1 = by size
template <int G, bool AHEAD, int LA> static int go90(const uint16_t* Q, const uint16_t* KO, const uint16_t* VO, const float4* ST, uint16_t* O, const Seq sq, int N, int H, int KV) {
  hba::Map a, b; if (!hba::tmap(&a, KO) || !hba::tmap(&b, VO)) return -5; auto* f = hba::attn<G, AHEAD, LA>; if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, hba::smt(G))) return -6;
  f<<<dim3(H, N / (64 * G) + 2 * sq.n), G * 128, hba::smt(G), hbs::stream>>>(a, b, (const uint4*)Q, (const uint4*)ST, O, sq, H, KV, 0.12751743082459868f); return (int)cudaGetLastError(); }
extern "C" int hbp_prompt90(const uint16_t* Q, const uint16_t* KO, const uint16_t* VO, const float4* ST, uint16_t* O, const int* qs, const int* len, const int* bt, int n, int nb, int N, int H, int KV) {
  const Seq sq = {qs, len, bt, n, nb}; const int v = V90 >= 0 ? V90 : 1;
#define A_ (Q, KO, VO, ST, O, sq, N, H, KV)
  return v == 0 ? go90<2, true, 2> A_ : go90<3, false, 2> A_; }
extern "C" int hb90_prove(unsigned long long* c) {      // c[0..2]: floats in the ranges above for which rcp, root, d4088 differ from the library
  auto e = [](int k) { return (uint32_t)(127 + k) << 23; }; hba::prove<<<4096, 256>>>(c, e(-100), e(120) + 1, 0); hba::prove<<<4096, 256>>>(c + 1, e(0), e(10), 1); hba::prove<<<4096, 256>>>(c + 2, e(0), e(5), 2); return (int)cudaGetLastError(); }

