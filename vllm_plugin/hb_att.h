// HB-Attention: causal attention whose bits do not depend on batch, length or evaluation order.  CUDA C++, SM75 or newer.
//   q, k -> integers with 2-norm <= 4096        (Cauchy-Schwarz: every partial sum of q.k  <= 2^24, so FP32 adds it exactly)
//   w    -> integers with 1-norm <= 8192 per tile, |v| <= 2047   (Hoelder: every partial sum of w.v <= 2^24)
//   w is stored as FP16 multiples of 2^-24: FP16 subnormals have constant spacing, so the conversion itself rounds to the integer grid.
// One tensor-core product for QK^T and one for AHEAD_V, as in FlashAttention.  Proofs: Theorems 1-3 of the paper
// Build: nvcc -O3 --fmad=false -shared -Xcompiler -fPIC -arch=sm_89 -o libhb.so hb_attention.cu
// A100 version (2026-12-17): hb_attention.cu with fewer address and rounding instructions.  Same arithmetic, same bits; checked by experiments/t32_att.py.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define P1 0.693283007f
#define P2 0.242211055f
#define P3 0.0550082854f
#define Q1 0.695f
#define Q2 0.2403f

#include <stdint.h>
namespace hb {
constexpr int D = 128, B = 64;
#if defined(MAXB)     // baseline: 128 * 362^2 <= 2^24 and 64 * 512 * 512 = 2^24
#define QGRID 362.f
#define VGRID 512.f
#define UGRID 512.f
#elif defined(INT8B)
#define QGRID 127.f
#define VGRID 127.f
#define UGRID 255.f
#else
#define VGRID 2047.f
#endif
__device__ __forceinline__ uint32_t h2u(half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ float bf(uint32_t b) { return __int_as_float((int)(b << 16)); }
// GPUs disagree on FP32 subnormals (Apple flushes them), so the specification itself drops everything below 2^-100 to +0
__device__ __forceinline__ float fz(float x) { return fabsf(x) < 7.888609052210118e-31f ? 0.f : x; }
__device__ __forceinline__ float p2(float n) { return n < -64.f ? 0.f : __int_as_float(((int)n + 127) << 23); }
// one row per warp, 64 rows per block.  MODE 0: 2-norm grid (q, k).  MODE 1: max grid (v) with prefix maximum.
template <int MODE> __device__ __forceinline__ float prep_one(const uint16_t* __restrict__ X, uint16_t* __restrict__ O, int lane, int sw = 0) {
  const uint2 raw = reinterpret_cast<const uint2*>(X)[lane];
  float x[4] = {bf(raw.x & 0xffff), bf(raw.x >> 16), bf(raw.y & 0xffff), bf(raw.y >> 16)}; int e = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) e = max(e, (__float_as_int(x[i]) >> 23) & 255);
  #pragma unroll
  for (int s = 16; s; s >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, s));
  e = min(max(e, 1), 253); const float dn = __int_as_float((254 - e) << 23), up = __int_as_float(e << 23);   // 2^-(e-127), 2^(e-127)
  #pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= dn;
  float n;
  if (MODE == 0) {
    n = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]);
    #pragma unroll
    for (int s = 16; s; s >>= 1) n += __shfl_xor_sync(0xffffffffu, n, s);
    n = sqrtf(n);
  } else {
    n = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    #pragma unroll
    for (int s = 16; s; s >>= 1) n = fmaxf(n, __shfl_xor_sync(0xffffffffu, n, s));
  }
  if (MODE == 1) n = fmaxf(n, __int_as_float(max(127 - 29 + 127 - e, 1) << 23));      // beta = n / 2047 * 2^(e-127) >= 2^-40
  const float G = MODE == 0 ? 4088.f : 2047.f; const float s = n > 0.f ? G / n : 0.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = rintf(x[i] * s);
  uint2 o; o.x = h2u(__floats2half2_rn(x[0], x[1])); o.y = h2u(__floats2half2_rn(x[2], x[3]));
  reinterpret_cast<uint2*>(O)[lane ^ (sw << 1)] = o; return (n / G) * up;
}
// N rows of a warp at once (N = 8 or 16).  The rows share the reduction: at every level a lane hands half of its rows to its partner and keeps the other half,
// so N rows need N shuffles instead of 5 N, and the square roots and divisions are spread over the lanes.  Every row is still added in the tree 16, 8, 4, 2, 1.
template <int N, int S, class F> __device__ __forceinline__ float join(const float* v, int lane, F op) {   // returns the result of row own(lane)
  if constexpr (N > 1) { const bool hi = lane & S; float u[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; ++i) { const float a = hi ? v[i] : v[i + N / 2], k = hi ? v[i + N / 2] : v[i]; u[i] = op(k, __shfl_xor_sync(0xffffffffu, a, S)); }
    return join<N / 2, S / 2>(u, lane, op); }
  else if constexpr (S > 0) { const float u = op(v[0], __shfl_xor_sync(0xffffffffu, v[0], S)); return join<1, S / 2>(&u, lane, op); }
  else return v[0];
}
// Scales of N rows (row own(lane) = the top log2 N bits of the lane number).  MODE 0: 2-norm / 4088 (q, k).  MODE 1: largest magnitude / 2047 (v).
template <int N, int MODE> __device__ __forceinline__ float scale_rows(const uint2 (&x)[N], int lane) {
  float e[N], n[N];
  #pragma unroll
  for (int i = 0; i < N; ++i) { const uint32_t a = x[i].x & 0x7fff7fffu, b = x[i].y & 0x7fff7fffu; e[i] = __uint_as_float(max(max(a >> 16, a & 0xffffu), max(b >> 16, b & 0xffffu)) << 16); }   // largest magnitude in BF16
  const float big = join<N, 16>(e, lane, [](float p, float q) { return __uint_as_float(max(__float_as_uint(p), __float_as_uint(q))); });
  if (MODE) return fmaxf(big / VGRID, 9.094947017729282e-13f);
#if defined(MAXB) || defined(INT8B)
  return fmaxf(big / QGRID, 7.888609052210118e-31f);
#endif
                  // beta >= 2^-40
  const int eo = min(max((int)(__float_as_uint(big) >> 23), 1), 253);           // the squares are taken at exponent 0, so they neither overflow nor vanish
  #pragma unroll
  for (int i = 0; i < N; ++i) { const float s = __int_as_float((254 - __shfl_sync(0xffffffffu, eo, i * (32 / N))) << 23), a = bf(x[i].x & 0xffff) * s, b = bf(x[i].x >> 16) * s, c = bf(x[i].y & 0xffff) * s, d = bf(x[i].y >> 16) * s; n[i] = (a * a + b * b) + (c * c + d * d); }
  return fmaxf((sqrtf(join<N, 16>(n, lane, [](float p, float q) { return p + q; })) / 4088.f) * __int_as_float(eo << 23), 7.888609052210118e-31f);
}
__device__ __forceinline__ uint32_t toh(uint32_t x, float s) { return h2u(__floats2half2_rn(rintf(bf(x & 0xffff) * s), rintf(bf(x >> 16) * s))); }
__device__ __forceinline__ uint2 toh(uint2 x, float s) { return make_uint2(toh(x.x, s), toh(x.y, s)); }
// Every key has its own scale, so no scale depends on another key.
__global__ void __launch_bounds__(256) prep_kv(const uint16_t* __restrict__ K, const uint16_t* __restrict__ V, uint16_t* __restrict__ KO, uint16_t* __restrict__ VO, float4* __restrict__ ST) {
  __shared__ float a[B], b[B]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, tid = threadIdx.x; const long r0 = (long)blockIdx.x * B + w * 8, o0 = r0 * D;
  const uint2 *kp = reinterpret_cast<const uint2*>(K + o0) + lane, *vp = reinterpret_cast<const uint2*>(V + o0) + lane; uint2 *ko = reinterpret_cast<uint2*>(KO + o0) + lane, *vo = reinterpret_cast<uint2*>(VO + o0) + lane, k[8], v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { k[i] = kp[i * 32]; v[i] = vp[i * 32]; }
  const float p = scale_rows<8, 0>(k, lane), q = scale_rows<8, 1>(v, lane), ip = 1.f / p, iq = 1.f / q;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { ko[i * 32] = toh(k[i], __shfl_sync(0xffffffffu, ip, i * 4)); vo[i * 32] = toh(v[i], __shfl_sync(0xffffffffu, iq, i * 4)); }
  if (!(lane & 3)) { a[w * 8 + (lane >> 2)] = p; b[w * 8 + (lane >> 2)] = q; } __syncthreads();
  if (tid < B) ST[(long)blockIdx.x * B + tid] = make_float4(a[tid], b[tid], 0.f, 0.f);
}
__device__ __forceinline__ uint32_t sadr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cpa(void* s, const void* g) { asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(sadr(s)), "l"(g)); }
__device__ __forceinline__ void cpcommit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cpwait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
#else   // Turing has no cp.async: plain loads, same arithmetic
__device__ __forceinline__ void cpa(void* s, const void* g) { *reinterpret_cast<uint4*>(s) = *reinterpret_cast<const uint4*>(g); }
__device__ __forceinline__ void cpcommit() {}
template <int N> __device__ __forceinline__ void cpwait() {}
#endif
__device__ __forceinline__ void ldm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sadr(p))); }
#ifndef AHEAD_S      // how many loads are issued ahead of the products (speed only)
#define AHEAD_S 1
#endif
#ifndef AHEAD_V
#define AHEAD_V 2
#endif
__device__ __forceinline__ void ldm4a(uint32_t* r, uint32_t a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
__device__ __forceinline__ void ldm4ta(uint32_t* r, uint32_t a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a)); }
__device__ __forceinline__ void ldm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sadr(p))); }
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
// first product of a sum: the accumulator input is the zero register, nothing to clear
__device__ __forceinline__ void mma0(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
    : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.f)); }
#else   // Turing multiplies 8 features at a time; exact sums do not see the difference
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b)); }
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) { mma8(c, a[0], a[1], b[0]); mma8(c, a[2], a[3], b[1]); }
#endif
#if __CUDA_ARCH__ < 800
__device__ __forceinline__ void mma0(float* c, const uint32_t* a, const uint32_t* b) { c[0] = c[1] = c[2] = c[3] = 0.f; mma(c, a, b); }
#endif
__device__ __forceinline__ int ix(int i) { return i ^ ((i >> 4) & 7); }
#if defined(MAXB) || defined(INT8B)
#define GNUM (UGRID / 16777216.f)
#define KNUM (16777216.f / UGRID)
#define SOP mx                /* the largest weight, not their sum, sets the grid */
#define SSH(a, b) fmaxf(a, b)
#else
#define GNUM 4.85420227e-4f   /* 8144 2^-24 */
#define KNUM 2060.07080f      /* 2^24 / 8144 */
#define SOP add
#define SSH(a, b) ((a) + (b))
#endif
// DG: the last tile, which contains the causal diagonal.  Both rows of a lane advance together and every sum is a tree, so no operation waits for a chain of additions.
__device__ __forceinline__ float p2m(float n) { return n < -64.f ? 0.f : __int_as_float(__float_as_int(n + 12583039.f) << 23); }      // 2^n for an integer -64 <= n <= 0
template <int N, class F> __device__ __forceinline__ float tree(const float* v, F op) { if constexpr (N == 1) return v[0]; else return op(tree<N / 2>(v, op), tree<N / 2>(v + N / 2, op)); }
template <bool DG> __device__ __forceinline__ void weights(float (&S)[8][4], uint32_t (&PA)[4][4], float (&r)[2], float (&kap)[2], float (&Z)[2], float (&M)[2], const float (&qa)[2], const float4* SF, int t, int base, const int (&row)[2]) {
  auto add = [](float a, float b) { return a + b; }; auto mx = [](float a, float b) { return fmaxf(a, b); };
  float be[16], m[2], d[2], s[2], gg[2];
  { float al[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) { const float2 f = *reinterpret_cast<const float2*>(SF + (q >> 1) * 8 + 2 * t + (q & 1)); al[q] = f.x; be[q] = f.y; }
    #pragma unroll
    for (int q = 0; q < 16; ++q) { S[q >> 1][q & 1] *= al[q]; S[q >> 1][2 + (q & 1)] *= al[q]; }
 }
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
      const float k = y + 12582912.f, f = y - rintf(y); float p = __fmaf_rn(P3, f, P2); p = __fmaf_rn(p, f, P1); p = __fmaf_rn(p, f, 1.f); p = __int_as_float(__float_as_int(p) + (__float_as_int(k) << 23));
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
#ifndef STG
#define STG 2
#endif
#if STG == 1        // Turing (64 KB of shared memory): 64 query rows per block
#ifndef NW          // warps per block, 16 query rows each; never changes a bit
#define NW 4
#endif
constexpr int NT = NW * 32, QT = NW / 4;
__global__ void __launch_bounds__(NT) attn(const uint4* __restrict__ Q, const uint4* __restrict__ K, const uint4* __restrict__ V,
                                            const uint4* __restrict__ ST, uint16_t* __restrict__ O, int L, int share, float c0) {
  extern __shared__ __align__(16) char sm[]; uint4* SK = reinterpret_cast<uint4*>(sm); uint4* SV = SK + 1024; uint4* SS = SV + 1024; const float4* SF = reinterpret_cast<const float4*>(SS);
  const int h = blockIdx.x, m0 = (gridDim.y - 1 - blockIdx.y) * NW * 16, tid = threadIdx.x, lane = tid & 31, rg = tid >> 5, mt = (m0 + rg * 16) / B, me = m0 / B + QT - 1, g = lane >> 2, t = lane & 3, mi = lane >> 3, rr = lane & 7;
  const long hb = (long)h * L, kb = (long)(h / share) * L; const uint4 *sg = ST + kb;
  const uint4 *kg = K + kb * 16, *vg = V + kb * 16;
  #pragma unroll
  for (int i = tid; i < 1024; i += NT) cpa(SK + ix(i), kg + i);
  cpcommit();
  const int row[2] = {m0 + rg * 16 + g, m0 + rg * 16 + g + 8}; float qa[2]; uint32_t QR[8][4];
  { // the query tile is put on its grid here: each query row is read from memory once and never written back
    uint16_t* W = reinterpret_cast<uint16_t*>(QT > 1 ? SS + 64 : SV) + rg * 16 * D; float* qs = reinterpret_cast<float*>(SS) + rg * 16; 
    const uint2* qg = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(Q) + (hb + m0 + rg * 16) * D) + lane; uint2 x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = qg[i * 32];
    const float p = scale_rows<16, 0>(x, lane), ip = 1.f / p; if (!(lane & 1)) qs[lane >> 1] = p;
    #pragma unroll
    for (int i = 0; i < 16; ++i) reinterpret_cast<uint2*>(W + i * D)[lane ^ ((i & 7) << 1)] = toh(x[i], __shfl_sync(0xffffffffu, ip, i * 2));
    __syncthreads(); qa[0] = qs[g] * c0; qa[1] = qs[g + 8] * c0;
    #pragma unroll
    for (int s = 0; s < 8; ++s) ldm4(QR[s], (QT > 1 ? SS + 64 : SV) + ix((rg * 16 + (mi & 1) * 8 + rr) * 16 + s * 2 + (mi >> 1)));
  }
  float acc[16][4], Z[2] = {0.f, 0.f}, M[2] = {-1e9f, -1e9f};
  #pragma unroll
  for (int i = 0; i < 16; ++i) for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
  cpwait<0>(); __syncthreads();
  for (int n = 0; n <= me; ++n) { const bool on = QT == 1 || n <= mt;      // the upper half of a 128-row block has nothing to do in the last tile
    const uint4* vn = vg + n * 1024L;
    #pragma unroll
    for (int i = tid; i < 1024; i += NT) cpa(SV + ix(i), vn + i);
    if (tid < 64) cpa(SS + tid, sg + n * 64 + tid);
    cpcommit();
    float S[8][4], T[16][4], r[2], kap[2]; uint32_t PA[4][4];
    if (on) {
#ifdef OPT_PRE      // FlashAttention's gemm_rs pattern: the next shared-memory load is issued before the current products
    { uint32_t Bk[2][4][4];
      auto ld = [&](int s) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) ldm4(Bk[s & 1][b], SK + ix((b * 16 + (mi >> 1) * 8 + rr) * 16 + s * 2 + (mi & 1))); };
      ld(0);
      #pragma unroll
      for (int s = 0; s < 8; ++s) { if (s < 7) ld(s + 1);
        #pragma unroll
        for (int b = 0; b < 4; ++b) { if (s) { mma(S[2 * b], QR[s], Bk[s & 1][b]); mma(S[2 * b + 1], QR[s], Bk[s & 1][b] + 2); } else { mma0(S[2 * b], QR[0], Bk[0][b]); mma0(S[2 * b + 1], QR[0], Bk[0][b] + 2); } } } }
#else
    #pragma unroll
    for (int s = 0; s < 8; ++s)
      #pragma unroll
      for (int b = 0; b < 4; ++b) { uint32_t Bk[4]; ldm4(Bk, SK + ix((b * 16 + (mi >> 1) * 8 + rr) * 16 + s * 2 + (mi & 1))); if (s) { mma(S[2 * b], QR[s], Bk); mma(S[2 * b + 1], QR[s], Bk + 2); } else { mma0(S[2 * b], QR[0], Bk); mma0(S[2 * b + 1], QR[0], Bk + 2); } }
#endif
    }
    cpwait<0>(); __syncthreads();
    if (n < me) { const uint4* kn = kg + (n + 1) * 1024L;
      #pragma unroll
      for (int i = tid; i < 1024; i += NT) cpa(SK + ix(i), kn + i);
    }
    cpcommit();
    if (on) {
    if (n < mt) weights<false>(S, PA, r, kap, Z, M, qa, SF, t, n * B, row); else weights<true>(S, PA, r, kap, Z, M, qa, SF, t, n * B, row);
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      #pragma unroll
      for (int nb = 0; nb < 16; nb += 2) { uint32_t Bv[4]; ldm4t(Bv, SV + ix((kk * 16 + (mi & 1) * 8 + rr) * 16 + nb + (mi >> 1))); if (kk) { mma(T[nb], PA[kk], Bv); mma(T[nb + 1], PA[kk], Bv + 2); } else { mma0(T[nb], PA[0], Bv); mma0(T[nb + 1], PA[0], Bv + 2); } }
    if (r[0] != 1.f || r[1] != 1.f) {        // a power of two; the branch is the specification's condition for the flush
      #pragma unroll
      for (int i = 0; i < 16; ++i) for (int e = 0; e < 4; ++e) if (r[e >> 1] != 1.f) acc[i][e] = fz(acc[i][e] * r[e >> 1]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) for (int e = 0; e < 4; ++e) acc[i][e] = __fmaf_rn(T[i][e], kap[e >> 1], acc[i][e]);
    }
    cpwait<0>(); __syncthreads();
  }
  #pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    const float iz = 1.f / Z[ri]; uint32_t* o = reinterpret_cast<uint32_t*>(O + (hb + row[ri]) * D);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { uint32_t u[2];
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) { const uint32_t a = __float_as_uint(fz(acc[i][ri * 2 + cc] * iz)); u[cc] = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
      o[i * 4 + t] = u[0] | (u[1] << 16); }
  }
}
#else               // Ampere and newer
// 128 query rows per block, 8 warps of 16 rows.  K and V tiles arrive in rings of 2 and 3 buffers, with one barrier per tile.
// Warps 0-3 run half a step behind warps 4-7: while one group uses the tensor cores the other computes weights.  None of this changes a bit.
constexpr int NT = 256;
constexpr int KR = 2;
constexpr size_t SMB = (KR + 3) * 16384 + 3 * 1024;
__global__ void __launch_bounds__(NT) attn(const uint4* __restrict__ Q, const uint4* __restrict__ K, const uint4* __restrict__ V, const uint4* __restrict__ ST, uint16_t* __restrict__ O, int L, int share, float c0) {
  extern __shared__ __align__(16) char sm[]; uint4* K0 = reinterpret_cast<uint4*>(sm); uint4* V0 = K0 + KR * 1024; uint4* S0 = V0 + 3072;
  const int h = blockIdx.x, m0 = (gridDim.y - 1 - blockIdx.y) * 128, tid = threadIdx.x, lane = tid & 31, rg = tid >> 5, me = m0 / B + 1, g = lane >> 2, t = lane & 3, mi = lane >> 3, rr = lane & 7; const bool late = rg < 4; const int mt = late ? me - 1 : me;
  const long hb = (long)h * L, kb = (long)(h / share) * L; const uint4 *kg = K + kb * 16, *vg = V + kb * 16, *sg = ST + kb;
  const uint32_t lo_ = (uint32_t)ix(tid) * 16, kl = sadr(K0) + lo_, vl = sadr(V0) + lo_; const uint4 *kt = kg + tid, *vt = vg + tid;      // ix(tid + 256 j) = ix(tid) + 256 j
  auto load = [&](int n) { const uint32_t sk = kl + (n & 1) * 16384, sv = vl + (n % 3) * 16384; const uint4 *a = kt + n * 1024L, *b = vt + n * 1024L;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(sk + j * 4096), "l"(a + j * 256)); asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(sv + j * 4096), "l"(b + j * 256)); }
    if (tid < 64) cpa(S0 + (n % 3) * 64 + tid, sg + n * 64 + tid); cpcommit(); };
  load(0);
  const int row[2] = {m0 + rg * 16 + g, m0 + rg * 16 + g + 8}; float qa[2]; uint32_t QR[8][4];
  { uint16_t* W = reinterpret_cast<uint16_t*>(V0 + 1024) + rg * 16 * D; float* qs = reinterpret_cast<float*>(S0 + 64) + rg * 16;      // the query rows are put on their grids here, once
    const uint2* qg = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(Q) + (hb + m0 + rg * 16) * D) + lane; uint2 x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = qg[i * 32];
    const float p = scale_rows<16, 0>(x, lane), ip = 1.f / p; if (!(lane & 1)) qs[lane >> 1] = p;
    #pragma unroll
    for (int i = 0; i < 16; ++i) reinterpret_cast<uint2*>(W + i * D)[lane ^ ((i & 7) << 1)] = toh(x[i], __shfl_sync(0xffffffffu, ip, i * 2));
    __syncthreads(); qa[0] = qs[g] * c0; qa[1] = qs[g + 8] * c0;
    #pragma unroll
    for (int s = 0; s < 8; ++s) ldm4(QR[s], V0 + 1024 + ix((rg * 16 + (mi & 1) * 8 + rr) * 16 + s * 2 + (mi >> 1)));
  }
  float acc[16][4], Z[2] = {0.f, 0.f}, M[2] = {-1e9f, -1e9f}, S[8][4];
  #pragma unroll
  for (int i = 0; i < 16; ++i) for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
  #pragma unroll
  for (int i = 0; i < 32; ++i) S[i >> 2][i & 3] = 0.f;
  // Shared-memory addresses are worked out once per lane: ix() only flips the low bits of the column, so four offsets per tile are enough and the rest are constants.  No value changes.
  uint32_t ka[4], va[4]; const uint32_t ks0 = sadr(K0), vs0 = sadr(V0);
  #pragma unroll
  for (int j = 0; j < 4; ++j) { ka[j] = (((mi >> 1) * 8 + rr) * 16 + ((j ^ (rr >> 1)) * 2 + ((mi & 1) ^ (rr & 1)))) * 16; va[j] = (((mi & 1) * 8 + rr) * 16 + ((j ^ (rr >> 1)) * 2 + ((mi >> 1) ^ (rr & 1)))) * 16; }
  auto scores = [&](int n) { const uint32_t sk = ks0 + (n & 1) * 16384; uint32_t Bk[AHEAD_S + 1][4][4], A[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) A[j] = sk + ka[j];
    auto ld = [&](int s) {
      #pragma unroll
      for (int b = 0; b < 4; ++b) ldm4a(Bk[s % (AHEAD_S + 1)][b], A[s & 3] + b * 4096 + (s >> 2) * 128); };
    #pragma unroll
    for (int s = 0; s < AHEAD_S; ++s) ld(s);
    #pragma unroll
    for (int s = 0; s < 8; ++s) { if (s + AHEAD_S < 8) ld(s + AHEAD_S);
      #pragma unroll
      for (int b = 0; b < 4; ++b) { uint32_t* B_ = Bk[s % (AHEAD_S + 1)][b]; if (s) { mma(S[2 * b], QR[s], B_); mma(S[2 * b + 1], QR[s], B_ + 2); } else { mma0(S[2 * b], QR[0], B_); mma0(S[2 * b + 1], QR[0], B_ + 2); } } } };
  auto mix = [&](int n) { const uint32_t sv = vs0 + (n % 3) * 16384; const float4* SF = reinterpret_cast<const float4*>(S0 + (n % 3) * 64); float T[16][4], r[2], kap[2]; uint32_t PA[4][4];
    if (n < mt) weights<false>(S, PA, r, kap, Z, M, qa, SF, t, n * B, row); else weights<true>(S, PA, r, kap, Z, M, qa, SF, t, n * B, row);
    { uint32_t Bv[AHEAD_V + 1][4], A[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) A[j] = sv + va[j];
      auto ld = [&](int q) { const int kk = q >> 3, nb = q & 7; ldm4ta(Bv[q % (AHEAD_V + 1)], A[nb & 3] + kk * 4096 + (nb >> 2) * 128); };
      #pragma unroll
      for (int q = 0; q < AHEAD_V; ++q) ld(q);
      #pragma unroll
      for (int q = 0; q < 32; ++q) { const int kk = q >> 3, nb = (q & 7) * 2; uint32_t* B_ = Bv[q % (AHEAD_V + 1)]; if (q + AHEAD_V < 32) ld(q + AHEAD_V);
        if (kk) { mma(T[nb], PA[kk], B_); mma(T[nb + 1], PA[kk], B_ + 2); } else { mma0(T[nb], PA[0], B_); mma0(T[nb + 1], PA[0], B_ + 2); } } }
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) if (r[ri] != 1.f) {        // a power of two; the branch is the specification's condition for the flush
      #pragma unroll
      for (int i = 0; i < 16; ++i) { acc[i][2 * ri] = fz(acc[i][2 * ri] * r[ri]); acc[i][2 * ri + 1] = fz(acc[i][2 * ri + 1] * r[ri]); } }
    #pragma unroll
    for (int i = 0; i < 16; ++i) for (int e = 0; e < 4; ++e) acc[i][e] = __fmaf_rn(T[i][e], kap[e >> 1], acc[i][e]); };
  cpwait<0>(); __syncthreads();
  for (int n = 0; n <= me; ++n) {
    if (n < me) load(n + 1);
    const int a = late ? n - 1 : n;
    if (!late) scores(n);
    if (a >= 0) mix(a);
    if (late && n <= mt) scores(n);
    cpwait<0>(); __syncthreads();
  }
  #pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    const float iz = 1.f / Z[ri]; uint32_t* o = reinterpret_cast<uint32_t*>(O + (hb + row[ri]) * D);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { uint32_t u[2];
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) { const uint32_t a = __float_as_uint(fz(acc[i][ri * 2 + cc] * iz)); u[cc] = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
      o[i * 4 + t] = u[0] | (u[1] << 16); }
  }
}
#endif
#if STG == 1
constexpr size_t SMB = 2 * 16384 + 1024;
#endif
// tensor-core exactness probe: C = A B^T for integer-valued fp16 rows, 16 x 8 rows per block, K order forward / reversed
__global__ void probe(const uint16_t* __restrict__ A, const uint16_t* __restrict__ Bm, float* __restrict__ C, int rev) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3; const uint16_t *a = A + (long)blockIdx.x * 16 * D, *b = Bm + (long)blockIdx.x * 8 * D; float c[4] = {0, 0, 0, 0};
  for (int s0 = 0; s0 < 8; ++s0) { const int s = rev ? 7 - s0 : s0; uint32_t x[4], y[2];
    for (int e = 0; e < 4; ++e) x[e] = *reinterpret_cast<const uint32_t*>(a + (g + (e & 1) * 8) * D + s * 16 + (e >> 1) * 8 + 2 * t);
    for (int e = 0; e < 2; ++e) y[e] = *reinterpret_cast<const uint32_t*>(b + g * D + s * 16 + e * 8 + 2 * t);
    mma(c, x, y); }
  for (int e = 0; e < 4; ++e) C[(long)blockIdx.x * 128 + (g + (e >> 1) * 8) * 8 + 2 * t + (e & 1)] = c[e];
}
}

using namespace hb;
// Q [H*L,128], K and V [Hkv*L,128] in BF16, O like Q; KO, VO: scratch like K; ST: scratch float4 [Hkv*L]
// Heads are processed in groups that share one scratch area, so the integer copies of K and V stay in the L2 cache; the grouping never changes a bit.
#ifndef SCR
#define SCR 67108864      // scratch per operand in bytes
#endif
extern "C" int hb_attention(const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O, uint16_t* KO, uint16_t* VO, float4* ST, int H, int Hkv, int L) {
  cudaFuncSetAttribute(hb::attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMB); const int sh = H / Hkv, G = max(1, min(Hkv, (int)(SCR / ((long)L * D * 2)))); const long w = (long)L * D;
  for (int g = 0; g < Hkv; g += G) { const int n = min(G, Hkv - g);
    prep_kv<<<n * (L / 64), 256>>>(K + g * w, V + g * w, KO, VO, ST);
    hb::attn<<<dim3(n * sh, L / (NT / 2)), NT, SMB>>>((const uint4*)(Q + g * sh * w), (const uint4*)KO, (const uint4*)VO, (const uint4*)ST, O + g * sh * w, L, sh, 0.12751743082459868f); }
  return (int)cudaGetLastError();
}
extern "C" int hb_probe(const uint16_t* A, const uint16_t* Bm, float* C, int blocks, int rev) { probe<<<blocks, 32>>>(A, Bm, C, rev); return (int)cudaGetLastError(); }


extern "C" int hb_prep_kv(const uint16_t* K, const uint16_t* V, uint16_t* KO, uint16_t* VO, float4* ST, int Hkv, int L) { prep_kv<<<Hkv * (L / 64), 256>>>(K, V, KO, VO, ST); return (int)cudaGetLastError(); }
extern "C" int hb_attn_only(const uint16_t* Q, uint16_t* O, uint16_t* KO, uint16_t* VO, float4* ST, int H, int Hkv, int L) { const long w = (long)Hkv * L * D;
  cudaFuncSetAttribute(hb::attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMB);
  hb::attn<<<dim3(H, L / (NT / 2)), NT, SMB>>>((const uint4*)Q, (const uint4*)KO, (const uint4*)VO, (const uint4*)ST, O, L, H / Hkv, 0.12751743082459868f); return (int)cudaGetLastError(); }
