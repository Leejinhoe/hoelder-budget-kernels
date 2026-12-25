// HB attention with a KV cache: one new query per head against the cached keys.  Same specification as attn() in hb_attention.cu, so the same bits as the full causal pass.
//   cache: KO, VO = integer rows [B*KV, Lm, 128], ST = their scales.  A key's integers and scale depend on that key only, so a cached row is never touched again.
//   64-key tiles start at position 0 of the sequence, as in the full pass.  All sums of a tile are exact, except the two weight sums, whose tree is the full pass's tree.
//   Tiles are independent until the running (acc, Z, M) step, which visits them in order.  So every warp takes a whole tile, and warp 0 joins them.  FP32 units only: works on every GPU.
#include "hb_att.h"
#include "hb_wide.h"
namespace hbd {
using namespace hb;
__device__ __forceinline__ float2 h2(uint32_t u) { return __half22float2(*reinterpret_cast<half2*>(&u)); }
// new key and value rows of head i of sequence b go to position pos[b]
__global__ void put(const uint16_t* __restrict__ K, const uint16_t* __restrict__ V, uint16_t* __restrict__ KO, uint16_t* __restrict__ VO, float4* __restrict__ ST, const int* __restrict__ pos, int KV, int Lm) {
  const int lane = threadIdx.x; const long i = blockIdx.x, o = i * Lm + pos[i / KV]; const uint2 k[1] = {reinterpret_cast<const uint2*>(K + i * D)[lane]}, v[1] = {reinterpret_cast<const uint2*>(V + i * D)[lane]};
  const float p = scale_rows<1, 0>(k, lane), q = scale_rows<1, 1>(v, lane), ip = 1.f / p, iq = 1.f / q;
  reinterpret_cast<uint2*>(KO + o * D)[lane] = toh(k[0], ip); reinterpret_cast<uint2*>(VO + o * D)[lane] = toh(v[0], iq); if (!lane) ST[o] = make_float4(p, q, 0.f, 0.f);
}
#ifndef LB
#define LB 16        // rows loaded together, so that a warp waits once per LB rows; never changes a bit
#endif
constexpr int NWP = 8;
__global__ void __launch_bounds__(NWP * 32) dec(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KO, const uint16_t* __restrict__ VO, const float4* __restrict__ ST, uint16_t* __restrict__ O, const int* __restrict__ pos, int H, int KV, int Lm, float c0) {
  __shared__ float TT[NWP][D], DSM[NWP][3]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, i = blockIdx.x, b = i / H, row = pos[b], last = row / B; const long kb = (long)(b * KV + (i % H) / (H / KV)) * Lm;
  const uint2 x[1] = {reinterpret_cast<const uint2*>(Q + (long)i * D)[lane]}; const float qs = scale_rows<1, 0>(x, lane), qa = qs * c0; const uint2 qi = toh(x[0], 1.f / qs); const float2 q0 = h2(qi.x), q1 = h2(qi.y);
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, Z = 0.f, M = -1e9f;
  auto add = [](float a, float c) { return a + c; };
  for (int n0 = 0; n0 <= last; n0 += NWP) { const int n = n0 + w;
    if (n <= last) { const long o = kb + (long)n * B; const uint2 *k = reinterpret_cast<const uint2*>(KO + o * D) + lane, *v = reinterpret_cast<const uint2*>(VO + o * D) + lane; float S[2], be[2], p[2], m = -1e30f; bool in[2];
      // leaf j of the 64-leaf tree is key (j & 15 >> 1) * 8 + 2 * (j >> 4) + (j & 1); lane l owns leaves 2l and 2l + 1
      auto key = [](int j) { return ((j & 15) >> 1) * 8 + 2 * (j >> 4) + (j & 1); };
      #pragma unroll
      for (int e = 0; e < 2; ++e) { float s[32];
        #pragma unroll
        for (int l0 = 0; l0 < 32; l0 += LB) { uint2 ub[LB];
          #pragma unroll
          for (int j = 0; j < LB; ++j) ub[j] = k[min(key(2 * (l0 + j) + e), row - n * B) * 32];
          #pragma unroll
          for (int l = l0; l < l0 + LB; ++l) { const uint2 u = ub[l - l0]; const float2 a = h2(u.x), c = h2(u.y); s[l] = __fmaf_rn(q0.x, a.x, __fmaf_rn(q0.y, a.y, __fmaf_rn(q1.x, c.x, q1.y * c.y))); } }     // integers: exact.  Slots past the newest token are not read (the newest row is loaded instead): they are masked by in[] below and their weight is 0
        S[e] = join<32, 16>(s, lane, add); const int c = key(2 * lane + e); const float2 f = *reinterpret_cast<const float2*>(ST + o + c); S[e] *= f.x; be[e] = f.y; in[e] = n * B + c <= row; m = fmaxf(m, in[e] ? S[e] : -1e30f); }
      #pragma unroll
      for (int l = 1; l < 32; l <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
      m = ceilf(m * qa);
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const float y = fmaxf(__fmaf_rn(S[e], qa, -m), -60.f), kk = y + 12582912.f, f = y - (kk - 12582912.f);
        float t = __fmaf_rn(P3, f, P2); t = __fmaf_rn(t, f, P1); t = __fmaf_rn(t, f, 1.f); t = __int_as_float(__float_as_int(t) + (__float_as_int(kk) << 23)); p[e] = in[e] ? t : 0.f; S[e] = in[e] ? t * be[e] : 0.f; }
      float d = p[0] + p[1], s = S[0] + S[1];
      #pragma unroll
      for (int l = 1; l < 32; l <<= 1) { const float a = __shfl_xor_sync(0xffffffffu, d, l), c = __shfl_xor_sync(0xffffffffu, s, l); d += a; s += c; }
      float g = __int_as_float(0x7ef311c7 - __float_as_int(s)); g = __fmaf_rn(g, __fmaf_rn(-s, g, 1.f), g); g = __fmaf_rn(g, __fmaf_rn(-s, g, 1.f), g); const float gg = g * GNUM;
      const float2 pa = h2(h2u(__floats2half2_rn(S[0] * gg, S[1] * gg))); float T[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int l0 = 0; l0 < 64; l0 += LB) { uint2 ub[LB];
        #pragma unroll
        for (int j = 0; j < LB; ++j) ub[j] = v[min(key(l0 + j), row - n * B) * 32];
        #pragma unroll
        for (int jj = l0; jj < l0 + LB; ++jj) { const int l = jj >> 1, e = jj & 1; const float a = __shfl_sync(0xffffffffu, e ? pa.y : pa.x, l); const uint2 u = ub[jj - l0]; const float2 c = h2(u.x), f = h2(u.y);
          T[0] = __fmaf_rn(a, c.x, T[0]); T[1] = __fmaf_rn(a, c.y, T[1]); T[2] = __fmaf_rn(a, f.x, T[2]); T[3] = __fmaf_rn(a, f.y, T[3]); } }      // multiples of 2^-24 below 1: exact
      #pragma unroll
      for (int c = 0; c < 4; ++c) TT[w][lane * 4 + c] = T[c];
      if (!lane) { DSM[w][0] = d; DSM[w][1] = s; DSM[w][2] = m; }
    }
    __syncthreads();
    if (!w) for (int j = 0; j < NWP && n0 + j <= last; ++j) { const float d = DSM[j][0], s = DSM[j][1], m = DSM[j][2], mn = fmaxf(M, m), dq = p2m(m - mn), r = p2m(M - mn < -100.f ? -100.f : M - mn), kap = (s * KNUM) * dq; Z = __fmaf_rn(Z, r, d * dq); M = mn;
      #pragma unroll
      for (int c = 0; c < 4; ++c) { if (r != 1.f) acc[c] = fz(acc[c] * r); acc[c] = __fmaf_rn(TT[j][lane * 4 + c], kap, acc[c]); } }
    __syncthreads();
  }
  if (!w) { const float iz = 1.f / Z; uint32_t u[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) { const uint32_t a = __float_as_uint(fz(acc[c] * iz)); u[c] = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
    reinterpret_cast<uint2*>(O + (long)i * D)[lane] = make_uint2(u[0] | (u[1] << 16), u[2] | (u[3] << 16)); }
}
// The same step for SH query heads that share one key/value head: a warp reads its tile once and serves all SH queries, so K and V cross the memory bus and the L2 once.  Same arithmetic per head, same bits as dec.
template <int SH, int NW_> __global__ void __launch_bounds__(NW_ * 32) decs(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KO, const uint16_t* __restrict__ VO, const float4* __restrict__ ST, uint16_t* __restrict__ O, const int* __restrict__ pos, int H, int KV, int Lm, float c0) {
  __shared__ float TT[NW_][SH][D], DSM[NW_][SH][3], QA[SH]; __shared__ float4 QI[SH][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = blockIdx.x, b = g / KV, row = pos[b], last = row / B; const long kb = (long)g * Lm, i0 = (long)b * H + (g % KV) * SH;
  for (int h = w; h < SH; h += NW_) { const uint2 x[1] = {reinterpret_cast<const uint2*>(Q + (i0 + h) * D)[lane]}; const float qs = scale_rows<1, 0>(x, lane); const uint2 qi = toh(x[0], 1.f / qs); const float2 a = h2(qi.x), c = h2(qi.y); QI[h][lane] = make_float4(a.x, a.y, c.x, c.y); if (!lane) QA[h] = qs * c0; }
  __syncthreads();
  float acc[SH][4], Z[SH], M[SH];
  #pragma unroll
  for (int h = 0; h < SH; ++h) { acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = Z[h] = 0.f; M[h] = -1e9f; }
  auto add = [](float a, float c) { return a + c; }; auto key = [](int j) { return ((j & 15) >> 1) * 8 + 2 * (j >> 4) + (j & 1); };
  for (int n0 = 0; n0 <= last; n0 += NW_) { const int n = n0 + w;
    if (n <= last) { const long o = kb + (long)n * B; const uint2 *k = reinterpret_cast<const uint2*>(KO + o * D) + lane, *v = reinterpret_cast<const uint2*>(VO + o * D) + lane; float S[SH][2], be[2], al[2], pa[SH][2], T[SH][4]; bool in[2]; float4 q[SH];
      #pragma unroll
      for (int h = 0; h < SH; ++h) q[h] = QI[h][lane];
      #pragma unroll
      for (int e = 0; e < 2; ++e) { float s[SH][32];
        #pragma unroll
        for (int l0 = 0; l0 < 32; l0 += LB) { uint2 ub[LB];
          #pragma unroll
          for (int j = 0; j < LB; ++j) ub[j] = k[min(key(2 * (l0 + j) + e), row - n * B) * 32];
          #pragma unroll
          for (int l = l0; l < l0 + LB; ++l) { const uint2 u = ub[l - l0]; const float2 a = h2(u.x), c = h2(u.y);
          #pragma unroll
          for (int h = 0; h < SH; ++h) s[h][l] = __fmaf_rn(q[h].x, a.x, __fmaf_rn(q[h].y, a.y, __fmaf_rn(q[h].z, c.x, q[h].w * c.y))); } }
        const int c = key(2 * lane + e); const float2 f = *reinterpret_cast<const float2*>(ST + o + c); al[e] = f.x; be[e] = f.y; in[e] = n * B + c <= row;
        #pragma unroll
        for (int h = 0; h < SH; ++h) S[h][e] = join<32, 16>(s[h], lane, add) * al[e]; }
      #pragma unroll
      for (int h = 0; h < SH; ++h) { const float qa = QA[h]; float p[2], m = fmaxf(fmaxf(-1e30f, in[0] ? S[h][0] : -1e30f), in[1] ? S[h][1] : -1e30f);
        #pragma unroll
        for (int l = 1; l < 32; l <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
        m = ceilf(m * qa);
        #pragma unroll
        for (int e = 0; e < 2; ++e) { const float y = fmaxf(__fmaf_rn(S[h][e], qa, -m), -60.f), kk = y + 12582912.f, f = y - (kk - 12582912.f);
          float t = __fmaf_rn(P3, f, P2); t = __fmaf_rn(t, f, P1); t = __fmaf_rn(t, f, 1.f); t = __int_as_float(__float_as_int(t) + (__float_as_int(kk) << 23)); p[e] = in[e] ? t : 0.f; S[h][e] = in[e] ? t * be[e] : 0.f; }
        float d = p[0] + p[1], s = S[h][0] + S[h][1];
        #pragma unroll
        for (int l = 1; l < 32; l <<= 1) { const float a = __shfl_xor_sync(0xffffffffu, d, l), c = __shfl_xor_sync(0xffffffffu, s, l); d += a; s += c; }
        float gi = __int_as_float(0x7ef311c7 - __float_as_int(s)); gi = __fmaf_rn(gi, __fmaf_rn(-s, gi, 1.f), gi); gi = __fmaf_rn(gi, __fmaf_rn(-s, gi, 1.f), gi); const float gg = gi * GNUM;
        const float2 z = h2(h2u(__floats2half2_rn(S[h][0] * gg, S[h][1] * gg))); pa[h][0] = z.x; pa[h][1] = z.y; T[h][0] = T[h][1] = T[h][2] = T[h][3] = 0.f;
        if (!lane) { DSM[w][h][0] = d; DSM[w][h][1] = s; DSM[w][h][2] = m; } }
      #pragma unroll
      for (int l0 = 0; l0 < 64; l0 += LB) { uint2 ub[LB];
        #pragma unroll
        for (int j = 0; j < LB; ++j) ub[j] = v[min(key(l0 + j), row - n * B) * 32];
        #pragma unroll
        for (int jj = l0; jj < l0 + LB; ++jj) { const int l = jj >> 1, e = jj & 1; const uint2 u = ub[jj - l0]; const float2 c = h2(u.x), f = h2(u.y);
          #pragma unroll
          for (int h = 0; h < SH; ++h) { const float a = __shfl_sync(0xffffffffu, pa[h][e], l); T[h][0] = __fmaf_rn(a, c.x, T[h][0]); T[h][1] = __fmaf_rn(a, c.y, T[h][1]); T[h][2] = __fmaf_rn(a, f.x, T[h][2]); T[h][3] = __fmaf_rn(a, f.y, T[h][3]); } } }
      #pragma unroll
      for (int h = 0; h < SH; ++h)
        #pragma unroll
        for (int c = 0; c < 4; ++c) TT[w][h][lane * 4 + c] = T[h][c];
    }
    __syncthreads();
    for (int h = w; h < SH; h += NW_) for (int j = 0; j < NW_ && n0 + j <= last; ++j) { const float d = DSM[j][h][0], s = DSM[j][h][1], m = DSM[j][h][2], mn = fmaxf(M[h], m), dq = p2m(m - mn), r = p2m(M[h] - mn < -100.f ? -100.f : M[h] - mn), kap = (s * KNUM) * dq; Z[h] = __fmaf_rn(Z[h], r, d * dq); M[h] = mn;
      #pragma unroll
      for (int c = 0; c < 4; ++c) { if (r != 1.f) acc[h][c] = fz(acc[h][c] * r); acc[h][c] = __fmaf_rn(TT[j][h][lane * 4 + c], kap, acc[h][c]); } }
    __syncthreads();
  }
  for (int h = w; h < SH; h += NW_) { const float iz = 1.f / Z[h]; uint32_t u[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) { const uint32_t a = __float_as_uint(fz(acc[h][c] * iz)); u[c] = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
    reinterpret_cast<uint2*>(O + (i0 + h) * D)[lane] = make_uint2(u[0] | (u[1] << 16), u[2] | (u[3] << 16)); }
}

#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
__device__ __forceinline__ void mma4(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {      // rows g + 8 are empty
#if __CUDA_ARCH__ >= 800
  const uint32_t z = 0; asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1));
#endif
}
// decs with tensor cores for the two products (Ampere and later).  Every sum of a tile is exact, so the order of keys and dimensions inside a product is free: rows are read straight from the cache into the operands.
// The two weight sums keep the tree of the full pass.  Same bits as dec and decs.
template <int SH, int NW_> __global__ void __launch_bounds__(NW_ * 32) decm(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KO, const uint16_t* __restrict__ VO, const float4* __restrict__ ST, uint16_t* __restrict__ O, const int* __restrict__ pos, int H, int KV, int Lm, float c0) {
  __shared__ float TT[NW_][SH][D], DSM[NW_][SH][3], QA[SH], SI[NW_][SH][64]; __shared__ uint4 QI[SH][16]; __shared__ uint32_t PS[NW_][SH][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3, g = blockIdx.x, b = g / KV, row = pos[b], last = row / B; const long kb = (long)g * Lm, i0 = (long)b * H + (g % KV) * SH;
  for (int h = w; h < SH; h += NW_) { const uint2 x[1] = {reinterpret_cast<const uint2*>(Q + (i0 + h) * D)[lane]}; const float qs = scale_rows<1, 0>(x, lane); reinterpret_cast<uint2*>(QI[h])[lane] = toh(x[0], 1.f / qs); if (!lane) QA[h] = qs * c0; }
  __syncthreads();
  float acc[SH][4], Z[SH], M[SH]; const bool in_row = gr < SH;
  #pragma unroll
  for (int h = 0; h < SH; ++h) { acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = Z[h] = 0.f; M[h] = -1e9f; }
  auto key = [](int j) { return ((j & 15) >> 1) * 8 + 2 * (j >> 4) + (j & 1); };
  for (int n0 = 0; n0 <= last; n0 += NW_) { const int n = n0 + w;
    if (n <= last) { const long o = kb + (long)n * B; const uint4 *k = reinterpret_cast<const uint4*>(KO + o * D), *v = reinterpret_cast<const uint4*>(VO + o * D); const int top = row - n * B; uint4 q[4];
      #pragma unroll
      for (int s = 0; s < 4; ++s) q[s] = in_row ? QI[gr & (SH - 1)][s * 4 + t] : make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int hf = 0; hf < 64; hf += 32) { uint4 u[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          #pragma unroll
          for (int s = 0; s < 4; ++s) u[j][s] = k[min(hf + j * 8 + gr, top) * 16 + s * 4 + t];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float c[4] = {0.f, 0.f, 0.f, 0.f};
          #pragma unroll
          for (int s = 0; s < 4; ++s) { mma4(c, q[s].x, q[s].y, u[j][s].x, u[j][s].y); mma4(c, q[s].z, q[s].w, u[j][s].z, u[j][s].w); }      // integers: exact
          if (in_row) { float* z = SI[w][gr & (SH - 1)] + hf + j * 8 + 2 * t; z[0] = c[0]; z[1] = c[1]; } } }
      __syncwarp();
      const int kc = key(2 * lane); const float4 f0 = ST[o + kc], f1 = ST[o + kc + 1]; const bool in0 = n * B + kc <= row, in1 = n * B + kc + 1 <= row;
      #pragma unroll
      for (int h = 0; h < SH; ++h) { const float qa = QA[h]; float p[2], S[2] = {SI[w][h][kc] * f0.x, SI[w][h][kc + 1] * f1.x}, m = fmaxf(fmaxf(-1e30f, in0 ? S[0] : -1e30f), in1 ? S[1] : -1e30f);
        #pragma unroll
        for (int l = 1; l < 32; l <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
        m = ceilf(m * qa);
        #pragma unroll
        for (int e = 0; e < 2; ++e) { const bool in = e ? in1 : in0; const float y = fmaxf(__fmaf_rn(S[e], qa, -m), -60.f), kk = y + 12582912.f, f = y - (kk - 12582912.f);
          float x = __fmaf_rn(P3, f, P2); x = __fmaf_rn(x, f, P1); x = __fmaf_rn(x, f, 1.f); x = __int_as_float(__float_as_int(x) + (__float_as_int(kk) << 23)); p[e] = in ? x : 0.f; S[e] = in ? x * (e ? f1.y : f0.y) : 0.f; }
        float d = p[0] + p[1], s = S[0] + S[1];
        #pragma unroll
        for (int l = 1; l < 32; l <<= 1) { const float a = __shfl_xor_sync(0xffffffffu, d, l), c = __shfl_xor_sync(0xffffffffu, s, l); d += a; s += c; }
        float gi = __int_as_float(0x7ef311c7 - __float_as_int(s)); gi = __fmaf_rn(gi, __fmaf_rn(-s, gi, 1.f), gi); gi = __fmaf_rn(gi, __fmaf_rn(-s, gi, 1.f), gi); const float gg = gi * GNUM;
        PS[w][h][kc >> 1] = h2u(__floats2half2_rn(S[0] * gg, S[1] * gg)); if (!lane) { DSM[w][h][0] = d; DSM[w][h][1] = s; DSM[w][h][2] = m; } }
      __syncwarp();
      float T[16][4];
      #pragma unroll
      for (int j = 0; j < 16; ++j) T[j][0] = T[j][1] = T[j][2] = T[j][3] = 0.f;
      #pragma unroll
      for (int s0 = 0; s0 < 4; s0 += 2) { uint4 u[2][4][2];      // column g of product j is dimension 16 g + j
        #pragma unroll
        for (int s = 0; s < 2; ++s)
          #pragma unroll
          for (int e = 0; e < 4; ++e) { const int kk = min((s0 + s) * 16 + (e >> 1) * 8 + 2 * t + (e & 1), top); u[s][e][0] = v[kk * 16 + gr * 2]; u[s][e][1] = v[kk * 16 + gr * 2 + 1]; }
        #pragma unroll
        for (int s = 0; s < 2; ++s) { const uint32_t a0 = in_row ? PS[w][gr & (SH - 1)][(s0 + s) * 8 + t] : 0u, a2 = in_row ? PS[w][gr & (SH - 1)][(s0 + s) * 8 + 4 + t] : 0u;
          #pragma unroll
          for (int j = 0; j < 16; ++j) { const uint32_t pm = j & 1 ? 0x7632 : 0x5410; auto at = [&](int e) { const uint4& x = u[s][e][j >> 3]; const int c = (j & 7) >> 1; return c == 0 ? x.x : c == 1 ? x.y : c == 2 ? x.z : x.w; };
            mma4(T[j], a0, a2, __byte_perm(at(0), at(1), pm), __byte_perm(at(2), at(3), pm)); } } }      // multiples of 2^-24 below 1: exact
      if (in_row) { float* z = TT[w][gr & (SH - 1)] + 2 * t * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) { z[j] = T[j][0]; z[j + 16] = T[j][1]; } }
    }
    __syncthreads();
    for (int h = w; h < SH; h += NW_) for (int j = 0; j < NW_ && n0 + j <= last; ++j) { const float d = DSM[j][h][0], s = DSM[j][h][1], m = DSM[j][h][2], mn = fmaxf(M[h], m), dq = p2m(m - mn), r = p2m(M[h] - mn < -100.f ? -100.f : M[h] - mn), kap = (s * KNUM) * dq; Z[h] = __fmaf_rn(Z[h], r, d * dq); M[h] = mn;
      #pragma unroll
      for (int c = 0; c < 4; ++c) { if (r != 1.f) acc[h][c] = fz(acc[h][c] * r); acc[h][c] = __fmaf_rn(TT[j][h][lane * 4 + c], kap, acc[h][c]); } }
    __syncthreads();
  }
  for (int h = w; h < SH; h += NW_) { const float iz = 1.f / Z[h]; uint32_t u[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) { const uint32_t a = __float_as_uint(fz(acc[h][c] * iz)); u[c] = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
    reinterpret_cast<uint2*>(O + (i0 + h) * D)[lane] = make_uint2(u[0] | (u[1] << 16), u[2] | (u[3] << 16)); }
}
// Decoding attention for long caches (A100): the 64-key tiles of one head are spread over KS blocks.  Tiles are independent until the running (acc, Z, M) step, so each block leaves
// the exact sums of its tiles in GT and GD, and the block that finishes last does that step in the order of the sequence.  Same bits as dec and decm for every KS.
// Included by hb_decode.cu, inside namespace hbd.
__global__ void __launch_bounds__(NWP * 32) decx(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KO, const uint16_t* __restrict__ VO, const float4* __restrict__ ST, uint16_t* __restrict__ O, const int* __restrict__ pos, int H, int KV, int Lm, float c0, float4* __restrict__ GT, float4* __restrict__ GD, int* __restrict__ cnt, int KS, int NT) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, i = blockIdx.x, b = i / H, row = pos[b], last = row / B; const long kb = (long)(b * KV + (i % H) / (H / KV)) * Lm;
  const uint2 x[1] = {reinterpret_cast<const uint2*>(Q + (long)i * D)[lane]}; const float qs = scale_rows<1, 0>(x, lane), qa = qs * c0; const uint2 qi = toh(x[0], 1.f / qs); const float2 q0 = h2(qi.x), q1 = h2(qi.y);
  
  auto add = [](float a, float c) { return a + c; };
  for (int n0 = blockIdx.y * NWP; n0 <= last; n0 += KS * NWP) { const int n = n0 + w;
    if (n <= last) { const long o = kb + (long)n * B; const uint2 *k = reinterpret_cast<const uint2*>(KO + o * D) + lane, *v = reinterpret_cast<const uint2*>(VO + o * D) + lane; float S[2], be[2], p[2], m = -1e30f; bool in[2];
      // leaf j of the 64-leaf tree is key (j & 15 >> 1) * 8 + 2 * (j >> 4) + (j & 1); lane l owns leaves 2l and 2l + 1
      auto key = [](int j) { return ((j & 15) >> 1) * 8 + 2 * (j >> 4) + (j & 1); };
      #pragma unroll
      for (int e = 0; e < 2; ++e) { float s[32];
        #pragma unroll
        for (int l0 = 0; l0 < 32; l0 += LB) { uint2 ub[LB];
          #pragma unroll
          for (int j = 0; j < LB; ++j) ub[j] = k[min(key(2 * (l0 + j) + e), row - n * B) * 32];
          #pragma unroll
          for (int l = l0; l < l0 + LB; ++l) { const uint2 u = ub[l - l0]; const float2 a = h2(u.x), c = h2(u.y); s[l] = __fmaf_rn(q0.x, a.x, __fmaf_rn(q0.y, a.y, __fmaf_rn(q1.x, c.x, q1.y * c.y))); } }     // integers: exact.  Slots past the newest token are not read (the newest row is loaded instead): they are masked by in[] below and their weight is 0
        S[e] = join<32, 16>(s, lane, add); const int c = key(2 * lane + e); const float2 f = *reinterpret_cast<const float2*>(ST + o + c); S[e] *= f.x; be[e] = f.y; in[e] = n * B + c <= row; m = fmaxf(m, in[e] ? S[e] : -1e30f); }
      #pragma unroll
      for (int l = 1; l < 32; l <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
      m = ceilf(m * qa);
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const float y = fmaxf(__fmaf_rn(S[e], qa, -m), -60.f), kk = y + 12582912.f, f = y - (kk - 12582912.f);
        float t = __fmaf_rn(P3, f, P2); t = __fmaf_rn(t, f, P1); t = __fmaf_rn(t, f, 1.f); t = __int_as_float(__float_as_int(t) + (__float_as_int(kk) << 23)); p[e] = in[e] ? t : 0.f; S[e] = in[e] ? t * be[e] : 0.f; }
      float d = p[0] + p[1], s = S[0] + S[1];
      #pragma unroll
      for (int l = 1; l < 32; l <<= 1) { const float a = __shfl_xor_sync(0xffffffffu, d, l), c = __shfl_xor_sync(0xffffffffu, s, l); d += a; s += c; }
      float g = __int_as_float(0x7ef311c7 - __float_as_int(s)); g = __fmaf_rn(g, __fmaf_rn(-s, g, 1.f), g); g = __fmaf_rn(g, __fmaf_rn(-s, g, 1.f), g); const float gg = g * GNUM;
      const float2 pa = h2(h2u(__floats2half2_rn(S[0] * gg, S[1] * gg))); float T[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int l0 = 0; l0 < 64; l0 += LB) { uint2 ub[LB];
        #pragma unroll
        for (int j = 0; j < LB; ++j) ub[j] = v[min(key(l0 + j), row - n * B) * 32];
        #pragma unroll
        for (int jj = l0; jj < l0 + LB; ++jj) { const int l = jj >> 1, e = jj & 1; const float a = __shfl_sync(0xffffffffu, e ? pa.y : pa.x, l); const uint2 u = ub[jj - l0]; const float2 c = h2(u.x), f = h2(u.y);
          T[0] = __fmaf_rn(a, c.x, T[0]); T[1] = __fmaf_rn(a, c.y, T[1]); T[2] = __fmaf_rn(a, f.x, T[2]); T[3] = __fmaf_rn(a, f.y, T[3]); } }      // multiples of 2^-24 below 1: exact
      GT[((long)i * NT + n) * 32 + lane] = make_float4(T[0], T[1], T[2], T[3]); if (!lane) GD[(long)i * NT + n] = make_float4(d, s, m, 0.f);
    }
  }
  // The block that comes last joins the tiles, in order, exactly as in dec.
  __threadfence(); __syncthreads(); __shared__ int fin; if (!threadIdx.x) { fin = atomicAdd(cnt + blockIdx.x, 1) == KS - 1; if (fin) cnt[blockIdx.x] = 0; }
  __syncthreads(); if (!fin) return; __threadfence();
  if (!w) { float acc[4] = {0.f, 0.f, 0.f, 0.f}, Z = 0.f, M = -1e9f; const float4 *gt = GT + (long)i * NT * 32 + lane, *gd = GD + (long)i * NT;
    for (int n0 = 0; n0 <= last; n0 += 16) { float4 u[16], e[16];
      #pragma unroll
      for (int j = 0; j < 16; ++j) { const int n = min(n0 + j, last); u[j] = gt[n * 32]; e[j] = gd[n]; }
      #pragma unroll
      for (int j = 0; j < 16; ++j) if (n0 + j <= last) { const float d = e[j].x, s = e[j].y, m = e[j].z, mn = fmaxf(M, m), dq = p2m(m - mn), r = p2m(M - mn < -100.f ? -100.f : M - mn), kap = (s * KNUM) * dq; Z = __fmaf_rn(Z, r, d * dq); M = mn; const float T[4] = {u[j].x, u[j].y, u[j].z, u[j].w};
        #pragma unroll
        for (int c = 0; c < 4; ++c) { if (r != 1.f) acc[c] = fz(acc[c] * r); acc[c] = __fmaf_rn(T[c], kap, acc[c]); } } }
    const float iz = 1.f / Z; uint32_t u[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) { const uint32_t a = __float_as_uint(fz(acc[c] * iz)); u[c] = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
    reinterpret_cast<uint2*>(O + (long)i * D)[lane] = make_uint2(u[0] | (u[1] << 16), u[2] | (u[3] << 16)); }
}
template <int SH, int NW_> __global__ void __launch_bounds__(NW_ * 32) decmx(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KO, const uint16_t* __restrict__ VO, const float4* __restrict__ ST, uint16_t* __restrict__ O, const int* __restrict__ pos, int H, int KV, int Lm, float c0, float4* __restrict__ GT, float4* __restrict__ GD, int* __restrict__ cnt, int KS, int NT) {
  __shared__ float TT[NW_][SH][D], QA[SH], SI[NW_][SH][64]; __shared__ uint4 QI[SH][16]; __shared__ uint32_t PS[NW_][SH][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3, g = blockIdx.x, b = g / KV, row = pos[b], last = row / B; const long kb = (long)g * Lm, i0 = (long)b * H + (g % KV) * SH;
  for (int h = w; h < SH; h += NW_) { const uint2 x[1] = {reinterpret_cast<const uint2*>(Q + (i0 + h) * D)[lane]}; const float qs = scale_rows<1, 0>(x, lane); reinterpret_cast<uint2*>(QI[h])[lane] = toh(x[0], 1.f / qs); if (!lane) QA[h] = qs * c0; }
  __syncthreads();
  const bool in_row = gr < SH;
  auto key = [](int j) { return ((j & 15) >> 1) * 8 + 2 * (j >> 4) + (j & 1); };
  for (int n0 = blockIdx.y * NW_; n0 <= last; n0 += KS * NW_) { const int n = n0 + w;
    if (n <= last) { const long o = kb + (long)n * B; const uint4 *k = reinterpret_cast<const uint4*>(KO + o * D), *v = reinterpret_cast<const uint4*>(VO + o * D); const int top = row - n * B; uint4 q[4];
      #pragma unroll
      for (int s = 0; s < 4; ++s) q[s] = in_row ? QI[gr & (SH - 1)][s * 4 + t] : make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int hf = 0; hf < 64; hf += 32) { uint4 u[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          #pragma unroll
          for (int s = 0; s < 4; ++s) u[j][s] = k[min(hf + j * 8 + gr, top) * 16 + s * 4 + t];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float c[4] = {0.f, 0.f, 0.f, 0.f};
          #pragma unroll
          for (int s = 0; s < 4; ++s) { mma4(c, q[s].x, q[s].y, u[j][s].x, u[j][s].y); mma4(c, q[s].z, q[s].w, u[j][s].z, u[j][s].w); }      // integers: exact
          if (in_row) { float* z = SI[w][gr & (SH - 1)] + hf + j * 8 + 2 * t; z[0] = c[0]; z[1] = c[1]; } } }
      __syncwarp();
      const int kc = key(2 * lane); const float4 f0 = ST[o + kc], f1 = ST[o + kc + 1]; const bool in0 = n * B + kc <= row, in1 = n * B + kc + 1 <= row;
      #pragma unroll
      for (int h = 0; h < SH; ++h) { const float qa = QA[h]; float p[2], S[2] = {SI[w][h][kc] * f0.x, SI[w][h][kc + 1] * f1.x}, m = fmaxf(fmaxf(-1e30f, in0 ? S[0] : -1e30f), in1 ? S[1] : -1e30f);
        #pragma unroll
        for (int l = 1; l < 32; l <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
        m = ceilf(m * qa);
        #pragma unroll
        for (int e = 0; e < 2; ++e) { const bool in = e ? in1 : in0; const float y = fmaxf(__fmaf_rn(S[e], qa, -m), -60.f), kk = y + 12582912.f, f = y - (kk - 12582912.f);
          float x = __fmaf_rn(P3, f, P2); x = __fmaf_rn(x, f, P1); x = __fmaf_rn(x, f, 1.f); x = __int_as_float(__float_as_int(x) + (__float_as_int(kk) << 23)); p[e] = in ? x : 0.f; S[e] = in ? x * (e ? f1.y : f0.y) : 0.f; }
        float d = p[0] + p[1], s = S[0] + S[1];
        #pragma unroll
        for (int l = 1; l < 32; l <<= 1) { const float a = __shfl_xor_sync(0xffffffffu, d, l), c = __shfl_xor_sync(0xffffffffu, s, l); d += a; s += c; }
        float gi = __int_as_float(0x7ef311c7 - __float_as_int(s)); gi = __fmaf_rn(gi, __fmaf_rn(-s, gi, 1.f), gi); gi = __fmaf_rn(gi, __fmaf_rn(-s, gi, 1.f), gi); const float gg = gi * GNUM;
        PS[w][h][kc >> 1] = h2u(__floats2half2_rn(S[0] * gg, S[1] * gg)); if (!lane) GD[(i0 + h) * NT + n] = make_float4(d, s, m, 0.f); }
      __syncwarp();
      float T[16][4];
      #pragma unroll
      for (int j = 0; j < 16; ++j) T[j][0] = T[j][1] = T[j][2] = T[j][3] = 0.f;
      #pragma unroll
      for (int s0 = 0; s0 < 4; s0 += 2) { uint4 u[2][4][2];      // column g of product j is dimension 16 g + j
        #pragma unroll
        for (int s = 0; s < 2; ++s)
          #pragma unroll
          for (int e = 0; e < 4; ++e) { const int kk = min((s0 + s) * 16 + (e >> 1) * 8 + 2 * t + (e & 1), top); u[s][e][0] = v[kk * 16 + gr * 2]; u[s][e][1] = v[kk * 16 + gr * 2 + 1]; }
        #pragma unroll
        for (int s = 0; s < 2; ++s) { const uint32_t a0 = in_row ? PS[w][gr & (SH - 1)][(s0 + s) * 8 + t] : 0u, a2 = in_row ? PS[w][gr & (SH - 1)][(s0 + s) * 8 + 4 + t] : 0u;
          #pragma unroll
          for (int j = 0; j < 16; ++j) { const uint32_t pm = j & 1 ? 0x7632 : 0x5410; auto at = [&](int e) { const uint4& x = u[s][e][j >> 3]; const int c = (j & 7) >> 1; return c == 0 ? x.x : c == 1 ? x.y : c == 2 ? x.z : x.w; };
            mma4(T[j], a0, a2, __byte_perm(at(0), at(1), pm), __byte_perm(at(2), at(3), pm)); } } }      // multiples of 2^-24 below 1: exact
      if (in_row) { float* z = TT[w][gr & (SH - 1)] + 2 * t * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) { z[j] = T[j][0]; z[j + 16] = T[j][1]; } }
      __syncwarp();
      #pragma unroll
      for (int h = 0; h < SH; ++h) GT[((i0 + h) * NT + n) * 32 + lane] = make_float4(TT[w][h][lane * 4], TT[w][h][lane * 4 + 1], TT[w][h][lane * 4 + 2], TT[w][h][lane * 4 + 3]);
    }
    __syncwarp();
  }
  // The block that comes last joins the tiles, in order, exactly as in decm.
  __threadfence(); __syncthreads(); __shared__ int fin; if (!threadIdx.x) { fin = atomicAdd(cnt + blockIdx.x, 1) == KS - 1; if (fin) cnt[blockIdx.x] = 0; }
  __syncthreads(); if (!fin) return; __threadfence();
  for (int h = w; h < SH; h += NW_) { float acc[4] = {0.f, 0.f, 0.f, 0.f}, Z = 0.f, M = -1e9f; const float4 *gt = GT + (i0 + h) * NT * 32 + lane, *gd = GD + (i0 + h) * NT;
    for (int n0 = 0; n0 <= last; n0 += 16) { float4 u[16], e[16];
      #pragma unroll
      for (int j = 0; j < 16; ++j) { const int n = min(n0 + j, last); u[j] = gt[n * 32]; e[j] = gd[n]; }
      #pragma unroll
      for (int j = 0; j < 16; ++j) if (n0 + j <= last) { const float d = e[j].x, s = e[j].y, m = e[j].z, mn = fmaxf(M, m), dq = p2m(m - mn), r = p2m(M - mn < -100.f ? -100.f : M - mn), kap = (s * KNUM) * dq; Z = __fmaf_rn(Z, r, d * dq); M = mn; const float T[4] = {u[j].x, u[j].y, u[j].z, u[j].w};
        #pragma unroll
        for (int c = 0; c < 4; ++c) { if (r != 1.f) acc[c] = fz(acc[c] * r); acc[c] = __fmaf_rn(T[c], kap, acc[c]); } } }
    const float iz = 1.f / Z; uint32_t u[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) { const uint32_t a = __float_as_uint(fz(acc[c] * iz)); u[c] = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
    reinterpret_cast<uint2*>(O + (i0 + h) * D)[lane] = make_uint2(u[0] | (u[1] << 16), u[2] | (u[3] << 16)); }
}
struct Scr { float4 *T, *G; int* C; };
static Scr scratch(size_t heads, int NT) { static Scr s = {0, 0, 0}; static size_t c = 0; const size_t n = heads * NT;      // grows only; the old block stays alive because a recorded graph may still point to it
  if (n > c) { if (cudaMalloc(&s.T, n * 512) || cudaMalloc(&s.G, n * 16) || cudaMalloc(&s.C, 65536 * 4)) { c = 0; s.C = 0; return s; } cudaMemset(s.C, 0, 65536 * 4); c = n; }
  return s; }

#endif
}
extern "C" void hb_stream(void* s) { hbs::stream = (cudaStream_t)s; }
extern "C" int hb_kv_put(const uint16_t* K, const uint16_t* V, uint16_t* KO, uint16_t* VO, float4* ST, const int* pos, int B, int KV, int Lm) { hbd::put<<<B * KV, 32, 0, hbs::stream>>>(K, V, KO, VO, ST, pos, KV, Lm); return (int)cudaGetLastError(); }
extern "C" int hb_decode(const uint16_t* Q, const uint16_t* KO, const uint16_t* VO, const float4* ST, uint16_t* O, const int* pos, int B, int H, int KV, int Lm) {
  if (Lm % 64) return -2; hbd::dec<<<B * H, hbd::NWP * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, pos, H, KV, Lm, 0.12751743082459868f); return (int)cudaGetLastError(); }

extern "C" int hb_decode_shared(const uint16_t* Q, const uint16_t* KO, const uint16_t* VO, const float4* ST, uint16_t* O, const int* pos, int Bn, int H, int KV, int Lm, int nw) {      // nw: warps per block, never changes a bit
  const int sh = H / KV; if (Lm % 64) return -2; const float c0 = 0.12751743082459868f;
#if !defined(STG) || STG == 2
  if (nw > 100) {      // tensor-core version
#define DM(SH, N) hbd::decm<SH, N><<<Bn * KV, N * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, pos, H, KV, Lm, c0)
    if (sh == 1) { if (nw == 104) DM(1, 4); else DM(1, 8); } else if (sh == 2) { if (nw == 104) DM(2, 4); else DM(2, 8); } else if (sh == 4) { if (nw == 104) DM(4, 4); else DM(4, 8); } else return -3;
#undef DM
    return (int)cudaGetLastError(); }
#endif
#define DS(SH, N) hbd::decs<SH, N><<<Bn * KV, N * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, pos, H, KV, Lm, c0)
  if (sh == 1) { if (nw == 4) DS(1, 4); else DS(1, 8); } else if (sh == 2) { if (nw == 4) DS(2, 4); else DS(2, 8); } else if (sh == 4) { if (nw == 4) DS(4, 4); else DS(4, 8); } else return -3;
#undef DS
  return (int)cudaGetLastError(); }

#if !defined(STG) || STG == 2
// nw: 0 one head per block, 104/108 shared heads on tensor cores; ks: blocks per head.  Neither changes a bit.
extern "C" int hb_decode_split(const uint16_t* Q, const uint16_t* KO, const uint16_t* VO, const float4* ST, uint16_t* O, const int* pos, int Bn, int H, int KV, int Lm, int nw, int ks) {
  const int sh = H / KV, NT = Lm / 64; if (Lm % 64 || (long)Bn * H > 65536) return -2; const float c0 = 0.12751743082459868f; const hbd::Scr g = hbd::scratch((size_t)Bn * H, NT); if (!g.C) return -4;
  if (!nw) hbd::decx<<<dim3(Bn * H, ks), hbd::NWP * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, pos, H, KV, Lm, c0, g.T, g.G, g.C, ks, NT);
#define DX(SH, N) hbd::decmx<SH, N><<<dim3(Bn * KV, ks), N * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, pos, H, KV, Lm, c0, g.T, g.G, g.C, ks, NT)
  else if (sh == 1) { if (nw == 104) DX(1, 4); else DX(1, 8); } else if (sh == 2) { if (nw == 104) DX(2, 4); else DX(2, 8); } else if (sh == 4) { if (nw == 104) DX(4, 4); else DX(4, 8); } else return -3;
#undef DX
  return (int)cudaGetLastError(); }
#endif
