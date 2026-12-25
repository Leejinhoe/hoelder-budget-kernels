// v8: wide groups, and a fixed scale per dimension (balancing): row (x_i D_i) . (w_i / D_i).  Attention is the unchanged v7 kernel.  This file: grid maker and the plain (also Turing) linear kernel.
#include "hb_attention_base.h"
#include "hb_wide.h"
namespace hb {
__device__ __forceinline__ uint32_t tobf(float x) { const uint32_t a = __float_as_uint(fz(x)); return (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
// Puts every row of X on one grid, XO [n,d] with scale S [n].  KIND 0: X;  1: X * D;  2: X / D.  D [d] is BF16 in [1/64, 64], so X * D is exact in FP32.
// One row per block, shared by its warps.  The order of the FP32 additions is fixed (inside a slice of 128, then slice by slice), so the number of warps never changes a bit.
template <int KIND> __global__ void __launch_bounds__(256) prepx(const uint16_t* __restrict__ X, const uint16_t* __restrict__ A, uint16_t* __restrict__ XO, float* __restrict__ S, int d) {
  extern __shared__ __align__(16) char sm[]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = blockDim.x >> 5, db = d / 128, W = hbw::wb(d); const long r = blockIdx.x; uint2* B0 = reinterpret_cast<uint2*>(sm); float* q = reinterpret_cast<float*>(sm + d * 2); int* E = reinterpret_cast<int*>(q + db);
  const uint2 *x = reinterpret_cast<const uint2*>(X + r * d), *D = reinterpret_cast<const uint2*>(A); int e = 0;
  auto f = [&](uint32_t y, uint32_t a) { return KIND == 0 ? bf(y) : KIND == 1 ? bf(y) * bf(a) : bf(y) / bf(a); };
  for (int c = w; c < db; c += wr) { const int i = c * 32 + lane; const uint2 y = x[i]; B0[i] = y; e = max(e, max(max((int)(y.x >> 7) & 255, (int)(y.x >> 23) & 255), max((int)(y.y >> 7) & 255, (int)(y.y >> 23) & 255))); }
  #pragma unroll
  for (int s = 16; s; s >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, s));
  if (!lane) E[w] = e;
  __syncthreads();
  for (int i = 0; i < wr; ++i) e = max(e, E[i]);
  e = min(max(e, 1), 253); const float dn = __int_as_float((254 - e) << 23), up = __int_as_float(e << 23);      // |x| dn < 2, so squares of x dn D stay far from overflow
  for (int c = w; c < db; c += wr) { const uint2 y = B0[c * 32 + lane], a = KIND ? D[c * 32 + lane] : y; const float p = f(y.x & 0xffff, a.x & 0xffff) * dn, t = f(y.x >> 16, a.x >> 16) * dn, u = f(y.y & 0xffff, a.y & 0xffff) * dn, v = f(y.y >> 16, a.y >> 16) * dn;
    float n = (p * p + t * t) + (u * u + v * v);
    #pragma unroll
    for (int s = 16; s; s >>= 1) n += __shfl_xor_sync(0xffffffffu, n, s);
    if (!lane) q[c] = n; }
  __syncthreads();
  float mx = 0.f;
  for (int c = 0; c < db;) { float n = 0.f; for (const int end = min(c + W, db); c < end; ++c) n += q[c]; mx = fmaxf(mx, n); }
  mx = sqrtf(mx); const float G = hbw::gof(d), s = mx > 0.f ? G / mx : 0.f; uint2* o = reinterpret_cast<uint2*>(XO + r * d);
  for (int c = w; c < db; c += wr) { const uint2 y = B0[c * 32 + lane], a = KIND ? D[c * 32 + lane] : y; uint2 u;
    u.x = h2u(__floats2half2_rn(rintf(f(y.x & 0xffff, a.x & 0xffff) * dn * s), rintf(f(y.x >> 16, a.x >> 16) * dn * s))); u.y = h2u(__floats2half2_rn(rintf(f(y.y & 0xffff, a.y & 0xffff) * dn * s), rintf(f(y.y >> 16, a.y >> 16) * dn * s))); o[c * 32 + lane] = u; }
  if (!threadIdx.x) S[r] = (mx / G) * up;
}
#ifndef STG          // smem stages: 2 from Ampere on, 1 on Turing (-DSTG=1); never changes a bit
#define STG 2
#endif
__device__ __forceinline__ int jx(int i) { return i ^ ((i >> 3) & 7); }
// Y [n,m] = X [n,d] W [m,d]^T, 128 x 128 output tile, 8 warps of 64 x 32.  Blocks visit the rows of the smaller operand first, so it stays in L2 and the larger one is read once
__global__ void __launch_bounds__(256) linear(const uint4* __restrict__ X, const float* __restrict__ SX, const uint4* __restrict__ Wt, const float* __restrict__ SW, uint16_t* __restrict__ Y, int n, int m, int db) {
  extern __shared__ __align__(16) char sm[]; uint4* T0 = reinterpret_cast<uint4*>(sm);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, wm = w >> 2, wn = w & 3, g = lane >> 2, t = lane & 3, mi = lane >> 3, rr = lane & 7, pit = db * 16, xf = n <= m, i0 = (xf ? blockIdx.x : blockIdx.y) * 128, j0 = (xf ? blockIdx.y : blockIdx.x) * 128;
  const uint4 *xg = X + (long)i0 * pit, *wg = Wt + (long)j0 * pit; float S[4][4][4], acc[4][4][4]; const float C0 = 12582912.f * (float)(1 << hbw::uof(db * 128)); const int gs = hbw::wb(db * 128) * 2;
  #pragma unroll
  for (int i = 0; i < 64; ++i) { (&S[0][0][0])[i] = 0.f; (&acc[0][0][0])[i] = 0.f; }
  auto fetch = [&](int s) { uint4* T = T0 + (s % STG) * 2048;
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) { const long o = (long)(i >> 3) * pit + s * 8 + (i & 7); cpa(T + jx(i), xg + o); cpa(T + 1024 + jx(i), wg + o); } };
  if (STG == 2) { fetch(0); cpcommit(); }
  for (int s = 0; s < 2 * db; ++s) {
    if (STG == 2) { if (s + 1 < 2 * db) fetch(s + 1); cpcommit(); cpwait<1>(); } else fetch(s);
    __syncthreads(); const uint4 *A = T0 + (s % STG) * 2048, *Bt = A + 1024;
    #pragma unroll
    for (int k = 0; k < 4; ++k) { uint32_t a[4][4], b[2][4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) ldm4(a[i], A + jx((wm * 64 + i * 16 + (mi & 1) * 8 + rr) * 8 + k * 2 + (mi >> 1)));
      #pragma unroll
      for (int j = 0; j < 2; ++j) ldm4(b[j], Bt + jx((wn * 32 + j * 16 + (mi >> 1) * 8 + rr) * 8 + k * 2 + (mi & 1)));
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) mma(S[i][j], a[i], b[j >> 1] + (j & 1) * 2); }
    if (s % gs == gs - 1) {
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          #pragma unroll
          for (int e = 0; e < 4; ++e) { const float c = (S[i][j][e] + C0) - C0; acc[i][j][e] += c; S[i][j][e] -= c; }      // exact: acc holds multiples of 2^U
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      #pragma unroll
      for (int h = 0; h < 2; ++h) { const int r = i0 + wm * 64 + i * 16 + g + h * 8, c = j0 + wn * 32 + j * 8 + 2 * t; const float u = SX[r], k0 = fz(u * SW[c]), k1 = fz(u * SW[c + 1]);
        *reinterpret_cast<uint32_t*>(Y + (long)r * m + c) = tobf((acc[i][j][h * 2] + S[i][j][h * 2]) * k0) | (tobf((acc[i][j][h * 2 + 1] + S[i][j][h * 2 + 1]) * k1) << 16); }
}
}
extern "C" {
void hb_stream(void* s) { hbs::stream = (cudaStream_t)s; }
int hb_prepg(int kind, const uint16_t* X, const uint16_t* D, uint16_t* XO, float* S, int n, int d, int wr) { const int sm = d * 2 + d / 32 + 64; if (d % 128) return -2; auto* f = kind == 0 ? hb::prepx<0> : kind == 1 ? hb::prepx<1> : hb::prepx<2>;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); f<<<n, wr * 32, sm, hbs::stream>>>(X, D, XO, S, d); return (int)cudaGetLastError(); }
int hb_prepw(int kind, const uint16_t* X, const uint16_t* D, uint16_t* XO, float* S, int n, int d) { return hb_prepg(kind, X, D, XO, S, n, d, d <= 4096 ? 4 : 8); }
int hb_linear(const uint16_t* X, const float* SX, const uint16_t* Wt, const float* SW, uint16_t* Y, int n, int m, int d) { const int smb = STG * 32768 + 1024;
  cudaFuncSetAttribute(hb::linear, cudaFuncAttributeMaxDynamicSharedMemorySize, smb); hb::linear<<<n <= m ? dim3(n / 128, m / 128) : dim3(m / 128, n / 128), 256, smb, hbs::stream>>>((const uint4*)X, SX, (const uint4*)Wt, SW, Y, n, m, d / 128); return (int)cudaGetLastError(); }
}
