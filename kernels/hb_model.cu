// The remaining layers of a Llama/Qwen-style model with bits that do not depend on the GPU, batch or evaluation order.
// Linear layers: every FG-wide group of x and of a weight row has a bounded 2-norm on one integer grid per row, and the high part of the running sum is carried out
// after each group, so the whole row product is the exact integer sum, rounded once.  See hb_linear_cutlass.cu for the proof; this file holds the plain (also Turing) kernel.
#include "hb_attention.cu"
namespace hb {
__device__ __forceinline__ uint32_t tobf(float x) { const uint32_t a = __float_as_uint(fz(x)); return (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
#ifndef FG           // width of a group whose 2-norm is bounded by 4096
#define FG 128
#endif
// Carries are multiples of 2^U; at most 2^(U-1) stays in the running sum, so a group may use ||x_g||^2 <= 2^24 - 2^(U-1).  With U = 20, 21, 22 for at most 8, 16, 32 groups
// the carries of a whole row add up to at most 7 * 16, 15 * 8, 31 * 4 < 128.  U = 23, 24 for at most 63, 127 groups (62 * 2, 126 * 1 < 128) extends this to d <= 16256.
// The grid is sqrt(2^24 - 2^(U-1)) - sqrt(FG)/2 - 2 (grid and FP16 rounding), rounded down.
__host__ __device__ __forceinline__ int uof(int d) { const int g = d / FG; return g <= 8 ? 20 : g <= 16 ? 21 : g <= 32 ? 22 : g <= 63 ? 23 : 24; }
__host__ __device__ __forceinline__ float gof(int d) { const int u = uof(d); 
#if defined(MAXB)   // baseline: the same one-pass exact sum, but the budget is spent on the largest element (g = floor(sqrt((2^24 - 2^(U-1)) / 128)))
  return u == 20 ? 356.f : u == 21 ? 350.f : u == 22 ? 338.f : u == 23 ? 313.f : 256.f;
#elif defined(INT8B)  // baseline: 8-bit integers, one scale per row
  return 127.f;
#else
  return u == 20 ? 4023.f : u == 21 ? 3958.f : u == 22 ? 3823.f : u == 23 ? 3539.f : 2888.f;
#endif
}
static_assert(FG == 128, "the grids above are for groups of 128");
// Makes a row and puts it on ONE grid, XO [n,d] with scale S [n].  The row is, KIND 0: X;  1: RMSNorm(X) with gain A;  2: table(X) * A;  3: the heads of X [b*h,L,128] side by side.
// One warp per row; the BF16 row waits in shared memory, so it makes no round trip through the GPU's memory.
__device__ __forceinline__ float rms(const uint2* x, int db, int lane);
template <int KIND> __global__ void __launch_bounds__(128) prepx(const uint16_t* __restrict__ X, const uint16_t* __restrict__ A, const uint16_t* __restrict__ TB, uint16_t* __restrict__ XO, float* __restrict__ S, int d, int L) {
  extern __shared__ __align__(16) char sm[]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, db = d / 128; const long r = (long)blockIdx.x * (blockDim.x >> 5) + w; uint2* B0 = reinterpret_cast<uint2*>(sm) + w * (d / 4);
  const uint2 *x = reinterpret_cast<const uint2*>(X + r * d), *a = KIND == 1 ? reinterpret_cast<const uint2*>(A) : reinterpret_cast<const uint2*>(A + r * d); const float z = KIND == 1 ? rms(x, db, lane) : 0.f; int e = 0;
  for (int c = 0; c < db; ++c) { const int i = c * 32 + lane; uint2 y;
    if (KIND == 3) y = reinterpret_cast<const uint2*>(X)[((r / L * db + c) * L + r % L) * 32 + lane]; else y = x[i];
    if (KIND == 1) { const uint2 q = a[i]; y.x = tobf(bf(y.x & 0xffff) * z * bf(q.x & 0xffff)) | (tobf(bf(y.x >> 16) * z * bf(q.x >> 16)) << 16); y.y = tobf(bf(y.y & 0xffff) * z * bf(q.y & 0xffff)) | (tobf(bf(y.y >> 16) * z * bf(q.y >> 16)) << 16); }
    if (KIND == 2) { const uint2 q = a[i]; y.x = tobf(bf(TB[y.x & 0xffff]) * bf(q.x & 0xffff)) | (tobf(bf(TB[y.x >> 16]) * bf(q.x >> 16)) << 16); y.y = tobf(bf(TB[y.y & 0xffff]) * bf(q.y & 0xffff)) | (tobf(bf(TB[y.y >> 16]) * bf(q.y >> 16)) << 16); }
    B0[i] = y; e = max(e, max(max((int)(y.x >> 7) & 255, (int)(y.x >> 23) & 255), max((int)(y.y >> 7) & 255, (int)(y.y >> 23) & 255))); }
  #pragma unroll
  for (int s = 16; s; s >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, s));
  e = min(max(e, 1), 253); const float dn = __int_as_float((254 - e) << 23), up = __int_as_float(e << 23); float mx = 0.f;
  for (int c = 0; c < db; c += FG / 128) { float n = 0.f;
    #pragma unroll
    for (int k = 0; k < FG / 128; ++k) { const uint2 y = B0[(c + k) * 32 + lane]; const float p = bf(y.x & 0xffff) * dn, q = bf(y.x >> 16) * dn, u = bf(y.y & 0xffff) * dn, v = bf(y.y >> 16) * dn; 
#if defined(MAXB) || defined(INT8B)
      n = fmaxf(n, fmaxf(fmaxf(fabsf(p), fabsf(q)), fmaxf(fabsf(u), fabsf(v)))); }
    #pragma unroll
    for (int s = 16; s; s >>= 1) n = fmaxf(n, __shfl_xor_sync(0xffffffffu, n, s));
    mx = fmaxf(mx, n); }
#else
      n += (p * p + q * q) + (u * u + v * v); }
    #pragma unroll
    for (int s = 16; s; s >>= 1) n += __shfl_xor_sync(0xffffffffu, n, s);
    mx = fmaxf(mx, n); }
  mx = sqrtf(mx);
#endif
  const float GG = gof(d), s = mx > 0.f ? GG / mx : 0.f; uint2* o = reinterpret_cast<uint2*>(XO + r * d);
  for (int c = 0; c < db; ++c) { const uint2 y = B0[c * 32 + lane]; uint2 u; u.x = h2u(__floats2half2_rn(rintf(bf(y.x & 0xffff) * dn * s), rintf(bf(y.x >> 16) * dn * s))); u.y = h2u(__floats2half2_rn(rintf(bf(y.y & 0xffff) * dn * s), rintf(bf(y.y >> 16) * dn * s))); o[c * 32 + lane] = u; }
  if (!lane) S[r] = (mx / GG) * up;
}
#ifndef STG          // smem stages: 2 from Ampere on, 1 on Turing (-DSTG=1); never changes a bit
#define STG 2
#endif
__device__ __forceinline__ int jx(int i) { return i ^ ((i >> 3) & 7); }
// Y [n,m] = X [n,d] W [m,d]^T, 128 x 128 output tile, 8 warps of 64 x 32.  Blocks visit the rows of the smaller operand first, so it stays in L2 and the larger one is read once
__global__ void __launch_bounds__(256) linear(const uint4* __restrict__ X, const float* __restrict__ SX, const uint4* __restrict__ Wt, const float* __restrict__ SW, uint16_t* __restrict__ Y, int n, int m, int db) {
  extern __shared__ __align__(16) char sm[]; uint4* T0 = reinterpret_cast<uint4*>(sm);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, wm = w >> 2, wn = w & 3, g = lane >> 2, t = lane & 3, mi = lane >> 3, rr = lane & 7, pit = db * 16, xf = n <= m, i0 = (xf ? blockIdx.x : blockIdx.y) * 128, j0 = (xf ? blockIdx.y : blockIdx.x) * 128;
  const uint4 *xg = X + (long)i0 * pit, *wg = Wt + (long)j0 * pit; float S[4][4][4], acc[4][4][4]; const float C0 = 12582912.f * (float)(1 << uof(db * 128));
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
    if (s % (FG / 64) == FG / 64 - 1) {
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
// RMSNorm over db slices of 128; fixed summation tree; 1/sqrt from IEEE division and square root
__device__ __forceinline__ float rms(const uint2* x, int db, int lane) {
  float s = 0.f; for (int c = 0; c < db; ++c) { const uint2 r = x[c * 32 + lane]; const float a = bf(r.x & 0xffff), b = bf(r.x >> 16), u = bf(r.y & 0xffff), v = bf(r.y >> 16); s += (a * a + b * b) + (u * u + v * v); }
  #pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
  return 1.f / sqrtf(s / (float)(db * 128) + 1e-6f);
}
__global__ void norm(const uint16_t* __restrict__ X, const uint16_t* __restrict__ G, uint16_t* __restrict__ O, int db) {
  const int lane = threadIdx.x & 31, d = db * 128; const long r = (long)blockIdx.x * 8 + (threadIdx.x >> 5); const uint2 *x = (const uint2*)(X + r * d), *q = (const uint2*)G; uint2* o = (uint2*)(O + r * d); const float z = rms(x, db, lane);
  for (int c = lane; c < d / 4; c += 32) { const uint2 a = x[c], w = q[c]; uint2 y;
    y.x = tobf(bf(a.x & 0xffff) * z * bf(w.x & 0xffff)) | (tobf(bf(a.x >> 16) * z * bf(w.x >> 16)) << 16); y.y = tobf(bf(a.y & 0xffff) * z * bf(w.y & 0xffff)) | (tobf(bf(a.y >> 16) * z * bf(w.y >> 16)) << 16); o[c] = y; }
}
// X [b*L, h*128] -> O [b*h, L, 128]; with G: norm then rotary embedding (CS [L][64] cos, then sin)
__global__ void heads(const uint16_t* __restrict__ X, const uint16_t* __restrict__ G, const float* __restrict__ CS, uint16_t* __restrict__ O, int L, int h) {
  const int lane = threadIdx.x & 31; const long r = (long)blockIdx.x * 8 + (threadIdx.x >> 5); const long tok = r / h; const int hh = r % h, b = tok / L, l = tok % L; const uint2* x = (const uint2*)(X + r * 128); uint2 a = x[lane];
  if (G) { const float z = rms(x, 1, lane); const uint2 w = ((const uint2*)G)[lane]; float v[4] = {bf(a.x & 0xffff) * z * bf(w.x & 0xffff), bf(a.x >> 16) * z * bf(w.x >> 16), bf(a.y & 0xffff) * z * bf(w.y & 0xffff), bf(a.y >> 16) * z * bf(w.y >> 16)}; uint32_t y[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) { const float p = __shfl_xor_sync(0xffffffffu, v[e], 16); const int i = (lane & 15) * 4 + e; const float c = CS[l * 64 + i], s = CS[(L + l) * 64 + i]; const float m0 = v[e] * c, m1 = p * s; y[e] = tobf(lane < 16 ? m0 - m1 : m0 + m1); }
    a.x = y[0] | (y[1] << 16); a.y = y[2] | (y[3] << 16); }
  ((uint2*)(O + (((long)b * h + hh) * L + l) * 128))[lane] = a;
}
__global__ void unheads(const uint4* __restrict__ X, uint4* __restrict__ O, int L, int h) {   // [b*h, L, 128] -> [b*L, h*128]
  const long r = (long)blockIdx.x * 16 + (threadIdx.x >> 4), tok = r / h; O[r * 16 + (threadIdx.x & 15)] = X[((tok / L * h + r % h) * L + tok % L) * 16 + (threadIdx.x & 15)];
}
// SiLU(gate) * up; SiLU on BF16 has 65,536 inputs, so it is a table of correctly rounded values
__global__ void swiglu(const uint16_t* __restrict__ A, const uint16_t* __restrict__ U, const uint16_t* __restrict__ TB, uint16_t* __restrict__ O) {
  const long i = ((long)blockIdx.x * 256 + threadIdx.x) * 4;
  #pragma unroll
  for (int e = 0; e < 4; ++e) O[i + e] = (uint16_t)tobf(bf(TB[A[i + e]]) * bf(U[i + e]));
}
}
extern "C" {
int hb_prepx(int kind, const uint16_t* X, const uint16_t* A, const uint16_t* TB, uint16_t* XO, float* S, int n, int d, int L) { const int rb = d <= 4096 ? 4 : d <= 12288 ? 2 : 1, sm = d * 2 * rb; auto* f = kind == 0 ? prepx<0> : kind == 1 ? prepx<1> : kind == 2 ? prepx<2> : prepx<3>;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); f<<<n / rb, rb * 32, sm>>>(X, A, TB, XO, S, d, L); return (int)cudaGetLastError(); }
int hb_linear(const uint16_t* X, const float* SX, const uint16_t* Wt, const float* SW, uint16_t* Y, int n, int m, int d) { const int smb = STG * 32768 + 1024;
  cudaFuncSetAttribute(hb::linear, cudaFuncAttributeMaxDynamicSharedMemorySize, smb); hb::linear<<<n <= m ? dim3(n / 128, m / 128) : dim3(m / 128, n / 128), 256, smb>>>((const uint4*)X, SX, (const uint4*)Wt, SW, Y, n, m, d / 128); return (int)cudaGetLastError(); }
int hb_norm(const uint16_t* X, const uint16_t* G, uint16_t* O, int n, int d) { norm<<<n / 8, 256>>>(X, G, O, d / 128); return (int)cudaGetLastError(); }
int hb_heads(const uint16_t* X, const uint16_t* G, const float* CS, uint16_t* O, int n, int L, int h) { heads<<<n * h / 8, 256>>>(X, G, CS, O, L, h); return (int)cudaGetLastError(); }
int hb_unheads(const uint16_t* X, uint16_t* O, int n, int L, int h) { unheads<<<n * h / 16, 256>>>((const uint4*)X, (uint4*)O, L, h); return (int)cudaGetLastError(); }
int hb_swiglu(const uint16_t* A, const uint16_t* U, const uint16_t* TB, uint16_t* O, long n) { swiglu<<<(int)(n / 1024), 256>>>(A, U, TB, O); return (int)cudaGetLastError(); }
}
