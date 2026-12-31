// v8 with the small operations between the big kernels fused, as serving programs do: add + RMS norm + integer grid, SiLU * gate + grid, norm + RoPE + grid of K and V, transpose + grid.
// Every step rounds to BF16 exactly where the separate PyTorch operations do (same order of additions as PyTorch's RMS norm: 128 threads of 4 values, then lanes 16..1, then warps 2, 1),
// so the bits are those of the unfused v8 path.
#include "hb_dec.h"
#include <type_traits>
namespace hbf {
using namespace hb;
__device__ __forceinline__ uint32_t rb(float x) { const uint32_t a = __float_as_uint(x); return (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
__device__ __forceinline__ float lo(uint32_t x) { return bf(x & 0xffff); }
__device__ __forceinline__ float hi(uint32_t x) { return bf(x >> 16); }
// From sm_90 on two BF16 numbers are rounded, multiplied, added or compared by one instruction.  tests/bf16x2.cu compares each with the plain formula for every input (all 2^32 floats, all 2^32 pairs, all 65,536
// arguments of SiLU): the same bits on H100 and on Blackwell, NaNs apart.  -DNO_F90 leaves this path out
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(NO_F90)
#define HBF90
__device__ __forceinline__ uint32_t pk(float a, float b) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
__device__ __forceinline__ uint32_t mul2(uint32_t a, uint32_t b) { uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u)); return r; }
__device__ __forceinline__ uint32_t add2(uint32_t a, uint32_t b) { uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b)); return r; }
__device__ __forceinline__ uint32_t umax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float siluf(float x) { float t, r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(t) : "f"(x * -1.4426950408889634f)); asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(1.f + t)); return x * r; }
// rintf(x), rintf(y) as two FP16 numbers without the slow rounding instruction; |x|, |y| < 2^22.  g holds the signs of x and y at bits 15 and 31: the sum with 1.5 2^23 loses the sign of -0
__device__ __forceinline__ uint32_t rh(float x, float y, uint32_t g) { constexpr float c = 12582912.f; x = (x + c) - c; y = (y + c) - c; return h2u(__floats2half2_rn(x, y)) | (g & 0x80008000u); }
#else
__device__ __forceinline__ uint32_t pk(float a, float b) { return rb(a) | (rb(b) << 16); }
#endif
#ifdef HBF90
struct Emax { uint32_t m = 0; __device__ __forceinline__ void add(uint2 y) { m = umax2(umax2(m, y.x & 0x7fff7fffu), y.y & 0x7fff7fffu); } __device__ __forceinline__ int get() const { return (int)(max(m & 0xffffu, m >> 16) >> 7); } };
#endif
__device__ __forceinline__ int ex(uint2 y) { return max(max((int)(y.x >> 7) & 255, (int)(y.x >> 23) & 255), max((int)(y.y >> 7) & 255, (int)(y.y >> 23) & 255)); }
__device__ __forceinline__ float sq(uint2 v, float s) { const float a = lo(v.x), b = hi(v.x), c = lo(v.y), d = hi(v.y); s = __fmaf_rn(a, a, s); s = __fmaf_rn(b, b, s); s = __fmaf_rn(c, c, s); return __fmaf_rn(d, d, s); }
// second half of prepx<1> (hb_model_wide.cu): the row is in B0, e is the largest exponent seen by this thread
__device__ __forceinline__ void grid(const uint2* B0, float* q, int* E, const uint2* __restrict__ A, uint2* __restrict__ o, float* __restrict__ S, int d, int e) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = blockDim.x >> 5, db = d / 128, W = hbw::wb(d);
  #pragma unroll
  for (int s = 16; s; s >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, s));
  if (!lane) E[w] = e;
  __syncthreads();
  for (int i = 0; i < wr; ++i) e = max(e, E[i]);
#ifdef HBF90
  e = min(max(e, 1), 253); const float dn = __int_as_float((254 - e) << 23), up = __int_as_float(e << 23); int c = w;
  auto sqs = [&](int k) { const uint2 y = B0[k * 32 + lane], a = A[k * 32 + lane]; const float p = lo(y.x) * lo(a.x) * dn, t = hi(y.x) * hi(a.x) * dn, u = lo(y.y) * lo(a.y) * dn, v = hi(y.y) * hi(a.y) * dn; return (p * p + t * t) + (u * u + v * v); };
  for (; c + 3 * wr < db; c += 4 * wr) { float n[4];      // four slices share the reduction: 6 shuffles instead of 20, the same tree
    #pragma unroll
    for (int i = 0; i < 4; ++i) n[i] = sqs(c + i * wr);
    const float t = join<4, 16>(n, lane, [](float a, float b) { return a + b; }); if (!(lane & 7)) q[c + (lane >> 3) * wr] = t; }
  for (; c < db; c += wr) { float n = sqs(c);
    #pragma unroll
    for (int s = 16; s; s >>= 1) n += __shfl_xor_sync(0xffffffffu, n, s);
    if (!lane) q[c] = n; }
  __syncthreads();
  float mx = 0.f; for (int g = lane; g * W < db; g += 32) { const int c0 = g * W, c1 = min(c0 + W, db); float n = 0.f; for (int k = c0; k < c1; ++k) n += q[k]; mx = fmaxf(mx, n); }      // lane g adds group g, in order
  #pragma unroll
  for (int s = 16; s; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
  mx = sqrtf(mx); const float G = hbw::gof(d), s = mx > 0.f ? G / mx : 0.f;
  auto put = [&](auto one) { const float k = dn * s; for (int c = w; c < db; c += wr) { const uint2 y = B0[c * 32 + lane], a = A[c * 32 + lane]; uint2 u; auto f = [&](float p) { return one.value ? p * k : p * dn * s; };
    u.x = rh(f(lo(y.x) * lo(a.x)), f(hi(y.x) * hi(a.x)), y.x ^ a.x); u.y = rh(f(lo(y.y) * lo(a.y)), f(hi(y.y) * hi(a.y)), y.y ^ a.y); o[c * 32 + lane] = u; } };
  if (e > 40 && e < 220 && s < 1e9f) put(std::true_type{}); else put(std::false_type{});      // dn is a power of two: one product instead of two unless the row is extreme
  if (!threadIdx.x) *S = (mx / G) * up;
}
#else
  e = min(max(e, 1), 253); const float dn = __int_as_float((254 - e) << 23), up = __int_as_float(e << 23);
  for (int c = w; c < db; c += wr) { const uint2 y = B0[c * 32 + lane], a = A[c * 32 + lane]; const float p = lo(y.x) * lo(a.x) * dn, t = hi(y.x) * hi(a.x) * dn, u = lo(y.y) * lo(a.y) * dn, v = hi(y.y) * hi(a.y) * dn; float n = (p * p + t * t) + (u * u + v * v);
    #pragma unroll
    for (int s = 16; s; s >>= 1) n += __shfl_xor_sync(0xffffffffu, n, s);
    if (!lane) q[c] = n; }
  __syncthreads();
  float mx = 0.f;
  for (int c = 0; c < db;) { float n = 0.f; for (const int end = min(c + W, db); c < end; ++c) n += q[c]; mx = fmaxf(mx, n); }
  mx = sqrtf(mx); const float G = hbw::gof(d), s = mx > 0.f ? G / mx : 0.f;
  for (int c = w; c < db; c += wr) { const uint2 y = B0[c * 32 + lane], a = A[c * 32 + lane]; uint2 u;
    u.x = h2u(__floats2half2_rn(rintf(lo(y.x) * lo(a.x) * dn * s), rintf(hi(y.x) * hi(a.x) * dn * s))); u.y = h2u(__floats2half2_rn(rintf(lo(y.y) * lo(a.y) * dn * s), rintf(hi(y.y) * hi(a.y) * dn * s))); o[c * 32 + lane] = u; }
  if (!threadIdx.x) *S = (mx / G) * up;
}
#endif
#define SMEM extern __shared__ __align__(16) char sm[]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = blockDim.x >> 5, db = d / 128; const long r = blockIdx.x; uint2* B0 = reinterpret_cast<uint2*>(sm); float* q = reinterpret_cast<float*>(sm + d * 2); int* E = reinterpret_cast<int*>(q + db); float* R = reinterpret_cast<float*>(E + 16);
// x += y (if y is given), then the RMS norm with weight g, then the grid.  One row per block
__device__ __forceinline__ float silu(float x) { return bf(rb(x / (1.f + expf(-x)))); }
#ifdef HBF90
#define ADD2(v, u) make_uint2(add2(v.x, u.x), add2(v.y, u.y))
#define SG2(a, b) make_uint2(mul2(pk(siluf(lo(a.x)), siluf(hi(a.x))), b.x), mul2(pk(siluf(lo(a.y)), siluf(hi(a.y))), b.y))
#define EMAX Emax em
#define EADD(z) em.add(z)
#define EGET em.get()
#else
#define ADD2(v, u) make_uint2(pk(lo(v.x) + lo(u.x), hi(v.x) + hi(u.x)), pk(lo(v.y) + lo(u.y), hi(v.y) + hi(u.y)))
#define SG2(a, b) make_uint2(pk(silu(lo(a.x)) * lo(b.x), silu(hi(a.x)) * hi(b.x)), pk(silu(lo(a.y)) * lo(b.y), silu(hi(a.y)) * hi(b.y)))
#define EMAX int e = 0
#define EADD(z) e = max(e, ex(z))
#define EGET e
#endif
__global__ void __launch_bounds__(512) ang(uint16_t* __restrict__ X, const uint16_t* __restrict__ Y, const uint16_t* __restrict__ g, const uint16_t* __restrict__ A, uint16_t* __restrict__ XO, float* __restrict__ S, int d) {
  SMEM; uint2* x = reinterpret_cast<uint2*>(X + r * d); const uint2 *y = reinterpret_cast<const uint2*>(Y + r * d), *gg = reinterpret_cast<const uint2*>(g);
  for (int l = w; l < 4; l += wr) { float s = 0.f;
    for (int c = l; c < db; c += 4) { const int i = c * 32 + lane; uint2 v = x[i]; if (Y) { const uint2 u = y[i]; v = ADD2(v, u); x[i] = v; } B0[i] = v; s = sq(v, s); }
    #pragma unroll
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if (!lane) R[l] = s; }
  __syncthreads();
  const float t = ((R[0] + R[2]) + (R[1] + R[3])) / (float)d, rs = rsqrtf(t + 1e-6f); EMAX; __syncthreads();
  for (int c = w; c < db; c += wr) { const int i = c * 32 + lane; const uint2 v = B0[i], a = gg[i]; const uint2 z = make_uint2(pk(lo(a.x) * (rs * lo(v.x)), hi(a.x) * (rs * hi(v.x))), pk(lo(a.y) * (rs * lo(v.y)), hi(a.y) * (rs * hi(v.y)))); B0[i] = z; EADD(z); }
  grid(B0, q, E, reinterpret_cast<const uint2*>(A), reinterpret_cast<uint2*>(XO + r * d), S + r, d, EGET);
}
// Z = [gate, up] of the stacked product: SiLU(gate) * up, then the grid
__global__ void __launch_bounds__(512) sgu(const uint16_t* __restrict__ Z, const uint16_t* __restrict__ A, uint16_t* __restrict__ XO, float* __restrict__ S, int d) {
  SMEM; (void)R; const uint2 *g = reinterpret_cast<const uint2*>(Z + r * 2 * d), *u = reinterpret_cast<const uint2*>(Z + r * 2 * d + d); EMAX;
  for (int c = w; c < db; c += wr) { const int i = c * 32 + lane; const uint2 a = g[i], b = u[i], z = SG2(a, b); B0[i] = z; EADD(z); }
  grid(B0, q, E, reinterpret_cast<const uint2*>(A), reinterpret_cast<uint2*>(XO + r * d), S + r, d, EGET);
}
// attention output O [B*H, L, 128] -> grid of the rows [B*L, H*128]
__global__ void __launch_bounds__(512) og(const uint16_t* __restrict__ O, const uint16_t* __restrict__ A, uint16_t* __restrict__ XO, float* __restrict__ S, int d, int L) {
  SMEM; (void)R; const long b = r / L, l = r % L; EMAX;
  for (int c = w; c < db; c += wr) { const uint2 z = reinterpret_cast<const uint2*>(O + ((b * db + c) * L + l) * D)[lane]; B0[c * 32 + lane] = z; EADD(z); }
  grid(B0, q, E, reinterpret_cast<const uint2*>(A), reinterpret_cast<uint2*>(XO + r * d), S + r, d, EGET);
}
// The same three kernels for few rows (decoding steps): 32 warps per row, every global load is issued before the first one is needed, and each warp adds one group.  Same order of additions, same bits.
// K: slices of 128 values per warp (d <= 4096 K)
template <int K> __device__ __forceinline__ void gridf(const uint2 (&y)[K], const uint2 (&a)[K], float* q, int* E, uint2* __restrict__ o, float* __restrict__ S, int d) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, db = d / 128, W = hbw::wb(d); int e = 0; float p[K][4];
  #pragma unroll
  for (int k = 0; k < K; ++k) if (w + k * 32 < db) e = max(e, ex(y[k]));
  #pragma unroll
  for (int s = 16; s; s >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, s));
  if (!lane) E[w] = e;
  __syncthreads();
  e = E[lane];
  #pragma unroll
  for (int s = 16; s; s >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, s));
  e = min(max(e, 1), 253); const float dn = __int_as_float((254 - e) << 23), up = __int_as_float(e << 23);
  #pragma unroll
  for (int k = 0; k < K; ++k) if (w + k * 32 < db) { p[k][0] = lo(y[k].x) * lo(a[k].x) * dn; p[k][1] = hi(y[k].x) * hi(a[k].x) * dn; p[k][2] = lo(y[k].y) * lo(a[k].y) * dn; p[k][3] = hi(y[k].y) * hi(a[k].y) * dn;
    float n = (p[k][0] * p[k][0] + p[k][1] * p[k][1]) + (p[k][2] * p[k][2] + p[k][3] * p[k][3]);
    #pragma unroll
    for (int s = 16; s; s >>= 1) n += __shfl_xor_sync(0xffffffffu, n, s);
    if (!lane) q[w + k * 32] = n; }
  __syncthreads();
  float mx = 0.f;
  if (lane * W < db) { const int c0 = lane * W, n1 = min(c0 + W, db); float n = 0.f; for (int c = c0; c < n1; ++c) n += q[c]; mx = fmaxf(0.f, n); }      // lane g adds the slices of group g, in order
  #pragma unroll
  for (int s = 16; s; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
  mx = sqrtf(mx); const float G = hbw::gof(d), s = mx > 0.f ? G / mx : 0.f;
  #pragma unroll
  for (int k = 0; k < K; ++k) if (w + k * 32 < db) { uint2 u; u.x = h2u(__floats2half2_rn(rintf(p[k][0] * s), rintf(p[k][1] * s))); u.y = h2u(__floats2half2_rn(rintf(p[k][2] * s), rintf(p[k][3] * s))); o[(w + k * 32) * 32 + lane] = u; }
  if (!threadIdx.x) *S = (mx / G) * up;
}
#define SMEMF __shared__ uint2 B0[K * 1024]; __shared__ float q[K * 32], R[4]; __shared__ int E[32]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, db = d / 128; const long r = blockIdx.x; uint2 v[K], a[K];
#define EACH _Pragma("unroll") for (int k = 0; k < K; ++k) if (w + k * 32 < db)
#define IX ((w + k * 32) * 32 + lane)
template <int K> __global__ void __launch_bounds__(1024) angf(uint16_t* __restrict__ X, const uint16_t* __restrict__ Y, const uint16_t* __restrict__ g, const uint16_t* __restrict__ A, uint16_t* __restrict__ XO, float* __restrict__ S, int d) {
  SMEMF; uint2 u[K], gg[K]; uint2* x = reinterpret_cast<uint2*>(X + r * d); const uint2* y = reinterpret_cast<const uint2*>(Y + r * d);
  EACH { v[k] = x[IX]; gg[k] = reinterpret_cast<const uint2*>(g)[IX]; a[k] = reinterpret_cast<const uint2*>(A)[IX]; if (Y) u[k] = y[IX]; }
  EACH { if (Y) { v[k] = ADD2(v[k], u[k]); x[IX] = v[k]; } B0[IX] = v[k]; }
  __syncthreads();
  if (w < 4) { float s = 0.f; for (int c = w; c < db; c += 4) s = sq(B0[c * 32 + lane], s);
    #pragma unroll
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if (!lane) R[w] = s; }
  __syncthreads();
  const float t = ((R[0] + R[2]) + (R[1] + R[3])) / (float)d, rs = rsqrtf(t + 1e-6f);
  EACH v[k] = make_uint2(pk(lo(gg[k].x) * (rs * lo(v[k].x)), hi(gg[k].x) * (rs * hi(v[k].x))), pk(lo(gg[k].y) * (rs * lo(v[k].y)), hi(gg[k].y) * (rs * hi(v[k].y))));
  gridf<K>(v, a, q, E, reinterpret_cast<uint2*>(XO + r * d), S + r, d);
}
template <int K> __global__ void __launch_bounds__(1024) sguf(const uint16_t* __restrict__ Z, const uint16_t* __restrict__ A, uint16_t* __restrict__ XO, float* __restrict__ S, int d) {
  __shared__ float q[K * 32]; __shared__ int E[32]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, db = d / 128; const long r = blockIdx.x; uint2 v[K], a[K], g[K], u[K];
  EACH { g[k] = reinterpret_cast<const uint2*>(Z + r * 2 * d)[IX]; u[k] = reinterpret_cast<const uint2*>(Z + r * 2 * d + d)[IX]; a[k] = reinterpret_cast<const uint2*>(A)[IX]; }
  EACH v[k] = SG2(g[k], u[k]);
  gridf<K>(v, a, q, E, reinterpret_cast<uint2*>(XO + r * d), S + r, d);
}
template <int K> __global__ void __launch_bounds__(1024) ogf(const uint16_t* __restrict__ O, const uint16_t* __restrict__ A, uint16_t* __restrict__ XO, float* __restrict__ S, int d, int L) {
  __shared__ float q[K * 32]; __shared__ int E[32]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, db = d / 128; const long r = blockIdx.x, b = r / L, l = r % L; uint2 v[K], a[K];
  EACH { v[k] = reinterpret_cast<const uint2*>(O + ((b * db + w + k * 32) * L + l) * D)[lane]; a[k] = reinterpret_cast<const uint2*>(A)[IX]; }
  gridf<K>(v, a, q, E, reinterpret_cast<uint2*>(XO + r * d), S + r, d);
}
// RMS norm over 128 values and RoPE for N rows of one warp; row i is at position p + i
template <int N> __device__ __forceinline__ void nrope(uint2 (&k)[N], const uint2* __restrict__ g, const uint2* __restrict__ co, const uint2* __restrict__ si, long p, int lane) {
  float v[N];
  #pragma unroll
  for (int i = 0; i < N; ++i) v[i] = sq(k[i], 0.f);
  const float t = rsqrtf(join<N, 16>(v, lane, [](float a, float b) { return a + b; }) / 128.f + 1e-6f); const uint2 a = g[lane];
  #pragma unroll
  for (int i = 0; i < N; ++i) { const float rs = __shfl_sync(0xffffffffu, t, i * (32 / N)); const uint2 y = k[i], z = make_uint2(pk(lo(a.x) * (rs * lo(y.x)), hi(a.x) * (rs * hi(y.x))), pk(lo(a.y) * (rs * lo(y.y)), hi(a.y) * (rs * hi(y.y))));
    uint2 f = make_uint2(__shfl_xor_sync(0xffffffffu, z.x, 16), __shfl_xor_sync(0xffffffffu, z.y, 16)); if (lane < 16) { f.x ^= 0x80008000u; f.y ^= 0x80008000u; } const uint2 c = co[(p + i) * 32 + lane], s = si[(p + i) * 32 + lane];
#ifdef HBF90
    k[i] = make_uint2(add2(mul2(z.x, c.x), mul2(f.x, s.x)), add2(mul2(z.y, c.y), mul2(f.y, s.y))); }
#else
    auto m = [](float x, float c_, float y_, float s_) { return bf(rb(x * c_)) + bf(rb(y_ * s_)); };
    k[i] = make_uint2(pk(m(lo(z.x), lo(c.x), lo(f.x), lo(s.x)), m(hi(z.x), hi(c.x), hi(f.x), hi(s.x))), pk(m(lo(z.y), lo(c.y), lo(f.y), lo(s.y)), m(hi(z.y), hi(c.y), hi(f.y), hi(s.y)))); }
#endif
}
#define U2(p) reinterpret_cast<const uint2*>(p)
// Y [B*L, M] = stacked q, k, v.  Block (head of all sequences, 64 positions)
__global__ void __launch_bounds__(256) qp(const uint16_t* __restrict__ Y, const uint16_t* __restrict__ g, const uint16_t* __restrict__ co, const uint16_t* __restrict__ si, uint16_t* __restrict__ Q, int H, int L, int M) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5; const long h = blockIdx.x, p = (long)blockIdx.y * B + w * 8; const uint2* y = U2(Y + (h / H * L + p) * M + h % H * D) + lane; uint2* o = reinterpret_cast<uint2*>(Q + (h * L + p) * D) + lane; uint2 k[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) k[i] = y[(long)i * (M / 4)];
  nrope<8>(k, U2(g), U2(co), U2(si), p, lane);
  #pragma unroll
  for (int i = 0; i < 8; ++i) o[i * 32] = k[i];
}
__global__ void __launch_bounds__(256) kvp(const uint16_t* __restrict__ Y, const uint16_t* __restrict__ g, const uint16_t* __restrict__ co, const uint16_t* __restrict__ si, uint16_t* __restrict__ KO, uint16_t* __restrict__ VO, float4* __restrict__ ST, int H, int KV, int L, int Lm, int M) {
  __shared__ float a[B], b[B]; const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, tid = threadIdx.x; const long h = blockIdx.x, t = (long)blockIdx.y * B, p0 = t + w * 8, o0 = (h * Lm + p0) * D;
  const uint2 *y = U2(Y + (h / KV * L + p0) * M + (H + h % KV) * D) + lane; uint2 *ko = reinterpret_cast<uint2*>(KO + o0) + lane, *vo = reinterpret_cast<uint2*>(VO + o0) + lane, k[8], v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { k[i] = y[(long)i * (M / 4)]; v[i] = y[(long)i * (M / 4) + KV * 32]; }
  nrope<8>(k, U2(g), U2(co), U2(si), p0, lane);
  const float p = scale_rows<8, 0>(k, lane), q = scale_rows<8, 1>(v, lane), ip = 1.f / p, iq = 1.f / q;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { ko[i * 32] = toh(k[i], __shfl_sync(0xffffffffu, ip, i * 4)); vo[i * 32] = toh(v[i], __shfl_sync(0xffffffffu, iq, i * 4)); }
  if (!(lane & 3)) { a[w * 8 + (lane >> 2)] = p; b[w * 8 + (lane >> 2)] = q; } __syncthreads();
  if (tid < B) ST[h * Lm + t + tid] = make_float4(a[tid], b[tid], 0.f, 0.f);
}
// one decoding step: Y [B, M] = stacked q, k, v of one token per sequence.  Writes Q [B*H, 128] and the new rows of the cache
__global__ void sp(const uint16_t* __restrict__ Y, const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk, const uint16_t* __restrict__ co, const uint16_t* __restrict__ si, uint16_t* __restrict__ Q, uint16_t* __restrict__ KO, uint16_t* __restrict__ VO, float4* __restrict__ ST, const int* __restrict__ pos, int H, int KV, int Lm, int M) {
  const int lane = threadIdx.x, n = H + KV, b = blockIdx.x / n, j = blockIdx.x % n, p = pos[b]; const uint16_t* y = Y + (long)b * M; uint2 k[1] = {U2(y + j * D)[lane]}; nrope<1>(k, U2(j < H ? gq : gk), U2(co), U2(si), p, lane);
  if (j < H) { reinterpret_cast<uint2*>(Q + ((long)b * H + j) * D)[lane] = k[0]; return; }
  const uint2 v[1] = {U2(y + (j + KV) * D)[lane]}; const long o = (long)(b * KV + j - H) * Lm + p; const float s = scale_rows<1, 0>(k, lane), q = scale_rows<1, 1>(v, lane);
  reinterpret_cast<uint2*>(KO + o * D)[lane] = toh(k[0], 1.f / s); reinterpret_cast<uint2*>(VO + o * D)[lane] = toh(v[0], 1.f / q); if (!lane) ST[o] = make_float4(s, q, 0.f, 0.f);
}
__global__ void tsilu(uint16_t* O) { const int i = blockIdx.x * 256 + threadIdx.x; O[i] = (uint16_t)(__float_as_uint(silu(bf(i))) >> 16); }
template <class F> int smem(F* f, int d) { const int s = d * 2 + d / 32 + 112; cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, s); return s; }
}
#define RET return (int)cudaGetLastError()
extern "C" {
int hb_ang(uint16_t* X, const uint16_t* Y, const uint16_t* g, const uint16_t* A, uint16_t* XO, float* S, int n, int d, int wr) { if (wr == 32) { if (d <= 4096) hbf::angf<1><<<n, 1024, 0, hbs::stream>>>(X, Y, g, A, XO, S, d); else if (d <= 12288) hbf::angf<3><<<n, 1024, 0, hbs::stream>>>(X, Y, g, A, XO, S, d); else return -2; RET; } const int s = hbf::smem(hbf::ang, d); hbf::ang<<<n, wr * 32, s, hbs::stream>>>(X, Y, g, A, XO, S, d); RET; }
int hb_sgu(const uint16_t* Z, const uint16_t* A, uint16_t* XO, float* S, int n, int d, int wr) { if (wr == 32) { if (d <= 4096) hbf::sguf<1><<<n, 1024, 0, hbs::stream>>>(Z, A, XO, S, d); else if (d <= 12288) hbf::sguf<3><<<n, 1024, 0, hbs::stream>>>(Z, A, XO, S, d); else if (d <= 20480) hbf::sguf<5><<<n, 1024, 0, hbs::stream>>>(Z, A, XO, S, d); else return -2; RET; } const int s = hbf::smem(hbf::sgu, d); hbf::sgu<<<n, wr * 32, s, hbs::stream>>>(Z, A, XO, S, d); RET; }
int hb_og(const uint16_t* O, const uint16_t* A, uint16_t* XO, float* S, int n, int d, int L, int wr) { if (wr == 32) { if (d <= 4096) hbf::ogf<1><<<n, 1024, 0, hbs::stream>>>(O, A, XO, S, d, L); else if (d <= 12288) hbf::ogf<3><<<n, 1024, 0, hbs::stream>>>(O, A, XO, S, d, L); else return -2; RET; } const int s = hbf::smem(hbf::og, d); hbf::og<<<n, wr * 32, s, hbs::stream>>>(O, A, XO, S, d, L); RET; }
int hb_qkv(const uint16_t* Y, const uint16_t* gq, const uint16_t* gk, const uint16_t* co, const uint16_t* si, uint16_t* Q, uint16_t* KO, uint16_t* VO, float4* ST, int Bn, int H, int KV, int L, int Lm) { const int M = (H + 2 * KV) * 128; if (L % 64 || Lm % 64) return -2;
  hbf::qp<<<dim3(Bn * H, L / 64), 256, 0, hbs::stream>>>(Y, gq, co, si, Q, H, L, M); hbf::kvp<<<dim3(Bn * KV, L / 64), 256, 0, hbs::stream>>>(Y, gk, co, si, KO, VO, ST, H, KV, L, Lm, M); RET; }
int hb_sp(const uint16_t* Y, const uint16_t* gq, const uint16_t* gk, const uint16_t* co, const uint16_t* si, uint16_t* Q, uint16_t* KO, uint16_t* VO, float4* ST, const int* pos, int Bn, int H, int KV, int Lm) { hbf::sp<<<Bn * (H + KV), 32, 0, hbs::stream>>>(Y, gq, gk, co, si, Q, KO, VO, ST, pos, H, KV, Lm, (H + 2 * KV) * 128); RET; }
int hb_tsilu(uint16_t* O) { hbf::tsilu<<<256, 256>>>(O); RET; }
}
