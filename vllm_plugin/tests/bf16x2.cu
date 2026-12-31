// exhaustive proofs for the packed BF16 instructions used on sm_90 and later: each must give the bits of the plain formula for every input
#include <cuda_runtime.h>
#include <cstdint>
#define FI __device__ __forceinline__
FI float bf(uint32_t x) { return __uint_as_float(x << 16); }
FI uint32_t rb(float x) { const uint32_t a = __float_as_uint(x); return (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
FI uint32_t cv(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
FI uint32_t mul2(uint32_t a, uint32_t b) { uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u)); return r; }
FI uint32_t add2(uint32_t a, uint32_t b) { uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b)); return r; }
FI uint32_t umax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
FI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FI float rcpz(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FI float rcps(float x) { float y; asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FI bool nan16(uint32_t x) { return (x & 0x7fff) > 0x7f80; }
FI float sil(int w, float x) { const float d = 1.f + ex2(x * -1.4426950408889634f); if (w == 0) return x * rcpz(d); const float r = rcps(d); float q = x * r; if (w == 2) q = __fmaf_rn(r, __fmaf_rn(-d, q, x), q); if (w == 3) { const float e = 1.f + expf(-x); return x * rcps(e); } return q; }
// what: 0 cvt over all 2^32 floats, 1 mul2, 2 add2, 3 umax2 over all pairs of BF16 numbers, 4..7 SiLU variants over all 65,536
__global__ void run(int what, unsigned long long* c, uint32_t* first) { const uint32_t u = blockIdx.x * 1024u + threadIdx.x, step = gridDim.x * 1024u; const uint32_t n = what >= 4 ? 1 : (uint32_t)((1ull << 32) / step); unsigned long long bad = 0, z = 0;
  if (what >= 4) { if (u >= 65536) return; const float x = bf(u); if (nan16(u)) return; const uint32_t a = rb(x / (1.f + expf(-x))), b = cv(sil(what - 4, x), 0.f) & 0xffff; if (nan16(a) && nan16(b)) return; if (a != b) { const uint32_t i = atomicAdd((unsigned*)first, 1); if (i < 8) { first[1 + 3 * i] = u; first[2 + 3 * i] = a; first[3 + 3 * i] = b; } atomicAdd(c, 1ull); } return; }
  for (uint32_t k = 0; k < n; ++k) { const uint32_t v = u + k * step, p = v & 0xffff, q = v >> 16; uint32_t a, b;
    if (what == 0) { const float x = __uint_as_float(v); if (x != x) continue; a = rb(x); b = cv(x, 1.f); if (b >> 16 != 0x3f80) ++bad; b &= 0xffff; }
    else { if (nan16(p) || nan16(q)) continue; const uint32_t A = p | (q << 16), Bq = q | (p << 16); const uint32_t r = what == 1 ? mul2(A, Bq) : what == 2 ? add2(A, Bq) : umax2(A, Bq); a = what == 1 ? rb(bf(p) * bf(q)) : what == 2 ? rb(bf(p) + bf(q)) : max(p, q); b = r & 0xffff; if ((r >> 16) != b) ++bad; }
    if (nan16(a) && nan16(b)) continue; if (a != b) { ++bad; if ((a & 0x7f80) == 0 || (b & 0x7f80) == 0) ++z; const uint32_t i = atomicAdd((unsigned*)first, 1); if (i < 8) { first[1 + 3 * i] = v; first[2 + 3 * i] = a; first[3 + 3 * i] = b; } } }
  if (bad) atomicAdd(c, bad); if (z) atomicAdd(c + 1, z); }
extern "C" int f90_run(int what, unsigned long long* out, uint32_t* first) { unsigned long long* c; uint32_t* f; cudaMalloc(&c, 16); cudaMalloc(&f, 256); cudaMemset(c, 0, 16); cudaMemset(f, 0, 256); run<<<4096, 1024>>>(what, c, f); int e = cudaMemcpy(out, c, 16, cudaMemcpyDeviceToHost); cudaMemcpy(first, f, 256, cudaMemcpyDeviceToHost); cudaFree(c); cudaFree(f); return e; }
