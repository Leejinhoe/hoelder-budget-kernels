// The linear layer for few rows (decoding steps, n <= 32): same specification and same bits as linear() in hb_linear_wide.cu.
// A decoding step only streams W from memory.  Wide tiles cut a matrix with 2,048 outputs into 16 blocks, so most of the GPU idles.  Here a block takes NB outputs and its 8 warps split the d inputs:
//   every warp sums its own part of every group (a part of a group obeys the group's bound), takes the carry at group ends, and the 8 partial sums are added as 32-bit integers.
//   The total is the exact integer dot product (|total| <= 124 * 2^22 + 2^24 < 2^31), and its conversion to FP32 rounds exactly as the final FMA of linear() does.
// The order of the inputs inside a tensor-core step is free because the sums are exact, so fragments are read straight from memory as 16-byte pieces: no staging through shared memory.
#pragma once
namespace hbf1 {
__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
template <int NR, int NB, int DP, int NW, int KS> __global__ void __launch_bounds__(NW * 32) few(const uint4* __restrict__ X, const float* __restrict__ SX, const uint4* __restrict__ W, const float* __restrict__ SW, uint16_t* __restrict__ Y, int* __restrict__ P, int* __restrict__ cnt, int n, int m, int d) {
  constexpr int NJ = NB / 8; extern __shared__ __align__(16) char sm[]; int* T = reinterpret_cast<int*>(sm);       // T[warp][row][column]
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, j0 = blockIdx.x * NB, pit = d / 8, st = d / 32, sl = blockIdx.y * NW + w, s0 = sl * st / (KS * NW), s1 = (sl + 1) * st / (KS * NW), gs = hbw::wb(d) * 4;
  const float C0 = 12582912.f * (float)(1 << hbw::uof(d)); float S[NR][NJ][4]; int H[NR][NJ][4]; uint4 a[DP][NR][2], b[DP][NJ];
  #pragma unroll
  for (int i = 0; i < NR * NJ * 4; ++i) { (&S[0][0][0])[i] = 0.f; (&H[0][0][0])[i] = 0; }
  auto load = [&](int p, int s) {      // thread (g, t) holds inputs 32 s + 8 t .. + 7 of rows g, g + 8 and of outputs g
    #pragma unroll
    for (int j = 0; j < NJ; ++j) b[p][j] = W[(long)(j0 + j * 8 + g) * pit + s * 4 + t];
    #pragma unroll
    for (int i = 0; i < NR * 2; ++i) { const int r = i * 8 + g; a[p][i >> 1][i & 1] = r < n ? X[(long)r * pit + s * 4 + t] : make_uint4(0u, 0u, 0u, 0u); } };
  auto use = [&](int p, int s) {
    #pragma unroll
    for (int i = 0; i < NR; ++i)
      #pragma unroll
      for (int j = 0; j < NJ; ++j) { const uint4 &u = a[p][i][0], &v = a[p][i][1], &y = b[p][j]; mma16(S[i][j], u.x, v.x, u.y, v.y, y.x, y.y); mma16(S[i][j], u.z, v.z, u.w, v.w, y.z, y.w); }
    if ((s + 1) % gs == 0)
      #pragma unroll
      for (int i = 0; i < NR * NJ * 4; ++i) { float& x = (&S[0][0][0])[i]; const float c = (x + C0) - C0; (&H[0][0][0])[i] += (int)c; x -= c; } };
  #pragma unroll
  for (int p = 0; p < DP; ++p) if (s0 + p < s1) load(p, s0 + p);
  for (int s = s0; s < s1; s += DP) {
    #pragma unroll
    for (int p = 0; p < DP; ++p) if (s + p < s1) { use(p, s + p); if (s + p + DP < s1) load(p, s + p + DP); } }
  #pragma unroll
  for (int i = 0; i < NR; ++i)
    #pragma unroll
    for (int j = 0; j < NJ; ++j)
      #pragma unroll
      for (int e = 0; e < 4; ++e) T[(w * NR * 16 + i * 16 + (e >> 1) * 8 + g) * NB + j * 8 + 2 * t + (e & 1)] = H[i][j][e] + (int)S[i][j][e];
  __syncthreads();
  if (KS > 1) {        // the inputs are also split over KS blocks: integer atomics add the partial sums in any order, and the block that comes last writes Y and leaves P at zero
    __shared__ int last;
    #pragma unroll
    for (int q = 0; q < (NR * NB * 16 + NW * 32 - 1) / (NW * 32); ++q) { const int e = q * NW * 32 + tid, r = e / NB, c = e % NB; if (r < NR * 16 && r < n) { int x = 0;
        #pragma unroll
        for (int k = 0; k < NW; ++k) x += T[(k * NR * 16 + r) * NB + c];
        atomicAdd(P + (long)r * m + j0 + c, x); } }
    __threadfence(); __syncthreads();
    if (!tid) { last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1; if (last) cnt[blockIdx.x] = 0; }
    __syncthreads(); if (!last) return;
    __threadfence();
    #pragma unroll
    for (int q = 0; q < (NR * NB * 8 + NW * 32 - 1) / (NW * 32); ++q) { const int e = q * NW * 32 + tid, r = e / (NB / 2), c = (e % (NB / 2)) * 2; if (r < NR * 16 && r < n) { int* o = P + (long)r * m + j0 + c; const int x = atomicExch(o, 0), y = atomicExch(o + 1, 0);
        const float u = SX[r]; *reinterpret_cast<uint32_t*>(Y + (long)r * m + j0 + c) = hbl::tobf((float)x * hbl::fz(u * SW[j0 + c])) | (hbl::tobf((float)y * hbl::fz(u * SW[j0 + c + 1])) << 16); } }
    return; }
  #pragma unroll
  for (int q = 0; q < (NR * NB * 8 + NW * 32 - 1) / (NW * 32); ++q) { const int e = q * NW * 32 + tid, r = e / (NB / 2), c = (e % (NB / 2)) * 2; if (r < NR * 16 && r < n && j0 + c < m) { int x = 0, y = 0;
      #pragma unroll
      for (int k = 0; k < NW; ++k) { x += T[(k * NR * 16 + r) * NB + c]; y += T[(k * NR * 16 + r) * NB + c + 1]; }
      const float u = SX[r]; *reinterpret_cast<uint32_t*>(Y + (long)r * m + j0 + c) = hbl::tobf((float)x * hbl::fz(u * SW[j0 + c])) | (hbl::tobf((float)y * hbl::fz(u * SW[j0 + c + 1])) << 16); } }
}
static int* part(size_t n) { static int* p = 0; static size_t c = 0; if (n > c) { if (p) cudaFree(p); c = n; if (cudaMalloc(&p, n * 4)) { p = 0; c = 0; return 0; } cudaMemset(p, 0, n * 4); } return p; }      // zero between calls
template <int NR, int NB, int DP, int NW = 8, int KS = 1> int go(const void* X, const float* SX, const void* W, const float* SW, uint16_t* Y, int n, int m, int d) {
  if (d % 128 || d > 40960 || m % NB || n > NR * 16) return -2; const int s = NW * NR * 16 * NB * 4; auto* f = few<NR, NB, DP, NW, KS>; cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, s);
  int *P = 0, *C = 0; if (KS > 1) { if (m > 40960) return -2; C = part(8192 + 32 * 40960); if (!C) return -4; P = C + 8192; }
  f<<<dim3(m / NB, KS), NW * 32, s, hbs::stream>>>((const uint4*)X, SX, (const uint4*)W, SW, Y, P, C, n, m, d); return (int)cudaGetLastError(); }
}
