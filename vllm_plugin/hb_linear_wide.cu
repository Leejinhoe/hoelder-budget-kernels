// HB linear layer, v8 (wide groups): one exact integer sum per output, one FP16 tensor-core pass, no second accumulator.
// Uses the CUTLASS headers (github.com/NVIDIA/cutlass, BSD-3-Clause, Copyright NVIDIA) for tiles, async copies and warp products.  Build: nvcc -I cutlass/include -std=c++17 --fmad=false
// Ours: CarryOp, Hi, ExactMma::run and the output step.
//
// Every row x is on ONE integer grid chosen so that each FG-wide group has ||x_g||^2 <= B = 2^24 - 2^(U-1).  Let S be the running FP32 sum of a tile.
//   (1) If |S| <= 2^(U-1) when a group starts, every partial sum inside the group is an integer of size <= 2^(U-1) + ||x_g|| ||w_g|| <= 2^24 (Cauchy-Schwarz), so FP32 is exact in any order.
//   (2) At the end of the group the carry h = round(S / 2^U) is taken out: S - h 2^U is exact and has size <= 2^(U-1), so (1) holds for the next group, for any number of groups.
//   (3) h needs |h| <= 2^(24-U) per group: U = 20, 21, 22 for at most 8, 16, 32 groups give totals <= 7 * 16, 15 * 8, 31 * 4, so 8 bits are enough (d <= 40960).
//   v8: a group is up to 1280 wide (FP32 scalar work is the bottleneck on GPUs with few FP32 lanes per tensor core), and the last group may be shorter.
//       Four outputs share one register.
// Hence h 2^U + S is the exact integer dot product of the whole row, and the final FMA rounds it once.  The result cannot depend on tile shape, order or GPU.
#include <cuda_runtime.h>
#include <stdint.h>
#include "cutlass/cutlass.h"
#include "cutlass/arch/mma.h"
#include "cutlass/gemm/warp/default_mma_tensor_op.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"
#include "hb_wide.h"
namespace hbl {
using namespace cutlass; using Half = cutlass::half_t;
__device__ __forceinline__ float fz(float x) { return fabsf(x) < 7.888609052210118e-31f ? 0.f : x; }
__device__ __forceinline__ uint32_t tobf(float x) { const uint32_t a = __float_as_uint(fz(x)); return (a + 0x7fffu + ((a >> 16) & 1u)) >> 16; }
constexpr int WM = 64, NI = WM / 16;
template <int M, int N, int KT, int ST, int WN, int U> struct Cfg {
  using Def = gemm::threadblock::DefaultMma<Half, layout::RowMajor, 8, Half, layout::ColumnMajor, 8, float, layout::RowMajor, arch::OpClassTensorOp, arch::Sm80,
                                            gemm::GemmShape<M, N, KT>, gemm::GemmShape<WM, WN, KT>, gemm::GemmShape<16, 8, 16>, ST, arch::OpMultiplyAdd>;
  using Mma = typename Def::ThreadblockMma;
  static constexpr int T = (M / WM) * (N / WN) * 32, SMB = sizeof(typename Mma::SharedStorage) > M * N * 2 ? sizeof(typename Mma::SharedStorage) : M * N * 2;
};
template <class Op_> struct CarryOp : Op_ {       // warp-level product whose fragment is the running exact sum
  using Arch = typename Op_::ArchMmaOperator; static constexpr int R = Op_::MmaIterations::kRow, C = Op_::MmaIterations::kColumn;
  struct FragmentC { float S[C][R][4];
    __device__ __forceinline__ void clear() {
      #pragma unroll
      for (int i = 0; i < C * R * 4; ++i) S[0][0][i] = 0.f; }
    __device__ __forceinline__ friend FragmentC& operator+=(FragmentC& a, const FragmentC&) { return a; } };      // CUTLASS names it for staged formats; never used here
  __device__ __forceinline__ void operator()(FragmentC& D, const typename Op_::TransformedFragmentA& A, const typename Op_::TransformedFragmentB& B, const FragmentC&) const {
    auto a = reinterpret_cast<const uint32_t*>(&A); auto b = reinterpret_cast<const uint32_t*>(&B);
    #pragma unroll
    for (int j = 0; j < C; ++j)
      #pragma unroll
      for (int k = 0; k < R; ++k) { const int i = j & 1 ? R - 1 - k : k; float* c = D.S[j][i]; const uint32_t *x = a + i * 4, *y = b + j * 2;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(y[0]), "r"(y[1])); } }
};
template <int NJ, int U> struct Hi {          // carries; each byte holds h + 128
  uint32_t h[NJ][NI]; static constexpr float C0 = 12583040.f * (1 << U);       // (1.5 * 2^23 + 128) 2^U: adding it rounds S to a multiple of 2^U and leaves h + 128 in the low byte
  __device__ __forceinline__ void clear() {
    #pragma unroll
    for (int i = 0; i < NI * NJ; ++i) h[0][i] = 0x80808080u; }
  __device__ __forceinline__ void take(float (&S)[NJ][NI][4]) {
    #pragma unroll
    for (int j = 0; j < NJ; ++j)
      #pragma unroll
      for (int i = 0; i < NI; ++i) { uint32_t b[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) { const float t = S[j][i][e] + C0; b[e] = __float_as_uint(t); S[j][i][e] -= t - C0; }
        h[j][i] += __byte_perm(__byte_perm(b[0], b[1], 0x0040), __byte_perm(b[2], b[3], 0x0040), 0x5410) - 0x80808080u; } }
  __device__ __forceinline__ float join(float S, int j, int i, int e) const { return __fmaf_rn(__uint_as_float(__byte_perm(h[j][i], 0x4b000000u, 0x7640 + e)) - 8388736.f, (float)(1 << U), S); }
};
template <class P> struct ExactPolicy : P { using Operator = CarryOp<typename P::Operator>; };
template <int M, int N, int KT, int ST, int WN, int U> struct Pipe_ { using C = Cfg<M, N, KT, ST, WN, U>; using Core = typename C::Def::MmaCore;
  using Mma = gemm::threadblock::MmaMultistage<typename Core::Shape, typename C::Mma::IteratorA, typename Core::SmemIteratorA, arch::CacheOperation::Global, typename C::Mma::IteratorB, typename Core::SmemIteratorB, arch::CacheOperation::Global,
                                               float, layout::RowMajor, ExactPolicy<typename Core::MmaPolicy>, ST>; };
template <int M, int N, int KT, int ST, int WN, int U> struct ExactMma : Pipe_<M, N, KT, ST, WN, U>::Mma {
  using Base = typename Pipe_<M, N, KT, ST, WN, U>::Mma; using Pipe = typename Base::PublicPipeState; using Frag = typename Base::FragmentC;
  __device__ __forceinline__ ExactMma(typename Base::SharedStorage& s, int tid, int w, int l) : Base(s, tid, w, l) {}
  __device__ __forceinline__ void run(int its, typename Base::IteratorA a, typename Base::IteratorB b, int wb, Frag& f, Hi<WN / 8, U>& h) {
    const int R = wb * 128 / KT; int left = its; Base::prologue(a, b, its); Base::gmem_wait(); Pipe p; f.clear(); h.clear();
    a.clear_mask(its == 0); b.clear_mask(its == 0);
    this->warp_tile_iterator_A_.set_kgroup_index(0); this->warp_tile_iterator_A_.load(p.warp_loaded_frag_A_[0]); ++this->warp_tile_iterator_A_;
    this->warp_tile_iterator_B_.set_kgroup_index(0); this->warp_tile_iterator_B_.load(p.warp_loaded_frag_B_[0]); ++this->warp_tile_iterator_B_;
    typename Base::Operator op; op.transform(p.warp_transformed_frag_A_[0], p.warp_transformed_frag_B_[0], p.warp_loaded_frag_A_[0], p.warp_loaded_frag_B_[0]);
    while (left > 0) { const int r = min(R, left); left -= r;
      for (int i = 0; i < r; ++i) Base::mac_loop_iter(p, f, a, b, its);
      if (left > 0) h.take(f.S);
    }
    cutlass::arch::cp_async_fence(); cutlass::arch::cp_async_wait<0>(); __syncthreads();
  }
};
// Blocks visit the rows of X first: X stays in L2 and each tile of a large weight matrix is read once.  Edge tiles may be partly outside Y.
template <int M, int N, int KT, int ST, int WN, int U> __global__ void __launch_bounds__(Cfg<M, N, KT, ST, WN, U>::T) linear(const Half* __restrict__ X, const float* __restrict__ SX, const Half* __restrict__ W, const float* __restrict__ SW, uint16_t* __restrict__ Y, int n, int m, int d) {
  using C = Cfg<M, N, KT, ST, WN, U>; using Mma = typename C::Mma; using My = ExactMma<M, N, KT, ST, WN, U>; extern __shared__ __align__(16) char sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, wm = w % (M / WM), wn = w / (M / WM), g = lane >> 2, t = lane & 3, i0 = blockIdx.x * M, j0 = blockIdx.y * N;
  typename Mma::IteratorA a(typename Mma::IteratorA::Params(layout::RowMajor(d)), const_cast<Half*>(X), {n, d}, tid, {i0, 0});
  typename Mma::IteratorB b(typename Mma::IteratorB::Params(layout::ColumnMajor(d)), const_cast<Half*>(W), {d, m}, tid, {0, j0});
  My mma(*reinterpret_cast<typename My::Base::SharedStorage*>(sm), tid, w, lane); constexpr int NJ = WN / 8; typename My::Frag f; Hi<NJ, U> hi; mma.run(d / KT, a, b, hbw::wb(d), f, hi);
  float sx[2 * NI], sw[2 * NJ];
  #pragma unroll
  for (int i = 0; i < 2 * NI; ++i) sx[i] = SX[min(i0 + wm * WM + g + i * 8, n - 1)];
  #pragma unroll
  for (int j = 0; j < 2 * NJ; ++j) sw[j] = SW[min(j0 + wn * WN + (j >> 1) * 8 + 2 * t + (j & 1), m - 1)];
  uint32_t* z = reinterpret_cast<uint32_t*>(sm);        // through shared memory, so that global stores are whole 128-byte lines
  #pragma unroll
  for (int i = 0; i < NI; ++i)
    #pragma unroll
    for (int j = 0; j < NJ; ++j)
      #pragma unroll
      for (int h = 0; h < 2; ++h) { const float u = sx[i * 2 + h]; const uint32_t lo = tobf(hi.join(f.S[j][i][h * 2], j, i, h * 2) * fz(u * sw[j * 2])), up = tobf(hi.join(f.S[j][i][h * 2 + 1], j, i, h * 2 + 1) * fz(u * sw[j * 2 + 1]));
        z[(wm * WM + i * 16 + g + h * 8) * (N / 2) + ((wn * WN / 2 + j * 4 + t) ^ ((g & (N / 8 - 1)) << 2))] = lo | (up << 16); }
  __syncthreads();
  constexpr int E = N / 8, QN = M * E / C::T;       // 16-byte pieces per row; pieces per thread
  #pragma unroll
  for (int q = 0; q < QN; ++q) { const int e = q * C::T + tid, r = e / E, c = e % E; if (i0 + r < n && j0 + c * 8 < m) *reinterpret_cast<uint4*>(Y + (long)(i0 + r) * m + j0 + c * 8) = reinterpret_cast<const uint4*>(z)[r * E + (c ^ (r & 7 & (E - 1)))]; }
}
template <int M, int N, int KT, int ST, int WN, int U> int go(const void* X, const float* SX, const void* W, const float* SW, uint16_t* Y, int n, int m, int d) {
  if (d % 128 || d > 40960 || m % 8) return -2; constexpr int smb = Cfg<M, N, KT, ST, WN, U>::SMB; auto* f = linear<M, N, KT, ST, WN, U>;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smb); f<<<dim3((n + M - 1) / M, (m + N - 1) / N), Cfg<M, N, KT, ST, WN, U>::T, smb, hbs::stream>>>((const Half*)X, SX, (const Half*)W, SW, Y, n, m, d); return (int)cudaGetLastError(); }
}
#include "hb_linear_few.h"
extern "C" void hb_stream(void* s) { hbs::stream = (cudaStream_t)s; }
extern "C" int hb_lin(const void* X, const float* SX, const void* W, const float* SW, uint16_t* Y, int n, int m, int d, int tile) {      // all shapes give the same bits
  const int u = hbw::uof(d);
#define FEW(...) (n <= 16 ? hbf1::go<1, __VA_ARGS__>(X, SX, W, SW, Y, n, m, d) : hbf1::go<2, __VA_ARGS__>(X, SX, W, SW, Y, n, m, d))
  if (tile >= 10) return tile == 10 ? FEW(16, 2) : tile == 11 ? FEW(32, 1) : tile == 12 ? FEW(32, 2) : tile == 13 ? FEW(32, 3) : tile == 14 ? FEW(16, 4) : tile == 16 ? FEW(8, 2) : tile == 17 ? FEW(8, 4) : tile == 18 ? FEW(8, 8) : tile == 19 ? FEW(16, 2, 16) : tile == 20 ? FEW(16, 4, 16) : tile == 21 ? FEW(8, 4, 16) : tile == 22 ? FEW(8, 4, 4) : tile == 23 ? FEW(16, 2, 8, 2) : tile == 24 ? FEW(16, 2, 8, 4) : tile == 25 ? FEW(32, 2, 8, 4) : tile == 26 ? FEW(32, 1, 8, 4) : tile == 27 ? FEW(32, 2, 8, 2) : FEW(64, 1);      // few rows: decoding steps
#undef FEW
#define GO(U) (tile == 5 ? hbl::go<64, 128, 64, 3, 32, U>(X, SX, W, SW, Y, n, m, d) : tile == 6 ? hbl::go<64, 64, 64, 6, 32, U>(X, SX, W, SW, Y, n, m, d) : tile == 7 ? hbl::go<64, 128, 64, 4, 32, U>(X, SX, W, SW, Y, n, m, d) : tile == 8 ? hbl::go<64, 64, 64, 4, 32, U>(X, SX, W, SW, Y, n, m, d) : tile == 9 ? hbl::go<64, 128, 32, 6, 32, U>(X, SX, W, SW, Y, n, m, d) : tile == 3 ? hbl::go<64, 32, 32, 3, 32, U>(X, SX, W, SW, Y, n, m, d) : tile == 4 ? hbl::go<64, 64, 32, 3, 32, U>(X, SX, W, SW, Y, n, m, d) : tile == 2 ? hbl::go<128, 256, 32, 3, 64, U>(X, SX, W, SW, Y, n, m, d) : tile == 1 ? hbl::go<128, 128, 64, 3, 32, U>(X, SX, W, SW, Y, n, m, d) : hbl::go<64, 128, 32, 3, 32, U>(X, SX, W, SW, Y, n, m, d))
  return u == 20 ? GO(20) : u == 21 ? GO(21) : GO(22); }
