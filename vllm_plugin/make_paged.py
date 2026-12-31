# Builds the first version of hb_paged.cu and its headers in out/paged_base (or the folder given); the files in this folder were extended after that.
# It takes the kernels in ../kernels and changes ADDRESSES ONLY (KV blocks of vLLM instead of one contiguous cache).  Every replacement must match exactly, so the arithmetic is unchanged.
import re,sys,os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","kernels"); rd=lambda f: open(os.path.join(R,f)).read()
def sub(s,a,b,n=1): assert s.count(a)==n,(s.count(a),a[:90]); return s.replace(a,b)
def fn(s,start,end): i=s.index(start); return s[i:s.index(end,i)]
dec=rd("hb_decode.cu"); spl=rd("hb_decode_split.h"); att=rd("hb_attention_fast.cu")
SIG="const int* __restrict__ pos, int H, int KV, int Lm, float c0"; NSIG="const Seq sq, int H, int KV, float c0"
ADR="const long o = kb + (long)n * B;"
def one(s,name):                      # kernels with one query head per block
    s=sub(s,SIG,NSIG); s=re.sub(r"\bdecx?\(",name+"(",s,count=1)
    s=re.sub(r"b = i / H, row = pos\[b\], last = row / B; const long kb = [^;]*;","b = i / H, row = sq.row(b), last = row / B, hk = (i % H) / (H / KV); if (row < 0) return; const long i0 = (long)sq.tok(b) * H + i % H; const int* bt = sq.bt + (long)b * sq.nb;",s,count=1); assert "sq.row" in s
    s=sub(s,ADR,"const long o = ((long)bt[n] * KV + hk) * B;"); s=sub(s,"Q + (long)i * D","Q + i0 * D"); return sub(s,"O + (long)i * D","O + i0 * D")
def shared(s,name):                   # kernels for all query heads of one key/value head
    s=sub(s,SIG,NSIG); s=re.sub(r"\bdec(s|m|mx)\(",name+"(",s,count=1)
    s=re.sub(r"b = g / KV, row = pos\[b\], last = row / B; const long kb = \(long\)g \* Lm, i0 = \(long\)b \* H \+ \(g % KV\) \* SH;","b = g / KV, row = sq.row(b), last = row / B, hk = g % KV; if (row < 0) return; const long i0 = (long)sq.tok(b) * H + hk * SH, j0 = (long)b * H + hk * SH; (void)j0; const int* bt = sq.bt + (long)b * sq.nb;",s,count=1); assert "sq.row" in s
    return sub(s,ADR,"const long o = ((long)bt[n] * KV + hk) * B;")
k1=one(fn(dec,"__global__ void __launch_bounds__(NWP * 32) dec(","// The same step for SH"),"pdec")
k2=shared(fn(dec,"template <int SH, int NW_> __global__ void __launch_bounds__(NW_ * 32) decs(","\n#if __CUDA_ARCH__ >= 800 || !defined"),"pdecs")
k3=shared(fn(dec,"template <int SH, int NW_> __global__ void __launch_bounds__(NW_ * 32) decm(",'#include "hb_decode_split.h"'),"pdecm")
k4=one(fn(spl,"__global__ void __launch_bounds__(NWP * 32) decx(","template <int SH, int NW_>"),"pdecx")
k5=shared(fn(spl,"template <int SH, int NW_> __global__ void __launch_bounds__(NW_ * 32) decmx(","struct Scr"),"pdecmx")
for a,b in(("GD[(i0 + h) * NT + n]","GD[(j0 + h) * NT + n]"),("GT[((i0 + h) * NT + n) * 32 + lane]","GT[((j0 + h) * NT + n) * 32 + lane]"),("GT + (i0 + h) * NT * 32 + lane, *gd = GD + (i0 + h) * NT","GT + (j0 + h) * NT * 32 + lane, *gd = GD + (j0 + h) * NT")): k5=sub(k5,a,b)      # scratch is indexed by sequence, not by token
# whole prompts: rows [p0, p1) of every sequence with more than one new token; block = one query head x 128 positions
a=fn(att,"__global__ void __launch_bounds__(NT) attn(const uint4* __restrict__ Q, const uint4* __restrict__ K, const uint4* __restrict__ V, const uint4* __restrict__ ST, uint16_t* __restrict__ O, int L, int share, float c0) {\n  extern __shared__ __align__(16) char sm[]; uint4* K0","\n#endif\n#if STG == 1")
a=sub(a,"attn(const uint4*","pattn(const uint4*"); a=sub(a,"int L, int share, float c0","const Seq sq, int H, int KV, float c0")
a=sub(a,"const int h = blockIdx.x, m0 = (gridDim.y - 1 - blockIdx.y) * 128, tid","int it = gridDim.y - 1 - blockIdx.y, sid = -1, p0 = 0, p1 = 0, m0 = 0; for (int s = 0; s < sq.n; ++s) { const int q = sq.qs[s + 1] - sq.qs[s]; if (q < 2) continue; p1 = sq.len[s]; p0 = p1 - q; const int f = p0 / 128, c = (p1 - 1) / 128 - f + 1; if (it < c) { sid = s; m0 = (f + it) * 128; break; } it -= c; }\n  if (sid < 0) return;\n  const int h = blockIdx.x, tid")
a=re.sub(r"const long hb = \(long\)h \* L, kb = .*?sg = ST \+ kb;","const long t0 = (long)sq.qs[sid] - p0, hk = h / (H / KV); const int* bt = sq.bt + (long)sid * sq.nb; const int tl = (p1 - 1) / B; auto tile = [&](int n) { return ((long)bt[min(n, tl)] * KV + hk) * B; };      // a tile past the end is never used; the last one is read instead",a,count=1); assert "tile = [&]" in a
a=sub(a,"; const uint4 *kt = kg + tid, *vt = vg + tid;",";"); a=sub(a,"const uint4 *a = kt + n * 1024L, *b = vt + n * 1024L;","const long o = tile(n); const uint4 *a = K + o * 16 + tid, *b = V + o * 16 + tid;")
a=sub(a,"sg + n * 64 + tid","ST + o + tid")
a=sub(a,"const uint2* qg = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(Q) + (hb + m0 + rg * 16) * D) + lane;","const uint2* qg = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(Q) + (long)h * D) + lane;")
a=sub(a,"x[i] = qg[i * 32];","x[i] = qg[(t0 + min(max(m0 + rg * 16 + i, p0), p1 - 1)) * H * 32];")
a=sub(a,"const float iz = 1.f / Z[ri]; uint32_t* o = reinterpret_cast<uint32_t*>(O + (hb + row[ri]) * D);","if (row[ri] < p0 || row[ri] >= p1) continue; const float iz = 1.f / Z[ri]; uint32_t* o = reinterpret_cast<uint32_t*>(O + ((t0 + row[ri]) * H + h) * D);")
import shutil
W=sys.argv[1] if len(sys.argv)>1 else os.path.join(R,"..","out","paged_base"); os.makedirs(W,exist_ok=True); wr=lambda f,t: open(os.path.join(W,f),"w").write(t)
for f in("hb_wide.h","hb_linear_wide.cu","hb_linear_few.h","hb_model_wide.cu"): shutil.copy(os.path.join(R,f),os.path.join(W,f))
shutil.copy(os.path.join(R,"hb_attention.cu"),os.path.join(W,"hb_attention_base.h")); wr("hb_model_wide.cu",sub(rd("hb_model_wide.cu"),'"hb_attention.cu"','"hb_attention_base.h"'))
wr("hb_att.h",re.sub(r"\bPV\b","AHEAD_V",re.sub(r"\bPS\b","AHEAD_S",att)))      # macro names that clash with variables of the decoding kernels
wr("hb_dec.h",sub(sub(dec,'#include "hb_attention.cu"','#include "hb_att.h"'),'#include "hb_decode_split.h"',spl)); wr("hb_fus.h",sub(rd("hb_fused.cu"),'#include "hb_decode.cu"','#include "hb_dec.h"'))
a=re.sub(r"\bPV\b","AHEAD_V",re.sub(r"\bPS\b","AHEAD_S",a))
H='''// HB kernels on vLLM's paged KV cache.  GENERATED by make_paged.py from the v8 kernels: only addresses differ, the arithmetic is copied text.
//   KV block = 64 slots = one 64-key tile.  Inside a block: [KV head][slot][128].  Scales: one float4 per slot and head, indexed like the rows.
//   Q and O are [token][head][128], tokens of all sequences one after another (vLLM's order).
#include "hb_fus.h"
struct Seq { const int *qs, *len, *bt; int n, nb;      // first token of each sequence, its length with the new tokens, its block numbers
  __device__ __forceinline__ int row(int b) const { return qs[b + 1] - qs[b] == 1 ? len[b] - 1 : -1; } __device__ __forceinline__ int tok(int b) const { return qs[b]; } };
namespace hbp {
using namespace hb; using hbd::h2; using hbd::NWP; using hbd::mma4;
'''
P='''
// Y [N, M] = stacked q, k, v of N tokens at any positions -> Q [N][H][128] and the integer rows of the cache.  One block per head and 8 tokens... rows are independent
__global__ void psp(const uint16_t* __restrict__ Y, const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk, const uint16_t* __restrict__ co, const uint16_t* __restrict__ si, uint16_t* __restrict__ Q, uint16_t* __restrict__ KO, uint16_t* __restrict__ VO, float4* __restrict__ ST, const PT* __restrict__ pos, const ST_* __restrict__ slot, int N, int H, int KV, int M) {
  const int lane = threadIdx.x & 31, j = blockIdx.x; const long r = (long)blockIdx.y * WPB + (threadIdx.x >> 5); if (r >= N) return; const int p = (int)pos[r]; const uint16_t* y = Y + r * M; uint2 k[1] = {U2(y + j * D)[lane]}; hbf::nrope<1>(k, U2(j < H ? gq : gk), U2(co), U2(si), p, lane);
  if (j < H) { reinterpret_cast<uint2*>(Q + (r * H + j) * D)[lane] = k[0]; return; }
  const long sl = (long)slot[r]; if (sl < 0) return; const uint2 v[1] = {U2(y + (j + KV) * D)[lane]}; const long o = (sl / B * KV + j - H) * B + sl % B; const float s = scale_rows<1, 0>(k, lane), q = scale_rows<1, 1>(v, lane);
  reinterpret_cast<uint2*>(KO + o * D)[lane] = toh(k[0], 1.f / s); reinterpret_cast<uint2*>(VO + o * D)[lane] = toh(v[0], 1.f / q); if (!lane) ST[o] = make_float4(s, q, 0.f, 0.f);
}
}
extern "C" {
int hbp_qkv(const uint16_t* Y, const uint16_t* gq, const uint16_t* gk, const uint16_t* co, const uint16_t* si, uint16_t* Q, uint16_t* KO, uint16_t* VO, float4* ST, const hbp::PT* pos, const hbp::ST_* slot, int N, int H, int KV) { hbp::psp<<<dim3(H + KV, (N + hbp::WPB - 1) / hbp::WPB), hbp::WPB * 32, 0, hbs::stream>>>(Y, gq, gk, co, si, Q, KO, VO, ST, pos, slot, N, H, KV, (H + 2 * KV) * 128); RET; }
// prompts: every sequence with two or more new tokens.  N tokens in all, so at most N / 128 + 2 n blocks of 128 positions
int hbp_prompt(const uint16_t* Q, const uint16_t* KO, const uint16_t* VO, const float4* ST, uint16_t* O, const int* qs, const int* len, const int* bt, int n, int nb, int N, int H, int KV) { cudaFuncSetAttribute(hbp::pattn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)hb::SMB); const Seq sq = {qs, len, bt, n, nb};
  hbp::pattn<<<dim3(H, N / 128 + 2 * n), hb::NT, hb::SMB, hbs::stream>>>((const uint4*)Q, (const uint4*)KO, (const uint4*)VO, (const uint4*)ST, O, sq, H, KV, C0); RET; }
// one new token: every sequence with exactly one.  nw: 0 one head per block, 4/8 shared heads, 104/108 shared heads on tensor cores; ks blocks per head.  Neither changes a bit
int hbp_step(const uint16_t* Q, const uint16_t* KO, const uint16_t* VO, const float4* ST, uint16_t* O, const int* qs, const int* len, const int* bt, int n, int nb, int H, int KV, int nw, int ks) { const Seq sq = {qs, len, bt, n, nb}; const int sh = H / KV;
  if (ks > 1) { if ((long)n * H > 65536) return -2; const hbd::Scr g = hbd::scratch((size_t)n * H, nb); if (!g.C) return -4;
    if (!nw) hbp::pdecx<<<dim3(n * H, ks), hbp::NWP * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, sq, H, KV, C0, g.T, g.G, g.C, ks, nb);
#define G(SH, W) hbp::pdecmx<SH, W><<<dim3(n * KV, ks), W * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, sq, H, KV, C0, g.T, g.G, g.C, ks, nb)
#define ALL if (sh == 1) { if (nw % 100 == 4) G(1, 4); else G(1, 8); } else if (sh == 2) { if (nw % 100 == 4) G(2, 4); else G(2, 8); } else if (sh == 4) { if (nw % 100 == 4) G(4, 4); else G(4, 8); } else return -3
    else { ALL; } RET; }
#undef G
  if (!nw) { hbp::pdec<<<n * H, hbp::NWP * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, sq, H, KV, C0); RET; }
#define G(SH, W) hbp::pdecm<SH, W><<<n * KV, W * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, sq, H, KV, C0)
  if (nw > 100) { ALL; RET; }
#undef G
#define G(SH, W) hbp::pdecs<SH, W><<<n * KV, W * 32, 0, hbs::stream>>>(Q, KO, VO, ST, O, sq, H, KV, C0)
  ALL; RET; }
}
'''
nr=fn(rd("hb_fused.cu"),"template <int N> __device__ __forceinline__ void nrope(","#define U2(p)"); nr=sub(nr,"nrope(uint2","nropev(uint2"); nr=sub(nr,"long p, int lane","const int* p, int lane"); assert nr.count("(p + i)")==2; nr="using hbf::pk; using hbf::sq; using hbf::lo; using hbf::hi; using hbf::rb;\n"+nr.replace("(p + i)","(long)p[i]")
P8='''
// the same for whole prompts: one warp takes 8 tokens of one head and shares the reductions, as kvp and qp of v8
__global__ void __launch_bounds__(256) psp8(const uint16_t* __restrict__ Y, const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk, const uint16_t* __restrict__ co, const uint16_t* __restrict__ si, uint16_t* __restrict__ Q, uint16_t* __restrict__ KO, uint16_t* __restrict__ VO, float4* __restrict__ ST, const PT* __restrict__ pos, const ST_* __restrict__ slot, int N, int H, int KV, int M) {
  const int lane = threadIdx.x & 31, j = blockIdx.x; const long r0 = (long)blockIdx.y * 64 + (threadIdx.x >> 5) * 8; if (r0 >= N) return; const uint2* y = U2(Y + j * D) + lane; uint2 k[8]; int p[8]; const long m4 = M / 4;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { const long r = min(r0 + i, (long)N - 1); p[i] = (int)pos[r]; k[i] = y[r * m4]; }
  nropev<8>(k, U2(j < H ? gq : gk), U2(co), U2(si), p, lane);
  if (j < H) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (r0 + i < N) reinterpret_cast<uint2*>(Q + ((r0 + i) * H + j) * D)[lane] = k[i];
    return; }
  uint2 v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = y[min(r0 + i, (long)N - 1) * m4 + KV * 32];
  const float a = scale_rows<8, 0>(k, lane), b = scale_rows<8, 1>(v, lane), ia = 1.f / a, ib = 1.f / b;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { const float s = __shfl_sync(0xffffffffu, a, i * 4), q = __shfl_sync(0xffffffffu, b, i * 4), is = __shfl_sync(0xffffffffu, ia, i * 4), iq = __shfl_sync(0xffffffffu, ib, i * 4); if (r0 + i >= N) continue; const long sl = (long)slot[r0 + i]; if (sl < 0) continue; const long o = (sl / B * KV + j - H) * B + sl % B;
    reinterpret_cast<uint2*>(KO + o * D)[lane] = toh(k[i], is); reinterpret_cast<uint2*>(VO + o * D)[lane] = toh(v[i], iq); if (!lane) ST[o] = make_float4(s, q, 0.f, 0.f); }
}
}
extern "C" {
int hbp_reserve(int heads, int nb) { return hbd::scratch((size_t)heads, nb).C ? 0 : -4; }      // before any graph is recorded
'''
P=sub(P,'}\n}\nextern "C" {\n','}\n'+P8); P=sub(P,"int KV) { hbp::psp<<<","int KV) { if (N > 64) { hbp::psp8<<<dim3(H + KV, (N + 63) / 64), 256, 0, hbs::stream>>>(Y, gq, gk, co, si, Q, KO, VO, ST, pos, slot, N, H, KV, (H + 2 * KV) * 128); RET; } hbp::psp<<<")
o=H.replace("namespace hbp {","#define C0 0.12751743082459868f\nnamespace hbp {",1)+"constexpr int WPB = 8; typedef int64_t PT; typedef int64_t ST_;      // types of vLLM's positions and slot_mapping\n#ifndef LB\n#define LB 16\n#endif\nusing hb::NT; using hb::KR;\n"+"\n".join((nr,k1,k2,k3,k4,k5,a))+P
open(os.path.join(W,"hb_paged.cu"),"w").write(o); print(len(o))
