// HB-Attention on Apple GPUs: the same specification as hb_attention.cu, written for a GPU without tensor cores.
// One thread per query row; the order of the sums inside a 64-key tile is different from CUDA on purpose (it must not matter).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
constant float P1 = 0.693283007f, P2 = 0.242211055f, P3 = 0.0550082854f;
inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }
inline float4 fz(float4 x) { return select(x, float4(0.f), fabs(x) < 7.888609052210118e-31f); }
inline float fz(float x) { return fabs(x) < 7.888609052210118e-31f ? 0.f : x; }
inline float p2(float n) { return n < -64.f ? 0.f : as_type<float>((int(n) + 127) << 23); }
inline float rcp(float s) { float g = as_type<float>(0x7ef311c7 - as_type<int>(s)); g = fma(g, fma(-s, g, 1.f), g); return fma(g, fma(-s, g, 1.f), g); }
// sum of 64 values in the specification's order: position j = 8 c + 2 t + e; a tree over (c, e) for every t, then two exchanges
inline float sum64(thread const float* w) { float l[4];
  for (int t = 0; t < 4; ++t) { float v[16]; for (int q = 0; q < 16; ++q) v[q] = w[(q >> 1) * 8 + 2 * t + (q & 1)]; for (int n = 8; n; n >>= 1) for (int q = 0; q < n; ++q) v[q] = v[2 * q] + v[2 * q + 1]; l[t] = v[0]; }
  const float a = l[0] + l[1], b = l[2] + l[3]; return a + b; }
// scale of a row.  mode 0: 2-norm / 4088, at least 2^-100 (q, k).  mode 1: largest magnitude / 2047, at least 2^-40 (v)
inline float scale(device const ushort* X, int mode) {
  uint b = 0; for (int i = 0; i < 128; ++i) b = max(b, uint(X[i]) & 0x7fffu); if (mode) { const float g = bf(ushort(b)) / 2047.f; return max(g, 9.094947017729282e-13f); }
  const int e = clamp(int(b >> 7), 1, 253); const float dn = as_type<float>((254 - e) << 23), up = as_type<float>(e << 23); float a[32];
  for (int l = 0; l < 32; ++l) { float s[4]; for (int j = 0; j < 4; ++j) { const float x = bf(X[4 * l + j]) * dn; s[j] = x * x; } const float u = s[0] + s[1], v = s[2] + s[3]; a[l] = u + v; }
  for (int w = 16; w; w >>= 1) for (int l = 0; l < w; ++l) a[l] = a[l] + a[l + w];
  const float g = precise::sqrt(a[0]) / 4088.f, h = g * up; return max(h, 7.888609052210118e-31f);
}
struct Arg { int L, share, h; float c0; };
kernel void prep_ref(device const ushort* K [[buffer(0)]], device const ushort* V [[buffer(1)]], device float2* R [[buffer(4)]], constant Arg& A [[buffer(5)]], uint h [[thread_position_in_grid]]) { R[h] = 0.f; }
kernel void prep_kv(device const ushort* K [[buffer(0)]], device const ushort* V [[buffer(1)]], device half* KO [[buffer(2)]], device half* VO [[buffer(3)]], device float2* ST [[buffer(4)]], constant Arg& A [[buffer(5)]], device const float2* R [[buffer(6)]], uint r [[thread_position_in_grid]]) {
  float2 s(scale(K + r * 128, 0), scale(V + r * 128, 1)); ST[r] = s; const float a = 1.f / s.x, b = 1.f / s.y;
  for (int i = 0; i < 128; ++i) { const float x = bf(K[r * 128 + i]) * a, y = bf(V[r * 128 + i]) * b; KO[r * 128 + i] = half(rint(x)); VO[r * 128 + i] = half(rint(y)); }
}
kernel void attn(device const ushort* Q [[buffer(0)]], device const half4* K [[buffer(1)]], device const half4* V [[buffer(2)]], device const float2* ST [[buffer(3)]], device ushort* O [[buffer(4)]], constant Arg& A [[buffer(5)]], device const float2* R [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  device const ushort* qp = Q + (A.h * A.L + int(i)) * 128; const float qs = scale(qp, 0), qa = qs * A.c0, qi = 1.f / qs; float4 q4[32];
  for (int c = 0; c < 32; ++c) { const float4 z = float4(bf(qp[4*c]), bf(qp[4*c+1]), bf(qp[4*c+2]), bf(qp[4*c+3])) * qi; q4[c] = float4(half4(rint(z))); }
  const int kb = (A.h / A.share) * A.L; float4 acc[32]; for (int c = 0; c < 32; ++c) acc[c] = 0.f; float Z = 0.f, M = -1e9f;
  for (int t0 = 0; t0 <= int(i); t0 += 64) {
    const int n = min(int(i) + 1 - t0, 64); float x[64], w[64], u[64]; float m = -1e30f;
    for (int j = 0; j < n; ++j) { device const half4* k = K + (kb + t0 + j) * 32; float4 s = 0.f; for (int c = 0; c < 32; ++c) s = fma(q4[c], float4(k[c]), s); x[j] = (s.x + s.y) + (s.z + s.w); }
    const float aq = qa; for (int j = 0; j < n; ++j) { x[j] = x[j] * ST[kb + t0 + j].x; m = max(m, x[j]); }
    const float mq = m * aq; m = ceil(mq);
    for (int j = 0; j < 64; ++j) w[j] = u[j] = 0.f;
    for (int j = 0; j < n; ++j) { const float y = max(fma(x[j], aq, -m), -60.f), k = y + 12582912.f, g = k - 12582912.f, f = y - g;
      float p = fma(P3, f, P2); p = fma(p, f, P1); p = fma(p, f, 1.f); p = as_type<float>(as_type<int>(p) + (as_type<int>(k) << 23)); w[j] = p; u[j] = p * ST[kb + t0 + j].y; }
    const float dn = sum64(w), db = sum64(u), gg = rcp(db) * 4.85420227e-4f; float4 T[32]; for (int c = 0; c < 32; ++c) T[c] = 0.f;
    for (int j = n - 1; j >= 0; --j) { const float z = u[j] * gg; const float a = float(half(z)); device const half4* v = V + (kb + t0 + j) * 32; for (int c = 0; c < 32; ++c) T[c] = fma(float4(a), float4(v[c]), T[c]); }
    const float mn = max(M, m), dq = p2(m - mn), r = p2(M - mn), zz = dn * dq, kk = db * 2060.07080f, kap = kk * dq; Z = fma(Z, r, zz); M = mn;
    for (int c = 0; c < 32; ++c) { const float4 a = r == 1.f ? acc[c] : fz(acc[c] * r); acc[c] = fma(T[c], float4(kap), a); }
  }
  const float iz = 1.f / Z; device ushort* o = O + (A.h * A.L + int(i)) * 128;
  for (int c = 0; c < 128; ++c) { const uint a = as_type<uint>(fz(acc[c >> 2] * iz)[c & 3]); o[c] = ushort((a + 0x7fffu + ((a >> 16) & 1u)) >> 16); }
}
