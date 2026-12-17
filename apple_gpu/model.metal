// The rest of the v8 model for an Apple GPU: integer grid, linear layer, RMS norm, RoPE, SiLU.  Appended to hb_attention.metal.  The additions inside a group are ordered differently from CUDA on purpose.
inline ushort rb(float x) { const uint a = as_type<uint>(x); return ushort((a + 0x7fffu + ((a >> 16) & 1u)) >> 16); }
struct Par { int n, m, d, wb, kind, i0, j0, L; float G, U; };
// rows (x D) or (w / D) on one grid: scale from the largest group norm
kernel void grid(device const ushort* X [[buffer(0)]], device const ushort* A [[buffer(1)]], device half* O [[buffer(2)]], device float* S [[buffer(3)]], constant Par& P [[buffer(4)]], uint r [[thread_position_in_grid]]) {
  const int d = P.d, db = d / 128; device const ushort* x = X + long(r) * d; int e = 0; for (int i = 0; i < d; ++i) e = max(e, int(x[i] >> 7) & 255);
  e = clamp(e, 1, 253); const float dn = as_type<float>((254 - e) << 23), up = as_type<float>(e << 23); float mx = 0.f;
  for (int c = 0; c < db;) { float n = 0.f; for (const int end = min(c + P.wb, db); c < end; ++c) { float a[32];
      for (int l = 0; l < 32; ++l) { float s[4]; for (int j = 0; j < 4; ++j) { const int i = c * 128 + l * 4 + j; const float y = bf(x[i]), b = bf(A[i]), z = P.kind == 2 ? y / b : y * b, p = z * dn; s[j] = p * p; } const float u = s[0] + s[1], v = s[2] + s[3]; a[l] = u + v; }
      for (int w = 16; w; w >>= 1) for (int l = 0; l < w; ++l) a[l] = a[l] + a[l + w];
      n = n + a[0]; } mx = max(mx, n); }
  mx = precise::sqrt(mx); const float s = mx > 0.f ? P.G / mx : 0.f; device half* o = O + long(r) * d;
  for (int i = 0; i < d; ++i) { const float y = bf(x[i]), b = bf(A[i]), z = P.kind == 2 ? y / b : y * b, p = z * dn, t = p * s; o[i] = half(rint(t)); }
  const float g = mx / P.G; S[r] = g * up; }
// Y [n,m] = X [n,d] W [m,d]^T, 8 x 8 outputs per thread; a carry after every group of wb blocks
kernel void linear(device const half4* X [[buffer(0)]], device const float* SX [[buffer(1)]], device const half4* W [[buffer(2)]], device const float* SW [[buffer(3)]], device ushort* Y [[buffer(4)]], constant Par& P [[buffer(5)]], uint2 g [[thread_position_in_grid]]) {
  const int i0 = int(g.y) * 8, j0 = int(g.x) * 8, q = P.d / 4, gs = P.wb * 32; float S[8][8], h[8][8]; for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) S[i][j] = h[i][j] = 0.f; const float C0 = 12582912.f * P.U;
  for (int k0 = 0; k0 < q; k0 += gs) { const int e = min(k0 + gs, q);
    for (int k = k0; k < e; ++k) { float4 a[8], b[8]; for (int i = 0; i < 8; ++i) { a[i] = float4(X[long(i0 + i) * q + k]); b[i] = float4(W[long(j0 + i) * q + k]); }
      for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) { float s = S[i][j]; s = fma(a[i].w, b[j].w, s); s = fma(a[i].y, b[j].y, s); s = fma(a[i].z, b[j].z, s); S[i][j] = fma(a[i].x, b[j].x, s); } }
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) { const float t = S[i][j] + C0, c = t - C0; h[i][j] = h[i][j] + c; S[i][j] = S[i][j] - c; } }
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) { const float v = h[i][j] + S[i][j], u = SX[i0 + i] * SW[j0 + j], w = v * fz(u); Y[long(i0 + i) * P.m + P.j0 + j0 + j] = rb(fz(w)); } }
// RMS norm of rows of d values: chains of fma per (block mod 4, lane), trees over the lanes, then the four sums.  R: rsqrtf of NVIDIA GPUs on [1,4)
kernel void rms(device const ushort* X [[buffer(0)]], device const ushort* g [[buffer(1)]], device ushort* O [[buffer(2)]], device const float* R [[buffer(3)]], constant Par& P [[buffer(4)]], uint r [[thread_position_in_grid]]) {
  const int d = P.d, db = d / 128; device const ushort* x = X + long(r) * d; float q[4];
  for (int w = 0; w < 4; ++w) { float a[32]; for (int l = 0; l < 32; ++l) { float s = 0.f; for (int c = w; c < db; c += 4) for (int j = 0; j < 4; ++j) { const float y = bf(x[c * 128 + l * 4 + j]); s = fma(y, y, s); } a[l] = s; }
    for (int s = 16; s; s >>= 1) for (int l = 0; l < s; ++l) a[l] = a[l] + a[l + s];
    q[w] = a[0]; }
  const float a = q[0] + q[2], b = q[1] + q[3], c = a + b, f = c / float(d), t = f + 1e-6f; const int u = as_type<int>(t) - 0x3f800000, k = u >> 24; const float rs = as_type<float>(as_type<int>(R[u & 0xffffff]) - (k << 23));
  for (int i = 0; i < d; ++i) { const float y = rs * bf(x[i]); O[long(r) * d + i] = rb(bf(g[i]) * y); } }
// one head: rows of Y [L, m] from column j0, norm already applied; rotary embedding, every product and the sum rounded to BF16
kernel void rope(device const ushort* X [[buffer(0)]], device const ushort* C [[buffer(1)]], device const ushort* S [[buffer(2)]], device ushort* O [[buffer(3)]], constant Par& P [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const int i = int(g.x), p = int(g.y) % P.L; const long r = long(g.y) * 128; const ushort a = X[r + i], b = i < 64 ? ushort(X[r + i + 64] ^ 0x8000) : X[r + i - 64]; const float u = bf(rb(bf(a) * bf(C[p * 128 + i]))), v = bf(rb(bf(b) * bf(S[p * 128 + i]))); O[r + i] = rb(u + v); }
// [L, heads*128] <-> [heads, L, 128]
kernel void heads(device const ushort* X [[buffer(0)]], device ushort* O [[buffer(1)]], constant Par& P [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
  const long a = long(g.y) * P.m + long(g.z) * 128 + g.x, b = (long(g.z) * P.L + g.y) * 128 + g.x; if (P.kind == 0) O[b] = X[a]; else O[a] = X[b]; }
kernel void add(device ushort* X [[buffer(0)]], device const ushort* Y [[buffer(1)]], uint i [[thread_position_in_grid]]) { X[i] = rb(bf(X[i]) + bf(Y[i])); }
kernel void silu(device const ushort* G [[buffer(0)]], device const ushort* U [[buffer(1)]], device const ushort* T [[buffer(2)]], device ushort* O [[buffer(3)]], uint i [[thread_position_in_grid]]) { O[i] = rb(bf(T[G[i]]) * bf(U[i])); }
