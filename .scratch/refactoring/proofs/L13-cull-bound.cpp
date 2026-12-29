// cullScaleBound (src/renderer/cull_math.h:103-115), the real function, against the largest singular value in double (Jacobi on the Gram matrix).
// clang++ -std=c++20 -O2 -Isrc L13-cull-bound.cpp ; CPU only.  Exact argument: lambda_max(G) <= max row sum of |G| (Gershgorin, G = M^T M).
#include "renderer/gpu_types.h"
#include "renderer/cull_math.h"
#include <cstdio>
#include <random>
using namespace phosphor;
static double sigma(const float* m) { double a[3][3]; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { a[i][j] = 0; for (int k = 0; k < 3; ++k) a[i][j] += double(m[i * 4 + k]) * m[j * 4 + k]; }
    for (int s = 0; s < 30; ++s) for (int p = 0; p < 2; ++p) for (int q = p + 1; q < 3; ++q) { if (a[p][q] == 0) continue; const double th = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1), sn = t * c;
        for (int k = 0; k < 3; ++k) { const double x = a[k][p], y = a[k][q]; a[k][p] = c * x - sn * y; a[k][q] = sn * x + c * y; } for (int k = 0; k < 3; ++k) { const double x = a[p][k], y = a[q][k]; a[p][k] = c * x - sn * y; a[q][k] = sn * x + c * y; } }
    return std::sqrt(std::max({a[0][0], a[1][1], a[2][2], 0.0})); }
int main() { std::mt19937 r(3); auto u = [&] { return float(int(r() >> 8) - 8388608) / 8388608.0f; }; long bad = 0, ctl = 0, n = 4000000; double tight = 1e9, loose = 0;
    for (long i = 0; i < n; ++i) { float m[16] = {}; const int kind = i % 4; const float s = std::ldexp(1.0f, int(r() % 80) - 40); for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k) m[c * 4 + k] = kind == 0 ? u() * s : kind == 1 ? (c == k ? s : 0) : kind == 2 ? (u() * 1e-3f + (k == 0)) * s : (c == k ? u() * s : u() * s * 1e-6f);
        const double e = sigma(m), b = cullScaleBound(m); if (e == 0) continue; tight = std::min(tight, b / e); loose = std::max(loose, b / e); bad += b < e; ctl += b / (1.0 + 1.0 / 65536) / (1 + 1.2e-7) < e; }
    std::printf("matrices %ld, scale 2^-40..2^39: bound < sigma_max %ld, min ratio %.9f, max ratio %.4f; CONTROL without the 2^-16 inflation (and one ulp): %ld below\n", n, bad, tight, loose, ctl);
    for (int e = -80; e <= 64; ++e) { float m[16] = {}; m[0] = m[5] = m[10] = std::ldexp(1.0f, e); const double b = cullScaleBound(m), x = std::ldexp(1.0, e); if (!(b >= x && b < 2 * x)) std::printf("uniform scale 2^%d: bound %g\n", e, b); } }
// RESULT (phase/f17 81d38a9ce6b9)
// 4000000 matrices, scale 2^-40..2^39: 0 below sigma_max; without the 2^-16 inflation 1019028 below. Uniform scale <= 2^-75 gives 0, 2^64 gives inf.
