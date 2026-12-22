// L13-half-emission.cpp -- lobeHalfBits / emission pack against independent references, exhaustive.  No GPU.
#include "renderer/lobe_guide_pack.h"
#include "renderer/emission_pack.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
using namespace phosphor;
int main() {
    long n = 0, nanBits = 0, subToZero = 0, negSub = 0, diff = 0, ftz = 0; // every binary32
    for (uint64_t i = 0; i < (uint64_t(1) << 32); ++i) { const float f = std::bit_cast<float>(uint32_t(i)); const uint32_t h = lobeHalfBits(f); const _Float16 r = (_Float16)f; const uint16_t w = std::bit_cast<uint16_t>(r); ++n;
        if (h == w) continue; if (std::isnan(f) && h == 0) { ++nanBits; continue; } if (std::fabs(f) < 0x1p-14f && h == 0) { ++subToZero; continue; } ++diff; if (diff < 4) std::printf("  diff %a -> %x vs %x\n", f, h, w); }
    std::printf("lobeHalfBits: %ld binary32 inputs; differs from IEEE round-to-nearest-even only as documented: NaN->+0 %ld, |x|<2^-14 -> +0 %ld; undocumented differences %ld\n", n, nanBits, subToZero, diff);
    long bad = 0; for (uint32_t b = 0; b < 65536; ++b) { const uint32_t e = (b >> 10) & 31, m = b & 1023; const float v = lobeHalfValue(b); if (e == 31 && m) continue; if (e == 0 && m) { bad += v != float(std::bit_cast<_Float16>(uint16_t(b))); continue; } if (v != float(std::bit_cast<_Float16>(uint16_t(b)))) ++bad; if (b == 0x8000) { bad += lobeHalfBits(v) != 0; continue; } bad += lobeHalfBits(v) != b; }
    std::printf("lobeHalfValue: 65536 words, value or round-trip failures %ld\n", bad);
    // Emission: one channel, every non-negative finite binary32 (the scale depends only on the maximum channel).
    double worst = 0; float worstAt = 0; long over = 0, total = 0, zeroed = 0; double worstOver = 0; for (uint32_t i = 1; i < 0x7f800000u; ++i) { const float f = std::bit_cast<float>(i); const float u = unpackEmissionChannel(packEmission(f, 0, 0), 0); ++total; if (f > EmissionPackMax) continue; if (u == 0) { ++zeroed; continue; } const double rel = std::fabs(double(u) - f) / f; if (f >= 0x1p-12f && rel > worst) { worst = rel; worstAt = f; } if (u > f) { ++over; worstOver = std::max(worstOver, (double(u) - f) / f); } }
    std::printf("emission, single channel: %ld inputs, zero result %ld, decoded value ABOVE the input %ld (max relative excess %.6f), worst relative error for x >= 2^-12: %.6f at %g\n", total, zeroed, over, worstOver, worst, worstAt);
    // Three channels: small channels beside a large one.
    std::mt19937 rng(7); long sub = 0; double ratio = 0; for (int i = 0; i < 2000000; ++i) { auto r = [&] { return std::ldexp(float(rng() >> 8) / 16777216.0f, int(rng() % 24) - 8); }; const float c[3] = {r(), r(), r()}; const uint32_t p = packEmission(c[0], c[1], c[2]); const float m = std::max({c[0], c[1], c[2]}); for (int k = 0; k < 3; ++k) { const double u = unpackEmissionChannel(p, k); if (u > c[k]) { ++sub; ratio = std::max(ratio, (u - c[k]) / m); } } }
    std::printf("emission, three channels: %ld decoded channels above the input of 6000000, max excess relative to the largest channel %.6f\n", sub, ratio);
}
// RESULT (phase/f17 81d38a9ce6b9)
// lobeHalfBits: 4294967296 binary32 inputs; differs from IEEE round-to-nearest-even only as documented: NaN->+0 16777214, |x|<2^-14 -> +0 1040187391; undocumented differences 0
// lobeHalfValue: 65536 words, value or round-trip failures 0
// emission, single channel: 2139095039 inputs, zero result 880803838, decoded value ABOVE the input 176144385 (max relative excess 1.000000), worst relative error for x >= 2^-12: 0.001949 at 0.000244617
// emission, three channels: 2218976 decoded channels above the input of 6000000, max excess relative to the largest channel 0.001954
