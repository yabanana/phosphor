#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

#include <metal_stdlib>

#include "materials/bsdf.h"
#include "renderer/ms_table.h"

using namespace metal;
using namespace phosphor;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function" // the headers define more functions than the tests call
#include "materials/light_lobes.h"
#pragma clang diagnostic pop

namespace {

// Roughness 0.5, N.V 0.7, white base and transmission colour, metallic 0, ior 1.5 unless a case says otherwise.
const float3 kN(0, 0, 1);
const float3 kV(std::sqrt(0.51f), 0, 0.7f);
const float3 kWhite(1.0f);
constexpr float kRoughness = 0.5f;

struct Sides {
    double front, back;
    double total() const { return front + back; }
};

// Midpoint integral of f(L) over each hemisphere of L.
template <class F> Sides integrate(F f) {
    constexpr int kSteps = 300;
    const auto hemisphere = [&](double lo) {
        double sum = 0;
        for (int i = 0; i < kSteps; ++i)
            for (int j = 0; j < kSteps; ++j) {
                const double mu = lo + (i + 0.5) / kSteps, phi = 2 * M_PI * (j + 0.5) / kSteps;
                const double s = std::sqrt(1 - mu * mu);
                sum += f(float3(float(s * std::cos(phi)), float(s * std::sin(phi)), float(mu))).x;
            }
        return sum * 2 * M_PI / (kSteps * kSteps);
    };
    return {hemisphere(0), hemisphere(-1)};
}

// The function shadeSurface picks for one delta light on a thin-walled material: t = transmission, w = thin subsurface weight.
Sides resolve(float t, float w) {
    const BsdfDielectricSpec spec = bsdfSpecularParams(1.5f, 1.0f, kWhite);
    const BsdfThin thin{w, kWhite};
    return integrate([&](float3 L) {
        if (t > 0 && L.z < 0) return bsdfThinGlassTransmitted(spec, t, 0, kWhite, kN, kV, L, bsdfAlpha(kRoughness));
        if (w > 0) return evaluateLightThin(kN, kV, L, kWhite, kWhite, 0, kRoughness, spec, thin);
        return evaluateLightSpec(kN, kV, L, kWhite, kWhite, 0, kRoughness, spec, bsdfIridNone(), 1 - t);
    });
}

} // namespace

TEST_CASE("RF 06 energy table: reflected plus transmitted energy of the resolve lobes") {
    // Rows marked D are present defects, pinned as they are until ticket 28.
    const struct {
        float t, w;
        double total;
    } rows[] = {
        {0, 0, 0.9981},   {0, 0.5f, 0.9447},    {0, 1, 0.8914},
        {0.5f, 0, 0.9414}, {0.5f, 0.5f, 0.9414}, // D
        {0.5f, 1, 0.4623},                       // D
        {1, 0, 0.8848},   {1, 0.5f, 1.3640},     // D
        {1, 1, 0.8848},
    };
    for (const auto& row : rows) {
        CAPTURE(row.t);
        CAPTURE(row.w);
        CHECK(std::abs(resolve(row.t, row.w).total() - row.total) <= 0.001);
    }
}
