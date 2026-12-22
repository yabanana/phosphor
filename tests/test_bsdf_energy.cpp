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
#define PHOSPHOR_DI_LOBE
#define DI_FN(name) name##_lobe
static constexpr uint kMaterialFeatures = ~0u;
#include "materials/di_lobe.h"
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
Sides resolve(float t, float w, float ior = 1.5f) {
    const BsdfDielectricSpec spec = bsdfSpecularParams(ior, 1.0f, kWhite);
    const BsdfThin thin{w, kWhite};
    return integrate([&](float3 L) {
        if (t > 0 && L.z < 0) return bsdfThinGlassTransmitted(spec, t, 0, kWhite, kN, kV, L, bsdfAlpha(kRoughness));
        if (w > 0 && ior != 1.5f)
            return thinLayerLight(kN, kV, L, kWhite, 0, kRoughness, spec, thin, false, BsdfAniso{}, bsdfIridNone(), false, SheenParams{}, nullptr);
        if (w > 0) return evaluateLightThin(kN, kV, L, kWhite, kWhite, 0, kRoughness, spec, thin);
        return evaluateLightSpec(kN, kV, L, kWhite, kWhite, 0, kRoughness, spec, bsdfIridNone(), 1 - t);
    });
}

// The same light and material through ReSTIR DI.
Sides di(float t, float w, float ior = 1.5f) {
    GPUDISurface surface{};
    surface.valid = 1;
    surface.shadingNormal[2] = 1;
    surface.viewDirection[0] = kV.x;
    surface.viewDirection[2] = kV.z;
    surface.roughness = kRoughness;
    surface.albedo[0] = surface.albedo[1] = surface.albedo[2] = 1;
    DILobe lobe{};
    lobe.extended = true;
    lobe.ior = ior;
    lobe.specularFactor = 1;
    lobe.specularColor = kWhite;
    lobe.thin = w > 0;
    lobe.thinParams = {w, kWhite};
    lobe.trans = lobe.transThin = t > 0;
    lobe.transFactor = t;
    DISample light{};
    light.radiance = kWhite;
    light.geometry = 1;
    light.delta = light.valid = true;
    return integrate([&](float3 L) {
        light.wi = L;
        return diBRDFLobe_lobe(surface, light, 1.0f, lobe);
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

TEST_CASE("RF 06 di equals resolve: ReSTIR DI and the resolve on the same light and material") {
    // D: DI also scales the thin material's front diffuse by 1 - t; pinned until ticket 28.
    for (float t : {0.0f, 0.5f, 1.0f})
        for (float w : {0.0f, 0.5f, 1.0f}) {
            CAPTURE(t);
            CAPTURE(w);
            const Sides a = di(t, w), b = resolve(t, w);
            const double front = t > 0 && w == 0.5f ? (t == 1 ? 0.0398 : 0.2794) : b.front; // D
            CHECK(std::abs(a.front - front) <= 0.001);
            CHECK(std::abs(a.back - b.back) <= 0.001);
        }
    // D: DI transmits without the dielectric of an extended material, reflecting plus transmitting more than 1 (ticket 28).
    const Sides a = di(0, 1, 2.4f), b = resolve(0, 1, 2.4f);
    CHECK(std::abs(a.front - b.front) <= 0.001);
    CHECK(std::abs(a.back - 0.8516) <= 0.001);
    CHECK(std::abs(b.back - 0.7367) <= 0.001);
}
