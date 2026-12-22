#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <random>
#include <thread>

#include <metal_stdlib>

#include "materials/bsdf.h"
#include "renderer/material_extension_pack.h"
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
#include "texture_transform_core.h"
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

// A thin-walled material: transmission t, thin subsurface weight w, the dielectric of ior / specular, a film, a sheen, a coat.
struct Material {
    float t = 0, w = 0, ior = 1.5f, specular = 1.0f, film = 0.0f, sheen = 0.0f, coat = 0.0f;
};
constexpr float kCoatRoughness = 0.3f;
const float3 kNc(0.28f, 0.0f, 0.96f); // the coat normal differs from the base normal

BsdfDielectricSpec specOf(const Material& m) { return bsdfSpecularParams(m.ior, m.specular, kWhite); }
BsdfIrid iridOf(const Material& m) {
    BsdfIrid irid = bsdfIridNone();
    irid.thickness = m.film;
    irid.strength = m.film > 0 ? 1.0f : 0.0f;
    return irid;
}
constexpr float kSheenRoughness = 0.5f;

// One light through the resolve: thinSurfaceLight, and for an opaque front (w 0) the material under the sheen and the coat.
float3 resolveAt(const Material& m, float3 L, float sunRadius = 0.0f) {
    ThinSurface s{};
    s.albedo = kWhite;
    s.roughness = kRoughness;
    s.spec = specOf(m);
    s.specExt = m.ior != 1.5f || m.specular != 1.0f;
    s.thinOn = m.w > 0;
    s.thin = {m.w, kWhite};
    s.thinWalledGlass = m.t > 0;
    s.transmission = m.t;
    s.irid = iridOf(m);
    s.sheenOn = m.sheen > 0;
    s.sheen = {float3(m.sheen), kSheenRoughness};
    s.coatOn = m.coat > 0;
    s.coat = {m.coat, kCoatRoughness, kNc};
    if (s.thinOn || (s.thinWalledGlass && L.z < 0)) return thinSurfaceLight(s, kN, kV, L, sunRadius, SheenTable);
    float3 front = evaluateLightSpec(kN, kV, L, kWhite, kWhite, 0, kRoughness, s.spec, s.irid, 1 - m.t);
    if (s.sheenOn) front = sheenLayerLight(front, kN, kV, L, s.sheen, SheenTable);
    return front * coatAttenuation(s.coat, kV) + coatLobeLight(kV, L, s.coat);
}

// The same light and material through ReSTIR DI.
float3 diAt(const Material& m, float3 L) {
    GPUDISurface surface{};
    surface.valid = 1;
    surface.shadingNormal[2] = 1;
    surface.viewDirection[0] = kV.x;
    surface.viewDirection[2] = kV.z;
    surface.roughness = kRoughness;
    surface.albedo[0] = surface.albedo[1] = surface.albedo[2] = 1;
    DILobe lobe{};
    lobe.extended = true;
    lobe.ior = m.ior;
    lobe.specularFactor = m.specular;
    lobe.specularColor = kWhite;
    lobe.thin = m.w > 0;
    lobe.thinParams = {m.w, kWhite};
    lobe.trans = lobe.transThin = m.t > 0;
    lobe.transFactor = m.t;
    lobe.irid = m.film > 0;
    lobe.iridParams = iridOf(m);
    lobe.sheen = m.sheen > 0;
    lobe.sheenColor = float3(m.sheen);
    lobe.sheenRoughness = kSheenRoughness;
    lobe.coat = m.coat > 0;
    lobe.coatFactor = m.coat;
    lobe.coatRoughness = kCoatRoughness;
    lobe.coatNormal = kNc;
    DISample light{};
    light.wi = L;
    light.radiance = kWhite;
    light.geometry = 1;
    light.delta = light.valid = true;
    return diBRDFLobe_lobe(surface, light, 1.0f, lobe);
}

} // namespace

TEST_CASE("RF 06 energy table: reflected plus transmitted energy of the resolve lobes") {
    const struct {
        float t, w;
        double total;
        float sheen = 0;
    } rows[] = {
        {0, 0, 0.9981},   {0, 0.5f, 0.9447},    {0, 1, 0.8914},
        {0.5f, 0, 0.9414}, {0.5f, 0.5f, 0.9148}, {0.5f, 1, 0.8881},
        {1, 0, 0.8848},    {1, 0.5f, 0.8848},    {1, 1, 0.8848},
        {1, 0, 0.3539, 1},
    };
    for (const auto& row : rows) {
        CAPTURE(row.t);
        CAPTURE(row.w);
        CAPTURE(row.sheen);
        const Material m{row.t, row.w, 1.5f, 1.0f, 0.0f, row.sheen};
        CHECK(std::abs(integrate([&](float3 L) { return resolveAt(m, L); }).total() - row.total) <= 0.001);
    }
}

TEST_CASE("RF 28 layers above transmission: coated or sheened clear glass in a uniform environment returns at most 1") {
    for (int i = 0; i < 100; ++i) {
        const float nv = (i + 0.5f) / 100.0f;
        CAPTURE(nv);
        const float3 v(std::sqrt(1 - nv * nv), 0, nv);
        const float E = bsdfEnvSpecular(float3(0.04f), 0.0f, nv, DfgTable).x;
        const auto transmitted = [&](float coatFactor, float sheenScale) {
            return bsdfTransmissionEnvWeight(1, 0, 1 - E, kWhite, kWhite, bsdfAboveBase(coatFactor, kN, v, sheenScale)).x;
        };
        const float coat = bsdfCoatFresnel(nv);
        CHECK((1 - coat) * E + coat * bsdfCoatEnvAlbedo(0.0f, nv, DfgTable) + transmitted(1, 1) <= 1.001f);
        const float sheen = bsdfSheenE(kSheenRoughness, nv, SheenTable);
        const float sheenScale = bsdfSheenScaleView(kWhite, kSheenRoughness, nv, SheenTable);
        CHECK(sheenScale * E + sheen + transmitted(0, sheenScale) <= 1.001f);
    }
}

TEST_CASE("RF 06 di equals resolve: ReSTIR DI and the resolve on the same light and material") {
    const Material lobes[] = {{}, {0, 0, 2.4f}, {0, 0, 1.5f, 0.0f}, {0, 0, 1.5f, 1.0f, 400.0f}, {0, 0, 1.5f, 1.0f, 0.0f, 1.0f},
                              {0, 0, 1.5f, 1.0f, 0.0f, 0.0f, 0.8f}, {0, 0, 1.5f, 1.0f, 0.0f, 1.0f, 0.8f}};
    for (Material m : lobes)
        for (float t : {0.0f, 0.5f, 1.0f})
            for (float w : {0.0f, 0.5f, 1.0f}) {
                m.t = t;
                m.w = w;
                CAPTURE(m.ior);
                CAPTURE(m.specular);
                CAPTURE(m.film);
                CAPTURE(m.sheen);
                CAPTURE(m.coat);
                CAPTURE(t);
                CAPTURE(w);
                float worst = 0;
                for (int i = 0; i < 40; ++i)
                    for (int j = 0; j < 40; ++j) {
                        const float mu = -1.0f + (i + 0.5f) / 20.0f, phi = float(2 * M_PI) * (j + 0.5f) / 40.0f;
                        const float s = std::sqrt(1 - mu * mu);
                        const float3 L(s * std::cos(phi), s * std::sin(phi), mu);
                        const float3 d = diAt(m, L) - resolveAt(m, L);
                        worst = std::max({worst, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
                    }
                CHECK(worst <= 1e-5f);
            }
}

TEST_CASE("RF 28 sun disk: at a vanishing radius a thin material gets the delta light") {
    for (float sheen : {0.0f, 1.0f}) {
        const Material m{0.5f, 1.0f, 1.5f, 1.0f, 0.0f, sheen, 0.8f};
        CAPTURE(sheen);
        for (float z : {0.8f, 0.3f, -0.3f, -0.8f}) {
            CAPTURE(z);
            const float3 L(0.0f, std::sqrt(1 - z * z), z);
            const float3 d = resolveAt(m, L, 1e-4f) - resolveAt(m, L);
            CHECK(std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)}) <= 1e-5f);
        }
    }
}

TEST_CASE("RF 28a rotation: a vector read through a transformed slot agrees with the slot's tangent frame") {
    std::mt19937 rng(28);
    std::uniform_real_distribution<float> angle(-3.14159f, 3.14159f), scale(0.25f, 4.0f), component(-1.0f, 1.0f);
    for (int i = 0; i < 1000; ++i) {
        UvTransform transform;
        transform.rotation = i == 0 ? float(M_PI / 6) : angle(rng);
        transform.scale = {(rng() & 1u) ? scale(rng) : -scale(rng), (rng() & 1u) ? scale(rng) : -scale(rng)};
        GPUTextureTransformRecord record{};
        record.t[0] = makeGpuTextureTransform(transform);
        const TexXf x{&record, 1u};
        const float3 v(component(rng), component(rng), component(rng));
        float3 T(1, 0, 0), B(0, 1, 0);
        texXfFrameOn(x, 0, T, B);
        const float3 expected = T * v.x + B * v.y + float3(0, 0, v.z);
        CAPTURE(transform.rotation);
        CHECK(length(texXfRotateOn(x, 0, v) - expected) <= 1e-5f);
    }
}
