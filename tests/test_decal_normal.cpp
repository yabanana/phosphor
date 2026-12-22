// F16 ticket 40 (engine side): decal normals as volume gradients and decal emission.  Portable doctests (no GPU): the gradient maths of
// decal_math.h, the normal and emission channels of the one row loop of decal_apply.h, the rigs of the decal bench, the launcher forms the runner
// will use, and the source scans of the decal module.  Every literal is typed from the ticket or the brief (.scratch/f16/briefs/40.md), never
// produced by the code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "null_texture_manager.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "testbench/scenario_catalogue.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

bool near(float a, float b, float tolerance) { return std::abs(a - b) <= tolerance; }

bool nearVec(DecalVec3 v, float x, float y, float z, float tolerance) { return near(v.x, x, tolerance) && near(v.y, y, tolerance) && near(v.z, z, tolerance); }

bool sameBits(float a, float b) { return std::bit_cast<u32>(a) == std::bit_cast<u32>(b); }

bool sameVecBits(DecalVec3 a, DecalVec3 b) { return sameBits(a.x, b.x) && sameBits(a.y, b.y) && sameBits(a.z, b.z); }

glm::dvec3 dv(DecalVec3 v) { return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)}; }

DecalVec3 fv(glm::dvec3 v) { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)}; }

// The decal row of the typed fixtures: the rows of worldToDecal are axis_r / size_r (translation 0), colour (1, 1, 1, 1), opacity 1, normalScale 1,
// no texture, no slot.
GPUDecal rowFrom(DecalVec3 x, DecalVec3 y, DecalVec3 z, float sx, float sy, float sz, u32 flags) {
    GPUDecal d{};
    const std::array<DecalVec3, 3> axes = {x, y, z};
    const std::array<float, 3> sizes = {sx, sy, sz};
    for (size_t r = 0; r < 3u; ++r) {
        const size_t at = 4u * r;
        d.worldToDecal[at] = axes[r].x / sizes[r];
        d.worldToDecal[at + 1u] = axes[r].y / sizes[r];
        d.worldToDecal[at + 2u] = axes[r].z / sizes[r];
        d.worldToDecal[at + 3u] = 0.0f;
    }
    for (float& c : d.baseColor) c = 1.0f;
    d.opacity = 1.0f;
    d.normalScale = 1.0f;
    d.baseColorTex = INVALID_TEXTURE_INDEX;
    d.normalTex = INVALID_TEXTURE_INDEX;
    d.ormTex = INVALID_TEXTURE_INDEX;
    d.emissiveTex = INVALID_TEXTURE_INDEX;
    d.instanceSlot = 0xFFFFFFFFu;
    d.flags = flags;
    return d;
}

// The plane decal of decal-normal-plane: R_y(30) R_x(-90) applied to the unit axes, size (4, 2, 0.6).
GPUDecal planeRow(u32 flags) {
    return rowFrom({0.8660254f, 0.0f, -0.5f}, {-0.5f, 0.0f, -0.8660254f}, {0.0f, 1.0f, 0.0f}, 4.0f, 2.0f, 0.6f, flags);
}

// The decal of decal-normal-sphere: identity axes, size 2.2.
GPUDecal identityRow(u32 flags) { return rowFrom({1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 2.2f, 2.2f, 2.2f, flags); }

// TN: every texel (164, 151, 247, 255), linear: the decoded tangent-space normal is t * 2 - 1.
DecalTexel tnTexel() { return {164.0f / 255.0f, 151.0f / 255.0f, 247.0f / 255.0f, 1.0f}; }

DecalVec3 decode(DecalTexel t) { return {t.r * 2.0f - 1.0f, t.g * 2.0f - 1.0f, t.b * 2.0f - 1.0f}; }

glm::dvec3 randomUnit(std::mt19937& rng) {
    std::normal_distribution<double> gauss(0.0, 1.0);
    glm::dvec3 v{0.0};
    while (glm::length(v) < 1.0e-3) v = {gauss(rng), gauss(rng), gauss(rng)};
    return glm::normalize(v);
}

// A unit vector orthogonal to the unit `n` (any rotation in its tangent plane).
glm::dvec3 randomTangent(std::mt19937& rng, glm::dvec3 n) {
    glm::dvec3 t{0.0};
    while (glm::length(t) < 1.0e-3) {
        const glm::dvec3 v = randomUnit(rng);
        t = v - n * (glm::dot(n, v) / glm::dot(n, n)); // n is a float-rounded unit vector: |n|^2 is 1 only to ~1e-7
    }
    return glm::normalize(t);
}

glm::dvec3 widen(glm::dvec3 v) { return dv(fv(v)); }

// --- the recording fetch of T5 --------------------------------------------------------------------------------------------------------

struct RecordedCall {
    u32     index;
    DecalUv uv, dx, dy;
};

// 7 = base (0.75, 0.25, 1, baseAlpha), 9 = ORM (0.5, 0.625, 1, 1), 11 = normal TN, 13 = emissive (0.5, 0.25, 1, 1).
struct RecordingFetch {
    std::vector<RecordedCall>* calls;
    float                      baseAlpha;
    DecalTexel sample(u32 index, DecalUv uv, DecalUv dx, DecalUv dy) const {
        calls->push_back({index, uv, dx, dy});
        if (index == 7u) return {0.75f, 0.25f, 1.0f, baseAlpha};
        if (index == 11u) return tnTexel();
        if (index == 13u) return {0.5f, 0.25f, 1.0f, 1.0f};
        return {0.5f, 0.625f, 1.0f, 1.0f};
    }
};

struct CountingFetch {
    std::size_t* calls;
    DecalTexel sample(u32, DecalUv, DecalUv, DecalUv) const {
        ++*calls;
        return {0.25f, 0.5f, 0.75f, 0.5f};
    }
};

DecalSurface typedSurface() {
    DecalSurface s{};
    s.r = 0.5f;
    s.g = 0.5f;
    s.b = 0.5f;
    s.roughness = 0.75f;
    s.metallic = 0.0f;
    s.occlusion = 1.0f;
    return s;
}

bool sameSurfaceBits(const DecalSurface& a, const DecalSurface& b) {
    return sameBits(a.r, b.r) && sameBits(a.g, b.g) && sameBits(a.b, b.b) && sameBits(a.roughness, b.roughness) && sameBits(a.metallic, b.metallic) &&
           sameBits(a.occlusion, b.occlusion);
}

// The box of 39's T6: size (2, 2, 2) at the origin without rotation; the row carries the typed constants of T5.
GPUDecal boxRow(u32 flags) {
    GPUDecal d{};
    d.worldToDecal[0] = 0.5f;
    d.worldToDecal[5] = 0.5f;
    d.worldToDecal[10] = 0.5f;
    for (float& c : d.baseColor) c = 1.0f;
    d.opacity = 1.0f;
    d.roughness = 1.0f;
    d.metallic = 1.0f;
    d.occlusion = 1.0f;
    d.normalScale = 1.0f;
    d.emissive[0] = 2.0f;
    d.emissive[1] = 1.0f;
    d.emissive[2] = 0.5f;
    d.flags = flags;
    d.baseColorTex = INVALID_TEXTURE_INDEX;
    d.normalTex = INVALID_TEXTURE_INDEX;
    d.ormTex = INVALID_TEXTURE_INDEX;
    d.emissiveTex = INVALID_TEXTURE_INDEX;
    d.instanceSlot = 0xFFFFFFFFu;
    return d;
}

GPUDecal randomRow(std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.0f, 1.0f), scale(0.2f, 1.5f), shift(-0.5f, 0.5f);
    std::uniform_int_distribution<u32> flags(0, 63);
    GPUDecal d{};
    d.worldToDecal[0] = scale(rng) * (unit(rng) < 0.5f ? -1.0f : 1.0f);
    d.worldToDecal[3] = shift(rng);
    d.worldToDecal[5] = scale(rng);
    d.worldToDecal[7] = shift(rng);
    d.worldToDecal[10] = scale(rng);
    d.worldToDecal[11] = shift(rng);
    for (float& c : d.baseColor) c = unit(rng);
    d.opacity = unit(rng);
    d.roughness = unit(rng);
    d.metallic = unit(rng);
    d.occlusion = unit(rng);
    // W9-W11 residue (review of ticket 40, T5 vii): the rows left normalScale and the emissive factor 0, so a row with the normal
    // channel could never produce a gradient whatever its texel was and "gradient 0" could not fail.  A nonzero scale makes the
    // gradient of a wrong default texel (white instead of the flat normal) non-zero.
    d.normalScale = 0.5f + 1.5f * unit(rng);
    for (float& e : d.emissive) e = 2.0f * unit(rng);
    d.flags = flags(rng);
    d.baseColorTex = INVALID_TEXTURE_INDEX;
    d.normalTex = INVALID_TEXTURE_INDEX;
    d.ormTex = INVALID_TEXTURE_INDEX;
    d.emissiveTex = INVALID_TEXTURE_INDEX;
    return d;
}

} // namespace

// ---- T1 (red): the volume gradient ------------------------------------------------------------------------------------------------------

TEST_CASE("F16 40 T1: decalAxis, decalNormalGradient and decalProjectGradient") {
    const GPUDecal plane = planeRow(DECAL_CHANNEL_NORMAL);
    CHECK(nearVec(decalAxis(plane, 0u), 0.8660254f, 0.0f, -0.5f, 1.0e-6f));
    CHECK(nearVec(decalAxis(plane, 1u), -0.5f, 0.0f, -0.8660254f, 1.0e-6f));
    CHECK(nearVec(decalAxis(plane, 2u), 0.0f, 1.0f, 0.0f, 1.0e-6f));
    const GPUDecal empty{};
    for (u32 r = 0; r < 3u; ++r) {
        const DecalVec3 a = decalAxis(empty, r);
        CHECK(a.x == 0.0f);
        CHECK(a.y == 0.0f);
        CHECK(a.z == 0.0f);
    }

    // The flat texel (0, 0, 1): exactly (0, 0, 0) on 100 random rows.
    std::mt19937 rng = seededRng(40);
    std::uniform_real_distribution<float> axisValue(-1.0f, 1.0f), size(0.5f, 3.0f);
    u32 nonZero = 0;
    for (u32 i = 0; i < 100u; ++i) {
        const GPUDecal row = rowFrom({axisValue(rng), axisValue(rng), axisValue(rng)}, {axisValue(rng), axisValue(rng), axisValue(rng)},
                                     {axisValue(rng), axisValue(rng), axisValue(rng)}, size(rng), size(rng), size(rng), DECAL_CHANNEL_NORMAL);
        const DecalVec3 g = decalNormalGradient({0.0f, 0.0f, 1.0f}, row);
        if (g.x != 0.0f || g.y != 0.0f || g.z != 0.0f) ++nonZero;
    }
    CHECK(nonZero == 0u);

    // TN on the plane row and on the identity row.
    const DecalVec3 tn = decode(tnTexel());
    CHECK(nearVec(decalNormalGradient(tn, plane), 0.3628446f, 0.0f, 0.0175866f, 1.0e-6f));
    const GPUDecal identity = identityRow(DECAL_CHANNEL_NORMAL);
    CHECK(nearVec(decalNormalGradient(tn, identity), 0.3054394f, -0.1966528f, 0.0f, 1.0e-6f));
    GPUDecal doubled = plane;
    doubled.normalScale = 2.0f;
    CHECK(nearVec(decalNormalGradient(tn, doubled), 0.7256892f, 0.0f, 0.0351732f, 1.0e-6f));
    // tn.z = 1e-4 keeps the bound (the rule of layer_blend.h:151).
    CHECK(nearVec(decalNormalGradient({0.5f, 0.0f, 1.0e-4f}, identity), 500.0f, 0.0f, 0.0f, 1.0e-3f));

    // The axes property: 1000 random cases, the receiver's own tangent frame.
    std::uniform_real_distribution<float> xy(-0.49f, 0.49f), z(0.3f, 1.0f), normalScale(0.5f, 2.0f);
    std::uniform_int_distribution<int> coin(0, 1);
    double worstAxes = 0.0;
    for (u32 i = 0; i < 1000u; ++i) {
        const glm::dvec3 n = widen(randomUnit(rng));
        const glm::dvec3 t = widen(randomTangent(rng, n));
        const double handedness = coin(rng) == 1 ? 1.0 : -1.0;
        const glm::dvec3 b = widen(glm::cross(n, t) * handedness);
        const DecalVec3 xAxis = fv(t), yAxis = fv(-b);
        const DecalVec3 zAxis = fv(glm::cross(dv(xAxis), dv(yAxis)));
        GPUDecal row = rowFrom(xAxis, yAxis, zAxis, size(rng), size(rng), size(rng), DECAL_CHANNEL_NORMAL);
        const float s = normalScale(rng);
        row.normalScale = s;
        const DecalVec3 texel{xy(rng), xy(rng), z(rng)};
        const DecalVec3 nf = fv(n);
        const DecalVec3 got = decalBendNormal(nf, nf, decalNormalGradient(texel, row));
        const glm::dvec3 ref = glm::normalize(dv(xAxis) * (static_cast<double>(s) * static_cast<double>(texel.x)) -
                                              dv(yAxis) * (static_cast<double>(s) * static_cast<double>(texel.y)) +
                                              dv(nf) * static_cast<double>(texel.z));
        const glm::dvec3 diff = dv(got) - ref;
        worstAxes = std::max(worstAxes, std::max(std::abs(diff.x), std::max(std::abs(diff.y), std::abs(diff.z))));
    }
    CHECK(worstAxes <= 1.0e-6);

    // decalProjectGradient: orthogonal to n0, and the identity on a gradient already orthogonal to it.
    double worstOrthogonal = 0.0, worstKept = 0.0;
    std::uniform_real_distribution<float> component(-0.8f, 0.8f);
    for (u32 i = 0; i < 1000u; ++i) {
        const glm::dvec3 n0 = widen(randomUnit(rng));
        const DecalVec3 g{component(rng), component(rng), component(rng)};
        const DecalVec3 t = decalProjectGradient(g, fv(n0));
        worstOrthogonal = std::max(worstOrthogonal, std::abs(glm::dot(dv(t), n0)));
        const glm::dvec3 orthogonalG = widen(randomTangent(rng, n0) * 0.5);
        const DecalVec3 kept = decalProjectGradient(fv(orthogonalG), fv(n0));
        const glm::dvec3 d = dv(kept) - orthogonalG;
        worstKept =std::max(worstKept, std::max(std::abs(d.x), std::max(std::abs(d.y), std::abs(d.z))));
    }
    CHECK(worstOrthogonal <= 1.0e-6);
    CHECK(worstKept <= 1.0e-7);
}

// ---- T2 (red): the bend -----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 40 T2: decalBendNormal") {
    std::mt19937 rng = seededRng(41);
    std::uniform_real_distribution<float> any(-2.0f, 2.0f);
    u32 changed = 0;
    for (u32 i = 0; i < 1000u; ++i) {
        const DecalVec3 n{any(rng), any(rng), any(rng)}, n0{any(rng), any(rng), any(rng)};
        const DecalVec3 got = decalBendNormal(n, n0, {0.0f, 0.0f, 0.0f});
        if (!sameVecBits(got, n)) ++changed;
    }
    CHECK(changed == 0u);

    // The plain patch of decal-normal-plane: n = n0 = (0, 1, 0), the plane's gradient.
    CHECK(nearVec(decalBendNormal({0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.3628446f, 0.0f, 0.0175866f}), 0.3410390f, 0.9399038f, 0.0165297f, 1.0e-6f));
    // A sphere pixel 30 degrees off the projector axis.
    const float root3Over2 = std::sqrt(3.0f) / 2.0f;
    CHECK(nearVec(decalBendNormal({0.5f, 0.0f, root3Over2}, {0.5f, 0.0f, root3Over2}, {0.3054394f, -0.1966528f, 0.0f}), 0.6924353f, -0.1867688f, 0.6968865f,
                  1.0e-6f));

    // The receiver's own relief: the decal adds to it, whatever tangent frame built n.
    std::uniform_real_distribution<float> tangentComponent(-0.6f, 0.6f), cosine(0.4f, 1.0f), gradient(-0.8f, 0.8f);
    double worst = 0.0;
    for (u32 i = 0; i < 10000u; ++i) {
        const glm::dvec3 n0 = widen(randomUnit(rng));
        const glm::dvec3 t = randomTangent(rng, n0);
        const glm::dvec3 b = glm::cross(n0, t);
        const double a = static_cast<double>(tangentComponent(rng)), bb = static_cast<double>(tangentComponent(rng)), c = static_cast<double>(cosine(rng));
        const glm::dvec3 n = widen(glm::normalize(t * a + b * bb + n0 * c));
        const glm::dvec3 g = widen({static_cast<double>(gradient(rng)), static_cast<double>(gradient(rng)), static_cast<double>(gradient(rng))});
        const DecalVec3 got = decalBendNormal(fv(n), fv(n0), fv(g));
        const glm::dvec3 ref = glm::normalize(n0 + (t * a + b * bb) / c + g - n0 * glm::dot(n0, g));
        const glm::dvec3 d = dv(got) - ref;
        worst = std::max(worst, std::max(std::abs(d.x), std::max(std::abs(d.y), std::abs(d.z))));
    }
    CHECK(worst <= 2.0e-6);

    // The clamp: n . n0 = 5e-4 divides by 1e-3.
    double worstClamp = 0.0;
    for (u32 i = 0; i < 200u; ++i) {
        const glm::dvec3 n0 = widen(randomUnit(rng));
        const glm::dvec3 t = randomTangent(rng, n0);
        const glm::dvec3 n = widen(n0 * 5.0e-4 + t * std::sqrt(1.0 - 2.5e-7));
        const glm::dvec3 g = widen({static_cast<double>(gradient(rng)), static_cast<double>(gradient(rng)), static_cast<double>(gradient(rng))});
        const DecalVec3 got = decalBendNormal(fv(n), fv(n0), fv(g));
        const glm::dvec3 ref = glm::normalize(n / 1.0e-3 + g - n0 * glm::dot(n0, g));
        const glm::dvec3 d = dv(got) - ref;
        worstClamp = std::max(worstClamp, std::max(std::abs(d.x), std::max(std::abs(d.y), std::abs(d.z))));
    }
    CHECK(worstClamp <= 1.0e-5);
}

// ---- T3 (red): the control ----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 40 T3: decalLerpNormal, the control DEC-4 must fail") {
    const DecalTexel white{1.0f, 1.0f, 1.0f, 1.0f};
    std::mt19937 rng = seededRng(42);
    std::uniform_real_distribution<float> any(-2.0f, 2.0f);
    u32 changed = 0;
    for (u32 i = 0; i < 100u; ++i) {
        const DecalVec3 n{any(rng), any(rng), any(rng)};
        if (!sameVecBits(decalLerpNormal(n, decalNoShade()), n)) ++changed;
    }
    CHECK(changed == 0u);

    const DecalShade sphere = decalShadeRow(identityRow(DECAL_CHANNEL_NORMAL), decalNoShade(), white, tnTexel(), white);
    const float root3Over2 = std::sqrt(3.0f) / 2.0f;
    const DecalVec3 slanted = decalLerpNormal({0.5f, 0.0f, root3Over2}, sphere);
    CHECK(nearVec(slanted, 0.2870837f, -0.1848347f, 0.9399039f, 1.0e-6f));
    CHECK(nearVec(decalLerpNormal({0.0f, 0.0f, 1.0f}, sphere), 0.2870837f, -0.1848347f, 0.9399039f, 1.0e-6f));
    const DecalVec3 bend = decalBendNormal({0.5f, 0.0f, root3Over2}, {0.5f, 0.0f, root3Over2}, {0.3054394f, -0.1966528f, 0.0f});
    const double cosine = glm::dot(dv(slanted), dv(bend));
    const double degrees = std::acos(std::min(cosine, 1.0)) * 180.0 / 3.14159265358979323846;
    CHECK(std::abs(degrees - 27.34) <= 0.1);
    CHECK(degrees > 0.2);

    // On the aligned plane the control may agree.
    const DecalShade plane = decalShadeRow(planeRow(DECAL_CHANNEL_NORMAL), decalNoShade(), white, tnTexel(), white);
    const DecalVec3 up{0.0f, 1.0f, 0.0f};
    const DecalVec3 lerp = decalLerpNormal(up, plane);
    const DecalVec3 aligned = decalBendNormal(up, up, plane.gradient);
    CHECK(nearVec(lerp, aligned.x, aligned.y, aligned.z, 1.0e-6f));
}

// ---- T4 (red): the sums --------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 40 T4: decalShadeRow and decalAddEmission") {
    const DecalTexel white{1.0f, 1.0f, 1.0f, 1.0f}, flat{0.5f, 0.5f, 1.0f, 1.0f};
    DecalShade input = decalNoShade();
    input.gradient = {0.25f, -0.5f, 0.125f};
    input.axis = {0.0f, 0.5f, 0.75f};
    const GPUDecal emissive = boxRow(DECAL_CHANNEL_EMISSION);
    {
        const DecalShade s = decalShadeRow(emissive, decalNoShade(), white, flat, white);
        CHECK(s.emission.x == 2.0f);
        CHECK(s.emission.y == 1.0f);
        CHECK(s.emission.z == 0.5f);
        const DecalShade kept = decalShadeRow(emissive, input, white, flat, white);
        CHECK(sameVecBits(kept.gradient, input.gradient));
        CHECK(sameVecBits(kept.axis, input.axis));
    }
    {
        GPUDecal half = emissive;
        half.opacity = 0.5f;
        const DecalShade s = decalShadeRow(half, decalNoShade(), white, flat, DecalTexel{0.5f, 0.25f, 1.0f, 1.0f});
        CHECK(s.emission.x == 0.5f);
        CHECK(s.emission.y == 0.125f);
        CHECK(s.emission.z == 0.25f);
        const DecalShade alpha = decalShadeRow(emissive, decalNoShade(), DecalTexel{1.0f, 1.0f, 1.0f, 0.5f}, flat, white);
        CHECK(alpha.emission.x == 1.0f);
        CHECK(alpha.emission.y == 0.5f);
        CHECK(alpha.emission.z == 0.25f);
    }
    {
        // A normal-only row adds w Z to the axis and leaves the emission alone.
        DecalShade startWithEmission = input;
        startWithEmission.emission = {0.5f, 0.25f, 0.125f};
        const DecalShade s = decalShadeRow(planeRow(DECAL_CHANNEL_NORMAL), startWithEmission, white, tnTexel(), white);
        CHECK(sameVecBits(s.emission, startWithEmission.emission));
        CHECK(nearVec(s.axis, 0.0f, 1.5f, 0.75f, 1.0e-6f));
        const DecalShade zero = decalShadeRow(planeRow(DECAL_CHANNEL_NORMAL), decalNoShade(), white, tnTexel(), white);
        CHECK(nearVec(zero.axis, 0.0f, 1.0f, 0.0f, 1.0e-6f));
    }
    {
        // Both channels, then a second row: the sums in table order.
        const GPUDecal first = boxRow(DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_EMISSION);
        GPUDecal second = boxRow(DECAL_CHANNEL_EMISSION);
        second.emissive[0] = 1.0f;
        second.emissive[1] = 1.0f;
        second.emissive[2] = 1.0f;
        const DecalShade a = decalShadeRow(first, decalNoShade(), white, flat, white);
        const DecalShade b = decalShadeRow(second, a, white, flat, white);
        CHECK(b.emission.x == 3.0f);
        CHECK(b.emission.y == 2.0f);
        CHECK(b.emission.z == 1.5f);
    }
    std::mt19937 rng = seededRng(43);
    std::uniform_real_distribution<float> any(-4.0f, 4.0f);
    u32 changed = 0;
    for (u32 i = 0; i < 1000u; ++i) {
        DecalVec3 c{any(rng), any(rng), any(rng)};
        if (i == 0u) c.x = -0.0f;
        if (!sameVecBits(decalAddEmission(c, {0.0f, 0.0f, 0.0f}), c)) ++changed;
    }
    CHECK(changed == 0u);
    const DecalVec3 sum = decalAddEmission({0.25f, 0.5f, 0.75f}, {2.0f, 1.0f, 0.5f});
    CHECK(sum.x == 2.25f);
    CHECK(sum.y == 1.5f);
    CHECK(sum.z == 1.25f);
}

// ---- T5 (red): the loop -------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 40 T5: decalApply visits, samples and sums the normal and emission rows") {
    constexpr u32 kNormal = DECAL_CHANNEL_NORMAL, kEmission = DECAL_CHANNEL_EMISSION;
    constexpr u32 kFour = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION;
    const DecalMaskPair one{1u, 0u};
    const DecalVec3 point{0.5f, -0.25f, 0.0f};
    DecalPositionGradients g{};
    g.dPdx = {0.01f, 0.0f, 0.0f};
    g.dPdy = {0.0f, 0.02f, 0.0f};
    g.grazing = 0u;
    const auto run = [&](const GPUDecal& row, float baseAlpha, bool keyed, std::vector<RecordedCall>& calls) {
        const RecordingFetch fetch{&calls, baseAlpha};
        return decalApply(&row, 1u, one, point, typedSurface(), keyed, g, 0.5f, fetch);
    };
    const auto sameCall = [](const RecordedCall& c) {
        return near(c.uv.u, 0.75f, 1.0e-7f) && near(c.uv.v, 0.375f, 1.0e-7f) && near(c.dx.u, 0.0025f, 1.0e-7f) && near(c.dx.v, 0.0f, 1.0e-7f) &&
               near(c.dy.u, 0.0f, 1.0e-7f) && near(c.dy.v, 0.005f, 1.0e-7f);
    };
    {
        GPUDecal row = boxRow(kNormal);
        row.normalTex = 11u;
        std::vector<RecordedCall> calls;
        const DecalApplyResult r = run(row, 1.0f, true, calls);
        REQUIRE(calls.size() == 1u);
        CHECK(calls[0].index == 11u);
        CHECK(sameCall(calls[0]));
        CHECK(r.applied == 0u);
        CHECK(r.key == 0u);
        CHECK(sameSurfaceBits(r.surface, typedSurface()));
        const DecalVec3 expected = decalNormalGradient(decode(tnTexel()), row);
        CHECK(nearVec(r.shade.gradient, expected.x, expected.y, expected.z, 1.0e-7f));
    }
    {
        GPUDecal row = boxRow(kEmission);
        row.emissiveTex = 13u;
        std::vector<RecordedCall> calls;
        const DecalApplyResult r = run(row, 1.0f, true, calls);
        REQUIRE(calls.size() == 1u);
        CHECK(calls[0].index == 13u);
        CHECK(r.shade.emission.x == 1.0f);
        CHECK(r.shade.emission.y == 0.25f);
        CHECK(r.shade.emission.z == 0.5f);
        CHECK(r.applied == 0u);
        CHECK(r.key == 0u);
    }
    {
        GPUDecal row = boxRow(kFour | kNormal | kEmission);
        row.baseColorTex = 7u;
        row.ormTex = 9u;
        row.normalTex = 11u;
        row.emissiveTex = 13u;
        std::vector<RecordedCall> calls;
        const DecalApplyResult r = run(row, 0.5f, true, calls);
        REQUIRE(calls.size() == 4u);
        CHECK(calls[0].index == 7u);
        CHECK(calls[1].index == 9u);
        CHECK(calls[2].index == 11u);
        CHECK(calls[3].index == 13u);
        for (const RecordedCall& c : calls) CHECK(sameCall(c));
        CHECK(r.applied == 1u);
        CHECK(r.key == decalKeyCombine(0u, decalRowKey(row, 0u)));
    }
    {
        std::vector<RecordedCall> calls;
        const DecalApplyResult r = run(boxRow(kNormal), 1.0f, false, calls);
        CHECK(calls.empty());
        CHECK(r.shade.gradient.x == 0.0f);
        CHECK(r.shade.gradient.y == 0.0f);
        CHECK(r.shade.gradient.z == 0.0f);
        CHECK(r.shade.axis.x == 0.0f);
        CHECK(r.shade.axis.y == 0.0f);
        CHECK(r.shade.axis.z == 1.0f);
        const DecalApplyResult e = run(boxRow(kEmission), 1.0f, false, calls);
        CHECK(calls.empty());
        CHECK(e.shade.emission.x == 2.0f);
        CHECK(e.shade.emission.y == 1.0f);
        CHECK(e.shade.emission.z == 0.5f);
    }
    {
        GPUDecal row = boxRow(DECAL_CHANNEL_BASE_COLOR);
        row.baseColorTex = 7u;
        row.normalTex = 11u;
        row.emissiveTex = 13u;
        std::vector<RecordedCall> calls;
        (void)run(row, 1.0f, false, calls);
        REQUIRE(calls.size() == 1u);
        CHECK(calls[0].index == 7u);
    }
    {
        GPUDecal row = boxRow(kNormal | kEmission);
        row.baseColorTex = 7u;
        row.normalTex = 11u;
        row.emissiveTex = 13u;
        std::vector<RecordedCall> calls;
        const DecalApplyResult r = run(row, 0.0f, true, calls);
        REQUIRE(calls.size() == 3u);
        CHECK(calls[0].index == 7u);
        CHECK(calls[1].index == 11u);
        CHECK(calls[2].index == 13u);
        CHECK(r.shade.gradient.x == 0.0f);
        CHECK(r.shade.gradient.y == 0.0f);
        CHECK(r.shade.gradient.z == 0.0f);
        CHECK(r.shade.axis.x == 0.0f);
        CHECK(r.shade.axis.y == 0.0f);
        CHECK(r.shade.axis.z == 0.0f);
        CHECK(r.shade.emission.x == 0.0f);
        CHECK(r.shade.emission.y == 0.0f);
        CHECK(r.shade.emission.z == 0.0f);
        CHECK(r.key == 0u);
    }

    // 10 000 random cases: no texture anywhere, so the constant path is the loop and the gradient is zero.
    std::mt19937 rng = seededRng(44);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f), coordinate(-1.0f, 1.0f);
    std::uniform_int_distribution<u32> word(0u, 0xFFFFFFFFu), count(0u, 70u);
    std::uniform_int_distribution<int> coin(0, 1);
    std::size_t calls = 0;
    const CountingFetch counting{&calls};
    u32 differing = 0, gradientNonZero = 0, normalRowsVisited = 0, emissionRowsVisited = 0;
    u32 emissionDiffering = 0, emissionWrong = 0, emissionNonZero = 0; // review of the closure round: the emission sum is compared, not only the surface
    for (u32 i = 0; i < 10000u; ++i) {
        std::vector<GPUDecal> rows;
        rows.reserve(DECAL_MAX);
        for (u32 k = 0; k < DECAL_MAX; ++k) rows.push_back(randomRow(rng));
        const DecalMaskPair mask{word(rng), word(rng)};
        const u32 n = count(rng);
        const DecalVec3 p{coordinate(rng), coordinate(rng), coordinate(rng)};
        DecalSurface s{};
        s.r = unit(rng);
        s.g = unit(rng);
        s.b = unit(rng);
        s.roughness = unit(rng);
        s.metallic = unit(rng);
        s.occlusion = unit(rng);
        const bool keyed = coin(rng) == 1;
        DecalPositionGradients gr{};
        gr.dPdx = {coordinate(rng), coordinate(rng), coordinate(rng)};
        gr.dPdy = {coordinate(rng), coordinate(rng), coordinate(rng)};
        gr.grazing = word(rng) & 1u;
        const DecalApplyResult looped = decalApply(rows.data(), n, mask, p, s, keyed, gr, unit(rng) * 4.0f, counting);
        const DecalApplyResult constant = decalApplyConstant(rows.data(), n, mask, p, s, keyed);
        if (!sameSurfaceBits(looped.surface, constant.surface) || looped.applied != constant.applied || looped.key != constant.key) ++differing;
        if (looped.shade.gradient.x != 0.0f || looped.shade.gradient.y != 0.0f || looped.shade.gradient.z != 0.0f) ++gradientNonZero;
        if (!sameVecBits(looped.shade.emission, constant.shade.emission)) ++emissionDiffering;
        std::array<double, 3> expectedEmission{0.0, 0.0, 0.0};
        // Coverage of the random set: the rows the loop visits (mask bit, index below n, inside the box) with the normal / emission
        // channel, counted here from the row geometry alone.
        for (u32 k = 0; k < n && k < DECAL_MAX; ++k) {
            const bool inMask = ((k < 32u ? mask.lo >> k : mask.hi >> (k - 32u)) & 1u) != 0u;
            if (!inMask || !decalInside(decalLocal(rows[k], p))) continue;
            if ((rows[k].flags & kNormal) != 0u) ++normalRowsVisited;
            if ((rows[k].flags & kEmission) != 0u) {
                ++emissionRowsVisited;
                // The emission rows carry a nonzero factor (randomRow) and no texture: emission += (emissive x 1) x w, w = opacity x baseColor.a x 1.
                const double w = double(rows[k].opacity) * double(rows[k].baseColor[3]);
                for (u32 c = 0; c < 3u; ++c) expectedEmission[c] += double(rows[k].emissive[c]) * w;
            }
        }
        const std::array<double, 3> gotEmission{looped.shade.emission.x, looped.shade.emission.y, looped.shade.emission.z};
        bool wrong = false, nonZero = false;
        for (u32 c = 0; c < 3u; ++c) {
            if (std::abs(gotEmission[c] - expectedEmission[c]) > 1.0e-4 + 1.0e-5 * std::abs(expectedEmission[c])) wrong = true;
            if (expectedEmission[c] > 1.0e-3) nonZero = true;
        }
        if (wrong) ++emissionWrong;
        if (nonZero && (looped.shade.emission.x > 0.0f || looped.shade.emission.y > 0.0f || looped.shade.emission.z > 0.0f)) ++emissionNonZero;
    }
    CHECK(differing == 0u);
    CHECK(calls == 0u);
    CHECK(gradientNonZero == 0u);
    // The emission sum of the textured loop equals the white-texel wrapper's bit for bit and the sum typed from the rows (a double), and it is
    // nonzero where the rows' factors are: a default emission texel of 0 (or a dropped factor) would make every comparison above vacuous.
    CHECK(emissionDiffering == 0u);
    CHECK(emissionWrong == 0u);
    CHECK(emissionNonZero >= 100u);
    // The zero gradient is only evidence when rows with the normal channel were visited (and, with the nonzero scale above, would
    // have produced a gradient from any texel but the flat one).
    MESSAGE("T5 (vii): normal rows visited " << normalRowsVisited << ", emission rows visited " << emissionRowsVisited << ", cases with a nonzero emission sum "
                                                                  << emissionNonZero);
    CHECK(normalRowsVisited >= 500u);
    CHECK(emissionRowsVisited >= 500u);
}

// ---- T6 (red part): the rigs ---------------------------------------------------------------------------------------------------------------

namespace {

// A bench set up on a CPU scene, its decal table extracted as the engine does (the helper of tests/test_decal_texture.cpp).
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name) : bench(name, 0) {
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);
        extractDecals(ecs, store, table);
    }
};

std::vector<GPUInstance> validInstances(const SceneStore& store) {
    std::vector<GPUInstance> out;
    for (const GPUInstance& i : store.instances())
        if ((i.flags & INSTANCE_FLAG_VALID) != 0u) out.push_back(i);
    return out;
}

bool nearQuat(glm::quat a, glm::quat b) {
    return std::abs(a.w - b.w) <= 1.0e-6f && std::abs(a.x - b.x) <= 1.0e-6f && std::abs(a.y - b.y) <= 1.0e-6f && std::abs(a.z - b.z) <= 1.0e-6f;
}

constexpr std::array<std::string_view, 12> kNew{"decal-normal-plane",         "decal-normal-plane-half",   "decal-normal-plane-mirrored",
                                                "decal-normal-plane-away",    "decal-normal-plane-mirrored-away", "decal-normal-plane-rtrefl",
                                                "decal-normal-sphere",        "decal-normal-sphere-away",  "decal-emission",
                                                "decal-emission-away",        "decal-emission-unlit",      "decal-emission-away-unlit"};

struct PlaneCase {
    std::string_view name;
    float            opacity;
    bool             mirrored;
    float            shiftY;
};

void checkPlaneSpec(const PlaneCase& c) {
    const DecalScenarioSpec spec = DecalValidation::spec(c.name);
    CAPTURE(c.name);
    CHECK(spec.stage);
    CHECK(spec.cameraPosition == glm::vec3(0.0f, 2.5f, 4.0f));
    CHECK(spec.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
    CHECK(spec.environment == 0.0f);
    CHECK(spec.floorPatches);
    CHECK(spec.decalNormalMap);
    CHECK(spec.mirroredFloor == c.mirrored);
    CHECK_FALSE(spec.sphere);
    CHECK(spec.decalTextures == DecalTextureSet::None);
    REQUIRE(spec.decals.size() == 1u);
    const DecalRigDecal& d = spec.decals[0];
    CHECK(d.centre == glm::vec3(0.0f, c.shiftY, 0.5f));
    CHECK(d.size == glm::vec3(4.0f, 2.0f, 0.6f));
    CHECK(nearQuat(d.rotation, glm::angleAxis(glm::radians(30.0f), glm::vec3(0.0f, 1.0f, 0.0f)) * glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f))));
    CHECK(d.component.channels == 2u);
    CHECK(d.component.opacity == c.opacity);
    CHECK(d.component.normalScale == 1.0f);
    CHECK(d.component.baseColorFactor == glm::vec4(1.0f));
}

void checkSphereSpec(std::string_view name, float shiftY) {
    const DecalScenarioSpec spec = DecalValidation::spec(name);
    CAPTURE(name);
    CHECK(spec.stage);
    CHECK(spec.sphere);
    CHECK(spec.sphereRadius == 1.0f);
    CHECK(spec.sphereSlices == 256u);
    CHECK(spec.sphereStacks == 128u);
    CHECK(spec.sphereCentre == glm::vec3(0.0f, 1.2f, 0.0f));
    CHECK_FALSE(spec.floorPatches);
    CHECK(spec.decalNormalMap);
    REQUIRE(spec.decals.size() == 1u);
    const DecalRigDecal& d = spec.decals[0];
    CHECK(std::abs(d.centre.x) <= 1.0e-5f);
    CHECK(std::abs(d.centre.y - (1.2f + shiftY)) <= 1.0e-5f);
    CHECK(std::abs(d.centre.z) <= 1.0e-5f);
    CHECK(d.size == glm::vec3(2.2f, 2.2f, 2.2f));
    CHECK(nearQuat(d.rotation, glm::quat(1.0f, 0.0f, 0.0f, 0.0f)));
    CHECK(d.component.channels == 2u);
}

void checkEmissionSpec(std::string_view name, float shiftY) {
    const DecalScenarioSpec spec = DecalValidation::spec(name);
    CAPTURE(name);
    CHECK(spec.stage);
    REQUIRE(spec.decals.size() == 3u);
    CHECK(spec.decals[0].centre == glm::vec3(0.3f, shiftY, 0.4f));
    CHECK(spec.decals[0].component.channels == 32u);
    CHECK(spec.decals[0].component.emissiveFactor == glm::vec3(2.0f, 1.0f, 0.5f));
    CHECK(spec.decals[0].component.opacity == 1.0f);
    CHECK(spec.decals[1].centre == glm::vec3(-1.5f, 1.5f, -2.0f));
    CHECK(spec.decals[1].component.channels == 1u);
    CHECK(spec.decals[2].centre == glm::vec3(2.0f, 0.2f, -1.9f));
    CHECK(spec.decals[2].component.channels == 1u);
}

using Texel = std::array<u8, 4>;

bool allTexels(const test::NullTextureManager::Upload& upload, Texel texel) {
    if (upload.width != 4u || upload.height != 4u || upload.rgba.size() != 64u) return false;
    for (size_t i = 0; i < 16u; ++i)
        for (size_t c = 0; c < 4u; ++c)
            if (upload.rgba[i * 4u + c] != texel[c]) return false;
    return true;
}

} // namespace

TEST_CASE("F16 40 T6: the decal bench lists 66 names, the twelve of ticket 40 last") {
    const std::span<const std::string_view> names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66);
    for (size_t k = 0; k < kNew.size(); ++k) {
        const std::string text(kNew[k]);
        CAPTURE(text);
        CHECK(names[54 + k] == kNew[k]);
        CHECK(DecalValidation::validScenario(text));
        CHECK(materialScenario(text).family == ScenarioFamily::Decal);
    }
    CHECK(DecalValidation::validScenario("cost-decals/normal=1"));
    for (const char* bad : {"cost-decals/normal=2", "cost-decals/normal", "cost-decals/normal=1/tex=1", "decal-normal-plane/normal=1", "decal-emission-x"}) {
        CAPTURE(bad);
        CHECK_FALSE(DecalValidation::validScenario(bad));
    }
    CHECK(DecalValidation::environmentRadiance("cost-decals/normal=1") == 0.5f);
}

TEST_CASE("F16 40 T6: the specs of the normal and emission rigs") {
    checkPlaneSpec({"decal-normal-plane", 1.0f, false, 0.0f});
    checkPlaneSpec({"decal-normal-plane-rtrefl", 1.0f, false, 0.0f});
    checkPlaneSpec({"decal-normal-plane-half", 0.5f, false, 0.0f});
    checkPlaneSpec({"decal-normal-plane-mirrored", 1.0f, true, 0.0f});
    checkPlaneSpec({"decal-normal-plane-away", 1.0f, false, -50.0f});
    checkPlaneSpec({"decal-normal-plane-mirrored-away", 1.0f, true, -50.0f});
    checkSphereSpec("decal-normal-sphere", 0.0f);
    checkSphereSpec("decal-normal-sphere-away", -50.0f);
    checkEmissionSpec("decal-emission", 0.0f);
    checkEmissionSpec("decal-emission-unlit", 0.0f);
    checkEmissionSpec("decal-emission-away", -50.0f);
    checkEmissionSpec("decal-emission-away-unlit", -50.0f);

    const std::span<const std::string_view> names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66);
    for (size_t i = 0; i < 54; ++i) {
        const std::string text(names[i]);
        CAPTURE(text);
        const DecalScenarioSpec spec = DecalValidation::spec(text);
        CHECK_FALSE(spec.floorPatches);
        CHECK_FALSE(spec.decalNormalMap);
        CHECK_FALSE(spec.normal);
        CHECK(spec.sphereRadius == 0.5f);
        CHECK(spec.sphereSlices == 128u);
        CHECK(spec.sphereStacks == 64u);
    }
    const DecalScenarioSpec cost = DecalValidation::spec("cost-decals/normal=1");
    CHECK(cost.room);
    CHECK(cost.normal);
    CHECK(cost.decalNormalMap);
    CHECK(cost.decalTextures == DecalTextureSet::Procedural);
    CHECK(cost.decals.size() == 64u);
}

TEST_CASE("F16 40 T6: the rigs through the real store") {
    {
        const Rig rig("decal-normal-plane");
        const std::vector<GPUInstance> instances = validInstances(rig.store);
        CHECK(instances.size() == 4u);
        REQUIRE(rig.textures.uploads.size() == 7u);
        CHECK(allTexels(rig.textures.uploads[4], {164, 151, 247, 255}));
        CHECK(allTexels(rig.textures.uploads[5], {140, 128, 250, 255}));
        CHECK(allTexels(rig.textures.uploads[6], {255, 255, 255, 255}));
        CHECK_FALSE(rig.textures.uploads[4].sRGB);
        CHECK_FALSE(rig.textures.uploads[5].sRGB);
        CHECK(rig.textures.uploads[6].sRGB);
        CHECK(rig.store.textureTransformInUse());
        u32 transformed = 0, mapped = 0;
        for (const GPUMaterial& m : rig.store.materials()) {
            if (m.normalTex != 5u) continue;
            ++mapped;
            if ((m.flags & MATERIAL_FLAG_TEXTURE_TRANSFORM) != 0u) ++transformed;
        }
        CHECK(transformed == 1u);
        CHECK(mapped == 2u);
        REQUIRE(rig.table.rows.size() == 1u);
        const GPUDecal& row = rig.table.rows[0];
        CHECK(row.flags == 2u);
        CHECK(row.normalTex == 4u);
        CHECK(row.baseColorTex == INVALID_TEXTURE_INDEX);
        CHECK(row.ormTex == INVALID_TEXTURE_INDEX);
        CHECK(row.emissiveTex == INVALID_TEXTURE_INDEX);
        CHECK(row.normalScale == 1.0f);
        CHECK(nearVec(decalLocal(row, {0.0f, 0.0f, 0.5f}), 0.0f, 0.0f, 0.0f, 1.0e-5f));
    }
    {
        const Rig rig("decal-normal-plane-mirrored");
        const std::vector<GPUInstance> instances = validInstances(rig.store);
        REQUIRE(instances.size() == 4u);
        u32 mirrored = 0, walls = 0;
        for (const GPUInstance& i : instances) {
            const bool isWall = i.modelMatrix[13] == 2.0f; // the wall is the one instance at height 2 (the patches lie at y = 0)
            walls += isWall ? 1u : 0u;
            if ((i.flags & INSTANCE_FLAG_MIRRORED) != 0u) {
                ++mirrored;
                CHECK_FALSE(isWall);
            }
        }
        CHECK(mirrored == 3u);
        CHECK(walls == 1u);
    }
    {
        const Rig rig("decal-normal-sphere");
        CHECK(validInstances(rig.store).size() == 3u);
        CHECK(rig.textures.uploads.size() == 5u);
        REQUIRE(rig.table.rows.size() == 1u);
        CHECK(rig.table.rows[0].normalTex == 4u);
    }
    {
        const Rig rig("decal-emission");
        REQUIRE(rig.table.rows.size() == 3u);
        CHECK(rig.table.rows[0].flags == 32u);
        CHECK(rig.table.rows[0].emissive[0] == 2.0f);
        CHECK(rig.table.rows[0].emissive[1] == 1.0f);
        CHECK(rig.table.rows[0].emissive[2] == 0.5f);
        CHECK_FALSE(rig.store.textureTransformInUse());
        CHECK(rig.textures.uploads.size() == 4u);
    }
    {
        const Rig rig("cost-decals/normal=1");
        CHECK(rig.textures.uploads.size() == 7u);
        REQUIRE(rig.table.rows.size() == 64u);
        for (const GPUDecal& row : rig.table.rows) {
            CHECK(row.baseColorTex == 4u);
            CHECK(row.ormTex == 5u);
            CHECK(row.normalTex == 6u);
        }
    }
    // Controls: the texture rig keeps its normal slot empty, the footprint rig uploads the four default textures.
    {
        const Rig rig("cost-decals/tex=1");
        REQUIRE(rig.table.rows.size() == 64u);
        for (const GPUDecal& row : rig.table.rows) CHECK(row.normalTex == INVALID_TEXTURE_INDEX);
        const Rig footprint("decal-footprint");
        CHECK(footprint.textures.uploads.size() == 4u);
    }
}

// ---- T7: the launcher accepts every command of the runner side ---------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

std::vector<std::string> frozenBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
}

// The modes of 38b1's runner (tools/f16_decal_check.py): U legacy lighting, C clustered, R restir, X restir with RT reflections and RTAO.
std::vector<std::string> modeArgs(char mode) {
    if (mode == 'U')
        return {"--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    if (mode == 'C')
        return {"--rt", "on", "--shadows", "rt", "--lighting", "clustered", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    if (mode == 'X')
        return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "rt", "--ao", "rtao", "--lighting-denoise", "custom"};
    return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
}

// The frozen command: the base, the mode, the extras (appended; an option already present has its value replaced) and the capture tail.
std::vector<std::string> frozenCommand(const std::string& scenario, char mode, const std::string& signal, const std::vector<std::string>& extra) {
    std::vector<std::string> a = frozenBase(scenario);
    const std::vector<std::string> m = modeArgs(mode);
    a.insert(a.end(), m.begin(), m.end());
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2 : 1;
    }
    const std::vector<std::string> tail = {"--capture-linear", "out/capture.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", signal, "--report", "out/report.json"};
    a.insert(a.end(), tail.begin(), tail.end());
    return a;
}

void expectAccepted(const std::vector<std::string>& command, const std::string& label) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

} // namespace

TEST_CASE("F16 40 T7: the launcher accepts every command of the runner side and refuses the control without decals") {
    const std::array<std::string_view, 8> restirRigs{"decal-normal-plane",        "decal-normal-plane-half", "decal-normal-plane-mirrored", "decal-normal-plane-away",
                                                     "decal-normal-plane-mirrored-away", "decal-normal-sphere", "decal-normal-sphere-away", "decal-emission"};
    for (const std::string_view rig : restirRigs)
        for (const char* signal : {"guide-normal", "resolve-normal", "guide-emission", "hdr"}) expectAccepted(frozenCommand(std::string(rig), 'R', signal, {}), std::string(rig) + " " + signal);
    expectAccepted(frozenCommand("decal-emission-away", 'R', "guide-emission", {}), "emission-away R");
    for (const char* signal : {"guide-normal", "resolve-normal", "guide-emission", "hdr"}) expectAccepted(frozenCommand("decal-normal-plane-rtrefl", 'X', signal, {}), std::string("X ") + signal);
    expectAccepted(frozenCommand("decal-emission-unlit", 'U', "hdr", {}), "U emission");
    expectAccepted(frozenCommand("decal-emission-away-unlit", 'U', "hdr", {}), "U emission away");
    expectAccepted(frozenCommand("decal-emission-unlit", 'U', "hdr", {"--post", "--upscaler", "temporal"}), "U temporal");
    // W9-W11 residue (review of ticket 40, T7): the unlit mode was exercised with hdr only.  Its other capture signals follow the
    // launcher's capture rules: resolve-normal exists in the unlit visibility mode too, the opaque copies belong to the transparency
    // module of the visibility path, and the four guide signals need the direct-lighting module that legacy lighting does not create
    // (src/core/launch_options_f16.cpp validateCaptureLane): refused, with the guide-capture message.
    for (const char* signal : {"resolve-normal", "opaque", "opaque-depth"})
        expectAccepted(frozenCommand("decal-emission-unlit", 'U', signal, {}), std::string("U ") + signal);
    for (const char* signal : {"guide-albedo", "guide-normal", "guide-material", "guide-emission"}) {
        LaunchOptions refused;
        std::string refusedError;
        CAPTURE(signal);
        CHECK_FALSE(parseArgs(frozenCommand("decal-emission-unlit", 'U', signal, {}), refused, refusedError));
        CHECK(refusedError.find("Guide capture requires the direct-lighting module") != std::string::npos);
        // Control: the same signal in the restir mode (a direct-lighting module) is accepted.
        expectAccepted(frozenCommand("decal-emission", 'R', signal, {}), std::string("R ") + signal);
    }

    const std::vector<std::vector<std::string>> extras = {{"--debug-decals-corrupt", "normal-lerp"},
                                                          {"--debug-decals-corrupt", "emission-guide"},
                                                          {"--reflections", "ssr", "--lighting-denoise", "custom"},
                                                          {"--force-family", "apple9"},
                                                          {"--debug-async-compute"},
                                                          {"--debug-graph-transients"},
                                                          {"--atmosphere", "on", "--fog", "on", "--clouds", "on"},
                                                          {"--export-reference", "out/snap", "--export-reference-frame", "127"},
                                                          {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"},
                                                          {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count", "--debug-decals-corrupt", "no-overflow"}};
    for (const std::vector<std::string>& extra : extras) {
        expectAccepted(frozenCommand("decal-normal-plane", 'R', "guide-normal", extra), "R plane extras");
        expectAccepted(frozenCommand("decal-normal-sphere-away", 'R', "resolve-normal", extra), "R sphere extras");
        expectAccepted(frozenCommand("decal-emission", 'R', "guide-emission", extra), "R emission extras");
    }
    // The budget command of ticket 37 (Commands, budget) with the normal=1 arm.
    expectAccepted({"--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt",
                    "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "off", "--ao", "off",
                    "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256",
                    "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync",
                    "--material-scenario", "cost-decals/normal=1", "--report", "out/report.json"},
                   "cost normal");

    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs(frozenCommand("decal-normal-plane", 'R', "hdr", {"--debug-decals-corrupt", "normal-lerp", "--decals", "off"}), o, error));
    CHECK(error.find("--debug-decals-corrupt") != std::string::npos);
}

// ---- T8: source scans ----------------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            lines.push_back(line);
            line.clear();
        } else {
            line += c;
        }
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

std::string trimRight(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    return s;
}

std::string trimLeft(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : s.substr(first);
}

bool startsWith(const std::string& text, const std::string& prefix) { return text.rfind(prefix, 0) == 0; }

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

size_t wordCount(const std::string& code, const std::string& word) {
    size_t n = 0;
    for (size_t at = code.find(word); at != std::string::npos; at = code.find(word, at + 1)) {
        if (at > 0 && isIdentChar(code[at - 1])) continue;
        const size_t end = at + word.size();
        if (end < code.size() && isIdentChar(code[end])) continue;
        ++n;
    }
    return n;
}

size_t countOf(const std::string& text, std::string_view part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

// The lines of `text` without comments (preprocessor lines kept), blank lines dropped, each trimmed.
std::vector<std::string> codeLines(const std::string& text) {
    std::string stripped;
    bool inString = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (inString) {
            stripped += c;
            if (c == '"') inString = false;
        } else if (c == '"') {
            inString = true;
            stripped += c;
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') ++i;
            stripped += '\n';
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
            i += 2;
            while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/')) ++i;
            ++i;
            stripped += ' ';
        } else {
            stripped += c;
        }
    }
    std::vector<std::string> out;
    for (const std::string& line : splitLines(stripped)) {
        const std::string t = trimRight(trimLeft(line));
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

// A block runs from an `#ifdef PHOSPHOR_DECAL_MODULE` line to its `#endif` (a nested #if is counted).
struct DecalBlocks {
    std::vector<std::string> blocks;  // the lines of each block joined by '\n'
    std::vector<std::string> outside; // every line outside the blocks
    bool                     balanced = true;
};

DecalBlocks scanDecalBlocks(const std::string& text) {
    DecalBlocks out;
    std::string current;
    int depth = 0;
    bool inside = false;
    for (const std::string& raw : splitLines(text)) {
        const std::string line = trimRight(raw);
        const std::string t = trimLeft(line);
        if (!inside) {
            if (startsWith(t, "#ifdef PHOSPHOR_DECAL_MODULE")) {
                inside = true;
                depth = 1;
                current = line;
            } else {
                out.outside.push_back(line);
            }
            continue;
        }
        current += '\n';
        current += line;
        if (startsWith(t, "#if")) {
            ++depth;
        } else if (startsWith(t, "#endif")) {
            --depth;
            if (depth == 0) {
                out.blocks.push_back(current);
                inside = false;
            }
        }
    }
    out.balanced = !inside;
    return out;
}

bool outsideNames(const DecalBlocks& scan, const std::vector<std::string>& words) {
    std::string joined;
    for (const std::string& line : scan.outside) {
        joined += line;
        joined += '\n';
    }
    for (const std::string& line : codeLines(joined))
        for (const std::string& word : words)
            if (wordCount(line, word) != 0) return true;
    return false;
}

size_t blocksEqual(const DecalBlocks& scan, std::string_view text) {
    return static_cast<size_t>(std::count_if(scan.blocks.begin(), scan.blocks.end(), [&](const std::string& block) { return std::string_view(block) == text; }));
}

// Item 4 of the brief, typed here (the blocks of shaders/material_shading.h).
constexpr std::string_view kCallBlock =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38b1: constant decals change the base parameters (decal module only)\n"
    "    DecalShade decalShade = decalNoShade(); // F16 ticket 40: the decals' normal gradient and emission sums (zero without such a row)\n"
    "    if (kDecals != 0u && in.instanceSlot != ~0u) out.decalKey = applyDecalParameters(in, frame, textures, baseColor, roughness, metallic, occlusion, decalShade);\n"
    "#endif";
constexpr std::string_view kNormalBlock =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 40: the decals' volume gradient bends the shading normal after the material's (decal module only)\n"
    "    if (kDecals != 0u) N = applyDecalNormal(decalShade, N0, N, (kDecals & DECALS_DEBUG_NORMAL_LERP) != 0u);\n"
    "#endif";
constexpr std::string_view kEmissionBlock =
    "#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 40: the decals' emission joins the colour, never the DI emission (decal module only)\n"
    "    if (kDecals != 0u) out.color = applyDecalEmission(decalShade, out.color);\n"
    "    if ((kDecals & DECALS_DEBUG_EMISSION_GUIDE) != 0u) out.emission = applyDecalEmission(decalShade, out.emission); // test only: E2's control\n"
    "#endif";

// The index of the first line equal to `line` (trailing blanks ignored), lines.size() when none.
size_t lineIndex(const std::vector<std::string>& lines, std::string_view line) {
    for (size_t i = 0; i < lines.size(); ++i)
        if (trimRight(lines[i]) == line) return i;
    return lines.size();
}

size_t lineContaining(const std::vector<std::string>& lines, std::string_view part) {
    for (size_t i = 0; i < lines.size(); ++i)
        if (lines[i].find(part) != std::string::npos) return i;
    return lines.size();
}

// (a): the problems of a material_shading.h text; empty = fine.
std::vector<std::string> shadeBlockProblems(const std::string& text) {
    std::vector<std::string> found;
    const DecalBlocks scan = scanDecalBlocks(text);
    if (!scan.balanced) found.emplace_back("a block has no #endif");
    if (blocksEqual(scan, kNormalBlock) != 1u) found.emplace_back("the normal block is not there exactly once");
    if (blocksEqual(scan, kEmissionBlock) != 1u) found.emplace_back("the emission block is not there exactly once");
    if (blocksEqual(scan, kCallBlock) != 1u) found.emplace_back("38b1's block does not hold item 4 (a)'s two lines");
    if (outsideNames(scan, {"decalShade", "applyDecalNormal", "applyDecalEmission"})) found.emplace_back("a ticket-40 name outside the blocks");
    const std::vector<std::string> lines = splitLines(text);
    const size_t closing = lineIndex(lines, "    } else coat.normal = N0;");
    const size_t normalAt = lineContaining(lines, "F16 ticket 40: the decals' volume gradient bends the shading normal");
    const size_t camera = lineContaining(lines, "const float3 camPos");
    if (!(closing < normalAt && normalAt < camera)) found.emplace_back("the normal block is not between the tangent block and camPos");
    const size_t unlit = lineIndex(lines, "    if (unlitColor) out.emission = emission * in.vertexColor.rgb;");
    const size_t emissionAt = lineContaining(lines, "F16 ticket 40: the decals' emission joins the colour");
    const size_t normalOut = lineIndex(lines, "    out.normal = N;");
    if (!(unlit < emissionAt && emissionAt < normalOut)) found.emplace_back("the emission block is not between the unlit line and out.normal");
    return found;
}

// `text` with the block `block` taken out and put back right before the first line containing `anchor`.
std::string blockMovedBefore(std::string text, std::string_view block, std::string_view anchor) {
    const size_t at = text.find(block);
    REQUIRE(at != std::string::npos);
    text.erase(at, block.size() + 1u);
    const size_t anchorAt = text.find(anchor);
    REQUIRE(anchorAt != std::string::npos);
    const size_t lineStart = text.rfind('\n', anchorAt) + 1u;
    text.insert(lineStart, std::string(block) + "\n");
    return text;
}

// (b): the problems of a decal_hook.h text.
std::vector<std::string> hookShadeProblems(const std::string& text) {
    std::vector<std::string> found;
    const std::vector<std::string> code = codeLines(text);
    if (lineIndex(code, "thread float& roughness, thread float& metallic, thread float& occlusion, thread DecalShade& shade) {") == code.size())
        found.emplace_back("the signature line");
    size_t copies = 0;
    for (const std::string& line : code) copies += line == "shade = r.shade;" ? 1u : 0u;
    if (copies != 1u) found.emplace_back("shade = r.shade; not exactly once");
    if (!(lineIndex(code, "shade = r.shade;") < lineIndex(code, "if (r.applied == 0u) return 0u;"))) found.emplace_back("shade is copied after the applied test");
    std::string joined;
    for (const std::string& line : code) {
        joined += line;
        joined += '\n';
    }
    if (countOf(joined, "static float3 applyDecalNormal(") != 1u) found.emplace_back("applyDecalNormal");
    if (countOf(joined, "static float3 applyDecalEmission(") != 1u) found.emplace_back("applyDecalEmission");
    return found;
}

// (c): the problems of a decal_apply.h text.
std::vector<std::string> loopShadeProblems(const std::string& text) {
    std::vector<std::string> found;
    const std::vector<std::string> code = codeLines(text);
    const size_t begin = lineContaining(code, "DECAL_APPLY_FN DecalApplyResult decalApply(");
    const size_t end = lineContaining(code, "DECAL_APPLY_FN DecalApplyResult decalApplyConstant(");
    if (!(begin < end && end <= code.size())) return {"the body of decalApply"};
    const std::vector<std::string> body(code.begin() + static_cast<std::ptrdiff_t>(begin), code.begin() + static_cast<std::ptrdiff_t>(end));
    std::string joined;
    for (const std::string& line : body) {
        joined += line;
        joined += '\n';
    }
    if (countOf(joined, "decalShadeRow(") != 1u) found.emplace_back("decalShadeRow is not called exactly once in the loop");
    const size_t visit = lineIndex(body, "if ((row.flags & DECAL_VISIT_CHANNELS) == 0u) continue;");
    if (visit == body.size()) found.emplace_back("the channel test does not name DECAL_VISIT_CHANNELS");
    size_t applyTests = 0;
    for (const std::string& line : body) applyTests += line == "if ((row.flags & DECAL_APPLY_CHANNELS) == 0u) continue;" ? 1u : 0u;
    const size_t apply = lineIndex(body, "if ((row.flags & DECAL_APPLY_CHANNELS) == 0u) continue;");
    const size_t applied = lineIndex(body, "++out.applied;");
    const size_t key = lineContaining(body, "out.key = decalKeyCombine(");
    if (applyTests != 1u) found.emplace_back("the apply-channel test is not there exactly once");
    if (!(visit < apply && apply < applied && applied < key)) found.emplace_back("the order visit test, apply test, ++applied, key line");
    return found;
}

} // namespace

TEST_CASE("F16 40 T8: the shading blocks, the hook and the loop carry ticket 40's text, and the scans flag their canaries") {
    const std::string shading = readSource("shaders/material_shading.h");
    CHECK(shadeBlockProblems(shading).empty());
    CHECK_FALSE(shadeBlockProblems(blockMovedBefore(shading, kNormalBlock, "if (dot(T, T) > 1e-8) {")).empty());
    CHECK_FALSE(shadeBlockProblems(blockMovedBefore(shading, kEmissionBlock, "    out.color = color;")).empty());
    std::string weakened = shading;
    const std::string_view guard = "(kDecals & DECALS_DEBUG_EMISSION_GUIDE) != 0u";
    const size_t guardAt = weakened.find(guard);
    REQUIRE(guardAt != std::string::npos);
    weakened.replace(guardAt, guard.size(), "kDecals != 0u");
    CHECK_FALSE(shadeBlockProblems(weakened).empty());
    CHECK_FALSE(shadeBlockProblems(shading + "    decalShade = decalNoShade();\n").empty());

    const std::string hook = readSource("shaders/decal_hook.h");
    CHECK(hookShadeProblems(hook).empty());
    std::string late = hook;
    const std::string_view copyLine = "    shade = r.shade; // F16 ticket 40: before the applied test (a normal / emission-only row does not count as applied)\n";
    const size_t copyAt = late.find(copyLine);
    REQUIRE(copyAt != std::string::npos);
    late.erase(copyAt, copyLine.size());
    const size_t appliedAt = late.find("    if (r.applied == 0u) return 0u;\n");
    REQUIRE(appliedAt != std::string::npos);
    late.insert(appliedAt + std::string("    if (r.applied == 0u) return 0u;\n").size(), copyLine);
    CHECK_FALSE(hookShadeProblems(late).empty());

    const std::string apply = readSource("src/renderer/decal_apply.h");
    CHECK(loopShadeProblems(apply).empty());
    std::string keyFirst = apply;
    const std::string_view applyTest = "            if ((row.flags & DECAL_APPLY_CHANNELS) == 0u) continue; // F16 ticket 40: a normal / emission-only row neither counts nor keys\n";
    const size_t testAt = keyFirst.find(applyTest);
    REQUIRE(testAt != std::string::npos);
    keyFirst.erase(testAt, applyTest.size());
    const std::string_view keyLine = "            if (keyed && decalRowWeight(row, base) > 0.0f) out.key = decalKeyCombine(out.key, decalRowKey(row, i));\n";
    const size_t keyAt = keyFirst.find(keyLine);
    REQUIRE(keyAt != std::string::npos);
    keyFirst.insert(keyAt + keyLine.size(), applyTest);
    CHECK_FALSE(loopShadeProblems(keyFirst).empty());
    std::string applyOnly = apply;
    const std::string_view visitTest = "if ((row.flags & DECAL_VISIT_CHANNELS) == 0u) continue;";
    const size_t visitAt = applyOnly.find(visitTest);
    REQUIRE(visitAt != std::string::npos);
    applyOnly.replace(visitAt, visitTest.size(), "if ((row.flags & DECAL_APPLY_CHANNELS) == 0u) continue;");
    CHECK_FALSE(loopShadeProblems(applyOnly).empty());
}

// ---- T8 (d): the lane --------------------------------------------------------------------------------------------------------------------

namespace {

constexpr std::string_view kQuadBitsLine = "pipe::forward::setDecalDebugBits(quadDerivatives ? DECALS_DEBUG_QUAD_DERIVATIVES : 0u);";
constexpr std::string_view kShadeBitsLine = "pipe::forward::setDecalDebugBits(pipe::forward::decalDebugBits() | shadeBits);";

// Ticket 40's setDecalDebugBits line once, inside Engine::initF16Decals, after 39's line.
bool shadeLanePlacementOk(const std::string& text) {
    const std::vector<std::string> lines = codeLines(text);
    size_t shade = 0, shadeAt = lines.size(), quadAt = lines.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i] == kShadeBitsLine) {
            ++shade;
            shadeAt = i;
        }
        if (lines[i] == kQuadBitsLine) quadAt = i;
    }
    const size_t begin = lineContaining(lines, "void Engine::initF16Decals()");
    if (shade != 1u || quadAt == lines.size() || begin == lines.size()) return false;
    size_t end = lines.size();
    for (size_t i = begin + 1; i < lines.size() && end == lines.size(); ++i)
        if (lines[i].rfind("void Engine::", 0) == 0) end = i;
    return shadeAt > quadAt && quadAt > begin && shadeAt < end;
}

} // namespace

TEST_CASE("F16 40 T8 (d): the control bits are set after 39's line inside initF16Decals") {
    const std::string lane = readSource("src/app/engine_f16_decals.cpp");
    CHECK(shadeLanePlacementOk(lane));
    std::string before = lane;
    const std::string shadeStatement = "    pipe::forward::setDecalDebugBits(pipe::forward::decalDebugBits() | shadeBits);\n";
    const size_t shadeAt = before.find(shadeStatement);
    REQUIRE(shadeAt != std::string::npos);
    before.erase(shadeAt, shadeStatement.size());
    const std::string quadStatement = "    pipe::forward::setDecalDebugBits(quadDerivatives ? DECALS_DEBUG_QUAD_DERIVATIVES : 0u);\n";
    const size_t quadAt = before.find(quadStatement);
    REQUIRE(quadAt != std::string::npos);
    before.insert(quadAt, shadeStatement);
    CHECK_FALSE(shadeLanePlacementOk(before));
    std::string twice = lane;
    twice.insert(shadeAt, shadeStatement);
    CHECK_FALSE(shadeLanePlacementOk(twice));
}

// ---- T9: the control bits reach the guides twin only ----------------------------------------------------------------------------------------

namespace {

// Sets the test-only debug bits and restores 0 when the scope ends.
class DecalDebugBitsGuard {
public:
    explicit DecalDebugBitsGuard(u32 bits) { pipe::forward::setDecalDebugBits(bits); }
    ~DecalDebugBitsGuard() { pipe::forward::setDecalDebugBits(0u); }
    DecalDebugBitsGuard(const DecalDebugBitsGuard&) = delete;
    DecalDebugBitsGuard& operator=(const DecalDebugBitsGuard&) = delete;
};

pipe::PipelineDesc computeDesc(const std::string& name) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    return d;
}

// The value of constant 29 (0xFFFFFFFF when absent).
u32 constant29(const pipe::PipelineDesc& d) {
    u32 bits = 0xFFFFFFFFu;
    for (u32 i = 0; i < d.constantCount; ++i)
        if (d.constants[i].index == 29) bits = d.constants[i].bits;
    return bits;
}

} // namespace

TEST_CASE("F16 40 T9: the normal-lerp and emission-guide bits reach constant 29 of the guides-kernel twin only") {
    const pipe::PipelineDesc guides = computeDesc("material_lighting_guides");
    const pipe::PipelineDesc resolve = computeDesc("visibility_lit_resolve");
    {
        const pipe::PipelineDesc plainGuides = pipe::forward::servedDesc(guides, FEATURE_UNION_DECALS);
        CHECK(constant29(plainGuides) == 1u);
        CHECK(constant29(pipe::forward::servedDesc(resolve, FEATURE_UNION_DECALS)) == 1u);
    }
    {
        const DecalDebugBitsGuard guard(DECALS_DEBUG_NORMAL_LERP);
        const pipe::PipelineDesc twin = pipe::forward::servedDesc(guides, FEATURE_UNION_DECALS);
        CHECK(twin.functions[0] == "phx_decal::material_lighting_guides");
        CHECK(constant29(twin) == 257u);
        CHECK(constant29(pipe::forward::servedDesc(resolve, FEATURE_UNION_DECALS)) == 1u);
    }
    {
        const DecalDebugBitsGuard guard(DECALS_DEBUG_EMISSION_GUIDE);
        const pipe::PipelineDesc twin = pipe::forward::servedDesc(guides, FEATURE_UNION_DECALS);
        CHECK(twin.functions[0] == "phx_decal::material_lighting_guides");
        CHECK(constant29(twin) == 1025u);
        CHECK(constant29(pipe::forward::servedDesc(resolve, FEATURE_UNION_DECALS)) == 1u);
    }
    CHECK(pipe::forward::decalDebugBits() == 0u);
    CHECK(constant29(pipe::forward::servedDesc(guides, FEATURE_UNION_DECALS)) == 1u);
}
