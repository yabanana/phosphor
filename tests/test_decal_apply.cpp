// F16 ticket 38b1: constant decals in the base-module resolve and the guides kernel.  Portable doctests (no GPU): the shared blend maths
// of renderer/decal_apply.h and the decal bench rigs of the decal stage.  Every literal is typed from the ticket or the brief, never
// produced by the code under test.
#include "core/launch_options_f16.h"
#include "renderer/decal_apply.h"
#include "renderer/gpu_types.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>
#include <string_view>

using namespace phosphor;

namespace {

u32 bitsOf(float f) { return std::bit_cast<u32>(f); }

bool sameSurface(const DecalSurface& a, const DecalSurface& b) { return std::memcmp(&a, &b, sizeof(DecalSurface)) == 0; }

// A decal row with the identity box (decal space = world space, the box is [-0.5, 0.5]^3), one colour, the given parameters.
GPUDecal identityRow(u32 flags, float roughness, float metallic, float occlusion, float opacity) {
    GPUDecal d{};
    d.worldToDecal[0] = 1.0f;
    d.worldToDecal[5] = 1.0f;
    d.worldToDecal[10] = 1.0f;
    d.baseColor[0] = 0.8f;
    d.baseColor[1] = 0.2f;
    d.baseColor[2] = 0.1f;
    d.baseColor[3] = 1.0f;
    d.roughness = roughness;
    d.metallic = metallic;
    d.occlusion = occlusion;
    d.opacity = opacity;
    d.flags = flags;
    d.instanceSlot = 0xFFFFFFFFu;
    return d;
}

constexpr u32 kAllChannels = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION;

} // namespace

// ---- A1: the blend of one row -------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: decalBlendRow at w = 1 is the material path bit for bit (DEC-1 on the CPU)") {
    const DecalSurface base{0.5f, 0.5f, 0.5f, 0.8f, 0.0f, 1.0f};
    const GPUDecal row = identityRow(29u, 0.35f, 0.0f, 1.0f, 1.0f);
    CHECK(kAllChannels == 29u);
    const DecalSurface out = decalBlendRow(row, base);
    CHECK(bitsOf(out.r) == bitsOf(0.8f));
    CHECK(bitsOf(out.g) == bitsOf(0.2f));
    CHECK(bitsOf(out.b) == bitsOf(0.1f));
    CHECK(bitsOf(out.roughness) == bitsOf(0.35f));
    CHECK(bitsOf(out.metallic) == bitsOf(0.0f));
    CHECK(bitsOf(out.occlusion) == bitsOf(1.0f));

    // The material path of the -ref sphere (material_shading.h:747, 762-764): factor x texel 1.0, clamp, saturate, mix(1, texel, strength).
    const float matR = 0.8f * 1.0f, matG = 0.2f * 1.0f, matB = 0.1f * 1.0f;
    const float matRoughness = std::fmin(std::fmax(0.35f * 1.0f, 0.04f), 1.0f);
    const float matMetallic = std::fmin(std::fmax(0.0f * 1.0f, 0.0f), 1.0f);
    const float matOcclusion = 1.0f + (1.0f - 1.0f) * 1.0f;
    CHECK(bitsOf(out.r) == bitsOf(matR));
    CHECK(bitsOf(out.g) == bitsOf(matG));
    CHECK(bitsOf(out.b) == bitsOf(matB));
    CHECK(bitsOf(out.roughness) == bitsOf(matRoughness));
    CHECK(bitsOf(out.metallic) == bitsOf(matMetallic));
    CHECK(bitsOf(out.occlusion) == bitsOf(matOcclusion));
}

TEST_CASE("F16 38b1: decalBlendRow at opacity 0.5, the clamps and the channel bits") {
    const DecalSurface base{0.5f, 0.5f, 0.5f, 0.8f, 0.0f, 1.0f};
    {
        const GPUDecal row = identityRow(29u, 0.35f, 0.0f, 1.0f, 0.5f);
        const DecalSurface out = decalBlendRow(row, base);
        const float keep = 0.5f * 0.5f; // base x (1 - w)
        const float add = 0.8f * 0.5f;  // decal x w
        const float expected = keep + add;
        CHECK(bitsOf(out.r) == bitsOf(expected));
    }
    {
        const GPUDecal low = identityRow(DECAL_CHANNEL_ROUGHNESS, 0.0f, 0.0f, 1.0f, 1.0f);
        CHECK(bitsOf(decalBlendRow(low, base).roughness) == bitsOf(0.04f));
        const GPUDecal high = identityRow(DECAL_CHANNEL_ROUGHNESS, 2.0f, 0.0f, 1.0f, 1.0f);
        CHECK(bitsOf(decalBlendRow(high, base).roughness) == bitsOf(1.0f));
        const GPUDecal below = identityRow(DECAL_CHANNEL_METALLIC, 0.5f, -1.0f, 1.0f, 1.0f);
        CHECK(bitsOf(decalBlendRow(below, base).metallic) == bitsOf(0.0f));
        const GPUDecal above = identityRow(DECAL_CHANNEL_METALLIC, 0.5f, 3.0f, 1.0f, 1.0f);
        CHECK(bitsOf(decalBlendRow(above, base).metallic) == bitsOf(1.0f));
        const GPUDecal half = identityRow(DECAL_CHANNEL_OCCLUSION, 0.5f, 0.0f, 0.5f, 1.0f);
        CHECK(bitsOf(decalBlendRow(half, base).occlusion) == bitsOf(0.5f));
    }
    // Each channel bit alone changes only its own field (a row whose parameters all differ from the base).
    const GPUDecal distinct = identityRow(0u, 0.35f, 0.7f, 0.3f, 1.0f);
    const u32 bits[4] = {DECAL_CHANNEL_BASE_COLOR, DECAL_CHANNEL_ROUGHNESS, DECAL_CHANNEL_METALLIC, DECAL_CHANNEL_OCCLUSION};
    for (u32 which = 0; which < 4; ++which) {
        CAPTURE(which);
        GPUDecal row = distinct;
        row.flags = bits[which];
        const DecalSurface out = decalBlendRow(row, base);
        const bool colourChanged = bitsOf(out.r) != bitsOf(base.r) && bitsOf(out.g) != bitsOf(base.g) && bitsOf(out.b) != bitsOf(base.b);
        const bool colourSame = bitsOf(out.r) == bitsOf(base.r) && bitsOf(out.g) == bitsOf(base.g) && bitsOf(out.b) == bitsOf(base.b);
        CHECK((which == 0 ? colourChanged : colourSame));
        CHECK((bitsOf(out.roughness) != bitsOf(base.roughness)) == (which == 1));
        CHECK((bitsOf(out.metallic) != bitsOf(base.metallic)) == (which == 2));
        CHECK((bitsOf(out.occlusion) != bitsOf(base.occlusion)) == (which == 3));
    }
    // A row with the normal and emission channels only is skipped by decalApplyConstant: applied 0, the surface bit-identical.
    const GPUDecal skipped = identityRow(DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_EMISSION, 0.35f, 0.7f, 0.3f, 1.0f);
    DecalMaskPair mask;
    mask.lo = 1u;
    mask.hi = 0u;
    DecalVec3 origin;
    origin.x = 0.0f;
    origin.y = 0.0f;
    origin.z = 0.0f;
    const DecalApplyResult r = decalApplyConstant(&skipped, 1u, mask, origin, base);
    CHECK(r.applied == 0u);
    CHECK(sameSurface(r.surface, base));
    // Control: a row with a colour channel does apply at the same point.
    const GPUDecal applied = identityRow(DECAL_CHANNEL_BASE_COLOR, 0.35f, 0.7f, 0.3f, 1.0f);
    const DecalApplyResult a = decalApplyConstant(&applied, 1u, mask, origin, base);
    CHECK(a.applied == 1u);
    CHECK_FALSE(sameSurface(a.surface, base));
}

TEST_CASE("F16 38b1: the mix form p + (d - p) w is not exact at w = 1 (control of the blend)") {
    // The blend is p x (1 - w) + d x w; the mix form would differ from d for some base in [0, 1] at w = 1.
    const float targets[7] = {0.8f, 0.2f, 0.1f, 0.35f, 0.3f, 0.7f, 0.9f};
    u32 differing = 0;
    for (u32 i = 0; i <= 64; ++i) {
        const float p = static_cast<float>(i) / 64.0f;
        for (const float d : targets) {
            const float step = (d - p) * 1.0f;
            const float mixed = p + step;
            differing += bitsOf(mixed) != bitsOf(d) ? 1u : 0u;
        }
    }
    MESSAGE("mix form differs from d at w = 1 for " << differing << " of 455 (p, d) pairs");
    REQUIRE(differing > 0);
}

// ---- A8 (red part): the bench names ------------------------------------------------------------------------------------------------

namespace {

constexpr std::array<std::string_view, 22> kExpectedNames{"decal-mask-64",
                                                          "decal-mask-near",
                                                          "decal-mask-behind",
                                                          "decal-mask-appear",
                                                          "cost-decals",
                                                          "decal-equals-material-unlit",
                                                          "decal-equals-material-unlit-ref",
                                                          "decal-equals-material-clustered",
                                                          "decal-equals-material-clustered-ref",
                                                          "decal-equals-material-restir",
                                                          "decal-equals-material-restir-ref",
                                                          "decal-equals-material-ddgi",
                                                          "decal-equals-material-ddgi-ref",
                                                          "decal-equals-material-rtrefl",
                                                          "decal-equals-material-rtrefl-ref",
                                                          "decal-footprint",
                                                          "decal-footprint-half",
                                                          "decal-footprint-mirrored",
                                                          "decal-footprint-away",
                                                          "decal-footprint-unlit",
                                                          "decal-footprint-away-unlit",
                                                          "decal-appear"};

} // namespace

TEST_CASE("F16 38b1: the decal bench lists the 22 names in order and accepts the new ones") {
    const auto names = DecalValidation::scenarios();
    CHECK(names.size() == 22);
    for (size_t i = 0; i < kExpectedNames.size() && i < names.size(); ++i) {
        CAPTURE(i);
        CHECK(names[i] == kExpectedNames[i]);
    }
    for (size_t i = 5; i < kExpectedNames.size(); ++i) {
        const std::string name(kExpectedNames[i]);
        CAPTURE(name);
        CHECK(DecalValidation::validScenario(name));
        CHECK(isDecalBenchScenario(name));
        CHECK_NOTHROW((void)DecalValidation(name));
        CHECK(DecalValidation::environmentRadiance(name) == 0.0f);
    }
}
