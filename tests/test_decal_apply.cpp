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

// ---- A2: the mask words and the row iteration ------------------------------------------------------------------------------------

namespace {

// An identity-box row with a colour channel only, colour (r, g, b, 1) and the opacity (w = opacity x 1).
GPUDecal colourRow(float r, float g, float b, float opacity) {
    GPUDecal d = identityRow(DECAL_CHANNEL_BASE_COLOR, 0.5f, 0.0f, 1.0f, opacity);
    d.baseColor[0] = r;
    d.baseColor[1] = g;
    d.baseColor[2] = b;
    return d;
}

// The expected blend of one channel, each product in its own statement (no contraction across statements).
float blendRef(float p, float d, float w) {
    const float k = 1.0f - w;
    const float keep = p * k;
    const float add = d * w;
    return keep + add;
}

DecalVec3 originPoint() {
    DecalVec3 p;
    p.x = 0.0f;
    p.y = 0.0f;
    p.z = 0.0f;
    return p;
}

DecalMaskPair maskOf(u32 lo, u32 hi) {
    DecalMaskPair m;
    m.lo = lo;
    m.hi = hi;
    return m;
}

const DecalSurface kStageGrey{0.5f, 0.5f, 0.5f, 0.8f, 0.0f, 1.0f};

} // namespace

TEST_CASE("F16 38b1: decalMaskAt reads tile ty * tilesX + tx of a 3 x 2 frame and answers {0, 0} beyond the grid") {
    // Six tiles of two words: tile (tx, ty) holds the words {0x(ty*3+tx+1)1, 0x(ty*3+tx+1)2}.
    const u32 masks[12] = {0x11u, 0x12u, 0x21u, 0x22u, 0x31u, 0x32u, 0x41u, 0x42u, 0x51u, 0x52u, 0x61u, 0x62u};
    struct Probe {
        u32 px, py, lo, hi;
    };
    const Probe probes[] = {{0, 0, 0x11u, 0x12u},   {15, 15, 0x11u, 0x12u}, {16, 0, 0x21u, 0x22u}, {47, 15, 0x31u, 0x32u},
                            {0, 16, 0x41u, 0x42u},  {16, 16, 0x51u, 0x52u}, {47, 31, 0x61u, 0x62u}, {48, 0, 0u, 0u},
                            {0, 32, 0u, 0u},        {48, 32, 0u, 0u},       {1000, 5, 0u, 0u}};
    for (const Probe& probe : probes) {
        CAPTURE(probe.px);
        CAPTURE(probe.py);
        const DecalMaskPair m = decalMaskAt(masks, 3u, 2u, probe.px, probe.py);
        CHECK(m.lo == probe.lo);
        CHECK(m.hi == probe.hi);
    }
}

TEST_CASE("F16 38b1: decalApplyConstant visits the rows of the mask in ascending bit order, bounded by count") {
    std::array<GPUDecal, 64> rows{};
    for (u32 i = 0; i < 64; ++i) rows[i] = colourRow(static_cast<float>(i + 1) / 64.0f, 0.25f, 0.5f, 0.5f); // all cover the origin
    const u32 order[5] = {0, 5, 31, 32, 63};
    const DecalMaskPair mask = maskOf((1u << 0) | (1u << 5) | (1u << 31), (1u << 0) | (1u << 31));

    // The expected colour channel of the nested blends in that order (w = 0.5), and in the reverse order as the control.
    float forward = kStageGrey.r;
    for (const u32 i : order) forward = blendRef(forward, static_cast<float>(i + 1) / 64.0f, 0.5f);
    float backward = kStageGrey.r;
    for (u32 k = 5; k > 0; --k) backward = blendRef(backward, static_cast<float>(order[k - 1] + 1) / 64.0f, 0.5f);
    CHECK(bitsOf(forward) != bitsOf(backward));

    const DecalApplyResult full = decalApplyConstant(rows.data(), 64u, mask, originPoint(), kStageGrey);
    CHECK(full.applied == 5u);
    CHECK(bitsOf(full.surface.r) == bitsOf(forward));
    CHECK(bitsOf(full.surface.r) != bitsOf(backward));

    // count 33 stops before row 63 (bit 31 of the high word): rows 0, 5, 31, 32.
    float firstFour = kStageGrey.r;
    for (u32 k = 0; k < 4; ++k) firstFour = blendRef(firstFour, static_cast<float>(order[k] + 1) / 64.0f, 0.5f);
    const DecalApplyResult limited = decalApplyConstant(rows.data(), 33u, mask, originPoint(), kStageGrey);
    CHECK(limited.applied == 4u);
    CHECK(bitsOf(limited.surface.r) == bitsOf(firstFour));

    // A set bit with an index >= count ends the loop: bits 0 and 5, count 3 -> row 0 only.
    const DecalApplyResult stopped = decalApplyConstant(rows.data(), 3u, maskOf((1u << 0) | (1u << 5), 0u), originPoint(), kStageGrey);
    CHECK(stopped.applied == 1u);
    CHECK(bitsOf(stopped.surface.r) == bitsOf(blendRef(kStageGrey.r, 1.0f / 64.0f, 0.5f)));

    // count 70 reads the same 64 rows as count 64 (DECAL_MAX bounds it).
    const DecalApplyResult beyond = decalApplyConstant(rows.data(), 70u, mask, originPoint(), kStageGrey);
    CHECK(beyond.applied == full.applied);
    CHECK(sameSurface(beyond.surface, full.surface));

    // The high word alone: bit 31 is row 63.
    const DecalApplyResult high = decalApplyConstant(rows.data(), 64u, maskOf(0u, 1u << 31), originPoint(), kStageGrey);
    CHECK(high.applied == 1u);
    CHECK(bitsOf(high.surface.r) == bitsOf(blendRef(kStageGrey.r, 1.0f, 0.5f)));

    // An empty mask applies nothing; a point outside every box applies nothing.
    const DecalApplyResult none = decalApplyConstant(rows.data(), 64u, maskOf(0u, 0u), originPoint(), kStageGrey);
    CHECK(none.applied == 0u);
    CHECK(sameSurface(none.surface, kStageGrey));
    DecalVec3 outside = originPoint();
    outside.x = 2.0f;
    const DecalApplyResult away = decalApplyConstant(rows.data(), 64u, mask, outside, kStageGrey);
    CHECK(away.applied == 0u);
    CHECK(sameSurface(away.surface, kStageGrey));
}

// ---- A3: table order ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: two overlapping colour rows blend in table order") {
    const GPUDecal red = colourRow(1.0f, 0.0f, 0.0f, 1.0f);   // w = 1
    const GPUDecal blue = colourRow(0.0f, 0.0f, 1.0f, 0.5f);  // w = 0.5
    const DecalMaskPair mask = maskOf(3u, 0u);
    const GPUDecal redFirst[2] = {red, blue};
    const GPUDecal blueFirst[2] = {blue, red};
    const DecalApplyResult a = decalApplyConstant(redFirst, 2u, mask, originPoint(), kStageGrey);
    CHECK(a.applied == 2u);
    CHECK(bitsOf(a.surface.r) == bitsOf(0.5f)); // 0.5 red + 0.5 blue, channel-wise
    CHECK(bitsOf(a.surface.g) == bitsOf(0.0f));
    CHECK(bitsOf(a.surface.b) == bitsOf(0.5f));
    const DecalApplyResult b = decalApplyConstant(blueFirst, 2u, mask, originPoint(), kStageGrey);
    CHECK(b.applied == 2u);
    CHECK(bitsOf(b.surface.r) == bitsOf(1.0f)); // pure red: the opaque row last
    CHECK(bitsOf(b.surface.g) == bitsOf(0.0f));
    CHECK(bitsOf(b.surface.b) == bitsOf(0.0f));
    CHECK_FALSE(sameSurface(a.surface, b.surface)); // control: the two orders differ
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
