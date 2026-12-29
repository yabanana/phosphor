// F16 ticket 38b1: constant decals in the base-module resolve and the guides kernel.  Portable doctests (no GPU): the shared blend maths
// of renderer/decal_apply.h and the decal bench rigs of the decal stage.  Every literal is typed from the ticket or the brief, never
// produced by the code under test.
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/camera.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "testbench/scenario_catalogue.h"
#include "support/decal_constant_path.h"
#include "support/decal_cases.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;
using phosphor::test::decal::sameSurface;
using phosphor::test::decal::parseArgs;
using phosphor::test::decal::aim;
using phosphor::test::decal::floatsOf;
using phosphor::test::decal::Rig;
using phosphor::test::decal::StandIn;
using phosphor::test::decal::View;
using phosphor::test::decal::viewOf;
using phosphor::test::decal::standIn;
using phosphor::test::decal::Ray;
using phosphor::test::decal::pixelRay;
using phosphor::test::decal::PlaneHit;
using phosphor::test::decal::nearestPlane;
using phosphor::test::decal::floatPoint;
using phosphor::test::decal::shaderBase;
using phosphor::test::decal::validInstanceCount;
using phosphor::test::decal::frozenBase;
using phosphor::test::decal::expectAccepted;
using phosphor::test::decal::tagOf;

namespace {

u32 bitsOf(float f) { return std::bit_cast<u32>(f); }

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
    const float one = 1.0f, texel = 1.0f, strength = 1.0f;
    const float matOcclusion = one + (texel - one) * strength; // mix(1, texel, strength)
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

TEST_CASE("F16 38b1: the decal bench lists the 66 names (38b1's 22 in order) and accepts the new ones") {
    const auto names = DecalValidation::scenarios();
    CHECK(names.size() == 66); // F16 tickets 38b2 / 42 / 38c / 39 / 41: the four feature rigs, decal-clip, 38c's two rigs, 39's seven and 41's eighteen follow; 40's twelve follow
    for (size_t i = 0; i < kExpectedNames.size() && i < names.size(); ++i) {
        CAPTURE(i);
        CHECK(names[i] == kExpectedNames[i]);
    }
    for (size_t i = 5; i < kExpectedNames.size(); ++i) {
        const std::string name(kExpectedNames[i]);
        CAPTURE(name);
        CHECK(DecalValidation::validScenario(name));
        CHECK(materialScenario(name).family == ScenarioFamily::Decal);
        CHECK_NOTHROW((void)DecalValidation(name));
        CHECK(DecalValidation::environmentRadiance(name) == 0.0f);
    }
}

// ---- rigs, cameras and rays (local copies of the helpers of tests/test_decal_mask.cpp) ------------------------------------------

namespace {

constexpr u32 kTilesX = 80; // 1280 / 16
constexpr u32 kTilesY = 45; // 720 / 16

// The analytic sphere of the equals rigs: centre (0, 1.2, 0), radius 0.5.  The nearest hit beyond the near plane.
bool hitSphere(const Ray& r, double& t) {
    const glm::dvec3 centre(0.0, 1.2, 0.0);
    const double radius = 0.5;
    const glm::dvec3 oc = r.origin - centre;
    const double a = glm::dot(r.dir, r.dir);
    const double b = 2.0 * glm::dot(r.dir, oc);
    const double c = glm::dot(oc, oc) - radius * radius;
    const double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return false;
    t = (-b - std::sqrt(disc)) / (2.0 * a);
    return t > 1.0;
}

GPUMaterial recordOf(const Rig& rig, const std::string& name) {
    const std::optional<u32> index = rig.scene.findMaterial(name);
    if (!index) throw std::logic_error("material not found in the rig: " + name);
    return rig.store.materials()[*index];
}

} // namespace

// ---- A4: the box test on decal-footprint's table -------------------------------------------------------------------------------------

namespace {

// The decal rows covering `p` (bit i = row i), by the table's own boxes.
u32 insideBits(const DecalTable& table, const glm::dvec3& p) {
    u32 bits = 0;
    const DecalVec3 point = floatPoint(p);
    for (size_t i = 0; i < table.rows.size(); ++i)
        if (decalInside(decalLocal(table.rows[i], point))) bits |= 1u << i;
    return bits;
}

} // namespace

TEST_CASE("F16 38b1: the footprint boxes contain their own centres, a point 0.7 m along D1's x axis and nothing 0.8 m along it") {
    Rig rig("decal-footprint");
    REQUIRE(rig.table.rows.size() == 3);
    // D1's x axis in the world: R_y(25 degrees) R_x(-90 degrees) applied to (1, 0, 0), typed from the ticket's constants.
    const glm::dquat d1Rotation = glm::angleAxis(glm::radians(25.0), glm::dvec3(0.0, 1.0, 0.0)) * glm::angleAxis(glm::radians(-90.0), glm::dvec3(1.0, 0.0, 0.0));
    const glm::dvec3 xAxis = d1Rotation * glm::dvec3(1.0, 0.0, 0.0);
    const glm::dvec3 d1Centre(0.3, 0.0, 0.4);
    CHECK(insideBits(rig.table, d1Centre) == 1u);
    CHECK(insideBits(rig.table, d1Centre + 0.7 * xAxis) == 1u); // half extent 0.75
    CHECK(insideBits(rig.table, d1Centre + 0.8 * xAxis) == 0u);
    CHECK(insideBits(rig.table, glm::dvec3(-1.5, 1.5, -2.0)) == 2u); // D2's centre: inside only D2
    CHECK(insideBits(rig.table, glm::dvec3(2.0, 0.2, -1.9)) == 4u);  // D3's centre: inside only D3
    CHECK(insideBits(rig.table, glm::dvec3(0.0, -50.0, 0.0)) == 0u);
    Rig away("decal-footprint-away");
    REQUIRE(away.table.rows.size() == 3);
    CHECK(insideBits(away.table, d1Centre) == 0u);
    CHECK(insideBits(away.table, glm::dvec3(-1.5, 1.5, -2.0)) == 0u);
    CHECK(insideBits(away.table, glm::dvec3(0.3, -50.0, 0.4)) == 1u); // control: D1 parked at (0, -50, 0) + its centre contains that point
}

// ---- A5: DEC-1 on the CPU --------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: decal-equals-material-restir and its -ref twin agree bit for bit on the sphere pixels (DEC-1 on the CPU)") {
    Rig a("decal-equals-material-restir");
    Rig b("decal-equals-material-restir-ref");
    REQUIRE(a.table.rows.size() == 1);
    REQUIRE(b.table.rows.size() == 1);
    const View v = viewOf(a.bench, 1280, 720);
    const StandIn sa = standIn(a.table.rows, v);
    const StandIn sb = standIn(b.table.rows, v);
    const DecalSurface baseA = shaderBase(recordOf(a, "decal-sphere"));
    const DecalSurface baseB = shaderBase(recordOf(b, "decal-sphere-ref"));
    u64 sphere = 0, notApplied = 0, paramsDiffer = 0, controlSame = 0, planeApplied = 0, twinApplied = 0;
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const Ray ray = pixelRay(v, x, y);
            double ts = 0.0;
            const bool onSphere = hitSphere(ray, ts);
            const PlaneHit plane = nearestPlane(ray);
            const bool sphereVisible = onSphere && (plane.plane == 0 || ts < plane.t);
            if (!sphereVisible && plane.plane == 0) continue;
            const DecalVec3 point = floatPoint(sphereVisible ? ray.origin + ts * ray.dir : plane.point);
            const DecalApplyResult ra = decalApplyConstant(a.table.rows.data(), 1u, decalMaskAt(sa.masks.data(), kTilesX, kTilesY, x, y), point, baseA);
            const DecalApplyResult rb = decalApplyConstant(b.table.rows.data(), 1u, decalMaskAt(sb.masks.data(), kTilesX, kTilesY, x, y), point, baseB);
            twinApplied += rb.applied != 0u ? 1u : 0u;
            if (sphereVisible) {
                ++sphere;
                notApplied += ra.applied != 1u ? 1u : 0u;
                paramsDiffer += sameSurface(ra.surface, baseB) ? 0u : 1u;
                controlSame += sameSurface(baseA, baseB) ? 1u : 0u;
            } else {
                planeApplied += ra.applied != 0u ? 1u : 0u;
            }
        }
    }
    MESSAGE("decal-equals-material-restir: " << sphere << " sphere pixels at 1280x720");
    CHECK(sphere > 0);
    CHECK(notApplied == 0);    // the decal covers every sphere pixel
    CHECK(paramsDiffer == 0);  // the blend equals the -ref material's parameters bit for bit
    CHECK(twinApplied == 0);   // the parked decal covers no pixel
    CHECK(planeApplied == 0);  // floor and wall are untouched
    CHECK(sb.counter == 0u);   // no tile carries a bit of the parked decal
    CHECK(sa.counter > 0u);
    // Control (the --decals off arm): A's base is not B's on any sphere pixel.
    CHECK(controlSame == 0);
}

// ---- A6: DEC-2 and DEC-3 on the CPU ------------------------------------------------------------------------------------------------------

namespace {

// The footprint rig's decals as the ticket types them (centre, size, rotation, channels, colour, roughness, metallic, occlusion).
struct RefDecal {
    glm::dvec3 centre, size;
    glm::dquat rotation;
    u32        channels;
    double     colour[3];
    double     roughness, metallic, occlusion;
};

std::array<RefDecal, 3> refDecals() {
    const glm::dvec3 up(0.0, 1.0, 0.0), right(1.0, 0.0, 0.0);
    const RefDecal d1{{0.3, 0.0, 0.4}, {1.5, 1.0, 0.6}, glm::angleAxis(glm::radians(25.0), up) * glm::angleAxis(glm::radians(-90.0), right), 29u, {0.1, 0.6, 0.9}, 0.2, 1.0, 0.5};
    const RefDecal d2{{-1.5, 1.5, -2.0}, {1.0, 1.0, 0.4}, glm::dquat(1.0, 0.0, 0.0, 0.0), 1u, {0.9, 0.8, 0.1}, 0.0, 0.0, 0.0};
    const RefDecal d3{{2.0, 0.2, -1.9}, {1.0, 1.0, 1.0}, glm::angleAxis(glm::radians(-45.0), right), 1u, {0.7, 0.1, 0.7}, 0.0, 0.0, 0.0};
    return {d1, d2, d3};
}

bool refInside(const RefDecal& d, const glm::dvec3& p, double extentScale) {
    const glm::dvec3 local = glm::inverse(d.rotation) * (p - d.centre);
    return std::abs(local.x) <= 0.5 * d.size.x * extentScale && std::abs(local.y) <= 0.5 * d.size.y * extentScale &&
           std::abs(local.z) <= 0.5 * d.size.z * extentScale;
}

// Every pixel of the 1280x720 view: the plane it shows, the float point and the reference coverage (bit k = decal k).
struct Analysis {
    std::vector<float> point; // 3 per pixel
    std::vector<u8>    plane; // 0 none, 1 floor, 2 wall
    std::vector<u8>    bits;
};

Analysis analyse(const View& v, double extentScale) {
    Analysis a;
    const size_t count = static_cast<size_t>(v.width) * v.height;
    a.point.assign(count * 3u, 0.0f);
    a.plane.assign(count, 0);
    a.bits.assign(count, 0);
    const std::array<RefDecal, 3> refs = refDecals();
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const PlaneHit hit = nearestPlane(pixelRay(v, x, y));
            if (hit.plane == 0) continue;
            const size_t index = static_cast<size_t>(y) * v.width + x;
            const size_t first = index * 3u;
            a.plane[index] = hit.plane;
            a.point[first] = static_cast<float>(hit.point.x);
            a.point[first + 1u] = static_cast<float>(hit.point.y);
            a.point[first + 2u] = static_cast<float>(hit.point.z);
            u8 bits = 0;
            for (size_t k = 0; k < refs.size(); ++k)
                if (refInside(refs[k], hit.point, extentScale)) bits = static_cast<u8>(bits | (1u << k));
            a.bits[index] = bits;
        }
    }
    return a;
}

// A pixel is BAND when any of its 8 neighbours shows another (plane, coverage) class.
bool isBand(const Analysis& a, const View& v, u32 x, u32 y) {
    const size_t index = static_cast<size_t>(y) * v.width + x;
    const int own = a.plane[index] * 8 + a.bits[index];
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = static_cast<int>(x) + dx, ny = static_cast<int>(y) + dy;
            if (nx < 0 || ny < 0 || nx >= static_cast<int>(v.width) || ny >= static_cast<int>(v.height)) continue;
            const size_t other = static_cast<size_t>(ny) * v.width + static_cast<size_t>(nx);
            if (a.plane[other] * 8 + a.bits[other] != own) return true;
        }
    }
    return false;
}

const View& footprintView() {
    static const View v = viewOf(DecalValidation("decal-footprint"), 1280, 720);
    return v;
}

// The reference analysis, once (the footprint, half, mirrored and away rigs share the geometry).
const Analysis& footprintAnalysis() {
    static const Analysis a = analyse(footprintView(), 1.0);
    return a;
}

// The grey surface of the stage material: base colour 0.5, roughness 0.8, metallic 0, occlusion 1 (the ticket's constants).
const DecalSurface& kStage = kStageGrey;

// The exact float surface a pixel covered by decal k (opacity 1) must have: the decal's channels, the stage grey elsewhere.
DecalSurface exactSurface(size_t k) {
    if (k == 0) return DecalSurface{0.1f, 0.6f, 0.9f, 0.2f, 1.0f, 0.5f};
    if (k == 1) return DecalSurface{0.9f, 0.8f, 0.1f, 0.8f, 0.0f, 1.0f};
    return DecalSurface{0.7f, 0.1f, 0.7f, 0.8f, 0.0f, 1.0f};
}

double halfValue(double stage, double decal) {
    const double k = 0.5;
    return stage * (1.0 - k) + decal * k;
}

// Per-pixel result of the check of one footprint rig.
struct FootprintResult {
    u64 pixels = 0, band = 0, mismatches = 0;
    std::array<u64, 3> covered{};
};

FootprintResult checkFootprint(const Rig& rig, const Analysis& a, const View& v, bool half) {
    FootprintResult out;
    const StandIn s = standIn(rig.table.rows, v);
    const std::array<RefDecal, 3> refs = refDecals();
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const size_t index = static_cast<size_t>(y) * v.width + x;
            if (a.plane[index] == 0) continue;
            if (isBand(a, v, x, y)) {
                ++out.band;
                continue;
            }
            ++out.pixels;
            const size_t first = index * 3u;
            DecalVec3 point;
            point.x = a.point[first];
            point.y = a.point[first + 1u];
            point.z = a.point[first + 2u];
            const DecalApplyResult r = decalApplyConstant(rig.table.rows.data(), static_cast<u32>(rig.table.rows.size()),
                                                          decalMaskAt(s.masks.data(), kTilesX, kTilesY, x, y), point, kStage);
            const u8 bits = a.bits[index];
            if (bits == 0) {
                out.mismatches += (r.applied != 0u || !sameSurface(r.surface, kStage)) ? 1u : 0u;
                continue;
            }
            if (std::popcount(static_cast<unsigned>(bits)) != 1 || r.applied != 1u) {
                ++out.mismatches;
                continue;
            }
            const size_t k = static_cast<size_t>(std::countr_zero(static_cast<unsigned>(bits)));
            ++out.covered[k];
            if (!half) {
                out.mismatches += sameSurface(r.surface, exactSurface(k)) ? 0u : 1u;
            } else {
                const RefDecal& d = refs[k];
                const bool colour = (d.channels & 1u) != 0u, all = d.channels == 29u;
                const double expected[6] = {halfValue(0.5, colour ? d.colour[0] : 0.5), halfValue(0.5, colour ? d.colour[1] : 0.5),
                                            halfValue(0.5, colour ? d.colour[2] : 0.5), halfValue(0.8, all ? d.roughness : 0.8),
                                            halfValue(0.0, all ? d.metallic : 0.0),     halfValue(1.0, all ? d.occlusion : 1.0)};
                const float got[6] = {r.surface.r, r.surface.g, r.surface.b, r.surface.roughness, r.surface.metallic, r.surface.occlusion};
                bool ok = true;
                for (size_t c = 0; c < 6; ++c) ok = ok && std::abs(static_cast<double>(got[c]) - expected[c]) <= 0.0009765625;
                out.mismatches += ok ? 0u : 1u;
            }
        }
    }
    return out;
}

} // namespace

TEST_CASE("F16 38b1: decal-footprint on the CPU, exact inside the footprint minus the band (DEC-2 at opacity 1)") {
    Rig rig("decal-footprint");
    REQUIRE(rig.table.rows.size() == 3);
    const FootprintResult r = checkFootprint(rig, footprintAnalysis(), footprintView(), false);
    MESSAGE("decal-footprint non-band footprint pixels: D1 " << r.covered[0] << " D2 " << r.covered[1] << " D3 " << r.covered[2] << ", band " << r.band
                                                            << ", other non-band " << r.pixels);
    CHECK(r.mismatches == 0);
    CHECK(r.covered[0] > 0);
    CHECK(r.covered[1] > 0);
    CHECK(r.covered[2] > 0);
    // Control (DEC-2's): the reference with every half extent x 1.05 disagrees with the stand-in on non-band pixels (the rim).
    const View& v = footprintView();
    const Analysis& exact = footprintAnalysis();
    const Analysis scaled = analyse(v, 1.05);
    const StandIn s = standIn(rig.table.rows, v);
    u64 disagree = 0;
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const size_t index = static_cast<size_t>(y) * v.width + x;
            if (exact.plane[index] == 0 || isBand(exact, v, x, y)) continue;
            const size_t first = index * 3u;
            DecalVec3 point;
            point.x = exact.point[first];
            point.y = exact.point[first + 1u];
            point.z = exact.point[first + 2u];
            const DecalApplyResult res = decalApplyConstant(rig.table.rows.data(), 3u, decalMaskAt(s.masks.data(), kTilesX, kTilesY, x, y), point, kStage);
            const u8 standBits = res.applied != 0u ? exact.bits[index] : static_cast<u8>(0);
            disagree += scaled.bits[index] != standBits ? 1u : 0u;
        }
    }
    MESSAGE("decal-footprint control (extents x 1.05): " << disagree << " non-band pixels disagree");
    CHECK(disagree > 0);
}

TEST_CASE("F16 38b1: decal-footprint-half, within 2^-10 of the double reference") {
    Rig rig("decal-footprint-half");
    REQUIRE(rig.table.rows.size() == 3);
    const FootprintResult r = checkFootprint(rig, footprintAnalysis(), footprintView(), true);
    MESSAGE("decal-footprint-half non-band footprint pixels: D1 " << r.covered[0] << " D2 " << r.covered[1] << " D3 " << r.covered[2] << ", band " << r.band);
    CHECK(r.mismatches == 0);
    CHECK(r.covered[0] > 0);
    CHECK(r.covered[1] > 0);
    CHECK(r.covered[2] > 0);
}

TEST_CASE("F16 38b1: decal-footprint-away covers no pixel and no tile (DEC-3 on the CPU)") {
    Rig rig("decal-footprint-away");
    REQUIRE(rig.table.rows.size() == 3);
    const View& v = footprintView();
    const Analysis& a = footprintAnalysis();
    const StandIn s = standIn(rig.table.rows, v);
    CHECK(s.counter == 0u);
    u64 touched = 0, planes = 0;
    for (u32 y = 0; y < v.height; ++y) {
        for (u32 x = 0; x < v.width; ++x) {
            const size_t index = static_cast<size_t>(y) * v.width + x;
            if (a.plane[index] == 0) continue;
            ++planes;
            const size_t first = index * 3u;
            DecalVec3 point;
            point.x = a.point[first];
            point.y = a.point[first + 1u];
            point.z = a.point[first + 2u];
            const DecalApplyResult r = decalApplyConstant(rig.table.rows.data(), 3u, decalMaskAt(s.masks.data(), kTilesX, kTilesY, x, y), point, kStage);
            touched += (r.applied != 0u || !sameSurface(r.surface, kStage)) ? 1u : 0u;
        }
    }
    CHECK(planes > 0);
    CHECK(touched == 0);
}

TEST_CASE("F16 38b1: decal-footprint-mirrored has the footprint's rows and a mirrored floor, and the footprint check holds") {
    Rig plain("decal-footprint");
    Rig mirrored("decal-footprint-mirrored");
    REQUIRE(plain.table.rows.size() == 3);
    REQUIRE(mirrored.table.rows.size() == 3);
    CHECK(std::memcmp(plain.table.rows.data(), mirrored.table.rows.data(), 3 * sizeof(GPUDecal)) == 0);
    u32 mirroredSlots = 0, plainSlots = 0;
    for (const GPUInstance& i : mirrored.store.instances()) {
        if ((i.flags & INSTANCE_FLAG_VALID) == 0u) continue;
        if ((i.flags & INSTANCE_FLAG_MIRRORED) != 0u) {
            ++mirroredSlots;
            CHECK(i.modelMatrix[0] == -1.0f); // the floor: scale (-1, 1, 1), at the origin
            CHECK(i.modelMatrix[13] == 0.0f);
        }
    }
    for (const GPUInstance& i : plain.store.instances()) plainSlots += ((i.flags & INSTANCE_FLAG_VALID) != 0u && (i.flags & INSTANCE_FLAG_MIRRORED) != 0u) ? 1u : 0u;
    CHECK(mirroredSlots == 1);
    CHECK(plainSlots == 0);
    const FootprintResult r = checkFootprint(mirrored, footprintAnalysis(), footprintView(), false);
    CHECK(r.mismatches == 0);
    CHECK(r.covered[0] > 0);
}

// ---- A7: decal-appear ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: decal-appear has no row for 60 updates, then the footprint's three rows") {
    Rig appear("decal-appear");
    Rig footprint("decal-footprint");
    REQUIRE(footprint.table.rows.size() == 3);
    CHECK(appear.table.rows.empty());
    appear.update(60);
    CHECK(appear.table.rows.empty());
    appear.update(1);
    REQUIRE(appear.table.rows.size() == 3);
    CHECK(std::memcmp(appear.table.rows.data(), footprint.table.rows.data(), 3 * sizeof(GPUDecal)) == 0);
    appear.update(39); // 100 calls in all
    CHECK(appear.table.rows.size() == 3);
    CHECK(appear.bench.decals().size() == 3);
}

// ---- A8: the bench through the real store, the launcher ------------------------------------------------------------------------------

namespace {

struct RigFlags {
    std::string_view name;
    bool             sphere, ref, point, mirrored;
};

constexpr std::array<RigFlags, 17> kRigFlags{{
    {"decal-equals-material-unlit", true, false, false, false},
    {"decal-equals-material-unlit-ref", true, true, false, false},
    {"decal-equals-material-clustered", true, false, false, false},
    {"decal-equals-material-clustered-ref", true, true, false, false},
    {"decal-equals-material-restir", true, false, false, false},
    {"decal-equals-material-restir-ref", true, true, false, false},
    {"decal-equals-material-ddgi", true, false, true, false},
    {"decal-equals-material-ddgi-ref", true, true, true, false},
    {"decal-equals-material-rtrefl", true, false, true, false},
    {"decal-equals-material-rtrefl-ref", true, true, true, false},
    {"decal-footprint", false, false, false, false},
    {"decal-footprint-half", false, false, false, false},
    {"decal-footprint-mirrored", false, false, false, true},
    {"decal-footprint-away", false, false, false, false},
    {"decal-footprint-unlit", false, false, false, false},
    {"decal-footprint-away-unlit", false, false, false, false},
    {"decal-appear", false, false, false, false},
}};

} // namespace

TEST_CASE("F16 38b1: the spec flags and the scene of every stage rig, through the real store") {
    for (const RigFlags& f : kRigFlags) {
        const std::string name(f.name);
        CAPTURE(name);
        const DecalScenarioSpec spec = DecalValidation::spec(name);
        CHECK(spec.stage);
        CHECK(spec.sphere == f.sphere);
        CHECK(spec.sphereDecalParameters == f.ref);
        CHECK(spec.pointLight == f.point);
        CHECK(spec.mirroredFloor == f.mirrored);
        CHECK(spec.cameraPosition == glm::vec3(0.0f, 2.5f, 4.0f));
        CHECK(spec.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
        CHECK(spec.environment == 0.0f);
        Rig rig(name);
        CHECK(validInstanceCount(rig.store) == (f.sphere ? 3u : 2u));
        std::vector<GPULight> lights;
        extractLights(rig.ecs, lights);
        u32 directional = 0, points = 0;
        for (const GPULight& l : lights) {
            directional += l.type == 0u ? 1u : 0u;
            points += l.type == 1u ? 1u : 0u;
            if (l.type == 0u) {
                // The light travels along normalize(-0.4, -1.0, -0.3) (L = -direction).
                const glm::vec3 expected = glm::normalize(glm::vec3(-0.4f, -1.0f, -0.3f));
                CHECK(std::abs(l.direction[0] - expected.x) <= 1e-6f);
                CHECK(std::abs(l.direction[1] - expected.y) <= 1e-6f);
                CHECK(std::abs(l.direction[2] - expected.z) <= 1e-6f);
                CHECK(l.intensity == 3.0f);
            } else {
                CHECK(l.position[0] == 1.5f);
                CHECK(l.position[1] == 2.0f);
                CHECK(l.position[2] == 1.0f);
                CHECK(l.intensity == 20.0f);
                CHECK(l.range == 10.0f);
            }
        }
        CHECK(directional == 1);
        CHECK(points == (f.point ? 1u : 0u));
        CHECK(lights.size() == (f.point ? 2u : 1u));
        if (f.ref) {
            const GPUMaterial m = recordOf(rig, "decal-sphere-ref");
            CHECK(m.baseColor[0] == 0.8f);
            CHECK(m.baseColor[1] == 0.2f);
            CHECK(m.baseColor[2] == 0.1f);
            CHECK(m.baseColor[3] == 1.0f);
            CHECK(m.roughness == 0.35f);
            CHECK(m.metallic == 0.0f);
            CHECK(m.occlusionStrength == 1.0f);
        }
        // decal-appear creates its decals at the 61st update: none exist after setup (A7 covers the rest).
        const size_t expectedRows = f.name == "decal-appear" ? 0u : (f.sphere ? 1u : 3u);
        CHECK(rig.table.rows.size() == expectedRows);
        CHECK(spec.appearAtUpdate == (f.name == "decal-appear" ? 60 : -1));
    }
}

namespace {

std::vector<std::string> modeArgs(char mode) {
    const std::vector<std::string> off = {"--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    std::vector<std::string> args;
    if (mode == 'U') {
        args = {"--rt", "off"};
        args.insert(args.end(), off.begin(), off.end());
        return args;
    }
    args = {"--rt", "on", "--shadows", "rt", "--lighting", mode == 'C' ? "clustered" : "restir", "--gi", mode == 'D' ? "ddgi" : "off", "--reflections",
            mode == 'X' ? "rt" : "off", "--ao", mode == 'X' ? "rtao" : "off", "--lighting-denoise", mode == 'X' ? "custom" : "off"};
    return args;
}

std::vector<std::string> captureTail(const std::string& signal, u32 frame, bool exportReference) {
    std::vector<std::string> tail = {"--capture-linear", "out/capture.pfm", "--capture-linear-frame", std::to_string(frame), "--capture-linear-signal", signal};
    if (exportReference) {
        tail.push_back("--export-reference");
        tail.push_back("out/snapshot");
        tail.push_back("--export-reference-frame");
        tail.push_back(std::to_string(frame));
    }
    tail.push_back("--report");
    tail.push_back("out/report.json");
    return tail;
}

std::vector<std::string> frozenCommand(const std::string& scenario, char mode, const std::string& signal, u32 frame, bool exportReference,
                                       const std::vector<std::string>& extra) {
    std::vector<std::string> a = frozenBase(scenario);
    const std::vector<std::string> m = modeArgs(mode);
    a.insert(a.end(), m.begin(), m.end());
    // An extra replaces the same option in place, else it is appended.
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
    const std::vector<std::string> tail = captureTail(signal, frame, exportReference);
    a.insert(a.end(), tail.begin(), tail.end());
    return a;
}

std::string suffixOf(char mode) {
    switch (mode) {
        case 'U': return "unlit";
        case 'C': return "clustered";
        case 'R': return "restir";
        case 'D': return "ddgi";
        default: return "rtrefl";
    }
}

std::string equalsName(char mode, bool ref) {
    std::string name = "decal-equals-material-";
    name += suffixOf(mode);
    if (ref) name += "-ref";
    return name;
}

} // namespace

TEST_CASE("F16 38b1: the launcher accepts every command of the runner side (the pairs, the footprint rigs, appear, the extras)") {
    // The equals pairs: HDR in U, C, R; the four guides in C, R, D, X; `direct` in D and X.
    for (const char mode : {'U', 'C', 'R', 'D', 'X'}) {
        for (const bool ref : {false, true}) {
            const std::string name = equalsName(mode, ref);
            std::vector<std::string> signals = {"hdr"};
            if (mode != 'U') signals.insert(signals.end(), {"guide-albedo", "guide-normal", "guide-material", "guide-emission"});
            if (mode == 'D' || mode == 'X') signals.push_back("direct");
            for (const std::string& signal : signals) expectAccepted(frozenCommand(name, mode, signal, 127, false, {}), tagOf(name, signal));
        }
    }
    // The footprint rigs: R, C, D, X with the guides, resolve-normal and reactive; the reference export on the DEC-2 rig.
    for (const char* name : {"decal-footprint", "decal-footprint-half", "decal-footprint-mirrored", "decal-footprint-away"}) {
        for (const char mode : {'R', 'C', 'D', 'X'}) {
            for (const char* signal : {"guide-albedo", "guide-normal", "guide-material", "guide-emission", "resolve-normal", "reactive", "hdr"}) {
                std::string label = tagOf(name, std::string_view(&mode, 1));
                label = tagOf(label, signal);
                expectAccepted(frozenCommand(name, mode, signal, 127, std::string(name) == "decal-footprint" && mode == 'R', {}), label);
            }
        }
    }
    // The unlit rigs: HDR, reactive and the resolve normal in U; a guide capture is refused there (03's rule: the control).
    for (const char* name : {"decal-footprint-unlit", "decal-footprint-away-unlit"}) {
        for (const char* signal : {"hdr", "reactive", "resolve-normal"}) expectAccepted(frozenCommand(name, 'U', signal, 127, false, {}), tagOf(name, signal));
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs(frozenCommand(name, 'U', "guide-albedo", 127, false, {}), o, error));
    }
    // decal-appear (R): frames 59 and 60, in guide-albedo and hdr, with its `--decals off` twin.
    for (const u32 frame : {59u, 60u}) {
        for (const char* signal : {"guide-albedo", "hdr"}) {
            expectAccepted(frozenCommand("decal-appear", 'R', signal, frame, false, {}), tagOf("decal-appear", signal));
            expectAccepted(frozenCommand("decal-appear", 'R', signal, frame, false, {"--decals", "off"}), tagOf("decal-appear off", signal));
        }
    }
    // The extras.
    expectAccepted(frozenCommand("decal-equals-material-restir", 'R', "hdr", 127, false, {"--decals", "off"}), "decals off");
    for (const char mode : {'C', 'R', 'D', 'X'})
        expectAccepted(frozenCommand(equalsName(mode, false), mode, "guide-albedo", 127, false, {"--debug-decals-corrupt", "after-guides"}),
                       tagOf("after-guides", std::string_view(&mode, 1)));
    expectAccepted(frozenCommand("decal-equals-material-restir", 'R', "hdr", 127, false, {"--force-family", "apple9"}), "apple9 restir");
    expectAccepted(frozenCommand("decal-footprint", 'R', "guide-albedo", 127, false, {"--force-family", "apple9"}), "apple9 footprint");
    expectAccepted(frozenCommand("decal-equals-material-unlit", 'U', "hdr", 127, false, {"--force-family", "apple9"}), "apple9 unlit");
    expectAccepted(frozenCommand("decal-equals-material-unlit", 'U', "hdr", 127, false, {"--post", "--upscaler", "temporal"}), "temporal");
    expectAccepted(frozenCommand("decal-footprint-unlit", 'U', "hdr", 127, false, {"--tile-resolve"}), "tile resolve");
    expectAccepted(frozenCommand("decal-footprint-unlit", 'U', "hdr", 127, false, {"--adaptive-shading"}), "adaptive shading");
    expectAccepted(frozenCommand("decal-equals-material-restir", 'R', "hdr", 127, false, {"--atmosphere", "on", "--fog", "on", "--clouds", "on"}), "atmosphere");
    expectAccepted(frozenCommand("decal-footprint", 'R', "guide-albedo", 127, false, {"--debug-async-compute"}), "async compute");
    expectAccepted(frozenCommand("decal-footprint", 'R', "guide-albedo", 127, false, {"--debug-graph-transients"}), "graph transients");
    for (const char* name : {"decal-footprint", "decal-footprint-away"})
        expectAccepted(frozenCommand(name, 'R', "guide-albedo", 127, false, {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}), "meshlet overflow");
    // The control: the after-guides corruption with --decals off is refused (03's rule).
    {
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs(frozenCommand("decal-equals-material-restir", 'R', "hdr", 127, false, {"--decals", "off", "--debug-decals-corrupt", "after-guides"}), o, error));
        CHECK(error.find("--decals off") != std::string::npos);
    }
    // The readiness commands of the ticket (without --pipeline-sync, with a sequence capture).
    {
        std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "decal-appear", "--render-path", "visibility",
                                      "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections",
                                      "off", "--ao", "off", "--lighting-denoise", "off", "--resolution", "1280x720", "--frames", "80", "--warmup", "0",
                                      "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync", "--no-pipeline-archive", "--offscreen",
                                      "--capture-linear-sequence", "out/appear-guide", "--capture-linear-signal", "guide-albedo", "--report", "out/report.json"};
        expectAccepted(a, "readiness guide-albedo");
        a[a.size() - 3] = "hdr";
        expectAccepted(a, "readiness hdr");
    }
}
