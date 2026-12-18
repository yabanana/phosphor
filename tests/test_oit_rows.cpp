// F16 ticket 09b part A: the blending-array row insertion (src/renderer/oit_rows.h, the code shaders/transparency_draw.metal compiles).
// H1 the half-rounding model, R1-R7 the insertion (empty rows, equal depth, sort, the merge beyond four, signed zero, contraction),
// V1 the fragment of transparency_unlit_fs emulated statement for statement, P1 the order-independence property, O1-O3 the OIT-1 /
// OIT-2 / OIT-3 previews through the real 04 rigs.  Every expected value is typed from the ticket, decisions 01 / 02 / 12 or the brief
// (.scratch/f16/briefs/09b.md); none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_composite_math.h"
#include "renderer/oit_rows.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

u32 bitsOf(float v) { return std::bit_cast<u32>(v); }

// The model of MSL's half(x): round to nearest even, the result as a float.
float toHalf(float x) {
    const u32 bits   = std::bit_cast<u32>(x);
    const u32 sign   = bits & 0x80000000u;
    const float a    = std::bit_cast<float>(bits & 0x7FFFFFFFu);
    if (!(a < std::numeric_limits<float>::infinity())) return x;
    if (a >= 65520.0f) return std::bit_cast<float>(sign | 0x7F800000u);
    const int e   = a == 0.0f ? -14 : std::max(-14, std::ilogb(a));
    const float q = std::ldexp(1.0f, e - 10);
    const float r = std::nearbyint(a / q) * q;
    return std::bit_cast<float>(sign | std::bit_cast<u32>(r));
}

OitRow row(float r, float g, float b, float t, float z) { return OitRow{r, g, b, t, z}; }

OitRows emptyRows() { return OitRows{oitEmptyRow(), oitEmptyRow(), oitEmptyRow(), oitEmptyRow()}; }

void checkRow(const OitRow& got, const OitRow& want) {
    CHECK(got.r == want.r);
    CHECK(got.g == want.g);
    CHECK(got.b == want.b);
    CHECK(got.t == want.t);
    CHECK(got.z == want.z);
}

// The fragments inserted in the given order into four empty rows.
OitRows insertAll(const std::vector<OitRow>& fragments, const std::vector<size_t>& order) {
    OitRows rows = emptyRows();
    for (const size_t i : order) rows = oitInsert(rows, fragments[i]);
    return rows;
}

std::vector<size_t> identityOrder(size_t n) {
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    return order;
}

// The fragment transparency_unlit_fs, statement for statement, without a texture (both texels are 1).
struct Kept {
    bool kept;
    OitRow row;
};

Kept unlitRow(const GPUMaterial& m, bool frontFacing, u32 mirrored, float z) {
    const bool front = frontFacing != (mirrored != 0u);
    if ((m.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u && !front) return Kept{false, oitEmptyRow()};
    const float a = std::clamp(m.baseColor[3] * 1.0f, 0.0f, 1.0f);
    if (a == 0.0f) return Kept{false, oitEmptyRow()};
    const float c0 = m.emissive[0] * 1.0f;
    const float c1 = m.emissive[1] * 1.0f;
    const float c2 = m.emissive[2] * 1.0f;
    return Kept{true, OitRow{toHalf(a * c0), toHalf(a * c1), toHalf(a * c2), toHalf(1.0f - a), z}};
}

GPUMaterial makeMaterial(u32 flags, float r, float g, float b, float alpha) {
    GPUMaterial m{};
    m.flags         = flags;
    m.baseColorTex  = INVALID_TEXTURE_INDEX;
    m.emissiveTex   = INVALID_TEXTURE_INDEX;
    m.emissive[0]   = r;
    m.emissive[1]   = g;
    m.emissive[2]   = b;
    m.baseColor[3]  = alpha;
    return m;
}

// The pixel as the resolve and the composite produce it (09a's maths): the four rows folded front to back (or in reverse), the sums
// rounded to half (the RGBA16F accumulation), then the composite over the background.
std::array<float, 3> pixelOver(const OitRows& rows, const std::array<float, 3>& bg, bool reverse) {
    const std::array<const OitRow*, 4> forward = {&rows.r0, &rows.r1, &rows.r2, &rows.r3};
    const std::array<const OitRow*, 4> back    = {&rows.r3, &rows.r2, &rows.r1, &rows.r0};
    const std::array<const OitRow*, 4>& order  = reverse ? back : forward;
    OitAccum a                                 = oitResolveBegin();
    for (const OitRow* r : order) a = oitResolveStep(a, r->r, r->g, r->b, r->t);
    const float ar = toHalf(a.r);
    const float ag = toHalf(a.g);
    const float ab = toHalf(a.b);
    const float at = toHalf(a.t);
    if (oitCompositeIdentity(ar, ag, ab, at)) return bg;
    return {oitCompositeChannel(bg[0], at, ar), oitCompositeChannel(bg[1], at, ag), oitCompositeChannel(bg[2], at, ab)};
}

} // namespace

// ===== H1: the half-rounding model against literals ===============================================================================

TEST_CASE("F16 09b H1: toHalf rounds like half(x)") {
    CHECK(toHalf(1.0f) == 1.0f);
    CHECK(toHalf(1.0f + 0x1p-11f) == 1.0f);
    CHECK(toHalf(1.0f + 0x1.8p-10f) == 1.0f + 0x1p-9f);
    CHECK(toHalf(0.1f) == 0x1.998p-4f);
    CHECK(toHalf(1.0f - 0.1f) == 0x1.cccp-1f);
    CHECK(toHalf(65504.0f) == 65504.0f);
    CHECK(toHalf(65519.0f) == 65504.0f);
    CHECK(toHalf(65520.0f) == std::numeric_limits<float>::infinity());
    CHECK(toHalf(0x1p-24f) == 0x1p-24f);
    CHECK(toHalf(0x1p-25f) == 0.0f);
    CHECK(toHalf(0x1.8p-25f) == 0x1p-24f);
    CHECK(toHalf(0x1p-14f) == 0x1p-14f);
    CHECK(toHalf(2047.5f) == 2048.0f);
    CHECK(toHalf(2049.0f) == 2048.0f);
    CHECK(toHalf(2051.0f) == 2052.0f);
    CHECK(std::signbit(toHalf(-0.0f)));
    CHECK(toHalf(-0.1f) == -0x1.998p-4f);
}

// ===== R: the insertion ===========================================================================================================

TEST_CASE("F16 09b R1: the empty row, the depth test and one fragment into empty rows") {
    const OitRow empty = oitEmptyRow();
    CHECK(empty.r == 0.0f);
    CHECK(empty.g == 0.0f);
    CHECK(empty.b == 0.0f);
    CHECK(empty.t == 1.0f);
    CHECK(empty.z == 0.0f);
    CHECK_FALSE(std::signbit(empty.r));
    CHECK_FALSE(std::signbit(empty.g));
    CHECK_FALSE(std::signbit(empty.b));
    CHECK_FALSE(std::signbit(empty.z));

    CHECK(oitInFront(0.5f, 0.5f));
    CHECK_FALSE(oitInFront(0.5f, 0.5f + 0x1p-24f));
    CHECK(oitInFront(0x1p-149f, 0.0f));
    CHECK(oitInFront(0.0f, 0.0f));

    const OitRow f      = row(1.0f, 0.125f, 0.0625f, 0.75f, 0.5f);
    const OitRows rows  = oitInsert(emptyRows(), f);
    checkRow(rows.r0, f);
    CHECK(std::memcmp(&rows.r1, &empty, sizeof(OitRow)) == 0);
    CHECK(std::memcmp(&rows.r2, &empty, sizeof(OitRow)) == 0);
    CHECK(std::memcmp(&rows.r3, &empty, sizeof(OitRow)) == 0);
}

TEST_CASE("F16 09b R2: an equal depth goes in front of the stored row") {
    const OitRow a = row(1.0f, 0.0f, 0.0f, 0.5f, 0.5f);
    const OitRow b = row(0.0f, 1.0f, 0.0f, 0.5f, 0.5f);
    const OitRows rows = oitInsert(oitInsert(emptyRows(), a), b);
    checkRow(rows.r0, b);
    checkRow(rows.r1, a);
    // Control (code under test): a fragment just behind the stored depth goes behind it.
    const OitRow c = row(0.0f, 1.0f, 0.0f, 0.5f, 0x1.fffffep-2f);
    const OitRows behind = oitInsert(oitInsert(emptyRows(), a), c);
    checkRow(behind.r0, a);
    checkRow(behind.r1, c);
}

TEST_CASE("F16 09b R3: four fragments with distinct depths are a pure sort, whatever the order") {
    const std::vector<OitRow> frags = {row(1.0f, 0.0f, 0.0f, 0.5f, 0.8f), row(0.0f, 1.0f, 0.0f, 0.5f, 0.6f),
                                       row(0.0f, 0.0f, 1.0f, 0.5f, 0.4f), row(0.5f, 0.25f, 0.125f, 0.75f, 0.3f)};
    std::vector<size_t> order = identityOrder(frags.size());
    size_t orders             = 0;
    do {
        const OitRows rows = insertAll(frags, order);
        checkRow(rows.r0, frags[0]);
        checkRow(rows.r1, frags[1]);
        checkRow(rows.r2, frags[2]);
        checkRow(rows.r3, frags[3]);
        ++orders;
    } while (std::next_permutation(order.begin(), order.end()));
    CHECK(orders == 24u);
}

TEST_CASE("F16 09b R4: five fragments merge exactly the fourth and fifth nearest, whatever the order") {
    const std::vector<OitRow> frags = {row(1.0f, 0.0f, 0.0f, 0.5f, 0.8f), row(0.0f, 1.0f, 0.0f, 0.5f, 0.6f),
                                       row(0.0f, 0.0f, 1.0f, 0.5f, 0.4f), row(0.5f, 0.25f, 0.125f, 0.75f, 0.3f),
                                       row(0.25f, 0.5f, 1.0f, 0.25f, 0.2f)};
    std::vector<size_t> order = identityOrder(frags.size());
    size_t orders             = 0;
    do {
        const OitRows rows = insertAll(frags, order);
        checkRow(rows.r0, frags[0]);
        checkRow(rows.r1, frags[1]);
        checkRow(rows.r2, frags[2]);
        checkRow(rows.r3, row(0.6875f, 0.625f, 0.875f, 0.1875f, -0.3f)); // F16 ticket 10: the fifth fragment marks the pixel
        ++orders;
    } while (std::next_permutation(order.begin(), order.end()));
    CHECK(orders == 120u);
}

TEST_CASE("F16 09b R5: beyond five fragments the order matters (the weak order dependence of the merge)") {
    const OitRow a = row(1.0f, 0.0f, 0.0f, 0.5f, 0.8f);
    const OitRow b = row(0.0f, 1.0f, 0.0f, 0.5f, 0.6f);
    const OitRow c = row(0.0f, 0.0f, 1.0f, 0.5f, 0.4f);
    const OitRow e = row(0.25f, 0.5f, 1.0f, 0.25f, 0.2f);
    const OitRow f = row(1.0f, 1.0f, 1.0f, 0.5f, 0.1f);
    const OitRow g = row(0.0f, 0.0f, 0.5f, 0.5f, 0.15f);
    const std::vector<OitRow> first  = {a, b, c, e, f, g};
    const std::vector<OitRow> second = {a, b, c, e, g, f};
    const OitRows one = insertAll(first, identityOrder(first.size()));
    const OitRows two = insertAll(second, identityOrder(second.size()));
    checkRow(one.r0, a);
    checkRow(one.r1, b);
    checkRow(one.r2, c);
    checkRow(one.r3, row(0.5f, 0.75f, 1.3125f, 0.0625f, -0.2f)); // F16 ticket 10: marked
    checkRow(two.r0, a);
    checkRow(two.r1, b);
    checkRow(two.r2, c);
    checkRow(two.r3, row(0.375f, 0.625f, 1.25f, 0.0625f, -0.2f)); // F16 ticket 10: marked
}

TEST_CASE("F16 09b R6: signed zero") {
    OitRows rows = emptyRows();
    rows         = oitInsert(rows, row(0.0f, 0.0f, 0.0f, 0.5f, 0.9f));
    rows         = oitInsert(rows, row(0.0f, 0.0f, 0.0f, 0.5f, 0.8f));
    rows         = oitInsert(rows, row(0.0f, 0.0f, 0.0f, 0.5f, 0.7f));
    const OitRows merged = oitInsert(rows, row(-0.0f, 0.25f, 0.5f, 0.5f, 0.1f));
    CHECK(merged.r3.r == 0.0f);
    CHECK_FALSE(std::signbit(merged.r3.r));
    CHECK(merged.r3.g == 0.25f);
    CHECK(merged.r3.b == 0.5f);
    CHECK(merged.r3.t == 0.5f);
    CHECK(merged.r3.z == 0.1f);

    const OitRows moved = oitInsert(emptyRows(), row(-0.0f, 0.25f, 0.5f, 0.5f, 0.9f));
    CHECK(std::signbit(moved.r0.r));

    OitRows empties         = emptyRows();
    empties                 = oitInsert(empties, oitEmptyRow());
    const OitRow empty      = oitEmptyRow();
    CHECK(std::memcmp(&empties.r0, &empty, sizeof(OitRow)) == 0);
    CHECK(std::memcmp(&empties.r1, &empty, sizeof(OitRow)) == 0);
    CHECK(std::memcmp(&empties.r2, &empty, sizeof(OitRow)) == 0);
    CHECK(std::memcmp(&empties.r3, &empty, sizeof(OitRow)) == 0);
}

TEST_CASE("F16 09b R7: the merge is not contracted into a fused multiply-add") {
    const float k = 1.0f - 0x1p-11f;
    const float u = 1.0f + 0x1p-23f;
    const OitRow merged = oitMergeRows(row(-k, 0.0f, 0.0f, u, 0.5f), row(k, 0.0f, 0.0f, 1.0f, 0.25f));
    CHECK(merged.r == 0x1p-23f);
    CHECK(merged.t == u);
    CHECK(merged.z == 0.5f);
}

TEST_CASE("F16 09b R8: oitHalfRange keeps a colour channel inside the half range, so a zero transmittance never meets an infinity") {
    CHECK(oitHalfRange(65520.0f) == 65504.0f);
    CHECK(oitHalfRange(1e9f) == 65504.0f);
    CHECK(oitHalfRange(65504.0f) == 65504.0f);
    CHECK(oitHalfRange(0.5f) == 0.5f);
    CHECK(oitHalfRange(0.0f) == 0.0f);
    CHECK_FALSE(std::signbit(oitHalfRange(0.0f)));

    const float inf = std::numeric_limits<float>::infinity();
    const OitRow nearer = row(0.0f, 0.0f, 0.0f, 0.0f, 0.5f);
    SUBCASE("resolve") {
        const float bright = oitHalfRange(1e9f);
        OitAccum a         = oitResolveBegin();
        a                  = oitResolveStep(a, nearer.r, nearer.g, nearer.b, nearer.t);
        a                  = oitResolveStep(a, bright, bright, bright, 0.5f);
        CHECK(a.r == 0.0f);
        CHECK(a.g == 0.0f);
        CHECK(a.b == 0.0f);
        // Control (code under test): the unclamped infinity gives NaN, which the clamp prevents.
        OitAccum n = oitResolveBegin();
        n          = oitResolveStep(n, nearer.r, nearer.g, nearer.b, nearer.t);
        n          = oitResolveStep(n, inf, inf, inf, 0.5f);
        CHECK(std::isnan(n.r));
    }
    SUBCASE("merge") {
        const float bright   = oitHalfRange(1e9f);
        const OitRow merged  = oitMergeRows(nearer, row(bright, bright, bright, 0.5f, 0.25f));
        CHECK(merged.r == 0.0f);
        CHECK(merged.g == 0.0f);
        CHECK(merged.b == 0.0f);
        const OitRow control = oitMergeRows(nearer, row(inf, inf, inf, 0.5f, 0.25f));
        CHECK(std::isnan(control.r));
    }
}

// ===== V1: the fragment, emulated =================================================================================================

TEST_CASE("F16 09b V1: the fragment of the unlit stream") {
    const float z = 0.5f;
    SUBCASE("double-sided: both faces keep, row (a * C, 1 - a, z) in half") {
        const GPUMaterial m = makeMaterial(MATERIAL_FLAG_DOUBLE_SIDED, 4.0f, 0.5f, 0.25f, 0.25f);
        const Kept front    = unlitRow(m, true, 0u, z);
        const Kept back     = unlitRow(m, false, 0u, z);
        REQUIRE(front.kept);
        REQUIRE(back.kept);
        checkRow(front.row, row(1.0f, 0.125f, 0.0625f, 0.75f, z));
        checkRow(back.row, row(1.0f, 0.125f, 0.0625f, 0.75f, z));
    }
    SUBCASE("single-sided: the mirrored rule decides the back face") {
        const GPUMaterial m = makeMaterial(0u, 4.0f, 0.5f, 0.25f, 0.25f);
        CHECK(unlitRow(m, true, 0u, z).kept);
        CHECK_FALSE(unlitRow(m, false, 0u, z).kept);
        CHECK(unlitRow(m, false, 1u, z).kept);
        CHECK_FALSE(unlitRow(m, true, 1u, z).kept);
    }
    SUBCASE("alpha 0 discards, alpha above 1 saturates") {
        const GPUMaterial none = makeMaterial(MATERIAL_FLAG_DOUBLE_SIDED, 1.0f, 1.0f, 1.0f, 0.0f);
        CHECK_FALSE(unlitRow(none, true, 0u, z).kept);
        const GPUMaterial over = makeMaterial(MATERIAL_FLAG_DOUBLE_SIDED, 1.0f, 1.0f, 1.0f, 1.5f);
        const Kept k           = unlitRow(over, true, 0u, z);
        REQUIRE(k.kept);
        CHECK(k.row.t == 0.0f);
        CHECK_FALSE(std::signbit(k.row.t));
    }
    SUBCASE("colour and transmittance are rounded to half") {
        const GPUMaterial red = makeMaterial(MATERIAL_FLAG_DOUBLE_SIDED, 0.1f, 0.0f, 0.0f, 1.0f);
        const Kept r          = unlitRow(red, true, 0u, z);
        REQUIRE(r.kept);
        CHECK(r.row.r == 0x1.998p-4f);
        const GPUMaterial white = makeMaterial(MATERIAL_FLAG_DOUBLE_SIDED, 1.0f, 1.0f, 1.0f, 0.1f);
        const Kept w            = unlitRow(white, true, 0u, z);
        REQUIRE(w.kept);
        CHECK(w.row.r == 0x1.998p-4f);
        CHECK(w.row.t == 0x1.cccp-1f);
    }
}

// ===== P1: the order-independence property ========================================================================================

TEST_CASE("F16 09b P1: up to four fragments with distinct depths give the same rows and pixel in every order, near the sorted composite") {
    std::mt19937 rng = seededRng(91);
    std::uniform_real_distribution<float> depthDist(1e-3f, 1.0f);
    std::uniform_real_distribution<float> colourDist(0.0f, 4.0f);
    std::uniform_real_distribution<float> alphaDist(1.0f / 64.0f, 1.0f);
    size_t sets            = 0;
    size_t multi           = 0;
    size_t rowMismatch     = 0;
    size_t pixelMismatch   = 0;
    size_t boundViolations = 0;
    size_t controlViolates = 0;
    for (int set = 0; set < 10000; ++set) {
        const size_t n = 1u + static_cast<size_t>(rng() % 4u);
        std::vector<OitRow> rows;
        std::vector<float> alphas;
        std::vector<std::array<float, 3>> colours;
        rows.reserve(n);
        alphas.reserve(n);
        colours.reserve(n);
        std::vector<float> depths;
        depths.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            float z = depthDist(rng);
            while (std::find(depths.begin(), depths.end(), z) != depths.end()) z = depthDist(rng);
            depths.push_back(z);
            const std::array<float, 3> c = {colourDist(rng), colourDist(rng), colourDist(rng)};
            const float alpha            = alphaDist(rng);
            const GPUMaterial m          = makeMaterial(MATERIAL_FLAG_DOUBLE_SIDED, c[0], c[1], c[2], alpha);
            const Kept k                 = unlitRow(m, true, 0u, z);
            REQUIRE(k.kept);
            rows.push_back(k.row);
            alphas.push_back(alpha);
            colours.push_back(c);
        }
        const std::array<float, 3> bg = {colourDist(rng), colourDist(rng), colourDist(rng)};

        std::vector<size_t> order = identityOrder(n);
        const OitRows first       = insertAll(rows, order);
        const std::array<float, 3> pixel = pixelOver(first, bg, false);
        do {
            const OitRows got = insertAll(rows, order);
            if (std::memcmp(&got, &first, sizeof(OitRows)) != 0) ++rowMismatch;
            const std::array<float, 3> p = pixelOver(got, bg, false);
            if (std::memcmp(p.data(), pixel.data(), sizeof(pixel)) != 0) ++pixelMismatch;
        } while (std::next_permutation(order.begin(), order.end()));

        // The float64 sorted composite of the unrounded fragments, far to near.
        std::vector<size_t> byDepth = identityOrder(n);
        std::sort(byDepth.begin(), byDepth.end(), [&](size_t i, size_t j) { return depths[i] > depths[j]; }); // near to far
        std::array<double, 3> ref = {double{bg[0]}, double{bg[1]}, double{bg[2]}};
        for (size_t at = n; at-- > 0;) {
            const size_t i = byDepth[at];
            const double a = double{alphas[i]};
            for (size_t ch = 0; ch < 3; ++ch) ref[ch] = a * double{colours[i][ch]} + (1.0 - a) * ref[ch];
        }
        double transmittance = 1.0;
        std::array<double, 3> carried = {0.0, 0.0, 0.0};
        for (size_t at = 0; at < n; ++at) {
            const size_t i = byDepth[at];
            const double a = double{alphas[i]};
            for (size_t ch = 0; ch < 3; ++ch) carried[ch] += transmittance * a * double{colours[i][ch]};
            transmittance *= 1.0 - a;
        }
        const std::array<float, 3> reverse = pixelOver(first, bg, true);
        bool forwardOk = true;
        bool reverseOk = true;
        for (size_t ch = 0; ch < 3; ++ch) {
            const double bound = (static_cast<double>(n) + 2.0) * 0x1p-11 * (double{bg[ch]} * transmittance + carried[ch]) + 0x1p-20;
            if (std::fabs(double{pixel[ch]} - ref[ch]) > bound) forwardOk = false;
            if (std::fabs(double{reverse[ch]} - ref[ch]) > bound) reverseOk = false;
        }
        if (!forwardOk) ++boundViolations;
        if (n >= 2) {
            ++multi;
            if (!reverseOk) ++controlViolates;
        }
        ++sets;
    }
    MESSAGE("P1: sets " << sets << ", sets with n >= 2: " << multi << ", reverse-order bound violations: " << controlViolates);
    CHECK(sets == 10000u);
    CHECK(rowMismatch == 0u);
    CHECK(pixelMismatch == 0u);
    CHECK(boundViolations == 0u);
    CHECK(controlViolates * 10u >= multi * 9u);
}

// ===== O1-O3: the previews through the real rigs ==================================================================================

namespace {

struct World {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
};

using Vec3 = std::array<double, 3>;

double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// One quad instance: centre c = column 3 of the model matrix, axes u = column 0 and v = column 1, normal n = u x v.
struct QuadInst {
    Vec3 c{}, u{}, v{}, n{};
    double uu = 0.0, vv = 0.0;
    GPUMaterial material{};
    u32 flags = 0;
};

QuadInst quadOf(const SceneStore& store, EntityID entity) {
    const u32 slot             = store.slotOf(entity);
    const GPUInstance& inst    = store.instances()[slot];
    QuadInst q;
    q.material = store.materials()[inst.materialIndex];
    q.flags    = inst.flags;
    for (size_t k = 0; k < 3; ++k) {
        q.u[k] = double{inst.modelMatrix[k]};
        q.v[k] = double{inst.modelMatrix[4 + k]};
        q.c[k] = double{inst.modelMatrix[12 + k]};
    }
    q.n  = cross(q.u, q.v);
    q.uu = dot(q.u, q.u);
    q.vv = dot(q.v, q.v);
    return q;
}

bool hitQuad(const QuadInst& q, const Vec3& eye, const Vec3& d, double tLimit, double& t) {
    const double denom = dot(d, q.n);
    if (denom == 0.0) return false;
    const double hit = dot(sub(q.c, eye), q.n) / denom;
    if (!(hit > 0.0 && hit <= tLimit)) return false;
    const Vec3 p = {eye[0] + hit * d[0], eye[1] + hit * d[1], eye[2] + hit * d[2]};
    const Vec3 rel = sub(p, q.c);
    if (std::fabs(dot(rel, q.u) / q.uu) > 0.5 || std::fabs(dot(rel, q.v) / q.vv) > 0.5) return false;
    t = hit;
    return true;
}

struct PixelRecord {
    u32 count        = 0;
    bool tie         = false; // within the ROI exclusion band (fragment t ties or a fragment at the opaque limit)
    bool exactTie    = false; // two fragment depths equal as floats
    std::array<float, 3> engine{};
    Vec3 ref{}, submission{}, notPremultiplied{};
};

struct Fragment {
    double t = 0.0;
    float z  = 0.0f;
    double a = 0.0;
    Vec3 c{};
    OitRow row{};
};

std::vector<PixelRecord> preview(const std::string& scenario, OitOrder order, int stride) {
    World w;
    TransparencyValidation bench(scenario, order);
    bench.setup(w.ecs, w.scene, w.textures);
    w.store.sync(w.ecs, w.scene);
    std::vector<EntityID> entities(bench.blended().begin(), bench.blended().end());
    std::sort(entities.begin(), entities.end(), [&](EntityID x, EntityID y) { return w.store.slotOf(x) < w.store.slotOf(y); });
    std::vector<QuadInst> quads;
    quads.reserve(entities.size());
    for (const EntityID e : entities) quads.push_back(quadOf(w.store, e));
    const bool hasOccluder = bench.occluder() != INVALID_ENTITY;
    QuadInst occluder;
    if (hasOccluder) occluder = quadOf(w.store, bench.occluder());

    const double width   = static_cast<double>(TransparencyValidation::ImageWidth);
    const double height  = static_cast<double>(TransparencyValidation::ImageHeight);
    const double tanHalf = std::tan(static_cast<double>(TransparencyValidation::FovDegrees) * 3.14159265358979323846 / 360.0);
    const double cell    = static_cast<double>(TransparencyValidation::CellSize);
    const Vec3 eye       = {0.0, static_cast<double>(TransparencyValidation::CameraY), static_cast<double>(TransparencyValidation::CameraZ)};
    const double tBack   = static_cast<double>(TransparencyValidation::CameraZ) - static_cast<double>(TransparencyValidation::BackdropZ);

    std::vector<PixelRecord> records;
    std::vector<Fragment> frags;
    for (int y = 0; y < static_cast<int>(TransparencyValidation::ImageHeight); y += stride) {
        for (int x = 0; x < static_cast<int>(TransparencyValidation::ImageWidth); x += stride) {
            const double ndcX = (static_cast<double>(x) + 0.5) / width * 2.0 - 1.0;
            const double ndcY = 1.0 - (static_cast<double>(y) + 0.5) / height * 2.0;
            const Vec3 d      = {ndcX * tanHalf * width / height, ndcY * tanHalf, -1.0};
            const double xb   = eye[0] + d[0] * tBack;
            const double yb   = eye[1] + d[1] * tBack;
            const double col  = std::floor((xb + 0.5 * cell * TransparencyValidation::CheckerColumns) / cell);
            const double rw   = std::floor((yb - static_cast<double>(TransparencyValidation::CameraY) +
                                            0.5 * cell * TransparencyValidation::CheckerRows) / cell);
            if (col < 0.0 || col >= TransparencyValidation::CheckerColumns || rw < 0.0 || rw >= TransparencyValidation::CheckerRows) continue;
            const glm::vec3 backdrop = TransparencyValidation::backdropColour(static_cast<u32>(col), static_cast<u32>(rw));
            std::array<float, 3> bg  = {backdrop.x, backdrop.y, backdrop.z};
            double tLimit            = tBack;
            if (hasOccluder) {
                double to = 0.0;
                if (hitQuad(occluder, eye, d, tBack, to)) {
                    tLimit = to;
                    bg     = {occluder.material.emissive[0], occluder.material.emissive[1], occluder.material.emissive[2]};
                }
            }
            PixelRecord rec;
            frags.clear();
            for (const QuadInst& q : quads) {
                double t = 0.0;
                if (!hitQuad(q, eye, d, tLimit * 1.0001, t)) continue;
                if (std::fabs(t - tLimit) <= 1e-5 * tLimit) rec.tie = true;
                if (t > tLimit) continue;
                Fragment f;
                f.t = t;
                f.z = static_cast<float>(0.05 / t);
                f.a = std::clamp(double{q.material.baseColor[3]}, 0.0, 1.0);
                f.c = {double{q.material.emissive[0]}, double{q.material.emissive[1]}, double{q.material.emissive[2]}};
                const Kept k = unlitRow(q.material, true, (q.flags & INSTANCE_FLAG_MIRRORED) != 0u ? 1u : 0u, f.z);
                if (!k.kept) continue;
                f.row = k.row;
                frags.push_back(f);
            }
            rec.count = static_cast<u32>(frags.size());
            for (size_t i = 0; i < frags.size(); ++i) {
                for (size_t j = i + 1; j < frags.size(); ++j) {
                    if (std::fabs(frags[i].t - frags[j].t) <= 1e-5 * std::max(frags[i].t, frags[j].t)) rec.tie = true;
                    if (frags[i].z == frags[j].z) rec.exactTie = true;
                }
            }
            OitRows rows = emptyRows();
            for (const Fragment& f : frags) rows = oitInsert(rows, f.row);
            rec.engine = pixelOver(rows, bg, false);
            // The references: far to near (true), slot order (submission) and unpremultiplied colour.
            std::vector<size_t> farToNear = identityOrder(frags.size());
            std::sort(farToNear.begin(), farToNear.end(), [&](size_t i, size_t j) { return frags[i].t > frags[j].t; });
            rec.ref              = {double{bg[0]}, double{bg[1]}, double{bg[2]}};
            rec.notPremultiplied = rec.ref;
            rec.submission       = rec.ref;
            for (const size_t i : farToNear) {
                for (size_t ch = 0; ch < 3; ++ch) {
                    rec.ref[ch]              = frags[i].a * frags[i].c[ch] + (1.0 - frags[i].a) * rec.ref[ch];
                    rec.notPremultiplied[ch] = frags[i].c[ch] + (1.0 - frags[i].a) * rec.notPremultiplied[ch];
                }
            }
            for (const Fragment& f : frags)
                for (size_t ch = 0; ch < 3; ++ch) rec.submission[ch] = f.a * f.c[ch] + (1.0 - f.a) * rec.submission[ch];
            records.push_back(rec);
        }
    }
    bench.teardown(w.ecs, w.scene);
    return records;
}

enum class RefKind { True, Submission, NotPremultiplied };
enum class PixelSet { Roi, Overflow };

double luma(const Vec3& c) { return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; }

const Vec3& refOf(const PixelRecord& r, RefKind kind) {
    if (kind == RefKind::Submission) return r.submission;
    if (kind == RefKind::NotPremultiplied) return r.notPremultiplied;
    return r.ref;
}

bool inRoi(const PixelRecord& r) { return r.count >= 1u && r.count <= 4u && !r.tie; }

struct Stats {
    size_t n    = 0;
    double p99  = 0.0;
    double maxE = 0.0;
};

Stats statsOf(const std::vector<PixelRecord>& records, RefKind kind, PixelSet set) {
    double sum   = 0.0;
    size_t roi   = 0;
    for (const PixelRecord& r : records) {
        if (!inRoi(r)) continue;
        sum += luma(refOf(r, kind));
        ++roi;
    }
    Stats s;
    if (roi == 0) return s;
    const double floorY = 0.05 * sum / static_cast<double>(roi);
    std::vector<double> errors;
    for (const PixelRecord& r : records) {
        const bool member = set == PixelSet::Roi ? inRoi(r) : r.count > 4u;
        if (!member) continue;
        const double y    = luma(Vec3{double{r.engine[0]}, double{r.engine[1]}, double{r.engine[2]}});
        const double yRef = luma(refOf(r, kind));
        errors.push_back(std::fabs(y - yRef) / std::max(yRef, floorY));
    }
    s.n = errors.size();
    if (errors.empty()) return s;
    std::sort(errors.begin(), errors.end());
    s.p99  = errors[static_cast<size_t>(std::floor(0.99 * static_cast<double>(errors.size() - 1)))];
    s.maxE = errors.back();
    return s;
}

size_t countCovered(const std::vector<PixelRecord>& records) {
    return static_cast<size_t>(std::count_if(records.begin(), records.end(), [](const PixelRecord& r) { return r.count >= 1u; }));
}

} // namespace

TEST_CASE("F16 09b O1: OIT-1 preview, the engine model against the float64 sorted composite on the five rigs") {
    for (const char* rigName : {"oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded"}) {
        const std::string rig = rigName;
        CAPTURE(rig);
        const std::vector<PixelRecord> records = preview(rig, OitOrder{}, 2);
        REQUIRE_FALSE(records.empty());
        const size_t covered = countCovered(records);
        const Stats roi      = statsOf(records, RefKind::True, PixelSet::Roi);
        MESSAGE("O1 " << rig << ": covered " << covered << ", ROI " << roi.n << ", p99 " << roi.p99 << ", max " << roi.maxE);
        CHECK(static_cast<double>(roi.n) >= 0.9 * static_cast<double>(covered));
        CHECK(roi.p99 <= 0.003);
        CHECK(roi.maxE <= 0.005);
        if (rig == "oit-planes-1") {
            const Stats control = statsOf(records, RefKind::NotPremultiplied, PixelSet::Roi);
            MESSAGE("O1 " << rig << " not-premultiplied control: max " << control.maxE);
            CHECK(control.maxE > 0.005);
        } else {
            const Stats control = statsOf(records, RefKind::Submission, PixelSet::Roi);
            MESSAGE("O1 " << rig << " submission-order control: max " << control.maxE);
            CHECK(control.maxE > 0.005);
        }
    }
}

TEST_CASE("F16 09b O2: OIT-2 preview, oit-planes-4 is bit-identical under the seven creation orders") {
    const std::vector<PixelRecord> forward = preview("oit-planes-4", OitOrder{OitOrderKind::Forward, 0}, 2);
    REQUIRE_FALSE(forward.empty());
    size_t exactTies = 0;
    for (const PixelRecord& r : forward)
        if (r.exactTie) ++exactTies;
    MESSAGE("O2: exact-tie pixels of the forward order: " << exactTies);
    std::vector<OitOrder> orders = {OitOrder{OitOrderKind::Reversed, 0}};
    for (u32 seed = 1; seed <= 5; ++seed) orders.push_back(OitOrder{OitOrderKind::Shuffle, seed});
    for (const OitOrder& order : orders) {
        CAPTURE(static_cast<int>(order.kind));
        CAPTURE(order.seed);
        const std::vector<PixelRecord> other = preview("oit-planes-4", order, 2);
        REQUIRE(other.size() == forward.size());
        size_t mismatches = 0;
        for (size_t i = 0; i < forward.size(); ++i) {
            if (forward[i].exactTie || other[i].exactTie) continue;
            if (std::memcmp(forward[i].engine.data(), other[i].engine.data(), sizeof(forward[i].engine)) != 0) ++mismatches;
        }
        CHECK(mismatches == 0u);
    }
    // Control (code under test): the duplicated plane changes the pixels.
    const std::vector<PixelRecord> dup = preview("oit-planes-4/dup=1", OitOrder{OitOrderKind::Forward, 0}, 2);
    REQUIRE(dup.size() == forward.size());
    size_t differing = 0;
    for (size_t i = 0; i < forward.size(); ++i)
        if (std::memcmp(forward[i].engine.data(), dup[i].engine.data(), sizeof(forward[i].engine)) != 0) ++differing;
    MESSAGE("O2: pixels where oit-planes-4/dup=1 differs: " << differing);
    CHECK(differing >= 1u);
}

TEST_CASE("F16 09b O3: oit-quads overflows the four rows, and its pixels with at most four fragments match the reference") {
    const std::vector<PixelRecord> records = preview("oit-quads", OitOrder{}, 4);
    REQUIRE_FALSE(records.empty());
    size_t overflow = 0;
    for (const PixelRecord& r : records)
        if (r.count > 4u) ++overflow;
    const Stats over = statsOf(records, RefKind::True, PixelSet::Overflow);
    const Stats roi  = statsOf(records, RefKind::True, PixelSet::Roi);
    MESSAGE("O3: pixels with more than 4 fragments " << overflow << ", their p99 " << over.p99 << ", max " << over.maxE << "; ROI "
                                                     << roi.n << ", max " << roi.maxE);
    CHECK(overflow > 0u);
    CHECK(roi.maxE <= 0.005);
}

// ===== F16 ticket 26c: a signed raster row at both ends of the half range (brief 26c, defect D2) =====================================

TEST_CASE("F16 26c C4: oitHalfRange and the resolve's oitResolveHalfRange clamp a signed channel to [-65504, 65504]") {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // The lower end (ticket 26's raster rows a (C + T bgR - t_l bg0) are signed).
    CHECK(oitHalfRange(-65520.0f) == -65504.0f);
    CHECK(oitHalfRange(-1e9f) == -65504.0f);
    CHECK(oitHalfRange(-inf) == -65504.0f);
    CHECK(oitHalfRange(-65504.0f) == -65504.0f);
    CHECK(oitHalfRange(-0.5f) == -0.5f);
    CHECK(std::signbit(oitHalfRange(-0.0f)));
    CHECK(toHalf(oitHalfRange(-70000.0f)) == -65504.0f);
    // Every x >= -65504 (every unsigned row of 09b, 12, 14a and 33b): bit for bit what 09b's upper clamp x < 65504 ? x : 65504 returned;
    // the resolve's clamp is the same function.  +inf and NaN are C++ evidence only (the MSL build's fast math, nnan ninf, defines the
    // selects for finite x).
    const std::vector<float> kept = {-65504.0f, -65503.0f, -1.0f, -0.0f, 0.0f, 0x1p-24f, 0.5f, 1.0f, 65503.0f, 65504.0f, 65519.0f,
                                     65520.0f, 1e9f, inf, nan};
    for (const float x : kept) {
        const float upperOnly = x < 65504.0f ? x : 65504.0f;
        CHECK(bitsOf(oitHalfRange(x)) == bitsOf(upperOnly));
        CHECK(bitsOf(oitResolveHalfRange(x)) == bitsOf(upperOnly));
    }
    // The resolve's half conversion is unchanged wherever the base's was finite (|x| < 65520, round to nearest even), on both sides.
    const std::vector<float> finite = {65503.0f, 65504.0f, 65519.0f, -65504.0f, -65519.0f, 0.5f, -0.5f};
    for (const float x : finite) {
        CHECK(bitsOf(toHalf(oitResolveHalfRange(x))) == bitsOf(toHalf(x)));
    }
    // The declared change: 65520 converted to +inf before the clamp, to 65504 after it.
    REQUIRE(std::isinf(toHalf(65520.0f)));
    CHECK(toHalf(oitResolveHalfRange(65520.0f)) == 65504.0f);
    // The resolve: two signed rows of -65504 under transmittance 1 sum to -131008, which converts to -65504 once clamped.
    OitAccum a = oitResolveBegin();
    a          = oitResolveStep(a, -65504.0f, 0.0f, 0.0f, 1.0f);
    a          = oitResolveStep(a, -65504.0f, 0.0f, 0.0f, 1.0f);
    CHECK(a.r == -131008.0f);
    CHECK(toHalf(oitResolveHalfRange(a.r)) == -65504.0f);
    CHECK(oitResolveHalfRange(131008.0f) == 65504.0f);
    CHECK(oitResolveHalfRange(-inf) == -65504.0f);
    // Precondition (the half model, not the code under test): the unclamped sum converts to -inf.  Control (code under test): the clamp
    // changes that conversion.
    REQUIRE(std::isinf(toHalf(a.r)));
    CHECK(toHalf(a.r) != toHalf(oitResolveHalfRange(a.r)));
}
