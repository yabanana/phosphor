#include <doctest/doctest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "renderer/post/grade_math.h"

using namespace phosphor;

namespace {

// Relative tolerance 1e-5 with no absolute floor, so that the tiny floor radiance 8.58e-8 is compared as a ratio.
doctest::Approx near(double expected) {
    return doctest::Approx(expected).epsilon(1e-5).scale(0.0);
}

std::string readGradeSource() {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/src/renderer/post/grade_math.h");
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

u32 countOccurrences(const std::string& text, const std::string& needle) {
    u32 count = 0;
    for (std::string::size_type at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++count;
    return count;
}

post_f3 f3(float x, float y, float z) {
    post_f3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

post_f4 f4(float x, float y, float z, float w) {
    post_f4 r;
    r.x = x;
    r.y = y;
    r.z = z;
    r.w = w;
    return r;
}

// The eight corners of Contracts: c(r, g, b) = (0.1 r + 0.2 g + 0.4 b, r * g, b * (1 - r)).
post_f3 corner(float r, float g, float b) {
    return f3(0.1f * r + 0.2f * g + 0.4f * b, r * g, b * (1.0f - r));
}

} // namespace

TEST_CASE("F17 42: shaper maps middle grey to one half and one stop to one twenty-fourth") {
    CHECK(postGradeShape(0.18f, -12.0f, 12.0f) == near(0.5));
    CHECK(postGradeShape(0.36f, -12.0f, 12.0f) == near(0.5416666666666666));
    CHECK(postGradeShape(0.045f, -12.0f, 12.0f) == near(0.4166666666666667));
    CHECK(postGradeShape(1.0f, -12.0f, 12.0f) == near(0.6030804661805171));
    CHECK(postGradeShape(4.0f, -12.0f, 12.0f) == near(0.6864137995138505));
    CHECK(postGradeShape(100.0f, -12.0f, 12.0f) == near(0.8799078074211307));
    CHECK(postGradeShape(0.36f, -4.0f, 4.0f) == near(0.625));
}

TEST_CASE("F17 42: inputs outside the range clamp to the ends") {
    CHECK(postGradeShape(0.0f, -12.0f, 12.0f) == 0.0f);
    CHECK(postGradeShape(-1.0f, -12.0f, 12.0f) == 0.0f);
    CHECK(postGradeShape(1000.0f, -12.0f, 12.0f) == 1.0f);
    CHECK(postGradeShape(0.005f, -4.0f, 4.0f) == 0.0f);
    CHECK(postGradeShape(3.0f, -4.0f, 4.0f) == 1.0f);
}

TEST_CASE("F17 42: the shaper clamps its input before the one logarithm of the header") {
    const std::string text = readGradeSource();
    const std::string clamp = "float xc = POST_MIN(POST_MAX(x, lo), hi);";
    CHECK(countOccurrences(text, "POST_LOG2(") == 1u);
    CHECK(countOccurrences(text, "POST_LOG2(xc / POST_GRADE_GREY)") == 1u);
    CHECK(countOccurrences(text, clamp) == 1u);
    const std::string::size_type clampAt = text.find(clamp);
    const std::string::size_type logAt = text.find("POST_LOG2(");
    REQUIRE(clampAt != std::string::npos);
    REQUIRE(logAt != std::string::npos);
    CHECK(clampAt < logAt);
}

TEST_CASE("F17 42: negative components clamp unless grade-abs mirrors them") {
    const post_f3 plain = postGradeShape3(f3(-0.18f, 0.18f, -1.0f), -12.0f, 12.0f, 0u);
    CHECK(plain.x == 0.0f);
    CHECK(plain.y == near(0.5));
    CHECK(plain.z == 0.0f);
    const post_f3 mirrored = postGradeShape3(f3(-0.18f, 0.18f, -1.0f), -12.0f, 12.0f, POST_CORRUPT_GRADE_ABS);
    CHECK(mirrored.x == near(0.5));
    CHECK(mirrored.y == near(0.5));
    CHECK(mirrored.z == near(0.6030804661805171));
}

TEST_CASE("F17 42: inverse shaper returns the declared radiance") {
    CHECK(postGradeUnshape(0.0f, -12.0f, 12.0f) == near(4.39453125e-05));
    CHECK(postGradeUnshape(0.25f, -12.0f, 12.0f) == near(0.0028125));
    CHECK(postGradeUnshape(0.5f, -12.0f, 12.0f) == near(0.18));
    CHECK(postGradeUnshape(0.75f, -12.0f, 12.0f) == near(11.52));
    CHECK(postGradeUnshape(1.0f, -12.0f, 12.0f) == near(737.28));
    const post_f3 v = postGradeUnshape3(f3(0.0f, 0.5f, 1.0f), -12.0f, 12.0f);
    CHECK(v.x == near(4.39453125e-05));
    CHECK(v.y == near(0.18));
    CHECK(v.z == near(737.28));
}

TEST_CASE("F17 42: floor, ceiling and inverse shaper clamp their exponent to the stops -21 and 18") {
    CHECK(postGradeUnshape(1.5f, -12.0f, 12.0f) == near(47185.92));
    CHECK(postGradeUnshape(-0.5f, -12.0f, 12.0f) == near(8.58306884765625e-08));
    CHECK(postGradeFloor(-30.0f) == near(8.58306884765625e-08));
    CHECK(postGradeCeil(30.0f) == near(47185.92));
    CHECK(postGradeFloor(-12.0f) == near(4.39453125e-05));
    CHECK(postGradeCeil(12.0f) == near(737.28));
    CHECK(postGradeFloor(-4.0f) == near(0.01125));
    CHECK(postGradeCeil(4.0f) == near(2.88));
    CHECK(postGradeShape(1e-12f, -30.0f, 12.0f) == near(0.21428571428571427));
}

TEST_CASE("F17 42: LUT position and texel-centre coordinate for size 33") {
    CHECK(postLutPosition(0.0f, 33u, 0u) == 0.0f);
    CHECK(postLutPosition(0.25f, 33u, 0u) == 8.0f);
    CHECK(postLutPosition(0.5f, 33u, 0u) == 16.0f);
    CHECK(postLutPosition(1.0f, 33u, 0u) == 32.0f);
    CHECK(postLutCoord(0.0f, 33u) == near(0.015151515151515152));
    CHECK(postLutCoord(8.0f, 33u) == near(0.25757575757575757));
    CHECK(postLutCoord(16.0f, 33u) == near(0.5));
    CHECK(postLutCoord(32.0f, 33u) == near(0.9848484848484849));
}

TEST_CASE("F17 42: lut-shift moves the position by a quarter texel at one quarter") {
    CHECK(postLutPosition(0.0f, 33u, POST_CORRUPT_LUT_SHIFT) == 0.0f);
    CHECK(postLutPosition(0.25f, 33u, POST_CORRUPT_LUT_SHIFT) == 7.75f);
    CHECK(postLutPosition(0.5f, 33u, POST_CORRUPT_LUT_SHIFT) == 16.0f);
    CHECK(postLutPosition(1.0f, 33u, POST_CORRUPT_LUT_SHIFT) == 32.0f);
}

TEST_CASE("F17 42: cell and fraction fold the last texel into the last cell") {
    const post_f2 a = postLutCell(19.29857491777655f, 33u);
    CHECK(a.x == 19.0f);
    CHECK(a.y == near(0.29857491777654843));
    const post_f2 b = postLutCell(7.75f, 33u);
    CHECK(b.x == 7.0f);
    CHECK(b.y == 0.75f);
    const post_f2 c = postLutCell(32.0f, 33u);
    CHECK(c.x == 31.0f);
    CHECK(c.y == 1.0f);
    const post_f2 d = postLutCell(0.0f, 33u);
    CHECK(d.x == 0.0f);
    CHECK(d.y == 0.0f);
}

namespace {

struct TetraExpect {
    float f[3];
    float o1[3];
    float o2[3];
};

const TetraExpect kOrders[] = {
    {{0.2f, 0.5f, 0.9f}, {0, 0, 1}, {0, 1, 1}}, // T6
    {{0.2f, 0.9f, 0.5f}, {0, 1, 0}, {0, 1, 1}}, // T5
    {{0.5f, 0.2f, 0.9f}, {0, 0, 1}, {1, 0, 1}}, // T3
    {{0.5f, 0.9f, 0.2f}, {0, 1, 0}, {1, 1, 0}}, // T4
    {{0.9f, 0.2f, 0.5f}, {1, 0, 0}, {1, 0, 1}}, // T2
    {{0.9f, 0.5f, 0.2f}, {1, 0, 0}, {1, 1, 0}}, // T1
};

} // namespace

TEST_CASE("F17 42: postLutTetra picks the tetrahedron by the order of the fractions") {
    for (const TetraExpect& e : kOrders) {
        const PostLutTetra t = postLutTetra(f3(e.f[0], e.f[1], e.f[2]));
        CHECK(t.offset1.x == e.o1[0]);
        CHECK(t.offset1.y == e.o1[1]);
        CHECK(t.offset1.z == e.o1[2]);
        CHECK(t.offset2.x == e.o2[0]);
        CHECK(t.offset2.y == e.o2[1]);
        CHECK(t.offset2.z == e.o2[2]);
        CHECK(t.weight.x == near(0.09999999999999998));
        CHECK(t.weight.y == near(0.4));
        CHECK(t.weight.z == near(0.3));
        CHECK(t.weight.w == near(0.2));
    }
    // Ties take the earlier branch of the chain (>= in each of the three comparisons).
    const PostLutTetra tieRG = postLutTetra(f3(0.5f, 0.5f, 0.2f));
    CHECK(tieRG.offset1.x == 1.0f);
    CHECK(tieRG.offset1.y == 0.0f);
    CHECK(tieRG.offset1.z == 0.0f);
    CHECK(tieRG.offset2.x == 1.0f);
    CHECK(tieRG.offset2.y == 1.0f);
    CHECK(tieRG.offset2.z == 0.0f);
    CHECK(tieRG.weight.x == near(0.5));
    CHECK(tieRG.weight.y == 0.0f);
    CHECK(tieRG.weight.z == near(0.3));
    CHECK(tieRG.weight.w == near(0.2));
    const PostLutTetra tieGB = postLutTetra(f3(0.9f, 0.5f, 0.5f));
    CHECK(tieGB.offset1.x == 1.0f);
    CHECK(tieGB.offset1.y == 0.0f);
    CHECK(tieGB.offset1.z == 0.0f);
    CHECK(tieGB.offset2.x == 1.0f);
    CHECK(tieGB.offset2.y == 1.0f);
    CHECK(tieGB.offset2.z == 0.0f);
    CHECK(tieGB.weight.x == near(0.09999999999999998));
    CHECK(tieGB.weight.y == near(0.4));
    CHECK(tieGB.weight.z == 0.0f);
    CHECK(tieGB.weight.w == near(0.5));
    const PostLutTetra tieRB = postLutTetra(f3(0.5f, 0.2f, 0.5f));
    CHECK(tieRB.offset1.x == 1.0f);
    CHECK(tieRB.offset1.y == 0.0f);
    CHECK(tieRB.offset1.z == 0.0f);
    CHECK(tieRB.offset2.x == 1.0f);
    CHECK(tieRB.offset2.y == 0.0f);
    CHECK(tieRB.offset2.z == 1.0f);
    CHECK(tieRB.weight.x == near(0.5));
    CHECK(tieRB.weight.y == 0.0f);
    CHECK(tieRB.weight.z == near(0.3));
    CHECK(tieRB.weight.w == near(0.2));
}

TEST_CASE("F17 42: postLutBlend4 weights the four corners of the tetrahedron") {
    const post_f4 w = f4(0.09999999999999998f, 0.4f, 0.3f, 0.2f);
    const post_f3 expected[] = {
        f3(0.4800000000000001f, 0.2f, 0.7f),    f3(0.4f, 0.2f, 0.3f),    f3(0.45000000000000007f, 0.2f, 0.4f),
        f3(0.31000000000000005f, 0.5f, 0.0f),   f3(0.33f, 0.2f, 0.0f),   f3(0.27f, 0.5f, 0.0f),
    };
    for (u32 i = 0; i < 6u; ++i) {
        const TetraExpect& e = kOrders[i];
        const post_f3 c0 = corner(0.0f, 0.0f, 0.0f);
        const post_f3 c1 = corner(e.o1[0], e.o1[1], e.o1[2]);
        const post_f3 c2 = corner(e.o2[0], e.o2[1], e.o2[2]);
        const post_f3 c3 = corner(1.0f, 1.0f, 1.0f);
        const post_f3 r = postLutBlend4(c0, c1, c2, c3, w);
        CHECK(r.x == near(expected[i].x));
        CHECK(r.y == near(expected[i].y));
        if (expected[i].z == 0.0f)
            CHECK(r.z == 0.0f);
        else
            CHECK(r.z == near(expected[i].z));
    }
}

namespace {

// Table of size 2, red index fastest unless blueFastest.
std::vector<float> makeTable2(bool blueFastest) {
    std::vector<float> rgb(3u * 8u);
    for (u32 b = 0; b < 2u; ++b)
        for (u32 g = 0; g < 2u; ++g)
            for (u32 r = 0; r < 2u; ++r) {
                const u32 index = blueFastest ? (b + 2u * (g + 2u * r)) : (r + 2u * (g + 2u * b));
                const post_f3 c = corner(float(r), float(g), float(b));
                rgb[3u * index + 0u] = c.x;
                rgb[3u * index + 1u] = c.y;
                rgb[3u * index + 2u] = c.z;
            }
    return rgb;
}

} // namespace

TEST_CASE("F17 42: table lookup reads the red index fastest") {
    const post_f3 u = f3(0.25f, 0.5f, 0.75f);
    const std::vector<float> redFirst = makeTable2(false);
    const post_f3 a = postLutLookupTable(redFirst.data(), 2u, u, 0u);
    CHECK(a.x == near(0.42500000000000004));
    CHECK(a.y == near(0.25));
    CHECK(a.z == near(0.5));
    // A table whose entries were stored blue first reads back with the red and blue axes exchanged.
    const std::vector<float> blueFirst = makeTable2(true);
    const post_f3 b = postLutLookupTable(blueFirst.data(), 2u, u, 0u);
    CHECK(b.x == near(0.275));
    CHECK(b.y == near(0.5));
    CHECK(b.z == 0.0f);
}

TEST_CASE("F17 42: identity table of size 33 returns its input and lut-shift does not") {
    const u32 n = 33u;
    std::vector<float> rgb(3u * n * n * n);
    for (u32 b = 0; b < n; ++b)
        for (u32 g = 0; g < n; ++g)
            for (u32 r = 0; r < n; ++r) {
                const u32 base = 3u * (r + n * (g + n * b));
                rgb[base + 0u] = float(r) / 32.0f;
                rgb[base + 1u] = float(g) / 32.0f;
                rgb[base + 2u] = float(b) / 32.0f;
            }
    const post_f3 u = f3(0.6030804661805171f, 0.25f, 0.9f);
    const post_f3 same = postLutLookupTable(rgb.data(), n, u, 0u);
    CHECK(same.x == near(0.6030804661805171));
    CHECK(same.y == near(0.25));
    CHECK(same.z == near(0.9));
    const post_f3 shifted = postLutLookupTable(rgb.data(), n, u, POST_CORRUPT_LUT_SHIFT);
    CHECK(shifted.x == near(0.6063017307486583));
    CHECK(shifted.y == near(0.2421875));
    CHECK(shifted.z == near(0.9125));
}

TEST_CASE("F17 42: corruption names map to their bits") {
    CHECK(postGradeCorruptMask("lut-shift") == POST_CORRUPT_LUT_SHIFT);
    CHECK(postGradeCorruptMask("grade-abs") == POST_CORRUPT_GRADE_ABS);
    CHECK(postGradeCorruptMask("lut-shift") == 8u);
    CHECK(postGradeCorruptMask("grade-abs") == 16u);
    CHECK(postGradeCorruptMask("anything-else") == 0u);
    CHECK(postGradeCorruptMask("") == 0u);
}
