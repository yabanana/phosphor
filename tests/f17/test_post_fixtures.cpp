// F17 ticket 08a: the six analytic post fixtures.  Every literal is typed from the ticket, never produced by the code under test.
#include <doctest/doctest.h>

#include "renderer/post/post_fixtures.h"

#include <json.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace phosphor;
using Json = nlohmann::json;

namespace {

constexpr float kNear = 0.05f;

bool isRgb(post_f3 c, float r, float g, float b) { return c.x == r && c.y == g && c.z == b; }
bool isGrey(post_f3 c, float v) { return isRgb(c, v, v, v); }
bool isXy(post_f2 m, float x, float y) { return m.x == x && m.y == y; }

bool relNear(double value, double literal) {
    if (literal == 0.0) return value == 0.0;
    return std::fabs(value - literal) <= 1e-6 * std::fabs(literal);
}
bool relRgb(post_f3 c, double r, double g, double b) { return relNear(c.x, r) && relNear(c.y, g) && relNear(c.z, b); }
bool absNear(double value, double literal) { return std::fabs(value - literal) <= 1e-7; }

bool lit(post_f3 c) { return c.x != 0.0f || c.y != 0.0f || c.z != 0.0f; }

std::string readSourceOrEmpty(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    if (!in.good()) return std::string();
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

size_t countOf(const std::string& text, std::string_view part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

post_f3 colorOf(u32 id, u32 x, u32 y, u32 w, u32 h, u32 flags = 0) { return postFixtureColor(id, x, y, w, h, flags); }

} // namespace

TEST_CASE("F17 08a: impulse is one pixel at the centre") {
    const u32 W = 1920, H = 1080;
    u32 count = 0;
    double sr = 0, sg = 0, sb = 0;
    for (u32 y = 0; y < H; ++y)
        for (u32 x = 0; x < W; ++x) {
            const post_f3 c = colorOf(POST_FIXTURE_IMPULSE, x, y, W, H);
            if (lit(c)) ++count;
            sr += c.x;
            sg += c.y;
            sb += c.z;
        }
    CHECK(count == 1u);
    CHECK(isRgb(colorOf(POST_FIXTURE_IMPULSE, 960, 540, W, H), 1024.0f, 512.0f, 256.0f));
    CHECK(sr == 1024.0);
    CHECK(sg == 512.0);
    CHECK(sb == 256.0);
}

TEST_CASE("F17 08a: edge splits at three quarters of the width") {
    for (u32 y : {0u, 540u, 1079u}) {
        CHECK(isGrey(colorOf(POST_FIXTURE_EDGE, 1439, y, 1920, 1080), 0.25f));
        CHECK(isGrey(colorOf(POST_FIXTURE_EDGE, 1440, y, 1920, 1080), 4.0f));
    }
    CHECK(isGrey(colorOf(POST_FIXTURE_EDGE, 960, 0, 1920, 1080), 0.25f));
    CHECK(isGrey(colorOf(POST_FIXTURE_EDGE, 959, 0, 1280, 720), 0.25f));
    CHECK(isGrey(colorOf(POST_FIXTURE_EDGE, 960, 0, 1280, 720), 4.0f));
}

TEST_CASE("F17 08a: focus-chart colours of the eight cells") {
    const u32 F = POST_FIXTURE_FOCUS_CHART, W = 1920, H = 1080;
    CHECK(isGrey(colorOf(F, 240, 270, W, H), 256.0f));
    CHECK(isGrey(colorOf(F, 241, 270, W, H), 0.0f));
    CHECK(isGrey(colorOf(F, 479, 0, W, H), 0.0f));
    CHECK(isRgb(colorOf(F, 480, 0, W, H), 2.0f, 0.0f, 0.0f));
    CHECK(isRgb(colorOf(F, 960, 0, W, H), 0.0f, 2.0f, 0.0f));
    CHECK(isGrey(colorOf(F, 1440, 0, W, H), 1.0f));
    CHECK(isGrey(colorOf(F, 1456, 0, W, H), 0.125f));
    CHECK(isGrey(colorOf(F, 0, 540, W, H), 2.0f));
    CHECK(isGrey(colorOf(F, 4, 540, W, H), 0.125f));
    CHECK(isGrey(colorOf(F, 480, 540, W, H), 0.5f));
    CHECK(isGrey(colorOf(F, 960, 540, W, H), 0.125f));
    CHECK(isGrey(colorOf(F, 968, 540, W, H), 2.0f));
    CHECK(isGrey(colorOf(F, 1440, 540, W, H), 1.0f));
    CHECK(isGrey(colorOf(F, 1442, 540, W, H), 0.25f));
    u32 nonBlack = 0;
    for (u32 y = 0; y < 540; ++y)
        for (u32 x = 0; x < 480; ++x)
            if (lit(colorOf(F, x, y, W, H))) ++nonBlack;
    CHECK(nonBlack == 1u);
    CHECK(isGrey(colorOf(F, 1919, 0, W, H, POST_FIXTURE_FLAG_SHIFT), 1.0f));
    CHECK(isGrey(colorOf(F, 1919, 0, W, H), 0.125f));
    CHECK(isRgb(colorOf(F, 479, 0, W, H, POST_FIXTURE_FLAG_SHIFT), 2.0f, 0.0f, 0.0f));
    CHECK(isGrey(colorOf(F, 479, 0, W, H), 0.0f));
}

TEST_CASE("F17 08a: focus-chart distances and depths") {
    const u32 F = POST_FIXTURE_FOCUS_CHART, W = 1920, H = 1080;
    const u32 px[8][2] = {{0, 0}, {480, 0}, {960, 0}, {1440, 0}, {0, 540}, {480, 540}, {960, 540}, {1440, 540}};
    const float dist[8] = {6.0f, 3.0f, 6.0f, 0.0f, 1.5f, 3.0f, 2.0f, 3.0f};
    const double depth[8] = {0.0083333, 0.0166667, 0.0083333, 0.0, 0.0333333, 0.0166667, 0.025, 0.0166667};
    for (int i = 0; i < 8; ++i) {
        CHECK(postFixtureDistance(F, px[i][0], px[i][1], W, H) == dist[i]);
        CHECK(absNear(postFixtureDepth(F, px[i][0], px[i][1], W, H, kNear), depth[i]));
    }
}

TEST_CASE("F17 08a: motion-bars colour, constant motion and distance") {
    const u32 M = POST_FIXTURE_MOTION_BARS, W = 1920, H = 1080;
    CHECK(isGrey(colorOf(M, 0, 0, W, H), 4.0f));
    CHECK(isGrey(colorOf(M, 15, 0, W, H), 4.0f));
    CHECK(isGrey(colorOf(M, 16, 0, W, H), 0.125f));
    CHECK(isGrey(colorOf(M, 64, 0, W, H), 4.0f));
    CHECK(isGrey(colorOf(M, 64, 539, W, H), 4.0f));
    CHECK(isGrey(colorOf(M, 0, 540, W, H), 0.125f));
    CHECK(isGrey(colorOf(M, 500, 576, W, H), 4.0f));
    CHECK(isGrey(colorOf(M, 500, 591, W, H), 4.0f));
    CHECK(isGrey(colorOf(M, 500, 592, W, H), 0.125f));
    const u32 pts[3][2] = {{0, 0}, {959, 539}, {1919, 1079}};
    for (const auto& p : pts) {
        CHECK(isXy(postFixtureMotion(M, p[0], p[1], W, H), 24.0f, 8.0f));
        CHECK(postFixtureDistance(M, p[0], p[1], W, H) == 6.0f);
    }
}

TEST_CASE("F17 08a: gamut-chart patches") {
    const u32 G = POST_FIXTURE_GAMUT_CHART, W = 1280, H = 720;
    CHECK(relRgb(colorOf(G, 560, 0, W, H), 0.18, 0.18, 0.18));
    CHECK(relRgb(colorOf(G, 1279, 90, W, H), 46.08, 0.0, 0.0));
    CHECK(relRgb(colorOf(G, 0, 630, W, H), 0.00140625006, -0.000351562514, -0.000175781257));
    CHECK(relRgb(colorOf(G, 560, 630, W, H), 0.18, -0.045, -0.0225));
    CHECK(relRgb(colorOf(G, 1200, 540, W, H), 46.08, 23.04, 11.52));
    CHECK(relRgb(colorOf(G, 639, 360, W, H), 0.0, 0.18, 0.18));
    CHECK(relRgb(colorOf(G, 1279, 0, W, H, POST_FIXTURE_FLAG_SHIFT), 46.08, 46.08, 46.08));
    CHECK(relRgb(colorOf(G, 79, 0, W, H, POST_FIXTURE_FLAG_SHIFT), 0.00281250011, 0.00281250011, 0.00281250011));
    CHECK(relRgb(colorOf(G, 79, 0, W, H), 0.00140625006, 0.00140625006, 0.00140625006));
}

TEST_CASE("F17 08a: gamut-chart holds the four value classes") {
    const u32 W = 1280, H = 720;
    u32 below = 0, small = 0, above = 0, inside = 0;
    for (u32 y = 0; y < H; ++y)
        for (u32 x = 0; x < W; ++x) {
            const post_f3 c = colorOf(POST_FIXTURE_GAMUT_CHART, x, y, W, H);
            const float comp[3] = {c.x, c.y, c.z};
            bool all = true;
            for (float q : comp) {
                if (q < -0.0225) ++below;
                if (q >= 0 && q < 0.01125) ++small;
                if (q > 2.88) ++above;
                if (!(q >= 0.01125 && q <= 2.88)) all = false;
            }
            if (all) ++inside;
        }
    CHECK(below >= 64u);
    CHECK(small >= 64u);
    CHECK(above >= 64u);
    CHECK(inside >= 64u);
}

TEST_CASE("F17 08a: the shift flag moves the pattern one pixel to the left") {
    CHECK(isRgb(colorOf(POST_FIXTURE_IMPULSE, 959, 540, 1920, 1080, POST_FIXTURE_FLAG_SHIFT), 1024.0f, 512.0f, 256.0f));
    CHECK(isGrey(colorOf(POST_FIXTURE_IMPULSE, 960, 540, 1920, 1080, POST_FIXTURE_FLAG_SHIFT), 0.0f));
    CHECK(isGrey(colorOf(POST_FIXTURE_EDGE, 1439, 0, 1920, 1080, POST_FIXTURE_FLAG_SHIFT), 4.0f));
}

TEST_CASE("F17 08a: an unknown fixture is black, at infinity and still") {
    for (u32 id : {0u, 7u}) {
        const u32 pts[2][2] = {{0, 0}, {640, 360}};
        for (const auto& p : pts) {
            CHECK(isGrey(colorOf(id, p[0], p[1], 1280, 720), 0.0f));
            CHECK(postFixtureDistance(id, p[0], p[1], 1280, 720) == 0.0f);
            CHECK(postFixtureDepth(id, p[0], p[1], 1280, 720, kNear) == 0.0f);
            CHECK(isXy(postFixtureMotion(id, p[0], p[1], 1280, 720), 0.0f, 0.0f));
        }
    }
}

TEST_CASE("F17 08a: depth and motion are laid out on the size they are given") {
    const u32 F = POST_FIXTURE_FOCUS_CHART, W = 1280, H = 720;
    CHECK(postFixtureDistance(F, 319, 0, W, H) == 6.0f);
    CHECK(postFixtureDistance(F, 320, 0, W, H) == 3.0f);
    CHECK(postFixtureDistance(F, 959, 359, W, H) == 6.0f);
    CHECK(postFixtureDistance(F, 640, 360, W, H) == 2.0f);
    CHECK(postFixtureDistance(F, 960, 360, W, H) == 3.0f);
    CHECK(absNear(postFixtureDepth(POST_FIXTURE_IMPULSE, 0, 0, W, H, kNear), 0.0083333));
}

TEST_CASE("F17 08a: the kernel calls the three shared functions once each, on their sizes and bind indices") {
    const std::string s = readSourceOrEmpty("shaders/post_fixture.metal");
    CHECK(countOf(s, "kernel void post_fixture(") == 1u);
    CHECK(countOf(s, "postFixtureColor(") == 1u);
    CHECK(countOf(s, "postFixtureDepth(") == 1u);
    CHECK(countOf(s, "postFixtureMotion(") == 1u);
    CHECK(countOf(s, "#include \"renderer/post/post_fixtures.h\"") == 1u);
    CHECK(countOf(s, "constant GPUPostChainParams &chain [[buffer(0)]]") == 1u);
    CHECK(countOf(s, "constant GPUPostFixtureParams &params [[buffer(1)]]") == 1u);
    CHECK(countOf(s, "texture2d<float, access::write> color [[texture(0)]]") == 1u);
    CHECK(countOf(s, "texture2d<float, access::write> depth [[texture(1)]]") == 1u);
    CHECK(countOf(s, "texture2d<float, access::write> motion [[texture(2)]]") == 1u);
    CHECK(countOf(s, "texture2d<float, access::write> unitExposure [[texture(3)]]") == 1u);
    CHECK(countOf(s, "postFixtureColor(params.fixture, gid.x, gid.y, chain.outputWidth, chain.outputHeight, params.flags)") == 1u);
    CHECK(countOf(s, "postFixtureDepth(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight, chain.nearPlane)") == 1u);
    CHECK(countOf(s, "postFixtureMotion(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight)") == 1u);
    CHECK(countOf(s, "if (gid.x < chain.renderWidth && gid.y < chain.renderHeight)") == 1u);
}

TEST_CASE("F17 08a: impulse-sweep holds 64 impulses with bilinear weights and exact energy") {
    const u32 S = POST_FIXTURE_IMPULSE_SWEEP, W = 1280, H = 720;
    u32 count = 0;
    double sr = 0, sg = 0, sb = 0;
    for (u32 y = 0; y < H; ++y)
        for (u32 x = 0; x < W; ++x) {
            const post_f3 c = colorOf(S, x, y, W, H);
            if (lit(c)) ++count;
            sr += c.x;
            sg += c.y;
            sb += c.z;
        }
    CHECK(count == 120u);
    CHECK(sr == 65536.0);
    CHECK(sg == 32768.0);
    CHECK(sb == 16384.0);
    CHECK(isRgb(colorOf(S, 332, 52, W, H), 1024.0f, 512.0f, 256.0f));
    CHECK(isGrey(colorOf(S, 333, 52, W, H), 0.0f));
    CHECK(isRgb(colorOf(S, 773, 140, W, H), 384.0f, 192.0f, 96.0f));
    CHECK(isRgb(colorOf(S, 774, 140, W, H), 640.0f, 320.0f, 160.0f));
    CHECK(isRgb(colorOf(S, 955, 668, W, H), 128.0f, 64.0f, 32.0f));
    CHECK(isRgb(colorOf(S, 956, 668, W, H), 896.0f, 448.0f, 224.0f));
    CHECK(isRgb(colorOf(S, 652, 232, 1920, 1080), 1024.0f, 512.0f, 256.0f));
    CHECK(isRgb(colorOf(S, 331, 52, W, H, POST_FIXTURE_FLAG_SHIFT), 1024.0f, 512.0f, 256.0f));
    CHECK(isGrey(colorOf(S, 332, 52, W, H, POST_FIXTURE_FLAG_SHIFT), 0.0f));
    u32 any = 0;
    for (u32 y = 0; y < 64; ++y)
        for (u32 x = 0; x < 64; ++x)
            if (lit(colorOf(S, x, y, 64, 64))) ++any;
    CHECK(any == 0u);
    u32 n700 = 0;
    double s700 = 0;
    for (u32 y = 0; y < 700; ++y)
        for (u32 x = 0; x < 700; ++x) {
            const post_f3 c = colorOf(S, x, y, 700, 700);
            if (lit(c)) ++n700;
            s700 += c.x;
        }
    CHECK(n700 == 120u);
    CHECK(s700 == 65536.0);
    CHECK(isRgb(colorOf(S, 42, 42, 700, 700), 1024.0f, 512.0f, 256.0f));
    CHECK(isRgb(colorOf(S, 666, 658, 700, 700), 896.0f, 448.0f, 224.0f));
    CHECK(postFixtureDistance(S, 332, 52, W, H) == 6.0f);
    CHECK(isXy(postFixtureMotion(S, 332, 52, W, H), 0.0f, 0.0f));
}

TEST_CASE("F17 08a: the impulses of the sweep are at least 87 columns or 88 rows apart") {
    const u32 W = 1280, H = 720;
    std::vector<std::pair<int, int>> pts;
    for (u32 y = 0; y < H; ++y)
        for (u32 x = 0; x < W; ++x)
            if (lit(colorOf(POST_FIXTURE_IMPULSE_SWEEP, x, y, W, H))) pts.emplace_back(int(x), int(y));
    REQUIRE(pts.size() == 120u);
    bool pairsOk = true;
    for (size_t i = 0; i < pts.size() && pairsOk; ++i)
        for (size_t j = i + 1; j < pts.size(); ++j) {
            const int dx = std::abs(pts[i].first - pts[j].first), dy = std::abs(pts[i].second - pts[j].second);
            if (!((dy == 0 && dx == 1) || dx >= 87 || dy >= 88)) {
                pairsOk = false;
                break;
            }
        }
    CHECK(pairsOk);
    bool rangesOk = true;
    for (const auto& p : pts)
        if (p.first < 332 || p.first > 956 || p.second < 52 || p.second > 668) rangesOk = false;
    CHECK(rangesOk);
}

TEST_CASE("F17 08a: the exported sample points equal the functions") {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/tests/f17/08a_fixture_points.json");
    REQUIRE(in.good());
    const Json doc = Json::parse(in);
    const Json& points = doc.at("points");
    REQUIRE(points.size() == 33u);
    const std::pair<const char*, u32> names[6] = {{"impulse", 1}, {"edge", 2}, {"focus-chart", 3},
                                                  {"motion-bars", 4}, {"gamut-chart", 5}, {"impulse-sweep", 6}};
    u32 perName[6] = {0, 0, 0, 0, 0, 0};
    for (const Json& p : points) {
        const std::string name = p.at("fixture").get<std::string>();
        u32 id = 0;
        for (int i = 0; i < 6; ++i)
            if (name == names[i].first) {
                id = names[i].second;
                ++perName[i];
            }
        REQUIRE(id != 0u);
        const u32 w = p.at("width").get<u32>(), h = p.at("height").get<u32>(), x = p.at("x").get<u32>(), y = p.at("y").get<u32>();
        const post_f3 c = postFixtureColor(id, x, y, w, h, 0);
        const post_f2 m = postFixtureMotion(id, x, y, w, h);
        const Json& col = p.at("color");
        const Json& mot = p.at("motion");
        INFO(name << " (" << x << ", " << y << ") " << w << "x" << h);
        CHECK(relNear(c.x, col[0].get<double>()));
        CHECK(relNear(c.y, col[1].get<double>()));
        CHECK(relNear(c.z, col[2].get<double>()));
        CHECK(relNear(postFixtureDistance(id, x, y, w, h), p.at("distance").get<double>()));
        CHECK(relNear(m.x, mot[0].get<double>()));
        CHECK(relNear(m.y, mot[1].get<double>()));
    }
    for (int i = 0; i < 6; ++i) CHECK(perName[i] >= 1u);
}
