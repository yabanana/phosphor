// F16 ticket 23: the opaque colour pyramid.  Maths of the shared header (levels, sizes, weights, taps, level 0), the reduce filter against
// an independent transcription of the ticket's formula, the parameter words, the capture extent, the R20 presence accounting, the graph
// shape (raw graph and through the real declaration), the capture-signal producers, the pyr-checker fixture and the launcher's acceptance
// of the command lines.  Every number is typed from the ticket or the brief, never produced by the code under test.  No GPU.
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "renderer/opaque_pyramid_math.h"
#include "renderer/opaque_pyramid_rules.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/material_validation.h"
#include "testbench/transparency_validation.h"
#include "testbench/scenario_catalogue.h"
#include "null_texture_manager.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

struct PyramidStateUnderTest : OpaquePyramidState {
    using OpaquePyramidState::update;
};

struct DepthStateUnderTest : OpaqueDepthCopyState {
    using OpaqueDepthCopyState::update;
};

constexpr u32 kNone = OPAQUE_PYRAMID_CORRUPT_NONE;
constexpr u32 kBox  = OPAQUE_PYRAMID_CORRUPT_BOX;

PyramidStateUnderTest presentPyramid(u32 w = 1280, u32 h = 720) {
    PyramidStateUnderTest s;
    s.update(true, true, w, h);
    return s;
}

// --- reduce transcriptions -----------------------------------------------------------------------------------------------------

struct PyrImage {
    u32                width = 0, height = 0;
    std::vector<float> rgb; // interleaved, row-major
    float at(u32 x, u32 y, u32 channel) const { return rgb[(static_cast<size_t>(y) * width + x) * 3 + channel]; }
};

PyrImage pyrBlank(u32 w, u32 h) {
    PyrImage image;
    image.width  = w;
    image.height = h;
    image.rgb.assign(static_cast<size_t>(w) * h * 3, 0.0f);
    return image;
}

// The kernel's loops transcribed with the header's tap and weight functions: float32, rows inner, columns outer.
PyrImage reduceHeader(const PyrImage& src, u32 level, u32 corrupt) {
    const u32 dw = opaquePyramidLevelSize(src.width, 1), dh = opaquePyramidLevelSize(src.height, 1);
    (void)level;
    PyrImage dst = pyrBlank(dw, dh);
    for (u32 y = 0; y < dh; ++y)
        for (u32 x = 0; x < dw; ++x) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (u32 c = 0; c < 4; ++c) {
                const u32 sx        = opaquePyramidTap(x, c, src.width);
                float     column[3] = {0.0f, 0.0f, 0.0f};
                for (u32 r = 0; r < 4; ++r) {
                    const u32 sy = opaquePyramidTap(y, r, src.height);
                    for (u32 k = 0; k < 3; ++k) column[k] += opaquePyramidWeight(r, corrupt) * src.at(sx, sy, k);
                }
                for (u32 k = 0; k < 3; ++k) acc[k] += opaquePyramidWeight(c, corrupt) * column[k];
            }
            for (u32 k = 0; k < 3; ++k) dst.rgb[(static_cast<size_t>(y) * dw + x) * 3 + k] = acc[k];
        }
    return dst;
}

// The ticket's formula: sum over r, c in -1..2 of w[r + 1] w[c + 1] src(clamp(2x + c, 0, sw - 1), clamp(2y + r, 0, sh - 1)), w = {1, 3, 3, 1} / 8,
// rows summed first, int coordinates.
PyrImage reduceIndependent(const PyrImage& src) {
    const float     literal[4] = {1.0f, 3.0f, 3.0f, 1.0f};
    const int       sw = static_cast<int>(src.width), sh = static_cast<int>(src.height);
    const int       dw = std::max(sw / 2, 1), dh = std::max(sh / 2, 1);
    PyrImage        dst = pyrBlank(static_cast<u32>(dw), static_cast<u32>(dh));
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int c = -1; c <= 2; ++c) {
                const int sx        = std::clamp(2 * x + c, 0, sw - 1);
                float     column[3] = {0.0f, 0.0f, 0.0f};
                for (int r = -1; r <= 2; ++r) {
                    const int sy = std::clamp(2 * y + r, 0, sh - 1);
                    for (u32 k = 0; k < 3; ++k) column[k] += (literal[r + 1] / 8.0f) * src.at(static_cast<u32>(sx), static_cast<u32>(sy), k);
                }
                for (u32 k = 0; k < 3; ++k) acc[k] += (literal[c + 1] / 8.0f) * column[k];
            }
            for (u32 k = 0; k < 3; ++k) dst.rgb[(static_cast<size_t>(y) * static_cast<size_t>(dw) + static_cast<size_t>(x)) * 3 + k] = acc[k];
        }
    return dst;
}

// Largest |a - b| / max(|b|, 1e-30) over every sample (the two images have the same size).
double maxRelative(const PyrImage& a, const PyrImage& b) {
    REQUIRE(a.width == b.width);
    REQUIRE(a.height == b.height);
    double worst = 0.0;
    for (size_t i = 0; i < a.rgb.size(); ++i) {
        const double reference = std::fabs(static_cast<double>(b.rgb[i]));
        worst = std::max(worst, std::fabs(static_cast<double>(a.rgb[i]) - static_cast<double>(b.rgb[i])) / std::max(reference, 1e-30));
    }
    return worst;
}

double maxAbsolute(const PyrImage& a, const PyrImage& b) {
    REQUIRE(a.rgb.size() == b.rgb.size());
    double worst = 0.0;
    for (size_t i = 0; i < a.rgb.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(a.rgb[i]) - static_cast<double>(b.rgb[i])));
    return worst;
}

// --- graph helpers -------------------------------------------------------------------------------------------------------------

int pyrPassIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

size_t pyrPassesNamed(const rg::RenderGraph& g, const std::string& name) {
    size_t n = 0;
    for (const rg::PassNode& p : g.passes()) n += p.name == name ? 1 : 0;
    return n;
}

const rg::PassBarriers* pyrBarriersAt(const rg::CompiledGraph& c, u32 position) {
    for (const rg::PassBarriers& pb : c.barriers)
        if (pb.position == position) return &pb;
    return nullptr;
}

// A compute pass "fog" that creates and writes an RGBA32Float 1280 x 720 colour (the source of the pyramid).
rg::TextureRef addFog(rg::RenderGraph& g) {
    rg::TextureRef fog;
    g.addPass("fog", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        fog = b.write(b.createTexture("fog colour", {rg::Format::RGBA32Float, 1280, 720}), rg::Usage::ShaderWrite, rg::StageDispatch);
    }, {});
    return fog;
}

// The pass writes a resource (ShaderWrite at StageDispatch) and also reads it (ShaderRead at StageDispatch) at the version it writes.
bool declaresReadAndWrite(const rg::PassNode& pass) {
    for (const rg::Access& w : pass.writes) {
        if (w.usage != rg::Usage::ShaderWrite || w.stages != rg::StageDispatch) continue;
        for (const rg::Access& r : pass.reads)
            if (r.resource == w.resource && r.version == w.version && r.usage == rg::Usage::ShaderRead && r.stages == rg::StageDispatch) return true;
    }
    return false;
}

bool hasBarrier(const rg::PassBarriers* pb, bool (*test)(const rg::Barrier&)) {
    if (!pb) return false;
    for (const rg::Barrier& b : pb->barriers)
        if (test(b)) return true;
    return false;
}

// --- launcher helpers (copies of tests/test_opaque_depth_copy.cpp under other names) -------------------------------------------

std::vector<std::string> pyrSplit(const std::string& line) {
    std::vector<std::string> out;
    std::istringstream       in(line);
    for (std::string token; in >> token;) out.push_back(token);
    return out;
}

bool pyrParseLine(const std::string& line, LaunchOptions& out, std::string& error) {
    std::vector<std::string> args = pyrSplit(line);
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

std::string pyrReplace(std::string text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE_MESSAGE(at != std::string::npos, from);
    text.replace(at, from.size(), to);
    return text;
}

// The fixture F of the brief (item 15), in order.
const char* const fixtureLiteral =
    "--scene procedural --bench 2 --material-scenario pyr-checker --render-path visibility --geometry-path mesh --rt off --shadows off "
    "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 "
    "--frames 4 --warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-opaque-pyramid";

std::string pyrFixture() { return fixtureLiteral; }

std::string levelCapture(u32 k) {
    const std::string n = std::to_string(k);
    return " --capture-linear out/level" + n + ".pfm --capture-linear-frame 3 --capture-linear-signal opaque-pyramid --capture-linear-level " + n +
           " --report out/report-level" + n + ".json";
}

std::string opaqueCapture() {
    return " --capture-linear out/opaque.pfm --capture-linear-frame 3 --capture-linear-signal opaque --report out/report-opaque.json";
}

std::string reactiveCapture(const std::string& s) {
    return " --capture-linear out/reactive-" + s + ".pfm --capture-linear-frame 3 --capture-linear-signal reactive --report out/report-reactive-" + s +
           ".json";
}

// A cell of the fixture: 2.0 when floor((x + 4.8) / 0.4) + floor((y + 1.2) / 0.4) is even, else 1.0 (the ticket's L(x, y), in double).
double ticketLuminance(double x, double y) {
    const long column = static_cast<long>(std::floor((x + 4.8) / 0.4));
    const long row    = static_cast<long>(std::floor((y + 1.2) / 0.4));
    return (column + row) % 2 == 0 ? 2.0 : 1.0;
}

struct PyrWorld {
    GpuScene                scene;
    ECS                     ecs;
    test::NullTextureManager textures;
};

} // namespace

// --- a. maths ------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: level counts") {
    struct Row {
        u32 w, h, levels;
    };
    const Row rows[] = {{1280, 720, 11}, {1920, 1080, 11}, {1, 1, 1}, {2, 1, 2}, {3, 3, 2}, {8, 8, 4}, {45, 22, 6}, {37, 23, 6}, {4096, 1, 13}, {0, 0, 0}};
    for (const Row& r : rows) {
        CAPTURE(r.w);
        CAPTURE(r.h);
        CHECK(opaquePyramidLevels(r.w, r.h) == r.levels);
    }
}

TEST_CASE("F16 23: level sizes follow max(size >> level, 1)") {
    const u32 w720[11]  = {1280, 640, 320, 160, 80, 40, 20, 10, 5, 2, 1};
    const u32 h720[11]  = {720, 360, 180, 90, 45, 22, 11, 5, 2, 1, 1};
    const u32 w1080[11] = {1920, 960, 480, 240, 120, 60, 30, 15, 7, 3, 1};
    const u32 h1080[11] = {1080, 540, 270, 135, 67, 33, 16, 8, 4, 2, 1};
    for (u32 l = 0; l < 11; ++l) {
        CAPTURE(l);
        CHECK(opaquePyramidLevelSize(1280, l) == w720[l]);
        CHECK(opaquePyramidLevelSize(720, l) == h720[l]);
        CHECK(opaquePyramidLevelSize(1920, l) == w1080[l]);
        CHECK(opaquePyramidLevelSize(1080, l) == h1080[l]);
    }
    CHECK(opaquePyramidLevelSize(1280, 32) == 1);
    CHECK(opaquePyramidLevelSize(1280, 40) == 1);
}

TEST_CASE("F16 23: weights {1, 3, 3, 1} / 8 and the box control, each summing to exactly 1") {
    const float filter[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    const float box[4]    = {0.0f, 0.5f, 0.5f, 0.0f};
    float       sumFilter = 0.0f, sumBox = 0.0f;
    for (u32 tap = 0; tap < 4; ++tap) {
        CAPTURE(tap);
        CHECK(opaquePyramidWeight(tap, kNone) == filter[tap]);
        CHECK(opaquePyramidWeight(tap, kBox) == box[tap]);
        sumFilter += opaquePyramidWeight(tap, kNone);
        sumBox += opaquePyramidWeight(tap, kBox);
    }
    CHECK(sumFilter == 1.0f);
    CHECK(sumBox == 1.0f);
}

TEST_CASE("F16 23: taps are clamp(2 dst + tap - 1, 0, srcSize - 1)") {
    struct Row {
        u32 dst, srcSize, taps[4];
    };
    const Row rows[] = {{0, 1280, {0, 0, 1, 2}},         {639, 1280, {1277, 1278, 1279, 1279}}, {21, 45, {41, 42, 43, 44}},
                        {66, 135, {131, 132, 133, 134}}, {0, 2, {0, 0, 1, 1}},                  {0, 1, {0, 0, 0, 0}}};
    for (const Row& r : rows) {
        CAPTURE(r.dst);
        CAPTURE(r.srcSize);
        for (u32 tap = 0; tap < 4; ++tap) {
            CAPTURE(tap);
            CHECK(opaquePyramidTap(r.dst, tap, r.srcSize) == r.taps[tap]);
        }
    }
}

TEST_CASE("F16 23: the non-finite test is a bit-pattern test") {
    for (u32 bits : {0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u}) {
        CAPTURE(bits);
        CHECK(opaquePyramidNonFinite(bits));
    }
    for (u32 bits : {0x7f7fffffu, 0x00000000u, 0x80000000u, 0x3f800000u, 0x00000001u}) {
        CAPTURE(bits);
        CHECK_FALSE(opaquePyramidNonFinite(bits));
    }
}

TEST_CASE("F16 23: level 0 is a clamp to [0, 65504] with non-finite values mapped to 0") {
    auto level0 = [](float v) { return opaquePyramidLevel0(v, std::bit_cast<u32>(v)); };
    CHECK(level0(2.0f) == 2.0f);
    CHECK(level0(0.035f) == 0.035f);
    CHECK(level0(-1.0f) == 0.0f);
    CHECK(level0(70000.0f) == 65504.0f);
    CHECK(level0(65504.0f) == 65504.0f);
    CHECK(level0(FLT_MAX) == 65504.0f);
    CHECK(level0(std::numeric_limits<float>::infinity()) == 0.0f);
    CHECK(level0(-std::numeric_limits<float>::infinity()) == 0.0f);
    CHECK(level0(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(level0(-0.0f) == 0.0f); // the sign of a zero result is not specified; +0 == -0
    CHECK(kOpaquePyramidMaxValue == 65504.0f);
    CHECK(kOpaquePyramidGroup == 16);
}

// --- b. reduce -----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: a constant image stays constant under both transcriptions") {
    PyrImage image = pyrBlank(13, 9);
    std::fill(image.rgb.begin(), image.rgb.end(), 7.0f);
    const PyrImage header      = reduceHeader(image, 1, kNone);
    const PyrImage independent = reduceIndependent(image);
    for (const PyrImage* r : {&header, &independent}) {
        CHECK(r->width == 6);
        CHECK(r->height == 4);
        REQUIRE(r->rgb.size() == 6u * 4u * 3u);
        for (float v : r->rgb) CHECK(v == 7.0f);
    }
}

TEST_CASE("F16 23: impulse response {9, 3, 3, 1} / 64 and the box control") {
    PyrImage image = pyrBlank(8, 8);
    image.rgb[(2u * 8u + 2u) * 3u + 0u] = 1.0f;
    for (int pass = 0; pass < 2; ++pass) {
        const PyrImage r = pass == 0 ? reduceHeader(image, 1, kNone) : reduceIndependent(image);
        CAPTURE(pass);
        REQUIRE(r.width == 4);
        REQUIRE(r.height == 4);
        float sum = 0.0f;
        for (u32 y = 0; y < 4; ++y)
            for (u32 x = 0; x < 4; ++x) {
                const float v = r.at(x, y, 0);
                sum += v;
                if (x == 1 && y == 1) CHECK(v == 9.0f / 64.0f);
                else if ((x == 0 && y == 1) || (x == 1 && y == 0)) CHECK(v == 3.0f / 64.0f);
                else if (x == 0 && y == 0) CHECK(v == 1.0f / 64.0f);
                else CHECK(v == 0.0f);
            }
        CHECK(sum == 0.25f);
    }
    const PyrImage boxed = reduceHeader(image, 1, kBox);
    for (u32 y = 0; y < 4; ++y)
        for (u32 x = 0; x < 4; ++x) CHECK(boxed.at(x, y, 0) == (x == 1 && y == 1 ? 0.25f : 0.0f));
}

TEST_CASE("F16 23: a 37 x 23 random image reduced to 1 x 1, header equals the independent formula; the box differs") {
    PyrImage image = pyrBlank(37, 23);
    u32      s     = 1;
    for (float& v : image.rgb) {
        s = 1664525u * s + 1013904223u;
        v = static_cast<float>((s >> 8) & 0xffffu) / 16384.0f;
    }
    const u32 widths[6]  = {37, 18, 9, 4, 2, 1};
    const u32 heights[6] = {23, 11, 5, 2, 1, 1};
    PyrImage  current    = image;
    CHECK(current.width == widths[0]);
    CHECK(current.height == heights[0]);
    for (u32 level = 1; level < 6; ++level) {
        const PyrImage header      = reduceHeader(current, level, kNone);
        const PyrImage independent = reduceIndependent(current);
        CAPTURE(level);
        REQUIRE(header.width == widths[level]);
        REQUIRE(header.height == heights[level]);
        REQUIRE(independent.width == widths[level]);
        REQUIRE(independent.height == heights[level]);
        CHECK(maxRelative(header, independent) <= 1e-6);
        current = header;
    }
    // Negative control: the box's level 1 is not the filter's level 1.
    const PyrImage boxLevel1    = reduceHeader(image, 1, kBox);
    const PyrImage filterLevel1 = reduceIndependent(image);
    CHECK(maxAbsolute(boxLevel1, filterLevel1) > 1e-3);
}

// --- c. parameters -------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: the parameter words of every level") {
    auto check = [](const GPUOpaquePyramidParams& p, u32 sw, u32 sh, u32 dw, u32 dh, u32 level, u32 levels, u32 corrupt) {
        CHECK(p.srcSize[0] == sw);
        CHECK(p.srcSize[1] == sh);
        CHECK(p.dstSize[0] == dw);
        CHECK(p.dstSize[1] == dh);
        CHECK(p.dstLevel == level);
        CHECK(p.levels == levels);
        CHECK(p.corrupt == corrupt);
        CHECK(p.pad == 0);
    };
    check(opaquePyramidParam(1280, 720, 0, kNone), 1280, 720, 1280, 720, 0, 11, 0);
    check(opaquePyramidParam(1280, 720, 4, kNone), 160, 90, 80, 45, 4, 11, 0);
    check(opaquePyramidParam(1280, 720, 5, kNone), 80, 45, 40, 22, 5, 11, 0);
    check(opaquePyramidParam(1280, 720, 10, kNone), 2, 1, 1, 1, 10, 11, 0);
    check(opaquePyramidParam(1920, 1080, 4, kNone), 240, 135, 120, 67, 4, 11, 0);
    for (u32 l = 0; l < 11; ++l) CHECK(opaquePyramidParam(1280, 720, l, kBox).corrupt == 1);
    CHECK(offsetof(GPUOpaquePyramidParams, corrupt) == 24);
    CHECK(sizeof(GPUOpaquePyramidParams) == 32);
}

// --- d. capture extent ---------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: the extent of a captured level, and the refusal of a missing one") {
    struct Row {
        u32 level, w, h, ew, eh;
    };
    const Row rows[] = {{0, 1280, 720, 1280, 720}, {5, 1280, 720, 40, 22}, {10, 1280, 720, 1, 1}, {4, 1920, 1080, 120, 67}, {10, 1920, 1080, 1, 1}};
    for (const Row& r : rows) {
        CAPTURE(r.level);
        CAPTURE(r.w);
        const OpaquePyramidExtent e = opaquePyramidCaptureExtent(r.level, r.w, r.h);
        CHECK(e.width == r.ew);
        CHECK(e.height == r.eh);
    }
    CHECK_THROWS_WITH_AS(static_cast<void>(opaquePyramidCaptureExtent(11, 1280, 720)),
                         "linear capture signal opaque-pyramid has no level 11 at 1280x720 (11 levels)", std::invalid_argument);
}

// --- e. state ------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: absence, 200 updates without a requester create nothing") {
    PyramidStateUnderTest s;
    for (u32 f = 0; f < 100; ++f) s.update(false, false, 1280, 720);
    for (u32 f = 0; f < 100; ++f) s.update(false, true, 1280, 720);
    CHECK_FALSE(s.requested());
    CHECK_FALSE(s.present());
    CHECK(s.version() == 0);
    CHECK(s.levels() == 0);
    CHECK(s.width() == 0);
    CHECK(s.height() == 0);
    CHECK(s.bytes() == 0);
    CHECK(s.deferredFrames() == 0);
}

TEST_CASE("F16 23: R20 presence, one flip when both pipelines become final, deferred frames counted") {
    PyramidStateUnderTest s;
    for (u32 f = 0; f < 60; ++f) {
        s.update(true, f >= 3, 1280, 720);
        CAPTURE(f);
        CHECK(s.version() == (f < 3 ? 0u : 1u));
        CHECK(s.present() == (f >= 3));
    }
    CHECK(s.deferredFrames() == 3);
    CHECK(s.requested());
    CHECK(s.ready());
    CHECK(s.levels() == 11);
    CHECK(s.width() == 1280);
    CHECK(s.height() == 720);
    CHECK(s.bytes() == 9830104);
}

TEST_CASE("F16 23: R20 negative control, the --pipeline-sync twin has no deferred frame") {
    PyramidStateUnderTest s;
    for (u32 f = 0; f < 60; ++f) s.update(true, true, 1280, 720);
    CHECK(s.deferredFrames() == 0);
    CHECK(s.version() == 1);
    CHECK(s.bytes() == 9830104);
}

TEST_CASE("F16 23: 1080p and the request dropped while present") {
    PyramidStateUnderTest s;
    s.update(true, true, 1920, 1080);
    CHECK(s.levels() == 11);
    CHECK(s.width() == 1920);
    CHECK(s.height() == 1080);
    CHECK(s.bytes() == 22117240);
    REQUIRE(s.version() == 1);
    s.update(false, true, 1920, 1080);
    CHECK(s.version() == 2);
    CHECK(s.bytes() == 0);
    CHECK(s.levels() == 0);
    CHECK_FALSE(s.present());
    CHECK(s.deferredFrames() == 0);
}

TEST_CASE("F16 23: bytes equal the graph's estimate of the transient") {
    const PyramidStateUnderTest a = presentPyramid(1280, 720);
    const PyramidStateUnderTest b = presentPyramid(1920, 1080);
    CHECK(a.bytes() == rg::TextureDesc{rg::Format::RGBA16Float, 1280, 720, 1, a.levels()}.estimatedBytes());
    CHECK(b.bytes() == rg::TextureDesc{rg::Format::RGBA16Float, 1920, 1080, 1, b.levels()}.estimatedBytes());
}

// --- f. graph ------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: graph, a state that is not present adds nothing") {
    rg::RenderGraph      g;
    const rg::TextureRef fog    = addFog(g);
    const size_t         before = g.passes().size();
    const PyramidStateUnderTest none;
    CHECK_FALSE(addOpaquePyramidPass(g, none, fog, {}).valid());
    CHECK(g.passes().size() == before);
    PyramidStateUnderTest deferred; // requested, pipelines not final (R20)
    deferred.update(true, false, 1280, 720);
    CHECK_FALSE(addOpaquePyramidPass(g, deferred, fog, {}).valid());
    CHECK(g.passes().size() == before);
    CHECK(pyrPassesNamed(g, "Opaque colour pyramid") == 0);
}

TEST_CASE("F16 23: graph, present: one side-effect compute pass with exact accesses, the mip chain and the dispatch barrier") {
    rg::RenderGraph      g;
    const rg::TextureRef fog = addFog(g);
    const PyramidStateUnderTest s = presentPyramid();
    const rg::TextureRef pyramid = addOpaquePyramidPass(g, s, fog, {});
    CHECK(pyramid.valid());
    REQUIRE(g.passes().size() == 2);
    CHECK(pyrPassesNamed(g, "Opaque colour pyramid") == 1);
    CHECK(pyrPassesNamed(g, std::string(f16::pass::kOpaqueColourPyramid)) == 1);
    const int index = pyrPassIndex(g, "Opaque colour pyramid");
    REQUIRE(index >= 0);
    const rg::PassNode& p = g.passes()[static_cast<size_t>(index)];
    CHECK(p.type == rg::PassType::Compute);
    CHECK(p.sideEffect);
    REQUIRE(p.reads.size() == 2);
    CHECK(p.reads[0].resource == fog.resource);
    CHECK(p.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(p.reads[0].stages == rg::StageDispatch);
    CHECK(p.reads[1].resource == pyramid.resource);
    CHECK(p.reads[1].version == pyramid.version);
    CHECK(p.reads[1].usage == rg::Usage::ShaderRead);
    CHECK(p.reads[1].stages == rg::StageDispatch);
    REQUIRE(p.writes.size() == 1);
    CHECK(p.writes[0].resource == pyramid.resource);
    CHECK(p.writes[0].version == pyramid.version);
    CHECK(p.writes[0].usage == rg::Usage::ShaderWrite);
    CHECK(p.writes[0].stages == rg::StageDispatch);
    CHECK(p.writes[0].resource != fog.resource);
    const rg::ResourceNode& r = g.resources()[pyramid.resource];
    CHECK(r.texture == rg::TextureDesc{rg::Format::RGBA16Float, 1280, 720, 1, 11, 1});
    CHECK(r.texture.estimatedBytes() == 9830104);
    CHECK(p.profileShaders == std::vector<std::string>{"opaque_pyramid_level0", "opaque_pyramid_reduce"});

    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 position    = c.position(static_cast<u32>(index));
    const u32 fogPosition = c.position(static_cast<u32>(pyrPassIndex(g, "fog")));
    REQUIRE(position != ~0u);
    REQUIRE(fogPosition != ~0u);
    CHECK(position > fogPosition);
    // The compiler drops self edges, so the evidence is the declaration itself: one resource read AND written by the pass.
    CHECK(declaresReadAndWrite(p));
    const rg::PassBarriers* pb = pyrBarriersAt(c, position);
    REQUIRE(pb != nullptr);
    CHECK(hasBarrier(pb, [](const rg::Barrier& b) { return (b.afterStages & rg::StageDispatch) != 0 && (b.beforeStages & rg::StageDispatch) != 0; }));
}

TEST_CASE("F16 23: graph, control: the declaration check fails when the pass does not read what it writes") {
    rg::RenderGraph g;
    g.addPass("write only", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        rg::TextureRef chain = b.createTexture("chain", {rg::Format::RGBA16Float, 64, 64, 1, 3});
        chain                = b.write(chain, rg::Usage::ShaderWrite, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    REQUIRE(g.passes().size() == 1);
    CHECK_FALSE(declaresReadAndWrite(g.passes()[0]));
    rg::RenderGraph h;
    h.addPass("read and write", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        rg::TextureRef chain = b.createTexture("chain", {rg::Format::RGBA16Float, 64, 64, 1, 3});
        chain                = b.write(chain, rg::Usage::ShaderWrite, rg::StageDispatch);
        b.read(chain, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    REQUIRE(h.passes().size() == 1);
    CHECK(declaresReadAndWrite(h.passes()[0]));
}

TEST_CASE("F16 23: graph, consumers of the pyramid: a fragment reader behind a queue barrier and a compute capture") {
    rg::RenderGraph      g;
    const rg::TextureRef fog = addFog(g);
    const PyramidStateUnderTest s = presentPyramid();
    const rg::TextureRef pyramid = addOpaquePyramidPass(g, s, fog, {});
    REQUIRE(pyramid.valid());
    g.addPass("raster consumer", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        b.read(pyramid, rg::Usage::ShaderRead, rg::StageFragment);
        b.writeColor(b.createTexture("consumer colour", {rg::Format::RGBA16Float, 1280, 720}), 0, rg::LoadIntent::Clear);
        b.setSideEffect();
    }, {});
    g.addPass("capture", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        b.read(pyramid, rg::Usage::ShaderRead, rg::StageDispatch);
        const rg::BufferRef out = b.createBuffer("capture buffer", {1024});
        b.write(out, rg::Usage::ShaderWrite, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 pyramidPosition = c.position(static_cast<u32>(pyrPassIndex(g, "Opaque colour pyramid")));
    const u32 rasterPosition  = c.position(static_cast<u32>(pyrPassIndex(g, "raster consumer")));
    const u32 capturePosition = c.position(static_cast<u32>(pyrPassIndex(g, "capture")));
    REQUIRE(pyramidPosition != ~0u);
    REQUIRE(rasterPosition != ~0u);
    REQUIRE(capturePosition != ~0u);
    CHECK(pyramidPosition < rasterPosition);
    CHECK(pyramidPosition < capturePosition);
    const rg::PassBarriers* pb = pyrBarriersAt(c, rasterPosition);
    REQUIRE(pb != nullptr);
    CHECK(hasBarrier(pb, [](const rg::Barrier& b) {
        return b.scope == rg::BarrierScope::Queue && b.afterStages == rg::StageDispatch && b.beforeStages == rg::StageFragment;
    }));
}

TEST_CASE("F16 23: graph, a created mip chain may be written and then read by its own pass; reading before the write is refused") {
    {
        rg::RenderGraph g;
        g.addPass("self", rg::PassType::Compute, [&](rg::PassBuilder& b) {
            rg::TextureRef chain = b.createTexture("chain", {rg::Format::RGBA16Float, 64, 64, 1, 3});
            chain                = b.write(chain, rg::Usage::ShaderWrite, rg::StageDispatch);
            b.read(chain, rg::Usage::ShaderRead, rg::StageDispatch);
            b.setSideEffect();
        }, {});
        CHECK(g.errors().empty());
        const rg::CompiledGraph c = rg::compile(g);
        CHECK(c.ok);
    }
    // Negative control: the same chain read at version 0 before anything wrote it.
    rg::RenderGraph g;
    g.addPass("early", rg::PassType::Compute, [&](rg::PassBuilder& b) {
        const rg::TextureRef chain = b.createTexture("chain", {rg::Format::RGBA16Float, 64, 64, 1, 3});
        b.read(chain, rg::Usage::ShaderRead, rg::StageDispatch);
        b.setSideEffect();
    }, {});
    const rg::CompiledGraph c = rg::compile(g);
    CHECK_FALSE(c.ok);
    bool refused = false;
    for (const std::string& e : g.errors()) refused = refused || e.find("read before anything wrote it") != std::string::npos;
    CHECK(refused);
}

TEST_CASE("F16 23: graph, the lane: the depth copy of 23b and the pyramid are independent passes") {
    rg::RenderGraph g;
    rg::TextureRef  depth;
    g.addPass("raster", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.writeDepth(b.createTexture("depth", {rg::Format::Depth32Float, 1280, 720, 1, 1, 1}), rg::LoadIntent::Clear);
    }, {});
    const rg::TextureRef fog = addFog(g);
    DepthStateUnderTest  depthState;
    depthState.update(OpaqueDepthCopyState::Debug, true, false, 1280, 720);
    const rg::TextureRef copy = addOpaqueDepthCopyPasses(g, depthState, depth, depth, {}, {});
    const PyramidStateUnderTest s = presentPyramid();
    const rg::TextureRef pyramid = addOpaquePyramidPass(g, s, fog, {});
    CHECK(copy.valid());
    CHECK(pyramid.valid());
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const int copyIndex    = pyrPassIndex(g, "Opaque depth copy");
    const int pyramidIndex = pyrPassIndex(g, "Opaque colour pyramid");
    REQUIRE(copyIndex >= 0);
    REQUIRE(pyramidIndex >= 0);
    CHECK(c.position(static_cast<u32>(copyIndex)) != ~0u);
    CHECK(c.position(static_cast<u32>(pyramidIndex)) != ~0u);
    for (const rg::Dependency& d : c.dependencies) {
        const bool between = (d.from == static_cast<u32>(copyIndex) && d.to == static_cast<u32>(pyramidIndex)) ||
                             (d.from == static_cast<u32>(pyramidIndex) && d.to == static_cast<u32>(copyIndex));
        CHECK_FALSE(between);
    }
}

// --- g. producers --------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: capture-signal producers of 13, 14 and 15") {
    for (u32 id : {13u, 14u, 15u}) {
        CAPTURE(id);
        CHECK(f16CaptureSignalHasProducer(id));
    }
    for (u32 id : {0u, 12u, 21u}) {
        CAPTURE(id);
        CHECK_FALSE(f16CaptureSignalHasProducer(id));
    }
}

// --- h. bench ------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: pyr-checker is accepted, its variants are refused, and it is not one of the ten names") {
    CHECK(TransparencyValidation::validScenario("pyr-checker"));
    for (const char* bad : {"pyr-checker/bg=1", "pyr-checker/dup=1", "pyr-checker/", "pyr-check"}) {
        CAPTURE(bad);
        CHECK_FALSE(TransparencyValidation::validScenario(bad));
    }
    CHECK(TransparencyValidation::scenarios().size() == 10);
    for (std::string_view name : TransparencyValidation::scenarios()) CHECK(name != "pyr-checker");
}

TEST_CASE("F16 23: pyr-checker spec") {
    const TransparencyScenarioSpec s = TransparencyValidation::spec("pyr-checker");
    CHECK(s.base == "pyr-checker");
    CHECK(s.pyramidChecker);
    CHECK(s.planes == 0);
    CHECK(s.quads == 0);
    CHECK(s.environment == 0.0f);
    CHECK(s.pointLights.empty());
    CHECK(s.toggleTarget.empty());
    for (std::string_view name : TransparencyValidation::scenarios()) {
        CAPTURE(name);
        CHECK_FALSE(TransparencyValidation::spec(name).pyramidChecker);
    }
    CHECK(materialScenario("pyr-checker").environment == 0.0f);
    CHECK(TransparencyValidation::environmentRadiance("pyr-checker") == 0.0f);
}

TEST_CASE("F16 23: pyr-checker setup, 24 x 16 unlit opaque cells whose colour follows the ticket's L(x, y)") {
    PyrWorld               w;
    TransparencyValidation bench("pyr-checker");
    bench.setup(w.ecs, w.scene, w.textures);
    CHECK(bench.backdrop().size() == 384);
    CHECK(bench.blended().empty());
    CHECK(bench.occluder() == INVALID_ENTITY);
    CHECK(bench.pointLight() == INVALID_ENTITY);
    const std::optional<u32> brightIndex = w.scene.findMaterial("pyr-checker-bright");
    const std::optional<u32> dimIndex    = w.scene.findMaterial("pyr-checker-dim");
    REQUIRE(brightIndex.has_value());
    REQUIRE(dimIndex.has_value());
    const GPUMaterial& bright = w.scene.materials()[brightIndex.value_or(0)];
    const GPUMaterial& dim    = w.scene.materials()[dimIndex.value_or(0)];
    for (int k = 0; k < 3; ++k) {
        CHECK(bright.emissive[k] == 2.0f);
        CHECK(dim.emissive[k] == 1.0f);
    }
    CHECK((bright.flags & MATERIAL_FLAG_UNLIT) != 0);
    CHECK((bright.flags & MATERIAL_FLAG_BLEND) == 0);
    CHECK((dim.flags & MATERIAL_FLAG_UNLIT) != 0);
    CHECK((dim.flags & MATERIAL_FLAG_BLEND) == 0);
    REQUIRE(bench.backdrop().size() == 384);
    for (int row = 0; row < 16; ++row)
        for (int column = 0; column < 24; ++column) {
            const size_t   index = static_cast<size_t>(row) * 24u + static_cast<size_t>(column);
            const EntityID e     = bench.backdrop()[index];
            CAPTURE(row);
            CAPTURE(column);
            const TransformComponent&    t  = w.ecs.getComponent<TransformComponent>(e);
            const MeshInstanceComponent& mi = w.ecs.getComponent<MeshInstanceComponent>(e);
            const double x = -4.8 + 0.4 * (column + 0.5), y = -1.2 + 0.4 * (row + 0.5);
            CHECK(std::fabs(static_cast<double>(t.position.x) - x) < 1e-5);
            CHECK(std::fabs(static_cast<double>(t.position.y) - y) < 1e-5);
            CHECK(std::fabs(static_cast<double>(t.position.z) + 3.0) < 1e-5);
            CHECK(t.scale.x == 0.4f);
            CHECK(t.scale.y == 0.4f);
            CHECK(t.scale.z == 1.0f);
            const GPUMaterial& m = w.scene.materials()[mi.materialIndex];
            CHECK(static_cast<double>(m.emissive[0]) == ticketLuminance(x, y));
        }
}

TEST_CASE("F16 23: pyr-checker camera and cell size on screen") {
    const TransparencyValidation bench("pyr-checker");
    const CameraSetup            camera = bench.getDefaultCamera();
    CHECK(camera.position.x == 0.0f);
    CHECK(camera.position.y == 1.0f);
    CHECK(camera.position.z == 4.0f);
    CHECK(camera.target.x == 0.0f);
    CHECK(camera.target.y == 1.0f);
    CHECK(camera.target.z == 0.0f);
    CHECK(camera.distance == 4.0f);
    CHECK_FALSE(camera.orbit);
    const double pixels = 0.4 / (2.0 * 7.0 * std::tan(30.0 * 3.14159265358979323846 / 180.0) / 720.0);
    CHECK(std::fabs(pixels - 35.6) < 0.05);
}

// --- i. launcher ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 23: the command lines of the pyramid rigs are accepted by the launcher (directive R19) and the controls are refused") {
    struct Line {
        std::string text;
        bool        pyramid;
        u32         level;
    };
    const std::string noPyramid = pyrReplace(pyrFixture(), " --debug-opaque-pyramid", "");
    const std::string temporal  = pyrReplace(pyrFixture(), "--upscaler native", "--upscaler temporal");
    const std::string bandA     = pyrReplace(pyrReplace(pyrReplace(noPyramid, "--resolution 1280x720", "--resolution 1920x1080"), "--frames 4", "--frames 256"),
                                             "--warmup 0", "--warmup 128");
    const std::vector<Line> lines{
        {pyrFixture() + levelCapture(0), true, 0},
        {pyrFixture() + levelCapture(10), true, 10},
        {pyrFixture() + opaqueCapture(), true, 0},
        {pyrReplace(pyrFixture(), "--resolution 1280x720", "--resolution 1920x1080") + levelCapture(10), true, 10},
        {pyrFixture() + " --debug-meshlets 1 --debug-meshlets-corrupt count" + levelCapture(3), true, 3},
        {pyrFixture() + " --force-family apple9" + levelCapture(3), true, 3},
        {pyrReplace(pyrFixture(), "--rt off --shadows off --lighting legacy", "--rt on --shadows rt --lighting restir") + levelCapture(3), true, 3},
        {temporal + levelCapture(3), true, 3},
        {temporal + reactiveCapture("on"), true, 0},
        {pyrReplace(temporal, " --debug-opaque-pyramid", "") + reactiveCapture("off"), false, 0},
        {pyrFixture() + " --atmosphere on --fog on --clouds on" + levelCapture(3), true, 3},
        {pyrFixture() + " --debug-async-compute" + levelCapture(3), true, 3},
        {pyrFixture() + " --debug-graph-transients" + levelCapture(3), true, 3},
        {pyrFixture() + " --debug-opaque-pyramid-corrupt box" + levelCapture(1), true, 1},
        // presence: no --pipeline-sync, 60 frames, then --no-pipeline-archive and the report
        {pyrReplace(pyrReplace(pyrFixture(), " --pipeline-sync", ""), "--frames 4", "--frames 60") + " --no-pipeline-archive --report out/presence.json", true, 0},
        // band A (no flag) and band B (the flag), 1080p, 256 frames after 128 warm-up frames
        {bandA + " --gpu-timing-serial", false, 0},
        {bandA + " --gpu-timing-serial --debug-opaque-pyramid", true, 0},
    };
    for (const Line& line : lines) {
        CAPTURE(line.text);
        LaunchOptions o;
        std::string   error;
        const bool    ok = pyrParseLine(line.text, o, error);
        CAPTURE(error);
        CHECK(ok);
        CHECK(o.debugOpaquePyramid == line.pyramid);
        CHECK(o.captureLinearLevel == line.level);
    }
    {
        LaunchOptions o;
        std::string   error;
        REQUIRE(pyrParseLine(pyrFixture() + " --debug-opaque-pyramid-corrupt box" + levelCapture(1), o, error));
        CHECK(o.debugOpaquePyramidCorrupt == OPAQUE_PYRAMID_CORRUPT_BOX);
    }
    // Negative controls: each refusal names the stated options.
    {
        LaunchOptions o;
        std::string   error;
        CHECK_FALSE(pyrParseLine(pyrFixture() + " --transparency off", o, error));
        CHECK(error.find("--debug-opaque-pyramid") != std::string::npos);
        CHECK(error.find("--transparency") != std::string::npos);
    }
    {
        LaunchOptions o;
        std::string   error;
        CHECK_FALSE(pyrParseLine(pyrFixture() + " --capture-linear out/x.pfm --capture-linear-frame 3 --capture-linear-signal opaque --capture-linear-level 3", o,
                                 error));
        CHECK(error.find("--capture-linear-level") != std::string::npos);
    }
    {
        LaunchOptions o;
        std::string   error;
        CHECK_FALSE(pyrParseLine(pyrReplace(pyrFixture(), "--material-scenario pyr-checker", "--material-scenario pyr-checker/bg=1"), o, error));
        CHECK(error.find("--material-scenario") != std::string::npos);
    }
}
