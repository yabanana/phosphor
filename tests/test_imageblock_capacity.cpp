// F16 ticket 07: explicit imageblocks in the render graph.  The measured rows (ticket 02's 16 rows and the F16-S1 first-refused sizes)
// are asserted THROUGH the graph compiler: a standalone raster pass declares the tile, the explicit bytes and the colour formats, and
// the test reads compile()'s errors and RenderGroup::sampleLength.  Rows are typed from the ticket text, never produced by calling the
// code under test.

#include "rendergraph/optimizer/optimizer.h"
#include "rendergraph/render_graph.h"
#include "rendergraph/tbdr_passes.h"

#include <doctest/doctest.h>

#include <string>
#include <vector>

using namespace phosphor;
using namespace phosphor::rg;

namespace {

struct Row {
    u32 tileWidth, tileHeight, explicitBytes;
    std::vector<Format> colours;
    bool fits;
    u32 sampleLength; // expected explicit + roundUp8(sum of the colour bytes); 0 when refused
};

// Format shorthands (bytes per pixel in the comment).
constexpr Format R8   = Format::R8Unorm;      // 1
constexpr Format C8   = Format::RGBA8Unorm;   // 4
constexpr Format C16  = Format::RGBA16Float;  // 8
constexpr Format C32  = Format::RGBA32Float;  // 16

TextureDesc attachmentDesc(Format f) {
    TextureDesc d;
    d.format = f;
    d.width  = 256;
    d.height = 128;
    return d;
}

struct Built {
    RenderGraph graph;
    CompiledGraph compiled;
};

// One standalone raster pass "Probe" with the given tile, explicit bytes and colour formats (+ an optional depth attachment).
void declare(RenderGraph& g, u32 tw, u32 th, u32 explicitBytes, const std::vector<Format>& colours, bool depth = false) {
    g.addPass(
        "Probe", PassType::Raster,
        [&, tw, th, explicitBytes, depth](PassBuilder& b) {
            b.setExplicitImageblock(tw, th, explicitBytes);
            u32 slot = 0;
            for (const Format f : colours) {
                TextureRef t = b.createTexture("colour" + std::to_string(slot), attachmentDesc(f));
                b.writeColor(t, slot, LoadIntent::Clear);
                ++slot;
            }
            if (depth) {
                TextureRef d = b.createTexture("depth", attachmentDesc(Format::Depth32Float));
                b.writeDepth(d, LoadIntent::Clear);
            }
            b.setSideEffect();
        },
        nullptr);
}

CompiledGraph compileRow(u32 tw, u32 th, u32 explicitBytes, const std::vector<Format>& colours, bool depth = false) {
    RenderGraph g;
    declare(g, tw, th, explicitBytes, colours, depth);
    return compile(g);
}

bool anyErrorContains(const CompiledGraph& c, const std::string& needle) {
    for (const std::string& e : c.errors) {
        if (e.find(needle) != std::string::npos) return true;
    }
    return false;
}

// Ticket 02's 16 rows (colour bytes 4 = RGBA8Unorm, 8 = RGBA16Float, 16 = RGBA32Float, {1, 1} = R8Unorm twice).
const std::vector<Row>& ticket02Rows() {
    static const std::vector<Row> rows = {
        {32, 32, 24, {C8}, true, 32},      {32, 32, 28, {C8}, false, 0},      {32, 16, 56, {C8}, true, 64},
        {32, 16, 60, {C8}, false, 0},      {16, 16, 56, {C8}, true, 64},      {16, 16, 60, {C8}, false, 0},
        {32, 16, 48, {C16}, true, 56},     {32, 16, 48, {C32}, true, 64},     {32, 32, 24, {C16}, true, 32},
        {32, 32, 24, {C32}, false, 0},     {16, 16, 56, {C16}, true, 64},     {16, 16, 56, {C32}, false, 0},
        {16, 16, 50, {C16}, true, 58},     {16, 16, 50, {C32}, false, 0},     {32, 32, 24, {R8, R8}, true, 32},
        {32, 32, 28, {R8, R8}, false, 0},
    };
    return rows;
}

// F16-S1 (m5max-macos27.2-f16-s1.json): the largest fitting and the first refused explicit size per colour set and tile.
const std::vector<Row>& s1Rows() {
    static const std::vector<Row> rows = {
        // RGBA16F
        {32, 32, 24, {C16}, true, 32},          {32, 32, 28, {C16}, false, 0},
        {32, 16, 56, {C16}, true, 64},          {32, 16, 60, {C16}, false, 0},
        {16, 16, 56, {C16}, true, 64},          {16, 16, 60, {C16}, false, 0},
        // RGBA32F
        {32, 32, 16, {C32}, true, 32},          {32, 32, 20, {C32}, false, 0},
        {32, 16, 48, {C32}, true, 64},          {32, 16, 52, {C32}, false, 0},
        {16, 16, 48, {C32}, true, 64},          {16, 16, 52, {C32}, false, 0},
        // RGBA32F + R8 (rounded 24)
        {32, 32, 8, {C32, R8}, true, 32},       {32, 32, 12, {C32, R8}, false, 0},
        {32, 16, 40, {C32, R8}, true, 64},      {32, 16, 44, {C32, R8}, false, 0},
        {16, 16, 40, {C32, R8}, true, 64},      {16, 16, 44, {C32, R8}, false, 0},
        // RGBA16F + RGBA32F (24)
        {32, 32, 8, {C16, C32}, true, 32},      {32, 32, 12, {C16, C32}, false, 0},
        {32, 16, 40, {C16, C32}, true, 64},     {32, 16, 44, {C16, C32}, false, 0},
        {16, 16, 40, {C16, C32}, true, 64},     {16, 16, 44, {C16, C32}, false, 0},
        // RGBA8Unorm (rounded 8)
        {32, 32, 24, {C8}, true, 32},           {32, 32, 28, {C8}, false, 0},
        {32, 16, 56, {C8}, true, 64},           {32, 16, 60, {C8}, false, 0},
        {16, 16, 56, {C8}, true, 64},           {16, 16, 60, {C8}, false, 0},
        // R8 + R8 (rounded 8)
        {32, 32, 24, {R8, R8}, true, 32},       {32, 32, 28, {R8, R8}, false, 0},
        {32, 16, 56, {R8, R8}, true, 64},       {32, 16, 60, {R8, R8}, false, 0},
        {16, 16, 56, {R8, R8}, true, 64},       {16, 16, 60, {R8, R8}, false, 0},
    };
    return rows;
}

void checkRows(const std::vector<Row>& rows, bool withDepth) {
    for (const Row& r : rows) {
        CAPTURE(r.tileWidth);
        CAPTURE(r.tileHeight);
        CAPTURE(r.explicitBytes);
        CAPTURE(r.colours.size());
        const CompiledGraph c = compileRow(r.tileWidth, r.tileHeight, r.explicitBytes, r.colours, withDepth);
        CHECK(c.ok == r.fits);
        if (r.fits) {
            REQUIRE(c.renderGroups.size() == 1);
            CHECK(c.renderGroups[0].sampleLength == r.sampleLength);
            CHECK(c.errors.empty());
        } else {
            CHECK_FALSE(c.errors.empty());
            CHECK(anyErrorContains(c, "exceeds 64 B per sample or 32768 B per tile"));
        }
    }
}

} // namespace

TEST_CASE("f16 07: ticket 02's 16 rows through the graph compiler") {
    REQUIRE(ticket02Rows().size() == 16);
    checkRows(ticket02Rows(), false);
}

TEST_CASE("f16 07: the F16-S1 first-refused sizes through the graph compiler") {
    REQUIRE(s1Rows().size() == 36);
    checkRows(s1Rows(), false);
}

TEST_CASE("f16 07: set D (colour + Depth32Float) equals the colour set: depth costs nothing") {
    checkRows(ticket02Rows(), true);
    checkRows(s1Rows(), true);
}

TEST_CASE("f16 07: only Depth32Float is accepted as the depth of an explicit-imageblock pass") {
    const auto withDepth = [](Format depthFormat) {
        RenderGraph g;
        g.addPass(
            "Probe", PassType::Raster,
            [&](PassBuilder& b) {
                b.setExplicitImageblock(32, 16, 48);
                TextureRef c = b.createTexture("colour", attachmentDesc(C16));
                b.writeColor(c, 0, LoadIntent::Clear);
                TextureRef d = b.createTexture("depth", attachmentDesc(depthFormat));
                b.writeDepth(d, LoadIntent::Clear);
                b.setSideEffect();
            },
            nullptr);
        return compile(g);
    };
    // Depth32Float costs nothing: the same group as without depth (48 + 8 = 56).
    const CompiledGraph ok = withDepth(Format::Depth32Float);
    REQUIRE(ok.ok);
    REQUIRE(ok.renderGroups.size() == 1);
    CHECK(ok.renderGroups[0].sampleLength == 56);
    const CompiledGraph stencil = withDepth(Format::Depth32FloatStencil8);
    REQUIRE_FALSE(stencil.ok);
    CHECK(anyErrorContains(stencil, "pass 'Probe': depth format Depth32FloatStencil8 not measured for explicit imageblocks"));
    const CompiledGraph d16 = withDepth(Format::Depth16Unorm);
    REQUIRE_FALSE(d16.ok);
    CHECK(anyErrorContains(d16, "pass 'Probe': depth format Depth16Unorm not measured for explicit imageblocks"));
}

TEST_CASE("f16 07: the refusal message carries the four numbers") {
    const CompiledGraph c = compileRow(32, 16, 60, {C16});
    REQUIRE_FALSE(c.ok);
    REQUIRE(c.errors.size() == 1);
    CHECK(c.errors[0] ==
          "pass 'Probe': explicit imageblock 60 B + colour 8 B (rounded) = 68 B per sample at tile 32x16 (34816 B) exceeds 64 B per "
          "sample or 32768 B per tile");
}

TEST_CASE("f16 07: a size next to 2^32 is refused, not wrapped") {
    const CompiledGraph c = compileRow(16, 16, 0xFFFFFFF8u, {C16});
    CHECK_FALSE(c.ok);
    CHECK((!c.errors.empty() && c.errors[0].find("= 4294967296 B per sample") != std::string::npos));
}

TEST_CASE("f16 07: control, the same graph with 56 B compiles and reports 64 B") {
    const CompiledGraph c = compileRow(32, 16, 56, {C16});
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 1);
    CHECK(c.renderGroups[0].sampleLength == 64);
}

TEST_CASE("f16 07: colour formats outside the measured set are refused") {
    const CompiledGraph rg16 = compileRow(32, 16, 24, {Format::RG16Float});
    REQUIRE_FALSE(rg16.ok);
    CHECK(anyErrorContains(rg16, "pass 'Probe': colour format RG16Float not measured for explicit imageblocks"));
    const CompiledGraph bgra = compileRow(32, 16, 24, {Format::BGRA8Unorm});
    REQUIRE_FALSE(bgra.ok);
    CHECK(anyErrorContains(bgra, "pass 'Probe': colour format BGRA8Unorm not measured for explicit imageblocks"));
    // A measured format next to an unmeasured one is still refused.
    const CompiledGraph mixed = compileRow(32, 16, 24, {C16, Format::RG16Float});
    CHECK_FALSE(mixed.ok);
    // The four measured formats are accepted.
    for (const Format f : {R8, C8, C16, C32}) CHECK(compileRow(32, 16, 8, {f}).ok);
}

TEST_CASE("f16 07: predicate-no-rounding control disagrees with two measured refusals") {
    // The doctest's copy of the rule without roundUp8.
    const auto noRound = [](u32 tw, u32 th, u32 e, u32 colourSum) {
        const u32 s = e + colourSum;
        return s <= 64u && tw * th * s <= 32768u;
    };
    // RGBA8Unorm at 32x16 with 60 B: 60 + 4 = 64 "fits"; measured (and the graph) refuse.
    CHECK(noRound(32, 16, 60, 4));
    CHECK_FALSE(compileRow(32, 16, 60, {C8}).ok);
    // R8 + R8 at 32x32 with 28 B: 28 + 2 = 30, 30 720 B per tile "fits"; measured (and the graph) refuse.
    CHECK(noRound(32, 32, 28, 2));
    CHECK_FALSE(compileRow(32, 32, 28, {R8, R8}).ok);
}

TEST_CASE("f16 07: an explicit imageblock declares a standalone raster pass with one tile size") {
    RenderGraph g;
    declare(g, 32, 16, 48, {C16});
    REQUIRE(g.errors().empty());
    CHECK(g.passes()[0].standalone);
    CHECK(g.passes()[0].tileWidth == 32);
    CHECK(g.passes()[0].tileHeight == 16);
    CHECK(g.passes()[0].imageblockBytes == 48);

    // The first error; empty when the pass is accepted.
    const auto refusal = [](PassType type, const RenderGraph::SetupFn& setup) -> std::string {
        RenderGraph h;
        h.addPass("P", type, [&](PassBuilder& b) {
            setup(b);
            if (type == PassType::Raster) b.writeColor(b.createTexture("c", attachmentDesc(C16)), 0, LoadIntent::Clear);
            b.setSideEffect();
        }, nullptr);
        const CompiledGraph c = compile(h);
        return c.ok ? "" : c.errors.front();
    };
    const std::string tile = "pass 'P': a tile size needs a raster pass, and is one of 16x16, 32x16 and 32x32";
    CHECK(refusal(PassType::Compute, [](PassBuilder& b) { b.setExplicitImageblock(32, 16, 24); }) == tile);
    // Tiles whose capacity was not measured.
    CHECK(refusal(PassType::Raster, [](PassBuilder& b) { b.setExplicitImageblock(16, 32, 24); }) == tile);
    CHECK(refusal(PassType::Raster, [](PassBuilder& b) { b.setExplicitImageblock(8, 8, 24); }) == tile);
    // The capacity holds for one tile size.
    const auto thenTile = [&](u32 width, u32 height) {
        return refusal(PassType::Raster, [&](PassBuilder& b) {
            b.setExplicitImageblock(32, 16, 24);
            b.setTileSize(width, height);
        });
    };
    CHECK(thenTile(32, 32) == "pass 'P': tile size 32x32 after 32x16, but a pass has one tile size");
    CHECK(thenTile(16, 16) == "pass 'P': tile size 16x16 after 32x16, but a pass has one tile size");
    CHECK(thenTile(32, 16) == "");
    CHECK(refusal(PassType::Raster, [](PassBuilder& b) { b.setExplicitImageblock(32, 16, 0); }) ==
          "pass 'P': an explicit imageblock of 0 bytes (leave it undeclared instead)");
}

TEST_CASE("f16 07: an explicit imageblock group keeps its sample length with transient aliasing") {
    RenderGraph g;
    declare(g, 32, 16, 48, {C16});
    // A neighbouring raster pass with its own attachment must not fuse and must not inherit the declaration.
    g.addPass("Next", PassType::Raster, [&](PassBuilder& b) {
        TextureRef t = b.createTexture("next", attachmentDesc(C8));
        b.writeColor(t, 0, LoadIntent::Clear);
        b.setSideEffect();
    }, nullptr);
    EstimatedSizer sizer;
    const CompiledGraph c = compile(g, {}, &sizer);
    REQUIRE(c.ok);
    REQUIRE(c.renderGroups.size() == 2);
    CHECK(c.renderGroups[0].sampleLength == 56);
    CHECK(c.renderGroups[1].sampleLength == 0);
}
