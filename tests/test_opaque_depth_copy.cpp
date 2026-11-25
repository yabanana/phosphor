// F16 ticket 23b: the portable rules of the opaque depth copy (presence accounting, check frames, graph shape, comparison, output
// lines), the capture-signal producer predicate and the launcher's acceptance of the eight rig command lines.  Every number is typed
// from the ticket, never produced by the code under test.  Portable doctests, no GPU.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "renderer/f16_names.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "rendergraph/render_graph.h"

#include <doctest/doctest.h>

#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

struct StateUnderTest : OpaqueDepthCopyState {
    using OpaqueDepthCopyState::update;
};

constexpr u32 kDebug = 16;

// --- graph helpers -------------------------------------------------------------------------------------------------------------

rg::TextureDesc depthDesc(u32 w, u32 h) { return {rg::Format::Depth32Float, w, h, 1, 1, 1}; }

StateUnderTest presentState(bool check, u32 w = 1280, u32 h = 720) {
    StateUnderTest s;
    s.update(kDebug, true, check, w, h);
    return s;
}

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

size_t passesNamed(const rg::RenderGraph& g, const std::string& name) {
    size_t n = 0;
    for (const rg::PassNode& p : g.passes()) n += p.name == name ? 1 : 0;
    return n;
}

const rg::PassBarriers* barriersAt(const rg::CompiledGraph& c, u32 position) {
    for (const rg::PassBarriers& pb : c.barriers)
        if (pb.position == position) return &pb;
    return nullptr;
}

// --- launcher helpers ----------------------------------------------------------------------------------------------------------

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> out;
    std::istringstream in(line);
    for (std::string token; in >> token;) out.push_back(token);
    return out;
}

bool parseLine(const std::string& line, LaunchOptions& out, std::string& error) {
    std::vector<std::string> args = split(line);
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The fixture of the ticket (Sponza, 1280x720, check frames 3 and 7), the rig tokens, then the report.
const char* const kHead =
    "--scene assets/sponza/Sponza.gltf --bench 4 --render-path visibility --geometry-path mesh ";
const char* const kTail = "--report out/report.json";

std::string rigLine(const std::string& middle, const std::string& after = "") {
    return std::string(kHead) + middle + after + kTail;
}

} // namespace

TEST_CASE("F16 23b: absence, 100 updates without a consumer create nothing") {
    StateUnderTest s;
    for (u64 f = 0; f < 100; ++f) s.update(0, false, f % 4 == 3, 1280, 720);
    CHECK_FALSE(s.requested());
    CHECK_FALSE(s.present());
    CHECK_FALSE(s.checkPresent());
    CHECK(s.version() == 0);
    CHECK(s.bytes() == 0);
    CHECK(s.deferredFrames() == 0);
}

TEST_CASE("F16 23b: R20 presence, one flip when the pipeline becomes final, deferred frames counted") {
    StateUnderTest s;
    for (u32 f = 0; f < 60; ++f) {
        s.update(kDebug, f >= 3, false, 1280, 720);
        CAPTURE(f);
        CHECK(s.version() == (f < 3 ? 0u : 1u));
        CHECK(s.present() == (f >= 3));
    }
    CHECK(s.deferredFrames() == 3);
    CHECK(s.bytes() == 3686400);
    CHECK(s.requested());
    CHECK(s.ready());
}

TEST_CASE("F16 23b: R20 negative control, the --pipeline-sync twin has no deferred frame") {
    StateUnderTest s;
    for (u32 f = 0; f < 60; ++f) s.update(kDebug, true, false, 1280, 720);
    CHECK(s.deferredFrames() == 0);
    CHECK(s.version() == 1);
    CHECK(s.bytes() == 3686400);
}

TEST_CASE("F16 23b: check frames flip the version at the check frame and the frame after") {
    StateUnderTest s;
    const u64 expected[8] = {1, 1, 1, 2, 3, 3, 3, 4};
    for (u32 f = 0; f < 8; ++f) {
        s.update(kDebug, true, opaqueDepthCheckFrame(f, 4), 1280, 720);
        CAPTURE(f);
        CHECK(s.version() == expected[f]);
        CHECK(s.checkPresent() == (f == 3 || f == 7));
    }
}

TEST_CASE("F16 23b: a check frame while the pipeline is not final has no check and counts as deferred") {
    StateUnderTest s;
    s.update(kDebug, false, true, 1280, 720);
    CHECK_FALSE(s.checkPresent());
    CHECK_FALSE(s.present());
    CHECK(s.deferredFrames() == 1);
    CHECK(s.version() == 0);
}

TEST_CASE("F16 23b: consumers back to zero while present flips the version and frees the bytes") {
    StateUnderTest s;
    s.update(kDebug, true, false, 1280, 720);
    REQUIRE(s.version() == 1);
    s.update(0, true, false, 1280, 720);
    CHECK(s.version() == 2);
    CHECK(s.bytes() == 0);
    CHECK_FALSE(s.present());
    CHECK(s.deferredFrames() == 0);
}

TEST_CASE("F16 23b: bytes at 1080p") {
    StateUnderTest s;
    s.update(kDebug, true, false, 1920, 1080);
    CHECK(s.bytes() == 8294400);
    CHECK(s.width() == 1920);
    CHECK(s.height() == 1080);
}

TEST_CASE("F16 23b: opaqueDepthCheckFrame") {
    std::vector<u64> frames;
    for (u64 f = 0; f < 8; ++f)
        if (opaqueDepthCheckFrame(f, 4)) frames.push_back(f);
    REQUIRE(frames.size() == 2);
    CHECK(frames[0] == 3);
    CHECK(frames[1] == 7);
    for (u64 f = 0; f < 1000; ++f) CHECK_FALSE(opaqueDepthCheckFrame(f, 0));
    for (u64 f = 0; f < 10; ++f) CHECK(opaqueDepthCheckFrame(f, 1));
    for (u64 f = 0; f < 384; ++f) CHECK_FALSE(opaqueDepthCheckFrame(f, 1000));
    CHECK(opaqueDepthCheckFrame(999, 1000));
}

TEST_CASE("F16 23b: word comparison by bit pattern") {
    const u32 a[4] = {0x3f800000u, 0x00000000u, 0x7fc00000u, 0x12345678u};
    u32 b[4]       = {0x3f800000u, 0x00000000u, 0x7fc00000u, 0x12345678u};
    CHECK(countWordMismatches(a, b, 4) == 0);
    b[3] ^= 1u;
    CHECK(countWordMismatches(a, b, 4) == 1);
    const u32 zero[1]    = {0x00000000u};
    const u32 negzero[1] = {0x80000000u};
    CHECK(countWordMismatches(zero, negzero, 1) == 1); // a float == would say equal
    const u32 nanA[1] = {0x7fc00000u};
    const u32 nanB[1] = {0x7fc00000u};
    CHECK(countWordMismatches(nanA, nanB, 1) == 0);
}

TEST_CASE("F16 23b: the output lines") {
    CHECK(formatOpaqueDepthCheck(3, 1280, 720, 0) == "DEPTHCOPY frame 3 | texels 1280 x 720 | mismatches 0 | PASS");
    CHECK(formatOpaqueDepthCheck(7, 1280, 720, 12) == "DEPTHCOPY frame 7 | texels 1280 x 720 | mismatches 12 | FAIL");
    CHECK(formatOpaqueDepthAbsent(3) == "DEPTHCOPY frame 3 | absent");
}

TEST_CASE("F16 23b: graph, a state that is not present adds nothing") {
    rg::RenderGraph g;
    rg::TextureRef depth;
    g.addPass("raster", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.writeDepth(b.createTexture("depth", depthDesc(1280, 720)), rg::LoadIntent::Clear);
    }, {});
    const size_t before = g.passes().size();
    const StateUnderTest none;
    const rg::TextureRef copy = addOpaqueDepthCopyPasses(g, none, depth, depth, {}, {});
    CHECK(g.passes().size() == before);
    CHECK_FALSE(copy.valid());
    CHECK(passesNamed(g, "Opaque depth copy") == 0);
    // Requested but not ready: still nothing (R20).
    StateUnderTest deferred;
    deferred.update(kDebug, false, true, 1280, 720);
    CHECK_FALSE(addOpaqueDepthCopyPasses(g, deferred, depth, depth, {}, {}).valid());
    CHECK(g.passes().size() == before);
}

TEST_CASE("F16 23b: graph, present: one compute pass with exact accesses and the queue barrier of Hi-Z final") {
    rg::RenderGraph g;
    rg::TextureRef depth;
    g.addPass("raster", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.writeDepth(b.createTexture("depth", depthDesc(1280, 720)), rg::LoadIntent::Clear);
    }, {});
    const StateUnderTest s = presentState(false);
    const rg::TextureRef copy = addOpaqueDepthCopyPasses(g, s, depth, depth, {}, {});
    CHECK(copy.valid());
    REQUIRE(g.passes().size() == 2);
    CHECK(passesNamed(g, "Opaque depth copy") == 1);
    CHECK(passesNamed(g, std::string(f16::pass::kOpaqueDepthCopy)) == 1);
    const int index = passIndex(g, "Opaque depth copy");
    REQUIRE(index >= 0);
    const rg::PassNode& p = g.passes()[static_cast<size_t>(index)];
    CHECK(p.type == rg::PassType::Compute);
    CHECK(p.sideEffect);
    REQUIRE(p.reads.size() == 1);
    CHECK(p.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(p.reads[0].stages == rg::StageDispatch);
    CHECK(p.reads[0].resource == depth.resource);
    REQUIRE(p.writes.size() == 1);
    CHECK(p.writes[0].usage == rg::Usage::ShaderWrite);
    CHECK(p.writes[0].stages == rg::StageDispatch);
    const rg::ResourceNode& r = g.resources()[p.writes[0].resource];
    CHECK(r.texture.format == rg::Format::R32Float);
    CHECK(r.texture.width == 1280);
    CHECK(r.texture.height == 720);
    CHECK(p.writes[0].resource == copy.resource);

    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 position = c.position(static_cast<u32>(index));
    REQUIRE(position != ~0u);
    const rg::PassBarriers* pb = barriersAt(c, position);
    REQUIRE(pb != nullptr);
    bool found = false;
    for (const rg::Barrier& b : pb->barriers)
        if (b.scope == rg::BarrierScope::Queue && b.afterStages == rg::StageFragment && b.beforeStages == rg::StageDispatch) found = true;
    CHECK(found);
}

TEST_CASE("F16 23b: graph, check frame: a blit pass reads the final depth and the copy") {
    rg::RenderGraph g;
    rg::TextureRef depth;
    g.addPass("raster", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        depth = b.writeDepth(b.createTexture("depth", depthDesc(1280, 720)), rg::LoadIntent::Clear);
    }, {});
    const StateUnderTest s = presentState(true);
    const rg::TextureRef copy = addOpaqueDepthCopyPasses(g, s, depth, depth, {}, {});
    REQUIRE(g.passes().size() == 3);
    const int copyIndex  = passIndex(g, "Opaque depth copy");
    const int checkIndex = passIndex(g, "Opaque depth copy check");
    REQUIRE(copyIndex >= 0);
    REQUIRE(checkIndex >= 0);
    CHECK(checkIndex == copyIndex + 1);
    CHECK(std::string(f16::pass::kOpaqueDepthCopyCheck) == "Opaque depth copy check");
    const rg::PassNode& p = g.passes()[static_cast<size_t>(checkIndex)];
    CHECK(p.type == rg::PassType::Blit);
    CHECK(p.sideEffect);
    REQUIRE(p.reads.size() == 2);
    for (const rg::Access& a : p.reads) {
        CHECK(a.usage == rg::Usage::CopySrc);
        CHECK(a.stages == rg::StageBlit);
    }
    CHECK(p.reads[0].resource == depth.resource);
    CHECK(p.reads[1].resource == copy.resource);

    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 copyPosition  = c.position(static_cast<u32>(copyIndex));
    const u32 checkPosition = c.position(static_cast<u32>(checkIndex));
    REQUIRE(copyPosition != ~0u);
    REQUIRE(checkPosition != ~0u);
    CHECK(copyPosition < checkPosition);
    const rg::PassBarriers* pb = barriersAt(c, checkPosition);
    REQUIRE(pb != nullptr);
    bool found = false;
    for (const rg::Barrier& b : pb->barriers)
        if ((b.afterStages & rg::StageDispatch) != 0 && (b.beforeStages & rg::StageBlit) != 0) found = true;
    CHECK(found);
}

TEST_CASE("F16 23b: graph, meshlet-depth control reads an older depth version and is scheduled before the later writer") {
    rg::RenderGraph g;
    rg::TextureRef v1;
    rg::TextureRef v2;
    g.addPass("raster A", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        v1 = b.writeDepth(b.createTexture("depth", depthDesc(1280, 720)), rg::LoadIntent::Clear);
    }, {});
    g.addPass("raster B", rg::PassType::Raster, [&](rg::PassBuilder& b) {
        v2 = b.writeDepth(v1, rg::LoadIntent::Preserve);
    }, {});
    REQUIRE(v1.version + 1 == v2.version);
    const StateUnderTest s = presentState(true);
    addOpaqueDepthCopyPasses(g, s, v1, v2, {}, {});
    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 copy  = c.position(static_cast<u32>(passIndex(g, "Opaque depth copy")));
    const u32 later = c.position(static_cast<u32>(passIndex(g, "raster B")));
    const u32 check = c.position(static_cast<u32>(passIndex(g, "Opaque depth copy check")));
    REQUIRE(copy != ~0u);
    REQUIRE(later != ~0u);
    REQUIRE(check != ~0u);
    CHECK(copy < later);
    CHECK(later < check);
}

TEST_CASE("F16 23b: capture-signal producers") {
    CHECK(f16CaptureSignalHasProducer(15));
    for (u32 id : {13u, 14u, 0u, 12u, 21u}) {
        CAPTURE(id);
        CHECK_FALSE(f16CaptureSignalHasProducer(id));
    }
    for (u32 id : {16u, 17u, 18u, 19u, 20u}) CHECK(f16CaptureSignalHasProducer(id)); // ticket 38a
}

TEST_CASE("F16 23b: the eight rig command lines and the control are accepted by the launcher (directive R19)") {
    const std::string fixture =
        "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
        "--resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync "
        "--debug-opaque-depth 4 ";
    const std::vector<std::string> lines{
        // meshlet
        rigLine(fixture),
        // overflow
        rigLine(fixture, "--debug-meshlets 1 --debug-meshlets-corrupt count "),
        // rt (values replaced in place)
        rigLine("--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
                "--resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync "
                "--debug-opaque-depth 4 "),
        // temporal
        rigLine("--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post "
                "--upscaler temporal --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen "
                "--pipeline-sync --debug-opaque-depth 4 "),
        // f14
        rigLine(fixture, "--atmosphere on --fog on --clouds on "),
        // async
        rigLine(fixture, "--debug-async-compute "),
        // transients
        rigLine(fixture, "--debug-graph-transients "),
        // apple9
        rigLine(fixture, "--force-family apple9 "),
        // the control of the overflow rig
        rigLine(fixture, "--debug-meshlets 1 --debug-meshlets-corrupt count --debug-opaque-depth-corrupt meshlet-depth "),
    };
    for (const std::string& line : lines) {
        CAPTURE(line);
        LaunchOptions o;
        std::string error;
        const bool ok = parseLine(line, o, error);
        CAPTURE(error);
        CHECK(ok);
        CHECK(o.debugOpaqueDepth == 4);
    }
    // Negative control: --debug-opaque-depth is refused with --transparency off, naming both options.
    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseLine(rigLine(fixture, "--transparency off "), o, error));
    CHECK(error.find("--debug-opaque-depth") != std::string::npos);
    CHECK(error.find("--transparency") != std::string::npos);
}
