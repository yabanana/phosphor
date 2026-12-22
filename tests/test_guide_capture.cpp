// F16 ticket 38a: the portable rules of the guide capture (signal predicate and kernel selector, capture order and its diagnostic
// variable, the graph shape of the "Guide capture signal" pass, the GPUDISurface word offsets the backend reads, the emission words,
// the FILE.surfaces path, the launcher's acceptance of the backend's command lines and the text of the kernel).  Every number is typed
// from the ticket or from the struct, never produced by the code under test.  Portable doctests, no GPU.
#include "core/capture_signals.h"
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "renderer/emission_pack.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/guide_capture.h"
#include "rendergraph/render_graph.h"

#include <doctest/doctest.h>

#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

const char* const kGuideText =
    "Guide capture requires the direct-lighting module (--lighting clustered|brute|restir, --gi, --reflections, --ao, "
    "--lighting-denoise or --fog)";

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

LaunchOptions parseOk(const std::string& line) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseLine(line, o, error);
    CAPTURE(line);
    CAPTURE(error);
    REQUIRE(ok);
    return o;
}

// --- the ticket's fixture and the backend's runs ---------------------------------------------------------------------------------

const char* const kFixture =
    "--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt off "
    "--shadows off --lighting legacy --gi off --reflections ssr --ao off --lighting-denoise custom --lighting-seed 1 --post "
    "--upscaler native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing "
    "--pipeline-sync ";

// The capture tokens of one run (R18: the lobe guide checks the last frame only).
std::string captureTokens(const std::string& run, const std::string& signal) {
    return "--capture-linear out/" + run + ".pfm --capture-linear-frame 63 --capture-linear-signal " + signal +
           " --debug-lobe-guide 64 --debug-lobe-guide-dump out/" + run + ".bin --report out/" + run + ".json";
}

struct SignalRow {
    const char* name;
    u32 id;
};
const SignalRow kRows[] = {{"guide-albedo", 16}, {"guide-normal", 17}, {"guide-material", 18}, {"guide-emission", 19}, {"resolve-normal", 20}};

// --- graph helpers ---------------------------------------------------------------------------------------------------------------

constexpr u32 kW = 8;
constexpr u32 kH = 4;

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

std::vector<std::string> orderNames(const rg::RenderGraph& g, const rg::CompiledGraph& c) {
    std::vector<std::string> names;
    names.reserve(c.order.size());
    for (u32 index : c.order) names.push_back(g.passes()[index].name);
    return names;
}

enum class Shape { AfterPack, BeforePack };

// The DI-surfaces chain of DirectLightingPasses::add (guides writes v1, pack reads v1 and writes v2, a consumer reads v2) with the
// capture pass declared as the engine does, and an optional linear-capture pass reading its texture.
struct Chain {
    rg::RenderGraph g;
    rg::BufferRef surfaces;
    rg::TextureRef capture;
};

void buildChain(Chain& s, Shape shape, bool declareCapture, bool linear) {
    using namespace rg;
    RenderGraph& g = s.g;
    s.surfaces = g.importBuffer("DI surfaces", {u64(kW) * kH * 96}, ImportPerFrame);
    g.addPass("guides", PassType::Compute, [&](PassBuilder& b) { s.surfaces = b.write(s.surfaces, Usage::ShaderWrite, StageDispatch); }, {});
    if (declareCapture && shape == Shape::BeforePack) s.capture = addGuideCapturePass(g, s.surfaces, kW, kH, {});
    g.addPass("pack", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(s.surfaces, Usage::ShaderRead, StageDispatch);
                  s.surfaces = b.write(s.surfaces, Usage::ShaderWrite, StageDispatch);
              },
              {});
    g.addPass("consumer", PassType::Compute,
              [&](PassBuilder& b) {
                  b.read(s.surfaces, Usage::ShaderRead, StageDispatch);
                  b.setSideEffect();
              },
              {});
    if (declareCapture && shape == Shape::AfterPack) s.capture = addGuideCapturePass(g, s.surfaces, kW, kH, {});
    if (linear) {
        BufferRef readback = g.importBuffer("readback", {u64(kW) * kH * 12}, ImportPerFrame | ImportOutput);
        const TextureRef texture = s.capture;
        g.addPass("linear capture", PassType::Compute,
                  [&](PassBuilder& b) {
                      b.read(texture, Usage::ShaderRead, StageDispatch);
                      readback = b.write(readback, Usage::ShaderWrite, StageDispatch);
                  },
                  {});
    }
}

} // namespace

TEST_CASE("F16 38a: the guide capture signals, their selector and their producers") {
    for (u32 id = 0; id <= 40; ++id) {
        CAPTURE(id);
        CHECK(isGuideCaptureSignal(id) == (id >= 16 && id <= 19));
    }
    CHECK(guideCaptureField(16) == 0);
    CHECK(guideCaptureField(17) == 1);
    CHECK(guideCaptureField(18) == 2);
    CHECK(guideCaptureField(19) == 3);
    for (const SignalRow& row : kRows) {
        CAPTURE(row.name);
        const std::optional<u32> id = f16CaptureSignalId(row.name);
        REQUIRE(id.has_value());
        CHECK(id.value_or(~0u) == row.id);
        const char* name = f16CaptureSignalName(row.id);
        REQUIRE(name != nullptr);
        CHECK(std::string(name) == row.name);
        CHECK_FALSE(captureSignalIsScalarF16(row.id));
        CHECK(f16CaptureSignalHasProducer(row.id));
    }
    for (u32 id : {0u, 12u, 21u}) {
        CAPTURE(id);
        CHECK_FALSE(f16CaptureSignalHasProducer(id));
    }
}

TEST_CASE("F16 38a: the module rule refuses ids 16-19 on the unlit path with 03's text and accepts id 20") {
    for (const SignalRow& row : kRows) {
        CAPTURE(row.name);
        LaunchOptions o;
        std::string error;
        const bool ok = parseLine(std::string("--render-path visibility --frames 4 --capture-linear c.pfm --capture-linear-signal ") + row.name, o, error);
        CAPTURE(error);
        if (row.id == 20) {
            CHECK(ok);
        } else {
            CHECK_FALSE(ok);
            CHECK(error == kGuideText);
        }
    }
}

namespace {
GuideCaptureOrder orderOf(const LaunchOptions& o, const char* diagnostic) {
    return guideCaptureOrder(o.captureLinearSignal, o.captureLinear, o.captureLinearSequence, diagnostic);
}
} // namespace

TEST_CASE("F16 38a: the capture order and the diagnostic variable") {
    const LaunchOptions guide = parseOk(std::string(kFixture) + captureTokens("meshlet-guide-albedo", "guide-albedo"));
    CHECK(guide.captureLinearSignal == 16);
    CHECK(orderOf(guide, nullptr) == GuideCaptureOrder::AfterPack);
    CHECK(orderOf(guide, "pre-pack") == GuideCaptureOrder::BeforePack);
    CHECK(orderOf(guide, "") == GuideCaptureOrder::AfterPack);
    try {
        (void)orderOf(guide, "post-pack");
        FAIL("post-pack must throw");
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE") != std::string::npos);
    }
    // A guide signal without a capture path, resolve-normal and hdr create no pass; the control refuses them.
    LaunchOptions stripped = guide;
    stripped.captureLinear.clear();
    stripped.captureLinearSequence.clear();
    const LaunchOptions without = stripped;
    const LaunchOptions resolve = parseOk(std::string(kFixture) + captureTokens("meshlet-resolve-normal", "resolve-normal"));
    const LaunchOptions hdr = parseOk(std::string(kFixture) + captureTokens("meshlet-hdr", "hdr"));
    for (const LaunchOptions* none : {&without, &resolve, &hdr}) {
        CHECK(orderOf(*none, nullptr) == GuideCaptureOrder::None);
        CHECK(orderOf(*none, "") == GuideCaptureOrder::None);
        CHECK_THROWS_AS((void)orderOf(*none, "pre-pack"), std::invalid_argument);
    }
    CHECK(orderOf(LaunchOptions{}, nullptr) == GuideCaptureOrder::None);
}

TEST_CASE("F16 38a: graph, the capture after the pack reads the surfaces the lighting consumes") {
    Chain s;
    buildChain(s, Shape::AfterPack, true, true);
    const rg::CompiledGraph c = rg::compile(s.g);
    REQUIRE(c.ok);
    const int capture = passIndex(s.g, "Guide capture signal");
    const int pack = passIndex(s.g, "pack");
    const int linear = passIndex(s.g, "linear capture");
    REQUIRE(capture >= 0);
    CHECK(std::string(f16::pass::kGuideCapture) == "Guide capture signal");
    const rg::PassNode& p = s.g.passes()[capture];
    CHECK(p.name == f16::pass::kGuideCapture);
    CHECK(p.type == rg::PassType::Compute);
    CHECK_FALSE(p.sideEffect);
    REQUIRE(p.reads.size() == 1);
    CHECK(p.reads[0].resource == s.surfaces.resource);
    CHECK(p.reads[0].version == 2);
    CHECK(p.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(p.reads[0].stages == rg::StageDispatch);
    REQUIRE(p.writes.size() == 1);
    CHECK(p.writes[0].usage == rg::Usage::ShaderWrite);
    CHECK(p.writes[0].stages == rg::StageDispatch);
    const rg::ResourceNode& out = s.g.resources()[p.writes[0].resource];
    CHECK(out.kind == rg::ResourceKind::Texture);
    CHECK(out.texture.format == rg::Format::RGBA32Float);
    CHECK(out.texture.width == kW);
    CHECK(out.texture.height == kH);
    REQUIRE(p.profileShaders.size() == 1);
    CHECK(p.profileShaders[0] == "di_guide_capture");
    CHECK(p.writes[0].resource == s.capture.resource);
    CHECK(c.position(static_cast<u32>(pack)) < c.position(static_cast<u32>(capture)));
    CHECK(c.position(static_cast<u32>(capture)) < c.position(static_cast<u32>(linear)));
}

TEST_CASE("F16 38a: graph, a capture nothing reads is culled and changes no other pass") {
    Chain with;
    buildChain(with, Shape::AfterPack, true, false);
    const rg::CompiledGraph c = rg::compile(with.g);
    REQUIRE(c.ok);
    const int capture = passIndex(with.g, "Guide capture signal");
    REQUIRE(capture >= 0);
    CHECK(c.culled[static_cast<size_t>(capture)]);
    CHECK(c.position(static_cast<u32>(capture)) == ~0u);
    for (const rg::Dependency& d : c.dependencies) {
        CHECK(d.from != static_cast<u32>(capture));
        CHECK(d.to != static_cast<u32>(capture));
    }
    Chain without;
    buildChain(without, Shape::AfterPack, false, false);
    const rg::CompiledGraph reference = rg::compile(without.g);
    REQUIRE(reference.ok);
    CHECK(orderNames(with.g, c) == orderNames(without.g, reference));
    CHECK(orderNames(with.g, c) == std::vector<std::string>{"guides", "pack", "consumer"});
}

TEST_CASE("F16 38a: graph, the pre-pack control reads the record the pack overwrites (WAR)") {
    Chain s;
    buildChain(s, Shape::BeforePack, true, true);
    const rg::CompiledGraph c = rg::compile(s.g);
    REQUIRE(c.ok);
    const int capture = passIndex(s.g, "Guide capture signal");
    const int pack = passIndex(s.g, "pack");
    REQUIRE(capture >= 0);
    REQUIRE(pack >= 0);
    const rg::PassNode& p = s.g.passes()[capture];
    REQUIRE(p.reads.size() == 1);
    CHECK(p.reads[0].version == 1);
    CHECK(c.position(static_cast<u32>(capture)) < c.position(static_cast<u32>(pack)));
    bool war = false;
    for (const rg::Dependency& d : c.dependencies)
        if (d.from == static_cast<u32>(capture) && d.to == static_cast<u32>(pack) && d.resource == s.surfaces.resource &&
            d.kind == rg::DepKind::WAR)
            war = true;
    CHECK(war);
}

TEST_CASE("F16 38a: GPUDISurface word offsets the backend reads") {
    CHECK(sizeof(GPUDISurface) == 96);
    CHECK(offsetof(GPUDISurface, roughness) == 28);
    CHECK(offsetof(GPUDISurface, shadingNormal) == 32);
    CHECK(offsetof(GPUDISurface, metallic) == 44);
    CHECK(offsetof(GPUDISurface, albedo) == 48);
    CHECK(offsetof(GPUDISurface, instanceSlot) == 76);
    CHECK(offsetof(GPUDISurface, valid) == 84);
    CHECK(offsetof(GPUDISurface, pad) == 88);
}

TEST_CASE("F16 38a: emission words unpack as the backend's Python does") {
    CHECK(unpackEmissionChannel(0x60050100u, 0) == 0.5f);
    CHECK(unpackEmissionChannel(0x60050100u, 1) == 0.25f);
    CHECK(unpackEmissionChannel(0x60050100u, 2) == 0.001953125f);
    for (u32 c = 0; c < 3; ++c) CHECK(unpackEmissionChannel(0xFFFFFFFFu, c) == 523264.0f);
    CHECK(unpackEmissionChannel(0x00000001u, 0) == 4.76837158203125e-07f);
    CHECK(unpackEmissionChannel(0x00000001u, 1) == 0.0f);
    CHECK(unpackEmissionChannel(0x00000001u, 2) == 0.0f);
    for (u32 c = 0; c < 3; ++c) CHECK(unpackEmissionChannel(0u, c) == 0.0f);
}

TEST_CASE("F16 38a: the FILE.surfaces path") {
    CHECK(lobeGuideSurfacesPath("out/a.bin") == "out/a.bin.surfaces");
}

TEST_CASE("F16 38a: the backend's fourteen command lines are accepted by the launcher (directive R19)") {
    const std::string rtFixture =
        "--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt on "
        "--shadows rt --lighting restir --gi off --reflections ssr --ao off --lighting-denoise custom --lighting-seed 1 --post "
        "--upscaler native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing "
        "--pipeline-sync ";
    struct Line {
        std::string text;
        u32 id;
    };
    std::vector<Line> lines;
    for (const SignalRow& row : kRows) {
        lines.push_back({std::string(kFixture) + captureTokens(std::string("meshlet-") + row.name, row.name), row.id});
        lines.push_back({std::string(kFixture) + "--debug-meshlets 1 --debug-meshlets-corrupt count " +
                             captureTokens(std::string("overflow-") + row.name, row.name),
                         row.id});
    }
    lines.push_back({std::string(kFixture) + "--force-family apple9 " + captureTokens("apple9-guide-albedo", "guide-albedo"), 16});
    lines.push_back({rtFixture + captureTokens("rt-guide-albedo", "guide-albedo"), 16});
    lines.push_back({std::string(kFixture) + "--debug-async-compute " + captureTokens("async-guide-albedo", "guide-albedo"), 16});
    lines.push_back({std::string(kFixture) + "--debug-graph-transients " + captureTokens("transients-guide-albedo", "guide-albedo"), 16});
    CHECK(lines.size() == 14);
    for (const Line& line : lines) {
        CAPTURE(line.text);
        LaunchOptions o;
        std::string error;
        const bool ok = parseLine(line.text, o, error);
        CAPTURE(error);
        CHECK(ok);
        CHECK(o.captureLinearSignal == line.id);
        CHECK(o.debugLobeGuide == 64);
    }

    // Negative controls of the module rule: the fixture without the reflections and the denoiser creates no DirectLightingPasses.
    const std::string bare =
        "--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt off "
        "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --lighting-seed 1 --post "
        "--upscaler native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing "
        "--pipeline-sync ";
    const std::string capture = "--capture-linear out/n.pfm --capture-linear-frame 63 --capture-linear-signal ";
    {
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseLine(bare + capture + "guide-albedo", o, error));
        CHECK(error == kGuideText);
    }
    // --shadows csm sets the general lighting flag but creates no module: still refused with the same text, while hdr is accepted.
    const std::string csm =
        "--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt off "
        "--shadows csm --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --lighting-seed 1 --post "
        "--upscaler native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing "
        "--pipeline-sync ";
    {
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseLine(csm + capture + "guide-albedo", o, error));
        CHECK(error == kGuideText);
    }
    {
        const LaunchOptions o = parseOk(csm + capture + "hdr");
        // A copy of the launcher's `lighting` expression (launch_options.cpp): a rule written on that flag would have accepted the
        // refused line above.
        const bool lighting = o.shadows != ShadowMode::Off || o.directLighting != DirectLightingMode::Legacy || o.gi != GiMode::Off ||
                              o.reflections != ReflectionMode::Off || o.ao != AoMode::Off ||
                              o.lightingDenoise != LightingDenoiseMode::Off || o.atmosphere || o.fog || o.clouds;
        CHECK(lighting);
    }
}

TEST_CASE("F16 38a: the kernel source") {
    std::ifstream in(PHOSPHOR_SOURCE_DIR "/shaders/guide_capture.metal");
    REQUIRE(in.good());
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    for (const char* needle : {"kernel void di_guide_capture(", "#include \"renderer/emission_pack.h\"",
                               "static_assert(sizeof(GPUDISurface) == 96", "if (s.valid != 0u)", "s.albedo[0], s.albedo[1], s.albedo[2]",
                               "s.shadingNormal[0], s.shadingNormal[1], s.shadingNormal[2]",
                               "s.roughness, s.metallic, as_type<float>(s.pad[0])", "unpackEmission3(s.pad[1])"}) {
        CAPTURE(needle);
        CHECK(text.find(needle) != std::string::npos);
    }
    CHECK(text.find("for (") == std::string::npos);
    CHECK(text.find("while") == std::string::npos);
    std::ifstream guides(PHOSPHOR_SOURCE_DIR "/shaders/lighting_guides.metal");
    REQUIRE(guides.good());
    std::stringstream other;
    other << guides.rdbuf();
    CHECK(other.str().find("di_guide_capture") == std::string::npos);
}
