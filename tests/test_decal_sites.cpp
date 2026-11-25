// F16 ticket 38b1: the DECALS descriptors and the site rules.  Portable doctests (no GPU).  Every literal is typed from the ticket or the
// brief, never produced by the code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "null_texture_manager.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/decal_scene.h"
#include "renderer/decal_sites.h"
#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <stdexcept>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

// The shape VisibilityRenderer's compute() and lighting::kernel() give: kind Compute, functions {name, "", ""}.
pipe::PipelineDesc computeDesc(const std::string& name) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    return d;
}

// ---- A10: the truth table ----------------------------------------------------------------------------------------------------------

DecalSiteFacts supportedFacts() {
    DecalSiteFacts f;
    f.rows = true;
    f.featureUnion = 0u;
    f.materialBinning = false;
    f.exactModuleAll = false;
    f.guides = true;
    f.afterGuides = false;
    return f;
}

} // namespace

// ---- A9: descriptors ---------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: withDecals maps the three kernels into the decal module and sets constant 29") {
    CHECK(pipe::forward::decalsConstantIndex() == 29);
    CHECK(pipe::forward::kDecalModulePrefix.size() == 11);
    for (const char* name : {"visibility_resolve", "visibility_lit_resolve", "material_lighting_guides"}) {
        CAPTURE(name);
        const pipe::PipelineDesc base = computeDesc(name);
        const pipe::PipelineDesc out = pipe::forward::withDecals(base);
        CHECK(out.functions[0] == "phx_decal::" + std::string(name));
        CHECK(out.functions[1].empty());
        CHECK(out.functions[2].empty());
        CHECK(out.label == base.label);
        REQUIRE(out.constantCount == base.constantCount + 1);
        const pipe::FunctionConstant last = out.constants[out.constantCount - 1];
        CHECK(last.index == 29);
        CHECK(last.type == pipe::ConstantType::UInt);
        CHECK(last.bits == 1u);
        CHECK(pipe::pipelineKey(out) != pipe::pipelineKey(base));
    }
}

TEST_CASE("F16 38b1: withDecals keeps the order of the other constants and replaces an existing constant 29 in place") {
    {
        pipe::PipelineDesc d = computeDesc("visibility_lit_resolve");
        d.constant(26, pipe::ConstantType::UInt, 1u);
        d.constant(27, pipe::ConstantType::UInt, 1u);
        const pipe::PipelineDesc out = pipe::forward::withDecals(d);
        REQUIRE(out.constantCount == 3);
        CHECK(out.constants[0].index == 26);
        CHECK(out.constants[1].index == 27);
        CHECK(out.constants[2].index == 29);
        CHECK(out.constants[2].bits == 1u);
    }
    {
        pipe::PipelineDesc d = computeDesc("material_lighting_guides");
        d.constant(25, pipe::ConstantType::UInt, 1u);
        d.constant(29, pipe::ConstantType::UInt, 0x100u);
        d.constant(26, pipe::ConstantType::UInt, 1u);
        const pipe::PipelineDesc out = pipe::forward::withDecals(d);
        REQUIRE(out.constantCount == 3);
        CHECK(out.constants[0].index == 25);
        CHECK(out.constants[1].index == 29);
        CHECK(out.constants[1].bits == 1u);
        CHECK(out.constants[2].index == 26);
    }
}

TEST_CASE("F16 38b1: the decal module takes no other kernel") {
    for (const char* name : {"phx_exact::visibility_resolve", "phx_decal::visibility_resolve", "visibility_adaptive", "visibility_tile",
                             "forward_surface_fs"}) {
        CAPTURE(name);
        CHECK_THROWS_AS((void)pipe::forward::withDecals(computeDesc(name)), std::logic_error);
        CHECK_THROWS_AS((void)pipe::forward::decalModuleKernel(name), std::logic_error);
    }
    CHECK(pipe::forward::decalModuleKernel("visibility_resolve") == "phx_decal::visibility_resolve");
    CHECK(pipe::forward::decalModuleKernel("visibility_lit_resolve") == "phx_decal::visibility_lit_resolve");
    CHECK(pipe::forward::decalModuleKernel("material_lighting_guides") == "phx_decal::material_lighting_guides");
}

// ---- A10: the site rules -----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b1: decalSitePlan, decalSitesReady and decalSiteUnsupportedReason truth table") {
    {
        const DecalSiteFacts f = supportedFacts();
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // no row: not supported, nothing requested, no reason
        DecalSiteFacts f = supportedFacts();
        f.rows = false;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK_FALSE(p.supported);
        CHECK_FALSE(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // material features
        DecalSiteFacts f = supportedFacts();
        f.featureUnion = 1u;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK_FALSE(p.supported);
        CHECK_FALSE(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "the scene has material features (exact-module resolve)");
    }
    {   // binning
        DecalSiteFacts f = supportedFacts();
        f.materialBinning = true;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK_FALSE(p.supported);
        CHECK_FALSE(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "--material-binning on (class pipelines)");
    }
    {   // exact-all
        DecalSiteFacts f = supportedFacts();
        f.exactModuleAll = true;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK_FALSE(p.supported);
        CHECK_FALSE(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "--debug-material-module exact-all (exact-module resolve)");
    }
    {   // no guides kernel: the resolve alone
        DecalSiteFacts f = supportedFacts();
        f.guides = false;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // the after-guides negative control: the resolve is decorated, the guides kernel is not requested
        DecalSiteFacts f = supportedFacts();
        f.afterGuides = true;
        const DecalSitePlan p = decalSitePlan(f);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {   // the order of the reasons
        DecalSiteFacts f = supportedFacts();
        f.featureUnion = 4u;
        f.materialBinning = true;
        f.exactModuleAll = true;
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "the scene has material features (exact-module resolve)");
        f.featureUnion = 0u;
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "--material-binning on (class pipelines)");
        f.materialBinning = false;
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "--debug-material-module exact-all (exact-module resolve)");
        f.rows = false; // the reasons exist only while a row exists
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
}

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The frozen R command of brief 38b3 for `decal-footprint` (mode R, guide-albedo at frame 127) plus extra tokens before the report.
std::vector<std::string> footprintRCommand(const std::vector<std::string>& extra) {
    std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "decal-footprint", "--render-path", "visibility",
                                  "--geometry-path", "mesh", "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep",
                                  "--lighting-seed", "1", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--offscreen", "--rt", "on",
                                  "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise",
                                  "off", "--capture-linear", "out/capture.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", "guide-albedo"};
    a.insert(a.end(), extra.begin(), extra.end());
    a.push_back("--report");
    a.push_back("out/report.json");
    return a;
}

} // namespace

TEST_CASE("F16 38b1: decalSiteFacts through a real SceneStore of decal-footprint and the frozen R command") {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    DecalValidation bench("decal-footprint");
    bench.setup(ecs, scene, textures);
    store.sync(ecs, scene);
    REQUIRE(store.featureUnion() == 0u);

    const auto plan = [&](const std::vector<std::string>& extra, DecalSiteFacts& facts) {
        LaunchOptions o;
        std::string error;
        const bool ok = parseArgs(footprintRCommand(extra), o, error);
        CAPTURE(error);
        REQUIRE(ok);
        facts = decalSiteFacts(true, store, o, true);
        return decalSitePlan(facts);
    };
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({}, f);
        CHECK(f.rows);
        CHECK(f.featureUnion == 0u);
        CHECK_FALSE(f.materialBinning);
        CHECK_FALSE(f.exactModuleAll);
        CHECK(f.guides);
        CHECK_FALSE(f.afterGuides);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK(p.requestGuides);
        CHECK(decalSiteUnsupportedReason(f) == nullptr);
    }
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({"--material-binning", "on"}, f);
        CHECK(f.materialBinning);
        CHECK_FALSE(p.supported);
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "--material-binning on (class pipelines)");
    }
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({"--debug-decals-corrupt", "after-guides"}, f);
        CHECK(f.afterGuides);
        CHECK(p.supported);
        CHECK(p.requestResolve);
        CHECK_FALSE(p.requestGuides);
    }
    {
        DecalSiteFacts f;
        const DecalSitePlan p = plan({"--debug-material-module", "exact-all"}, f);
        CHECK(f.exactModuleAll);
        CHECK_FALSE(p.supported);
        REQUIRE(decalSiteUnsupportedReason(f) != nullptr);
        CHECK(std::string(decalSiteUnsupportedReason(f)) == "--debug-material-module exact-all (exact-module resolve)");
    }
    {   // the engine without a guides kernel (an unlit run) and without rows
        LaunchOptions o;
        std::string error;
        REQUIRE(parseArgs(footprintRCommand({}), o, error));
        const DecalSiteFacts noGuides = decalSiteFacts(true, store, o, false);
        CHECK_FALSE(noGuides.guides);
        CHECK_FALSE(decalSitePlan(noGuides).requestGuides);
        CHECK(decalSitePlan(noGuides).requestResolve);
        const DecalSiteFacts noRows = decalSiteFacts(false, store, o, true);
        CHECK_FALSE(decalSitePlan(noRows).supported);
    }
}

TEST_CASE("F16 38b1: decalSitesReady needs every requested handle final") {
    DecalSitePlan both;
    both.supported = true;
    both.requestResolve = true;
    both.requestGuides = true;
    CHECK(decalSitesReady(both, true, true));
    CHECK_FALSE(decalSitesReady(both, true, false));
    CHECK_FALSE(decalSitesReady(both, false, true));
    CHECK_FALSE(decalSitesReady(both, false, false));
    DecalSitePlan resolveOnly = both;
    resolveOnly.requestGuides = false;
    CHECK(decalSitesReady(resolveOnly, true, false));
    CHECK(decalSitesReady(resolveOnly, true, true));
    CHECK_FALSE(decalSitesReady(resolveOnly, false, true));
    DecalSitePlan none;
    none.supported = true;
    CHECK(decalSitesReady(none, false, false));
    DecalSitePlan unsupported = both;
    unsupported.supported = false;
    CHECK_FALSE(decalSitesReady(unsupported, true, true));
    CHECK_FALSE(decalSitesReady(DecalSitePlan{}, true, true));
}
