// F16 ticket 38b2: decals in the exact-module resolve and the material-binning classes.  Portable doctests (no GPU): the descriptor mapping
// (the exact-decal module), the one composition FeaturePipelines serves, the twins every resolve site needs, the test-only control, the
// four feature rigs and the source scans.  Every literal is typed from the ticket or the brief, never produced by the code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "null_texture_manager.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_scene.h"
#include "renderer/decal_sites.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_store.h"
#include "renderer/visibility_layout.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "support/decal_constant_path.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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

// The module globals are process-wide: set in the constructor, the defaults (false / true) back in the destructor.
struct ModuleGuard {
    ModuleGuard(bool exactAll, bool exactModule) {
        pipe::forward::setExactModuleAllScenes(exactAll);
        pipe::forward::setExactMaterialModule(exactModule);
    }
    ModuleGuard(const ModuleGuard&) = delete;
    ModuleGuard& operator=(const ModuleGuard&) = delete;
    ~ModuleGuard() {
        pipe::forward::setExactModuleAllScenes(false);
        pipe::forward::setExactMaterialModule(true);
    }
};

bool sameDesc(const pipe::PipelineDesc& a, const pipe::PipelineDesc& b) {
    return pipe::canonicalString(a) == pipe::canonicalString(b) && a.label == b.label;
}

bool constantOf(const pipe::PipelineDesc& d, u16 index, u32& bits) {
    for (u32 i = 0; i < d.constantCount; ++i) {
        if (d.constants[i].index == index) {
            bits = d.constants[i].bits;
            return true;
        }
    }
    return false;
}

constexpr u32 kTT = FEATURE_UNION_TEXTURE_TRANSFORM;
constexpr u32 kVC = FEATURE_UNION_VERTEX_COLOR;
constexpr u32 kDecals = FEATURE_UNION_DECALS;

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

// The frozen command of brief 38b3: the base, the mode, the capture tail.
std::vector<std::string> frozenBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
}

std::vector<std::string> modeArgs(char mode) {
    const std::vector<std::string> off = {"--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    std::vector<std::string> args;
    if (mode == 'U') {
        args = {"--rt", "off"};
        args.insert(args.end(), off.begin(), off.end());
        return args;
    }
    args = {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    return args;
}

std::vector<std::string> captureTail(const std::string& signal, u32 frame) {
    std::vector<std::string> tail = {"--capture-linear", "out/capture.pfm", "--capture-linear-frame", std::to_string(frame), "--capture-linear-signal", signal};
    tail.emplace_back("--report");
    tail.emplace_back("out/report.json");
    return tail;
}

std::vector<std::string> frozenCommand(const std::string& scenario, char mode, const std::string& signal, u32 frame, const std::vector<std::string>& extra) {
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
    const std::vector<std::string> tail = captureTail(signal, frame);
    a.insert(a.end(), tail.begin(), tail.end());
    return a;
}

} // namespace

// ---- B1: the descriptor mapping ----------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b2: decalModuleKernel maps the exact names into the exact-decal module and the plain names into the decal module") {
    const ModuleGuard guard(false, true);
    CHECK(pipe::forward::kExactDecalModulePrefix.size() == 17);
    CHECK(pipe::forward::decalModuleKernel("phx_exact::visibility_resolve") == "phx_exact_decal::visibility_resolve");
    CHECK(pipe::forward::decalModuleKernel("phx_exact::visibility_lit_resolve") == "phx_exact_decal::visibility_lit_resolve");
    CHECK(pipe::forward::decalModuleKernel("visibility_resolve") == "phx_decal::visibility_resolve");
    CHECK(pipe::forward::decalModuleKernel("visibility_lit_resolve") == "phx_decal::visibility_lit_resolve");
    CHECK(pipe::forward::decalModuleKernel("material_lighting_guides") == "phx_decal::material_lighting_guides");
    for (const char* name : {"phx_exact_decal::visibility_resolve", "phx_decal::visibility_resolve", "phx_exact::material_lighting_guides",
                             "visibility_adaptive", "visibility_tile", "forward_surface_fs"}) {
        CAPTURE(name);
        CHECK_THROWS_AS((void)pipe::forward::decalModuleKernel(name), std::logic_error);
        CHECK_THROWS_AS((void)pipe::forward::withDecals(computeDesc(name)), std::logic_error);
    }
}

TEST_CASE("F16 38b2: under exact-all the plain resolve names go to the exact-decal module and the guides kernel stays in the decal module") {
    const ModuleGuard guard(true, true);
    CHECK(pipe::forward::decalModuleKernel("visibility_resolve") == "phx_exact_decal::visibility_resolve");
    CHECK(pipe::forward::decalModuleKernel("visibility_lit_resolve") == "phx_exact_decal::visibility_lit_resolve");
    CHECK(pipe::forward::decalModuleKernel("material_lighting_guides") == "phx_decal::material_lighting_guides");
    CHECK(pipe::forward::decalModuleKernel("phx_exact::visibility_resolve") == "phx_exact_decal::visibility_resolve");
}

TEST_CASE("F16 38b2: under --debug-material-module fast a feature scene stays in the decal module with constant 22") {
    const ModuleGuard guard(false, false);
    const pipe::PipelineDesc out = pipe::forward::servedDesc(computeDesc("visibility_resolve"), MATERIAL_FEATURE_CLEARCOAT | kDecals);
    CHECK(out.functions[0] == "phx_decal::visibility_resolve");
    u32 bits = 0;
    REQUIRE(constantOf(out, 22, bits));
    CHECK(bits == 2u);
}

TEST_CASE("F16 38b2: withDecals takes all the functions of a pipeline from one module") {
    pipe::PipelineDesc d = computeDesc("visibility_resolve");
    d.functions[1] = "forward_fs";
    CHECK_THROWS_AS((void)pipe::forward::withDecals(d), std::logic_error);
    pipe::PipelineDesc linked = computeDesc("visibility_resolve");
    linked.linkedFunctions = {"rt_alpha_generic"};
    CHECK_THROWS_AS((void)pipe::forward::withDecals(linked), std::logic_error);
    // Control: the same descriptor without them maps.
    CHECK(pipe::forward::withDecals(computeDesc("visibility_resolve")).functions[0] == "phx_decal::visibility_resolve");
}

// ---- B2: servedDesc is the F15 composition -----------------------------------------------------------------------------------------

namespace {

// The chain of feature_pipelines.h's handleFor at the base, typed from the real functions.
pipe::PipelineDesc chainOf(const pipe::PipelineDesc& base, u32 mask) {
    pipe::PipelineDesc out = pipe::forward::withMaterialFeatures(base, mask & MATERIAL_FEATURES_ALL);
    if ((mask & kTT) != 0u) out = pipe::forward::withTextureTransform(out);
    if ((mask & kVC) != 0u) out = pipe::forward::withVertexColor(out);
    return out;
}

} // namespace

TEST_CASE("F16 38b2: servedDesc is the F15 composition plus DECALS last") {
    const ModuleGuard guard(false, true);
    std::vector<pipe::PipelineDesc> bases;
    bases.push_back(computeDesc("visibility_resolve"));
    bases.push_back(computeDesc("visibility_lit_resolve"));
    pipe::PipelineDesc classTwo = computeDesc("visibility_resolve");
    classTwo.constant(21, pipe::ConstantType::UInt, 2u);
    bases.push_back(classTwo);
    pipe::PipelineDesc sssOne = computeDesc("visibility_resolve");
    sssOne.constant(23, pipe::ConstantType::UInt, 1u);
    bases.push_back(sssOne);
    bases.push_back(computeDesc("material_lighting_guides"));
    const std::vector<u32> masks = {0u,
                                    MATERIAL_FEATURE_CLEARCOAT,
                                    MATERIAL_FEATURE_CLEARCOAT | MATERIAL_FEATURE_SPECULAR_IOR,
                                    MATERIAL_FEATURES_ALL,
                                    kTT,
                                    kVC,
                                    kTT | kVC | MATERIAL_FEATURE_CLEARCOAT,
                                    MATERIAL_FEATURES_ALL | kTT};
    for (const pipe::PipelineDesc& base : bases) {
        for (const u32 mask : masks) {
            CAPTURE(base.functions[0]);
            CAPTURE(mask);
            const pipe::PipelineDesc plain = pipe::forward::servedDesc(base, mask);
            CHECK(sameDesc(plain, chainOf(base, mask)));
            const pipe::PipelineDesc decorated = pipe::forward::servedDesc(base, mask | kDecals);
            CHECK(sameDesc(decorated, pipe::forward::withDecals(plain)));
        }
    }
}

// ---- B3: the twin truth table ------------------------------------------------------------------------------------------------------

namespace {

DecalResolveFacts factsOf(u32 featureUnion, u32 markers, bool lighting, bool binning, bool force, bool volumetric, bool allowed, bool walk) {
    DecalResolveFacts f;
    f.featureUnion = featureUnion;
    f.markers = markers;
    f.lighting = lighting;
    f.binning = binning;
    f.forceAllLobes = force;
    f.volumetricSubsurface = volumetric;
    f.subsurfaceAllowed = allowed;
    f.walkPossible = walk;
    return f;
}

void expectTwins(const DecalTwinRequests& got, const std::vector<DecalTwinRequest>& expected) {
    REQUIRE(got.count == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        CAPTURE(i);
        CHECK(got.items[i].slot == expected[i].slot);
        CHECK(got.items[i].mask == expected[i].mask);
        CHECK(got.items[i].legacyClass == expected[i].legacyClass);
        CHECK(got.items[i].sss == expected[i].sss);
    }
}

} // namespace

TEST_CASE("F16 38b2: decalResolveTwins truth table") {
    constexpr u32 clearcoat = 2u;
    constexpr u32 subsurface = 128u;
    // (i) featureless, nothing else.
    expectTwins(decalResolveTwins(factsOf(0, 0, false, false, false, false, false, false)), {{110, kDecals, -1, 0}});
    // (ii) markers.
    expectTwins(decalResolveTwins(factsOf(0, kTT | kVC, false, false, false, false, false, false)), {{110, kTT | kVC | kDecals, -1, 0}});
    // (iii) featureless + binning: the generic dispatch and the four legacy classes.
    expectTwins(decalResolveTwins(factsOf(0, 0, false, true, false, false, false, false)),
                {{110, kDecals, -1, 0}, {100, kDecals, 0, 0}, {101, kDecals, 1, 0}, {102, kDecals, 2, 0}, {103, kDecals, 3, 0}});
    // (iv) a feature scene with binning: the feature bins resolve it, only the generic twin is listed.
    expectTwins(decalResolveTwins(factsOf(clearcoat, 0, false, true, false, false, false, false)), {{110, clearcoat | kDecals, -1, 0}});
    // (v) the same with --resolve-features all: the legacy classes resolve it, with the all-lobes mask.
    expectTwins(decalResolveTwins(factsOf(clearcoat, 0, false, true, true, false, false, false)),
                {{110, MATERIAL_FEATURES_ALL | kDecals, -1, 0},
                 {100, MATERIAL_FEATURES_ALL | kDecals, 0, 0},
                 {101, MATERIAL_FEATURES_ALL | kDecals, 1, 0},
                 {102, MATERIAL_FEATURES_ALL | kDecals, 2, 0},
                 {103, MATERIAL_FEATURES_ALL | kDecals, 3, 0}});
    const u32 union130 = clearcoat | subsurface;
    // (vi) volumetric subsurface, allowed: the diffusion offset only.
    expectTwins(decalResolveTwins(factsOf(union130, 0, false, false, false, true, true, false)), {{160, union130 | kDecals, -1, 1}});
    // (vii) with a walk: the diffusion and the walk offsets.
    expectTwins(decalResolveTwins(factsOf(union130, 0, false, false, false, true, true, true)),
                {{160, union130 | kDecals, -1, 1}, {210, union130 | kDecals, -1, 2}});
    // (viii) not allowed yet (before the first setSubsurface): the plain offset too.
    expectTwins(decalResolveTwins(factsOf(union130, 0, false, false, false, true, false, true)),
                {{110, union130 | kDecals, -1, 0}, {160, union130 | kDecals, -1, 1}, {210, union130 | kDecals, -1, 2}});
    // (ix) volumetric subsurface without lobes is not a subsurface frame.
    expectTwins(decalResolveTwins(factsOf(0, 0, false, false, false, true, false, false)), {{110, kDecals, -1, 0}});
    // (x) everything: ten twins.
    expectTwins(decalResolveTwins(factsOf(union130, 0, false, true, true, true, true, true)),
                {{160, MATERIAL_FEATURES_ALL | kDecals, -1, 1},
                 {150, MATERIAL_FEATURES_ALL | kDecals, 0, 1},
                 {151, MATERIAL_FEATURES_ALL | kDecals, 1, 1},
                 {152, MATERIAL_FEATURES_ALL | kDecals, 2, 1},
                 {153, MATERIAL_FEATURES_ALL | kDecals, 3, 1},
                 {210, MATERIAL_FEATURES_ALL | kDecals, -1, 2},
                 {200, MATERIAL_FEATURES_ALL | kDecals, 0, 2},
                 {201, MATERIAL_FEATURES_ALL | kDecals, 1, 2},
                 {202, MATERIAL_FEATURES_ALL | kDecals, 2, 2},
                 {203, MATERIAL_FEATURES_ALL | kDecals, 3, 2}});
}

TEST_CASE("F16 38b2: decalResolveBase is the union-0 descriptor of prepareFrame") {
    const pipe::PipelineDesc lit = decalResolveBase({101, MATERIAL_FEATURES_ALL | kDecals, 1, 2}, true);
    CHECK(lit.kind == pipe::PipelineKind::Compute);
    CHECK(lit.label == "visibility_lit_resolve");
    CHECK(lit.functions[0] == "visibility_lit_resolve");
    CHECK(lit.functions[1].empty());
    CHECK(lit.functions[2].empty());
    REQUIRE(lit.constantCount == 2);
    CHECK(lit.constants[0].index == 21);
    CHECK(lit.constants[0].type == pipe::ConstantType::UInt);
    CHECK(lit.constants[0].bits == 1u);
    CHECK(lit.constants[1].index == 23);
    CHECK(lit.constants[1].type == pipe::ConstantType::UInt);
    CHECK(lit.constants[1].bits == 2u);
    const pipe::PipelineDesc plain = decalResolveBase({110, kDecals, -1, 0}, false);
    CHECK(plain.label == "visibility_resolve");
    CHECK(plain.functions[0] == "visibility_resolve");
    CHECK(plain.constantCount == 0);
}

// ---- B4: every resolve family has exactly one twin ---------------------------------------------------------------------------------

namespace {

template <typename Fn>
void forEachFacts(Fn&& fn) {
    const std::array<u32, 3> unions = {0u, 2u, 2u | 128u};
    const std::array<u32, 4> markers = {0u, kTT, kVC, kTT | kVC};
    for (const u32 un : unions) {
        for (const u32 marker : markers) {
            for (u32 bits = 0; bits < 64u; ++bits) {
                fn(factsOf(un, marker, (bits & 1u) != 0u, (bits & 2u) != 0u, (bits & 4u) != 0u, (bits & 8u) != 0u, (bits & 16u) != 0u, (bits & 32u) != 0u));
            }
        }
    }
}

u32 offsetOfSss(u32 sss) { return sss == 2u ? 100u : (sss == 1u ? 50u : 0u); }

} // namespace

TEST_CASE("F16 38b2: every resolve family has exactly one twin, built through servedDesc") {
    const ModuleGuard guard(false, true);
    u32 grid = 0;
    forEachFacts([&](const DecalResolveFacts& f) {
        ++grid;
        const DecalTwinRequests list = decalResolveTwins(f);
        CAPTURE(f.featureUnion);
        CAPTURE(f.markers);
        REQUIRE(list.count >= 1u);
        REQUIRE(list.count <= kMaxDecalResolveTwins);
        for (u32 i = 0; i < list.count; ++i) {
            const DecalTwinRequest& r = list.items[i];
            CAPTURE(i);
            CHECK((r.mask & kDecals) != 0u);
            for (u32 j = i + 1; j < list.count; ++j) CHECK_FALSE((r.slot == list.items[j].slot && r.mask == list.items[j].mask));
            const pipe::PipelineDesc base = decalResolveBase(r, f.lighting);
            const u32 plain = r.mask & ~kDecals;
            const pipe::PipelineDesc plainDesc = pipe::forward::servedDesc(base, plain);
            const pipe::PipelineDesc twin = pipe::forward::servedDesc(base, r.mask);
            CHECK(sameDesc(twin, pipe::forward::withDecals(plainDesc)));
            const bool exact = (plain & MATERIAL_FEATURES_ALL) != 0u;
            const std::string_view prefix = exact ? pipe::forward::kExactDecalModulePrefix : pipe::forward::kDecalModulePrefix;
            CHECK(twin.functions[0].rfind(prefix, 0) == 0);
            CHECK(twin.functions[1].empty());
            CHECK(twin.functions[2].empty());
            CHECK(twin.linkedFunctions.empty());
            REQUIRE(twin.constantCount >= 1u);
            CHECK(twin.constants[twin.constantCount - 1].index == 29);
            CHECK(twin.constants[twin.constantCount - 1].type == pipe::ConstantType::UInt);
            CHECK(twin.constants[twin.constantCount - 1].bits == 1u);
            CHECK(twin.constantCount == plainDesc.constantCount + 1u);
            u32 bits = 0;
            CHECK(constantOf(twin, 21, bits) == (r.legacyClass >= 0));
            CHECK(constantOf(twin, 23, bits) == (r.sss != 0u));
            const u32 so = offsetOfSss(r.sss);
            const u32 expectedSlot = r.legacyClass < 0 ? 110u + so : 100u + so + static_cast<u32>(r.legacyClass);
            CHECK(r.slot == expectedSlot);
        }
    });
    CHECK(grid == 768u);
    {   // exact-all: every featureless twin is in the exact-decal module
        const ModuleGuard exactAll(true, true);
        forEachFacts([&](const DecalResolveFacts& f) {
            const DecalTwinRequests list = decalResolveTwins(f);
            for (u32 i = 0; i < list.count; ++i) {
                const DecalTwinRequest& r = list.items[i];
                if ((r.mask & MATERIAL_FEATURES_ALL) != 0u) continue;
                const pipe::PipelineDesc twin = pipe::forward::servedDesc(decalResolveBase(r, f.lighting), r.mask);
                CHECK(twin.functions[0].rfind(pipe::forward::kExactDecalModulePrefix, 0) == 0);
            }
        });
    }
    {   // --debug-material-module fast: every feature twin is in the decal module with constant 22
        const ModuleGuard fast(false, false);
        forEachFacts([&](const DecalResolveFacts& f) {
            const DecalTwinRequests list = decalResolveTwins(f);
            for (u32 i = 0; i < list.count; ++i) {
                const DecalTwinRequest& r = list.items[i];
                if ((r.mask & MATERIAL_FEATURES_ALL) == 0u) continue;
                const pipe::PipelineDesc twin = pipe::forward::servedDesc(decalResolveBase(r, f.lighting), r.mask);
                CHECK(twin.functions[0].rfind(pipe::forward::kDecalModulePrefix, 0) == 0);
                u32 bits = 0;
                CHECK(constantOf(twin, 22, bits));
            }
        });
    }
}

// ---- B5: the class bins ------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b2: every class-plan pipeline maps into the exact-decal module, and the order of describe matters") {
    const ModuleGuard guard(false, true);
    std::ifstream in(std::string(PHOSPHOR_BINARY_DIR) + "/generated/pipeline/material_class_plan.json");
    REQUIRE(in.good());
    const nlohmann::json plan = nlohmann::json::parse(in);
    bool sawResolve = false, sawLit = false;
    for (const auto& p : plan["pipelines"]) {
        const std::string kernel = p["kernel"];
        REQUIRE(kernel.rfind("phx_exact::", 0) == 0);
        const std::string plainName = kernel.substr(11);
        sawResolve = sawResolve || kernel == "phx_exact::visibility_resolve";
        sawLit = sawLit || kernel == "phx_exact::visibility_lit_resolve";
        pipe::PipelineDesc desc = computeDesc(kernel);
        pipe::PipelineDesc plain = computeDesc(plainName);
        for (const auto& c : p["constants"]) {
            const u16 index = c["index"];
            const u32 value = c["value"];
            desc.constant(index, pipe::ConstantType::UInt, value);
            plain.constant(index, pipe::ConstantType::UInt, value);
        }
        CAPTURE(kernel);
        const pipe::PipelineDesc twin = pipe::forward::withDecals(desc);
        CHECK(twin.functions[0] == std::string(pipe::forward::kExactDecalModulePrefix) + plainName);
        REQUIRE(twin.constantCount == desc.constantCount + 1u);
        for (u32 i = 0; i < desc.constantCount; ++i) CHECK(twin.constants[i] == desc.constants[i]);
        CHECK(twin.constants[desc.constantCount].index == 29);
        CHECK(twin.constants[desc.constantCount].type == pipe::ConstantType::UInt);
        CHECK(twin.constants[desc.constantCount].bits == 1u);
        // The order trap: DECALS after the exact module lands in the exact-decal module, before it in the fast one.
        CHECK(pipe::canonicalString(pipe::forward::withDecals(pipe::forward::inExactModule(plain))) == pipe::canonicalString(twin));
        CHECK(pipe::forward::inExactModule(pipe::forward::withDecals(plain)).functions[0] == std::string(pipe::forward::kDecalModulePrefix) + plainName);
    }
    CHECK(sawResolve);
    CHECK(sawLit);
}

// ---- B6: the guides kernel ---------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b2: the guides kernel is served by the decal module in every scene") {
    for (const bool exactAll : {false, true}) {
        const ModuleGuard guard(exactAll, true);
        const pipe::PipelineDesc base = computeDesc("material_lighting_guides");
        for (const u32 m : {0u, 2u, MATERIAL_FEATURES_ALL, kTT | kVC, 2u | kTT}) {
            CAPTURE(exactAll);
            CAPTURE(m);
            const pipe::PipelineDesc twin = pipe::forward::servedDesc(base, m | kDecals);
            CHECK(twin.functions[0] == "phx_decal::material_lighting_guides");
            u32 bits = 0;
            const u32 lobes = m & MATERIAL_FEATURES_ALL;
            CHECK(constantOf(twin, 22, bits) == (lobes != 0u));
            if (lobes != 0u) CHECK(bits == lobes);
            CHECK(sameDesc(twin, pipe::forward::withDecals(pipe::forward::servedDesc(base, m))));
        }
    }
}

// ---- B7: the test-only control -----------------------------------------------------------------------------------------------------

namespace {

// The message of the refusal, or an empty string when `value` is accepted.
std::string refusal(const char* value, const LaunchOptions& options) {
    try {
        (void)decalClassNoMarker(value, options);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return std::string();
}

LaunchOptions parsedOptions(const std::vector<std::string>& command) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(error);
    REQUIRE(ok);
    return o;
}

} // namespace

TEST_CASE("F16 38b2: decalClassNoMarker accepts only 1, only where the decal module exists and binning is on") {
    std::vector<std::string> command = frozenCommand("decal-footprint-unlit", 'U', "hdr", 127, {});
    command.insert(command.end() - 2, {"--material-binning", "on"}); // before --report out/report.json
    const LaunchOptions ok = parsedOptions(command);
    REQUIRE(ok.visibility);
    REQUIRE(ok.decals);
    REQUIRE(ok.materialBinning);
    REQUIRE_FALSE(ok.tileResolve);
    REQUIRE_FALSE(ok.adaptiveShading);
    REQUIRE_FALSE(ok.graphScenario.has_value());

    std::vector<LaunchOptions> flips(6, ok);
    flips[0].decals = false;
    flips[1].visibility = false;
    flips[2].tileResolve = true;
    flips[3].adaptiveShading = true;
    flips[4].graphScenario = 0u;
    flips[5].materialBinning = false;

    // Unset: false everywhere.
    CHECK_FALSE(decalClassNoMarker(nullptr, ok));
    CHECK_FALSE(decalClassNoMarker("", ok));
    for (const LaunchOptions& f : flips) {
        CHECK_FALSE(decalClassNoMarker(nullptr, f));
        CHECK_FALSE(decalClassNoMarker("", f));
    }
    CHECK(decalClassNoMarker("1", ok));

    // Refused values.
    for (const char* value : {"0", "yes"}) {
        CAPTURE(value);
        const std::string what = refusal(value, ok);
        CHECK_FALSE(what.empty());
        CHECK(what.find("PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER") != std::string::npos);
        CHECK(what.find("must be 1") != std::string::npos);
    }
    // Refused where the decal module does not exist.
    for (size_t i = 0; i < 5; ++i) {
        CAPTURE(i);
        const std::string what = refusal("1", flips[i]);
        CHECK_FALSE(what.empty());
        CHECK(what.find("PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER") != std::string::npos);
        CHECK(what.find("decal module") != std::string::npos);
    }
    // Refused without binning.
    {
        const std::string what = refusal("1", flips[5]);
        CHECK_FALSE(what.empty());
        CHECK(what.find("PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER") != std::string::npos);
        CHECK(what.find("--material-binning on") != std::string::npos);
    }
    // Control: the parsed command without --material-binning on is refused, the same command with it accepted (one option decides).
    const LaunchOptions without = parsedOptions(frozenCommand("decal-footprint-unlit", 'U', "hdr", 127, {}));
    CHECK_FALSE(refusal("1", without).empty());
    CHECK(refusal("1", ok).empty());
}

// ---- B8 (first part): the rig names ------------------------------------------------------------------------------------------------

TEST_CASE("F16 38b2: the decal bench lists the four feature rigs after the 22") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 tickets 42 / 38c / 39 / 41: decal-clip, 38c's two rigs, 39's seven and 41's eighteen follow the four feature rigs; 40's twelve follow
    CHECK(names[22] == "decal-features-unlit");
    CHECK(names[23] == "decal-features-unlit-ref");
    CHECK(names[24] == "decal-features-restir");
    CHECK(names[25] == "decal-features-restir-ref");
    for (size_t i = 22; i < 26; ++i) {
        const std::string name(names[i]);
        CAPTURE(name);
        CHECK(DecalValidation::validScenario(name));
        CHECK(isDecalBenchScenario(name));
        CHECK_NOTHROW((void)DecalValidation(name));
        CHECK(DecalValidation::environmentRadiance(name) == 0.0f);
    }
}

// ---- B8: the rigs through the real store -------------------------------------------------------------------------------------------

namespace {

// A bench set up on a CPU scene, its decal table extracted as the engine does (the helper of tests/test_decal_apply.cpp).
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name) : bench(name) {
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);
        extractDecals(ecs, store, table);
    }
};

bool sameSurface(const DecalSurface& a, const DecalSurface& b) { return std::memcmp(&a, &b, sizeof(DecalSurface)) == 0; }

// What shadeSurface derives from a featureless material record without textures (material_shading.h:747, 762-764): factor x texel 1.0,
// clamp, saturate and mix(1, texel 1, occlusionStrength).
DecalSurface shaderBase(const GPUMaterial& m) {
    DecalSurface s;
    s.r = m.baseColor[0] * 1.0f;
    s.g = m.baseColor[1] * 1.0f;
    s.b = m.baseColor[2] * 1.0f;
    s.roughness = std::fmin(std::fmax(m.roughness * 1.0f, 0.04f), 1.0f);
    s.metallic = std::fmin(std::fmax(m.metallic * 1.0f, 0.0f), 1.0f);
    const float one = 1.0f, texel = 1.0f;
    s.occlusion = one + (texel - one) * m.occlusionStrength; // mix(1, texel, strength)
    return s;
}

GPUMaterial recordOf(const Rig& rig, const std::string& name) {
    const std::optional<u32> index = rig.scene.findMaterial(name);
    if (!index.has_value()) throw std::logic_error("material not found in the rig: " + name);
    return rig.store.materials()[*index];
}

u32 validInstances(const SceneStore& store) {
    u32 n = 0;
    for (const GPUInstance& i : store.instances()) n += (i.flags & INSTANCE_FLAG_VALID) != 0u ? 1u : 0u;
    return n;
}

// The MATERIAL_EXT_RECORDS records of the extension group of a material record.
std::vector<GPUMaterialExtRecord> groupOf(const Rig& rig, const GPUMaterial& m) {
    const std::span<const GPUMaterialExtRecord> all = rig.store.extensions();
    const size_t first = m.extensionIndex;
    if (first + MATERIAL_EXT_RECORDS > all.size()) throw std::logic_error("extension group out of range");
    return std::vector<GPUMaterialExtRecord>(all.begin() + static_cast<std::ptrdiff_t>(first),
                                             all.begin() + static_cast<std::ptrdiff_t>(first + MATERIAL_EXT_RECORDS));
}

struct FeatureRig {
    std::string_view name;
    bool             ref;
    std::string_view equalsName; // 38b1's rig whose records the feature rig must reproduce
};

constexpr std::array<FeatureRig, 4> kFeatureRigs{{{"decal-features-unlit", false, "decal-equals-material-restir"},
                                                  {"decal-features-unlit-ref", true, "decal-equals-material-restir-ref"},
                                                  {"decal-features-restir", false, "decal-equals-material-restir"},
                                                  {"decal-features-restir-ref", true, "decal-equals-material-restir-ref"}}};

} // namespace

TEST_CASE("F16 38b2: the spec flags of the four feature rigs, and sphereClearcoat is false on the 22 earlier names") {
    for (const FeatureRig& f : kFeatureRigs) {
        const std::string name(f.name);
        CAPTURE(name);
        const DecalScenarioSpec spec = DecalValidation::spec(name);
        CHECK(spec.stage);
        CHECK(spec.sphere);
        CHECK(spec.sphereClearcoat);
        CHECK(spec.sphereDecalParameters == f.ref);
        CHECK_FALSE(spec.pointLight);
        CHECK_FALSE(spec.mirroredFloor);
        CHECK(spec.cameraPosition == glm::vec3(0.0f, 2.5f, 4.0f));
        CHECK(spec.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
        CHECK(spec.environment == 0.0f);
        CHECK(spec.decals.size() == 1);
    }
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 tickets 42 / 38c / 39 / 41: decal-clip, 38c's two rigs, 39's seven and 41's eighteen follow the four feature rigs; 40's twelve follow
    for (size_t i = 0; i < 22; ++i) {
        const std::string name(names[i]);
        CAPTURE(name);
        CHECK_FALSE(DecalValidation::spec(name).sphereClearcoat);
    }
}

TEST_CASE("F16 38b2: the feature rigs carry a clearcoat on both spheres and the equals scene otherwise (DEC-1 on the records)") {
    for (const FeatureRig& f : kFeatureRigs) {
        const std::string name(f.name);
        CAPTURE(name);
        const Rig rig(name);
        const std::string sphereName = f.ref ? "decal-sphere-ref" : "decal-sphere";
        CHECK(validInstances(rig.store) == 3u);
        CHECK(rig.store.featureUnion() == MATERIAL_FEATURE_CLEARCOAT);
        REQUIRE(rig.table.rows.size() == 1);
        const GPUMaterial sphere = recordOf(rig, sphereName);
        CHECK(((sphere.flags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURES_ALL) == MATERIAL_FEATURE_CLEARCOAT);
        REQUIRE(sphere.extensionIndex != MATERIAL_EXTENSION_INVALID);
        const std::vector<GPUMaterialExtRecord> group = groupOf(rig, sphere);
        GPUMaterialExt0 ext0{};
        static_assert(sizeof(GPUMaterialExt0) <= sizeof(GPUMaterialExtRecord), "record 0 holds GPUMaterialExt0");
        std::memcpy(&ext0, &group[0], sizeof(GPUMaterialExt0));
        CHECK(ext0.clearcoatFactor == 1.0f);
        CHECK(ext0.clearcoatRoughness == 0.1f);
        CHECK(recordOf(rig, "decal-stage").extensionIndex == MATERIAL_EXTENSION_INVALID);

        // The equals rig of this side: the same sphere record except the feature bits and what follows `flags`, the same decal row.
        const std::string equalsName(f.equalsName);
        const Rig equals(equalsName);
        const GPUMaterial plainSphere = recordOf(equals, sphereName);
        CHECK(std::memcmp(&sphere, &plainSphere, offsetof(GPUMaterial, flags)) == 0);
        const u32 featureBits = MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT;
        CHECK((sphere.flags & ~featureBits) == (plainSphere.flags & ~featureBits));
        REQUIRE(equals.table.rows.size() == 1);
        CHECK(std::memcmp(&rig.table.rows[0], &equals.table.rows[0], sizeof(GPUDecal)) == 0);
    }
    for (const char* mode : {"unlit", "restir"}) {
        const std::string base = std::string("decal-features-") + mode;
        const Rig a(base);
        const Rig b(base + "-ref");
        const GPUMaterial sphereA = recordOf(a, "decal-sphere");
        const GPUMaterial sphereB = recordOf(b, "decal-sphere-ref");
        const std::vector<GPUMaterialExtRecord> groupA = groupOf(a, sphereA);
        const std::vector<GPUMaterialExtRecord> groupB = groupOf(b, sphereB);
        REQUIRE(groupA.size() == groupB.size());
        CHECK(std::memcmp(groupA.data(), groupB.data(), groupA.size() * sizeof(GPUMaterialExtRecord)) == 0);
        REQUIRE(a.table.rows.size() == 1);
        // DEC-1 on the records: the blend of the decal row over the base sphere is the -ref sphere's parameters, bit for bit.
        CHECK(sameSurface(decalBlendRow(a.table.rows[0], shaderBase(sphereA)), shaderBase(sphereB)));
        CHECK_FALSE(sameSurface(shaderBase(sphereA), shaderBase(sphereB))); // control
    }
}

// ---- B10: the launcher accepts every command of the runner side --------------------------------------------------------------------

namespace {

void expectAccepted(const std::vector<std::string>& command, const std::string& label) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

// "<a> <b>" (no operator+ chains inside loops and doctest macros).
std::string tagOf(std::string_view a, std::string_view b) {
    std::string out(a);
    out += ' ';
    out += b;
    return out;
}

// One of the six harvest commands of the ticket: 32 frames, no capture, --pipeline-sync, --harvest-pipelines.
std::vector<std::string> harvestCommand(const std::string& scenario, char mode, bool binning) {
    std::vector<std::string> a = frozenBase(scenario);
    const auto frames = std::find(a.begin(), a.end(), "--frames");
    if (frames != a.end()) *(frames + 1) = "32";
    const std::vector<std::string> m = modeArgs(mode);
    a.insert(a.end(), m.begin(), m.end());
    if (binning) {
        a.emplace_back("--material-binning");
        a.emplace_back("on");
    }
    a.emplace_back("--harvest-pipelines");
    a.emplace_back("out/harvest.json");
    return a;
}

} // namespace

TEST_CASE("F16 38b2: the launcher accepts every command of the runner side (the feature rigs, the extras, the harvest, the lobe guide)") {
    const std::array<std::string_view, 4> guides = {"guide-albedo", "guide-normal", "guide-material", "guide-emission"};
    // Each rig in its mode with its signals.
    for (const bool ref : {false, true}) {
        const std::string unlit = ref ? "decal-features-unlit-ref" : "decal-features-unlit";
        const std::string restir = ref ? "decal-features-restir-ref" : "decal-features-restir";
        expectAccepted(frozenCommand(unlit, 'U', "hdr", 127, {}), tagOf(unlit, "hdr"));
        expectAccepted(frozenCommand(restir, 'R', "hdr", 127, {}), tagOf(restir, "hdr"));
        for (const std::string_view guide : guides) expectAccepted(frozenCommand(restir, 'R', std::string(guide), 127, {}), tagOf(restir, guide));
        // The lobe-guide command: the base, mode R, --debug-lobe-guide 64 and the report, on both feature sides.
        expectAccepted(frozenCommand(restir, 'R', "hdr", 127, {"--debug-lobe-guide", "64"}), tagOf(restir, "lobe guide"));
    }
    // The extras.
    for (const char* extra : {"--decals", "--force-family"}) {
        const std::string value = std::string(extra) == "--decals" ? "off" : "apple9";
        for (const bool ref : {false, true}) {
            const std::string unlit = ref ? "decal-features-unlit-ref" : "decal-features-unlit";
            const std::string restir = ref ? "decal-features-restir-ref" : "decal-features-restir";
            expectAccepted(frozenCommand(unlit, 'U', "hdr", 127, {extra, value}), tagOf(unlit, extra));
            expectAccepted(frozenCommand(restir, 'R', "hdr", 127, {extra, value}), tagOf(restir, extra));
        }
    }
    expectAccepted(frozenCommand("decal-features-restir", 'R', "guide-albedo", 127, {"--debug-decals-corrupt", "after-guides"}), "after-guides");
    expectAccepted(frozenCommand("decal-features-unlit", 'U', "hdr", 127, {"--post", "--upscaler", "temporal"}), "temporal");
    expectAccepted(frozenCommand("decal-footprint-unlit", 'U', "hdr", 127, {"--material-binning", "on"}), "binning footprint unlit");
    expectAccepted(frozenCommand("decal-footprint", 'R', "guide-albedo", 127, {"--material-binning", "on"}), "binning footprint");
    expectAccepted(frozenCommand("decal-features-restir", 'R', "guide-albedo", 127, {"--material-binning", "on"}), "binning features");
    expectAccepted(frozenCommand("decal-footprint", 'R', "guide-albedo", 127, {"--debug-material-module", "exact-all"}), "exact-all");
    for (const char* flag : {"--debug-async-compute", "--debug-graph-transients"})
        expectAccepted(frozenCommand("decal-features-restir", 'R', "guide-albedo", 127, {flag}), tagOf("features", flag));
    // The six harvest commands: U / R, featureless / feature rig, with / without binning.
    expectAccepted(harvestCommand("decal-footprint-unlit", 'U', false), "harvest U");
    expectAccepted(harvestCommand("decal-footprint", 'R', false), "harvest R");
    expectAccepted(harvestCommand("decal-footprint-unlit", 'U', true), "harvest U binned");
    expectAccepted(harvestCommand("decal-footprint", 'R', true), "harvest R binned");
    expectAccepted(harvestCommand("decal-features-unlit", 'U', false), "harvest feature U");
    expectAccepted(harvestCommand("decal-features-restir", 'R', false), "harvest feature R");
    // Control: --debug-lobe-guide 1 in mode U is refused (F15's rule: the lobe guide needs the lighting path).
    {
        LaunchOptions o;
        std::string error;
        CHECK_FALSE(parseArgs(frozenCommand("decal-features-unlit", 'U', "hdr", 127, {"--debug-lobe-guide", "1"}), o, error));
    }
}

// ---- B11: source scans -------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            lines.push_back(line);
            line.clear();
        } else {
            line += c;
        }
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

std::string trimRight(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    return s;
}

std::string trimLeft(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : s.substr(first);
}

// The lines of `text` without comments (preprocessor lines kept), blank lines dropped, each trimmed (38b1's helper).
std::vector<std::string> codeLines(const std::string& text) {
    std::string stripped;
    bool inString = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (inString) {
            stripped += c;
            if (c == '"') inString = false;
        } else if (c == '"') {
            inString = true;
            stripped += c;
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') ++i;
            stripped += '\n';
        } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
            i += 2;
            while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/')) ++i;
            ++i;
            stripped += ' ';
        } else {
            stripped += c;
        }
    }
    std::vector<std::string> out;
    for (const std::string& line : splitLines(stripped)) {
        const std::string t = trimRight(trimLeft(line));
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

// A trimmed line of `text` equals `line`.
bool hasLine(const std::string& text, std::string_view line) {
    for (const std::string& raw : splitLines(text))
        if (trimRight(trimLeft(raw)) == line) return true;
    return false;
}

// (a): item 1's ten code lines.
constexpr std::array<std::string_view, 10> kModuleCode = {
    "#if defined(__FAST_MATH__) || defined(__RELAXED_MATH__)",
    "#error \"needs -fmetal-math-mode=safe (cmake/App.cmake PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals)\"",
    "#endif",
    "#pragma clang diagnostic ignored \"-Wmodules-import-nested-redundant\"",
    "#define PHOSPHOR_EXACT_MODULE 1",
    "#define PHOSPHOR_DECAL_MODULE 1",
    "#include <metal_stdlib>",
    "namespace phx_exact_decal {",
    "#include \"visibility_resolve.metal\"",
    "}"};

bool isModuleCode(const std::vector<std::string>& lines) {
    return lines.size() == kModuleCode.size() &&
           std::equal(lines.begin(), lines.end(), kModuleCode.begin(), [](const std::string& line, std::string_view expected) { return std::string_view(line) == expected; });
}

// (d): the module's lines in cmake/App.cmake, and the list the PREPEND lines build when applied in file order.
constexpr std::string_view kFlagLine = "set(PHOSPHOR_METAL_EXTRA_FLAGS_material_passes_exact_decals -fmetal-math-mode=safe)";
constexpr std::string_view kRemoveLine = "list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_exact_decals.metal)";
constexpr std::string_view kPrependHead = "list(PREPEND PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/";

std::vector<std::string> prependedList(const std::string& text) {
    std::vector<std::string> list;
    for (const std::string& raw : splitLines(text)) {
        const std::string t = trimRight(trimLeft(raw));
        if (t.rfind(kPrependHead, 0) != 0 || t.size() <= kPrependHead.size() + std::string_view(".metal)").size()) continue;
        const std::string name = t.substr(kPrependHead.size(), t.size() - kPrependHead.size() - std::string_view(".metal)").size());
        list.insert(list.begin(), name);
    }
    return list;
}

bool appCmakeOk(const std::string& text) {
    const std::vector<std::string> list = prependedList(text);
    const std::array<std::string_view, 4> expected = {"material_passes", "material_passes_exact", "material_passes_decals", "material_passes_exact_decals"};
    return hasLine(text, kFlagLine) && hasLine(text, kRemoveLine) && list.size() >= expected.size() &&
           std::equal(expected.begin(), expected.end(), list.begin(), [](std::string_view want, const std::string& got) { return want == got; });
}

std::string appCmakeSample(bool moduleLast) {
    const std::string head = std::string(kPrependHead);
    const std::string decals = head + "material_passes_decals.metal)\n";
    const std::string exactDecals = head + "material_passes_exact_decals.metal)\n";
    const std::string exact = head + "material_passes_exact.metal)\n";
    const std::string base = head + "material_passes.metal)\n";
    std::string text = std::string(kFlagLine) + "\n" + std::string(kRemoveLine) + "\n";
    if (!moduleLast) text += exactDecals;
    text += decals + exact + base;
    if (moduleLast) text += exactDecals;
    return text;
}

// (e) and (f): item 2's lines.
constexpr std::array<std::string_view, 2> kArchiveLines = {
    "# F16 ticket 38b2: the exact-decal module (defines in the file; it refuses to compile without the flag).",
    "[[ $name == material_passes_exact_decals.metal ]] && extra=(-fmetal-math-mode=safe)"};
bool hasAll(const std::string& text, const std::array<std::string_view, 2>& lines) { return hasLine(text, lines[0]) && hasLine(text, lines[1]); }

} // namespace

TEST_CASE("F16 38b2: the exact-decal module has exactly the ten code lines") {
    CHECK(isModuleCode(codeLines(readSource("shaders/material_passes_exact_decals.metal"))));
    // Canary: an extra line is a difference.
    std::vector<std::string> extra;
    extra.reserve(kModuleCode.size() + 1);
    for (const std::string_view line : kModuleCode) extra.emplace_back(line);
    CHECK(isModuleCode(extra));
    extra.insert(extra.begin() + 1, "#define OTHER 1");
    CHECK_FALSE(isModuleCode(extra));
    const std::vector<std::string> lines = codeLines("// comment\n#define PHOSPHOR_EXACT_MODULE 1 // note\n\n/* block */ namespace phx_exact_decal {\n}\n");
    CHECK(lines == std::vector<std::string>({"#define PHOSPHOR_EXACT_MODULE 1", "namespace phx_exact_decal {", "}"}));
}

TEST_CASE("F16 38b2: cmake/App.cmake builds the four material modules in order and gives the exact-decal module the safe maths flag") {
    CHECK(appCmakeOk(readSource("cmake/App.cmake")));
    CHECK(appCmakeOk(appCmakeSample(false)));
    CHECK_FALSE(appCmakeOk(appCmakeSample(true))); // canary: the module's PREPEND moved last
    CHECK_FALSE(appCmakeOk("list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS ${CMAKE_SOURCE_DIR}/shaders/material_passes_exact_decals.metal)\n"));
}

TEST_CASE("F16 38b2: tools/archive_check.sh passes the safe maths flag to the exact-decal module") {
    CHECK(hasAll(readSource("tools/archive_check.sh"), kArchiveLines));
    // Canaries: a text without the lines, a text with only one of them.
    CHECK_FALSE(hasAll("[[ $name == material_passes_exact.metal ]] && extra=(-fmetal-math-mode=safe)\n", kArchiveLines));
    CHECK_FALSE(hasAll(std::string(kArchiveLines[0]) + "\n", kArchiveLines));
}

namespace {

size_t countOf(const std::string& text, std::string_view part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines (with their backslash continuations).
// Newlines are kept.  (The stripper of tests/test_decal_sites.cpp.)
std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool lineStart = true;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (lineStart && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            lineStart = false;
            if (c == '#') {
                while (i < s.size() && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') ++i;
                    ++i;
                }
                continue;
            }
        }
        if (c == '\n') {
            out += c;
            lineStart = true;
            ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') out += '\n';
                ++i;
            }
            i += 2;
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < s.size() && s[i] != c) {
                if (s[i] == '\\') ++i;
                ++i;
            }
            ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

// The text between the braces of the function whose signature starts with `signature` (empty when not found).
std::string bodyOf(const std::string& text, std::string_view signature) {
    const size_t at = text.find(signature);
    if (at == std::string::npos) return std::string();
    const size_t paren = text.find(')', at);
    const size_t open = paren == std::string::npos ? std::string::npos : text.find('{', paren);
    if (open == std::string::npos) return std::string();
    int depth = 0;
    for (size_t i = open; i < text.size(); ++i) {
        if (text[i] == '{') ++depth;
        if (text[i] == '}' && --depth == 0) return text.substr(open + 1, i - open - 1);
    }
    return std::string();
}

// (b): item 5's line is in the body of runsShadeSurface, and only there.
constexpr std::string_view kExactSpecularLine = "if (f.rfind(\"phx_exact_decal::\", 0) == 0) f = f.substr(17);";

bool specularLineInside(const std::string& text) {
    const size_t signature = text.find("static bool runsShadeSurface(");
    if (signature == std::string::npos) return false;
    const size_t open = text.find('{', text.find(')', signature));
    if (open == std::string::npos) return false;
    int depth = 0;
    size_t close = std::string::npos;
    for (size_t i = open; i < text.size(); ++i) {
        if (text[i] == '{') ++depth;
        if (text[i] == '}' && --depth == 0) {
            close = i;
            break;
        }
    }
    if (close == std::string::npos) return false;
    const size_t line = text.find(kExactSpecularLine);
    return line != std::string::npos && line > open && line < close && countOf(text, kExactSpecularLine) == 1;
}

// (c): binPipeline keeps describe's last statement and applies the twin outside it, in both requests.
bool binPipelineOk(const std::string& text) {
    const std::string body = bodyOf(stripNonCode(text), "VisibilityRenderer::binPipeline(");
    constexpr std::string_view kReturn = "return pipe::forward::inExactModule(d);";
    constexpr std::string_view kDecalsCall = "pipe::forward::withDecals(";
    const size_t returnAt = body.find(kReturn);
    const size_t decalsAt = body.find(kDecalsCall);
    return !body.empty() && returnAt != std::string::npos && decalsAt != std::string::npos && decalsAt > returnAt && countOf(body, kReturn) == 1 &&
           countOf(body, kDecalsCall) == 1 && countOf(body, "twin(describe(") == 2;
}

} // namespace

TEST_CASE("F16 38b2: the pipeline cache gives the exact-decal kernels SPECULAR_MS (item 5's line sits in runsShadeSurface)") {
    CHECK(specularLineInside(readSource("src/platform/metal/pipeline_cache.cpp")));
    const std::string inside = "static bool runsShadeSurface(const D& d) {\n    for (;;) {\n        " + std::string(kExactSpecularLine) + "\n    }\n    return false;\n}\n";
    CHECK(specularLineInside(inside));
    const std::string outside = "static bool runsShadeSurface(const D& d) {\n    return false;\n}\n" + std::string(kExactSpecularLine) + "\n"; // canary
    CHECK_FALSE(specularLineInside(outside));
    CHECK_FALSE(specularLineInside("static bool other() {\n}\n"));
}

TEST_CASE("F16 38b2: binPipeline applies the DECALS twin outside describe, which still ends with inExactModule") {
    CHECK(binPipelineOk(readSource("src/platform/metal/visibility_renderer.cpp")));
    const std::string good =
        "void VisibilityRenderer::binPipeline(u32 m, bool o, bool decals) {\n"
        "    const auto describe = [&](const char* k) {\n        auto d = compute(k);\n        return pipe::forward::inExactModule(d);\n    };\n"
        "    const auto twin = [&](const D& d) { return decals ? pipe::forward::withDecals(d) : d; };\n"
        "    use(twin(describe(a)));\n    use(twin(describe(b)));\n}\n";
    CHECK(binPipelineOk(good));
    // Canary: describe returns the twin inside inExactModule (the exact bin would land in the fast module).
    const std::string inverted =
        "void VisibilityRenderer::binPipeline(u32 m, bool o, bool decals) {\n"
        "    const auto describe = [&](const char* k) {\n        auto d = compute(k);\n"
        "        return pipe::forward::inExactModule(decals ? pipe::forward::withDecals(d) : d);\n    };\n"
        "    use(twin(describe(a)));\n    use(twin(describe(b)));\n}\n";
    CHECK_FALSE(binPipelineOk(inverted));
    // Canary: one request left as describe(.
    const std::string oneBare =
        "void VisibilityRenderer::binPipeline(u32 m, bool o, bool decals) {\n"
        "    const auto describe = [&](const char* k) {\n        auto d = compute(k);\n        return pipe::forward::inExactModule(d);\n    };\n"
        "    const auto twin = [&](const D& d) { return decals ? pipe::forward::withDecals(d) : d; };\n"
        "    use(twin(describe(a)));\n    use(describe(b));\n}\n";
    CHECK_FALSE(binPipelineOk(oneBare));
}

// cmake/App.cmake's first REMOVE_ITEM list holds the sources material_passes.metal #includes; the reloader compiled the four F15.1 lobe
// modules alone (denoise_lobe.metal stops on its #error), so tools/hot_reload_check.sh's watcher reload always failed.

namespace {

std::vector<std::string> bundledByCmake(const std::string& cmake) {
    const std::string head = "list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS";
    const size_t at = cmake.find(head);
    const size_t end = at == std::string::npos ? std::string::npos : cmake.find(')', at + head.size());
    std::vector<std::string> names;
    if (end == std::string::npos) return names;
    const std::string block = cmake.substr(at, end - at);
    for (size_t p = block.find("/shaders/"); p != std::string::npos; p = block.find("/shaders/", p + 1)) {
        const size_t stop = block.find_first_of(" \n)", p);
        names.push_back(block.substr(p + 9, stop == std::string::npos ? std::string::npos : stop - p - 9));
    }
    return names;
}

bool reloaderBundles(const std::string& reloader, const std::vector<std::string>& names) {
    const size_t at = reloader.find("static constexpr const char* bundled[] = {");
    const size_t end = at == std::string::npos ? std::string::npos : reloader.find("};", at);
    if (end == std::string::npos || names.empty()) return false;
    const std::string block = reloader.substr(at, end - at);
    for (const std::string& n : names)
        if (block.find("\"" + n + "\"") == std::string::npos) return false;
    return reloader.find("return std::find(std::begin(bundled), std::end(bundled), name) != std::end(bundled);") != std::string::npos;
}

} // namespace

TEST_CASE("F16 battery triage: the hot-reload builder bundles every source App.cmake compiles through material_passes.metal") {
    const std::string cmake    = readSource("cmake/App.cmake");
    const std::string reloader = readSource("src/platform/metal/shader_reloader.cpp");
    const std::vector<std::string> names = bundledByCmake(cmake);
    CHECK(names == std::vector<std::string>({"forward.metal", "visibility_resolve.metal", "material_passes.metal", "restir_di_lobe.metal",
                                             "light_cluster_lobe.metal", "reflection_lobe.metal", "denoise_lobe.metal"}));
    CHECK(reloaderBundles(reloader, names));
    // Canaries: the pre-fix list (no lobe modules); a lobe module App.cmake bundles but the reloader compiles alone.
    const std::string old = "static constexpr const char* bundled[] = {\"forward.metal\", \"visibility_resolve.metal\", \"material_passes.metal\"};"
                            "return std::find(std::begin(bundled), std::end(bundled), name) != std::end(bundled);";
    CHECK_FALSE(reloaderBundles(old, names));
    std::string dropped = reloader;
    const size_t at = dropped.find("\"denoise_lobe.metal\"");
    REQUIRE(at != std::string::npos);
    dropped.replace(at, std::strlen("\"denoise_lobe.metal\""), "\"denoise.metal\"");
    CHECK_FALSE(reloaderBundles(dropped, names));
}
=======
// ===== F16 battery triage 2026-12-02: the hot-reload builder bundles what App.cmake compiles through material_passes.metal ==========
// cmake/App.cmake's first REMOVE_ITEM list holds the sources material_passes.metal #includes; the reloader compiled the four F15.1 lobe
// modules alone (denoise_lobe.metal stops on its #error), so tools/hot_reload_check.sh's watcher reload always failed.

namespace {

std::vector<std::string> bundledByCmake(const std::string& cmake) {
    const std::string head = "list(REMOVE_ITEM PHOSPHOR_METAL_SHADERS";
    const size_t at = cmake.find(head);
    const size_t end = at == std::string::npos ? std::string::npos : cmake.find(')', at + head.size());
    std::vector<std::string> names;
    if (end == std::string::npos) return names;
    const std::string block = cmake.substr(at, end - at);
    for (size_t p = block.find("/shaders/"); p != std::string::npos; p = block.find("/shaders/", p + 1)) {
        const size_t stop = block.find_first_of(" \n)", p);
        names.push_back(block.substr(p + 9, stop == std::string::npos ? std::string::npos : stop - p - 9));
    }
    return names;
}

bool reloaderBundles(const std::string& reloader, const std::vector<std::string>& names) {
    const size_t at = reloader.find("static constexpr const char* bundled[] = {");
    const size_t end = at == std::string::npos ? std::string::npos : reloader.find("};", at);
    if (end == std::string::npos || names.empty()) return false;
    const std::string block = reloader.substr(at, end - at);
    for (const std::string& n : names)
        if (block.find("\"" + n + "\"") == std::string::npos) return false;
    return reloader.find("return std::find(std::begin(bundled), std::end(bundled), name) != std::end(bundled);") != std::string::npos;
}

} // namespace

TEST_CASE("F16 battery triage: the hot-reload builder bundles every source App.cmake compiles through material_passes.metal") {
    const std::string cmake    = readSource("cmake/App.cmake");
    const std::string reloader = readSource("src/platform/metal/shader_reloader.cpp");
    const std::vector<std::string> names = bundledByCmake(cmake);
    CHECK(names == std::vector<std::string>({"forward.metal", "visibility_resolve.metal", "material_passes.metal", "restir_di_lobe.metal",
                                             "light_cluster_lobe.metal", "reflection_lobe.metal", "denoise_lobe.metal"}));
    CHECK(reloaderBundles(reloader, names));
    // Canaries: the pre-fix list (no lobe modules); a lobe module App.cmake bundles but the reloader compiles alone.
    const std::string old = "static constexpr const char* bundled[] = {\"forward.metal\", \"visibility_resolve.metal\", \"material_passes.metal\"};"
                            "return std::find(std::begin(bundled), std::end(bundled), name) != std::end(bundled);";
    CHECK_FALSE(reloaderBundles(old, names));
    std::string dropped = reloader;
    const size_t at = dropped.find("\"denoise_lobe.metal\"");
    REQUIRE(at != std::string::npos);
    dropped.replace(at, std::strlen("\"denoise_lobe.metal\""), "\"denoise.metal\"");
    CHECK_FALSE(reloaderBundles(dropped, names));
}
