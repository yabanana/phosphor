// F16 ticket 38b2: decals in the exact-module resolve and the material-binning classes.  Portable doctests (no GPU): the descriptor mapping
// (the exact-decal module), the one composition FeaturePipelines serves, the twins every resolve site needs, the test-only control, the
// four feature rigs and the source scans.  Every literal is typed from the ticket or the brief, never produced by the code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/decal_sites.h"
#include "renderer/gpu_types.h"
#include "renderer/visibility_layout.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>
#include <json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <initializer_list>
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
    REQUIRE(names.size() == 26);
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
