// F16 ticket 38c (engine side): decals in the indexed overflow fallback and the DI receivers.  Portable doctests (no GPU): the descriptor
// mapping of the raster pairs, the served fallback, the receiver fragment rule, the skip twin of a decorated pipeline, the two new rigs
// and the toggle, the launcher, and the source scans of the sites and the host wiring.  Every literal is typed from the ticket or the
// brief (.scratch/f16/briefs/38c.md), never produced by the code under test.
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "options/launch_options_f16.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/decal_scene.h"
#include "renderer/decal_sites.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/overflow_skip.h"
#include "renderer/scene_store.h"
#include "renderer/transparent_candidates.h"
#include "scene/ecs.h"
#include "testbench/decal_validation.h"
#include "testbench/scenario_catalogue.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 kTT = FEATURE_UNION_TEXTURE_TRANSFORM;
constexpr u32 kVC = FEATURE_UNION_VERTEX_COLOR;
constexpr u32 kDecals = FEATURE_UNION_DECALS;

pipe::PipelineDesc computeDesc(const std::string& name) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Compute;
    d.label = name;
    d.functions = {name, "", ""};
    return d;
}

bool sameDesc(const pipe::PipelineDesc& a, const pipe::PipelineDesc& b) {
    return pipe::canonicalString(a) == pipe::canonicalString(b) && a.label == b.label;
}

std::vector<pipe::FunctionConstant> constantsOf(const pipe::PipelineDesc& d) {
    return std::vector<pipe::FunctionConstant>(d.constants.begin(), d.constants.begin() + static_cast<std::ptrdiff_t>(d.constantCount));
}

pipe::FunctionConstant uintConstant(u16 index, u32 bits) {
    pipe::FunctionConstant c;
    c.index = index;
    c.type = pipe::ConstantType::UInt;
    c.bits = bits;
    return c;
}

// The shape of VisibilityRenderer::fallbackDesc (a Metal file the test cannot include).
pipe::PipelineDesc fallbackShape(bool lighting, u32 sss) {
    const rg::Format first = lighting ? rg::Format::RGBA32Float : rg::Format::RGBA16Float;
    pipe::PipelineDesc d = pipe::forward::genericDesc(first);
    d.label = "Visibility indexed overflow fallback";
    d.functions[0] = "forward_surface_vs";
    d.functions[1] = lighting ? "forward_surface_lit_fs" : "forward_surface_fs";
    d.output(0, first);
    d.output(1, rg::Format::RGBA16Float);
    d.output(2, rg::Format::RGBA16Float);
    d.output(3, rg::Format::RGBA16Float);
    d.output(4, rg::Format::RG16Float);
    d.output(5, rg::Format::R8Unorm);
    if (sss != 0u) {
        d.output(6, rg::Format::RGBA32Float);
        d.constant(23, pipe::ConstantType::UInt, sss);
    }
    return d;
}

// The decorated descriptor, typed by the caller: the shape with the typed stages and the typed constants appended.
pipe::PipelineDesc typedDecorated(pipe::PipelineDesc shape, const char* vertex, const char* fragment, const std::vector<pipe::FunctionConstant>& extra) {
    shape.functions[0] = vertex;
    shape.functions[1] = fragment;
    for (const pipe::FunctionConstant& c : extra) shape.constant(c.index, c.type, c.bits);
    return shape;
}

// The shape of DirectLightingPasses::receiverDesc.
pipe::PipelineDesc receiverShape(const char* fragment) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Render;
    d.label = "Indexed overflow DI guides";
    d.functions = {"forward_surface_vs", fragment, ""};
    d.indirectCommandBuffers = true;
    d.output(0, rg::Format::RGBA16Float).output(1, rg::Format::RGBA16Float).output(2, rg::Format::RG32Float).output(3, rg::Format::R16Float).output(4, rg::Format::R32Uint);
    return d;
}

std::string suffixed(std::string_view name, bool vc) {
    std::string out(name);
    if (vc) out.append("_vc");
    return out;
}

std::string decalName(std::string_view name, bool vc) {
    std::string out("phx_decal::");
    out.append(suffixed(name, vc));
    return out;
}

pipe::PipelineDesc pairDesc(const std::string& vertex, const std::string& fragment) {
    pipe::PipelineDesc d;
    d.kind = pipe::PipelineKind::Render;
    d.label = "pair";
    d.functions = {vertex, fragment, ""};
    d.indirectCommandBuffers = true;
    d.output(0, rg::Format::RGBA16Float).output(1, rg::Format::R32Uint);
    d.constant(22, pipe::ConstantType::UInt, 2u).constant(26, pipe::ConstantType::UInt, 1u);
    return d;
}

constexpr std::array<std::string_view, 5> kFragments{"forward_surface_fs", "forward_surface_lit_fs", "forward_di_receiver_fs",
                                                     "forward_di_receiver_guide_fs", "forward_di_receiver_guide_norog_fs"};

} // namespace

// ---- O1: the raster pairs ----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 38c O1: withDecals maps the ten indexed-overflow pairs into the decal module") {
    for (const std::string_view fragment : kFragments) {
        for (const bool vc : {false, true}) {
            const std::string vertex = suffixed("forward_surface_vs", vc);
            const std::string frag = suffixed(fragment, vc);
            CAPTURE(vertex);
            CAPTURE(frag);
            const pipe::PipelineDesc in = pairDesc(vertex, frag);
            const pipe::PipelineDesc out = pipe::forward::withDecals(in);
            CHECK(out.functions[0] == decalName("forward_surface_vs", vc));
            CHECK(out.functions[1] == decalName(fragment, vc));
            CHECK(out.functions[2].empty());
            CHECK(out.label == in.label);
            CHECK(out.kind == pipe::PipelineKind::Render);
            CHECK(out.indirectCommandBuffers);
            CHECK(out.colorCount == in.colorCount);
            CHECK(out.color == in.color);
            const std::vector<pipe::FunctionConstant> expected = {uintConstant(22, 2u), uintConstant(26, 1u), uintConstant(29, 1u)};
            CHECK(constantsOf(out) == expected);
            // An existing 29 = 0 is replaced in place.
            pipe::PipelineDesc withZero = in;
            withZero.constant(29, pipe::ConstantType::UInt, 0u);
            const pipe::PipelineDesc replaced = pipe::forward::withDecals(withZero);
            CHECK(replaced.constantCount == 3u);
            CHECK(constantsOf(replaced) == expected);
        }
    }
}

TEST_CASE("F16 38c O1: withDecals still throws for everything that is not an indexed-overflow pair or a single kernel") {
    CHECK_THROWS_AS((void)pipe::forward::withDecals(pairDesc("forward_vs", "forward_fs")), std::logic_error);
    CHECK_THROWS_AS((void)pipe::forward::withDecals(pairDesc("forward_surface_vs", "forward_shadow_receiver_fs")), std::logic_error);
    CHECK_THROWS_AS((void)pipe::forward::withDecals(pairDesc("forward_surface_vs", "forward_surface_fs_vc")), std::logic_error);
    CHECK_THROWS_AS((void)pipe::forward::withDecals(pairDesc("forward_surface_vs_vc", "forward_surface_fs")), std::logic_error);
    pipe::PipelineDesc third = pairDesc("forward_surface_vs", "forward_surface_fs");
    third.functions[2] = "x";
    CHECK_THROWS_AS((void)pipe::forward::withDecals(third), std::logic_error);
    pipe::PipelineDesc linked = pairDesc("forward_surface_vs", "forward_surface_fs");
    linked.linkedFunctions = {"rt_alpha_generic"};
    CHECK_THROWS_AS((void)pipe::forward::withDecals(linked), std::logic_error);
    CHECK_THROWS_AS((void)pipe::forward::withDecals(pairDesc("phx_decal::forward_surface_vs", "phx_decal::forward_surface_fs")), std::logic_error);
    CHECK_THROWS_AS((void)pipe::forward::withDecals(pairDesc("forward_surface_tskip_vs", "forward_surface_fs")), std::logic_error);
    pipe::PipelineDesc mesh = pairDesc("forward_surface_vs", "forward_surface_fs");
    mesh.kind = pipe::PipelineKind::Mesh;
    CHECK_THROWS_AS((void)pipe::forward::withDecals(mesh), std::logic_error);
    pipe::PipelineDesc compute = pairDesc("forward_surface_vs", "forward_surface_fs");
    compute.kind = pipe::PipelineKind::Compute;
    CHECK_THROWS_AS((void)pipe::forward::withDecals(compute), std::logic_error);
    // Controls: the single kernels still map, a forward fragment is no kernel.
    CHECK(pipe::forward::withDecals(computeDesc("visibility_resolve")).functions[0] == "phx_decal::visibility_resolve");
    CHECK_THROWS_AS((void)pipe::forward::withDecals(computeDesc("forward_surface_fs")), std::logic_error);
}

// ---- O2: the served fallback -------------------------------------------------------------------------------------------------------

namespace {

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

// The expected constants of a served fallback, typed from the ticket: 23 = sss, 22 = lobes, 26, 27, 29 in that order.
std::vector<pipe::FunctionConstant> expectedFallbackConstants(u32 sss, u32 mask) {
    std::vector<pipe::FunctionConstant> out;
    if (sss != 0u) out.push_back(uintConstant(23, sss));
    if ((mask & MATERIAL_FEATURES_ALL) != 0u) out.push_back(uintConstant(22, mask & MATERIAL_FEATURES_ALL));
    if ((mask & kTT) != 0u) out.push_back(uintConstant(26, 1u));
    if ((mask & kVC) != 0u) out.push_back(uintConstant(27, 1u));
    out.push_back(uintConstant(29, 1u));
    return out;
}

void checkServedFallback(bool lighting, u32 sss, u32 mask) {
    const pipe::PipelineDesc shape = fallbackShape(lighting, sss);
    const pipe::PipelineDesc d = pipe::forward::servedDesc(shape, mask | kDecals);
    const bool vc = (mask & kVC) != 0u;
    CHECK(sameDesc(d, pipe::forward::withDecals(pipe::forward::servedDesc(shape, mask))));
    CHECK(d.functions[0] == decalName("forward_surface_vs", vc));
    CHECK(d.functions[1] == decalName(lighting ? "forward_surface_lit_fs" : "forward_surface_fs", vc));
    CHECK(constantsOf(d) == expectedFallbackConstants(sss, mask));
    CHECK(d.label == shape.label);
    CHECK(d.color == shape.color);
    CHECK(d.colorCount == shape.colorCount);
    const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(d);
    if (!twin.has_value()) {
        FAIL("no skip twin for a served decorated fallback");
        return;
    }
    CHECK(twin->constantCount <= pipe::MAX_FUNCTION_CONSTANTS);
    CHECK(twin->constants[twin->constantCount - 1u] == uintConstant(28, TRANSPARENT_LIST_BITS));
    CHECK(twin->functions[0] == suffixed("phx_decal::forward_surface_tskip_vs", vc));
}

} // namespace

TEST_CASE("F16 38c O2: the served overflow fallback is the F15 composition plus DECALS, both stages in the decal module") {
    const ModuleGuard guard(false, true);
    const std::array<u32, 8> masks = {0u, 2u, MATERIAL_FEATURES_ALL, kTT, kVC, kTT | kVC, 2u | kVC, MATERIAL_FEATURES_ALL | kTT | kVC};
    for (const bool lighting : {false, true}) {
        for (const u32 sss : {0u, 1u, 2u}) {
            for (const u32 mask : masks) {
                CAPTURE(lighting);
                CAPTURE(sss);
                CAPTURE(mask);
                checkServedFallback(lighting, sss, mask);
            }
        }
    }
    // Typed descriptors (i) and (ii) of O4.
    const pipe::PipelineDesc lit = typedDecorated(fallbackShape(true, 0), "phx_decal::forward_surface_vs", "phx_decal::forward_surface_lit_fs", {uintConstant(29, 1u)});
    CHECK(sameDesc(pipe::forward::servedDesc(fallbackShape(true, 0), kDecals), lit));
    const pipe::PipelineDesc litVc = typedDecorated(fallbackShape(true, 0), "phx_decal::forward_surface_vs_vc", "phx_decal::forward_surface_lit_fs_vc",
                                                    {uintConstant(27, 1u), uintConstant(29, 1u)});
    CHECK(sameDesc(pipe::forward::servedDesc(fallbackShape(true, 0), kVC | kDecals), litVc));
}

TEST_CASE("F16 38c O2: the fallback stages are the same under the exact-all guard and under the fast guard") {
    const std::array<bool, 2> exactAll = {true, false};
    for (const bool all : exactAll) {
        const ModuleGuard guard(all, !all);
        CAPTURE(all);
        const pipe::PipelineDesc d = pipe::forward::servedDesc(fallbackShape(true, 0), MATERIAL_FEATURES_ALL | kDecals);
        CHECK(d.functions[0] == "phx_decal::forward_surface_vs");
        CHECK(d.functions[1] == "phx_decal::forward_surface_lit_fs");
    }
}

TEST_CASE("F16 38c O2: the ticket's table of the overflow fallbacks") {
    const ModuleGuard guard(false, true);
    struct Row {
        const char* rig;
        bool lighting;
        u32 mask;
        const char* vertex;
        const char* fragment;
        std::vector<pipe::FunctionConstant> constants;
    };
    const std::vector<Row> rows = {
        {"decal-footprint-unlit", false, kDecals, "phx_decal::forward_surface_vs", "phx_decal::forward_surface_fs", {uintConstant(29, 1u)}},
        {"decal-footprint", true, kDecals, "phx_decal::forward_surface_vs", "phx_decal::forward_surface_lit_fs", {uintConstant(29, 1u)}},
        {"decal-footprint-vc", true, kVC | kDecals, "phx_decal::forward_surface_vs_vc", "phx_decal::forward_surface_lit_fs_vc",
         {uintConstant(27, 1u), uintConstant(29, 1u)}},
        {"decal-features-restir", true, 2u | kDecals, "phx_decal::forward_surface_vs", "phx_decal::forward_surface_lit_fs",
         {uintConstant(22, 2u), uintConstant(29, 1u)}}};
    for (const Row& row : rows) {
        CAPTURE(row.rig);
        const pipe::PipelineDesc d = pipe::forward::servedDesc(fallbackShape(row.lighting, 0), row.mask);
        CHECK(d.functions[0] == row.vertex);
        CHECK(d.functions[1] == row.fragment);
        CHECK(constantsOf(d) == row.constants);
    }
}

// ---- O3: the receiver fragment -----------------------------------------------------------------------------------------------------

TEST_CASE("F16 38c O3: receiverFragment picks forward_di_receiver_fs for the decal-only mask and the F15 guide receiver otherwise") {
    for (const bool noRog : {false, true}) {
        CAPTURE(noRog);
        CHECK(std::string(receiverFragment(FEATURE_UNION_DECALS, noRog)) == "forward_di_receiver_fs");
    }
    const std::array<u32, 6> lobes = {0u, 1u, 2u, 3u, 128u, MATERIAL_FEATURES_ALL};
    const std::array<u32, 4> markers = {0u, kTT, kVC, kTT | kVC};
    for (const u32 lobe : lobes) {
        for (const u32 marker : markers) {
            const u32 m = lobe | marker;
            if (m == 0u) continue;
            CAPTURE(m);
            CHECK(std::string(receiverFragment(m, false)) == "forward_di_receiver_guide_fs");
            CHECK(std::string(receiverFragment(m, true)) == "forward_di_receiver_guide_norog_fs");
            for (const bool noRog : {false, true}) {
                CHECK(std::string(receiverFragment(m | kDecals, noRog)) == std::string(receiverFragment(m, noRog)));
                // Identity of every non-decal receiver: the descriptor is the one the base lambda gave.
                const char* base = noRog ? "forward_di_receiver_guide_norog_fs" : "forward_di_receiver_guide_fs";
                CHECK(sameDesc(pipe::forward::servedDesc(receiverShape(receiverFragment(m, noRog)), m), pipe::forward::servedDesc(receiverShape(base), m)));
            }
        }
    }
    // The ticket's table, typed.
    {
        const pipe::PipelineDesc d = pipe::forward::servedDesc(receiverShape(receiverFragment(kDecals, false)), kDecals);
        CHECK(d.functions[0] == "phx_decal::forward_surface_vs");
        CHECK(d.functions[1] == "phx_decal::forward_di_receiver_fs");
        const std::vector<pipe::FunctionConstant> expected = {uintConstant(29, 1u)};
        CHECK(constantsOf(d) == expected);
    }
    {
        const pipe::PipelineDesc d = pipe::forward::servedDesc(receiverShape(receiverFragment(kVC | kDecals, false)), kVC | kDecals);
        CHECK(d.functions[0] == "phx_decal::forward_surface_vs_vc");
        CHECK(d.functions[1] == "phx_decal::forward_di_receiver_guide_fs_vc");
        const std::vector<pipe::FunctionConstant> expected = {uintConstant(27, 1u), uintConstant(29, 1u)};
        CHECK(constantsOf(d) == expected);
    }
    {
        const pipe::PipelineDesc d = pipe::forward::servedDesc(receiverShape(receiverFragment(2u | kDecals, false)), 2u | kDecals);
        CHECK(d.functions[0] == "phx_decal::forward_surface_vs");
        CHECK(d.functions[1] == "phx_decal::forward_di_receiver_guide_fs");
        const std::vector<pipe::FunctionConstant> expected = {uintConstant(22, 2u), uintConstant(29, 1u)};
        CHECK(constantsOf(d) == expected);
    }
}

// ---- O4: the skip twin of a decorated pipeline -------------------------------------------------------------------------------------

namespace {

void expectSkipTwin(const pipe::PipelineDesc& decorated, const char* twinVertex) {
    const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(decorated);
    if (!twin.has_value()) {
        FAIL("overflowSkipDesc returned nullopt for " << decorated.functions[0]);
        return;
    }
    CHECK(twin->functions[0] == twinVertex);
    CHECK(twin->functions[1] == decorated.functions[1]);
    CHECK(twin->functions[2].empty());
    CHECK(twin->label == decorated.label + " (overflow skip)");
    CHECK(twin->kind == decorated.kind);
    CHECK(twin->colorCount == decorated.colorCount);
    CHECK(twin->color == decorated.color);
    CHECK(twin->indirectCommandBuffers == decorated.indirectCommandBuffers);
    std::vector<pipe::FunctionConstant> expected = constantsOf(decorated);
    expected.push_back(uintConstant(28, TRANSPARENT_LIST_BITS));
    CHECK(constantsOf(*twin) == expected);
}

} // namespace

TEST_CASE("F16 38c O4: a decorated overflow pipeline has a skip twin whose both stages come from the decal module") {
    const pipe::PipelineDesc lit = typedDecorated(fallbackShape(true, 0), "phx_decal::forward_surface_vs", "phx_decal::forward_surface_lit_fs", {uintConstant(29, 1u)});
    expectSkipTwin(lit, "phx_decal::forward_surface_tskip_vs");
    const pipe::PipelineDesc litVc = typedDecorated(fallbackShape(true, 0), "phx_decal::forward_surface_vs_vc", "phx_decal::forward_surface_lit_fs_vc",
                                                    {uintConstant(27, 1u), uintConstant(29, 1u)});
    expectSkipTwin(litVc, "phx_decal::forward_surface_tskip_vs_vc");
    const pipe::PipelineDesc receiver = typedDecorated(receiverShape("forward_di_receiver_fs"), "phx_decal::forward_surface_vs", "phx_decal::forward_di_receiver_fs",
                                                       {uintConstant(29, 1u)});
    expectSkipTwin(receiver, "phx_decal::forward_surface_tskip_vs");
}

TEST_CASE("F16 38c O4: no skip twin for the exact-decal stages, the unused forward copies or an already skipped pipeline") {
    CHECK_FALSE(overflowSkipDesc(typedDecorated(fallbackShape(true, 0), "phx_exact_decal::forward_surface_vs", "phx_exact_decal::forward_surface_lit_fs", {})).has_value());
    CHECK_FALSE(overflowSkipDesc(typedDecorated(fallbackShape(true, 0), "phx_decal::forward_vs", "phx_decal::forward_fs", {})).has_value());
    CHECK_FALSE(overflowSkipDesc(typedDecorated(fallbackShape(true, 0), "phx_decal::forward_surface_tskip_vs", "phx_decal::forward_surface_lit_fs", {})).has_value());
    // Control: the plain fallback still maps to 13a's skip stage.
    const std::optional<pipe::PipelineDesc> plain = overflowSkipDesc(fallbackShape(true, 0));
    if (!plain.has_value()) {
        FAIL("the plain fallback lost its skip twin");
        return;
    }
    CHECK(plain->functions[0] == "forward_surface_tskip_vs");
}

// ---- O5 (red part): the rig names --------------------------------------------------------------------------------------------------

TEST_CASE("F16 38c O5: the decal bench lists decal-footprint-vc and decal-toggle after decal-clip") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 tickets 39 / 41: its seven rigs and 41's eighteen follow decal-toggle; 40's twelve follow
    CHECK(names[27] == "decal-footprint-vc");
    CHECK(names[28] == "decal-toggle");
    for (const std::string_view name : {"decal-footprint-vc", "decal-toggle"}) {
        const std::string text(name);
        CAPTURE(text);
        CHECK(DecalValidation::validScenario(text));
        CHECK(materialScenario(text).family == ScenarioFamily::Decal);
    }
}

// ---- O5: the rigs ------------------------------------------------------------------------------------------------------------------

namespace {

// A bench set up on a CPU scene, its decal table extracted as the engine does (the helper of tests/test_decal_apply.cpp).
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name, u32 toggleEvery = 0) : bench(name, toggleEvery) {
        bench.setup(ecs, scene, textures);
        resync();
    }
    void resync() {
        store.sync(ecs, scene);
        extractDecals(ecs, store, table);
    }
    void update(u32 calls) {
        for (u32 i = 0; i < calls; ++i) {
            bench.update(1.0f / 60.0f, ecs);
            resync();
        }
    }
};

u32 validInstances(const SceneStore& store) {
    u32 n = 0;
    for (const GPUInstance& i : store.instances()) n += (i.flags & INSTANCE_FLAG_VALID) != 0u ? 1u : 0u;
    return n;
}

bool sameRows(const DecalTable& a, const DecalTable& b) {
    if (a.rows.size() != b.rows.size()) return false;
    for (size_t i = 0; i < a.rows.size(); ++i)
        if (std::memcmp(&a.rows[i], &b.rows[i], sizeof(GPUDecal)) != 0) return false;
    return true;
}

bool sameComponent(const DecalComponent& a, const DecalComponent& b) {
    return a.baseColorFactor == b.baseColorFactor && a.emissiveFactor == b.emissiveFactor && a.roughness == b.roughness && a.metallic == b.metallic &&
           a.occlusion == b.occlusion && a.normalScale == b.normalScale && a.opacity == b.opacity && a.channels == b.channels && a.sortOrder == b.sortOrder;
}

} // namespace

TEST_CASE("F16 38c O5: the specs of decal-footprint-vc and decal-toggle") {
    const DecalScenarioSpec footprint = DecalValidation::spec("decal-footprint");
    REQUIRE(footprint.decals.size() == 3);
    for (const std::string_view name : {"decal-footprint-vc", "decal-toggle"}) {
        const std::string text(name);
        CAPTURE(text);
        const DecalScenarioSpec spec = DecalValidation::spec(text);
        CHECK(spec.stage);
        CHECK(spec.cameraPosition == glm::vec3(0.0f, 2.5f, 4.0f));
        CHECK(spec.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
        CHECK(spec.environment == 0.0f);
        CHECK_FALSE(spec.sphere);
        CHECK_FALSE(spec.pointLight);
        CHECK_FALSE(spec.mirroredFloor);
        REQUIRE(spec.decals.size() == 3);
        for (size_t i = 0; i < 3; ++i) {
            CHECK(spec.decals[i].centre == footprint.decals[i].centre);
            CHECK(spec.decals[i].size == footprint.decals[i].size);
            CHECK(spec.decals[i].rotation == footprint.decals[i].rotation);
            CHECK(sameComponent(spec.decals[i].component, footprint.decals[i].component));
        }
    }
    CHECK(DecalValidation::spec("decal-footprint-vc").floorVertexColor);
    CHECK_FALSE(DecalValidation::spec("decal-footprint-vc").toggle);
    CHECK(DecalValidation::spec("decal-footprint-vc").toggleTarget.empty());
    CHECK_FALSE(DecalValidation::spec("decal-toggle").floorVertexColor);
    CHECK(DecalValidation::spec("decal-toggle").toggle);
    CHECK(DecalValidation::spec("decal-toggle").toggleTarget == "decal entities");
    CHECK(DecalValidation::toggleTarget("decal-toggle") == "decal entities");
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 tickets 39 / 41: its seven rigs and 41's eighteen follow decal-toggle; 40's twelve follow
    for (size_t i = 0; i < 27; ++i) {
        const std::string text(names[i]);
        CAPTURE(text);
        const DecalScenarioSpec spec = DecalValidation::spec(text);
        CHECK_FALSE(spec.floorVertexColor);
        CHECK_FALSE(spec.toggle);
        CHECK(spec.toggleTarget.empty());
        CHECK(DecalValidation::toggleTarget(text).empty());
    }
    CHECK(DecalValidation::toggleTarget("unknown").empty());
}

// W9-W11 residue (review of ticket 38c): the title said "on the floor only", which no assertion can tell: the store pads a mesh
// without COLOR_0 with white once any mesh has one (src/renderer/gpu_scene.cpp:35-38), so the stream is white everywhere whichever
// mesh carried the colours.  The case states what it proves: a white stream parallel to the vertices of both meshes (one entry per
// vertex, the wall's 33 x 17 padded) in the rig, none in its plain twin.
TEST_CASE("F16 38c O5: decal-footprint-vc carries a white COLOR_0 stream parallel to the vertices, its plain twin none, through the real store") {
    const Rig vc("decal-footprint-vc");
    const Rig plain("decal-footprint");
    CHECK(validInstances(vc.store) == 2u);
    CHECK(vc.store.vertexColorInUse());
    CHECK(vc.store.pipelineFeatureUnion() == FEATURE_UNION_VERTEX_COLOR);
    REQUIRE(vc.scene.vertexColors().size() == 1650u); // 33 x 33 floor + 33 x 17 wall
    CHECK(vc.scene.vertexColors().size() == vc.scene.vertices().size());    // parallel to the vertices
    CHECK(plain.scene.vertices().size() == vc.scene.vertices().size());     // the twin holds the same two meshes
    for (const glm::vec4& c : vc.scene.vertexColors()) CHECK(c == glm::vec4(1.0f));
    CHECK(sameRows(vc.table, plain.table));
    CHECK(vc.table.rows.size() == 3u);
    // Control: the plain rig has no vertex-colour stream.
    CHECK_FALSE(plain.store.vertexColorInUse());
    CHECK(plain.scene.vertexColors().empty());
}

TEST_CASE("F16 38c O5: decal-toggle creates its three decals at update N and destroys them at 2N") {
    const Rig plain("decal-footprint");
    REQUIRE(plain.table.rows.size() == 3u);
    Rig rig("decal-toggle", 20);
    CHECK(rig.table.rows.empty());
    rig.update(19);
    CHECK(rig.table.rows.empty());
    CHECK_FALSE(rig.bench.takeToggleEvent());
    rig.update(1);
    CHECK(sameRows(rig.table, plain.table));
    CHECK(rig.bench.takeToggleEvent());
    CHECK_FALSE(rig.bench.takeToggleEvent());
    rig.update(20);
    CHECK(rig.table.rows.empty());
    CHECK(rig.bench.takeToggleEvent());
    rig.update(20);
    CHECK(rig.table.rows.size() == 3u);
    // Without --material-toggle-every the rig never toggles.
    Rig still("decal-toggle");
    still.update(100);
    CHECK(still.table.rows.empty());
    CHECK_FALSE(still.bench.takeToggleEvent());
    CHECK_THROWS_AS(DecalValidation("decal-footprint", 20), std::invalid_argument);
    CHECK_THROWS_AS(DecalValidation("decal-appear", 1), std::invalid_argument);
    CHECK_NOTHROW(DecalValidation("decal-toggle", 20));
}

// ---- O6: the launcher --------------------------------------------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

std::vector<std::string> frozenBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
}

std::vector<std::string> modeArgs(char mode) {
    if (mode == 'U')
        return {"--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
}

// The frozen command of brief 38c1: the base, the mode, the extras (appended; an option already present has its value replaced) and the capture tail.
std::vector<std::string> frozenCommand(const std::string& scenario, char mode, const std::string& signal, const std::vector<std::string>& extra) {
    std::vector<std::string> a = frozenBase(scenario);
    const std::vector<std::string> m = modeArgs(mode);
    a.insert(a.end(), m.begin(), m.end());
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
    const std::vector<std::string> tail = {"--capture-linear", "out/capture.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", signal, "--report", "out/report.json"};
    a.insert(a.end(), tail.begin(), tail.end());
    return a;
}

void expectAccepted(const std::vector<std::string>& command, const std::string& label) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

// The activation command of brief 38c1 (the script adds the frame counts and the trace).
std::vector<std::string> activationCommand(const std::vector<std::string>& extra) {
    std::vector<std::string> a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "decal-toggle", "--material-toggle-every", "150",
                                  "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir",
                                  "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--resolution", "1920x1080",
                                  "--frames", "600", "--warmup", "120", "--no-vsync", "--no-ui", "--frame-trace", "out/activation-trace.csv"};
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
}

} // namespace

TEST_CASE("F16 38c O6: the launcher accepts every command of the runner side") {
    expectAccepted(frozenCommand("decal-footprint-unlit", 'U', "hdr", {}), "U footprint-unlit");
    for (const char* signal : {"hdr", "resolve-normal", "reactive"}) expectAccepted(frozenCommand("decal-footprint-unlit", 'U', signal, {}), signal);
    for (const char* scenario : {"decal-footprint", "decal-footprint-half", "decal-footprint-mirrored", "decal-footprint-vc", "decal-equals-material-restir",
                                 "decal-equals-material-restir-ref", "decal-features-restir"})
        for (const char* signal : {"hdr", "guide-albedo", "guide-material", "guide-normal", "guide-emission", "resolve-normal"})
            expectAccepted(frozenCommand(scenario, 'R', signal, {}), scenario);
    const std::vector<std::vector<std::string>> extras = {{"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"},
                                                          {"--debug-decals-corrupt", "no-overflow"},
                                                          {"--debug-decals-corrupt", "no-overflow", "--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"},
                                                          {"--force-family", "apple9"},
                                                          {"--debug-async-compute"},
                                                          {"--debug-graph-transients"},
                                                          {"--export-reference", "out/ref", "--export-reference-frame", "127"}};
    for (const std::vector<std::string>& extra : extras) {
        expectAccepted(frozenCommand("decal-footprint", 'R', "hdr", extra), "R extras");
        expectAccepted(frozenCommand("decal-footprint-unlit", 'U', "hdr", extra), "U extras");
    }
    expectAccepted(frozenCommand("decal-footprint", 'R', "hdr", {"--atmosphere", "on", "--fog", "on", "--clouds", "on"}), "atmosphere");
    expectAccepted(frozenCommand("decal-footprint-unlit", 'U', "hdr", {"--post", "--upscaler", "temporal"}), "temporal");
    expectAccepted(frozenCommand("decal-features-restir", 'R', "hdr", {"--debug-lobe-guide", "64"}), "lobe guide");
    expectAccepted(activationCommand({}), "activation");
    expectAccepted(activationCommand({"--pipeline-sync", "--no-pipeline-archive"}), "activation control");
    expectAccepted(activationCommand({"--pipeline-sync"}), "activation pipeline-sync");
}

TEST_CASE("F16 38c O6: the toggle option is refused on a decal rig without a toggle target, and decal-toggle is a toggle rig") {
    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs(frozenCommand("decal-footprint", 'R', "hdr", {"--material-toggle-every", "150"}), o, error));
    CHECK(error.find("--material-toggle-every") != std::string::npos);
    CHECK(transparencyToggleAccepted("decal-toggle", !DecalValidation::toggleTarget("decal-toggle").empty()));
    CHECK_FALSE(transparencyToggleAccepted("decal-toggle", false));
}

// ---- O7: source scans --------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

std::string trimmedLine(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    const size_t last = line.find_last_not_of(" \t\r");
    return line.substr(first, last - first + 1);
}

std::vector<std::string> trimmedLines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) lines.push_back(trimmedLine(line));
    return lines;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// The line without its `//` comment (no string literal of the scanned lines holds two slashes).
std::string withoutLineComment(const std::string& line) {
    const size_t at = line.find("//");
    return trimmedLine(at == std::string::npos ? line : line.substr(0, at));
}

// Item 1's block, typed (trimmed lines, the opening line with its comment).
constexpr std::array<std::string_view, 7> kSiteBlock = {"#ifdef PHOSPHOR_DECAL_MODULE // F16 ticket 38c: the decal inputs of SurfaceInput (decal module only)",
                                                        "if (kDecals != 0u) {",
                                                        "surface.pixel = uint2(in.position.xy);",
                                                        "surface.instanceSlot = in.instanceSlot;",
                                                        "surface.geometricNormal = cross(dfdx(in.worldPos), dfdy(in.worldPos));",
                                                        "}",
                                                        "#endif"};

bool blockAt(const std::vector<std::string>& lines, size_t at) {
    if (at + kSiteBlock.size() > lines.size()) return false;
    for (size_t i = 0; i < kSiteBlock.size(); ++i)
        if (std::string_view(lines[at + i]) != kSiteBlock[i]) return false;
    return true;
}

// forward_surface.inc: the block exactly three times, and the three statements (comments stripped) only inside the blocks.
bool siteBlocksOk(const std::string& text) {
    const std::vector<std::string> lines = trimmedLines(text);
    size_t blocks = 0;
    std::string outside;
    for (size_t i = 0; i < lines.size();) {
        if (blockAt(lines, i)) {
            ++blocks;
            i += kSiteBlock.size();
            continue;
        }
        outside.append(withoutLineComment(lines[i]));
        outside.push_back('\n');
        ++i;
    }
    if (blocks != 3u) return false;
    return countOf(outside, "surface.pixel =") == 0 && countOf(outside, "surface.instanceSlot =") == 0 && countOf(outside, "surface.geometricNormal =") == 0;
}

} // namespace

TEST_CASE("F16 38c O7 (a): forward_surface.inc holds the three site blocks and no other site statement") {
    const std::string text = readSource("shaders/forward_surface.inc");
    REQUIRE_FALSE(text.empty());
    CHECK(siteBlocksOk(text));
    // The three statements, comments stripped, occur exactly three times each in the whole file.
    std::string code;
    for (const std::string& line : trimmedLines(text)) code.append(withoutLineComment(line)).push_back('\n');
    CHECK(countOf(code, "surface.pixel =") == 3u);
    CHECK(countOf(code, "surface.instanceSlot =") == 3u);
    CHECK(countOf(code, "surface.geometricNormal =") == 3u);
    // Canary: a fourth statement outside a block is rejected.
    CHECK_FALSE(siteBlocksOk(text + "\n    surface.instanceSlot = in.instanceSlot;\n"));
    // Canary: a block without its #endif is rejected.
    const size_t endif = text.find("}\n#endif\n", text.find("PHOSPHOR_DECAL_MODULE // F16 ticket 38c"));
    REQUIRE(endif != std::string::npos);
    std::string broken = text;
    broken.erase(endif + 2, std::string("#endif\n").size());
    CHECK_FALSE(siteBlocksOk(broken));
}

namespace {

// `text` with the first `from` replaced by `to`; unchanged when absent.
std::string replaceOnce(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    if (at == std::string::npos) return text;
    std::string out = text;
    out.replace(at, from.size(), to);
    return out;
}

// The lines of `text` without their `//` comments, trimmed, joined by single spaces (empty lines dropped).
std::string codeOf(const std::string& text) {
    std::string out;
    for (const std::string& line : trimmedLines(text)) {
        const std::string code = withoutLineComment(line);
        if (code.empty()) continue;
        if (!out.empty()) out.push_back(' ');
        out.append(code);
    }
    return out;
}

// The part of `text` from the first `from` up to (not including) the first `to` after it; empty when either is absent.
std::string between(const std::string& text, const std::string& from, const std::string& to) {
    const size_t a = text.find(from);
    if (a == std::string::npos) return {};
    const size_t b = text.find(to, a);
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

// (b): the body of requestDecalResolve requests the overflow fallback twin once, at slot + 2.
bool resolveRequestsFallback(const std::string& source) {
    const std::string body = codeOf(between(source, "bool VisibilityRenderer::requestDecalResolve(", "VisibilityRenderer::fallbackDesc("));
    return !body.empty() && countOf(body, "fallbackDesc(r.sss)") == 1u && countOf(body, "union_owners::kVisibilityFallbackSlot + union_owners::visibilitySssOffset(r.sss)") == 1u;
}

// (c): the mask read sits in the "Visibility overflow fallback" builder: once, after the pass name and before the next addPass.
bool overflowPassReadsMasks(const std::vector<std::string>& lines) {
    const std::string wanted = "if (decalMasks_.valid()) b.read(decalMasks_, Usage::ShaderRead, StageFragment);";
    size_t name = lines.size();
    for (size_t i = 0; i < lines.size() && name == lines.size(); ++i)
        if (lines[i].find("\"Visibility overflow fallback\"") != std::string::npos) name = i;
    if (name == lines.size()) return false;
    size_t end = lines.size();
    for (size_t i = name + 1; i < lines.size() && end == lines.size(); ++i)
        if (lines[i].find("graph.addPass(") != std::string::npos) end = i;
    size_t hits = 0;
    bool inside = false;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (withoutLineComment(lines[i]) != wanted) continue;
        ++hits;
        inside = i > name && i < end;
    }
    return hits == 1u && inside;
}

// (e): requestDecalSites requests the receivers once, before asking isFinal on them, and never inlines the handle.
bool laneRequestsReceivers(const std::string& source) {
    const std::string body = codeOf(between(source, "bool requestDecalSites(", "} // namespace"));
    const size_t request = body.find("requestDecalReceiver(store)");
    const size_t final = body.find("pipelines.isFinal(receivers)");
    return !body.empty() && countOf(body, "requestDecalReceiver(store)") == 1u && request != std::string::npos && final != std::string::npos && request < final &&
           countOf(body, "isFinal(direct->") == 0u;
}

} // namespace

TEST_CASE("F16 38c O7 (b)-(e): the host wiring of the fallback, the receivers and the lane") {
    const std::string visibility = readSource("src/platform/metal/visibility_renderer.cpp");
    REQUIRE_FALSE(visibility.empty());
    // (b)
    CHECK(resolveRequestsFallback(visibility));
    CHECK_FALSE(resolveRequestsFallback(replaceOnce(replaceOnce(visibility, "fallbackDesc(r.sss)", "fallbackDesc(0u)"),
                                                     "union_owners::kVisibilityFallbackSlot + union_owners::visibilitySssOffset(r.sss)", "r.slot")));
    // (c)
    const std::vector<std::string> lines = trimmedLines(visibility);
    CHECK(overflowPassReadsMasks(lines));
    {
        const std::string wanted = "if (decalMasks_.valid()) b.read(decalMasks_, Usage::ShaderRead, StageFragment);";
        std::vector<std::string> moved;
        bool placed = false;
        for (const std::string& line : lines) {
            if (withoutLineComment(line) == wanted) continue; // taken out of the overflow builder
            moved.push_back(line);
            if (!placed && line.find("\"Material resolve\"") != std::string::npos) {
                moved.push_back(wanted); // canary: the line placed in "Material resolve"
                placed = true;
            }
        }
        REQUIRE(placed);
        CHECK_FALSE(overflowPassReadsMasks(moved));
    }
    // (d)
    const std::string direct = readSource("src/platform/metal/direct_lighting_passes.cpp");
    REQUIRE_FALSE(direct.empty());
    const std::string readLine = "if(decalMasks.valid())b.read(decalMasks,Usage::ShaderRead,StageFragment);";
    std::string passLine;
    for (const std::string& line : trimmedLines(direct))
        if (line.find("\"Indexed overflow material receivers\"") != std::string::npos) passLine = line;
    REQUIRE_FALSE(passLine.empty());
    CHECK(passLine.find(readLine) != std::string::npos);
    CHECK(passLine.find(readLine) == passLine.rfind(readLine));
    CHECK(countOf(direct, "receiverFragment(") == 3u);
    CHECK(replaceOnce(passLine, readLine, "").find(readLine) == std::string::npos); // canary: the base line
    // (e)
    const std::string lane = readSource("src/app/engine_f16_decals.cpp");
    REQUIRE_FALSE(lane.empty());
    CHECK(laneRequestsReceivers(lane));
    const std::string inlined = "guidesFinal = pipelines.isFinal(direct->requestDecalGuides(store)) && pipelines.isFinal(direct->requestDecalReceiver(store));";
    std::string canary = "bool requestDecalSites(";
    canary.append(inlined).append(" } // namespace");
    CHECK_FALSE(laneRequestsReceivers(canary));
}
