// F16 ticket 38c (engine side): decals in the indexed overflow fallback and the DI receivers.  Portable doctests (no GPU): the descriptor
// mapping of the raster pairs, the served fallback, the receiver fragment rule, the skip twin of a decorated pipeline, the two new rigs
// and the toggle, the launcher, and the source scans of the sites and the host wiring.  Every literal is typed from the ticket or the
// brief (.scratch/f16/briefs/38c.md), never produced by the code under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"
#include "renderer/decal_sites.h"
#include "renderer/gpu_types.h"
#include "renderer/overflow_skip.h"
#include "renderer/transparent_candidates.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <optional>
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

// The decorated descriptor, typed by the caller: the shape with the typed stages and the typed constants appended.
pipe::PipelineDesc typedDecorated(pipe::PipelineDesc shape, const char* vertex, const char* fragment, const std::vector<pipe::FunctionConstant>& extra) {
    shape.functions[0] = vertex;
    shape.functions[1] = fragment;
    for (const pipe::FunctionConstant& c : extra) shape.constant(c.index, c.type, c.bits);
    return shape;
}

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
    REQUIRE(names.size() == 29);
    CHECK(names[27] == "decal-footprint-vc");
    CHECK(names[28] == "decal-toggle");
    for (const std::string_view name : {"decal-footprint-vc", "decal-toggle"}) {
        const std::string text(name);
        CAPTURE(text);
        CHECK(DecalValidation::validScenario(text));
        CHECK(isDecalBenchScenario(text));
    }
}
