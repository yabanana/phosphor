// F16.46 (WP UNION) review round 1 (T3): the union-keyed owners' readiness for a target union, driven on the CPU with a fake pipeline
// cache (renderer/union_owner_readiness.h: the bodies the Metal owners run with their PipelineCache).  For each owner: every pipeline it
// requests for the target is awaited (that one not final -> not ready, every other final), the descriptors carry the target's masks, and
// a target with nothing for the owner asks for nothing.  What stays Metal-only (each owner's inputs from its options and state, and its
// descriptor builders) keeps the textual checks at the end and in test_visibility_feature_union.cpp.
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_key.h"
#include "renderer/transparent_list.h"
#include "renderer/union_owner_readiness.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;
using namespace phosphor::union_owners;

namespace {

// The cache methods the bodies (and FeaturePipelines / TransmissionPipelines) use.  One pipeline may be "missing": requested, not final
// (compiling), not failed, no flexible object usable.  Another may be "broken": its compile failed.
struct FakeCache {
    std::vector<pipe::PipelineDesc> descs;
    pipe::PipelineHandle missing = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle broken  = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle request(const pipe::PipelineDesc& d, bool /*loading*/ = false) {
        descs.push_back(d);
        return static_cast<pipe::PipelineHandle>(descs.size() - 1);
    }
    [[nodiscard]] virtual bool isFinal(pipe::PipelineHandle h) const { return h < descs.size() && h != missing && h != broken; }
    [[nodiscard]] bool failed(pipe::PipelineHandle h) const { return h < descs.size() && h == broken; }
    [[nodiscard]] bool gateReady(pipe::PipelineHandle h) const { return isFinal(h) || failed(h); }
    [[nodiscard]] bool available(pipe::PipelineHandle h) const { return isFinal(h); }
    [[nodiscard]] bool featureLastFinal() const { return true; }
    void noteFallbackUse(const char* = nullptr) {}
    [[nodiscard]] bool requested(const pipe::PipelineDesc& d) const {
        const pipe::PipelineKey key = pipe::pipelineKey(d);
        for (const pipe::PipelineDesc& r : descs)
            if (pipe::pipelineKey(r) == key) return true;
        return false;
    }
};

// lighting::kernel's composition (platform/metal/lighting_dispatch.h), the fake builders of the owners' descriptors.
pipe::PipelineDesc kernelDesc(const char* name, bool rt = false) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = name;
    d.functions = {name, "", ""};
    if (rt) d.linkedFunctions = {"rt_alpha_generic"};
    return d;
}
pipe::PipelineDesc rasterDesc(const char* vs, const char* fs) {
    pipe::PipelineDesc d = pipe::forward::genericDesc(rg::Format::BGRA8Srgb);
    d.label     = fs;
    d.functions = {vs, fs, ""};
    return d;
}

// Runs `run(cache)` with every pipeline final (ready, n requests), then per request with that one missing (not ready, the same
// requests) and with that one broken (ready: nothing better will come).  Returns n.
template <typename Run>
size_t everyRequestAwaited(Run&& run) {
    FakeCache all;
    CHECK(run(all));
    const size_t n = all.descs.size();
    for (size_t k = 0; k < n; ++k) {
        FakeCache one;
        one.missing = static_cast<pipe::PipelineHandle>(k);
        CAPTURE(k);
        CAPTURE(all.descs[k].label);
        CHECK_FALSE(run(one));
        CHECK(one.descs.size() == n);
        FakeCache other;
        other.broken = one.missing;
        CHECK(run(other));
    }
    return n;
}

// Review round 2 (D2): every pipeline a body awaits is one --debug-pipeline-delay-scope union delays (renderer/transparent_list.h
// unionKeyedFormDesc), so the owner-delay rigs exercise every wait of the owners' term.
bool everySelected(const FakeCache& c) {
    bool all = true;
    for (const pipe::PipelineDesc& d : c.descs)
        if (!unionKeyedFormDesc(d)) {
            MESSAGE("not selected by the union delay scope: " << d.label);
            all = false;
        }
    return all;
}

FakeCache readyRun(const auto& run) {
    FakeCache c;
    CHECK(run(c));
    return c;
}

constexpr u32 SHEEN = MATERIAL_FEATURE_SHEEN, COAT = MATERIAL_FEATURE_CLEARCOAT, TRANS = MATERIAL_FEATURE_TRANSMISSION;
constexpr u32 SSS = MATERIAL_FEATURE_SUBSURFACE, TT = FEATURE_UNION_TEXTURE_TRANSFORM, VC = FEATURE_UNION_VERTEX_COLOR;

std::string sourceOf(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    std::stringstream text;
    text << in.rdbuf();
    std::string out;
    for (char c : text.str())
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') out += c;
    return out;
}
size_t occurrences(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

} // namespace

TEST_CASE("F16.46 (WP UNION) review 1 T3: SceneRenderer awaits the forward pipeline of the target union") {
    for (const bool genericOnly : {true, false}) {
        CAPTURE(genericOnly);
        for (const u32 target : {SHEEN, SHEEN | TT, COAT | TRANS | VC}) {
            CAPTURE(target);
            const auto run = [&](FakeCache& c) {
                FeaturePipelines f;
                return forwardReady(c, f, true, genericOnly, 0u, 0u, target);
            };
            CHECK(everyRequestAwaited(run) == 1u);
            CHECK(everySelected(readyRun(run))); // review round 2 (D2)
            const pipe::PipelineDesc base = genericOnly ? pipe::forward::genericDesc(rg::Format::BGRA8Srgb)
                                                        : pipe::forward::pipelineDesc(pipe::forward::variantAt(0u), rg::Format::BGRA8Srgb, 0u);
            CHECK(readyRun(run).requested(pipe::forward::servedDesc(base, target)));     // the target's specialisation
            CHECK_FALSE(readyRun(run).requested(pipe::forward::servedDesc(base, MATERIAL_FEATURES_ALL | (target & TT)))); // not the reference
        }
    }
    FakeCache c;
    FeaturePipelines f;
    CHECK(forwardReady(c, f, true, true, 0u, 0u, 0u)); // union 0: the base, loaded with the scene
    CHECK(c.descs.empty());
    // R5: on the visibility path the forward pipeline is never encoded: nothing asked, nothing waited for.
    for (const u32 target : {SHEEN, SHEEN | TT, COAT | TRANS | VC}) CHECK(forwardReady(c, f, false, true, 0u, 0u, target));
    CHECK(c.descs.empty());
}

TEST_CASE("F16.46 (WP UNION) review 1 R5: requestServed makes serve()'s requests without serving or counting a fallback use") {
    // A cache that counts the fallback uses serve() notes; `final` decides which handles are final.
    struct CountingCache : FakeCache {
        u32 uses = 0;
        std::vector<bool> finals;
        [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return h < finals.size() && finals[h]; }
        void noteFallbackUse(const char* = nullptr) { ++uses; }
        pipe::PipelineHandle request(const pipe::PipelineDesc& d, bool loading = false) {
            finals.push_back(finalNext);
            return FakeCache::request(d, loading);
        }
        bool finalNext = false;
    };
    const auto desc = [] { return pipe::forward::genericDesc(rg::Format::BGRA8Srgb); };
    for (const bool specFinal : {false, true}) {
        for (const u32 mask : {SHEEN, SHEEN | TT, MATERIAL_FEATURES_ALL, TT, SHEEN | COAT | VC}) {
            CAPTURE(specFinal);
            CAPTURE(mask);
            CountingCache served, requested;
            served.finalNext = requested.finalNext = specFinal;
            FeaturePipelines a, b;
            (void)a.serve(served, 1000u, 7u, mask, desc);
            b.requestServed(requested, 1000u, mask, desc);
            REQUIRE(served.descs.size() == requested.descs.size()); // the same requests, in the same order
            for (size_t k = 0; k < served.descs.size(); ++k) CHECK(pipe::pipelineKey(served.descs[k]) == pipe::pipelineKey(requested.descs[k]));
            CHECK(served.uses == (specFinal ? 0u : 1u)); // serve() binds the base and counts it while nothing is final
            CHECK(requested.uses == 0u);
        }
    }
    CountingCache none;
    FeaturePipelines f;
    f.requestServed(none, 1000u, 0u, desc);
    CHECK(none.descs.empty());
}

TEST_CASE("rf.34.harvest_requests_what_serve_requests") {
    const auto desc = [] { return pipe::forward::genericDesc(rg::Format::BGRA8Srgb); };
    for (const u32 lobes : {SHEEN, COAT | TRANS, static_cast<u32>(MATERIAL_FEATURES_ALL)}) {
        for (const u32 markers : {0u, TT, VC, TT | VC}) {
            CAPTURE(lobes);
            CAPTURE(markers);
            FakeCache served, harvested;
            served.missing = 0u; // the specialisation still compiles: serve() asks for the reference too
            FeaturePipelines a, b;
            (void)a.serve(served, 1000u, 7u, lobes | markers, desc);
            b.requestBoth(harvested, 1000u, lobes | markers, desc);
            REQUIRE(served.descs.size() == harvested.descs.size());
            for (size_t k = 0; k < served.descs.size(); ++k) CHECK(pipe::pipelineKey(served.descs[k]) == pipe::pipelineKey(harvested.descs[k]));
        }
    }
}

TEST_CASE("rf.61.serve_and_readiness_agree") {
    // The pipelines of one function are still compiling: its specialisation and its all-lobes reference.
    struct CompilingCache : FakeCache {
        std::string compiling;
        [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return h < descs.size() && descs[h].functions[0] != compiling; }
    };
    constexpr pipe::PipelineHandle base = 1000000u;
    constexpr u32 target = SHEEN;
    const auto agree = [&](const UnionKernel& k, const auto& ready) {
        CAPTURE(k.name);
        for (const bool compiling : {false, true}) {
            CompilingCache c;
            if (compiling) c.compiling = k.name;
            FeaturePipelines f;
            const bool declared = ready(c, f);
            const bool baseServed = f.serve(c, k.slot, base, target, [&] { return kernelDesc(k.name, k.rt); }) == base;
            CHECK(declared == !compiling);
            CHECK(baseServed == compiling);
        }
    };
    const auto kernel = [](const char* n, bool rt) { return kernelDesc(n, rt); };
    for (const UnionKernel& k : kDenoiseLobes)
        agree(k, [](CompilingCache& c, FeaturePipelines& f) { return denoiseLobeReady(c, f, target, [](const char* n) { return kernelDesc(n); }); });
    for (const bool probes : {false, true})
        for (const bool rt : {false, true}) {
            const ReflectionUnionInputs in{probes, true, rt, false};
            const auto ready = [&](CompilingCache& c, FeaturePipelines& f) {
                return reflectionReady(c, f, in, target, kernel, [](u32) { return true; });
            };
            agree(reflectionTransportLobe(probes, rt), ready);
            agree(kReflectionCompositeLobe, ready);
        }
    for (const bool restir : {false, true})
        for (const bool rt : {false, true}) {
            DirectLightingUnionInputs in;
            in.restir = restir;
            in.rt = rt;
            const auto ready = [&](CompilingCache& c, FeaturePipelines& f) {
                return directLightingReady(
                    c, f, in, target, kernel,
                    [&](u32 mask) { return f.request(c, 201u, mask, [] { return rasterDesc("forward_surface_vs", "forward_di_receiver_guide_fs"); }); });
            };
            agree(kLightingGuides, ready);
            if (restir) {
                for (const UnionKernel& k : kRestirResamplingLobes) agree(k, ready);
                agree(restirShadeLobe(rt), ready);
            } else
                agree(clusterShadeLobe(rt), ready);
        }
}

TEST_CASE("rf.61.visibility_masks") {
    const u32 markers = TT | VC;
    // Forcing every lobe changes a union that has lobes, not one of markers alone.
    CHECK(visibilityMasks({.forceAllLobes = true}, markers).lobes == 0u);
    CHECK(visibilityMasks({.forceAllLobes = true}, SHEEN | TT).shade == (MATERIAL_FEATURES_ALL | TT));
    const VisibilityMasks binned = visibilityMasks({.decalsApplied = true, .binning = true}, SHEEN | markers);
    CHECK(binned.lobes == SHEEN);
    CHECK(binned.shade == (SHEEN | markers));
    CHECK(binned.decalShade == (binned.shade | FEATURE_UNION_DECALS));
    CHECK(binned.classShade == binned.decalShade);
    CHECK(binned.fallbackShade == binned.decalShade);
    // The legacy classes take DECALS only when they resolve the frame; the two controls drop the marker from their site.
    CHECK(visibilityMasks({.decalsApplied = true}, SHEEN).classShade == SHEEN);
    CHECK(visibilityMasks({.decalsApplied = true, .binning = true, .decalClassNoMarker = true}, SHEEN).classShade == SHEEN);
    CHECK(visibilityMasks({.decalsApplied = true, .decalOverflowNoMarker = true}, SHEEN).fallbackShade == SHEEN);
}

TEST_CASE("F16.46 (WP UNION) review 1 T3: MeshRenderer awaits the visibility alpha variant of the target's markers") {
    struct Case { u32 target; const char* fs; bool vc; };
    for (const Case k : {Case{TT, "visibility_alpha_tt_fs", false}, Case{VC, "visibility_alpha_fs", true}, Case{VC | TT | SHEEN, "visibility_alpha_tt_fs", true}}) {
        CAPTURE(k.target);
        u32 logged = 0;
        const auto run = [&](FakeCache& c) {
            std::array<pipe::PipelineHandle, 2> vcHandles{pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE};
            pipe::PipelineHandle ttHandle = pipe::INVALID_PIPELINE;
            return meshAlphaReady(c, true, k.target, vcHandles, ttHandle,
                                  [](bool tt) { return rasterDesc("visibility_mesh", tt ? "visibility_alpha_tt_fs" : "visibility_alpha_fs"); },
                                  [&](bool, bool) { ++logged; });
        };
        CHECK(everyRequestAwaited(run) == 1u);
        CHECK(logged == 3u); // one request per run: the pipeline final, compiling, broken
        CHECK(everySelected(readyRun(run))); // review round 2 (D2)
        const pipe::PipelineDesc raster = rasterDesc("visibility_mesh", k.fs);
        CHECK(readyRun(run).requested(k.vc ? pipe::forward::withVertexColor(raster) : raster));
    }
    // The handle is kept: a second check asks the same pipeline (still compiling: still not ready), no new request.
    FakeCache c;
    c.missing = 0u;
    std::array<pipe::PipelineHandle, 2> vcHandles{pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE};
    pipe::PipelineHandle ttHandle = pipe::INVALID_PIPELINE;
    const auto desc = [](bool) { return rasterDesc("visibility_mesh", "visibility_alpha_tt_fs"); };
    CHECK_FALSE(meshAlphaReady(c, true, TT, vcHandles, ttHandle, desc, [](bool, bool) {}));
    CHECK_FALSE(meshAlphaReady(c, true, TT, vcHandles, ttHandle, desc, [](bool, bool) {}));
    CHECK(c.descs.size() == 1u);
    c.missing = pipe::INVALID_PIPELINE; // compiled
    CHECK(meshAlphaReady(c, true, TT, vcHandles, ttHandle, desc, [](bool, bool) {}));
    // Lobes alone, or no visibility path: the plain alpha pipeline (loaded with the scene), nothing asked.
    FakeCache none;
    CHECK(meshAlphaReady(none, true, SHEEN | COAT, vcHandles, ttHandle, desc, [](bool, bool) {}));
    CHECK(meshAlphaReady(none, false, VC | TT, vcHandles, ttHandle, desc, [](bool, bool) {}));
    CHECK(none.descs.empty());
}

TEST_CASE("F16.46 (WP UNION) review 1 T3: ReflectionPasses and DenoisePasses await their lobe kernels at the target's lobes") {
    struct Case { ReflectionUnionInputs in; const char* transport; bool rt; size_t requests; };
    const std::array<Case, 5> cases{{
        {{true, true, false, false}, "reflection_probe_only_lobe", false, 2u},
        {{false, true, true, false}, "reflection_rt_lobe", true, 2u},
        {{false, true, false, false}, "reflection_ssr_lobe", false, 2u},
        {{false, false, false, false}, nullptr, false, 1u},          // Off: the composite alone
        {{false, true, false, true}, "reflection_ssr_lobe", false, 7u}, // the custom denoiser's 5 lobe kernels
    }};
    for (const u32 target : {SHEEN, COAT | TRANS | TT}) {
        CAPTURE(target);
        for (const Case& k : cases) {
            CAPTURE(k.requests);
            const auto run = [&](FakeCache& c) {
                FeaturePipelines f;
                return reflectionReady(c, f, k.in, target, [](const char* n, bool rt) { return kernelDesc(n, rt); }, [&](u32 mask) {
                    return denoiseLobeReady(c, f, mask, [](const char* n) { return kernelDesc(n); });
                });
            };
            CHECK(everyRequestAwaited(run) == k.requests);
            const FakeCache c = readyRun(run);
            CHECK(everySelected(c)); // review round 2 (D2)
            const u32 lobes = target & MATERIAL_FEATURES_ALL; // the markers do not reach the lobe kernels
            CHECK(c.requested(pipe::forward::servedDesc(kernelDesc("reflection_composite_lobe"), lobes)));
            if (k.transport) CHECK(c.requested(pipe::forward::servedDesc(kernelDesc(k.transport, k.rt), lobes)));
            if (k.in.custom) CHECK(c.requested(pipe::forward::servedDesc(kernelDesc("denoise_atrous_tile2_lobe"), lobes)));
        }
    }
    // No lobe the guide resolves (markers only): nothing asked.
    FakeCache c;
    FeaturePipelines f;
    CHECK(reflectionReady(c, f, ReflectionUnionInputs{false, true, true, true}, TT | VC, [](const char* n, bool rt) { return kernelDesc(n, rt); },
                          [](u32) { return false; }));
    CHECK(c.descs.empty());
    CHECK(denoiseLobeReady(c, f, 0u, [](const char* n) { return kernelDesc(n); }));
    CHECK(c.descs.empty());
}

TEST_CASE("F16.46 (WP UNION) review 1 T3: DirectLightingPasses awaits the guides, the receiver and the DI lobe kernels of the target") {
    struct Case { DirectLightingUnionInputs in; size_t requests; };
    const std::array<Case, 4> cases{{
        {{false, false, false, true, false}, 6u},  // guides + receiver at the target, 3 ReSTIR passes + shade
        {{true, false, false, true, true}, 8u},    // no guide now: both forms (the target's lobes and the markers alone)
        {{false, false, false, false, true}, 3u},  // clustered: guides + receiver + the cluster shade
        {{false, true, false, false, false}, 3u},  // decals applied: guides and receiver carry the marker
    }};
    for (const Case& k : cases) {
        CAPTURE(k.requests);
        const u32 target = SHEEN | TT;
        const auto run = [&](FakeCache& c) {
            FeaturePipelines f;
            return directLightingReady(
                c, f, k.in, target, [](const char* n, bool rt) { return kernelDesc(n, rt); },
                [&](u32 mask) { return f.request(c, 201, mask, [] { return rasterDesc("forward_surface_vs", "forward_di_receiver_fs"); }); });
        };
        CHECK(everyRequestAwaited(run) == k.requests);
        const FakeCache c = readyRun(run);
        CHECK(everySelected(c)); // review round 2 (D2)
        const u32 decals = k.in.decalsApplied ? FEATURE_UNION_DECALS : 0u;
        CHECK(c.requested(pipe::forward::servedDesc(kernelDesc("material_lighting_guides"), target | decals)));
        CHECK(c.requested(pipe::forward::servedDesc(rasterDesc("forward_surface_vs", "forward_di_receiver_fs"), target | decals)));
        if (k.in.guideAbsent) CHECK(c.requested(pipe::forward::servedDesc(kernelDesc("material_lighting_guides"), TT)));
        const char* shade = k.in.restir ? (k.in.rt ? "restir_di_shade_rt_lobe" : "restir_di_shade_lobe")
                                        : (k.in.rt ? "light_cluster_shade_rt_lobe" : "light_cluster_shade_lobe");
        CHECK(c.requested(pipe::forward::servedDesc(kernelDesc(shade, k.in.rt), SHEEN))); // the DI kernels: the lobes only
    }
    FakeCache c;
    FeaturePipelines f;
    CHECK(directLightingReady(c, f, DirectLightingUnionInputs{false, false, false, true, false}, 0u, [](const char* n, bool rt) { return kernelDesc(n, rt); },
                              [&](u32) { return pipe::INVALID_PIPELINE; }));
    CHECK(c.descs.empty());
}

TEST_CASE("rf.61.visibility_readiness_asks_the_decal_masks") {
    VisibilityUnionInputs in;
    in.binning = in.decalsApplied = true;
    // Markers alone: no feature bin, so the legacy classes are served.
    const FakeCache c = readyRun([&](FakeCache& cache) {
        FeaturePipelines f;
        pipe::PipelineHandle walkGlass = pipe::INVALID_PIPELINE;
        return visibilityReady(cache, f, in, TT, walkGlass, [](const char* n) { return kernelDesc(n); },
                               [](u32) { return rasterDesc("forward_surface_vs", "forward_surface_fs"); },
                               [] { return kernelDesc("subsurface_walk_glass", true); });
    });
    CHECK(c.descs.size() == 6u); // 4 classes + generic dispatch + overflow fallback
    for (const pipe::PipelineDesc& d : c.descs) {
        CAPTURE(d.label);
        CHECK(std::any_of(d.constants.begin(), d.constants.end(), [](const pipe::FunctionConstant& k) { return k.index == 29; }));
    }
}

TEST_CASE("F16.46 (WP UNION) review 1 T3: VisibilityRenderer awaits every resolve form of the target union") {
    const auto compute = [](const char* n) { return kernelDesc(n); };
    const auto fallback = [](u32 sss) {
        pipe::PipelineDesc d = rasterDesc("forward_surface_vs", "forward_surface_fs");
        if (sss != 0u) d.constant(23, pipe::ConstantType::UInt, sss);
        return d;
    };
    struct Case { u32 target; bool binning, sss, walk, tile, lighting; size_t requests; };
    const std::array<Case, 6> cases{{
        {SHEEN, false, false, false, false, true, 6u},          // 4 classes + generic dispatch + overflow fallback
        {SHEEN | TT, true, false, false, false, false, 2u},     // feature bins: no classes
        {SSS, false, true, false, false, true, 12u},            // subsurface: the surface and volumetric forms
        {SSS | TRANS, false, true, true, false, true, 19u},     // the walk form and the glass walk (transmitted casters)
        {SHEEN, false, false, false, true, true, 7u},           // the tile path
        {SSS, true, true, true, false, true, 6u},               // walk without transmitted casters: no glass walk
    }};
    for (const Case& k : cases) {
        CAPTURE(k.target);
        CAPTURE(k.requests);
        VisibilityUnionInputs in;
        in.binning = k.binning;
        in.subsurfaceAllowed = k.sss;
        in.walkWanted = in.walkRt = in.walkLite = k.walk;
        in.tile = k.tile;
        in.lighting = k.lighting;
        in.sssConstant = 23;
        const auto run = [&](FakeCache& c) {
            FeaturePipelines f;
            pipe::PipelineHandle walkGlass = pipe::INVALID_PIPELINE;
            return visibilityReady(c, f, in, k.target, walkGlass, compute, fallback, [] { return kernelDesc("subsurface_walk_glass", true); });
        };
        CHECK(everyRequestAwaited(run) == k.requests);
        const FakeCache c = readyRun(run);
        CHECK(everySelected(c)); // review round 2 (D2): the glass walk by its function
        CHECK(c.requested(pipe::forward::servedDesc(fallback(0u), k.target)));
        const char* kernel = k.lighting ? "visibility_lit_resolve" : "visibility_resolve";
        CHECK(c.requested(pipe::forward::servedDesc(kernelDesc(kernel), k.target)));
        if (!k.binning) {
            pipe::PipelineDesc cls = kernelDesc(kernel);
            cls.constant(21, pipe::ConstantType::UInt, 3u);
            CHECK(c.requested(pipe::forward::servedDesc(cls, k.target)));
        }
    }
    FakeCache c;
    FeaturePipelines f;
    pipe::PipelineHandle walkGlass = pipe::INVALID_PIPELINE;
    CHECK(visibilityReady(c, f, VisibilityUnionInputs{}, 0u, walkGlass, compute, fallback, [] { return kernelDesc("subsurface_walk_glass", true); }));
    CHECK(c.descs.empty());
}

TEST_CASE("F16.46 (WP UNION) review 1 T3: ShadowPasses awaits the receiver variant, the transmittance kernel and the full sun kernel") {
    // ShadowPasses::receiverDesc's fragment functions (shadow_passes.cpp): the texture-transform form is chosen by function.
    const auto receiver = [](bool tt) { return rasterDesc("forward_surface_vs", tt ? "forward_shadow_receiver_tt_fs" : "forward_shadow_receiver_fs"); };
    struct Case { u32 target; bool sun; u32 blended; size_t requests; };
    const std::array<Case, 5> cases{{
        {TT, false, 0u, 1u},
        {TT | VC, false, 0u, 1u},
        {TRANS, false, 0u, 1u},          // the coloured transmittance kernel
        {TRANS | VC, true, 0u, 3u},      // + the full sun kernel of transmitted casters
        {SHEEN, true, 2u, 1u},           // blended casters requested: the full sun kernel
    }};
    for (const Case& k : cases) {
        CAPTURE(k.target);
        ShadowUnionInputs in;
        in.sunConsumer = k.sun;
        in.effective = true;
        in.blendedInstances = k.blended;
        const auto run = [&](FakeCache& c) {
            TransmissionPipelines t;
            std::array<pipe::PipelineHandle, 4> variants{pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE};
            pipe::PipelineHandle sun = pipe::INVALID_PIPELINE;
            return shadowReady(c, t, in, k.target, variants, sun, receiver, [](const char* n, bool rt) { return kernelDesc(n, rt); });
        };
        CHECK(everyRequestAwaited(run) == k.requests);
        const FakeCache c = readyRun(run);
        CHECK(everySelected(c)); // review round 2 (D2): the receiver variant and the transmission kernels by their functions
        const bool tt = (k.target & TT) != 0u, vc = (k.target & VC) != 0u;
        if (tt || vc) CHECK(c.requested(vc ? pipe::forward::withVertexColor(receiver(tt)) : receiver(tt)));
        CHECK(c.requested(kernelDesc("shadow_temporal")) == ((k.target & TRANS) != 0u));
        CHECK(c.requested(kernelDesc("shadow_sun_rt", true)) == (k.sun && ((k.target & TRANS) != 0u || k.blended != 0u)));
    }
    FakeCache c;
    TransmissionPipelines t;
    std::array<pipe::PipelineHandle, 4> variants{pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE};
    pipe::PipelineHandle sun = pipe::INVALID_PIPELINE;
    CHECK(shadowReady(c, t, ShadowUnionInputs{true, true, 0u, 0u}, SHEEN | COAT, variants, sun, receiver,
                      [](const char* n, bool rt) { return kernelDesc(n, rt); }));
    CHECK(c.descs.empty());
}

TEST_CASE("F16.46 (WP UNION) review 1 T3: each owner runs the portable body (its inputs and descriptor builders stay Metal-only)") {
    struct Site { const char* file; const char* call; };
    for (const Site s : {Site{"src/platform/metal/scene_renderer.cpp",
                              "returnunion_owners::forwardReady(pipelines_,featurePipelines_,forwardEncoded_,genericOnly_,variantIndex_,salt_,target);"},
                         Site{"src/platform/metal/mesh_renderer.cpp", "returnunion_owners::meshAlphaReady(pipelines_,options_.visibility,target,"},
                         Site{"src/platform/metal/visibility_renderer.cpp", "returnunion_owners::visibilityReady(pipelines_,features_,in,target,sssWalkGlass_,"},
                         Site{"src/platform/metal/direct_lighting_passes.cpp", "returnunion_owners::directLightingReady(i.p,i.features,in,target,"},
                         Site{"src/platform/metal/reflection_passes.cpp", "returnunion_owners::reflectionReady(i.p,i.features,in,target,"},
                         Site{"src/platform/metal/denoise_passes.cpp", "returnunion_owners::denoiseLobeReady(i.pipelines,i.features,featureMask,"},
                         Site{"src/platform/metal/shadow_passes.cpp",
                              "returnunion_owners::shadowReady(i.pipelines,i.transmitPipes,in,target,i.receiverVariants,i.sunGlass,"}}) {
        CAPTURE(s.file);
        const std::string text = sourceOf(s.file);
        REQUIRE_FALSE(text.empty());
        CHECK(occurrences(text, s.call) == 1u);
    }
    // The inputs the bodies cannot see: the tests above set them; these lines derive them from the owners' state.
    const std::string vis = sourceOf("src/platform/metal/visibility_renderer.cpp");
    for (const char* line : {"in.walkRt=walkRt_!=nullptr;", "in.walkLite=sssWalkLite_!=pipe::INVALID_PIPELINE;", "in.tile=tile_!=pipe::INVALID_PIPELINE;",
                             "in.heldBlendInstances=transparencyEffective_?store.heldBlendInstanceCount():0u;", "in.sssConstant=kSssConstant;"}) {
        CAPTURE(line);
        CHECK(occurrences(vis, line) == 1u);
    }
    const std::string di = sourceOf("src/platform/metal/direct_lighting_passes.cpp");
    CHECK(occurrences(di, "in.guideAbsent=i.guideUnion(s)==0u;") == 1u);
    CHECK(occurrences(di, "in.restir=i.options.directLighting==DirectLightingMode::ReSTIR;") == 1u);
    const std::string refl = sourceOf("src/platform/metal/reflection_passes.cpp");
    CHECK(occurrences(refl, "in.probes=i.options.reflections==ReflectionMode::Probes;in.transport=i.options.reflections!=ReflectionMode::Off;") == 1u);
    CHECK(occurrences(refl, "[&](u32mask){returni.denoise.lobeReady(mask);}") == 1u);
    // R5: the visibility path does not encode the forward pipeline: prepareFrame requests without serving, the engine says which path.
    const std::string scene = sourceOf("src/platform/metal/scene_renderer.cpp");
    CHECK(occurrences(scene, "if(forwardEncoded_){constpipe::PipelineHandleserved=featurePipelines_.serve(") == 1u);
    CHECK(occurrences(scene, "featurePipelines_.requestServed(pipelines_,genericOnly_?1000u:variantIndex_,pipelineUnion_,forwardDesc);") == 1u);
    CHECK(occurrences(sourceOf("src/app/engine.cpp"), "renderer_=std::make_unique<SceneRenderer>(*context_,*pipelines_,options_);") == 1u);
    CHECK(occurrences(scene, "forwardEncoded_(!options.visibility)") == 1u);
    const std::string mesh = sourceOf("src/platform/metal/mesh_renderer.cpp"); // the mesh path's ICB fallback: never on the visibility path
    CHECK(occurrences(mesh, "if(phase==MESHLET_PHASE_A&&!options_.visibility){constu32fallback=scene_.encodeFallbackClass(enc,c);") == 1u);
    CHECK(occurrences(sourceOf("src/app/engine.cpp"), "if(!scenario_&&!mesh_)frameGraph_.addPass(\"Forward\",PassType::Raster,") == 1u);
    const std::string shd = sourceOf("src/platform/metal/shadow_passes.cpp");
    CHECK(occurrences(shd, "in.sunConsumer=i.sunConsumer!=nullptr;in.effective=i.options.visibility&&i.options.transparency;") == 1u);
}

TEST_CASE("F16.46 (WP UNION) review 2 D2: the transmission-dependent kernels report their waits (the UNION-GATE line's evidence)") {
    // ShadowPasses: shadow_temporal (a transmissive target) and shadow_sun_rt (transmitted casters), each reported only while not ready.
    const auto receiver = [](bool tt) { return rasterDesc("forward_surface_vs", tt ? "forward_shadow_receiver_tt_fs" : "forward_shadow_receiver_fs"); };
    const auto kernel = [](const char* n, bool rt) { return kernelDesc(n, rt); };
    ShadowUnionInputs in;
    in.sunConsumer = true;
    in.effective = true;
    const auto shadowMask = [&](const char* missing, u32 target) {
        FakeCache all;
        TransmissionPipelines t0;
        std::array<pipe::PipelineHandle, 4> v0{pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE};
        pipe::PipelineHandle sun0 = pipe::INVALID_PIPELINE;
        u32 none = 0;
        CHECK(shadowReady(all, t0, in, target, v0, sun0, receiver, kernel, &none));
        CHECK(none == 0u);
        FakeCache one;
        for (size_t k = 0; k < all.descs.size(); ++k)
            if (missing != nullptr && all.descs[k].functions[0] == missing) one.missing = static_cast<pipe::PipelineHandle>(k);
        TransmissionPipelines t;
        std::array<pipe::PipelineHandle, 4> v{pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE, pipe::INVALID_PIPELINE};
        pipe::PipelineHandle sun = pipe::INVALID_PIPELINE;
        u32 mask = 0;
        const bool ready = shadowReady(one, t, in, target, v, sun, receiver, kernel, &mask);
        CHECK(ready == (one.missing == pipe::INVALID_PIPELINE));
        return mask;
    };
    CHECK(shadowMask("shadow_temporal", TRANS) == WAIT_SHADOW_TEMPORAL);
    CHECK(shadowMask("shadow_sun_rt", TRANS) == WAIT_SHADOW_SUN_RT);
    CHECK(shadowMask("forward_surface_vs", TRANS | TT) == 0u); // the receiver variant waits, not a transmission kernel
    CHECK(shadowMask(nullptr, TRANS | VC) == 0u);
    // VisibilityRenderer: the glass walk of a walk frame with transmitted casters.
    const auto compute = [](const char* n) { return kernelDesc(n); };
    const auto fallback = [](u32 sss) {
        pipe::PipelineDesc d = rasterDesc("forward_surface_vs", "forward_surface_fs");
        if (sss != 0u) d.constant(23, pipe::ConstantType::UInt, sss);
        return d;
    };
    VisibilityUnionInputs vin;
    vin.subsurfaceAllowed = true;
    vin.walkWanted = vin.walkRt = vin.walkLite = true;
    vin.lighting = true;
    vin.sssConstant = 23;
    for (const bool walkMissing : {false, true}) {
        CAPTURE(walkMissing);
        FakeCache c;
        c.missing = walkMissing ? 18u : pipe::INVALID_PIPELINE; // the last of the 19 requests of SSS | TRANS (the glass walk, asked last)
        FeaturePipelines f;
        pipe::PipelineHandle walkGlass = pipe::INVALID_PIPELINE;
        u32 mask = 0;
        CHECK(visibilityReady(c, f, vin, SSS | TRANS, walkGlass, compute, fallback, [] { return kernelDesc("subsurface_walk_glass", true); }, &mask) == !walkMissing);
        REQUIRE(c.descs.size() == 19u);
        CHECK(c.descs[18].functions[0] == "subsurface_walk_glass");
        CHECK(mask == (walkMissing ? WAIT_WALK_GLASS : 0u));
    }
    // The engine: the owners collect the mask, the per-sync line reports it, the exit line counts the syncs and their union.
    const std::string oit = sourceOf("src/app/engine_f16_oit.cpp");
    const std::string engine = sourceOf("src/app/engine.cpp");
    CHECK(occurrences(oit, "visibility_->unionPipelinesReady(*store_,target,transmissionWaiting)") == 1u);
    CHECK(occurrences(oit, "shadows_->unionPipelinesReady(*store_,target,transmissionWaiting)") == 1u);
    CHECK(occurrences(oit, "f16UnionOwnersReady(target,&transmission)") == 1u);
    CHECK(occurrences(oit, "owners%s|transmission-waiting0x%x\",") == 1u);
    CHECK(occurrences(engine, "UNION-GATEtransmission-waits%llu|kernels0x%x") == 1u);
}

TEST_CASE("F16.46 (WP UNION) review 2 D1: a caller's exact lobes guard the all-lobes reference, not only the last final pipeline") {
    // The specular denoiser sizes its history from TRANSMISSION (exactLobes): the all-lobes reference (TRANSMISSION compiled in) never
    // serves a mask without it, final or flexible -- while the specialisation compiles the caller gets its base (counted as a fallback use).
    struct CountingCache : FakeCache {
        u32 uses = 0;
        void noteFallbackUse(const char* = nullptr) { ++uses; }
    };
    const auto desc = [] { return kernelDesc("denoise_temporal_lobe"); };
    constexpr pipe::PipelineHandle base = 77u;
    for (const u32 mask : {COAT, COAT | TRANS, SHEEN | TT}) {
        CAPTURE(mask);
        for (const u32 exact : {0u, TRANS}) {
            CAPTURE(exact);
            CountingCache c;
            c.missing = 0u; // the specialisation, the first request: compiling; the all-lobes reference final
            FeaturePipelines f;
            f.setExactLobes(exact);
            const pipe::PipelineHandle served = f.serve(c, 214u, base, mask, desc);
            REQUIRE(c.descs.size() == 2u); // both requested, as before
            const bool allServes = (exact & MATERIAL_FEATURES_ALL) == (mask & exact);
            CHECK(served == (allServes ? 1u : base));
            CHECK(c.uses == (allServes ? 0u : 1u));
        }
    }
}

TEST_CASE("feature pipelines: while a specialisation compiles, the final reference serves before a flexible object, and the base serves last") {
    // Bit h of a mask: handle h is final / has a flexible object.
    struct PartialCache : FakeCache {
        u32 finals = 0, flexibles = 0;
        [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return h < descs.size() && (finals >> h & 1u) != 0; }
        [[nodiscard]] bool available(pipe::PipelineHandle h) const { return isFinal(h) || (h < descs.size() && (flexibles >> h & 1u) != 0); }
    };
    const auto desc = [] { return kernelDesc("forward"); };
    constexpr pipe::PipelineHandle spec = 0u, all = 1u, base = 77u;
    struct Row {
        u32 finals, flexibles;
        pipe::PipelineHandle served;
    };
    for (const Row& r : {Row{0b00, 0b00, base}, Row{0b00, 0b10, all}, Row{0b00, 0b11, spec}, Row{0b10, 0b01, all}, Row{0b11, 0b00, spec}}) {
        CAPTURE(r.finals);
        CAPTURE(r.flexibles);
        PartialCache c;
        c.finals    = r.finals;
        c.flexibles = r.flexibles;
        FeaturePipelines f;
        CHECK(f.serve(c, 0u, base, COAT, desc) == r.served);
        // A caller that needs the exact transmission lobe never binds the reference.
        PartialCache d;
        d.finals    = r.finals;
        d.flexibles = r.flexibles;
        FeaturePipelines exact;
        exact.setExactLobes(TRANS);
        const pipe::PipelineHandle without = (r.flexibles & 1u) != 0 ? spec : base;
        CHECK(exact.serve(d, 0u, base, COAT, desc) == (r.served == all ? without : r.served));
    }
    // The full kernel of a glass scene serves as soon as it has an object; the cheap one serves before that and without glass.
    for (const bool compiled : {false, true}) {
        CAPTURE(compiled);
        PartialCache c;
        c.finals = compiled ? 1u : 0u;
        TransmissionPipelines t;
        CHECK(t.serve(c, 0u, base, false, desc) == base);
        CHECK(t.serve(c, 0u, base, true, desc) == (compiled ? 0u : base));
    }
}
