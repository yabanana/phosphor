#pragma once

#include "core/types.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/feature_pipelines.h"
#include "renderer/feature_serve.h"
#include "renderer/gpu_types.h"
#include "renderer/rt_blend_rules.h"
#include "renderer/visibility_layout.h"

#include <array>

// ---------------------------------------------------------------------------
// F16.46 (WP UNION) review round 1 (T3): the union-keyed owners' readiness for a target union (Engine::f16UnionOwnersReady asks
// SceneRenderer, VisibilityRenderer, MeshRenderer, DirectLightingPasses, ReflectionPasses (+ DenoisePasses) and ShadowPasses).
//
// Each owner's unionPipelinesReady derives its inputs from its options and state, then runs the body below with its PipelineCache: the
// pipelines a frame at the target union serves are requested (never served: no fallback use is counted) and the owner is ready only when
// every one of them is final, failed or usable under --debug-flexible-pipelines (unionPipelineReady).  The bodies are templates on the
// cache, so tests/test_union_owner_readiness.cpp drives them on the CPU with a fake cache: every pipeline requested for the target is
// awaited (one not final -> not ready) and the masks are the target's.  The descriptor builders (lighting::kernel, the owners' compute /
// fallback / receiver / raster descriptors) stay in the Metal owners and come in as callbacks.
// ---------------------------------------------------------------------------
namespace phosphor::union_owners {

/// Review round 2 (D2): the transmission-dependent pipelines an owner awaited and found not ready (the optional `transmissionWaiting` mask of
/// shadowReady / visibilityReady; the engine's UNION-GATE line reports their union per sync, so a rig shows that these waits were exercised).
inline constexpr u32 WAIT_SHADOW_TEMPORAL = 1u; // TransmissionPipelines slot 1: shadow_temporal
inline constexpr u32 WAIT_SHADOW_SUN_RT   = 2u; // the full sun kernel of transmitted casters: shadow_sun_rt
inline constexpr u32 WAIT_WALK_GLASS      = 4u; // the glass walk: subsurface_walk_glass

// The pipelines an owner serves by scene union, each written once: the owner serves and prewarms them, the bodies below await them.
// Slots are local to one FeaturePipelines object (the shadow temporal one to TransmissionPipelines).

/// A compute kernel served at a slot; `rt` links the ray tracing functions.
struct UnionKernel {
    u32         slot;
    const char* name;
    bool        rt = false;
};

inline constexpr std::array<UnionKernel, 5> kDenoiseLobes{{{214, "denoise_temporal_lobe"},
                                                           {215, "denoise_atrous_lobe"},
                                                           {216, "denoise_atrous_guide4_lobe"},
                                                           {217, "denoise_atrous_tile1_lobe"},
                                                           {218, "denoise_atrous_tile2_lobe"}}};

[[nodiscard]] constexpr UnionKernel reflectionTransportLobe(bool probes, bool rt) {
    if (probes) return {212, "reflection_probe_only_lobe"};
    if (rt) return {211, "reflection_rt_lobe", true};
    return {210, "reflection_ssr_lobe"};
}
inline constexpr UnionKernel kReflectionCompositeLobe{213, "reflection_composite_lobe"};

inline constexpr UnionKernel kLightingGuides{200, "material_lighting_guides"};
inline constexpr std::array<UnionKernel, 3> kRestirResamplingLobes{
    {{202, "restir_di_candidates_lobe"}, {203, "restir_di_temporal_lobe"}, {204, "restir_di_spatial_lobe"}}};
[[nodiscard]] constexpr UnionKernel restirShadeLobe(bool rt) {
    return {205, rt ? "restir_di_shade_rt_lobe" : "restir_di_shade_lobe", rt};
}
[[nodiscard]] constexpr UnionKernel clusterShadeLobe(bool rt) {
    return {206, rt ? "light_cluster_shade_rt_lobe" : "light_cluster_shade_lobe", rt};
}

// VisibilityRenderer: the class, resolve and fallback slots move by the SSS_OUTPUT form of the frame; the tile slot does not.
inline constexpr u32 kVisibilityClassSlot = 100, kVisibilityResolveSlot = 110, kVisibilityTileSlot = 111, kVisibilityFallbackSlot = 112;
[[nodiscard]] constexpr u32 visibilitySssOffset(u32 sssOutput) { return sssOutput * 50u; }

struct VisibilityMaskRules {
    bool forceAllLobes = false, decalsApplied = false, binning = false, decalClassNoMarker = false, decalOverflowNoMarker = false;
};
/// The masks the visibility pipelines are served with.
struct VisibilityMasks {
    u32 lobes;         // the material lobes (all of them when forced): binning, subsurface and the tile path are decided on these
    u32 shade;         // the lobes and the texture transform / vertex colour markers
    u32 decalShade;    // shade, plus DECALS while decals are applied: the resolve
    u32 classShade;    // the legacy classes
    u32 fallbackShade; // the overflow fallback
};
[[nodiscard]] constexpr VisibilityMasks visibilityMasks(const VisibilityMaskRules& rules, u32 featureUnion) {
    const u32 present = featureUnion & MATERIAL_FEATURES_ALL;
    const u32 lobes = rules.forceAllLobes && present != 0u ? MATERIAL_FEATURES_ALL : present;
    const u32 shade = lobes | (featureUnion & (FEATURE_UNION_TEXTURE_TRANSFORM | FEATURE_UNION_VERTEX_COLOR));
    const u32 decalShade = shade | (rules.decalsApplied ? FEATURE_UNION_DECALS : 0u);
    return {lobes, shade, decalShade, rules.binning && !rules.decalClassNoMarker ? decalShade : shade,
            rules.decalOverflowNoMarker ? shade : decalShade};
}

inline constexpr UnionKernel kShadowTemporal{1, "shadow_temporal"};
inline constexpr const char* kShadowSunGlass = "shadow_sun_rt"; // the full sun kernel of transmitted casters

template <typename Cache>
[[nodiscard]] bool handleReady(const Cache& cache, pipe::PipelineHandle h, bool valid = true) {
    return unionPipelineReady(valid, cache.isFinal(h), cache.failed(h), cache.fallbackOnlyUsable(h));
}

/// SceneRenderer: prepareFrame's forward serve, the same slot and union-0 descriptor (the variant it chose last).  `encoded` false (the
/// visibility path, review round 1 R5): the forward pass is never encoded, nothing is served, nothing is asked or waited for.
template <typename Cache>
bool forwardReady(Cache& cache, FeaturePipelines& features, bool encoded, bool genericOnly, u32 variantIndex, u32 salt, u32 target) {
    if (!encoded) return true;
    const pipe::forward::Variant variant = pipe::forward::variantAt(variantIndex);
    return features.prewarmReady(cache, genericOnly ? 1000u : variantIndex, target, [&] {
        return genericOnly ? pipe::forward::genericDesc(rg::Format::BGRA8Srgb) : pipe::forward::pipelineDesc(variant, rg::Format::BGRA8Srgb, salt);
    });
}

/// MeshRenderer: the visibility alpha raster variant of the target's markers (vertex colour [texture transform], texture transform), the
/// handle prepareFrame's alphaServed_ block looks up, requested the way it requests it (a frame-time request).  `rasterDesc(tt)` is
/// visibilityRasterDesc(2, tt); `onRequest(vertexColor, textureTransform)` runs after a new request (the owner's log line).
template <typename Cache, typename RasterDesc, typename OnRequest>
bool meshAlphaReady(Cache& cache, bool visibility, u32 target, std::array<pipe::PipelineHandle, 2>& vertexColorHandles,
                    pipe::PipelineHandle& textureTransformHandle, RasterDesc&& rasterDesc, OnRequest&& onRequest) {
    const bool vertexColor = (target & FEATURE_UNION_VERTEX_COLOR) != 0u, textureTransform = (target & FEATURE_UNION_TEXTURE_TRANSFORM) != 0u;
    if (!visibility || (!vertexColor && !textureTransform)) return true; // the plain alpha pipeline (loaded with the scene)
    pipe::PipelineHandle& handle = vertexColor ? vertexColorHandles[textureTransform ? 1u : 0u] : textureTransformHandle;
    if (handle == pipe::INVALID_PIPELINE) {
        const pipe::PipelineDesc desc = rasterDesc(textureTransform);
        handle = cache.request(vertexColor ? pipe::forward::withVertexColor(desc) : desc);
        onRequest(vertexColor, textureTransform);
    }
    return handleReady(cache, handle);
}

template <typename Cache, typename Kernel>
bool kernelReady(Cache& cache, FeaturePipelines& features, const UnionKernel& k, u32 mask, Kernel&& kernel) {
    return features.prewarmReady(cache, k.slot, mask, [&] { return kernel(k.name, k.rt); });
}

/// DenoisePasses::lobeReady: the denoiser's lobe kernels at the guide's union.  `lobeDesc(name)` is the owner's lobeKernelDesc.
template <typename Cache, typename LobeDesc>
bool denoiseLobeReady(Cache& cache, FeaturePipelines& features, u32 featureMask, LobeDesc&& lobeDesc) {
    if (!featureMask) return true;
    bool ready = true;
    for (const UnionKernel& k : kDenoiseLobes)
        ready = features.prewarmReady(cache, k.slot, featureMask, [&] { return lobeDesc(k.name); }) && ready;
    return ready;
}

/// ReflectionPasses: prepareFrame's kernelMask (the lobes), its transport and composite, and the denoiser's lobe kernels.
struct ReflectionUnionInputs {
    bool probes    = false; // options.reflections == Probes
    bool transport = false; // options.reflections != Off
    bool rt        = false; // the RT transport exists
    bool custom    = false; // the custom denoiser runs (its lobe kernels)
};
template <typename Cache, typename Kernel, typename DenoiseReady>
bool reflectionReady(Cache& cache, FeaturePipelines& features, const ReflectionUnionInputs& in, u32 target, Kernel&& kernel,
                     DenoiseReady&& denoiseReady) {
    const u32 mask = target & MATERIAL_FEATURES_ALL;
    bool ready = true;
    if (mask & LOBE_GUIDE_RESOLVED_FEATURES) {
        if (in.transport) ready = kernelReady(cache, features, reflectionTransportLobe(in.probes, in.rt), mask, kernel) && ready;
        ready = kernelReady(cache, features, kReflectionCompositeLobe, mask, kernel) && ready;
        // The denoiser's lobe kernels take the guide's union (the full union or none: requested at the target's).
        if (in.custom) ready = denoiseReady(mask) && ready;
    }
    return ready;
}

/// DirectLightingPasses: the guide pass and the receiver at both forms of the guide's union, the DI lobe kernels at the target's lobes.
struct DirectLightingUnionInputs {
    bool guideAbsent      = false; // guideUnion(store) == 0: the guide does not exist now
    bool decalsApplied    = false;
    bool overflowNoMarker = false; // --debug-decals-corrupt no-overflow
    bool restir           = false; // DirectLightingMode::ReSTIR
    bool rt               = false;
};
template <typename Cache, typename Kernel, typename RequestReceiver, typename AddLaterBase>
bool directLightingReady(Cache& cache, FeaturePipelines& features, const DirectLightingUnionInputs& in, u32 target, Kernel&& kernel,
                         RequestReceiver&& requestReceiver, AddLaterBase&& addLaterBase) {
    const u32 lobes = target & MATERIAL_FEATURES_ALL, markers = target & (FEATURE_UNION_TEXTURE_TRANSFORM | FEATURE_UNION_VERTEX_COLOR);
    bool ready = true;
    // The guide's union is all or nothing (lobeFeatureUnion, the latch): the target's lobes, or none while the guide does not exist now
    // (the routed materials after the apply decide it; both forms are requested -- the second is the markers alone).
    std::array<u32, 2> guides{lobes, lobes};
    if (in.guideAbsent) guides[1] = 0u;
    for (u32 g = 0; g < (guides[1] != guides[0] ? 2u : 1u); ++g) {
        const u32 shadeUnion = guides[g] | markers;
        ready = kernelReady(cache, features, kLightingGuides, shadeUnion | (in.decalsApplied ? FEATURE_UNION_DECALS : 0u), kernel) && ready;
        const u32 receiverMask = shadeUnion | (in.decalsApplied && !in.overflowNoMarker ? FEATURE_UNION_DECALS : 0u);
        if (receiverMask != 0u) { // the receiver of prepare's receiverMask (requestReceiver: its descriptor), and its skip twins
            const pipe::PipelineHandle receiver = requestReceiver(receiverMask);
            ready = handleReady(cache, receiver) && ready;
            addLaterBase(receiver);
        }
    }
    // The DI lobe kernels keep the full lobe union (prepare's kernelUnion).
    if (in.restir)
        for (const UnionKernel& k : kRestirResamplingLobes) ready = kernelReady(cache, features, k, lobes, kernel) && ready;
    ready = kernelReady(cache, features, in.restir ? restirShadeLobe(in.rt) : clusterShadeLobe(in.rt), lobes, kernel) && ready;
    return ready;
}

/// VisibilityRenderer: the masks prepareFrame derives, from `target` instead of the applied union: the resolve sites (the legacy classes
/// whenever they are served, the generic or adaptive dispatch, the tile path) and the overflow fallback.  The union does not say whether
/// its subsurface is volumetric nor whether the walk runs: every form the target may take is requested and waited for (only the frames
/// of a run-time union change pay for it).  The feature-class bins are not: while one is not final the frame binds the generic dispatch.
struct VisibilityUnionInputs : VisibilityMaskRules {
    bool subsurfaceAllowed = false, tileResolve = false, walkWanted = false, walkRt = false, walkLite = false; // walkLite: sssWalkLite_ exists
    bool lighting = false, adaptive = false, tile = false;                                                      // tile: tile_ exists
    bool transparencyEffective = false;
    u32  blendedInstances = 0, heldBlendInstances = 0; // the store's counts (the held one read only when transparency is effective)
    u16  sssConstant = 0;                              // the reserved SSS_OUTPUT constant
};
template <typename Cache, typename Compute, typename FallbackDesc, typename WalkGlassDesc, typename AddLaterBase>
bool visibilityReady(Cache& cache, FeaturePipelines& features, const VisibilityUnionInputs& in, u32 target, pipe::PipelineHandle& walkGlass,
                     Compute&& compute, FallbackDesc&& fallbackDesc, WalkGlassDesc&& walkGlassDesc, AddLaterBase&& addLaterBase,
                     u32* transmissionWaiting = nullptr) {
    const VisibilityMasks masks = visibilityMasks(in, target);
    const bool featureBins = in.binning && !in.forceAllLobes && masks.lobes != 0u;
    const bool sss = in.subsurfaceAllowed && !in.tileResolve && (masks.lobes & MATERIAL_FEATURE_SUBSURFACE) != 0u;
    const bool walkPossible = sss && in.walkWanted && in.walkRt && in.walkLite;
    const u32 lobes = target & MATERIAL_FEATURES_ALL; // unforced: the casters that exist
    const char* kernel = in.lighting ? "visibility_lit_resolve" : "visibility_resolve";
    bool ready = true;
    for (u32 form = 0; form < (walkPossible ? 3u : (sss ? 2u : 1u)); ++form) { // SSS_OUTPUT: none, diffusion, RT walk
        const u32 so = visibilitySssOffset(form);
        const auto withSss = [&](pipe::PipelineDesc d) {
            if (form != 0u) d.constant(in.sssConstant, pipe::ConstantType::UInt, form);
            return d;
        };
        if (!featureBins)
            for (u32 i = 0; i < VISIBILITY_CLASSES; ++i)
                ready = features.prewarmReady(cache, kVisibilityClassSlot + so + i, masks.classShade, [&] {
                            auto d = compute(kernel);
                            d.constant(21, pipe::ConstantType::UInt, i);
                            return withSss(d);
                        }) && ready;
        ready = features.prewarmReady(cache, kVisibilityResolveSlot + so, masks.decalShade,
                                      [&] { return withSss(compute(in.adaptive ? "visibility_adaptive" : kernel)); }) && ready;
        ready = features.prewarmReady(cache, kVisibilityFallbackSlot + so, masks.fallbackShade, [&] { return fallbackDesc(form); }) && ready;
        if (masks.fallbackShade != 0u)
            addLaterBase(features.request(cache, kVisibilityFallbackSlot + so, masks.fallbackShade, [&] { return fallbackDesc(form); }));
    }
    if (in.tile)
        ready = features.prewarmReady(cache, kVisibilityTileSlot, masks.shade, [&] {
                    auto d = compute("visibility_tile");
                    d.kind = pipe::PipelineKind::Tile;
                    d.output(0, rg::Format::R32Uint);
                    return d;
                }) && ready;
    // The glass walk (full payload) serves a walk frame whose union carries transmitted casters (prepareFrame's sssWalk_ choice).
    if (walkPossible && transmittedShadowCasters(lobes, in.transparencyEffective, in.blendedInstances,
                                                 in.transparencyEffective ? in.heldBlendInstances : 0u)) {
        if (walkGlass == pipe::INVALID_PIPELINE) walkGlass = cache.request(walkGlassDesc());
        const bool walkReady = handleReady(cache, walkGlass);
        if (!walkReady && transmissionWaiting != nullptr) *transmissionWaiting |= WAIT_WALK_GLASS;
        ready = walkReady && ready;
    }
    return ready;
}

/// ShadowPasses: prepare's receiver variant of the target's markers, the transmittance kernel of a transmissive target and the full sun
/// kernel of a target with transmitted casters (prewarmCoverageSun's request: the very descriptor, and handle, transmitPipes serves).
struct ShadowUnionInputs {
    bool sunConsumer = false;
    bool effective   = false; // visibility && transparency
    u32  blendedInstances = 0, heldBlendInstances = 0;
};
template <typename Cache, typename ReceiverDesc, typename Kernel, typename AddLaterBase>
bool shadowReady(Cache& cache, TransmissionPipelines& transmit, const ShadowUnionInputs& in, u32 target,
                 std::array<pipe::PipelineHandle, 4>& receiverVariants, pipe::PipelineHandle& sunGlass, ReceiverDesc&& receiverDesc, Kernel&& kernel,
                 AddLaterBase&& addLaterBase, u32* transmissionWaiting = nullptr) {
    bool ready = true;
    const auto readyOf = [&](pipe::PipelineHandle h) { return handleReady(cache, h, h != pipe::INVALID_PIPELINE); };
    const bool tt = (target & FEATURE_UNION_TEXTURE_TRANSFORM) != 0u, vc = (target & FEATURE_UNION_VERTEX_COLOR) != 0u;
    if (tt || vc) {
        const u32 k = (tt ? 1u : 0u) | (vc ? 2u : 0u); // prepare's receiver variant of the target's markers
        if (receiverVariants[k] == pipe::INVALID_PIPELINE) {
            auto d = receiverDesc(tt);
            if (vc) d = pipe::forward::withVertexColor(d);
            receiverVariants[k] = cache.request(d);
        }
        ready = readyOf(receiverVariants[k]) && ready;
        addLaterBase(receiverVariants[k]);
    }
    const bool temporalReady =
        transmit.prewarmReady(cache, kShadowTemporal.slot, (target & MATERIAL_FEATURE_TRANSMISSION) != 0u,
                              [&] { return kernel(kShadowTemporal.name, kShadowTemporal.rt); });
    if (!temporalReady && transmissionWaiting != nullptr) *transmissionWaiting |= WAIT_SHADOW_TEMPORAL;
    ready = temporalReady && ready;
    if (in.sunConsumer &&
        transmittedShadowCasters(target & MATERIAL_FEATURES_ALL, in.effective, in.blendedInstances, in.effective ? in.heldBlendInstances : 0u)) {
        if (sunGlass == pipe::INVALID_PIPELINE) sunGlass = cache.request(kernel(kShadowSunGlass, true)); // prewarmCoverageSun(false)
        const bool sunReady = readyOf(sunGlass);
        if (!sunReady && transmissionWaiting != nullptr) *transmissionWaiting |= WAIT_SHADOW_SUN_RT;
        ready = sunReady && ready;
    }
    return ready;
}

} // namespace phosphor::union_owners
