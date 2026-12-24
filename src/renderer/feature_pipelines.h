#pragma once

#include "core/types.h"
#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/feature_serve.h"

#include <unordered_map>

// Portable: every member is a template on the pipeline cache (platform/metal's PipelineCache in the renderer: request, isFinal, gateReady,
// available, featureLastFinal, noteFallbackUse), so the readiness the owners' union term asks (prewarmReady) is driven on the CPU with a
// fake cache (tests/test_union_owner_readiness.cpp).
namespace phosphor {

/// The mask of the all-lobes reference of `mask`: every lobe bit, plus the mask's TEXTURE_TRANSFORM and vertex-colour markers.
[[nodiscard]] constexpr u32 allLobesMask(u32 mask) {
    return MATERIAL_FEATURES_ALL | (mask & (FEATURE_UNION_TEXTURE_TRANSFORM | FEATURE_UNION_VERTEX_COLOR));
}

// ---------------------------------------------------------------------------
// FeaturePipelines: chooses, per frame, the shading pipeline of a scene with
// material features.
//
// A scene without features (feature union 0) uses the caller's base pipelines
// (forward, visibility resolve, ...).  For a union U != 0 serve() requests
//   - the pipeline specialised with the reserved constant MATERIAL_FEATURES = U
//   - the all-lobes pipeline (MATERIAL_FEATURES = every bit), the reference
//     that serves while the specialisation compiles (never the base pipeline,
//     which has no extension lobes).
// Requests happen on first use per (slot, union) and compile on the cache's
// workers; the render thread never compiles.  If neither is final yet the
// cache's fallback object is used when it has one (render pipelines); otherwise
// the base pipeline serves (compute pipelines, which have no fallback object).
// ---------------------------------------------------------------------------
class FeaturePipelines {
public:
    /// `slot` identifies one shading pipeline of the caller; `makeDesc` builds its
    /// union-0 descriptor (called only when a request is needed).  `base` is the
    /// caller's handle for union 0.
    template <typename Cache, typename MakeDesc>
    pipe::PipelineHandle serve(Cache& cache, u32 slot, pipe::PipelineHandle base, u32 mask, MakeDesc&& makeDesc) {
        if (mask == 0) return base;
        const u32 lobes = mask & MATERIAL_FEATURES_ALL;
        const pipe::PipelineHandle spec = handleFor(cache, slot, mask, makeDesc);
        FeatureServeState state;
        state.specFinal = cache.isFinal(spec);
        pipe::PipelineHandle all = pipe::INVALID_PIPELINE;
        if (!state.specFinal && lobes != 0 && lobes != MATERIAL_FEATURES_ALL) {
            all = handleFor(cache, slot, allLobesMask(mask), makeDesc);
            // Bound only when it agrees with the frame's mask on the exact lobes: the specular denoiser sizes its history from
            // TRANSMISSION, and the reference reads and writes endpoint records past a history allocated without them.
            const bool serves = allLobesServes(lobes, exactLobes_);
            state.allFinal = serves && cache.isFinal(all);
            state.allAvailable = serves && cache.available(all);
        }
        // The slot's last final pipeline when it serves this mask (renderer/feature_serve.h: a union that shrank at
        // run time -- a removal, a load, a rebuild -- keeps it, never the union-0 base, while the new specialisation compiles).
        const auto last = lastFinal_.find(slot);
        state.lastFinalServes = cache.featureLastFinal() && last != lastFinal_.end() && featureMaskServes(last->second.mask, mask, exactLobes_) &&
                                cache.isFinal(last->second.handle);
        // Render pipelines get a flexible fallback object while they compile;
        // compute pipelines get nothing (binding a null compute pipeline crashes
        // the driver). Until one of the two has an object, the scene's base
        // pipeline (no extension lobes) serves those frames, counted as a
        // fallback use (transient after a load or a feature toggle).
        state.specAvailable = !state.specFinal && cache.available(spec);
        switch (featureServeChoice(state)) {
        case FeatureServe::Spec: return remember(slot, mask, spec);
        case FeatureServe::AllLobes: return remember(slot, allLobesMask(mask), all);
        case FeatureServe::LastFinal: return last->second.handle;
        case FeatureServe::SpecFlexible: return spec;
        case FeatureServe::AllFlexible: return all;
        case FeatureServe::Base: break;
        }
        cache.noteFallbackUse("feature pipelines (material union)");
        return base;
    }

    /// Requests (never serves) the specialised pipeline of (slot, mask) and returns whether it is ready for the union gate
    /// (PipelineCache::gateReady).  Mask 0 is the caller's base: ready.  The owners' prewarm of the target union of a held delta that
    /// moves the pipeline union (Engine::f16UnionOwnersReady).
    template <typename Cache, typename MakeDesc>
    bool prewarmReady(Cache& cache, u32 slot, u32 mask, MakeDesc&& makeDesc) {
        return mask == 0 || cache.gateReady(handleFor(cache, slot, mask, makeDesc));
    }

    /// The requests serve() makes for (slot, mask) -- the specialisation, and the all-lobes reference
    /// while the specialisation is not final -- without serving it: no fallback use is counted, no last final pipeline is remembered.  For
    /// a caller whose pipeline is not encoded this frame (SceneRenderer's forward on the visibility path) and whose requests stay the ones
    /// serve() would make (the report's request and archive counters unchanged).
    template <typename Cache, typename MakeDesc>
    void requestServed(Cache& cache, u32 slot, u32 mask, MakeDesc&& makeDesc) {
        if (mask == 0) return;
        const u32 lobes = mask & MATERIAL_FEATURES_ALL;
        const pipe::PipelineHandle spec = handleFor(cache, slot, mask, makeDesc);
        if (!cache.isFinal(spec) && lobes != 0 && lobes != MATERIAL_FEATURES_ALL) (void)handleFor(cache, slot, allLobesMask(mask), makeDesc);
    }

    /// Requests the specialised pipeline AND the all-lobes reference of `slot`.  serve() asks for the all-lobes pipeline while the
    /// specialised one is not final yet (the first frame of an archive lookup), so the archive must hold it too: a harvest records both.
    template <typename Cache, typename MakeDesc>
    void requestBoth(Cache& cache, u32 slot, u32 mask, MakeDesc&& makeDesc) {
        if (mask == 0) return;
        (void)handleFor(cache, slot, mask, makeDesc);
        if ((mask & MATERIAL_FEATURES_ALL) != 0) (void)handleFor(cache, slot, allLobesMask(mask), makeDesc);
    }

    /// The handle serve() would use for (slot, mask), requested and NOT served: no fallback use is counted.  The decal readiness asks
    /// isFinal on it before the DECALS marker reaches serve().
    template <typename Cache, typename MakeDesc>
    pipe::PipelineHandle request(Cache& cache, u32 slot, u32 mask, MakeDesc&& makeDesc) {
        return handleFor(cache, slot, mask, makeDesc);
    }

    /// Requests issued so far (tests / logs).
    [[nodiscard]] size_t requests() const { return handles_.size(); }
    /// The lobe bits whose resources the caller sizes from the frame's mask (featureMaskServes' exactLobes): the slot's last final
    /// pipeline serves a smaller union only when they are equal, and the all-lobes reference serves only a mask that has every one of
    /// them (allLobesServes).
    void setExactLobes(u32 lobes) { exactLobes_ = lobes; }

private:
    u32 exactLobes_ = 0;
    // The last final pipeline serve() bound per slot, with the mask it is specialised for.
    struct LastFinal {
        u32 mask = 0;
        pipe::PipelineHandle handle = pipe::INVALID_PIPELINE;
    };
    pipe::PipelineHandle remember(u32 slot, u32 mask, pipe::PipelineHandle h) {
        LastFinal& last = lastFinal_[slot];
        last.mask   = mask;
        last.handle = h;
        return h;
    }
    std::unordered_map<u32, LastFinal> lastFinal_;

    template <typename Cache, typename MakeDesc>
    pipe::PipelineHandle handleFor(Cache& cache, u32 slot, u32 mask, MakeDesc& makeDesc) {
        const u64 key = (u64(slot) << 32) | mask;
        auto it = handles_.find(key);
        if (it == handles_.end()) {
            pipe::PipelineDesc desc = pipe::forward::servedDesc(makeDesc(), mask);
            it = handles_.emplace(key, cache.request(desc)).first;
        }
        return it->second;
    }

    std::unordered_map<u64, pipe::PipelineHandle> handles_;
};

// ---------------------------------------------------------------------------
// TransmissionPipelines: the kernels that carry the transmittance of glass (the sun RT visibility with its 128-byte RtPayload,
// the temporal moments with their RGB history) are requested in their cheap form (shadow_sun_rt_lite, shadow_temporal_scalar); a scene whose
// feature union has a transmissive material (MATERIAL_FEATURE_TRANSMISSION) is served by the full kernel, requested on first use.
// While that pipeline is not available the cheap one serves (no coloured transmittance, counted as a fallback use): transient after
// loading such a scene, never in a scene without transmission.
// ---------------------------------------------------------------------------
class TransmissionPipelines {
public:
    // `required` false: the frame wants the full kernel served once final but the cheap one is exact for it (blended casters that
    // the blend gate still holds), so serving the cheap one is not a fallback use.
    template <typename Cache, typename MakeFull>
    pipe::PipelineHandle serve(Cache& cache, u32 slot, pipe::PipelineHandle cheap, bool transmissive, MakeFull&& makeFull,
                               bool required = true) {
        if (!transmissive) return cheap;
        auto it = full_.find(slot);
        if (it == full_.end()) it = full_.emplace(slot, cache.request(makeFull())).first;
        if (cache.available(it->second)) return it->second;
        // The trace site names the slot (ShadowPasses: 0 = the RT sun kernel, 1 = the temporal shadow kernel of glass scenes).
        static constexpr const char* sites[] = {"transmission pipelines (full payload, slot 0)", "transmission pipelines (full payload, slot 1)"};
        if (required) cache.noteFallbackUse(slot < 2 ? sites[slot] : "transmission pipelines (full payload)");
        return cheap;
    }
    [[nodiscard]] size_t requests() const { return full_.size(); }
    /// Requests (never serves) the full kernel of `slot` when the target union needs it and returns whether it is ready for the union
    /// gate (PipelineCache::gateReady); not needed: ready (the cheap kernel is exact).
    template <typename Cache, typename MakeFull>
    bool prewarmReady(Cache& cache, u32 slot, bool transmissive, MakeFull&& makeFull) {
        if (!transmissive) return true;
        auto it = full_.find(slot);
        if (it == full_.end()) it = full_.emplace(slot, cache.request(makeFull())).first;
        return cache.gateReady(it->second);
    }

private:
    std::unordered_map<u32, pipe::PipelineHandle> full_;
};

} // namespace phosphor
