#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 13a -- adapter of the PipelineCache to renderer/overflow_skip.h, and the three one-line forms the owners of the
// opaque indexed-overflow passes call.  Twin requests use loading = true: no flexible fallback object is ever built for a twin,
// it is bound only when final (directive R20).
// ---------------------------------------------------------------------------

#include "platform/metal/pipeline_cache.h"
#include "renderer/overflow_skip.h"
#include "renderer/transparent_list.h"

namespace phosphor {

class OverflowSkipCacheAdapter final : public OverflowSkipCache {
public:
    explicit OverflowSkipCacheAdapter(PipelineCache& cache) : cache_(cache) {}
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const override { return cache_.descriptor(h); }
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) override { return cache_.request(desc, true); }
    // F16 R7 (second closing review, item 6): a twin is requested as loading (no flexible object), so waitReady already returned only
    // with the final object; waitFinal says so, whatever the request path.
    void waitReady(pipe::PipelineHandle h) override { cache_.waitFinal(h); }
    // F16 R7 (third closing review, item 5): final, or usable under fallbackOnly (--debug-flexible-pipelines: a final object never
    // replaces the flexible one), as PipelineCache::waitFinal accepts; serving and the gate's readiness then agree with the load's wait.
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return cache_.isFinal(h) || cache_.fallbackOnlyUsable(h); }
    [[nodiscard]] bool failed(pipe::PipelineHandle h) const override { return cache_.failed(h); }

private:
    PipelineCache& cache_;
};

/// The handle a pass encodes: `base` or its skip twin (OverflowSkipPipelines::serve).  `baseIntended`: false when `base` is not the
/// pipeline the owner wants this frame (second closing review, item 3: the owner's own fallback, already a counted fallback use).
inline pipe::PipelineHandle serveOverflowSkip(OverflowSkipPipelines& state, PipelineCache& cache, pipe::PipelineHandle base,
                                              bool baseIntended = true) {
    OverflowSkipCacheAdapter adapter(cache);
    const u64 misses = state.misses();
    const pipe::PipelineHandle served = state.serve(adapter, base, baseIntended);
    // F16 R7 (review finding 3): a miss encodes the base, so the frame's transparent (and routed) instances reach the opaque pass, the
    // visibility resolve included, with all their lobes while the lighting may see neutral ones: pre-ready behaviour, counted as a
    // fallback use (PIPELINES fallbackDraws, measured frames included).
    if (state.misses() != misses && !state.control()) cache.noteFallbackUse("overflow skip twin not final (base encoded)");
    // F16 R7 (closing review, item 1): a hold encodes the twin of a base with other specialisation constants (a union-0 twin has no
    // extension lobes).  Second closing review, item 4: it is a fallback use only on a frame whose overflow pass draws, known once the
    // frame's meshlet counters are read: the engine notes it then (OverflowSkipHoldLedger), not here.
    return served;
}

/// F16 R7 (review finding 2): requests and waits for the skip twins of a base a later frame may serve (OverflowSkipPipelines::prewarmTwin),
/// one per list-bit value the frame may carry (third review, finding 1: transparentGateBitSets, the activation can change the bits).
inline void prewarmOverflowSkipTwins(OverflowSkipPipelines& state, PipelineCache& cache, pipe::PipelineHandle base, bool routeAll) {
    OverflowSkipCacheAdapter adapter(cache);
    for (const u32 listBits : transparentGateBitSets(routeAll)) state.prewarmTwin(adapter, base, listBits);
}

/// Arms the pass; with `loading` also requests and waits for the twin of `base` (OverflowSkipPipelines::request).
inline void requestOverflowSkip(OverflowSkipPipelines& state, PipelineCache& cache, pipe::PipelineHandle base, bool loading) {
    OverflowSkipCacheAdapter adapter(cache);
    state.request(adapter, base, loading);
}

/// Readiness of the pass (OverflowSkipPipelines::ready).
inline bool overflowSkipReadyIn(const OverflowSkipPipelines& state, PipelineCache& cache) {
    const OverflowSkipCacheAdapter adapter(cache);
    return state.ready(adapter);
}

} // namespace phosphor
