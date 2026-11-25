#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 13a -- adapter of the PipelineCache to renderer/overflow_skip.h, and the three one-line forms the owners of the
// opaque indexed-overflow passes call.  Twin requests use loading = true: no flexible fallback object is ever built for a twin,
// it is bound only when final (directive R20).
// ---------------------------------------------------------------------------

#include "platform/metal/pipeline_cache.h"
#include "renderer/overflow_skip.h"

namespace phosphor {

class OverflowSkipCacheAdapter final : public OverflowSkipCache {
public:
    explicit OverflowSkipCacheAdapter(PipelineCache& cache) : cache_(cache) {}
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const override { return cache_.descriptor(h); }
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc) override { return cache_.request(desc, true); }
    void waitReady(pipe::PipelineHandle h) override { cache_.waitReady(h); }
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const override { return cache_.isFinal(h); }

private:
    PipelineCache& cache_;
};

/// The handle a pass encodes: `base` or its skip twin (OverflowSkipPipelines::serve).
inline pipe::PipelineHandle serveOverflowSkip(OverflowSkipPipelines& state, PipelineCache& cache, pipe::PipelineHandle base) {
    OverflowSkipCacheAdapter adapter(cache);
    return state.serve(adapter, base);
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
