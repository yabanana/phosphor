#pragma once

#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_registry.h"

#include <stdexcept>

namespace phosphor {

// The two raster programs have different vertex interfaces. Neither can stand in for the other.
struct ProbeCapturePipelines {
    pipe::PipelineHandle ray = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle plain = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle colored = pipe::INVALID_PIPELINE;

    template<class Cache>
    pipe::PipelineHandle request(Cache& cache, rg::Format format, bool rayActive, bool vertexColors, bool loading = false) {
        if (rayActive) return ray;
        auto& handle = vertexColors ? colored : plain;
        if (handle == pipe::INVALID_PIPELINE) {
            pipe::PipelineDesc desc;
            desc.label = "Static reflection probe scene capture";
            desc.functions = {"reflection_probe_capture_vs", "reflection_probe_capture_fs", ""};
            desc.output(0, format);
            handle = cache.request(vertexColors ? pipe::forward::withVertexColor(desc) : desc, loading);
        }
        return handle;
    }

    template<class Cache>
    static bool ready(const Cache& cache, pipe::PipelineHandle handle) {
        // A failure settles the cache gate, but cannot provide a captured face.
        if (cache.failed(handle)) throw std::runtime_error("Reflection probe capture pipeline failed to compile");
        return cache.gateReady(handle);
    }
};

} // namespace phosphor
