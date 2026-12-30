#pragma once

#include "pipeline/forward_variants.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/gpu_scene.h"

#include <stdexcept>

namespace phosphor {

// Startup prewarms the plain and RT programs. Only a coloured raster scene needs a third program.
struct ProbeCapturePipelines {
    pipe::PipelineHandle plain = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle ray = pipe::INVALID_PIPELINE;

    static pipe::PipelineDesc raster(rg::Format format) {
        pipe::PipelineDesc desc;
        desc.label = "Static reflection probe scene capture";
        desc.functions = {"reflection_probe_capture_vs", "reflection_probe_capture_fs", ""};
        desc.output(0, format);
        return desc;
    }

    template<class Cache>
    pipe::PipelineHandle forScene(Cache& cache, rg::Format format, const GpuScene& scene, bool rayActive) const {
        if (rayActive) return ray;
        if (!scene.hasVertexColors()) return plain;
        const auto colored = cache.request(pipe::forward::withVertexColor(raster(format)), /*loading=*/true);
        cache.waitFinal(colored);
        return colored;
    }

    template<class Cache>
    static bool ready(const Cache& cache, pipe::PipelineHandle handle) {
        // A failed compilation settles the gate without supplying a usable program.
        if (cache.failed(handle)) throw std::runtime_error("Reflection probe capture pipeline failed to compile");
        return cache.gateReady(handle);
    }
};

} // namespace phosphor
