#pragma once

#include "platform/metal/metal_context.h"
#include "pipeline/pipeline_registry.h"
#include "rendergraph/async_probe_reference.h"
#include "rendergraph/graph_debug_reference.h"

#include <array>

namespace phosphor {

class MetalGraphExecutor;
class PipelineCache;
struct LaunchOptions;

// The two diagnostic chains always use the same submitted slots. Only their GPU work,
// expected values and graph assertions differ.
class GraphDebugPasses {
public:
    GraphDebugPasses(MetalContext&, PipelineCache&, const LaunchOptions&);
    ~GraphDebugPasses();
    GraphDebugPasses(const GraphDebugPasses&) = delete;
    GraphDebugPasses& operator=(const GraphDebugPasses&) = delete;

    void addProducers(rg::RenderGraph&);
    void addToGraph(rg::RenderGraph&);
    void onCompiled(const rg::RenderGraph&, const rg::CompiledGraph&);
    void onAsyncCompiled(const rg::RenderGraph&, const rg::CompiledGraph&);

    // Read the previous occupant before binding this slot again.
    void beginFrame(u32 slot);
    void bind(MetalGraphExecutor&, u32 slot) const;
    [[nodiscard]] bool finish(); // After waitIdle, drain the tail in slot order.

private:
    struct Readback {
        const char* name;
        u64 (*count)(u32, const u32*);
        u32 words;
        std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT> buffers{};
        u64 checked = 0, mismatches = 0, badFrames = 0;

        void verify(u32 slot, u64 submitted);
        bool finish(u64 submitted);
    };
    void buildPipelines();
    pipe::PipelineHandle computePipeline(const char* function);

    MetalContext& context_;
    PipelineCache& pipelines_;

    Readback transients_{"Graph transients", rg::countMismatches, rg::kDebugSize * rg::kDebugSize};
    rg::DebugChainRefs refs_;
    rg::DebugAliasSummary alias_;
    pipe::PipelineHandle fill_{}, reduce_{}, expand_{}, checksum_{}, raster_{};
    MTL4::ArgumentTable* computeArgs_ = nullptr;
    MTL4::ArgumentTable* rasterArgs_ = nullptr;

    Readback async_{"Async probe", rg::countAsyncMismatches, rg::kAsyncResultCount};
    rg::AsyncProbeRefs asyncRefs_;
    rg::AsyncProbeExec exec_;
    pipe::PipelineHandle seed_{}, asyncReduce_{}, consume_{};
    MTL4::ArgumentTable* seedArgs_ = nullptr;
    MTL4::ArgumentTable* reduceArgs_ = nullptr;
    MTL4::ArgumentTable* consumeArgs_ = nullptr;
    u32 queueSyncs_ = 0;
    bool asyncPass_ = false;
};

} // namespace phosphor
