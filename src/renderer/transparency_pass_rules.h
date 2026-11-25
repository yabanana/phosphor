#pragma once
// F16 ticket 09a: inert stub of the portable rules of the Transparency pass (red commit); the behaviour arrives with the portable step.
#include "core/types.h"
#include "diagnostics/bench_report.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/f16_names.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_layout.h"
#include "rendergraph/render_graph.h"

#include <string>
#include <utility>
#include <vector>

namespace phosphor {

inline constexpr u32 TRANSPARENCY_BASE_PIPELINES = 3;

[[nodiscard]] inline pipe::PipelineDesc transparencyClearRowsDesc() { return {}; }
[[nodiscard]] inline pipe::PipelineDesc transparencyResolveDesc() { return {}; }
[[nodiscard]] inline pipe::PipelineDesc transparencyCompositeDesc() { return {}; }
[[nodiscard]] inline std::vector<pipe::PipelineDesc> transparencyRequestList() { return {}; }

struct TransparencyFrameFacts {
    bool effective     = false;
    u32  blendedInstances = 0;
    bool listRuns      = false;
    bool pipelinesFinal = false;
};

[[nodiscard]] inline bool transparencyPassWanted(const TransparencyFrameFacts&) { return false; }

struct TransparencyFrameParams {
    u32 width = 0, height = 0;
    u32 regionWidth = 0, regionHeight = 0;
    u32 debugMode = 0;
    u32 corrupt   = 0;
};

[[nodiscard]] inline GPUTransparencyParams transparencyParams(const TransparencyFrameParams&) { return {}; }

class TransparencyPassState {
public:
    [[nodiscard]] bool wanted() const { return false; }
    [[nodiscard]] bool ready() const { return false; }
    [[nodiscard]] bool present() const { return false; }
    [[nodiscard]] u64  version() const { return 0; }
    [[nodiscard]] u64  deferredFrames() const { return 0; }
    [[nodiscard]] u64  presentFrames() const { return 0; }
    void               fill(TransparencyReport&) const {}

protected:
    void update(const TransparencyFrameFacts&) {}
};

struct TransparencyGraphRefs {
    rg::TextureRef accumulation;
    rg::TextureRef hdr;
};

inline TransparencyGraphRefs addTransparencyPasses(rg::RenderGraph&, const TransparencyPassState&, rg::TextureRef, rg::TextureRef,
                                                   rg::ExecuteFn, rg::ExecuteFn) {
    return {};
}

} // namespace phosphor
