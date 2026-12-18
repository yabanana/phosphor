#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/metal_context.h"
#include "rendergraph/render_graph.h"

#include <string>

namespace phosphor {

class PipelineCache;

// ---------------------------------------------------------------------------
// ImageblockProbePass -- --debug-imageblock N (F16 ticket 07).
//
// A standalone 32x16 raster pass ("Imageblock probe", shaders/imageblock_probe.metal) with an explicit imageblock declared as N bytes
// per sample and one transient RGBA16Float colour attachment: its tile kernel fills an OitBlendingArray (48 B), its full-screen
// fragment folds it into the colour.  Both pipelines declare imageblockSampleLength = N + 8, which the pipeline cache compares with the
// driver's value (a shader that really uses 48 B is served for N = 48 and refused for N = 52).  A Blit pass copies the colour into a
// probe-owned shared buffer; the CPU checks every pixel after the run.
//
// Directive R20: the pass enters the graph only when both pipelines are final (ready()); a graph never holds a pass that records
// nothing and never binds a refused pipeline.
// ---------------------------------------------------------------------------

class ImageblockProbePass {
public:
    struct Result {
        bool     pass = false;
        u32      explicitBytes = 0;
        u32      declaredSampleLength = 0;
        u64      encodedFrames = 0;  // frames whose graph held the pass
        u64      pixels = 0;
        u64      mismatches = 0;
        std::string firstMismatch;   // empty when none
    };

    /// Requests the two pipelines (call after PipelineCache::waitAllReady(): a refused pipeline must not fail the start-up wait).
    ImageblockProbePass(MetalContext& context, PipelineCache& pipelines, u32 explicitBytes);
    ~ImageblockProbePass();

    ImageblockProbePass(const ImageblockProbePass&) = delete;
    ImageblockProbePass& operator=(const ImageblockProbePass&) = delete;

    /// Declares the raster pass "Imageblock probe" (standalone, 32x16 tile, `explicitBytes` explicit, one transient RGBA16Float colour
    /// attachment of width x height, cleared) and returns the colour version it wrote.  Shared by the engine graph and by the CPU
    /// compile that refuses a non-fitting declaration before any pipeline is requested.
    static rg::TextureRef declare(rg::RenderGraph& graph, u32 explicitBytes, u32 width, u32 height, rg::ExecuteFn execute);

    /// Both pipelines are final: the pass may be added to the graph.
    [[nodiscard]] bool ready() const;
    [[nodiscard]] u32 explicitBytes() const { return explicitBytes_; }
    /// What the pipelines declare: the explicit bytes plus the RGBA16Float attachment (8 B).
    [[nodiscard]] u32 declaredSampleLength() const { return explicitBytes_ + 8u; }

    /// Adds the probe pass and the Blit pass that copies its colour into the readback buffer (only when ready()).
    void addToGraph(rg::RenderGraph& graph, u32 width, u32 height);

    /// After MetalContext::waitIdle(): recomputes the pattern for every pixel of the last copy and compares.
    [[nodiscard]] Result verify() const;

private:
    MetalContext&        context_;
    PipelineCache&       pipelines_;
    u32                  explicitBytes_ = 0;
    pipe::PipelineHandle fill_ = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle fold_ = pipe::INVALID_PIPELINE;
    MTL4::ArgumentTable* args_ = nullptr;
    MTL::Buffer*         readback_ = nullptr;
    u32                  width_ = 0, height_ = 0;
    u64                  encodedFrames_ = 0;
};

} // namespace phosphor
