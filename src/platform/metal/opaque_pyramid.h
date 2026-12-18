#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/metal_context.h"
#include "renderer/opaque_pyramid_rules.h"
#include "rendergraph/render_graph.h"

namespace phosphor {

class PipelineCache;

// ---------------------------------------------------------------------------
// OpaquePyramid -- the opaque colour pyramid of the F16 transparency module (ticket 23, gate PYR-1).
//
// One compute pass "Opaque colour pyramid" (shaders/opaque_pyramid.metal) builds, from the lit and fogged opaque image of the frame,
// an RGBA16Float mip chain with the declared {1, 3, 3, 1} / 8 filter into a graph transient: level 0 is the clamped source (non-finite
// values 0), every further level is one dispatch of the reduce kernel, ordered by an in-pass Dispatch -> Dispatch barrier (the Hi-Z
// arrangement, platform/metal/hiz_builder.cpp: the graph has no per-level access).  Consumers (ticket 24 requests, 26 reads) set the
// request through setRequested() and read texture(); they never build a pyramid.
//
// Directive R20: the pass is in the graph only while it is requested AND both pipelines are final (OpaquePyramidState::present());
// with no requester nothing is created, requested, uploaded or added to the graph (no argument table, no pipeline, no pass, no
// buffer).  The parameters (one 256-byte entry per level) are a per-frame upload.
//
// The state machine (presence, version, bytes, deferred frames) and the graph declaration are OpaquePyramidState and
// addOpaquePyramidPass in renderer/opaque_pyramid_rules.h, unit-tested without a GPU.
// ---------------------------------------------------------------------------

class OpaquePyramid : public OpaquePyramidState {
public:
    /// Creates and requests nothing.
    OpaquePyramid(MetalContext& context, PipelineCache& pipelines);
    ~OpaquePyramid();

    OpaquePyramid(const OpaquePyramid&) = delete;
    OpaquePyramid& operator=(const OpaquePyramid&) = delete;

    /// Stores the request.  The first `true` creates the argument table and requests the two compute pipelines (never at start-up).
    void setRequested(bool requested);
    /// F16 ticket 26: requests the two compute pipelines without requesting the pyramid (no table, no pass, no upload); with `loading`
    /// as loading requests, waited for.  The BLEND gate's readiness of a held routed edit and the load of a declared routed scene.
    void prewarm(bool loading);
    /// F16 ticket 26: both pipelines are requested and final (prepareFrame's readiness; the BLEND gate reads it between two updates).
    [[nodiscard]] bool pipelinesFinal() const;
    /// F16.46 (WP UNION) review round 3 (LIT): the BLEND gate's pyramid term -- both pipelines final, failed or usable under fallbackOnly
    /// (PipelineCache::gateReady); the presence keeps pipelinesFinal (directive R20).
    [[nodiscard]] bool pipelinesGateReady() const;

    /// Once per frame, before the graph key is built: updates the state (R20 presence) and uploads the parameter of every level
    /// (`corrupt` is OPAQUE_PYRAMID_CORRUPT_*, --debug-opaque-pyramid-corrupt).  `width` x `height` is the logical render size.
    void prepareFrame(u32 width, u32 height, u32 corrupt);

    /// Declares the pass on `source` (the colour to build from, read at integer coordinates inside width x height); nothing is added
    /// while the pyramid is not present.  The result is available through texture().
    void addToGraph(rg::RenderGraph& graph, rg::TextureRef source);

    /// The pyramid (the whole mip chain) of this frame's graph; invalid while not present.
    [[nodiscard]] rg::TextureRef texture() const { return pyramid_; }

private:
    void encode(rg::PassContext& ctx, rg::TextureRef source);

    MetalContext&        context_;
    PipelineCache&       pipelines_;
    pipe::PipelineHandle level0_ = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle reduce_ = pipe::INVALID_PIPELINE;
    MTL4::ArgumentTable* table_  = nullptr;
    bool                 requested_ = false;
    MTL::GPUAddress      paramsAddress_ = 0;
    rg::TextureRef       pyramid_;
};

} // namespace phosphor
