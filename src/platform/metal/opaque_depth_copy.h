#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/metal_context.h"
#include "renderer/opaque_depth_copy_rules.h"
#include "rendergraph/render_graph.h"

namespace phosphor {

class PipelineCache;

// ---------------------------------------------------------------------------
// OpaqueDepthCopy -- the opaque depth copy of the F16 transparency module (ticket 23b; directive A8: the ONE owner of the pass, its
// kernel and its texture).
//
// A compute pass "Opaque depth copy" (shaders/opaque_depth_copy.metal) copies the final scene depth of the frame (after the indexed
// overflow fallback and the receiver prepass) into an R32Float transient of the depth allocation's size.  Consumers (27b, 28, 34, 35b)
// set their bit through setConsumers() and read texture(); they never create a copy.  Directive R20: the pass is in the graph only
// while a bit is set AND the pipeline is final (OpaqueDepthCopyState::present()); with no bit nothing is created, requested or added
// (no argument table, no pipeline, no pass).
//
// --debug-opaque-depth N: on check frames a Blit pass "Opaque depth copy check" copies the depth and the copy into two shared
// buffers (allocated by prepareFrame on the first frame the check is enabled, rule O7), the CPU compares them word by word after the
// frame has completed (compareCheck, behind a waitIdle).
//
// The state machine (consumers, version, bytes, deferred frames) is OpaqueDepthCopyState in renderer/opaque_depth_copy_rules.h,
// unit-tested without a GPU.
// ---------------------------------------------------------------------------

class OpaqueDepthCopy : public OpaqueDepthCopyState {
public:
    /// Creates and requests nothing.
    OpaqueDepthCopy(MetalContext& context, PipelineCache& pipelines);
    ~OpaqueDepthCopy();

    OpaqueDepthCopy(const OpaqueDepthCopy&) = delete;
    OpaqueDepthCopy& operator=(const OpaqueDepthCopy&) = delete;

    /// Stores the consumer mask.  The first non-zero mask creates the argument table and requests the pipeline (never at start-up).
    void setConsumers(u32 mask);
    /// F16 ticket 27b (decision 11 R7): requests the copy's pipeline without a consumer (no table, no pass, no upload); with `loading` as a
    /// loading request, waited for.  The load of a declared routed-volume scene (Engine::loadF16TransparentList).
    void prewarm(bool loading);
    /// F16 ticket 27b: the pipeline is requested and final (prepareFrame's readiness).
    [[nodiscard]] bool pipelinesFinal() const;
    /// F16.46 (WP UNION) review round 3 (LIT): the routed half's depth-copy term -- final, failed or usable under fallbackOnly
    /// (PipelineCache::gateReady); the presence keeps pipelinesFinal (directive R20).
    [[nodiscard]] bool pipelinesGateReady() const;

    /// Once per frame, before the graph key is built: updates the state (R20 presence, check frame) and uploads the extent.
    void prepareFrame(u32 width, u32 height, bool checkFrame);

    /// Declares the copy (and the check on check frames) and returns the copy's texture; invalid while not present.
    /// `source` is the depth version to copy, `finalDepth` the last depth version (the check compares the copy with it).
    /// The result is also available through texture(), so callers that only declare the passes may ignore it.
    rg::TextureRef addToGraph(rg::RenderGraph& graph, rg::TextureRef source, rg::TextureRef finalDepth);

    /// The copy of this frame's graph (read by the consumers); invalid while not present.
    [[nodiscard]] rg::TextureRef texture() const { return copy_; }
    /// The check pass of this frame's graph recorded its two copies.
    [[nodiscard]] bool checkEncoded() const { return checkEncoded_; }
    /// Word-by-word mismatches between the depth and the copy read back by the check; only after MetalContext::waitIdle().
    [[nodiscard]] u64 compareCheck() const;

private:
    void encodeCopy(rg::PassContext& ctx, rg::TextureRef source);
    void encodeCheck(rg::PassContext& ctx, rg::TextureRef finalDepth);

    MetalContext&        context_;
    PipelineCache&       pipelines_;
    pipe::PipelineHandle pipeline_ = pipe::INVALID_PIPELINE;
    MTL4::ArgumentTable* table_    = nullptr;
    u32                  mask_     = 0;
    MTL::GPUAddress      extentAddress_ = 0;
    rg::TextureRef       copy_;
    bool                 checkEncoded_ = false;
    MTL::Buffer*         checkDepth_ = nullptr;
    MTL::Buffer*         checkCopy_  = nullptr;
    u32                  checkWidth_ = 0, checkHeight_ = 0;
};

} // namespace phosphor
