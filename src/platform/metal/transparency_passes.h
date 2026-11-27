#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/metal_context.h"
#include "renderer/transparency_pass_rules.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <vector>

namespace phosphor {

class PipelineCache;
class MeshRenderer;
class MetalGraphExecutor;
class SceneRenderer;

// ---------------------------------------------------------------------------
// TransparencyPasses -- the Transparency pass core of the F16 transparency module (ticket 09a).
//
// Two passes: "Transparency" (standalone raster pass, tile 32 x 16, explicit OitBlendingArray imageblock: a tile kernel clears the four
// rows, [ticket 09b: the transparent draws], a full-screen resolve folds them into the RGBA16Float "Transparent accumulation") and
// "Transparency composite" (compute: the next version of the HDR, written only where a row was written).  shaders/transparency.metal.
//
// Construction creates and requests nothing.  The first requestAll() creates the two argument tables and requests the pipelines;
// its only GpuMemory objects are ticket 10's counter buffers (the parameters are a per-frame upload, the accumulation a
// graph transient).  Directive R20: the
// passes are in the graph only while present() (the content rule AND final pipelines), see TransparencyPassState.
// ---------------------------------------------------------------------------

class TransparencyPasses : public TransparencyPassState {
public:
    /// Creates and requests nothing.
    TransparencyPasses(MetalContext& context, PipelineCache& pipelines);
    ~TransparencyPasses();

    TransparencyPasses(const TransparencyPasses&) = delete;
    TransparencyPasses& operator=(const TransparencyPasses&) = delete;

    /// The first call creates the argument tables and requests the module's request list; later calls request nothing.  With `loading`
    /// every call waits for the handles (a compute request never waits by itself; a failed compile returns and passReady stays false).
    void requestAll(bool loading);

    /// F16 ticket 24: the frame's list bits (transparentListBits), set by the lane before every requestAll.  Before the first request
    /// it is stored (requestAll requests the list with it); afterwards a change requests the unlit and indexed draws of the new value
    /// and replaces their handles in place (drawReady and the encoders read those handles: a non-final new draw skips the draw, counted,
    /// R20).  0 is ignored (the module draws nothing that frame).
    void setListBits(u32 bits);
    [[nodiscard]] u32 listBits() const { return listBits_; }

    /// The three base pipelines are final and have objects, and both tables exist.
    [[nodiscard]] bool passReady() const;

    /// Once per frame, before the graph key: updates the presence and uploads the parameters while present.
    void prepareFrame(TransparencyFrameFacts facts, const TransparencyFrameParams& params);

    /// Declares the two passes on `hdr` and `depth`; returns the HDR to use from here on (the incoming one while not present).
    /// F16 ticket 09b: draw = the transparent draw's reads (TransparencyDrawRefs).
    rg::TextureRef addToGraph(rg::RenderGraph& graph, rg::TextureRef hdr, rg::TextureRef depth, const TransparencyDrawRefs& draw = {});

    void fillReport(TransparencyReport& report) const { fill(report); }
    /// F16 ticket 09b: the MeshRenderer whose transparent list the pass draws (not owned; set once after construction).
    void setDrawSource(const MeshRenderer* mesh) { mesh_ = mesh; }
    /// F16 ticket 10: every frame after prepareFrame, before the graph executes.  While present: zeroes the frame slot's
    /// counter buffer (its previous frame has completed, MetalContext::beginFrame), binds it to the graph import and marks
    /// the slot counted; otherwise marks the slot not counted.
    void bindFrame(MetalGraphExecutor& executor, u32 slot);
    /// F16 ticket 10: the slot's frame has completed (Engine::onSceneCounters): its covered / overflow pixel counts become
    /// the report's last values (0 and 0 for a frame without the pass).
    void consume(u32 slot);
    /// F16 ticket 13b: the SceneRenderer whose F5 ICB the indexed transparent draw executes (not owned; set once after
    /// construction, as setDrawSource).
    void setIndexedSource(const SceneRenderer* scene) { scene_ = scene; }
    /// F16 ticket 13b (directive S7): draw the transparent instances through the every-frame transparent ICB instead of the
    /// meshlet draw (--debug-transparency-indexed, or a fallback that takes it); run-constant.
    void setIndexedEveryFrame(bool on) { indexedEveryFrame_ = on; }
    /// F16 ticket 13b (R16): this frame's transparencyIndexedOverflowAllowed(...), set by the lane before the frame is
    /// encoded; false skips the indexed overflow draw (never under directive S7, where it is the only transparent draw).
    void setIndexedOverflowAllowed(bool allowed) { indexedOverflowAllowed_ = allowed; }

private:
    void encodeRaster(rg::PassContext& ctx) const;
    void encodeComposite(rg::PassContext& ctx) const;
    [[nodiscard]] bool drawReady() const;
    void encodeTransparentDraws(MTL4::RenderCommandEncoder* enc) const;
    [[nodiscard]] bool indexedReady() const;
    void encodeIndexedDraw(MTL4::RenderCommandEncoder* enc) const;

    MetalContext&                      context_;
    PipelineCache&                     pipelines_;
    std::vector<pipe::PipelineHandle>  handles_;
    MTL4::ArgumentTable*               rasterTable_    = nullptr;
    MTL4::ArgumentTable*               compositeTable_ = nullptr;
    MTL::GPUAddress                    paramsAddress_  = 0;
    u32                                regionWidth_ = 0, regionHeight_ = 0;
    rg::TextureRef                     hdrIn_, accumulation_;
    const MeshRenderer*                mesh_ = nullptr; // F16 ticket 09b
    MTL::DepthStencilState*            depthTest_ = nullptr; // F16 ticket 09b: GreaterEqual, no write; created by the first requestAll
    bool                               skipWarned_ = false; // F16 ticket 09b: the skipped-draw warning, once per episode
    std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT> counters_{}; // F16 ticket 10: one shared buffer per frame slot
    std::array<bool, METAL_FRAMES_IN_FLIGHT>         counted_{};  // F16 ticket 10: the slot's frame recorded the pass
    rg::BufferRef                      countersRef_;              // F16 ticket 10: the import of the current graph
    u32                                frameSlot_ = 0;            // F16 ticket 10: the slot of the frame being recorded
    const SceneRenderer*               scene_ = nullptr;           // F16 ticket 13b: the F5 ICB of the indexed draw
    MTL4::ArgumentTable*               indexedTable_ = nullptr;    // F16 ticket 13b: "Transparency indexed arguments"
    bool                               indexedEveryFrame_ = false; // F16 ticket 13b (directive S7)
    bool                               indexedOverflowAllowed_ = true; // F16 ticket 13b (R16): set every frame by the lane
    u32                                listBits_ = TRANSPARENCY_BLEND; // F16 ticket 24
};

} // namespace phosphor
