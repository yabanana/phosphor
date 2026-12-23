#pragma once

#include "core/types.h"
#include "pipeline/pipeline_registry.h"
#include "platform/metal/feature_pipelines.h"
#include "platform/metal/gpu_scene_buffers.h"
#include "platform/metal/metal_context.h"
#include "renderer/gpu_types.h"
#include "renderer/render_modes.h"
#include "rendergraph/render_graph.h"

#include <array>
#include <atomic>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace phosphor {

class GpuScene;
class PipelineCache;
class SceneStore;

// ---------------------------------------------------------------------------
// SceneRenderer -- the scene's GPU work on Metal 4.
//
// F0-F4: forward pass with per-frame instance uploads.  Since F5 the scene
// is persistent on the GPU (GpuSceneBuffers mirrors SceneStore) and the
// frame runs, as render-graph passes declared by Engine::buildFrameGraph:
//   Scene update      delta scatters / full copies (D1), queue clear
//   Scene transforms  procedural motion + hierarchy queues (F5.2, F5.4)
//   Instance cull     (gpu-driven on) frustum/distance/size + stable scan
//   Draw build        (on) one ICB command per bucket (F5.3)
//   Forward           off: one direct draw per bucket; on: per cull class
//                     the class's cull state + executeCommandsInBuffer
// Both modes draw in the order (cull class, mesh, slot) and the vertex
// shader reads instances[visible[instance_id]] (identity list when off), so
// off and on give the same image.  The CPU command count of the scene is
// constant in mode on (O8).
//
// Geometry lives in private buffers rebuilt when the GpuScene's geometry
// version changes.  A dispatch chain inside one scene pass is ordered with
// Dispatch -> Dispatch encoder barriers between its own dispatches (the
// graph orders passes, not the dispatches inside a pass).
//
// Since F3.3 the forward pipeline is a specialised variant chosen per frame
// (light types, emissive materials, debug mode); a variant not compiled yet
// is drawn with the generic pipeline until the cache swaps it in.
// ---------------------------------------------------------------------------

class SceneRenderer {
public:
    struct FrameParams {
        u32         slot   = 0;     // frame slot (per-frame buffers)
        u32         width  = 0;
        u32         height = 0;
        GpuDrivenMode mode = GpuDrivenMode::Off;
        GPUCullParams cull{};       // planes etc. (slotCount filled here)
        const float* motionSinCos = nullptr; // SCENE_MOTION_CLASSES * 2 values
        SceneCorruption corrupt = SceneCorruption::None; // self-check negative controls (this frame only)
    };

    SceneRenderer(MetalContext& context, PipelineCache& pipelines, u32 salt = 0, bool genericOnly = false,
                  std::optional<u32> forceVariant = std::nullopt);
    ~SceneRenderer();

    SceneRenderer(const SceneRenderer&) = delete;
    SceneRenderer& operator=(const SceneRenderer&) = delete;

    /// Upload vertex/index/mesh-info data if the scene geometry changed (blocking).
    void syncGeometry(const GpuScene& scene);
    /// Bench switch: drop the scene buffers and upload `store` in full (blocking).
    void loadScene(const SceneStore& store);

    /// Frame: stage the store's deltas, write constants/lights/parameters into
    /// the frame ring, bind everything, choose the forward variant.  `store`
    /// must stay alive until the frame is encoded.  Returns the bytes the CPU
    /// wrote for the scene (deltas, copies, constants, lights).
    u64 prepareFrame(const SceneStore& store, std::span<const GPULight> lights, const FrameConstants& constants,
                     MTL::GPUAddress textureTable, const FrameParams& params);

    // --- Render graph (Engine::declareFrameGraph) ----------------------------------
    /// Import the scene's buffers and add the scene passes for `mode` (Scene
    /// update, Scene transforms, and with on Instance cull + Draw build).
    /// F6: `afterCull` (mesh path) declares its passes right after Instance
    /// cull and returns the buffer holding the draw gate, which Draw build
    /// then reads (see setDrawGate).
    void addPassesToGraph(rg::RenderGraph& graph, GpuDrivenMode mode,
                          const std::function<rg::BufferRef(rg::RenderGraph&)>& afterCull = {});
    /// F6: the instance cull flags and visible list of the graph (read by the
    /// meshlet candidate pass).
    [[nodiscard]] rg::BufferRef frameListsRef() const { return graphFrame_; }
    [[nodiscard]] rg::BufferRef dataRef() const { return graphData_; }
    /// A producer modifies the shared geometry represented by Scene data.
    /// Publish the new aggregate version so all later raster/resolve readers
    /// observe the write as well as the RT geometry dependency.
    void declareGeometryWrite(rg::PassBuilder& builder, rg::Stages stages) {
        graphData_ = builder.write(graphData_, rg::Usage::ShaderWrite, stages);
    }
    /// Accesses of a pass that draws the scene (Forward, overlays): instances,
    /// materials (vertex + fragment) and, with on, the ICB / visible list as
    /// indirect arguments at the Vertex stage (spike S5).
    void declareDrawReads(rg::PassBuilder& builder) const;

    // --- Pass callbacks -------------------------------------------------------------
    void encodeUpdate(MTL4::ComputeCommandEncoder* encoder) const;
    void encodeTransforms(MTL4::ComputeCommandEncoder* encoder) const;
    void encodeCull(MTL4::ComputeCommandEncoder* encoder) const;
    void encodeDrawBuild(MTL4::ComputeCommandEncoder* encoder) const;
    /// Forward draws, chunk `chunk` of `chunks` (F2.5): off splits the bucket
    /// list, on splits each class range.
    void encode(MTL4::RenderCommandEncoder* encoder, u32 chunk = 0, u32 chunks = 1) const;
    /// F4.7: the same draws (same bindings, viewport, cull state, ICB) with
    /// another pipeline.  With `depthTest` the reverse-Z depth state is used.
    void encodeOverlay(MTL4::RenderCommandEncoder* encoder, pipe::PipelineHandle pipeline, bool depthTest, MTL::DepthStencilState* depthOverride = nullptr) const;
    /// F16 ticket 13b (directive N9): the GPU-driven branch of encodeForward with the CALLER's pipeline, table, depth state
    /// and viewport: sets the pipeline, binds `table` for Vertex | Fragment, sets `depth` (when non-null) and `viewport`
    /// through the tracked helpers, and executes the three class ranges of the frame's ICB in class order (one
    /// executeCommandsInBuffer per non-empty range, never an indirect execution range).  It sets NO winding and NO cull
    /// mode (directive R10: the caller's state).  `transparentIcb`: the every-frame transparent ICB of directive S7 instead
    /// of the F5 ICB.  Encodes nothing unless icbReady(transparentIcb).
    void encodeIcb(MTL4::RenderCommandEncoder* encoder, MTL::RenderPipelineState* pipeline, MTL::DepthStencilState* depth,
                   MTL4::ArgumentTable* table, MTL::Viewport viewport, bool transparentIcb = false) const;
    /// F16 ticket 13b: the ICB's inherited buffers on `table`, at the forward slots and with the addresses prepareFrame bound
    /// for the forward pass: frame constants (0), vertices (1), instances (2), materials (3), the texture table (5) and the
    /// frame's visible list (6).  Lights (4), 7 and 8 are not set.  std::logic_error without the scene buffers.
    void bindIcbInputs(MTL4::ArgumentTable* table) const;
    /// F16 ticket 13b: this frame's ICB can be executed: the scene is prepared in gpu-driven mode with its geometry, its
    /// kernels are final (Draw build rewrote every command this frame) and the ICB (`transparentIcb`: directive S7's)
    /// exists for the frame's slot.
    [[nodiscard]] bool icbReady(bool transparentIcb) const;
    /// F16 ticket 13b (directive S7): allocate (at the next scene build) and dispatch the every-frame transparent ICB.
    void setTransparentIcb(bool on) { buffers_.setTransparentIcb(on); }
    /// F16 ticket 15a2: both ICBs support ray tracing from the next scene build (GpuSceneBuffers::setIcbRayTracing).
    void setIcbRayTracing(bool on) { buffers_.setIcbRayTracing(on); }

    // --- F6 mesh path -------------------------------------------------------------
    /// Address of the draw gate word for this frame's Draw build (default: a
    /// constant 1, every bucket drawn).  The mesh path passes its overflow
    /// word, so the ICB stays empty unless the meshlet candidates overflowed.
    void setTemporalInputs(MTL::GPUAddress previousInstances, MTL::GPUAddress temporalParams);
    /// F15.1 (ticket 06): the lobe guide buffer and the frame's GPUDIParams, read by the indexed overflow
    /// receivers of scenes with material features (forward_di_receiver_guide_fs).
    void setLobeGuideInputs(MTL::GPUAddress guide, MTL::GPUAddress diParams);
    void setLightingInputs(MTL::GPUAddress params, MTL::Texture* sun, MTL::Texture* local, MTL::Texture* gi, MTL::Texture* giBack);
    [[nodiscard]] MTL::Buffer* indexBuffer() const { return indexBuffer_; }
    void setDrawGate(MTL::GPUAddress gate) { drawGate_ = gate; }
    /// The indexed fallback of one cull class inside the mesh path's render
    /// encoder: forward pipeline, forward arguments, the class's ICB range.
    /// The caller has set the class's cull state and the depth state.
    /// Returns the commands encoded.
    u32 encodeFallbackClass(MTL4::RenderCommandEncoder* encoder, u32 cullClass) const;
    [[nodiscard]] MTL::GPUAddress frameConstantsAddress() const { return frameConstants_; }
    [[nodiscard]] MTL::GPUAddress lightsAddress() const { return lightsAddress_; }
    /// F16 ticket 14a: the FrameConstants record uploaded at frameConstantsAddress() this frame (the engine's constants with
    /// materialExtensions and vertexColors set): the source of the transparent fragments' copy.
    [[nodiscard]] const FrameConstants& frameConstantsData() const { return frameConstantsData_; }
    [[nodiscard]] MTL::GPUAddress textureTableAddress() const { return textureTable_; }
    /// F15: the DFG table as a buffer (FrameConstants::dfgTable).
    [[nodiscard]] MTL::GPUAddress dfgTableAddress() const { return dfgTable_->gpuAddress(); }
    /// F15.1 (ticket 10): the sheen albedo table as a buffer (FrameConstants::sheenTable).
    [[nodiscard]] MTL::GPUAddress sheenTableAddress() const { return sheenTable_->gpuAddress(); }
    /// F15.1: the material extension buffer (FrameConstants::materialExtensions); 0 without extended materials.
    [[nodiscard]] MTL::GPUAddress materialExtensionsAddress() const {
        return buffers_.extensions() ? buffers_.extensions()->gpuAddress() : 0;
    }
    [[nodiscard]] MTL::Buffer* vertexBuffer() const { return vertexBuffer_; }
    /// F15 closure (COLOR_0): the per-vertex colour stream (float4 per vertex, parallel to vertexBuffer()); null without COLOR_0.
    [[nodiscard]] MTL::Buffer* vertexColorBuffer() const { return vertexColorBuffer_; }
    [[nodiscard]] MTL::GPUAddress vertexColorsAddress() const { return vertexColorBuffer_ ? vertexColorBuffer_->gpuAddress() : 0; }
    [[nodiscard]] bool vertexColorInUse() const { return (pipelineUnion_ & FEATURE_UNION_VERTEX_COLOR) != 0u; }
    [[nodiscard]] MTL::Buffer* meshBuffer() const { return meshBuffer_; }
    [[nodiscard]] u32 forwardVariantIndex() const { return variantIndex_; }
    /// F16.46 (WP UNION): requests (never serves, never waits for) the forward pipeline prepareFrame serves for the pipeline union
    /// `target` (the last frame's variant; a held delta's target, Engine::f16UnionOwnersReady) and answers whether it is ready
    /// (renderer/feature_serve.h unionPipelineReady).  prepareFrame serves it on every path, so its fallback use counts on the visibility
    /// path too.
    bool unionPipelinesReady(u32 target);
    /// F15.1: feature union of the frame's scene (SceneStore::featureUnion), for the other renderers.
    [[nodiscard]] u32 featureUnion() const { return featureUnion_; }
    /// F15.1 (ticket 22): featureUnion() with FEATURE_UNION_TEXTURE_TRANSFORM when a live material has per-slot transforms.
    [[nodiscard]] u32 pipelineFeatureUnion() const { return pipelineUnion_; }
    [[nodiscard]] bool textureTransformInUse() const { return (pipelineUnion_ & FEATURE_UNION_TEXTURE_TRANSFORM) != 0u; }
    [[nodiscard]] MTL::DepthStencilState* depthState() const { return depthState_; }
    void countCommands(u32 n) const { count(0, n); }

    // --- Diagnostics -------------------------------------------------------------
    [[nodiscard]] u32 lastTriangleCount() const { return lastTriangles_; }
    [[nodiscard]] bool usingFallback() const { return usingFallback_; }
    /// F16.46 (WP UNION) review round 1 (R5): false on the visibility path, whose frames never encode the forward pipeline: prepareFrame
    /// makes serve()'s requests without serving (no fallback use counted) and unionPipelinesReady asks for nothing.
    void setForwardEncoded(bool encoded) { forwardEncoded_ = encoded; }
    [[nodiscard]] bool forwardEncoded() const { return forwardEncoded_; }
    void requestAllVariants();
    [[nodiscard]] static MTL::PixelFormat depthFormat() { return MTL::PixelFormatDepth32Float; }
    [[nodiscard]] const GpuSceneBuffers& buffers() const { return buffers_; }
    /// Commands the CPU encoded for the scene in the last encoded frame (all
    /// scene passes + forward + overlays).
    [[nodiscard]] u32 cpuCommands() const;
    /// Counters of the frame that last used `slot` (call once that frame is
    /// complete, i.e. at the slot's next beginFrame).
    [[nodiscard]] GPUSceneCounters counters(u32 slot) const;
    /// True once every scene kernel pipeline is usable (the scene passes do
    /// nothing before that).
    [[nodiscard]] bool kernelsReady() const;

private:
    MTL::Buffer* createPrivateBuffer(const void* data, size_t size, const char* label);
    void releaseGeometry();
    void encodeForward(MTL4::RenderCommandEncoder* encoder, MTL::RenderPipelineState* pipeline,
                       MTL::DepthStencilState* depthState, u32 chunk, u32 chunks, u32 counterIndex) const;
    MTL::ComputePipelineState* kernel(pipe::PipelineHandle h) const;
    void count(u32 index, u32 n) const { cpuCommands_[index].fetch_add(n, std::memory_order_relaxed); }

    MetalContext& context_;
    PipelineCache& pipelines_;
    u32                       salt_ = 0;
    bool                      genericOnly_ = false;
    std::optional<u32>        forceVariant_;
    pipe::PipelineHandle      generic_ = pipe::INVALID_PIPELINE;
    std::vector<pipe::PipelineHandle> variants_;
    FeaturePipelines          featurePipelines_;
    u32                       featureUnion_ = 0, pipelineUnion_ = 0;
    MTL::RenderPipelineState* pipeline_ = nullptr;
    bool                      usingFallback_ = false;
    bool                      forwardEncoded_ = true; // R5: setForwardEncoded
    MTL::DepthStencilState*   depthState_ = nullptr;
    MTL4::ArgumentTable*      arguments_  = nullptr; // forward + overlays

    // Scene kernels (shaders/gpu_scene.metal, shaders/transforms.metal).
    pipe::PipelineHandle kClear_ = pipe::INVALID_PIPELINE, kScatter_ = pipe::INVALID_PIPELINE,
                         kMotion_ = pipe::INVALID_PIPELINE, kQueueArgs_ = pipe::INVALID_PIPELINE,
                         kHier_ = pipe::INVALID_PIPELINE, kCullFlags_ = pipe::INVALID_PIPELINE,
                         kCullScan_ = pipe::INVALID_PIPELINE, kCullWrite_ = pipe::INVALID_PIPELINE,
                         kDrawBuild_ = pipe::INVALID_PIPELINE;
    // One table per scene pass (passes of one compute encoder may run back to
    // back: separate tables keep their bindings independent).
    MTL4::ArgumentTable* updateTable_    = nullptr;
    MTL4::ArgumentTable* transformTable_ = nullptr;
    MTL4::ArgumentTable* cullTable_      = nullptr;
    MTL4::ArgumentTable* drawTable_      = nullptr;

    MTL::Buffer* vertexBuffer_ = nullptr;
    MTL::Buffer* vertexColorBuffer_ = nullptr; // F15 closure (COLOR_0): only when the scene has a colour stream
    MTL::Buffer* indexBuffer_  = nullptr;
    MTL::Buffer* meshBuffer_   = nullptr; // GPUMeshInfo[]
    u64          geometryVersion_ = ~u64{0};

    GpuSceneBuffers buffers_;
    // Graph resources: persistent scene data and the per-frame lists/ICB
    // (latest versions, after the scene passes).
    rg::BufferRef   graphData_;
    rg::BufferRef   graphFrame_;
    GpuDrivenMode   graphMode_ = GpuDrivenMode::Off;
    // F6: draw gate (setDrawGate), constant-1 default.
    MTL::Buffer*    drawGateOpen_ = nullptr;
    MTL::Buffer*    dfgTable_ = nullptr; // F15: shared, written once at creation
    MTL::Buffer*    sheenTable_ = nullptr; // F15.1 (ticket 10): shared, written once at creation
    MTL::GPUAddress drawGate_     = 0;
    MTL::GPUAddress frameConstants_ = 0;
    MTL::GPUAddress lightsAddress_  = 0;
    FrameConstants  frameConstantsData_{}; // F16 ticket 14a: the record uploaded at frameConstants_
    MTL::GPUAddress textureTable_   = 0;
    u32             variantIndex_   = 0;

    // Frame state (prepareFrame -> encode*).
    const SceneStore* store_ = nullptr;
    FrameParams       frame_{};
    u32               slotCount_   = 0;
    u32               cullGroups_  = 0;
    u32               motionCount_ = 0;
    u32               hierSteps_   = 0; // hierarchy queue steps encoded (0 .. SCENE_MAX_LEVELS)
    u32               commandCount_ = 0;
    MTL::GPUAddress   clearParams_   = 0;
    MTL::GPUAddress   scatterParams_ = 0; // kScatters x GPUScatterParams
    std::array<MTL::GPUAddress, GpuSceneBuffers::kScatters> scatterRecords_{};
    std::array<u32, GpuSceneBuffers::kScatters>             scatterCounts_{};
    MTL::GPUAddress   motionFrame_   = 0;
    MTL::GPUAddress   hierParams_    = 0; // SCENE_MAX_LEVELS x GPUHierParams
    MTL::GPUAddress   queue0_        = 0;
    MTL::GPUAddress   cullParams_    = 0;
    MTL::GPUAddress   drawParams_    = 0;
    u32 lastTriangles_ = 0;
    // CPU commands per encoding thread: [0] scene passes + overlays, [1 + c] forward chunk c.
    static constexpr u32 kMaxChunks = 16;
    mutable std::array<std::atomic<u32>, kMaxChunks + 1> cpuCommands_{};
};

} // namespace phosphor
