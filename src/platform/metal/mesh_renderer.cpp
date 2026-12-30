#include "platform/metal/mesh_renderer.h"
#include "options/launch_options.h"
#include "renderer/feature_serve.h"

#include <chrono>

#include "core/log.h"
#include "core/profile.h"
#include "pipeline/forward_variants.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/render_state_tracker.h"
#include "platform/metal/scene_renderer.h"
#include "renderer/gpu_scene.h"
#include "renderer/forward_frame_inputs.h"
#include "renderer/mesh_upload.h"
#include "renderer/meshlet_cull_math.h"
#include "renderer/meshlet_cull_reference.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h" // F16 ticket 08
#include "renderer/transparent_cap_math.h" // F16 ticket 12
#include "renderer/scene_store.h"
#include "renderer/visibility_math.h"
#include "rendergraph/pass_context.h"
#include "renderer/union_owner_readiness.h" // F16.46 (WP UNION) review round 1 (T3)

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace phosphor {

namespace {

NS::String* str(const char* s) { return NS::String::string(s, NS::UTF8StringEncoding); }

MTL4::ArgumentTable* newTable(MTL::Device* device, u32 buffers, u32 textures, const char* label) {
    NS::Error* error = nullptr;
    MTL4::ArgumentTableDescriptor* d = MTL4::ArgumentTableDescriptor::alloc()->init();
    d->setMaxBufferBindCount(buffers);
    if (textures) d->setMaxTextureBindCount(textures);
    d->setLabel(str(label));
    MTL4::ArgumentTable* t = device->newArgumentTable(d, &error);
    d->release();
    if (!t) throw std::runtime_error(std::string("Failed to create argument table ") + label);
    return t;
}

pipe::PipelineDesc kernelDesc(const char* function) {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Compute;
    d.label     = function;
    d.functions = {function, "", ""};
    return d;
}

void dispatchBarrier(MTL4::ComputeCommandEncoder* enc) {
    enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
}

u64 grow(u64 have, u64 need) { return need <= have ? have : std::max<u64>(need + need / 2, 1024); }

} // namespace

/// Mesh pipeline of the mesh path: the forward desc's constants (variant) and
/// output, object + mesh + fragment functions and the meshlet limits.
pipe::PipelineDesc MeshRenderer::meshDesc(const pipe::PipelineDesc& forward, const char* label) const {
    pipe::PipelineDesc d = forward;
    d.kind                   = pipe::PipelineKind::Mesh;
    d.label                  = label;
    d.functions              = {MESHLET_OBJECT_FN, MESHLET_MESH_FN, "forward_fs"};
    d.indirectCommandBuffers = false;
    d.mesh = {MESHLET_OBJECT_GROUP, MESHLET_MESH_GROUP, MESHLET_PAYLOAD_BYTES, MESHLET_OBJECT_GROUP};
    if (options_.meshletTriangleCull) d.functions[1] = MESHLET_MESH_TRICULL_FN;
    if (!options_.meshletObjectStage) {
        d.functions = {"", MESHLET_MESH_DIRECT_FN, "forward_fs"};
        d.mesh      = {0, MESHLET_MESH_GROUP, 0, 0};
    }
    return d;
}

pipe::PipelineDesc MeshRenderer::visibilityRasterDesc(u32 pass, bool textureTransform) const {
    auto d = meshDesc(pipe::forward::genericDesc(rg::Format::R32Uint), "Visibility raster");
    d.functions[0] = pass == 1 ? "visibility_object_opaque" : "visibility_object_alpha";
    d.functions[1] = "visibility_mesh";
    d.functions[2] = pass == 1 ? "visibility_opaque_fs" :
        lightingReceivers_ ? (textureTransform ? "visibility_alpha_lit_tt_fs" : "visibility_alpha_lit_fs")
                                   : (textureTransform ? "visibility_alpha_tt_fs" : "visibility_alpha_fs");
    return d;
}

MeshRenderer::MeshRenderer(MetalContext& context, PipelineCache& pipelines, const SceneRenderer& scene,
                           const LaunchOptions& options, HiZBuilder::Backend hiz)
    : context_(context), pipelines_(pipelines), scene_(scene), options_(options), hizBackend_(hiz),
      debugView_(options.debugView == MeshletDebugView::RT ? MeshletDebugView::None : options.debugView),
      lightingReceivers_(opaqueLightingReceivers(options)) {
    if (!options_.meshletObjectStage && options_.meshletCull != MeshletCull::Off) {
        throw std::runtime_error("--meshlet-object off (spike S2) needs --meshlet-cull off");
    }
    generic_ = pipelines_.request(meshDesc(pipe::forward::genericDesc(rg::Format::BGRA8Srgb), "Meshlet forward (generic)"));
    variants_.assign(pipe::forward::variantCount(), pipe::INVALID_PIPELINE);
    if (options_.visibility) {
        if (!options_.meshletObjectStage || options_.meshletTriangleCull || debugView_ != MeshletDebugView::None)
            throw std::runtime_error("Visibility needs the object-stage mesh path without triangle-cull/debug views");
        for (u32 pass = 1; pass <= 2; ++pass)
            (pass == 1 ? visibilityOpaque_ : visibilityAlpha_) = pipelines_.request(visibilityRasterDesc(pass));
    }

    {
        pipe::PipelineDesc d = meshDesc(pipe::forward::genericDesc(rg::Format::BGRA8Srgb), "Meshlet debug");
        d.functions[1] = MESHLET_MESH_DEBUG_FN;
        d.functions[2] = MESHLET_DEBUG_FS;
        debug_ = pipelines_.request(d);
    }
    kCandCount_ = pipelines_.request(kernelDesc(KERNEL_MESHLET_CAND_COUNT));
    kCandScan_  = pipelines_.request(kernelDesc(KERNEL_MESHLET_CAND_SCAN));
    kCandWrite_ = pipelines_.request(kernelDesc(KERNEL_MESHLET_CAND_WRITE));
    kBCount_    = pipelines_.request(kernelDesc(KERNEL_MESHLET_B_COUNT));
    kBScan_     = pipelines_.request(kernelDesc(KERNEL_MESHLET_B_SCAN));
    kBWrite_    = pipelines_.request(kernelDesc(KERNEL_MESHLET_B_WRITE));
    MTL::Device* device = context_.device();
    {
        pipe::PipelineDesc d;
        d.kind      = pipe::PipelineKind::Render;
        d.label     = "Hi-Z view";
        d.functions = {"hiz_view_vs", "hiz_view_fs", ""};
        d.output(0, rg::Format::BGRA8Srgb);
        hizView_      = pipelines_.request(d);
        hizViewTable_ = newTable(device, 1, 1, "Hi-Z view arguments");
        hizViewParams_ = context_.memory().newBuffer(sizeof(GPUHiZParams), MTL::ResourceStorageModeShared,
                                                     MemoryCategory::Other, "Hi-Z view parameters");
    }
    candTable_     = newTable(device, MB_BIND_COUNT, 0, "Meshlet candidates arguments");
    bTable_        = newTable(device, MB_BIND_COUNT, 0, "Meshlet B arguments");
    drawTables_[0] = newTable(device, MR_BIND_COUNT, 1, "Meshlet phase A arguments");
    drawTables_[1] = newTable(device, MR_BIND_COUNT, 1, "Meshlet phase B arguments");
    // The pyramid exists in every mesh-path mode (frustum/off bind it without
    // reading it, so the object shader's texture slot is always valid).
    hizViews_[0] = std::make_unique<HiZBuilder>(context_, pipelines_, hizBackend_);
    hiz_ = hizViews_[0].get();
    LOG_INFO("Mesh path: meshlet cull %s, Hi-Z %s, debug view %s", meshletCullName(options_.meshletCull), hiz_->backendName(),
             meshletDebugViewName(debugView_));
}

MeshRenderer::~MeshRenderer() {
    context_.waitIdle();
    releaseFrames();
    releaseGeometry();
    for (MTL4::ArgumentTable* t : {candTable_, bTable_, drawTables_[0], drawTables_[1], hizViewTable_}) t->release();
    if (tCandTable_) tCandTable_->release(); // F16 ticket 08
    context_.memory().release(hizViewParams_, MemoryCategory::Other);
}

bool MeshRenderer::twoPhase() const { return options_.meshletCull == MeshletCull::TwoPhase; }

MeshletCorruption MeshRenderer::frameCorruption() const {
    return frame_.selfCheck ? options_.debugMeshletsCorrupt : MeshletCorruption::None;
}

void MeshRenderer::requestAllVariants() {
    if (options_.visibility && !pipelines_.harvesting())
        return;
    for (u32 i = 0; i < variants_.size(); ++i) {
        if (variants_[i] == pipe::INVALID_PIPELINE) {
            variants_[i] = pipelines_.request(meshDesc(
                pipe::forward::pipelineDesc(pipe::forward::variantAt(i), rg::Format::BGRA8Srgb, options_.pipelineSalt), "Meshlet forward"));
        }
    }
}

MTL::ComputePipelineState* MeshRenderer::kernel(pipe::PipelineHandle h) const { return pipelines_.compute(h); }

bool MeshRenderer::ready() const {
    for (pipe::PipelineHandle h : {kCandCount_, kCandScan_, kCandWrite_, kBCount_, kBScan_, kBWrite_}) {
        if (!kernel(h)) return false;
    }
    return hiz_->ready() && meshlets_ && frames_[0].candidates;
}

MTL::Buffer* MeshRenderer::privateBuffer(const void* data, size_t size, const char* label) {
    const MeshUpload upload{data, size};
    const size_t capacity = upload.capacity();
    MTL::Buffer* buffer =
        context_.memory().newBuffer(capacity, MTL::ResourceStorageModePrivate, MemoryCategory::Geometry, label);
    const UploadRing::Slice staging = context_.stagingAllocate(capacity);
    upload.stage(staging.cpu);
    context_.enqueueUpload([staging, buffer, capacity](MTL4::ComputeCommandEncoder* enc) {
        enc->copyFromBuffer(staging.buffer, staging.offset, buffer, 0, capacity);
    });
    return buffer;
}

MTL::Buffer* MeshRenderer::sharedBuffer(u64 size, const char* label) {
    MTL::Buffer* b = context_.memory().newBuffer(std::max<u64>(size, 16), MTL::ResourceStorageModeShared,
                                                 MemoryCategory::Scene, label);
    std::memset(b->contents(), 0, b->length());
    return b;
}

void MeshRenderer::releaseGeometry() {
    for (MTL::Buffer** b : {&meshlets_, &meshletVertices_, &meshletTriangles_, &bounds_}) {
        if (*b) context_.memory().release(*b, MemoryCategory::Geometry);
        *b = nullptr;
    }
}

void MeshRenderer::releaseFrames() {
    GpuMemory& m = context_.memory();
    for (FrameSet& f : frames_) {
        for (MTL::Buffer** b : {&f.candidates, &f.bFlags, &f.bList, &f.groupSums, &f.bSums, &f.ranges, &f.args, &f.counters,
                                &f.gate, &f.cullParams, &f.decisions}) {
            if (*b) m.release(*b, MemoryCategory::Scene);
            *b = nullptr;
        }
    }
    for (MTL::Buffer** b : {&check_.history, &check_.current, &check_.next, &check_.depth}) {
        if (*b) m.release(*b, MemoryCategory::Other);
        *b = nullptr;
    }
    releaseTransparentFrames(); // F16 ticket 08
    capacity_ = 0;
    slotCap_  = 0;
}

void MeshRenderer::syncGeometry(const GpuScene& scene) {
    if (scene.geometryVersion() == geometryVersion_) return;
    geometryVersion_ = scene.geometryVersion();
    context_.waitIdle();
    releaseGeometry();
    meshletCount_ = static_cast<u32>(scene.meshlets().size());
    if (scene.meshlets().empty()) return;
    meshlets_         = privateBuffer(scene.meshlets().data(), scene.meshlets().size() * sizeof(GPUMeshlet), "Meshlets");
    meshletVertices_  = privateBuffer(scene.meshletVertices().data(), scene.meshletVertices().size() * sizeof(u32),
                                      "Meshlet vertices");
    meshletTriangles_ = privateBuffer(scene.meshletTriangles().data(), scene.meshletTriangles().size(), "Meshlet triangles");
    bounds_           = privateBuffer(scene.meshletBounds().data(), scene.meshletBounds().size() * sizeof(GPUMeshletBounds),
                                      "Meshlet bounds");
    context_.flushUploads();
    LOG_INFO("Meshlets uploaded: %u meshlets (%s), %zu vertex refs, %zu triangle bytes", meshletCount_,
             meshletOptionsName(scene.meshletOptions()).c_str(), scene.meshletVertices().size(),
             scene.meshletTriangles().size());
}

void MeshRenderer::loadScene(const SceneStore& store, const GpuScene& scene) {
    releaseFrames(); // checks re-created with the next drawable size; released by the switch's collection
    width_ = height_ = 0;
    structureVersion_ = store.structureVersion();
    ensureCapacity(meshletCandidateCapacity(store.buckets(), scene.meshInfos()), store.slotCapacity());
    updateMaskedMaterials(store);
    prewarmAlphaVariants(store.vertexColorInUse(), store.textureTransformInUse()); // F16.43 (G43b review item 4)
}

void MeshRenderer::updateMaskedMaterials(const SceneStore& store) {
    const bool masked = hasMaskedMaterial(store.materials());
    if (masked != maskedMaterials_) {
        maskedMaterials_ = masked;
        ++version_; // the graph declares other passes
    }
}

bool MeshRenderer::unionPipelinesReady(u32 target) {
    // The handle prepareFrame's alphaServed_ block looks up, requested the way it requests it (a frame-time request).  Review round 1
    // (T3): the portable body.
    return union_owners::meshAlphaReady(
        pipelines_, options_.visibility, target, visibilityAlphaVC_, visibilityAlphaTT_,
        [&](bool textureTransform) { return visibilityRasterDesc(2, textureTransform); },
        [](bool vertexColor, bool textureTransform) {
            LOG_INFO("ALPHA-VARIANT %s requested for a held union change (F16.46 WP UNION)",
                     vertexColor ? (textureTransform ? "vertex-colour+texture-transform" : "vertex-colour") : "texture-transform");
        });
}

u32 MeshRenderer::prewarmAlphaVariants(bool vertexColor, bool textureTransform) {
    if (!options_.visibility || (!vertexColor && !textureTransform)) return 0u;
    // The handle the frame's selection (prepareFrame, the alphaServed_ block) looks up, created here as a loading request.
    pipe::PipelineHandle& handle = vertexColor ? visibilityAlphaVC_[textureTransform ? 1u : 0u] : visibilityAlphaTT_;
    if (handle == pipe::INVALID_PIPELINE) {
        const pipe::PipelineDesc desc = visibilityRasterDesc(2, textureTransform);
        handle = pipelines_.request(vertexColor ? pipe::forward::withVertexColor(desc) : desc, true);
    }
    // No timeout, like the transparency passes' requestAll(true) and the other loading prewarms: waitReady returns once the entry has
    // an object or failed.
    const auto start = std::chrono::steady_clock::now();
    pipelines_.waitReady(handle);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const char* twin = vertexColor ? (textureTransform ? "vertex-colour+texture-transform" : "vertex-colour") : "texture-transform";
    if (pipelines_.failed(handle)) {
        // G43b review round 2 item 3: an error, so the run collectors fail the run (the frame keeps the plain alpha pipeline).
        LOG_ERROR("ALPHA-PREWARM %s failed to compile (wait %.3f ms)", twin, ms);
        return 0u;
    }
    LOG_INFO("ALPHA-PREWARM %s final %d wait %.3f ms", twin, pipelines_.isFinal(handle) ? 1 : 0, ms);
    return 1u;
}

void MeshRenderer::ensureCapacity(u64 capacity, u32 slotCount) {
    const u64 cap = options_.visibility
                        ? std::min<u64>(grow(capacity_, std::max<u64>(capacity, 1)), VISIBILITY_CLUSTER_LIMIT / 2)
                        : grow(capacity_, std::max<u64>(capacity, 1));
    const u32 slot = static_cast<u32>(grow(slotCap_, std::max<u32>(slotCount, 1)));
    // These controls empty a list capacity on their own (prepareFrame).
    const bool forced = options_.debugMeshletsCorrupt == MeshletCorruption::Count || options_.debugMeshletsCorrupt == MeshletCorruption::TCount ||
                        options_.debugMeshletsCorrupt == MeshletCorruption::OCount;
    const bool overflow = meshletOverflowPossible(capacity, cap, forced);
    if (overflow != overflowPossible_) {
        overflowPossible_ = overflow;
        ++version_; // the graph declares other passes
    }
    if (cap == capacity_ && slot == slotCap_ && frames_[0].candidates) return;
    // Structure change (never expected in measured frames): new lists, old
    // ones released once the frames in flight are done.
    GpuMemory& m = context_.memory();
    const u64 groups     = (slot + MESHLET_SCAN_GROUP - 1) / MESHLET_SCAN_GROUP;
    const u64 candGroups = (cap + MESHLET_SCAN_GROUP - 1) / MESHLET_SCAN_GROUP;
    for (FrameSet& f : frames_) {
        auto swap = [&](MTL::Buffer*& b, u64 size, const char* label) {
            if (b) m.release(b, MemoryCategory::Scene);
            b = sharedBuffer(size, label);
        };
        if (cap != capacity_ || !f.candidates) {
            swap(f.candidates, cap * sizeof(GPUMeshletCandidate), "Meshlet candidates");
            swap(f.bFlags, cap * sizeof(u32), "Meshlet B flags");
            swap(f.bList, cap * sizeof(GPUMeshletCandidate), "Meshlet B list");
            swap(f.bSums, candGroups * 3 * sizeof(u32), "Meshlet B sums");
            // Bound by every draw, written only on check frames (MESHLET_CULL_RECORD).
            swap(f.decisions, options_.debugMeshlets ? cap * 2 * sizeof(u32) : 0, "Meshlet decisions (self-check)");
        }
        if (slot != slotCap_ || !f.groupSums) swap(f.groupSums, groups * 3 * sizeof(u32), "Meshlet group sums");
        if (!f.ranges) {
            f.ranges     = sharedBuffer(MESHLET_DRAWS * sizeof(GPUMeshletDrawRange), "Meshlet draw ranges");
            f.args       = sharedBuffer(MESHLET_ARGS_WORDS * sizeof(u32), "Meshlet indirect arguments");
            f.counters   = sharedBuffer(sizeof(GPUMeshletCounters), "Meshlet counters");
            f.gate       = sharedBuffer(16, "Meshlet overflow gate");
            f.cullParams = sharedBuffer(sizeof(GPUMeshletCullParams), "Meshlet cull parameters (copy)");
        }
    }
    capacity_ = cap;
    slotCap_  = slot;
    ++version_;
    LOG_INFO("Meshlet lists: capacity %llu candidates, %u slots (%.2f MiB per frame slot)",
             static_cast<unsigned long long>(capacity_), slotCap_,
             static_cast<double>(capacity_ * (2 * sizeof(GPUMeshletCandidate) + sizeof(u32))) / (1 << 20));
}

void MeshRenderer::prepareFrame(const SceneStore& store, const GpuScene& scene, const FrameParams& params) {
    PH_ZONE("Meshlet prepare");
    frame_.slot = params.slot;
    frame_.render = params.size.render;
    frame_.selfCheck = params.selfCheck;
    if (params.viewIndex >= hizViews_.size())
        throw std::invalid_argument("Hi-Z view index outside registry");
    if (!hizViews_[params.viewIndex])
        hizViews_[params.viewIndex] = std::make_unique<HiZBuilder>(context_, pipelines_, hizBackend_);
    hiz_ = hizViews_[params.viewIndex].get();
    if (store.structureVersion() != structureVersion_ || !frames_[0].candidates) {
        structureVersion_ = store.structureVersion();
        ensureCapacity(meshletCandidateCapacity(store.buckets(), scene.meshInfos()), store.slotCapacity());
    }
    if (store.materialsChanged()) updateMaskedMaterials(store);
    prepareTransparentList(params); // F16 ticket 08
    const auto [allocationWidth, allocationHeight] = params.size.backing();
    const bool resized = hiz_->resize(allocationWidth, allocationHeight);
    if (allocationWidth != width_ || allocationHeight != height_) {
        if (options_.debugMeshlets) {
            GpuMemory& m = context_.memory();
            for (MTL::Buffer** b : {&check_.history, &check_.current, &check_.next, &check_.depth}) {
                if (*b) m.release(*b, MemoryCategory::Other);
            }
            const u64 pyramid = std::max<u64>(hiz_->readbackBytes(), 16);
            check_.history = m.newBuffer(pyramid, MTL::ResourceStorageModeShared, MemoryCategory::Other, "Meshlet check history");
            check_.current = m.newBuffer(pyramid, MTL::ResourceStorageModeShared, MemoryCategory::Other, "Meshlet check current");
            check_.next    = m.newBuffer(pyramid, MTL::ResourceStorageModeShared, MemoryCategory::Other, "Meshlet check next");
            check_.depth = m.newBuffer(u64(allocationWidth) * allocationHeight * 4, MTL::ResourceStorageModeShared,
                                       MemoryCategory::Other, "Meshlet check depth");
        }
        width_ = allocationWidth;
        height_ = allocationHeight;
    }
    slotCount_       = store.slotCapacity();
    groups_          = std::max(1u, (slotCount_ + MESHLET_SCAN_GROUP - 1) / MESHLET_SCAN_GROUP);
    candidateGroups_ = static_cast<u32>(std::max<u64>(1, (capacity_ + MESHLET_SCAN_GROUP - 1) / MESHLET_SCAN_GROUP));

    GPUMeshletCullParams p{};
    std::memcpy(p.viewProj, scene_.frameConstantsData().viewProjection, sizeof(p.viewProj));
    std::memcpy(p.prevViewProj, params.history.previousViewProjection.data(), sizeof(p.prevViewProj));
    std::memcpy(p.planes, params.cull.planes, sizeof(p.planes));
    std::memcpy(p.cameraPosition, params.cull.cameraPosition, sizeof(p.cameraPosition));
    p.nearPlane         = params.cull.nearPlane;
    p.viewport[0]       = static_cast<float>(frame_.render.width);
    p.viewport[1]       = static_cast<float>(frame_.render.height);
    p.hizSize[0]        = hiz_->width0();
    p.hizSize[1]        = hiz_->height0();
    p.hizLevels         = hiz_->levels();
    p.slotCount         = slotCount_;
    p.groupCount        = groups_;
    p.candidateCapacity = static_cast<u32>(std::min<u64>(capacity_, 0xFFFFFFFFull));
    p.candidateGroups   = candidateGroups_;
    if (options_.meshletCull != MeshletCull::Off) p.flags |= MESHLET_CULL_FRUSTUM | MESHLET_CULL_CONE;
    if (options_.meshletCull != MeshletCull::Off && options_.meshletMinPixels > 0.0f) {
        p.flags |= MESHLET_CULL_SIZE;
        p.minPixels = options_.meshletMinPixels;
    }
    if (twoPhase()) {
        p.flags |= MESHLET_CULL_OCCLUSION;
        if (params.history.valid && !resized) p.flags |= MESHLET_CULL_HISTORY_VALID;
    }
    if (debugView_ == MeshletDebugView::Cull) p.flags |= MESHLET_CULL_DEBUG_ALL;
    if (frame_.selfCheck) p.flags |= MESHLET_CULL_RECORD;
    const MeshletCorruption corrupt = frameCorruption();
    p.corruptId = corrupt == MeshletCorruption::Id ? 1u : 0u;
    // Count corruption: a capacity one short of this frame's need forces the
    // overflow path (the indexed fallback must still draw the whole frame).
    if (corrupt == MeshletCorruption::Count) p.candidateCapacity = 0;
    // F16 ticket 08: tcount empties only the transparent capacity (the new kernels read corruptId 2; the base ones never run with it).
    if (frame_.transparentList && corrupt == MeshletCorruption::TCount) p.corruptId = MESHLET_CORRUPT_TCOUNT;
    // F16 ticket 11: --debug-transparency-corrupt unsorted keeps the transparent list in slot order (OIT-5's control); only a
    // frame that runs the list carries the bit, so every other frame's parameters are unchanged.
    if (frame_.transparentList && params.transparentUnsorted) p.flags |= MESHLET_CULL_TRANSPARENT_UNSORTED;
    // F16 ticket 12: the per-pass transparent triangle budget (decision 03: the cap minus the particle reservation), written only on a
    // frame that runs the list, so every other frame's parameters are unchanged (read only behind kTransparency).
    if (frame_.transparentList) p.transparentTriangleBudget = transparentTriangleBudget(particleCapacity_);
    // F16 closure (OIT5, review R1): the transparent order ICB's commands of this frame -- the engine's bound of the ordered pairs
    // (transparentOrderBound) clamped to the slots, at most one under --debug-meshlets-corrupt ocount (the detection must fire), written
    // only on a frame that runs the list.  Second review item 1(a): only requestTransparentKernels grows the order ICBs (the load, or
    // the engine's request in the activation accounting of this frame); a frame above them throws instead of allocating unlisted.
    tOrderCommands_ = frame_.transparentList
                          ? transparentOrderFrameCommands(tOrderBound_.frame, slotCount_, corrupt == MeshletCorruption::OCount)
                          : 0u;
    if (tOrderCommands_ > tOrderIcbCap_)
        throw std::logic_error("Transparent order ICB below the frame's commands (F16 closure, review R1)");
    p.transparentOrderCommands = tOrderCommands_;
    // ocount also forces the overflow path (count's capacity 0): the detection control (guard = detection, bound proven).
    if (corrupt == MeshletCorruption::OCount) p.candidateCapacity = 0;
    corruptDepth_ = corrupt == MeshletCorruption::Depth;
    {
        const UploadRing::Slice s = context_.frameUploads().allocate(sizeof(p));
        std::memcpy(s.cpu, &p, sizeof(p));
        params_ = s.gpu;
        std::memcpy(frames_[params.slot].cullParams->contents(), &p, sizeof(p));
    }

    if (options_.visibility) {
        pipeline_ = pipelines_.render(visibilityOpaque_);
        usingFallback_ = false;
        // F15.1 (ticket 22): the alpha test samples the base colour slot through its KHR_texture_transform: a scene with per-slot
        // transforms rasterises its cut-outs with the pipeline that compiles them (requested on first use; the plain one serves
        // until it is final, a transient that --pipeline-sync removes).
        alphaServed_ = visibilityAlpha_;
        // G43b review round 2 item 3: loadScene prewarms the twin of the loaded flags (prewarmAlphaVariants); a material edit that
        // changes them later (textureTransformInUse follows the live materials) requests the new twin here, in the frame the edit lands,
        // and the frames until it is final keep the plain pipeline, counted as fallback draws.
        if (scene_.vertexColorInUse()) {
            // F15 closure (COLOR_0): the alpha test multiplies the vertex colour's alpha; the mesh stage emits it.
            const u32 k = scene_.textureTransformInUse() ? 1u : 0u;
            if (visibilityAlphaVC_[k] == pipe::INVALID_PIPELINE) {
                visibilityAlphaVC_[k] = pipelines_.request(pipe::forward::withVertexColor(visibilityRasterDesc(2, k == 1u)));
                LOG_INFO("ALPHA-VARIANT vertex-colour%s requested at frame time (in-use flags changed after load)", k ? "+texture-transform" : "");
            }
            if (pipelines_.isFinal(visibilityAlphaVC_[k])) alphaServed_ = visibilityAlphaVC_[k];
            else pipelines_.noteFallbackUse("mesh visibility alpha (vertex colour)");
        } else if (scene_.textureTransformInUse()) {
            if (visibilityAlphaTT_ == pipe::INVALID_PIPELINE) {
                visibilityAlphaTT_ = pipelines_.request(visibilityRasterDesc(2, true));
                LOG_INFO("ALPHA-VARIANT texture-transform requested at frame time (in-use flags changed after load)");
            }
            if (pipelines_.isFinal(visibilityAlphaTT_)) alphaServed_ = visibilityAlphaTT_;
            else pipelines_.noteFallbackUse("mesh visibility alpha (texture transform)");
        }
    } else {
        // Pipelines: the forward variant of the frame (SceneRenderer chose it),
        // generic meanwhile; debug views use the debug pipeline.
        const u32 vi = scene_.forwardVariantIndex();
        pipe::PipelineHandle &handle = options_.debugPipelineFallback ? generic_ : variants_[vi];
        if (handle == pipe::INVALID_PIPELINE) {
            handle = pipelines_.request(meshDesc(
                pipe::forward::pipelineDesc(pipe::forward::variantAt(vi), rg::Format::BGRA8Srgb, options_.pipelineSalt),
                "Meshlet forward"));
        }
        const bool debug =
            debugView_ == MeshletDebugView::Meshlets || debugView_ == MeshletDebugView::Cull;
        // F15.1: the scene's feature union specialises the meshlet forward pipeline too.
        const pipe::PipelineHandle served = featurePipelines_.serve(
            pipelines_, options_.debugPipelineFallback ? 1000u : vi, handle, scene_.pipelineFeatureUnion(), [&] {
                return meshDesc(options_.debugPipelineFallback
                                    ? pipe::forward::genericDesc(rg::Format::BGRA8Srgb)
                                    : pipe::forward::pipelineDesc(pipe::forward::variantAt(vi), rg::Format::BGRA8Srgb,
                                                                  options_.pipelineSalt),
                                options_.debugPipelineFallback ? "Meshlet forward (generic)" : "Meshlet forward");
            });
        usingFallback_ = !debug && (options_.debugPipelineFallback || !pipelines_.isFinal(served));
        pipeline_ = pipelines_.render(debug ? debug_ : served);
        if (!pipeline_)
            pipeline_ = pipelines_.render(generic_);
        if (usingFallback_)
            pipelines_.noteFallbackUse("meshlet forward");
    }

    // Draw tables (both phases): forward bindings + meshlet buffers.
    for (u32 ph = 0; ph < 2; ++ph) {
        MTL4::ArgumentTable* t = drawTables_[ph];
        const FrameSet& f      = frames_[params.slot];
        t->setAddress(scene_.frameConstantsAddress(), MR_FRAME);
        if (scene_.vertexBuffer()) t->setAddress(scene_.vertexBuffer()->gpuAddress(), MR_VERTICES);
        t->setAddress(scene_.buffers().instances()->gpuAddress(), MR_INSTANCES);
        t->setAddress(scene_.buffers().materials()->gpuAddress(), MR_MATERIALS);
        t->setAddress(scene_.lightsAddress(), MR_LIGHTS);
        t->setAddress(scene_.textureTableAddress(), MR_TEXTURES);
        if (meshlets_) {
            t->setAddress(meshlets_->gpuAddress(), MR_MESHLETS);
            t->setAddress(meshletVertices_->gpuAddress(), MR_MESHLET_VERTICES);
            t->setAddress(meshletTriangles_->gpuAddress(), MR_MESHLET_TRIANGLES);
            t->setAddress(bounds_->gpuAddress(), MR_BOUNDS);
        }
        t->setAddress(params_, MR_PARAMS);
        t->setAddress((ph == 0 ? f.candidates : f.bList)->gpuAddress(), MR_LIST);
        t->setAddress(f.bFlags->gpuAddress(), MR_B_FLAGS);
        t->setAddress(f.counters->gpuAddress(), MR_COUNTERS);
        t->setAddress(f.decisions->gpuAddress(), MR_DECISIONS);
        // Phase A tests the history (the previous frame's final pyramid);
        // phase B the current pyramid.
        MTL::Texture* tex = ph == 0 ? hiz_->history() : hiz_->current();
        if (tex) t->setTexture(tex->gpuResourceID(), MR_TEX_HIZ);
    }
}

MTL::GPUAddress MeshRenderer::drawGateAddress() const {
    auto* gate = frames_[frame_.slot].gate;
    return gate ? gate->gpuAddress() : 0;
}

void MeshRenderer::bindFrameInputs(const ForwardFrameInputs& inputs) {
    inputs.bindMesh(drawTables_);
}

GPUMeshletCounters MeshRenderer::counters(u32 slot) const {
    GPUMeshletCounters c{};
    if (frames_[slot].counters) std::memcpy(&c, frames_[slot].counters->contents(), sizeof(c));
    return c;
}

// ---- graph ---------------------------------------------------------------------------

rg::BufferRef MeshRenderer::addCandidatePass(rg::RenderGraph& graph) {
    using namespace rg;
    graphFrame_ = graph.importBuffer("Meshlet frame lists", {capacity_ * 20 + 4096}, ImportPerFrame | ImportOutput);
    graph.addPass(
        PASS_MESHLET_CANDIDATES, PassType::Compute,
        [&](PassBuilder& b) {
            b.read(scene_.dataRef(), Usage::ShaderRead, StageDispatch);
            b.read(scene_.frameListsRef(), Usage::ShaderRead, StageDispatch);
            graphFrame_ = b.write(graphFrame_, Usage::ShaderWrite, StageDispatch);
            b.setProfileShaders("meshlet_cand_count,meshlet_cand_scan,meshlet_cand_write");
        },
        [this](PassContext& ctx) { encodeCandidates(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder())); });
    return graphFrame_;
}

rg::TextureRef MeshRenderer::addRasterPasses(rg::RenderGraph& graph, rg::TextureRef& color, u32 width, u32 height) {
    using namespace rg;
    const bool two = twoPhase();
    // Pyramids: persistent imports (the passes use HiZBuilder's textures
    // directly).  The history is read by phase A and rewritten by Hi-Z final:
    // the graph orders the write after every read, and the frame barrier
    // orders frame n+1's read after frame n's write.
    const TextureDesc hizDesc{Format::R32Float, std::max(hiz_->width0(), 1u), std::max(hiz_->height0(), 1u), 1,
                              std::max(hiz_->levels(), 1u)};
    hizHistoryRef_ = graph.importTexture("Hi-Z history", hizDesc, ImportContentsDefined | (two ? ImportOutput : 0u));
    if (two) hizCurrentRef_ = graph.importTexture("Hi-Z current", hizDesc, ImportOutput);
    readbackRef_ = graph.importBuffer("Meshlet check readback", {u64(width) * height * 4 + 3 * hiz_->readbackBytes()},
                                      ImportOutput);
    // Self-check: the history phase A will test against (check frames only).
    if (options_.debugMeshlets) graph.addPass(
        "Meshlet check history", PassType::Blit,
        [&](PassBuilder& b) {
            b.read(hizHistoryRef_, Usage::CopySrc, StageBlit);
            readbackRef_ = b.write(readbackRef_, Usage::CopyDst, StageBlit);
            b.setSideEffect();
        },
        [this](PassContext& ctx) {
            if (frame_.selfCheck) hiz_->encodeReadback(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()), hiz_->history(), check_.history);
        });
    graph.addPass(
        options_.visibility ? "Visibility opaque A" : "Forward", PassType::Raster,
        [&](PassBuilder &b) {
            ClearValue clear;
            clear.color[0] = 0.02f;
            clear.color[1] = 0.025f;
            clear.color[2] = 0.035f;
            clear.color[3] = 1.0f;
            clear.depth    = 0.0f; // reverse-Z: far = 0
            depthRef_      = b.createTexture("Depth", {Format::Depth32Float, width, height});
            if (options_.visibility) {
                color = b.createTexture("Visibility IDs", {Format::R32Uint, width, height});
                clear.color[0] = clear.color[1] = clear.color[2] = clear.color[3] = 0.0f;
            }
            color          = b.writeColor(color, 0, LoadIntent::Clear, clear);
            depthRef_      = b.writeDepth(depthRef_, LoadIntent::Clear, clear);
            b.read(scene_.dataRef(), Usage::ShaderRead, StageVertex | StageFragment | StageObject | StageMesh);
            // F5 ICB (overflow fallback) at the Vertex stage (F5-S5); the mesh
            // draws' arguments and lists at Object|Mesh (F6-S4: Vertex does
            // not order compute-written mesh arguments).
            b.read(scene_.frameListsRef(), Usage::IndirectArgs, StageVertex);
            b.read(graphFrame_, Usage::IndirectArgs, StageObject | StageMesh);
            b.read(hizHistoryRef_, Usage::ShaderRead, StageObject);
            if (two)
                graphFrame_ = b.write(graphFrame_, Usage::ShaderWrite, StageObject); // B flags
            b.setHints(HintGeometryHeavy);
            b.setProfileShaders("meshlet_object,meshlet_mesh,forward_fs");
        },
        [this](PassContext &ctx) {
            encodeRaster(static_cast<MTL4::RenderCommandEncoder *>(ctx.encoder()), MESHLET_PHASE_A);
        });
    const auto addAlpha = [&](u32 phase) {
        if (!options_.visibility || !maskedMaterials_)
            return;
        graph.addPass(
            phase == 0 ? "Visibility alpha A" : "Visibility alpha B", PassType::Raster,
            [&](PassBuilder &b) {
                color = b.writeColor(color, 0, LoadIntent::Preserve);
                depthRef_ = b.writeDepth(depthRef_, LoadIntent::Preserve);
                b.read(scene_.dataRef(), Usage::ShaderRead, StageObject | StageMesh | StageFragment);
                b.read(graphFrame_, Usage::IndirectArgs, StageObject | StageMesh);
                b.read(phase == 0 ? hizHistoryRef_ : hizCurrentRef_, Usage::ShaderRead, StageObject);
                b.setProfileShaders(lightingReceivers_ ?
                    "visibility_object_alpha,visibility_mesh,visibility_alpha_lit_fs" :
                    "visibility_object_alpha,visibility_mesh,visibility_alpha_fs");
            },
            [this, phase](PassContext &ctx) {
                encodeRaster(static_cast<MTL4::RenderCommandEncoder *>(ctx.encoder()), phase, true);
            });
    };
    addAlpha(MESHLET_PHASE_A);
    if (two) {
        graph.addPass(
            PASS_HIZ_A, PassType::Compute,
            [&](PassBuilder& b) {
                b.read(depthRef_, Usage::ShaderRead, StageDispatch);
                hizCurrentRef_ = b.write(hizCurrentRef_, Usage::ShaderWrite, StageDispatch);
                b.setProfileShaders("hiz_level0,hiz_reduce_simd,hiz_reduce_sampler");
            },
            [this](PassContext& ctx) {
                hiz_->encode(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),
                             static_cast<MTL::Texture*>(ctx.texture(depthRef_)), hiz_->current(), 0);
                scene_.countCommands(hiz_->commandCount());
            });
        graph.addPass(
            PASS_MESHLET_B, PassType::Compute,
            [&](PassBuilder& b) {
                b.read(graphFrame_, Usage::ShaderRead, StageDispatch);
                graphFrame_ = b.write(graphFrame_, Usage::ShaderWrite, StageDispatch);
                b.setProfileShaders("meshlet_b_count,meshlet_b_scan,meshlet_b_write");
            },
            [this](PassContext& ctx) { encodePhaseB(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder())); });
        graph.addPass(
            options_.visibility ? "Visibility opaque B" : PASS_FORWARD_B, PassType::Raster,
            [&](PassBuilder &b) {
                color     = b.writeColor(color, 0, LoadIntent::Preserve);
                depthRef_ = b.writeDepth(depthRef_, LoadIntent::Preserve);
                b.read(scene_.dataRef(), Usage::ShaderRead, StageFragment | StageObject | StageMesh);
                b.read(graphFrame_, Usage::IndirectArgs, StageObject | StageMesh);
                b.read(hizCurrentRef_, Usage::ShaderRead, StageObject);
                b.setHints(HintGeometryHeavy);
                b.setProfileShaders("meshlet_object,meshlet_mesh,forward_fs");
            },
            [this](PassContext &ctx) {
                encodeRaster(static_cast<MTL4::RenderCommandEncoder *>(ctx.encoder()), MESHLET_PHASE_B);
            });
        addAlpha(MESHLET_PHASE_B);
        graph.addPass(
            PASS_HIZ_FINAL, PassType::Compute,
            [&](PassBuilder& b) {
                b.read(depthRef_, Usage::ShaderRead, StageDispatch);
                hizHistoryRef_ = b.write(hizHistoryRef_, Usage::ShaderWrite, StageDispatch);
                b.setProfileShaders("hiz_level0,hiz_reduce_simd,hiz_reduce_sampler");
            },
            [this](PassContext& ctx) {
                hiz_->encode(static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder()),
                             static_cast<MTL::Texture*>(ctx.texture(depthRef_)), hiz_->history(), 1, corruptDepth_);
                scene_.countCommands(hiz_->commandCount());
            });
    }
    // F6.7 --debug-view hiz: the new history pyramid (final depth), one level.
    if (two && debugView_ == MeshletDebugView::HiZ) {
        graph.addPass(
            "Hi-Z view", PassType::Raster,
            [&](PassBuilder& b) {
                color = b.writeColor(color, 0, LoadIntent::Preserve);
                b.read(hizHistoryRef_, Usage::ShaderRead, StageFragment);
                b.setProfileShaders("hiz_view_vs,hiz_view_fs");
            },
            [this](PassContext& ctx) {
                auto* enc = static_cast<MTL4::RenderCommandEncoder*>(ctx.encoder());
                MTL::RenderPipelineState* pso = pipelines_.render(hizView_);
                if (!pso || !hiz_->history()) return;
                GPUHiZParams p{{width_, height_}, {hiz_->width0(), hiz_->height0()}, options_.debugHiZLevel, hiz_->levels(), {0, 0}};
                std::memcpy(hizViewParams_->contents(), &p, sizeof(p));
                hizViewTable_->setAddress(hizViewParams_->gpuAddress(), 0);
                hizViewTable_->setTexture(hiz_->history()->gpuResourceID(), 0);
                enc->setRenderPipelineState(pso);
                enc->setArgumentTable(hizViewTable_, MTL::RenderStageFragment);
                enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
                scene_.countCommands(3);
            });
    } else if (debugView_ == MeshletDebugView::HiZ) {
        LOG_WARN("--debug-view hiz needs --meshlet-cull two-phase (no pyramid otherwise)");
    }
    // Self-check: the final depth and the pyramids, copied only on check frames.
    if (options_.debugMeshlets) graph.addPass(
        "Meshlet check readback", PassType::Blit,
        [&](PassBuilder& b) {
            b.read(depthRef_, Usage::CopySrc, StageBlit);
            if (two) {
                b.read(hizCurrentRef_, Usage::CopySrc, StageBlit);
                b.read(hizHistoryRef_, Usage::CopySrc, StageBlit);
            }
            readbackRef_ = b.write(readbackRef_, Usage::CopyDst, StageBlit);
            b.setSideEffect();
        },
        [this, two](PassContext& ctx) {
            if (!frame_.selfCheck || !check_.depth) return;
            auto* enc = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
            enc->copyFromTexture(static_cast<MTL::Texture*>(ctx.texture(depthRef_)), 0, 0, MTL::Origin::Make(0, 0, 0),
                                 MTL::Size::Make(width_, height_, 1), check_.depth, 0, u64(width_) * 4,
                                 u64(width_) * height_ * 4);
            if (two) {
                hiz_->encodeReadback(enc, hiz_->current(), check_.current);
                hiz_->encodeReadback(enc, hiz_->history(), check_.next);
            }
        });
    return depthRef_;
}


// ---- encoding --------------------------------------------------------------------------

void MeshRenderer::encodeCandidates(MTL4::ComputeCommandEncoder* enc) const {
    PH_ZONE("Meshlet candidates encode");
    if (!ready() || !scene_.kernelsReady()) return;
    if (frame_.transparentList) { // F16 ticket 08: the transparent kernels replace the base three in this pass
        encodeTransparentCandidates(enc);
        return;
    }
    MTL4::ArgumentTable* t = candTable_;
    const FrameSet& f      = frames_[frame_.slot];
    const auto& sf         = scene_.buffers().frame(frame_.slot);
    t->setAddress(params_, MB_PARAMS);
    t->setAddress(scene_.buffers().instances()->gpuAddress(), MB_INSTANCES);
    t->setAddress(scene_.meshBuffer() ? scene_.meshBuffer()->gpuAddress() : params_, MB_MESHES);
    t->setAddress(scene_.buffers().materials()->gpuAddress(), MB_MATERIALS);
    t->setAddress(sf.flags->gpuAddress(), MB_SCENE_FLAGS);
    t->setAddress(f.groupSums->gpuAddress(), MB_GROUP_SUMS);
    t->setAddress(f.ranges->gpuAddress(), MB_RANGES);
    t->setAddress(f.args->gpuAddress(), MB_ARGS);
    t->setAddress(f.counters->gpuAddress(), MB_COUNTERS);
    t->setAddress(f.gate->gpuAddress(), MB_GATE);
    t->setAddress(f.candidates->gpuAddress(), MB_CANDIDATES);
    t->setAddress(f.bFlags->gpuAddress(), MB_B_FLAGS);
    t->setAddress(f.bSums->gpuAddress(), MB_B_SUMS);
    t->setAddress(f.bList->gpuAddress(), MB_B_LIST);
    const MTL::Size group = MTL::Size::Make(MESHLET_SCAN_GROUP, 1, 1);
    // The counters are cleared here (the frame's first meshlet pass): a fill
    // in the same encoder, ordered before the kernels by the barrier.
    enc->fillBuffer(f.counters, NS::Range::Make(0, sizeof(GPUMeshletCounters)), 0);
    enc->barrierAfterEncoderStages(MTL::StageBlit, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->setComputePipelineState(kernel(kCandCount_));
    enc->setArgumentTable(t);
    enc->dispatchThreadgroups(MTL::Size::Make(groups_, 1, 1), group);
    dispatchBarrier(enc);
    enc->setComputePipelineState(kernel(kCandScan_));
    enc->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), group);
    dispatchBarrier(enc);
    enc->setComputePipelineState(kernel(kCandWrite_));
    enc->dispatchThreadgroups(MTL::Size::Make(groups_, 1, 1), group);
    scene_.countCommands(12);
}

void MeshRenderer::encodePhaseB(MTL4::ComputeCommandEncoder* enc) const {
    PH_ZONE("Meshlet B encode");
    if (!ready()) return;
    MTL4::ArgumentTable* t = bTable_;
    const FrameSet& f      = frames_[frame_.slot];
    t->setAddress(params_, MB_PARAMS);
    t->setAddress(f.ranges->gpuAddress(), MB_RANGES);
    t->setAddress(f.args->gpuAddress(), MB_ARGS);
    t->setAddress(f.candidates->gpuAddress(), MB_CANDIDATES);
    t->setAddress(f.bFlags->gpuAddress(), MB_B_FLAGS);
    t->setAddress(f.bSums->gpuAddress(), MB_B_SUMS);
    t->setAddress(f.bList->gpuAddress(), MB_B_LIST);
    const MTL::Size group = MTL::Size::Make(MESHLET_SCAN_GROUP, 1, 1);
    enc->setComputePipelineState(kernel(kBCount_));
    enc->setArgumentTable(t);
    enc->dispatchThreadgroups(MTL::Size::Make(candidateGroups_, 1, 1), group);
    dispatchBarrier(enc);
    enc->setComputePipelineState(kernel(kBScan_));
    enc->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), group);
    dispatchBarrier(enc);
    enc->setComputePipelineState(kernel(kBWrite_));
    enc->dispatchThreadgroups(MTL::Size::Make(candidateGroups_, 1, 1), group);
    scene_.countCommands(10);
}

void MeshRenderer::encodeRaster(MTL4::RenderCommandEncoder *enc, u32 phase, bool alpha) const {
    PH_ZONE("Meshlet raster encode");
    if (!ready() || !pipeline_) return;
    const FrameSet& f      = frames_[frame_.slot];
    MTL4::ArgumentTable* t = drawTables_[phase];
    u32 n = 0;
    // Fused render groups share the encoder: the tracker skips a state the encoder already holds (tickets 20/22).
    if (metal_state::setDepthStencil(enc, scene_.depthState())) ++n;
    if (metal_state::setViewport(
            enc, MTL::Viewport{0.0, 0.0, static_cast<double>(frame_.render.width), static_cast<double>(frame_.render.height), 0.0, 1.0}))
        ++n;
    // Cull state per class, tracked from Metal's defaults (clockwise, none):
    // validation rejects redundant changes (as SceneRenderer::encodeForward).
    MTL::Winding winding   = MTL::WindingClockwise;
    MTL::CullMode cullMode = MTL::CullModeNone;
    const auto setState = [&](MTL::Winding w, MTL::CullMode c) {
        if (w != winding) {
            enc->setFrontFacingWinding(winding = w);
            ++n;
        }
        if (c != cullMode) {
            enc->setCullMode(cullMode = c);
            ++n;
        }
    };
    const MTL::Size objectGroup = MTL::Size::Make(MESHLET_OBJECT_GROUP, 1, 1);
    const MTL::Size meshGroup   = MTL::Size::Make(MESHLET_MESH_GROUP, 1, 1);
    bool meshState = false; // the mesh pipeline + table are bound (the fallback rebinds the forward ones)
    for (u32 c = 0; c < SCENE_CULL_CLASSES; ++c) {
        switch (static_cast<CullClass>(c)) {
        case CullClass::Back:         setState(MTL::WindingCounterClockwise, MTL::CullModeBack); break;
        case CullClass::BackMirrored: setState(MTL::WindingCounterClockwise, MTL::CullModeFront); break;
        case CullClass::None:         setState(MTL::WindingCounterClockwise, MTL::CullModeNone); break;
        }
        const u32 draw = phase * SCENE_CULL_CLASSES + c;
        if (!meshState) {
            enc->setRenderPipelineState(alpha ? pipelines_.render(alphaServed_) : pipeline_);
            ++n;
        }
        t->setAddress(f.ranges->gpuAddress() + draw * sizeof(GPUMeshletDrawRange), MR_RANGE);
        enc->setArgumentTable(t, MTL::RenderStageObject | MTL::RenderStageMesh | MTL::RenderStageFragment);
        if (options_.meshletObjectStage) {
            enc->drawMeshThreadgroups(f.args->gpuAddress() + draw * 3 * sizeof(u32), objectGroup, meshGroup);
        } else {
            enc->drawMeshThreadgroups(f.args->gpuAddress() + (MESHLET_ARGS_DIRECT + c * 3) * sizeof(u32),
                                      MTL::Size::Make(0, 0, 0), meshGroup);
        }
        n += 2;
        meshState = true;
        // Phase A: the class's F5 ICB range (empty unless the candidates overflowed).
        if (phase == MESHLET_PHASE_A && !options_.visibility) {
            const u32 fallback = scene_.encodeFallbackClass(enc, c);
            n += fallback;
            if (fallback) meshState = false;
        }
    }
    // Later passes fused into this render encoder start from the default state.
    setState(MTL::WindingClockwise, MTL::CullModeNone);
    scene_.countCommands(n);
}

} // namespace phosphor
