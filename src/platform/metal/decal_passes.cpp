#include "platform/metal/decal_passes.h"

#include "core/log.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/metal_graph_executor.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/scene_renderer.h"
#include "renderer/decal_layout.h"
#include "renderer/scene_store.h"
#include "renderer/transform_reference.h"
#include "rendergraph/pass_context.h"
#include "scene/ecs.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

namespace phosphor {

namespace {

void dispatchBarrier(MTL4::ComputeCommandEncoder* encoder) {
    encoder->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
}

// F16 ticket 41: whether the uploaded rows (at most DECAL_MAX) hold an attached one.
bool hasAttachedRow(std::span<const GPUDecal> rows) {
    return std::any_of(rows.begin(), rows.end(), [](const GPUDecal& r) { return (r.flags & DECAL_FLAG_ATTACHED) != 0u; });
}

} // namespace

DecalPasses::DecalPasses(MetalContext& context, PipelineCache& pipelines, SceneRenderer& scene, const Config& config)
    : context_(context), pipelines_(pipelines), scene_(scene), config_(config) {
    table_.creationOrderControl = config_.creationOrder; // F16 ticket 41
}

DecalPasses::~DecalPasses() {
    context_.waitIdle();
    release();
}

void DecalPasses::release() {
    for (MTL4::ArgumentTable*& t : tables_) {
        if (t) t->release();
        t = nullptr;
    }
    for (MTL::Buffer*& b : rects_) context_.memory().release(b, MemoryCategory::Other);
    for (MTL::Buffer*& b : counters_) context_.memory().release(b, MemoryCategory::Other);
    for (MTL::Buffer*& b : masks_) context_.memory().release(b, MemoryCategory::Other);
    for (MTL::Buffer*& b : readback_) context_.memory().release(b, MemoryCategory::Other);
    rects_ = counters_ = masks_ = readback_ = {};
    active_ = false;
    buffersAllocated_ = false;
    for (MTL4::ArgumentTable*& t : rowTables_) { // F16 ticket 41
        if (t) t->release();
        t = nullptr;
    }
    for (MTL::Buffer*& b : resolved_) context_.memory().release(b, MemoryCategory::Other);
    for (MTL::Buffer*& b : rowsReadback_) context_.memory().release(b, MemoryCategory::Other);
    resolved_ = rowsReadback_ = {};
    rowsActive_ = false;
}

MTL::Buffer* DecalPasses::newBuffer(u64 bytes, MTL::ResourceOptions options, const char* label) {
    MTL::Buffer* b = context_.memory().newBuffer(std::max<u64>(bytes, 16), options, MemoryCategory::Other, label);
    if (!b) throw std::runtime_error(std::string("Decal buffer allocation failed: ") + label);
    return b;
}

// The mask buffers (and the readback of `--debug-decals`) hold `words` words per frame slot; the old ones are released after the frames
// in flight complete.  Used by the activation and by a growth of the backing.
void DecalPasses::allocateMasks(u32 words) {
    const DecalReadbackLayout layout = decalReadbackLayout(words);
    for (u32 slot = 0; slot < METAL_FRAMES_IN_FLIGHT; ++slot) {
        context_.memory().release(masks_[slot], MemoryCategory::Other);
        context_.memory().release(readback_[slot], MemoryCategory::Other);
        masks_[slot] = newBuffer(static_cast<u64>(words) * 4u, MTL::ResourceStorageModePrivate, "Decal tile masks");
        readback_[slot] = config_.debugDecals > 0 ? newBuffer(layout.bytes, MTL::ResourceStorageModeShared, "Decal mask readback") : nullptr;
    }
    state_.setCapacity(words);
}

// The per-slot buffers of the module, through GpuMemory only: the tile rectangles, the counters and the masks (and the `--debug-decals`
// readback).  Called once, by a reservation at scene load or by the activation.
void DecalPasses::allocateBuffers(u32 allocationWidth, u32 allocationHeight) {
    if (buffersAllocated_) return;
    for (u32 slot = 0; slot < METAL_FRAMES_IN_FLIGHT; ++slot) {
        rects_[slot] = newBuffer(static_cast<u64>(DECAL_MAX) * sizeof(DecalTileRect), MTL::ResourceStorageModePrivate, "Decal tile rects");
        counters_[slot] = newBuffer(static_cast<u64>(DECAL_COUNTER_WORDS) * 4u, MTL::ResourceStorageModeShared, "Decal counters");
        std::memset(counters_[slot]->contents(), 0, counters_[slot]->length());
    }
    allocateMasks(decalMaskWords(allocationWidth, allocationHeight));
    buffersAllocated_ = true;
}

// F16 closure (rule O7): at scene load, for a scene whose decals appear later.  The mask capacity moves from 0 to the allocation size here
// (DecalPassState::setCapacity: version() +1, before the first frame builds a graph key); allocationEvents() does not move: the load is not
// a run-time event, the activation at the first row is.
void DecalPasses::reserve(u32 allocationWidth, u32 allocationHeight) { allocateBuffers(allocationWidth, allocationHeight); }

// First row: the argument tables and the two pipeline requests (after PipelineCache::startupDone: waitAllReady never waits for them), and
// the buffers unless a reservation already made them.  Always a counted structure change (allocationEvents() +1, the contract of ticket 37:
// the first activation is counted), with or without an allocation: a reserved activation allocates no buffer.  version() does not move
// here when the buffers were reserved (the capacity is already set); it moves when present() flips.
void DecalPasses::activate(u32 allocationWidth, u32 allocationHeight) {
    if (active_) return;
    for (MTL4::ArgumentTable*& t : tables_) t = lighting::table(context_, DK_BUFFER_BIND_COUNT, 1);
    rectsPipeline_ = pipelines_.request(lighting::kernel("decal_rects"));
    maskPipeline_ = pipelines_.request(lighting::kernel("decal_tile_mask"));
    readiness_ = {rectsPipeline_, maskPipeline_};
    allocateBuffers(allocationWidth, allocationHeight);
    active_ = true;
    ++allocationEvents_;
}

// F16 ticket 41: the first attached row: the "Decal rows" kernel request (it joins the readiness list) and the per-slot resolved rows.  A counted
// structure change.  Called after activate (attached rows imply rows).
void DecalPasses::activateRows() {
    if (rowsActive_) return;
    for (MTL4::ArgumentTable*& t : rowTables_) t = lighting::table(context_, DR_BUFFER_BIND_COUNT, 1);
    rowsPipeline_ = pipelines_.request(lighting::kernel("decal_rows_resolve"));
    readiness_.push_back(rowsPipeline_);
    for (u32 slot = 0; slot < METAL_FRAMES_IN_FLIGHT; ++slot) {
        resolved_[slot] = newBuffer(static_cast<u64>(DECAL_MAX) * sizeof(GPUDecal), MTL::ResourceStorageModePrivate, "Decal rows (resolved)");
        if (config_.debugDecals > 0)
            rowsReadback_[slot] = newBuffer(static_cast<u64>(DECAL_MAX) * sizeof(GPUDecal), MTL::ResourceStorageModeShared, "Decal rows readback");
    }
    rowsActive_ = true;
    ++allocationEvents_;
}

bool DecalPasses::ready() const {
    if (!active_) return false;
    for (const pipe::PipelineHandle h : readiness_)
        if (h == pipe::INVALID_PIPELINE || !pipelines_.isFinal(h)) return false;
    return true;
}

void DecalPasses::setSitesReady(bool ready, const char* unsupported) {
    sitesReady_ = ready;
    if (unsupported && !unsupportedWarned_) {
        unsupportedWarned_ = true;
        LOG_WARN("Decals not applied: %s (ticket 38b2); the frames count in decals.deferred_frames_total", unsupported);
    }
}

void DecalPasses::loadScene(const ECS& ecs, const SceneStore& store, u32 allocationWidth, u32 allocationHeight) {
    stale_.reset();
    state_.reset();
    records_ = {};
    tilesTouchedLast_ = 0;
    frameAddress_ = 0;
    table_.dropped = 0; // the excess warning is per scene
    extractDecals(ecs, store, table_);
    if (!table_.rows.empty()) activate(allocationWidth, allocationHeight);
    if (table_.attached > 0) activateRows(); // F16 ticket 41
}

void DecalPasses::sync(const ECS& ecs, const SceneStore& store, u32 allocationWidth, u32 allocationHeight) {
    if (config_.stale) stale_.remember(table_.rows); // F16 ticket 42: the table of the previous frame, before it is rebuilt
    extractDecals(ecs, store, table_);
    if (!active_ && !table_.rows.empty()) activate(allocationWidth, allocationHeight);
    if (table_.attached > 0) activateRows(); // F16 ticket 41
}

void DecalPasses::prepareFrame(u32 slot, const FrameConstants& constants, float nearPlane, u32 renderWidth, u32 renderHeight,
                               u32 backingWidth, u32 backingHeight, float mipBias) {
    records_[slot] = {};
    frameAddress_ = 0;
    frameSlot_ = slot;
    countLast_ = table_.rows.size();
    droppedLast_ = table_.dropped;
    rejectedLast_ = table_.rejected;
    if (!active_) {
        state_.update(0, false);
        state_.setRowsPresent(false); // F16 ticket 41
        return;
    }
    // Growth (never a shrink): a drawable or render size beyond the capacity of the mask buffers.
    if (decalMaskWords(backingWidth, backingHeight) > state_.capacityWords()) {
        allocateMasks(decalMaskWords(backingWidth, backingHeight));
        ++allocationEvents_;
    }
    state_.update(static_cast<u32>(table_.rows.size()), ready() && sitesReady_);
    state_.setRowsPresent(state_.present() && hasAttachedRow(uploadedRows())); // F16 ticket 41 (R9: the rows the frame uploads decide)
    if (!state_.present()) return;
    if (decalMaskWords(renderWidth, renderHeight) > state_.capacityWords())
        throw std::logic_error("Decal tile mask: the render area exceeds the capacity of the mask buffers");

    // The slot's previous frame has completed (MetalContext::beginFrame) and its counter was consumed.
    std::memset(counters_[slot]->contents(), 0, counters_[slot]->length());
    // F16 ticket 42: the previous frame's table with --debug-decals-corrupt stale.
    const std::span<const GPUDecal> rows = uploadedRows();
    const u64 rowBytes = static_cast<u64>(rows.size()) * sizeof(GPUDecal);
    auto slice = context_.frameUploads().allocate(std::max<u64>(16, rowBytes));
    std::memcpy(slice.cpu, rows.data(), static_cast<size_t>(rowBytes));

    rowsUploadAddress_ = slice.gpu; // F16 ticket 41

    DecalFrameInputs in;
    in.rowsAddress  = state_.rowsPresent() ? resolved_[slot]->gpuAddress() : slice.gpu;
    in.masksAddress = masks_[slot]->gpuAddress();
    in.count        = static_cast<u32>(rows.size());
    in.width        = renderWidth;
    in.height       = renderHeight;
    in.mipBias      = mipBias;
    in.corruptMask  = config_.corruptMask;
    in.historyKey   = config_.historyKey; // F16 ticket 42
    in.slotTest     = state_.rowsPresent() && !config_.noSlotTest; // F16 ticket 41: the uploaded rows have an attached row
    std::copy(std::begin(constants.viewProjection), std::end(constants.viewProjection), in.viewProjection.begin());
    frameAddress_ = lighting::upload(context_, decalFrameBlock(in));

    SlotRecord& rec = records_[slot];
    rec.prepared      = true;
    rec.width         = renderWidth;
    rec.height        = renderHeight;
    rec.viewProjection = in.viewProjection;
    rec.eye           = {constants.cameraPosition[0], constants.cameraPosition[1], constants.cameraPosition[2]};
    rec.nearPlane     = nearPlane;
    rec.rows          = state_.rowsPresent(); // F16 ticket 41
}

MTL::ComputePipelineState* DecalPasses::kernelState(pipe::PipelineHandle handle, u32 group, const char* name) const {
    MTL::ComputePipelineState* pso = pipelines_.compute(handle);
    if (!pso) throw std::logic_error(std::string("Decal tile mask: no pipeline for ") + name);
    if (pso->maxTotalThreadsPerThreadgroup() < group)
        throw std::logic_error(std::string("Decal tile mask: ") + name + " allows fewer threads per threadgroup than " + std::to_string(group));
    return pso;
}

void DecalPasses::addToGraph(rg::RenderGraph& graph) {
    if (!state_.present()) return;
    DecalGraphShape shape;
    shape.present       = true;
    shape.snapshot      = config_.debugDecals > 0;
    shape.maskBytes     = masks_[0]->length();
    shape.rectBytes     = rects_[0]->length();
    shape.counterBytes  = counters_[0]->length();
    shape.readbackBytes = shape.snapshot ? readback_[0]->length() : 0;
    shape.rows              = state_.rowsPresent(); // F16 ticket 41
    shape.resolvedBytes     = shape.rows ? resolved_[0]->length() : 0;
    shape.rowsReadbackBytes = shape.rows && shape.snapshot ? rowsReadback_[0]->length() : 0;
    shape.sceneData         = scene_.dataRef();
    const DecalGraphRefs refs = addDecalMaskPasses(
        graph, shape, [this](rg::PassContext& ctx) { encodeMask(ctx); }, [this](rg::PassContext& ctx) { encodeSnapshot(ctx); },
        [this](rg::PassContext& ctx) { encodeRows(ctx); });
    masksRef_    = refs.masks;
    rectsRef_    = refs.rects;
    countersRef_ = refs.counters;
    readbackRef_ = refs.readback;
    resolvedRef_     = refs.resolved;     // F16 ticket 41
    rowsReadbackRef_ = refs.rowsReadback;
}

void DecalPasses::bindFrame(MetalGraphExecutor& executor) {
    if (!state_.present()) return;
    executor.bindBuffer(masksRef_, masks_[frameSlot_]);
    executor.bindBuffer(rectsRef_, rects_[frameSlot_]);
    executor.bindBuffer(countersRef_, counters_[frameSlot_]);
    if (readbackRef_.valid()) executor.bindBuffer(readbackRef_, readback_[frameSlot_]);
    if (resolvedRef_.valid()) executor.bindBuffer(resolvedRef_, resolved_[frameSlot_]); // F16 ticket 41
    if (rowsReadbackRef_.valid()) executor.bindBuffer(rowsReadbackRef_, rowsReadback_[frameSlot_]);
}

// F16 ticket 41: the "Decal rows" pass: one dispatch of DECAL_ROWS_GROUP threads (never compute() on a non-final handle: the pass exists only
// while ready()).
void DecalPasses::encodeRows(rg::PassContext& ctx) {
    auto* encoder = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
    MTL::ComputePipelineState* rowsState = kernelState(rowsPipeline_, DECAL_ROWS_GROUP, "decal_rows_resolve");
    MTL4::ArgumentTable* t = rowTables_[frameSlot_];
    t->setAddress(frameAddress_, DR_FRAME);
    t->setAddress(rowsUploadAddress_, DR_UPLOAD);
    t->setAddress(scene_.buffers().instances()->gpuAddress(), DR_INSTANCES);
    t->setAddress(resolved_[frameSlot_]->gpuAddress(), DR_RESOLVED);
    t->setAddress(counters_[frameSlot_]->gpuAddress(), DR_COUNTERS);
    encoder->setArgumentTable(t);
    encoder->setComputePipelineState(rowsState);
    encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), MTL::Size::Make(DECAL_ROWS_GROUP, 1, 1));
}

void DecalPasses::encodeMask(rg::PassContext& ctx) {
    auto* encoder = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
    MTL::ComputePipelineState* rectsState = kernelState(rectsPipeline_, DECAL_RECTS_GROUP, "decal_rects");
    MTL::ComputePipelineState* maskState = kernelState(maskPipeline_, DECAL_MASK_GROUP_X * DECAL_MASK_GROUP_Y, "decal_tile_mask");

    const SlotRecord& rec = records_[frameSlot_];
    const u32 tilesX = (rec.width + DECAL_TILE - 1u) / DECAL_TILE;
    const u32 tilesY = (rec.height + DECAL_TILE - 1u) / DECAL_TILE;

    MTL4::ArgumentTable* t = tables_[frameSlot_];
    t->setAddress(frameAddress_, DK_FRAME);
    t->setAddress(scene_.frameConstantsAddress(), DK_FRAME_CONSTANTS);
    t->setAddress(rects_[frameSlot_]->gpuAddress(), DK_RECTS);
    t->setAddress(masks_[frameSlot_]->gpuAddress(), DK_MASKS);
    t->setAddress(counters_[frameSlot_]->gpuAddress(), DK_COUNTERS);
    encoder->setArgumentTable(t);

    encoder->setComputePipelineState(rectsState);
    encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), MTL::Size::Make(DECAL_RECTS_GROUP, 1, 1));
    dispatchBarrier(encoder);
    encoder->setComputePipelineState(maskState);
    encoder->dispatchThreadgroups(MTL::Size::Make((tilesX + DECAL_MASK_GROUP_X - 1u) / DECAL_MASK_GROUP_X,
                                                  (tilesY + DECAL_MASK_GROUP_Y - 1u) / DECAL_MASK_GROUP_Y, 1),
                                  MTL::Size::Make(DECAL_MASK_GROUP_X, DECAL_MASK_GROUP_Y, 1));
    records_[frameSlot_].encoded = true;
}

void DecalPasses::encodeSnapshot(rg::PassContext& ctx) {
    auto* encoder = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
    SlotRecord& rec = records_[frameSlot_];
    const DecalReadbackLayout layout = decalReadbackLayout(state_.capacityWords());
    encoder->copyFromBuffer(masks_[frameSlot_], 0, readback_[frameSlot_], layout.masksOffset, static_cast<u64>(decalMaskWords(rec.width, rec.height)) * 4u);
    encoder->copyFromBuffer(rects_[frameSlot_], 0, readback_[frameSlot_], layout.rectsOffset, static_cast<u64>(DECAL_MAX) * sizeof(DecalTileRect));
    encoder->copyFromBuffer(counters_[frameSlot_], 0, readback_[frameSlot_], layout.counterOffset, static_cast<u64>(DECAL_COUNTER_WORDS) * 4u);
    rec.snapshot = true;
    if (rec.rows && rowsReadback_[frameSlot_]) { // F16 ticket 41
        encoder->copyFromBuffer(resolved_[frameSlot_], 0, rowsReadback_[frameSlot_], 0, static_cast<u64>(DECAL_MAX) * sizeof(GPUDecal));
        rec.rowsSnapshot = true;
    }
}

void DecalPasses::consume(u32 slot, bool meshletOverflow) {
    if (!active_ || slot >= counters_.size()) return;
    if (!records_[slot].encoded) {
        tilesTouchedLast_ = 0;
        return;
    }
    tilesTouchedLast_ = static_cast<const u32*>(counters_[slot]->contents())[DECAL_COUNTER_TILES];
    if (meshletOverflow) ++unappliedOverflowFrames_;
}

bool DecalPasses::snapshotEncoded(u32 slot) const { return slot < records_.size() && records_[slot].snapshot; }

DecalCheckResult DecalPasses::check(u32 slot) {
    if (slot != frameSlot_ || !snapshotEncoded(slot) || !readback_[slot]) throw std::logic_error("Decal check: the slot has no snapshot");
    const SlotRecord& rec = records_[slot];
    const DecalReadbackLayout layout = decalReadbackLayout(state_.capacityWords());
    const u8* base = static_cast<const u8*>(readback_[slot]->contents());
    DecalCheckInput in;
    in.rows           = uploadedRows(); // F16 ticket 42: the rows the masks were built from
    if (rec.rowsSnapshot) // F16 ticket 41: with the rows pass the masks were built from the resolved rows
        in.rows = std::span<const GPUDecal>(static_cast<const GPUDecal*>(rowsReadback_[slot]->contents()), uploadedRows().size());
    in.viewProjection = rec.viewProjection;
    in.eye            = rec.eye;
    in.nearPlane      = rec.nearPlane;
    in.width          = rec.width;
    in.height         = rec.height;
    in.masks          = std::span<const u32>(reinterpret_cast<const u32*>(base + layout.masksOffset), decalMaskWords(rec.width, rec.height));
    in.counter        = reinterpret_cast<const u32*>(base + layout.counterOffset)[DECAL_COUNTER_TILES];
    const DecalCheckResult result = checkDecalMasks(in);
    ++checks_;
    if (!result.pass()) ++checkFailures_;
    return result;
}

bool DecalPasses::rowsSnapshotEncoded(u32 slot) const { return slot < records_.size() && records_[slot].rowsSnapshot; }

DecalRowsCheck DecalPasses::checkRows(u32 slot, const SceneStore& store, const float* motionSinCos) {
    if (slot != frameSlot_ || !rowsSnapshotEncoded(slot) || !rowsReadback_[slot] || !readback_[slot])
        throw std::logic_error("Decal rows check: the slot has no rows snapshot");
    std::vector<float> worlds;
    referenceWorlds(store, motionSinCos, worlds);
    const DecalReadbackLayout layout = decalReadbackLayout(state_.capacityWords());
    const u8* base = static_cast<const u8*>(readback_[slot]->contents());
    const u32 counter = reinterpret_cast<const u32*>(base + layout.counterOffset)[DECAL_COUNTER_ROWS_REJECTED];
    const std::span<const GPUDecal> uploaded = uploadedRows();
    const std::span<const GPUDecal> resolved(static_cast<const GPUDecal*>(rowsReadback_[slot]->contents()), uploaded.size());
    const DecalRowsCheck result = checkDecalRows(uploaded, resolved, store.instances(), worlds, counter);
    ++checks_;
    if (!result.pass()) ++checkFailures_;
    return result;
}

std::span<const GPUDecal> DecalPasses::uploadedRows() const { return config_.stale ? stale_.rows() : std::span<const GPUDecal>(table_.rows); }

DecalPasses::Totals DecalPasses::totals() const {
    Totals t;
    t.countLast            = countLast_;
    t.droppedLast          = droppedLast_;
    t.rejectedLast         = rejectedLast_;
    t.tilesTouchedLast     = tilesTouchedLast_;
    t.deferredFramesTotal  = state_.deferredFramesTotal();
    t.checks               = checks_;
    t.checkFailures        = checkFailures_;
    t.unappliedOverflowFramesTotal = unappliedOverflowFrames_;
    return t;
}

} // namespace phosphor
