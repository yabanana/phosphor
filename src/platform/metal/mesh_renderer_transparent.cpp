// F16 ticket 08: the transparent candidate list of the MeshRenderer -- the three kernels of shaders/meshlet_transparent.metal,
// their argument table, the per-frame-slot lists and the encoding that replaces the base candidate kernels on a frame whose
// list is enabled.  Everything here runs only for a scene that declares (or holds) a blended material.
#include "platform/metal/mesh_renderer.h"

#include "core/log.h"
#include "core/profile.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/render_state_tracker.h" // F16 closure: the order ICB draw's tracked state
#include "platform/metal/scene_renderer.h"
#include "renderer/gpu_scene_layout.h" // F16 closure: FORWARD_BIND_VISIBLE
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
#include "renderer/transparent_order_math.h"
#include "renderer/transparency_bindings.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace phosphor {

void MeshRenderer::requestTransparentKernels(bool loading) {
    if (!options_.visibility) return; // owner G3: the list exists on the visibility path only
    if (kTCandCount_ == pipe::INVALID_PIPELINE) {
        kTCandCount_ = pipelines_.request(transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_COUNT), loading);
        kTCandScan_  = pipelines_.request(transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_SCAN), loading);
        kTCandWrite_ = pipelines_.request(transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_WRITE), loading);
        // F16 ticket 11: the three order kernels, requested and prewarmed with the candidate kernels (directives R7 / R20).
        kTOrderSort_   = pipelines_.request(transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_SORT), loading);
        kTOrderPrefix_ = pipelines_.request(transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_PREFIX), loading);
        kTOrderWrite_  = pipelines_.request(transparentCandidateKernelDesc(KERNEL_TRANSPARENT_ORDER_WRITE), loading);
        tCandTable_  = lighting::table(context_, MB_T_ORDER_BIND_COUNT, 1); // F16 closure: + the order ICB's two slots
    }
    // A compute request never waits by itself: the scene load waits for the final pipelines (no fallback object exists).
    if (loading) {
        for (pipe::PipelineHandle h : {kTCandCount_, kTCandScan_, kTCandWrite_}) pipelines_.waitReady(h);
        for (pipe::PipelineHandle h : {kTOrderSort_, kTOrderPrefix_, kTOrderWrite_}) pipelines_.waitReady(h); // F16 ticket 11
    }
    ensureTransparentFrames();
    // F16 closure (OIT5, second review item 1(a)): the order ICBs follow the engine's bound here and nowhere else -- the scene load or
    // the run-time request inside the lane's activation accounting (the frame is listed); a growth is a counted allocation episode.
    if (ensureTransparentOrderIcbs(loading)) ++transparentAllocations_;
}

void MeshRenderer::retargetTransparentKernels(u32 listBits, bool loading) {
    if (kTCandCount_ == pipe::INVALID_PIPELINE || listBits == 0u || listBits == tKernelBits_) return;
    const std::array<std::pair<pipe::PipelineHandle*, const char*>, 6> kernels{{{&kTCandCount_, KERNEL_MESHLET_TCAND_COUNT},
                                                                                {&kTCandScan_, KERNEL_MESHLET_TCAND_SCAN},
                                                                                {&kTCandWrite_, KERNEL_MESHLET_TCAND_WRITE},
                                                                                {&kTOrderSort_, KERNEL_TRANSPARENT_ORDER_SORT},
                                                                                {&kTOrderPrefix_, KERNEL_TRANSPARENT_ORDER_PREFIX},
                                                                                {&kTOrderWrite_, KERNEL_TRANSPARENT_ORDER_WRITE}}};
    // F16 ticket 22c: the set this retarget replaces stays known (the BLEND gate's readiness of a later flip back to its bits).
    tKnown_.remember(tKernelBits_, {kTCandCount_, kTCandScan_, kTCandWrite_, kTOrderSort_, kTOrderPrefix_, kTOrderWrite_});
    for (const auto& k : kernels) *k.first = pipelines_.request(transparentCandidateKernelDesc(k.second, listBits), loading);
    if (loading) {
        for (const auto& k : kernels) pipelines_.waitReady(*k.first);
    }
    tKernelBits_ = listBits;
}

bool MeshRenderer::transparentKernelsReady() const {
    if (kTCandCount_ == pipe::INVALID_PIPELINE || kTCandScan_ == pipe::INVALID_PIPELINE ||
        kTCandWrite_ == pipe::INVALID_PIPELINE || !tCandTable_)
        return false;
    for (pipe::PipelineHandle h : {kTCandCount_, kTCandScan_, kTCandWrite_}) {
        if (!pipelines_.isFinal(h)) return false;
        const MTL::ComputePipelineState* state = pipelines_.compute(h);
        if (!state || state->maxTotalThreadsPerThreadgroup() < MESHLET_SCAN_GROUP) return false;
    }
    // F16 ticket 11: the three order kernels join the readiness: the list never runs with a non-final one (R7 / R20).
    for (pipe::PipelineHandle h : {kTOrderSort_, kTOrderPrefix_, kTOrderWrite_}) {
        if (h == pipe::INVALID_PIPELINE || !pipelines_.isFinal(h)) return false;
        const MTL::ComputePipelineState* state = pipelines_.compute(h);
        if (!state || state->maxTotalThreadsPerThreadgroup() < TRANSPARENT_ORDER_THREADS) return false;
    }
    return true;
}

void MeshRenderer::prewarmTransparentKernels(u32 listBits) {
    if (kTCandCount_ == pipe::INVALID_PIPELINE || listBits == 0u || listBits == tKernelBits_ || listBits == tPrewarmBits_) return;
    const std::array<const char*, 6> names{KERNEL_MESHLET_TCAND_COUNT,    KERNEL_MESHLET_TCAND_SCAN,
                                           KERNEL_MESHLET_TCAND_WRITE,    KERNEL_TRANSPARENT_ORDER_SORT,
                                           KERNEL_TRANSPARENT_ORDER_PREFIX, KERNEL_TRANSPARENT_ORDER_WRITE};
    for (size_t i = 0; i < names.size(); ++i) tPrewarm_[i] = pipelines_.request(transparentCandidateKernelDesc(names[i], listBits));
    tPrewarmBits_ = listBits;
    tKnown_.remember(listBits, tPrewarm_); // F16 ticket 22c: the prewarmed set stays known after a later prewarm
}

bool MeshRenderer::transparentKernelsReadyFor(u32 listBits) const {
    // F16 ticket 22c: any set this run requested with these bits (ticket 22 read the prewarm only, so a flip back to the bits a retarget
    // replaced was held one frame).
    // F16.46 (WP UNION) review round 3 (LIT): the BLEND gate's term (both halves; the frame keeps transparentKernelsReady): each kernel
    // final with enough threads per threadgroup, or failed (PipelineCache::gateReady: it never becomes final -- the gate stops waiting and
    // the frame's list stays unbuilt, a counted skipped draw).  The current bits' set is read like any other (it is remembered too).
    const TransparentKernelSets::Set current{kTCandCount_, kTCandScan_, kTCandWrite_, kTOrderSort_, kTOrderPrefix_, kTOrderWrite_};
    const TransparentKernelSets::Set* set = listBits == tKernelBits_ ? &current : tKnown_.find(listBits);
    if (set == nullptr || !tCandTable_) return false;
    for (size_t i = 0; i < set->size(); ++i) {
        const pipe::PipelineHandle h = (*set)[i];
        if (!pipelines_.gateReady(h)) return false;
        if (pipelines_.failed(h)) continue;
        const MTL::ComputePipelineState* state = pipelines_.compute(h);
        const NS::UInteger need = i < 3 ? NS::UInteger{MESHLET_SCAN_GROUP} : NS::UInteger{TRANSPARENT_ORDER_THREADS};
        if (!state || state->maxTotalThreadsPerThreadgroup() < need) return false;
    }
    return true;
}

void MeshRenderer::ensureTransparentFrames() {
    if (capacity_ == 0 || !frames_[0].candidates) return; // the base lists define the sizes: nothing to size before them
    if (tCapacity_ == capacity_ && tSlotCap_ == slotCap_ && tFrames_[0].candidates) return;
    // Structure change (never expected in measured frames): new lists, the old ones are released once the frames in flight
    // are done.
    GpuMemory& m = context_.memory();
    const u64 groups = std::max<u64>(1, (slotCap_ + MESHLET_SCAN_GROUP - 1) / MESHLET_SCAN_GROUP);
    for (TransparentFrameSet& f : tFrames_) {
        auto swap = [&](MTL::Buffer*& b, u64 size, const char* label) {
            if (b) m.release(b, MemoryCategory::Scene);
            b = sharedBuffer(size, label);
        };
        swap(f.candidates, capacity_ * sizeof(GPUMeshletCandidate), "Meshlet transparent candidates");
        swap(f.groupSums, transparentGroupSumWords(groups) * sizeof(u32), "Meshlet transparent group sums"); // + the slot total (11)
        swap(f.order, u64{slotCap_} * 2u * sizeof(u32), "Meshlet transparent order"); // F16 ticket 11: (key, slot) pairs
        swap(f.prefix, u64{slotCap_} * sizeof(u32), "Meshlet transparent prefix");    // F16 ticket 11
        swap(f.admitted, u64{slotCap_} * sizeof(u32), "Meshlet transparent admission"); // F16 ticket 12: MB_T_ADMITTED
        if (!f.range) {
            f.range    = sharedBuffer(sizeof(GPUMeshletDrawRange), "Meshlet transparent range");
            f.args     = sharedBuffer(TRANSPARENT_ARGS_WORDS * sizeof(u32), "Meshlet transparent arguments");
            f.counters = sharedBuffer(sizeof(GPUTransparentCounters), "Meshlet transparent counters");
        }
    }
    tCapacity_ = capacity_;
    tSlotCap_  = slotCap_;
    ++transparentAllocations_;
    ++transparentListVersion_;
    LOG_INFO("Meshlet transparent lists: capacity %llu candidates, %u slots (%.2f MiB per frame slot)",
             static_cast<unsigned long long>(tCapacity_), tSlotCap_,
             static_cast<double>(tCapacity_ * sizeof(GPUMeshletCandidate)) / (1 << 20));
}

bool MeshRenderer::ensureTransparentOrderIcbs(bool loading) {
    // F16 closure (OIT5, review R1; second review items 1(a)/1(c)/4): one command per transparent instance of the bound (its capacity:
    // the frame bound plus the held BLEND edits), never above the slot capacity, not per scene-store slot.  Grow only; called only by
    // requestTransparentKernels (the load, or the engine's request inside the activation accounting: a run-time growth is listed).
    const u32 orderCommands =
        transparentOrderIcbCommands(tOrderIcbCap_, std::max(tOrderBound_.capacity, tOrderBound_.frame), tOrderBound_.slots);
    if (orderCommands == tOrderIcbCap_ && tFrames_[0].orderIcb) return false;
    GpuMemory& m = context_.memory();
    // The transparent order ICB's descriptor -- the Scene ICB's (gpu_scene_buffers.cpp): everything comes from the Transparency
    // pass's encoder.
    MTL::IndirectCommandBufferDescriptor* orderIcbDesc = MTL::IndirectCommandBufferDescriptor::alloc()->init();
    orderIcbDesc->setCommandTypes(MTL::IndirectCommandTypeDrawIndexed);
    orderIcbDesc->setInheritPipelineState(true);
    orderIcbDesc->setInheritBuffers(true);
    orderIcbDesc->setInheritDepthStencilState(true);
    orderIcbDesc->setInheritCullMode(true);
    orderIcbDesc->setInheritFrontFacingWinding(true);
    orderIcbDesc->setInheritDepthBias(true);
    orderIcbDesc->setInheritDepthClipMode(true);
    orderIcbDesc->setInheritTriangleFillMode(true);
    orderIcbDesc->setMaxVertexBufferBindCount(0);
    orderIcbDesc->setMaxFragmentBufferBindCount(0);
    if (tOrderIcbRayTracing_) orderIcbDesc->setSupportRayTracing(true); // 15a's RT indexed pipeline runs inside it (15a2's rule)
    // Review R3 (second review item 4): every frame slot's new ICB and container are allocated first; a failure releases the new ones
    // and throws with the previous ICBs, containers and tOrderIcbCap_ untouched.  Only then are the old ones released and swapped.
    std::array<MTL::IndirectCommandBuffer*, METAL_FRAMES_IN_FLIGHT> icbs{};
    std::array<MTL::Buffer*, METAL_FRAMES_IN_FLIGHT> containers{};
    for (size_t i = 0; i < tFrames_.size(); ++i) {
        // Rewritten every frame by transparent_order_write (MB_T_ORDER_ICB), commands [0, transparentOrderCommands).
        icbs[i] = m.newIndirectCommandBuffer(orderIcbDesc, orderCommands, MTL::ResourceStorageModePrivate, MemoryCategory::Scene,
                                             "Meshlet transparent order ICB");
        // A new container per allocation: a frame still in flight reads the old one (its ICB's resource ID) until the deferred
        // release, so it is never rewritten in place.
        // (GpuMemory::newBuffer directly: sharedBuffer would dereference a failed allocation.)
        if (icbs[i])
            containers[i] = m.newBuffer(std::max<u64>(sizeof(MTL::ResourceID), 16), MTL::ResourceStorageModeShared, MemoryCategory::Scene,
                                        "Meshlet transparent order ICB container");
        if (!icbs[i] || !containers[i]) {
            for (size_t k = 0; k <= i; ++k) {
                if (icbs[k]) m.release(icbs[k], MemoryCategory::Scene);
                if (containers[k]) m.release(containers[k], MemoryCategory::Scene);
            }
            orderIcbDesc->release();
            throw std::runtime_error("Meshlet transparent order ICB of " + std::to_string(orderCommands) +
                                     " commands: allocation failed (F16 closure)");
        }
        const MTL::ResourceID orderIcbId = icbs[i]->gpuResourceID();
        std::memcpy(containers[i]->contents(), &orderIcbId, sizeof(orderIcbId));
    }
    orderIcbDesc->release();
    for (size_t i = 0; i < tFrames_.size(); ++i) {
        TransparentFrameSet& f = tFrames_[i];
        if (f.orderIcb) m.release(f.orderIcb, MemoryCategory::Scene);
        if (f.orderIcbContainer) m.release(f.orderIcbContainer, MemoryCategory::Scene);
        f.orderIcb          = icbs[i];
        f.orderIcbContainer = containers[i];
    }
    tOrderIcbCap_ = orderCommands;
    LOG_INFO("Meshlet transparent order ICBs: %u commands per frame slot (bound: %u transparent instances, %u with held edits, %u slots)%s",
             tOrderIcbCap_, tOrderBound_.frame, tOrderBound_.capacity, tOrderBound_.slots, loading ? "" : " -- grown at run time (listed)");
    return true;
}

void MeshRenderer::releaseTransparentFrames() {
    GpuMemory& m = context_.memory();
    // F16 closure (OIT5, second review): requestTransparentKernels sizes the order ICBs, possibly before the lists exist.
    for (TransparentFrameSet& f : tFrames_) {
        if (f.orderIcb) m.release(f.orderIcb, MemoryCategory::Scene); // F16 closure: the transparent order ICB
        f.orderIcb = nullptr;
        if (f.orderIcbContainer) m.release(f.orderIcbContainer, MemoryCategory::Scene);
        f.orderIcbContainer = nullptr;
    }
    tOrderIcbCap_ = 0; // F16 closure
    tOrderCommands_ = 0;
    if (!tFrames_[0].candidates) return; // never allocated: no version bump, identity
    for (TransparentFrameSet& f : tFrames_) {
        for (MTL::Buffer** b : {&f.candidates, &f.range, &f.args, &f.counters, &f.groupSums}) {
            if (*b) m.release(*b, MemoryCategory::Scene);
            *b = nullptr;
        }
        for (MTL::Buffer** b : {&f.order, &f.prefix}) { // F16 ticket 11
            if (*b) m.release(*b, MemoryCategory::Scene);
            *b = nullptr;
        }
        if (f.admitted) m.release(f.admitted, MemoryCategory::Scene); // F16 ticket 12
        f.admitted = nullptr;
    }
    tCapacity_ = 0;
    tSlotCap_  = 0;
    tSlotEnabled_ = {};
    tOrderPending_ = {}; // F16 ticket 11: no counters to read from a released set
    tCapPending_ = {}; // F16 ticket 12: no counters to read from a released set
    tCapLast_ = {};    // F16 ticket 12: a bench switch reports no stale cap counters
    lastTransparentList_ = false;
    ++transparentListVersion_;
}

void MeshRenderer::prepareTransparentList(const FrameParams& params) {
    tSlotBits_[params.slot] = tKernelBits_; // F16 ticket 24: the bits this slot's kernels run with
    frame_.transparentList = params.transparentList && transparentKernelsReady();
    // An allocated set follows the base capacities in the SAME frame as ensureCapacity, whether or not the list runs (one graph
    // key bump and one counted structure change for one event).
    if (transparentFramesRegrow(tFrames_[0].candidates != nullptr, tCapacity_, tSlotCap_, capacity_, slotCap_,
                                frame_.transparentList))
        ensureTransparentFrames();
    tOrderFrame_[params.slot] = params.frameIndex; // F16 closure (OIT5, second review): transparency.order_shortfall_first_frame
    if (frame_.transparentList) {
        // Directive R20: the list runs only with final kernels and its lists.
        assert(tCandTable_ && tFrames_[params.slot].candidates);
    }
    if (params.transparentList && !frame_.transparentList) {
        ++transparentDeferredFrames_;
        // F16 R7 (review finding 3): the blended and routed instances stay in the opaque list, so they reach the visibility buffer and
        // its resolve with all their lobes while the lighting may see neutral ones (no lobe guide): pre-ready behaviour, counted as a
        // fallback use (PIPELINES fallbackDraws, measured frames included).
        pipelines_.noteFallbackUse("transparent candidate list deferred (kernels not final)");
        if (!deferredWarned_) {
            LOG_WARN("Transparent candidate list deferred: the candidate kernels are not final; blended instances stay in the opaque list");
            deferredWarned_ = true;
        }
    } else {
        deferredWarned_ = false; // the episode ended
    }
    if (params.corrupt == MeshletCorruption::TCount && !frame_.transparentList && !tcountWarned_) {
        LOG_WARN("--debug-meshlets-corrupt tcount: no transparent list in this frame, no effect");
        tcountWarned_ = true;
    }
    if (frame_.transparentList != lastTransparentList_) {
        lastTransparentList_ = frame_.transparentList;
        ++transparentListVersion_;
    }
    tSlotEnabled_[params.slot] = frame_.transparentList;
    // F16 ticket 11: the frame records the transparent kernels (encodeCandidates' own condition): its counters are read once.
    tOrderPending_[params.slot] = frame_.transparentList && scene_.kernelsReady() && ready();
    tCapPending_[params.slot] = tOrderPending_[params.slot]; // F16 ticket 12: the same recorded frames carry the cap counters
    // F16 ticket 11: every kernel final but an order kernel limited below TRANSPARENT_ORDER_THREADS threads per threadgroup keeps
    // the list off (the blended instances stay in the opaque list, counted as deferred frames above): name it, once.
    if (params.transparentList && !frame_.transparentList && !tOrderThreadsWarned_) {
        bool allFinal = true;
        for (pipe::PipelineHandle h : {kTCandCount_, kTCandScan_, kTCandWrite_, kTOrderSort_, kTOrderPrefix_, kTOrderWrite_})
            allFinal = allFinal && h != pipe::INVALID_PIPELINE && pipelines_.isFinal(h);
        const std::array<pipe::PipelineHandle, 3> orderKernels{kTOrderSort_, kTOrderPrefix_, kTOrderWrite_};
        const std::array<const char*, 3> orderNames{KERNEL_TRANSPARENT_ORDER_SORT, KERNEL_TRANSPARENT_ORDER_PREFIX,
                                                    KERNEL_TRANSPARENT_ORDER_WRITE};
        for (size_t i = 0; allFinal && i < orderKernels.size(); ++i) {
            const MTL::ComputePipelineState* state = pipelines_.compute(orderKernels[i]);
            if (!state || state->maxTotalThreadsPerThreadgroup() >= TRANSPARENT_ORDER_THREADS) continue;
            LOG_WARN("Transparent order kernel %s runs at most %llu threads per threadgroup, needs %u: the transparent list stays "
                     "off, blended instances stay in the opaque list (F16 ticket 11)",
                     orderNames[i], static_cast<unsigned long long>(state->maxTotalThreadsPerThreadgroup()),
                     TRANSPARENT_ORDER_THREADS);
            tOrderThreadsWarned_ = true;
            break;
        }
    }
}

void MeshRenderer::encodeTransparentCandidates(MTL4::ComputeCommandEncoder* enc) const {
    PH_ZONE("Meshlet transparent candidates encode");
    const TransparentFrameSet& tf = tFrames_[frame_.slot];
    if (!tCandTable_ || !tf.candidates || !tf.range || !tf.args || !tf.counters || !tf.groupSums || !kernel(kTCandCount_) ||
        !kernel(kTCandScan_) || !kernel(kTCandWrite_))
        throw std::logic_error("Transparent candidate list enabled without its kernels or lists");
    if (!tf.order || !tf.prefix || !kernel(kTOrderSort_) || !kernel(kTOrderPrefix_) || !kernel(kTOrderWrite_))
        throw std::logic_error("Transparent order enabled without its kernels or lists (F16 ticket 11)");
    if (!tf.admitted) throw std::logic_error("Transparent cap enabled without its admission words (F16 ticket 12)");
    if (!tf.orderIcb || !tf.orderIcbContainer || tOrderCommands_ > tOrderIcbCap_ || tOrderCommands_ > slotCount_ || !scene_.indexBuffer())
        throw std::logic_error("Transparent order enabled without an order ICB of the frame's commands or the index buffer (F16 closure)");
    MTL4::ArgumentTable* t = tCandTable_;
    const FrameSet& f      = frames_[frame_.slot];
    const auto& sf         = scene_.buffers().frame(frame_.slot);
    t->setAddress(params_, MB_PARAMS);
    t->setAddress(scene_.buffers().instances()->gpuAddress(), MB_INSTANCES);
    t->setAddress(scene_.meshBuffer() ? scene_.meshBuffer()->gpuAddress() : params_, MB_MESHES);
    t->setAddress(scene_.buffers().materials()->gpuAddress(), MB_MATERIALS);
    t->setAddress(sf.flags->gpuAddress(), MB_SCENE_FLAGS);
    t->setAddress(tf.groupSums->gpuAddress(), MB_GROUP_SUMS);
    t->setAddress(f.ranges->gpuAddress(), MB_RANGES);
    t->setAddress(f.args->gpuAddress(), MB_ARGS);
    t->setAddress(f.counters->gpuAddress(), MB_COUNTERS);
    t->setAddress(f.gate->gpuAddress(), MB_GATE);
    t->setAddress(f.candidates->gpuAddress(), MB_CANDIDATES);
    t->setAddress(tf.range->gpuAddress(), MB_T_RANGE);
    t->setAddress(tf.args->gpuAddress(), MB_T_ARGS);
    t->setAddress(tf.candidates->gpuAddress(), MB_T_CANDIDATES);
    t->setAddress(tf.counters->gpuAddress(), MB_T_COUNTERS);
    t->setAddress(tf.order->gpuAddress(), MB_T_ORDER);   // F16 ticket 11
    t->setAddress(tf.prefix->gpuAddress(), MB_T_PREFIX); // F16 ticket 11
    t->setAddress(tf.admitted->gpuAddress(), MB_T_ADMITTED); // F16 ticket 12
    t->setAddress(tf.orderIcbContainer->gpuAddress(), MB_T_ORDER_ICB); // F16 closure: transparent_order_write's ICB commands
    t->setAddress(scene_.indexBuffer()->gpuAddress(), MB_T_INDICES);  // F16 closure: their index data
    const MTL::Size group = MTL::Size::Make(MESHLET_SCAN_GROUP, 1, 1);
    // Both counters are cleared here (the frame's first meshlet pass): fills in the same encoder, ordered before the kernels
    // by one Blit -> Dispatch barrier.
    enc->fillBuffer(f.counters, NS::Range::Make(0, sizeof(GPUMeshletCounters)), 0);
    enc->fillBuffer(tf.counters, NS::Range::Make(0, sizeof(GPUTransparentCounters)), 0);
    enc->fillBuffer(tf.admitted, NS::Range::Make(0, tf.admitted->length()), 0); // F16 ticket 12: an unlisted slot is never admitted
    enc->barrierAfterEncoderStages(MTL::StageBlit, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->setComputePipelineState(kernel(kTCandCount_));
    enc->setArgumentTable(t);
    enc->dispatchThreadgroups(MTL::Size::Make(groups_, 1, 1), group);
    enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->setComputePipelineState(kernel(kTCandScan_));
    enc->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), group);
    enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->setComputePipelineState(kernel(kTCandWrite_));
    enc->dispatchThreadgroups(MTL::Size::Make(groups_, 1, 1), group);
    // F16 ticket 11: the back-to-front order (shaders/meshlet_transparent_order.metal): sort the pairs the write kernel
    // compacted, the exclusive meshlet prefix in that order, the list rewritten in that order; Dispatch -> Dispatch barriers as
    // above (the graph orders the transparent draw's Object | Mesh reads after the whole pass).
    enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->setComputePipelineState(kernel(kTOrderSort_));
    enc->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), group);
    enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->setComputePipelineState(kernel(kTOrderPrefix_));
    enc->dispatchThreadgroups(MTL::Size::Make(1, 1, 1), group);
    enc->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice);
    enc->setComputePipelineState(kernel(kTOrderWrite_));
    enc->dispatchThreadgroups(MTL::Size::Make(groups_, 1, 1), group);
    scene_.countCommands(22); // the base 12, the second fill, and three order dispatches with their barriers (F16 ticket 11)
    scene_.countCommands(1); // F16 ticket 12: the admission fill
}

GPUTransparentCounters MeshRenderer::transparentCounters(u32 slot) const {
    GPUTransparentCounters c{};
    if (tFrames_[slot].counters) std::memcpy(&c, tFrames_[slot].counters->contents(), sizeof(c));
    return c;
}

u32 MeshRenderer::transparentOrderShortfall(u32 slot) const {
    if (slot >= tOrderPending_.size() || !tOrderPending_[slot]) return 0u; // the slot's frame did not run the list (or was consumed)
    return transparentCounters(slot).orderShortfall;
}

// --- F16 ticket 09b (part B): the transparent draw of TransparencyPasses ------------------------------------------------

bool MeshRenderer::transparentDrawReady() const {
    const TransparentFrameSet& t = tFrames_[frame_.slot];
    return frame_.transparentList && ready() && scene_.kernelsReady() && t.candidates != nullptr && t.range != nullptr &&
           t.args != nullptr && scene_.vertexBuffer() != nullptr && hiz_->history() != nullptr;
}

void MeshRenderer::bindTransparentDraw(MTL4::ArgumentTable* table) const {
    if (!table || !transparentDrawReady())
        throw std::logic_error("Transparent draw bound without this frame's transparent list, the meshlet geometry or the "
                               "Hi-Z history (directive R20)");
    const TransparentFrameSet& t = tFrames_[frame_.slot];
    table->setAddress(scene_.frameConstantsAddress(), MR_FRAME);
    table->setAddress(scene_.vertexBuffer()->gpuAddress(), MR_VERTICES);
    table->setAddress(scene_.buffers().instances()->gpuAddress(), MR_INSTANCES);
    table->setAddress(scene_.buffers().materials()->gpuAddress(), MR_MATERIALS);
    table->setAddress(scene_.textureTableAddress(), MR_TEXTURES);
    table->setAddress(meshlets_->gpuAddress(), MR_MESHLETS);
    table->setAddress(meshletVertices_->gpuAddress(), MR_MESHLET_VERTICES);
    table->setAddress(meshletTriangles_->gpuAddress(), MR_MESHLET_TRIANGLES);
    table->setAddress(bounds_->gpuAddress(), MR_BOUNDS);
    table->setAddress(params_, MR_PARAMS);
    table->setAddress(t.range->gpuAddress(), MR_RANGE);
    table->setAddress(t.candidates->gpuAddress(), MR_LIST);
    table->setTexture(hiz_->history()->gpuResourceID(), MR_TEX_HIZ);
}

MTL::GPUAddress MeshRenderer::transparentArgsAddress() const {
    return transparentDrawReady() ? tFrames_[frame_.slot].args->gpuAddress() : 0;
}

// --- F16 ticket 12: the admission words of the counted cap, read by 13b's indexed draw (transparency_vs) -----------------

void MeshRenderer::bindTransparentAdmission(MTL4::ArgumentTable* table) const {
    const TransparentFrameSet& t = tFrames_[frame_.slot];
    if (!table || !transparentDrawReady() || !t.admitted)
        throw std::logic_error("Transparent admission bound without this frame's transparent list (directive R20, F16 ticket 12)");
    table->setAddress(t.admitted->gpuAddress(), TF_INDEXED_ADMITTED);
}

// --- F16 closure: OIT-5 on the indexed overflow path -- the transparent order ICB, executed by 13b's indexed draw -----------

bool MeshRenderer::transparentOrderIcbReady() const {
    const TransparentFrameSet& t = tFrames_[frame_.slot];
    return transparentDrawReady() && t.orderIcb != nullptr && tOrderCommands_ <= tOrderIcbCap_;
}

void MeshRenderer::encodeTransparentOrderIcb(MTL4::RenderCommandEncoder* enc, MTL::RenderPipelineState* pipeline,
                                             MTL::DepthStencilState* depth, MTL4::ArgumentTable* table,
                                             MTL::Viewport viewport) const {
    if (!enc || !pipeline || !table || !transparentOrderIcbReady() || !scene_.buffers().identity())
        throw std::logic_error("Transparent order ICB encoded without this frame's commands, a pipeline or a table (F16 closure)");
    // Command i draws ordered pair i with its scene-store slot as base instance: transparency_vs reads
    // instances[visible[instance_id]] and admitted[visible[instance_id]], so the visible list is the identity.
    table->setAddress(scene_.buffers().identity()->gpuAddress(), FORWARD_BIND_VISIBLE);
    u32 n = 2;
    enc->setRenderPipelineState(pipeline);
    if (depth && metal_state::setDepthStencil(enc, depth)) ++n;
    enc->setArgumentTable(table, MTL::RenderStageVertex | MTL::RenderStageFragment);
    if (metal_state::setViewport(enc, viewport)) ++n;
    // Directive R10: no winding and no cull mode (the caller's state, inherited by the commands).  Commands [0, commands) in
    // index order, which transparent_order_write rewrote this frame (draws on an overflow frame, resets otherwise); review R1: the
    // frame's bound of the transparent instances, a CPU value (never an indirect execution range).
    if (tOrderCommands_ != 0u) {
        // F16-EXCEPTION(11): the Transparency pass is a standalone render pass, never split or resumed in another command buffer; a direct range.
        // nosemgrep: execute-commands-in-buffer
        enc->executeCommandsInBuffer(tFrames_[frame_.slot].orderIcb, NS::Range::Make(0, tOrderCommands_));
        ++n;
    }
    scene_.countCommands(n);
}

// --- F16 ticket 11: the sort-limit counter of the transparent order ----------------------------------------------------

void MeshRenderer::consumeTransparentOrder(u32 slot) {
    if (slot >= tOrderPending_.size() || !tOrderPending_[slot]) return;
    tOrderPending_[slot] = false;
    const GPUTransparentCounters c = transparentCounters(slot);
    if (c.unsortedRegions != 0u) ++transparentUnsortedFrames_;
    // F16 closure (OIT5, review R1; second review: guard = detection, bound proven): the frame's ordered pairs exceeded the order ICB's
    // commands -- the bound is broken (or the ocount control); no command drew on that frame and it is never silent: counted (the
    // report's transparency.order_shortfall_frames, with the first frame), warned, and the self-checks fail.
    if (c.orderShortfall != 0u) {
        if (transparentOrderShortFrames_++ == 0u) tOrderShortFirstFrame_ = tOrderFrame_[slot];
        if (!tOrderShortWarned_) {
            LOG_WARN("Transparent order ICB short by %u ordered pairs on frame %llu (F16 closure: guard = detection, the bound is broken): "
                     "no transparent instance was drawn by the order ICB on that frame", c.orderShortfall,
                     static_cast<unsigned long long>(tOrderFrame_[slot]));
            tOrderShortWarned_ = true;
        }
    } else {
        tOrderShortWarned_ = false;
    }
}

// --- F16 ticket 12: the cap counters of a completed frame ---------------------------------------------------------------

void MeshRenderer::consumeTransparentCap(u32 slot) {
    if (slot >= tCapPending_.size() || !tCapPending_[slot]) return;
    tCapPending_[slot] = false;
    const GPUTransparentCounters c = transparentCounters(slot);
    tCapLast_ = TransparentCap{c.trianglesDrawn, c.trianglesCapped, c.instancesCapped};
    if (c.instancesCapped != 0u) ++transparentCappedFrames_;
}

} // namespace phosphor
