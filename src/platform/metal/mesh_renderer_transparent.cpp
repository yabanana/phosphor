// F16 ticket 08: the transparent candidate list of the MeshRenderer -- the three kernels of shaders/meshlet_transparent.metal,
// their argument table, the per-frame-slot lists and the encoding that replaces the base candidate kernels on a frame whose
// list is enabled.  Everything here runs only for a scene that declares (or holds) a blended material.
#include "platform/metal/mesh_renderer.h"

#include "core/log.h"
#include "core/profile.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/lighting_dispatch.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/scene_renderer.h"
#include "renderer/meshlet_layout.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace phosphor {

void MeshRenderer::requestTransparentKernels(bool loading) {
    if (!options_.visibility) return; // owner G3: the list exists on the visibility path only
    if (kTCandCount_ == pipe::INVALID_PIPELINE) {
        kTCandCount_ = pipelines_.request(transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_COUNT), loading);
        kTCandScan_  = pipelines_.request(transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_SCAN), loading);
        kTCandWrite_ = pipelines_.request(transparentCandidateKernelDesc(KERNEL_MESHLET_TCAND_WRITE), loading);
        tCandTable_  = lighting::table(context_, MB_T_BIND_COUNT, 1);
    }
    // A compute request never waits by itself: the scene load waits for the final pipelines (no fallback object exists).
    if (loading) {
        for (pipe::PipelineHandle h : {kTCandCount_, kTCandScan_, kTCandWrite_}) pipelines_.waitReady(h);
    }
    ensureTransparentFrames();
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
        swap(f.groupSums, groups * TRANSPARENT_GROUP_SUM_CHANNELS * sizeof(u32), "Meshlet transparent group sums");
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

void MeshRenderer::releaseTransparentFrames() {
    if (!tFrames_[0].candidates) return; // never allocated: no version bump, identity
    GpuMemory& m = context_.memory();
    for (TransparentFrameSet& f : tFrames_) {
        for (MTL::Buffer** b : {&f.candidates, &f.range, &f.args, &f.counters, &f.groupSums}) {
            if (*b) m.release(*b, MemoryCategory::Scene);
            *b = nullptr;
        }
    }
    tCapacity_ = 0;
    tSlotCap_  = 0;
    tSlotEnabled_ = {};
    lastTransparentList_ = false;
    ++transparentListVersion_;
}

void MeshRenderer::prepareTransparentList(const FrameParams& params) {
    frame_.transparentList = params.transparentList && transparentKernelsReady();
    // An allocated set follows the base capacities in the SAME frame as ensureCapacity, whether or not the list runs (one graph
    // key bump and one counted structure change for one event).
    if (transparentFramesRegrow(tFrames_[0].candidates != nullptr, tCapacity_, tSlotCap_, capacity_, slotCap_,
                                frame_.transparentList))
        ensureTransparentFrames();
    if (frame_.transparentList) {
        // Directive R20: the list runs only with final kernels and its lists.
        assert(tCandTable_ && tFrames_[params.slot].candidates);
    }
    if (params.transparentList && !frame_.transparentList) {
        ++transparentDeferredFrames_;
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
}

void MeshRenderer::encodeTransparentCandidates(MTL4::ComputeCommandEncoder* enc) const {
    PH_ZONE("Meshlet transparent candidates encode");
    const TransparentFrameSet& tf = tFrames_[frame_.slot];
    if (!tCandTable_ || !tf.candidates || !tf.range || !tf.args || !tf.counters || !tf.groupSums || !kernel(kTCandCount_) ||
        !kernel(kTCandScan_) || !kernel(kTCandWrite_))
        throw std::logic_error("Transparent candidate list enabled without its kernels or lists");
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
    const MTL::Size group = MTL::Size::Make(MESHLET_SCAN_GROUP, 1, 1);
    // Both counters are cleared here (the frame's first meshlet pass): fills in the same encoder, ordered before the kernels
    // by one Blit -> Dispatch barrier.
    enc->fillBuffer(f.counters, NS::Range::Make(0, sizeof(GPUMeshletCounters)), 0);
    enc->fillBuffer(tf.counters, NS::Range::Make(0, sizeof(GPUTransparentCounters)), 0);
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
    scene_.countCommands(13); // the base 12 plus the second fill
}

GPUTransparentCounters MeshRenderer::transparentCounters(u32 slot) const {
    GPUTransparentCounters c{};
    if (tFrames_[slot].counters) std::memcpy(&c, tFrames_[slot].counters->contents(), sizeof(c));
    return c;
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

} // namespace phosphor
