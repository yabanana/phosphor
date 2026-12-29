#include "platform/metal/gpu_timestamps.h"
#include "diagnostics/pass_timings.h"
#include "platform/metal/pipeline_cache.h"
#include "core/log.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace phosphor {

GpuTimestamps::GpuTimestamps(MetalContext& context, PipelineCache& pipelines)
    : context_(context),
      pipelines_(pipelines),
      commitLabel_(NS::String::string("Timestamp: commit start", NS::UTF8StringEncoding)->retain()) {
    pipe::PipelineDesc desc;
    desc.kind         = pipe::PipelineKind::Compute;
    desc.label        = "timestamp_anchor";
    desc.functions[0] = "timestamp_anchor";
    anchor_ = pipelines_.request(desc);
    const u64 frequency = context_.device()->queryTimestampFrequency();
    if (frequency > 0) tickNs_ = 1e9 / static_cast<double>(frequency);
}

GpuTimestamps::~GpuTimestamps() {
    // The owner waits for the GPU before destroying the executor.
    if (heap_) heap_->release();
    commitLabel_->release();
}

void GpuTimestamps::configure(const rg::TimingPlan& plan) {
    plan_ = plan;
    frames_ = {}; // those in flight used the previous plan
    const u32 needed = unitCount() + MetalContext::MAX_FRAME_SUBMISSIONS;
    if (needed > stride_) {
        // Frames in flight may still write into the old heap: release it
        // after them.  Round the stride up so small graph changes reuse it.
        context_.deferRelease(heap_);
        stride_ = std::max(64u, (needed + 63u) & ~63u);
        MTL4::CounterHeapDescriptor* d = MTL4::CounterHeapDescriptor::alloc()->init();
        d->setType(MTL4::CounterHeapTypeTimestamp);
        d->setCount(static_cast<NS::UInteger>(stride_) * METAL_FRAMES_IN_FLIGHT);
        NS::Error* error = nullptr;
        heap_ = context_.device()->newCounterHeap(d, &error);
        d->release();
        if (!heap_) {
            LOG_ERROR("GPU timing disabled: newCounterHeap failed: %s",
                      error ? error->localizedDescription()->utf8String() : "unknown error");
            stride_ = 0;
            return;
        }
        heap_->setLabel(NS::String::string("Pass timestamps", NS::UTF8StringEncoding));
        heap_->invalidateCounterRange(NS::Range::Make(0, static_cast<NS::UInteger>(stride_) * METAL_FRAMES_IN_FLIGHT));
        LOG_INFO("GPU timing: counter heap of %u timestamps (%u per frame slot)", stride_ * METAL_FRAMES_IN_FLIGHT,
                 stride_);
    }
    ticks_.resize(stride_);
    startQuery_.assign(unitCount(), unitCount()); // the first commit start: a frame that was never encoded has none, so no times
    startTicks_.resize(unitCount());
    ms_.resize(unitCount());
    valid_ = std::make_unique<bool[]>(unitCount());
}

GpuTimestamps::Resolved GpuTimestamps::resolve(u32 slot) {
    const std::optional<u64> frame = std::exchange(frames_[slot], std::nullopt);
    if (!frame) return {};

    const u32 units = unitCount(), commits = static_cast<u32>(commitQueue_.size());
    std::fill(ticks_.begin(), ticks_.end(), 0);
    if (NS::Data* data = heap_->resolveCounterRange(NS::Range::Make(slot * stride_, units + commits))) // autoreleased
        std::memcpy(ticks_.data(), data->bytes(), std::min<size_t>(data->length(), (units + commits) * sizeof(u64)));

    // Clamp every commit start to the previous frame's last end on its queue.
    std::array<u64, 2> firstStart{~0ull, ~0ull};
    for (u32 c = 0; c < commits; ++c) {
        const auto q = static_cast<size_t>(commitQueue_[c]);
        u64& t = ticks_[units + c];
        if (t == 0) continue;
        t = std::max(t, lastEndTick_[q]);
        firstStart[q] = std::min(firstStart[q], t);
    }
    computeUnitTimes(ticks_.data(), startQuery_.data(), units, tickNs_, ms_.data(), valid_.get());

    Resolved r{.valid = true, .frame = *frame, .units = units, .startTicks = startTicks_.data(), .endTicks = ticks_.data(),
               .ms = ms_.data(), .unitValid = valid_.get()};
    u64 lastGraphicsEnd = 0;
    for (u32 u = 0; u < units; ++u) {
        const auto q = static_cast<size_t>(plan_.units[u].queue);
        startTicks_[u] = ticks_[startQuery_[u]];
        // Stale entries (not written by this frame) are older than the frame's
        // first commit start on their queue.
        valid_[u] = valid_[u] && ticks_[u] >= firstStart[q];
        if (!valid_[u]) {
            ms_[u] = 0.0f;
            continue;
        }
        r.sumMs += ms_[u];
        lastEndTick_[q] = std::max(lastEndTick_[q], ticks_[u]);
        if (plan_.units[u].queue == rg::Queue::Graphics) lastGraphicsEnd = std::max(lastGraphicsEnd, ticks_[u]);
    }
    const u64 frameStart = ticks_[units]; // a frame starts with a commit on the graphics queue
    if (frameStart != 0 && lastGraphicsEnd >= frameStart)
        r.spanMs = static_cast<float>(static_cast<double>(lastGraphicsEnd - frameStart) * tickNs_ * 1e-6);
    return r;
}

GpuTimestamps::Resolved GpuTimestamps::beginFrame(u32 slot, u64 frameIndex) {
    const Resolved previous = resolve(slot);
    if (enabled()) frames_[slot] = frameIndex;
    base_ = slot * stride_;
    commitQueue_.clear();
    return previous;
}

void GpuTimestamps::commitStart(MTL4::CommandBuffer* cmd, rg::Queue queue) {
    if (!enabled()) return;
    const u32 query = unitCount() + static_cast<u32>(commitQueue_.size()); // at most MAX_FRAME_SUBMISSIONS a frame
    commitQueue_.push_back(queue);
    lastQuery_[static_cast<size_t>(queue)] = query;
    // Not cmd->writeTimestampIntoHeap: measured, every call appends to a
    // vector inside the driver's command buffer object that is never cleared
    // when the command buffer is reused (+1.4 MB over 30000 frames, 3 command
    // buffers growing forever).  That call opens a compute context anyway; an
    // compute encoder does the same; it needs a dispatch, or the driver drops
    // it and the timestamp is never written (measured).
    MTL4::ComputeCommandEncoder* encoder = cmd->computeCommandEncoder();
    encoder->setLabel(commitLabel_);
    encoder->setComputePipelineState(pipelines_.compute(anchor_));
    encoder->dispatchThreads(MTL::Size::Make(1, 1, 1), MTL::Size::Make(1, 1, 1));
    encoder->writeTimestamp(MTL4::TimestampGranularityRelaxed, heap_, base_ + query);
    // Later encoders wait for the anchor: without it the GPU may schedule the
    // 1-thread dispatch behind the frame's fragment work and the commit start
    // lands after the unit ends (Many Lights: 25 of 200 frames invalid).
    encoder->barrierAfterStages(MTL::StageDispatch,
                                MTL::StageVertex | MTL::StageObject | MTL::StageMesh | MTL::StageFragment |
                                    MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure,
                                MTL4::VisibilityOptionNone);
    encoder->endEncoding();
}

u32 GpuTimestamps::closeUnit(u32 unit) {
    startQuery_[unit] = std::exchange(lastQuery_[static_cast<size_t>(plan_.units[unit].queue)], unit);
    return base_ + unit;
}

void GpuTimestamps::endUnit(MTL4::RenderCommandEncoder* encoder, u32 position) {
    if (!enabled()) return;
    encoder->writeTimestamp(MTL4::TimestampGranularityRelaxed, MTL::RenderStageFragment, heap_,
                            closeUnit(plan_.unitOfPosition[position]));
}

void GpuTimestamps::endUnit(MTL4::ComputeCommandEncoder* encoder, u32 position) {
    if (!enabled()) return;
    const u32 unit = plan_.unitOfPosition[position];
    const bool acceleration = plan_.units[unit].needsAccelerationStructureAnchor;
    if (acceleration) {
        // A compute timestamp has no AS stage selector. Join AS work through
        // a real dispatch before sampling; otherwise a 100K TLAS refit was
        // reported as 0.3 us and its work charged to a later raster/trace unit.
        // This is timing instrumentation only, absent when timing is disabled.
        encoder->barrierAfterEncoderStages(MTL::StageAccelerationStructure, MTL::StageDispatch,
                                           MTL4::VisibilityOptionNone);
        encoder->setComputePipelineState(pipelines_.compute(anchor_));
        encoder->dispatchThreads(MTL::Size::Make(1, 1, 1), MTL::Size::Make(1, 1, 1));
    }
    const bool precise = acceleration || plan_.units[unit].kind == rg::TimestampKind::ComputePassEnd;
    encoder->writeTimestamp(precise ? MTL4::TimestampGranularityPrecise : MTL4::TimestampGranularityRelaxed, heap_, closeUnit(unit));
}

} // namespace phosphor
