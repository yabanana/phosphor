#pragma once

#include "core/memory/memory_budget.h"
#include "core/types.h"
#include "platform/metal/residency_manager.h"
#include "platform/metal/upload_ring.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace phosphor {

class GpuMemory;

constexpr u32 METAL_FRAMES_IN_FLIGHT = 3;

// ---------------------------------------------------------------------------
// MetalContext -- owns the Metal 4 device-level objects and the frame loop.
//
// Frame protocol: the render graph records the frame into commandBuffer
// (normally the only one), plus extra command buffers when a render pass is
// split across threads (F2.5) and several submissions on two queues when the
// graph uses async compute (F2.6, per-queue timeline events).  The graphics
// queue signals frameEvent() = n+1 once frame n has finished; the CPU waits
// for frame n - METAL_FRAMES_IN_FLIGHT (and for its async work) before
// reusing that slot's command allocators, upload memory and deferred
// releases.
//
// Metal 4 command buffers neither retain resources nor make them resident:
// GPU allocations go through memory() (which makes them resident), and
// objects that may still be referenced by in-flight GPU work go through
// deferRelease().
//
// CPU-written data goes through two upload rings: frameUploads() for data
// consumed by the frame being recorded, stagingAllocate() + enqueueUpload() +
// flushUploads() for loading-time copies into private resources.
// ---------------------------------------------------------------------------

class MetalContext {
public:
    static constexpr u32 MAX_FRAME_COMMAND_BUFFERS = 16;
    static constexpr u32 MAX_FRAME_SUBMISSIONS     = 16;
    /// Timeline values of one frame: (frame index + 1) * TIMELINE_STRIDE + n.
    static constexpr u64 TIMELINE_STRIDE = 256;
    /// F16 closure (OIT5, eighth review): "No drawable available" lines logged before only powers of two are (logOccurrence).
    static constexpr u64 kMissingDrawableLogs = 8;

    enum class SubmitQueue : u8 { Graphics, Async };

    /// One commit of the frame (F2.5/F2.6).  Metal 4 synchronises queues only
    /// between commits, so a frame whose graph crosses queues is several
    /// submissions.  Each queue has its own timeline event (values stay
    /// monotonic): a submission waits on the OTHER queue's timeline and
    /// signals its own.
    struct Submission {
        SubmitQueue queue       = SubmitQueue::Graphics;
        u32         firstBuffer = 0; // range in Frame::buffers
        u32         bufferCount = 0;
        u64         waitValue   = 0; // other queue's timeline >= value before the commit (0: none)
        u64         signalValue = 0; // own timeline = value after the commit (0: none)
        u64         waitFrame   = 0; // frameEvent() >= value before the commit (0: none)
        // F2.5 split render pass: a same-queue fence (wait before the commit,
        // signal after it; 0: none).
        MTL::SharedEvent* fenceEvent  = nullptr;
        u64               fenceWait   = 0;
        u64               fenceSignal = 0;
        MTL::SharedEvent *externalInputReady = nullptr, *externalOutputReady = nullptr;
        u64 externalSignalValue = 0, externalWaitValue = 0;
        void (*externalSubmitted)(void *, u64) = nullptr;
        void *externalSubmissionUser = nullptr;
    };

    struct Frame {
        MTL4::CommandBuffer* commandBuffer = nullptr; // begun by beginFrame, ended by submitFrame
        CA::MetalDrawable*   drawable      = nullptr;
        MTL::Texture *target = nullptr; // drawable or offscreen benchmark target
        u32                  slot          = 0;
        u64                  index         = 0;
        /// Every command buffer of the frame in commit order; [0] is
        /// commandBuffer.  The others are recorded (possibly on other
        /// threads) and ended by their owner before submitFrame().
        std::array<MTL4::CommandBuffer*, MAX_FRAME_COMMAND_BUFFERS> buffers{};
        u32                  bufferCount     = 1;
        /// Commits in order.  None: one graphics commit of all buffers.
        std::array<Submission, MAX_FRAME_SUBMISSIONS> submissions{};
        u32                  submissionCount = 0;
        /// Async timeline value reached when the frame's async work is done
        /// (0: none); the frame slot is reused only after it.
        u64                  asyncDoneValue  = 0;
    };

    /// `libraryPath` is the compiled phosphor.metallib shared by every pass.
    MetalContext(CA::MetalLayer* layer, const std::string& libraryPath);
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    [[nodiscard]] MTL::Device*        device()       const { return device_; }
    [[nodiscard]] MTL4::CommandQueue* queue()        const { return queue_; }
    /// Second queue for async compute (F2.6); shares the residency sets.
    [[nodiscard]] MTL4::CommandQueue* asyncQueue()   const { return asyncQueue_; }
    /// First timeline value of frame `index` (F2.6).
    [[nodiscard]] static u64 timelineBase(u64 index) { return (index + 1) * TIMELINE_STRIDE; }
    /// Async timeline value at which the last submitted frame's async work is
    /// done (0 if it had none).
    [[nodiscard]] u64 lastAsyncDoneValue() const { return lastAsyncDone_; }
    /// Shader library loaded at startup.  Pipelines are created only through
    /// PipelineCache (F3), which also serves hot-reloaded libraries.
    [[nodiscard]] MTL::Library*       library()      const { return library_; }
    [[nodiscard]] CA::MetalLayer*     layer()        const { return layer_; }
    [[nodiscard]] MTL::SharedEvent*   frameEvent()   const { return frameEvent_; }
    [[nodiscard]] MTL::PixelFormat colorFormat() const {
        return layer_ ? layer_->pixelFormat() : MTL::PixelFormatBGRA8Unorm_sRGB;
    }
    [[nodiscard]] const char*         gpuName()      const;
    /// PHYSICAL GPU family of the device (memory budget tier, reports).
    [[nodiscard]] bool                isApple9OrLater() const { return apple9_; }
    [[nodiscard]] bool                isApple10OrLater() const { return apple10_; }
    /// F6: EFFECTIVE capabilities used to choose shaders and APIs.  Equal to
    /// the physical family unless restricted with forceApple9() (the app's
    /// --force-family apple9): Apple10 specialisations are then off and their
    /// fallbacks run on this device.  The physical family, name, memory and
    /// budget never change (not an emulation of an Apple9 GPU).
    [[nodiscard]] bool                effectiveApple10() const { return apple10_ && !forceApple9_; }
    void                              forceApple9() { forceApple9_ = true; }
    /// F16-B0 (--debug-shader-log): create one MTL::LogState (level Debug, 1 MiB) whose
    /// handler prints every MSL log message through LOG_INFO("[shader] ...").  Frame
    /// command buffers begun through beginFrameCommandBuffer() then carry it.
    void                              enableShaderLog();
    /// Begins a frame command buffer; with a shader log state the buffer gets
    /// MTL4::CommandBufferOptions with it, otherwise exactly beginCommandBuffer(allocator).
    void beginFrameCommandBuffer(MTL4::CommandBuffer* cmd, const MTL4::CommandAllocator* allocator) const;
    [[nodiscard]] bool                familyForced() const { return forceApple9_; }
    [[nodiscard]] const char*         physicalFamilyName() const { return apple10_ ? "apple10" : (apple9_ ? "apple9" : "apple7"); }
    [[nodiscard]] const char*         effectiveFamilyName() const {
        return effectiveApple10() ? "apple10" : (apple9_ ? "apple9" : "apple7");
    }
    [[nodiscard]] u64                 physicalMemoryBytes() const;
    [[nodiscard]] const MemoryBudget& budget() const { return budget_; }
    /// GPU time of the most recently completed frame command buffer.
    [[nodiscard]] float               lastGpuMs() const { return lastGpuMs_.load(std::memory_order_relaxed); }
    /// Index of the frame being recorded, or of the next one between frames.
    [[nodiscard]] u64                 frameIndex() const { return frameIndex_; }

    [[nodiscard]] GpuMemory&  memory()       { return *memory_; }
    [[nodiscard]] const ResidencyManager& residency() const { return *residency_; }
    [[nodiscard]] u64 residencyGeneration() const { return residencyGeneration_; }
    [[nodiscard]] u64 commandBufferRebuilds() const { return commandBufferRebuilds_; }
    /// beginFrame calls that found no drawable (the engine logs the total at exit; the per-frame warning is paced).
    [[nodiscard]] u64 missingDrawables() const { return missingDrawables_; }
    /// Only for a completed, reusable stream. Invalidates MetalTools' cached
    /// heap references after resources leave residency; allocators stay pooled.
    void refreshCommandBuffer(MTL4::CommandBuffer *&buffer, u64 &generation);
    [[nodiscard]] UploadRing& frameUploads() { return *frameUploads_; }
    [[nodiscard]] const UploadRing& frameUploads() const { return *frameUploads_; }
    [[nodiscard]] const UploadRing& staging() const { return *staging_; }

    /// Register a long-lived allocation for residency; committed before the
    /// next command buffer commit, so it may be used by the frame being recorded.
    void makeResident(const MTL::Allocation* allocation, ResidencyClass cls = ResidencyClass::Static);
    /// Remove an allocation from the residency set (committed lazily).
    void evict(const MTL::Allocation* allocation);
    /// Release an object once all frames currently in flight have finished
    /// (and, if `evict`, remove it from the residency set at that point).
    void deferRelease(NS::Object* object);
    void deferRelease(MTL::Resource* resource, bool evict);
    /// Same, removing `evict` (e.g. a heap) from the residency set first.
    void deferRelease(NS::Object* object, const MTL::Allocation* evict);
    /// Run `fn` once all frames currently in flight have finished (owners
    /// whose release is more than a plain `release`, e.g. MetalFX scalers).
    void deferCall(std::function<void()> fn);

    /// Resize the drawable to match the window's pixel size.
    void resize(u32 width, u32 height);
    [[nodiscard]] u32 width()  const { return width_; }
    [[nodiscard]] u32 height() const { return height_; }

    /// Wait for the frame slot, begin its command buffer and acquire a drawable.
    /// Returns false if no drawable is available (e.g. minimised window).
    bool beginFrame(Frame& frame);
    void setFramesInFlight(u32 count);
    void setOffscreen(bool enabled) { offscreen_ = enabled; }
    void setFeedbackDiagnostics(u32 delayMs, u32 failFrame) {
        feedbackDelayMs_ = delayMs;
        feedbackFailFrame_ = failFrame;
    }
    [[nodiscard]] u32 gpuFailureCount() const { return gpuFailures_.load(); }

    /// End the frame's command buffer, commit every submission in order (the
    /// drawable is waited for before the first graphics commit and signalled
    /// after the last one), present and signal "frame done" on the graphics
    /// queue.
    void submitFrame(Frame& frame);

    /// Record the GPU time of the next `frames` frames (benchmark mode).
    void beginGpuTimeCapture(u32 frames);
    /// Wait for the captured frames and return their GPU times in ms.
    std::vector<float> endGpuTimeCapture();

    /// Staging memory for a loading-time upload.  If the staging ring is full
    /// the uploads queued so far are flushed first; oversized requests get a
    /// one-off buffer.  Valid until the flushUploads() that consumes it.
    [[nodiscard]] UploadRing::Slice stagingAllocate(u64 size, u64 alignment = 256);
    /// Queue GPU work (copies, mip generation) that reads staging slices.
    void enqueueUpload(std::function<void(MTL4::ComputeCommandEncoder*)> record);
    /// Run every queued upload in one command buffer, wait for it and recycle
    /// the staging ring.  Loading time only (blocks).
    void flushUploads();

    /// Record loading-time work, submit and wait for GPU completion. When
    /// gpuMs is non-null, also drain commit feedback and return its GPU span
    /// in milliseconds (not CPU wall time). Missing/failed feedback or invalid
    /// timestamps fail closed before staging/command allocator reuse. The
    /// default path creates no feedback callback or additional allocation.
    void submitAndWait(const std::function<void(MTL4::ComputeCommandEncoder*)>& record, float* gpuMs = nullptr);

    /// Block until every submitted frame has completed.
    void waitIdle();

    /// waitIdle() and release every deferred object now, then commit the
    /// residency sets so the memory is actually returned.  Only between frames
    /// (nothing recorded yet may reference them), e.g. on a bench switch.
    void collectGarbage();

    /// Commit pending residency changes now (they are otherwise committed
    /// with the next command buffer).  Residency sets keep removed
    /// allocations alive until this commit.
    void commitResidency() { flushResidency(); }

private:
    void flushResidency();
    struct FeedbackSpan;
    void onFrameFeedback(u64 index, MTL4::CommitFeedback *feedback, bool timed, bool graphics,
                         const std::shared_ptr<FeedbackSpan> &span);
    void waitForValue(u64 value);
    void waitForAsync(u64 value);

    CA::MetalLayer*        layer_       = nullptr;
    MTL::Device*           device_      = nullptr;
    MTL4::CommandQueue*    queue_       = nullptr;
    MTL4::CommandQueue*    asyncQueue_  = nullptr;
    MTL::SharedEvent*      graphicsTimeline_ = nullptr; // F2.6 cross-queue events
    MTL::SharedEvent*      asyncTimeline_    = nullptr;
    std::array<u64, METAL_FRAMES_IN_FLIGHT> asyncDone_{}; // per slot
    u64                    lastAsyncDone_ = 0;
    MTL::Library*          library_     = nullptr;
    MTL::LogState*         shaderLogState_ = nullptr; // F16-B0, owned (released in the destructor)
    MTL::SharedEvent*      frameEvent_  = nullptr;
    MTL::SharedEvent*      uploadEvent_ = nullptr;
    MTL4::CommandBuffer*   uploadCommandBuffer_ = nullptr;
    MTL4::CommandAllocator* uploadAllocator_ = nullptr;

    std::array<MTL4::CommandAllocator*, METAL_FRAMES_IN_FLIGHT> allocators_{};
    std::array<MTL4::CommandBuffer*, METAL_FRAMES_IN_FLIGHT> commandBuffers_{};
    std::array<u64, METAL_FRAMES_IN_FLIGHT> commandBufferGenerations_{};
    u64 residencyGeneration_ = 0, uploadCommandGeneration_ = 0, commandBufferRebuilds_ = 0;
    u64 missingDrawables_ = 0; // eighth review: beginFrame without a drawable
    // Objects released once frame `afterFrame` has completed: the frame being
    // recorded when deferRelease() was called, or -- between frames -- the
    // next one, which is conservative for every frame still in flight.
    struct PendingRelease {
        NS::Object*            object     = nullptr;
        const MTL::Allocation* evict      = nullptr; // removed from residency first
        u64                    afterFrame = 0;
    };
    std::vector<PendingRelease> pendingReleases_;
    struct PendingCall {
        std::function<void()> fn;
        u64                    afterFrame = 0;
    };
    std::vector<PendingCall> pendingCalls_;
    /// Release every entry whose frame is <= `completedFrame` (all if ~0).
    void releaseCompleted(u64 completedFrame);

    std::unique_ptr<ResidencyManager> residency_;
    std::unique_ptr<GpuMemory>  memory_;
    std::unique_ptr<UploadRing> frameUploads_;
    std::unique_ptr<UploadRing> staging_;
    std::vector<std::function<void(MTL4::ComputeCommandEncoder*)>> queuedUploads_;

    bool offscreen_ = false;
    std::array<MTL::Texture *, METAL_FRAMES_IN_FLIGHT> offscreenTargets_{};
    u32 framesInFlight_ = METAL_FRAMES_IN_FLIGHT;
    u32 feedbackDelayMs_ = 0, feedbackFailFrame_ = 0;
    std::atomic<u32> gpuFailures_{0};
    std::mutex feedbackMutex_;
    std::condition_variable feedbackDone_;
    u64 pendingFeedback_ = 0;
    std::atomic<u64>     feedbackCount_{0};
    std::atomic<float>   lastGpuMs_{0.0f};
    // Benchmark capture: frame index -> GPU ms, filled by commit feedback
    // handlers on a Metal thread.  Feedback can arrive after the frame event,
    // so the reader waits on the received count, not on waitIdle().
    std::mutex              gpuTimesMutex_;
    std::condition_variable gpuTimesCv_;
    std::vector<float>      gpuTimes_;
    u64                     gpuTimesFirst_    = 0;
    u64 lastGpuTimingFrame_ = ~u64{0};
    u32                     gpuTimesReceived_ = 0;
    bool apple9_         = false;
    bool apple10_        = false;
    bool forceApple9_    = false;
    MemoryBudget budget_;
    u64  frameIndex_     = 0;
    u64  uploadValue_    = 0;
    u32  width_          = 0;
    u32  height_         = 0;
};

} // namespace phosphor
