#pragma once
#include <future>

#include "core/types.h"
#include "pipeline/compile_queue.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/feature_serve.h" // F16.46 (WP UNION) review round 3 (LIT): unionPipelineReady (gateReady)

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace MTLFX {
class TemporalScalerDescriptor;
class TemporalDenoisedScalerDescriptor;
}
namespace MTL4FX {
class TemporalScaler;
class TemporalDenoisedScaler;
}

namespace phosphor {

class MetalContext;
class TemporalWorker;

// ---------------------------------------------------------------------------
// PipelineCache -- Metal 4 pipeline creation off the render thread (F3).
//
// Every pipeline of the engine is requested here with a portable
// pipe::PipelineDesc and used through a stable handle.  The render thread
// never calls the compiler or the archive after startup (O9):
//
//   request(desc)  -> new entry -> job on the compile threads (F3.1:
//                     maximumConcurrentCompilationTaskCount workers, QoS
//                     utility, lower than the render thread's):
//     1. MTL4Archive lookup of the full descriptor (F3.4) -> final object;
//     2. on a miss (F3.5, reason recorded) the full compile.  Meanwhile the
//        renderer draws a new variant with its GENERIC pipeline (same output
//        state, already final, bit-identical to the pre-F3 forward).  Only
//        when no generic pipeline with that output state is ready does the
//        request get a Metal 4 FLEXIBLE fallback: the generic variant
//        compiled once with an unspecialized output state and specialised
//        to the real one (newRenderPipelineStateBySpecialization, F3.2).
//        Measured: that path makes the validation layer warn and changes up
//        to 300k pixels by 1 LSB, so it is the exception, not the rule
//        (--debug-flexible-pipelines forces it).
//   beginFrame()   -> results become visible at frame start only; replaced
//                     objects go through MetalContext::deferRelease, so
//                     frames in flight keep theirs.  Passes look their
//                     pipeline up by handle while encoding, so the cached
//                     render graph never needs recompiling.
//
// Startup: waitReady()/waitAllFinal() block before the first frame.
// Harvest (--harvest-pipelines): the compiler records every descriptor with a
// MTL4PipelineDataSetSerializer, written as a .mtl4-json script for metal-tt
// (the archive is ignored so that every pipeline is really compiled).
// Hot reload (F3.6): reload(library) recompiles every entry against the new
// library as a new generation, committed atomically at a frame start.
// --pipeline-sync (negative control) resolves requests on the render thread.
// ---------------------------------------------------------------------------

class PipelineCache {
public:
    struct Options {
        std::string archivePath;          // empty: no archive
        std::string harvestPath;          // non-empty: record descriptors
        bool        sync           = false;
        bool        interactiveQos = false; // negative control (F3.1)
        bool        fallbackOnly   = false; // debug: never apply final objects
        u32         debugXpcFail   = 0;     // debug: first N compile attempts fail with a synthetic XPC interruption
        bool        specularMs     = false; // --specular-ms: shading pipelines (forward_*, resolve) get SPECULAR_MS = 1 (variants.def)
        // F16 R7 (third closing review, item 2): --debug-pipeline-delay N -- the entries `publishDelayChosen` selects publish their
        // results N frames late (pipe::PipelineRegistry::setPublishDelay; waits are exempt).  0: off.
        u32         publishDelay   = 0;
        pipe::PipelineRegistry::DelayChosenFn publishDelayChosen = nullptr;
        // F16.46 (WP UNION): FeaturePipelines::serve binds a slot's last final pipeline for a smaller union while the new one compiles
        // (renderer/feature_serve.h); false under --debug-transparency-corrupt union-unwaited (the state before WP UNION).
        bool        featureLastFinal = true;
    };

    PipelineCache(MetalContext& context, const Options& options);
    ~PipelineCache();

    PipelineCache(const PipelineCache&) = delete;
    PipelineCache& operator=(const PipelineCache&) = delete;

    /// Handle of `desc` (render thread).  A new descriptor starts resolving on
    /// the compile threads; its object appears at a later beginFrame().
    /// `loading`: the caller waits for the final object (loading time, like
    /// startup requests): no flexible fallback is specialised for it.
    pipe::PipelineHandle request(const pipe::PipelineDesc& desc, bool loading = false);

    /// Block until the entry has a usable object (fallback or final).  Startup
    /// and loading only.
    void waitReady(pipe::PipelineHandle handle);
    /// F16 R7 (second closing review, item 6): block until the entry has its final object (or failed), not merely a flexible fallback
    /// object; under fallbackOnly (--debug-flexible-pipelines, engine.cpp: the final object never replaces the fallback) until it is
    /// usable.
    /// Loading only (load-time prewarms whose purpose is a final pipeline on a later frame).
    void waitFinal(pipe::PipelineHandle handle);
    /// Block until every requested entry is usable (fallback or final); throws
    /// if one failed without a fallback.  Startup only.
    void waitAllReady();
    /// Block until every requested entry has its final object (or failed).
    void waitAllFinal();
    /// F16 R7 residual review (INFO, --debug-pipeline-delay): PipelineRegistry::delayedCompletions / delayedPending (the exit line).
    [[nodiscard]] u64    delayedCompletions() const { return registry_.delayedCompletions(); }
    [[nodiscard]] size_t delayedPending() const { return registry_.delayedPending(); }

    [[nodiscard]] MTL::RenderPipelineState*  render(pipe::PipelineHandle h) const;
    [[nodiscard]] MTL::ComputePipelineState* compute(pipe::PipelineHandle h) const;
    [[nodiscard]] bool isFinal(pipe::PipelineHandle h) const { return registry_.isFinal(h); }
    /// True when the entry's compilation failed (no final object will come).  F16 R7 (third closing review, item 5) reads it too; an
    /// out-of-range handle is not failed.
    /// F16.46 (WP UNION): Options::featureLastFinal.
    [[nodiscard]] bool featureLastFinal() const { return options_.featureLastFinal; }
    [[nodiscard]] bool failed(pipe::PipelineHandle h) const { return h < registry_.size() && registry_.state(h) == pipe::PipelineState::Failed; }
    /// F16 R7 (third closing review, item 5): what waitFinal() accepts besides a final object -- under fallbackOnly
    /// (--debug-flexible-pipelines: the final object never replaces the fallback) a usable object.
    [[nodiscard]] bool fallbackOnlyUsable(pipe::PipelineHandle h) const { return options_.fallbackOnly && registry_.get(h) != nullptr; }
    /// F16.46 (WP UNION) review round 3 (LIT): the BLEND gate's readiness of one pipeline (both halves, every term), the union owners'
    /// rule (renderer/feature_serve.h unionPipelineReady): final, failed (it never becomes final: the gate stops waiting, and the frame
    /// serves what it serves for a missing pipeline -- directive R20's passes encode nothing, a counted skipped draw), or usable under
    /// fallbackOnly (--debug-flexible-pipelines: the final object never replaces the flexible one, which the frame binds; a final-only
    /// pipeline -- compute, explicit imageblock -- is final there too).  An invalid handle (not requested) is not ready.
    [[nodiscard]] bool gateReady(pipe::PipelineHandle h) const {
        return h != pipe::INVALID_PIPELINE && unionPipelineReady(true, isFinal(h), failed(h), fallbackOnlyUsable(h));
    }
    /// True when the handle has an object to bind now (final or a fallback).
    /// Compute pipelines have no fallback object: until they compile this is false.
    [[nodiscard]] bool available(pipe::PipelineHandle h) const { return registry_.get(h) != nullptr; }
    /// F16 ticket 13a: the descriptor `h` was requested with (after the --specular-ms patch); a copy (the registry may grow).
    [[nodiscard]] pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const { return registry_.desc(h); }

    /// Frame start (render thread): apply finished compilations.  Returns the
    /// number of entries whose object changed.
    u32 beginFrame();
    /// Count a draw/dispatch that used a fallback object.
    void noteFallbackUse(const char* site = nullptr) { registry_.noteFallbackUse(site); }
    void setFrame(u64 frame) { registry_.setFrame(frame); } // PipelineRegistry::setFrame (closure attempt 7, WP EXCL)
    /// Mark the end of startup: from now on compiles the render thread waits
    /// for are reported as render-thread compiles (hitches).
    void startupDone() { startupDone_ = true; }

    [[nodiscard]] const pipe::PipelineStats& stats() const { return registry_.stats(); }
    [[nodiscard]] u32  workerCount() const;
    [[nodiscard]] u32  entryCount() const { return registry_.size(); }
    /// Render-thread time spent inside request() so far (ms).
    [[nodiscard]] double requestMs() const { return requestMs_; }
    [[nodiscard]] bool archiveLoaded() const { return archive_ != nullptr; }
    [[nodiscard]] const std::string& archiveStatus() const { return archiveStatus_; }

    // F8: framework compilation shares the utility-QoS workers/compiler.
    // The future owns its result; discarding an obsolete request releases it.
    std::future<std::shared_ptr<MTL4FX::TemporalScaler>>
    requestTemporalScaler(MTLFX::TemporalScalerDescriptor *descriptor);

    // Destroy a scaler on a utility worker: its deallocation waits for MetalFX
    // initialisation running on other threads (up to ~150 ms measured on the
    // render thread). The GPU must already be done with it.
    void retireTemporalScaler(std::shared_ptr<MTL4FX::TemporalScaler> scaler);

#if defined(PHOSPHOR_METALFX_DENOISED_FACTORY) && PHOSPHOR_METALFX_DENOISED_FACTORY && !defined(PHOSPHOR_DISABLE_METALFX_DENOISED) && \
    __has_include(<MetalFX/MTL4FXTemporalDenoisedScaler.hpp>)
#define PHOSPHOR_METALFX_DENOISED_GATEWAY_AVAILABLE 1
    // F13 gateway: no ordinary TemporalScaler casts or F8 cycle workaround.
    std::future<std::shared_ptr<MTL4FX::TemporalDenoisedScaler>>
    requestTemporalDenoisedScaler(MTLFX::TemporalDenoisedScalerDescriptor* descriptor);
    void retireTemporalDenoisedScaler(std::shared_ptr<MTL4FX::TemporalDenoisedScaler> scaler);
#endif

    std::future<std::shared_ptr<TemporalWorker>> requestTemporalWorker(std::shared_ptr<TemporalWorker> worker);

    // --- F3.4 harvest -----------------------------------------------------------
    [[nodiscard]] bool harvesting() const { return serializer_ != nullptr; }
    [[nodiscard]] u32 generation() const { return registry_.generation(); }
    /// Write the recorded descriptors (every compile so far) as a pipelines
    /// script; false on error (logged).
    bool writeHarvest();

    // --- F3.6 hot reload ------------------------------------------------------
    /// Recompile every entry against `library` (retained by the cache) as a
    /// new generation; false if a reload is already pending.
    bool reload(MTL::Library* library);
    [[nodiscard]] bool reloadPending() const { return registry_.reloadPending(); }
    /// Library of the generation being served.
    [[nodiscard]] MTL::Library* library() const { return library_; }
    /// --specular-ms: the shading pipelines run with SPECULAR_MS = 1 (CPU references of their outputs need it).
    [[nodiscard]] bool specularMs() const { return options_.specularMs; }

private:
    struct Job; // resolution of one entry for one generation

    void submit(pipe::PipelineHandle handle, const pipe::PipelineDesc& desc, u32 generation,
                MTL::Library* library, bool allowFallback);
    void resolve(pipe::PipelineHandle handle, const pipe::PipelineDesc& desc, u32 generation,
                 MTL::Library* library, bool allowFallback);
    /// Post a completion and wake the render thread if it is waiting.
    void complete(const pipe::Completion& completion);
    /// The failure handler of a compile job: without it a job that throws would leave its entry pending forever.
    pipe::CompileQueue::Job failOnThrow(pipe::PipelineHandle handle, u32 generation, std::string label);
    void noteComputeLimits(const pipe::PipelineDesc& desc, const void* opaque) const; // debug log, env PHOSPHOR_LOG_COMPUTE_LIMITS
    /// Flexible pipeline of `generic` for `library` (compiled once, shared).
    MTL::RenderPipelineState* flexibleBase(const pipe::PipelineDesc& generic, MTL::Library* library,
                                           u32& compilerCalls, float& compileMs);
    /// One compiler call with the bounded retry of transient compiler-service
    /// interruptions and the --debug-pipeline-xpc-fail injection.  `call`
    /// returns the created object or nullptr and sets the error.
    NS::Object* compileWithRetry(const std::string& label, NS::Error** error,
                                 const std::function<NS::Object*(NS::Error**)>& call);
    std::atomic<u32> xpcFailBudget_{0};
    NS::Object* compileFinal(const pipe::PipelineDesc& desc, MTL::Library* library, NS::Error** error);
    NS::Object* archiveLookup(const pipe::PipelineDesc& desc, MTL::Library* library, NS::Error** error);
    void waitForCompletions(const std::function<bool()>& done);
    /// Apply completions (render thread) and finish a committed/abandoned reload.
    u32 drain();

    MetalContext&        context_;
    Options              options_;
    MTL4::Compiler*      compiler_   = nullptr;
    // SDK scaler construction enters the compiler's lazy ML class cache.
    // Keep those coarse factory calls serialized; ordinary PSO jobs and all
    // per-frame encoding remain parallel/asynchronous.
    std::mutex sdkFactoryMutex_;
    MTL4::Archive*       archive_    = nullptr;
    MTL4::PipelineDataSetSerializer* serializer_ = nullptr;
    MTL::Library*        library_        = nullptr; // served generation
    MTL::Library*        pendingLibrary_ = nullptr; // reload in progress
    u32                  pendingGeneration_ = 0;
    std::string          archiveStatus_;
    bool                 startupDone_ = false;
    double               requestMs_   = 0.0;

    pipe::PipelineRegistry             registry_;
    std::unique_ptr<pipe::CompileQueue> queue_;

    // Completion signal for the blocking waits (startup, sync mode).
    std::mutex              waitMutex_;
    std::condition_variable waitCv_;
    u64                     posted_ = 0;

    // Flexible base pipelines per (generic key, library).
    std::mutex flexibleMutex_;
    struct FlexibleBase {
        MTL::Library*             library  = nullptr; // not retained: identity only
        MTL::RenderPipelineState* pipeline = nullptr;
    };
    std::unordered_map<u64, FlexibleBase> flexible_;
    std::unordered_map<u64, std::unique_ptr<std::once_flag>> flexibleOnce_;
    bool pruneFlexible_ = false; // a reload ended: drop the bases of the library not served
    /// Release the flexible bases of libraries no longer served, once no job
    /// can still use them (render thread).
    void pruneFlexibleBases();
};

} // namespace phosphor
