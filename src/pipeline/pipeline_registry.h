#pragma once

#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_key.h"

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace phosphor::pipe {

// ---------------------------------------------------------------------------
// PipelineRegistry -- portable bookkeeping of the pipeline cache (F3.2, F3.5).
//
// Threading model (the backend relies on it):
//   * add / find / get / drain / beginGeneration run on the RENDER thread only.
//   * post() may be called from any thread (compile workers).  Results become
//     visible only in the next drain(), called at the start of a frame, so a
//     frame never sees an object change while it is being encoded (encoding
//     threads only call get()).
//   * Objects are opaque (the backend's retained PSOs).  Every object the
//     registry drops -- a replaced fallback, a stale result, the previous
//     generation after a reload -- goes to the release callback, which the
//     Metal backend maps to MetalContext::deferRelease (frames in flight).
//
// Per entry: an optional FALLBACK object (the flexible pipeline specialised
// to the entry's output state, usable at once) and a FINAL object (archive hit
// or full compile).  get() returns final if present, else fallback, else null.
//
// Generations (hot reload, F3.6): beginGeneration() starts generation g+1.
// Every entry keeps serving its current objects; completions tagged g+1 are
// STAGED.  When every entry has a staged final object, drain() swaps all of
// them at once and releases the old ones.  If any g+1 completion failed, the
// whole generation is abandoned (staged objects released, old ones kept,
// reloadFailures++).  Completions tagged with an older generation than the
// current one are released and ignored.  An entry added while a reload is
// pending belongs to the pending generation: its completion is applied at
// once (it has nothing older to serve) and counts as staged.
// ---------------------------------------------------------------------------

using PipelineHandle = u32;
constexpr PipelineHandle INVALID_PIPELINE = ~0u;

enum class PipelineState : u8 {
    Pending,   // requested, nothing usable yet
    Fallback,  // serving the fallback object, final still compiling
    Ready,     // final object available
    Failed,    // final compile failed (fallback, if any, keeps serving)
};

/// How a FINAL object was obtained with respect to the archive (F3.5).
enum class ArchiveOutcome : u8 {
    NotTried,     // fallback results, or lookups skipped (--pipeline-sync, reload)
    Hit,          // served by the MTL4Archive: no compilation
    Miss,         // archive open, descriptor not found (or incompatible entry)
    Unavailable,  // no usable archive (absent, --no-pipeline-archive, rejected at open)
};

struct Completion {
    PipelineHandle handle     = INVALID_PIPELINE;
    u32            generation = 0;
    void*          object     = nullptr; // null = failure
    bool           fallback   = false;   // flexible specialisation (temporary)
    ArchiveOutcome archive    = ArchiveOutcome::NotTried;
    u32            compilerCalls = 0;    // MTL4Compiler invocations spent on this result
    float          compileMs  = 0.0f;    // wall time inside those invocations
};

struct PipelineStats {
    u32    requests           = 0; // entries added
    u32    archiveHits        = 0;
    u32    archiveMisses      = 0;
    u32    archiveUnavailable = 0;
    u32    compilerCalls      = 0; // every compiler invocation (full, flexible, specialisation)
    double compileMs          = 0.0;
    float  compileMsMax       = 0.0f;
    u32    fallbacksServed    = 0; // entries that served a fallback before their final object
    u64    fallbackDraws      = 0; // encodes that used a fallback object (noteFallbackUse)
    u64    lastFallbackFrame  = 0; // the frame (setFrame) of the last noteFallbackUse; meaningful when fallbackDraws > 0
    u32    renderThreadCompiles  = 0; // compiles the render thread waited for after startup
    double renderThreadCompileMs = 0.0;
    u32    failures           = 0; // failed completions (any generation)
    u32    swaps              = 0; // times an entry's served object changed
    u32    reloads            = 0; // generations committed after startup
    u32    reloadFailures     = 0; // generations abandoned
    u32    compileRetries     = 0; // transient compiler-service interruptions retried (compile_retry.h)

    /// Share of final results NOT served by the archive:
    /// (misses + unavailable) / (hits + misses + unavailable); 0 with no results.
    [[nodiscard]] float archiveMissRate() const;
};

/// "PIPELINES requests N | archive hits H, misses M, unavailable U (miss rate X%) |
///  compiler calls C (T ms, max X ms) | render-thread compiles R (T ms) |
///  fallbacks F (draws D) | failures E | reloads L (failed K) | compile retries N"
[[nodiscard]] std::string formatPipelineStats(const PipelineStats& stats);
/// JSON object with every field (embedded in the benchmark report).
/// `atStart` (F15.2): the counters when the measured frames started; the JSON then also carries "measured" (the deltas since:
/// requests, archiveMisses, compilerCalls, fallbackDraws, renderThreadCompiles), the budget numbers of warm runs.
[[nodiscard]] std::string pipelineStatsJson(const PipelineStats& stats, const PipelineStats* atStart = nullptr);

class PipelineRegistry {
public:
    using ReleaseFn = void (*)(void* context, void* object);

    /// `capacity` entries are reserved up front (no reallocation below it).
    explicit PipelineRegistry(u32 capacity = 256);
    ~PipelineRegistry(); // releases every object still held (and queued completions)

    PipelineRegistry(const PipelineRegistry&) = delete;
    PipelineRegistry& operator=(const PipelineRegistry&) = delete;

    void setReleaser(ReleaseFn release, void* context);

    // --- render thread -------------------------------------------------------
    [[nodiscard]] PipelineHandle find(PipelineKey key) const;
    /// New Pending entry (key must not exist); counts one request.  It belongs
    /// to the current generation, or to the pending one during a reload.
    PipelineHandle add(PipelineKey key, const PipelineDesc& desc);
    [[nodiscard]] u32                 size() const { return static_cast<u32>(entries_.size()); }
    [[nodiscard]] const PipelineDesc& desc(PipelineHandle h) const;
    [[nodiscard]] PipelineKey         key(PipelineHandle h) const;
    [[nodiscard]] PipelineState       state(PipelineHandle h) const;
    /// Final object, else fallback, else nullptr.  Safe from encoding threads
    /// between two drain() calls.
    [[nodiscard]] void*               get(PipelineHandle h) const;
    [[nodiscard]] bool                isFinal(PipelineHandle h) const;

    /// Apply the queued completions (see the class comment).  Returns how many
    /// entries changed the object they serve.
    u32 drain();

    /// Start generation g+1 (hot reload) and return it.
    u32 beginGeneration();
    [[nodiscard]] u32  generation() const { return generation_; }        // served
    [[nodiscard]] bool reloadPending() const { return pendingGeneration_ != generation_; }
    [[nodiscard]] u32  pendingGeneration() const { return pendingGeneration_; }

    /// Count an encode that used a fallback object (stats only).  `site` names the serving code for the opt-in trace
    /// (PHOSPHOR_TRACE_FALLBACK_USE=1 logs every use with its site: battery attempt 4 diagnosis, like PHOSPHOR_TRACE_GPU_ALLOCATIONS).
    void noteFallbackUse(const char* site = nullptr);
    /// The index of the frame being encoded (MetalContext::Frame::index, the index of --capture-linear-frame and of the particle
    /// steps): noteFallbackUse records it as PipelineStats::lastFallbackFrame, so a tool judges the fallback draws of the frames
    /// it captures, not of the whole run (closure attempt 7, WP EXCL: a key without --pipeline-sync draws its first frames with the
    /// generic pipeline by design, F3).
    void setFrame(u64 frame) { encodeFrame_ = frame; }
    void recordRenderThreadCompile(float ms);

    /// Count a retried transient compile failure (any compile thread).
    void noteCompileRetry() { compileRetries_.fetch_add(1, std::memory_order_relaxed); }

    [[nodiscard]] const PipelineStats& stats() const {
        stats_.compileRetries = compileRetries_.load(std::memory_order_relaxed);
        return stats_;
    }

    /// F16 R7 (third closing review, item 2; --debug-pipeline-delay N): the completions of the entries `chosen` selects are published
    /// `frames` frame drains late.  A frame drain is a drain() after advanceFrame() (PipelineCache::beginFrame); a completion drained
    /// at frame f is published by the drain of frame f + frames, in arrival order, before that drain's own completions.  A wait publishes
    /// at once: expedite(h) (PipelineCache::waitReady / waitFinal) and expediteAll() (waitAllReady / waitAllFinal) exempt the entries
    /// from the delay from then on, so a scene load never waits on it.  The exemption is per entry and never inherited: expediteAll()
    /// marks the entries that exist at the call (the ones the waiting load requested or found), an entry added later starts with
    /// `expedited` false and is delayed like any other run-time request (R7 residual review; doctest "expediteAll exempts only the
    /// entries that exist").  Rejected with --pipeline-sync (launch options).  Host-only and deterministic (no timing involved): a test hook
    /// that makes a run-time compile visible no earlier than `frames` frames after the frame its result arrived.  0 (default): off.
    using DelayChosenFn = bool (*)(const PipelineDesc&);
    void setPublishDelay(u32 frames, DelayChosenFn chosen) {
        delayFrames_ = frames;
        delayChosen_ = chosen;
    }
    void advanceFrame() { ++frame_; }
    void expedite(PipelineHandle h) {
        if (h < entries_.size()) entries_[h].expedited = true;
    }
    void expediteAll() {
        for (Entry& e : entries_) e.expedited = true;
    }
    /// Completions the delay held back so far (each counted once) and those still held.
    [[nodiscard]] u64 delayedCompletions() const { return delayedTotal_; }
    [[nodiscard]] size_t delayedPending() const { return delayed_.size(); }

    // --- any thread ------------------------------------------------------------
    void post(const Completion& completion);

private:
    struct Entry {
        PipelineKey  key = 0;
        PipelineDesc desc;
        PipelineState state = PipelineState::Pending;
        u32   generation = 0;       // generation of `final`/`fallback`
        void* fallback   = nullptr;
        void* final      = nullptr;
        void* staged     = nullptr; // pending-generation final object
        bool  servedFallback = false;
        bool  expedited      = false; // F16 R7: a wait asked for it, the publish delay no longer applies
    };
    struct Delayed {
        Completion completion;
        u64 due = 0; // the frame drain that publishes it
    };

    [[nodiscard]] bool addedDuringReload(const Entry& e) const {
        return reloadPending() && e.generation == pendingGeneration_;
    }
    void release(void* object) const;
    void publish(const Completion& c, u32& changed); // the statistics and the object of one completion (drain)
    void applyCurrent(Entry& e, const Completion& c, u32& changed);
    void abandonReload();
    void commitOrAbandonReload(u32& changed);

    std::vector<Entry> entries_;
    std::unordered_map<PipelineKey, PipelineHandle> byKey_;
    u32 generation_        = 0;
    u32 pendingGeneration_ = 0;
    u32 lastIssued_        = 0;      // highest generation number handed out
    bool reloadFailed_     = false;
    mutable PipelineStats stats_; // stats() folds in compileRetries_
    u64 encodeFrame_ = 0;         // setFrame (the encoded frame index; frame_ below counts R7's frame drains)
    std::atomic<u32> compileRetries_{0};

    ReleaseFn releaseFn_  = nullptr;
    void*     releaseCtx_ = nullptr;

    mutable std::mutex      mutex_;   // guards queue_
    std::vector<Completion> queue_;   // reserved; swapped with drained_ in drain()
    std::vector<Completion> drained_;

    // F16 R7 (third closing review, item 2): setPublishDelay
    u32 delayFrames_ = 0;
    DelayChosenFn delayChosen_ = nullptr;
    u64 frame_ = 0, delayedTotal_ = 0;
    std::vector<Delayed> delayed_;
};

} // namespace phosphor::pipe
