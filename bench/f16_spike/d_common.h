#pragma once

// F16 diagnostics spikes D1-D3 (docs: .scratch/f16/b0-spec.md, sections 7 and 8).  A MEASUREMENT TOOL, not engine code.
// Shared helpers: a library compiled with explicit CompileOptions (logging switch), a compute pipeline with a
// per-pipeline shader-validation option, a MTL4 command buffer begun with a LogState, a log collector and a bounded
// stderr capture.  Same rules as bench/soc/harness.h: output only through ctx.log(), GPU objects through soc::Context.

#include "harness.h"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace f16d {

using soc::u32;
using soc::u64;
using soc::u8;

/// Everything delivered to a MTL::LogState handler (thread-safe; the handler runs on a Metal queue).
struct LogCollector {
    struct Message {
        std::string subsystem, category, text;
        long level = 0;
    };
    std::mutex mutex;
    std::vector<Message> messages;
    std::atomic<u32> count{0};

    std::vector<Message> snapshot();
};

/// Log state with `level` and a 1 MiB buffer whose handler appends to `collector` (owned by the caller via shared_ptr;
/// the handler keeps its own reference).  Returns nullptr and fills `*error` on failure.  Released with the benchmark.
MTL::LogState* makeLogState(soc::Context& ctx, MTL::LogLevel level, const std::shared_ptr<LogCollector>& collector,
                            std::string* error);

/// Library from bench/f16_spike/shaders/<file> (no `#include "..."` inlining: the D shaders are self-contained), MSL 4.0,
/// compiled with `enableLogging` as MTL::CompileOptions::setEnableLogging.  nullptr + `*error` on a compile error.
MTL::Library* compileLibrary(soc::Context& ctx, const std::string& file, bool enableLogging, std::string* error);

/// Compute pipeline through MTL4::Compiler with MTL4::PipelineOptions::setShaderValidation(validation).
/// nullptr + `*error` on failure.  Released with the benchmark.
MTL::ComputePipelineState* makeCompute(soc::Context& ctx, MTL::Library* library, const std::string& function,
                                       MTL::ShaderValidation validation, std::string* error);

/// What one commit produced.
struct Outcome {
    bool completed = false;     // the event signalled within the timeout
    bool feedbackSeen = false;  // the commit feedback handler ran
    std::string feedbackError;  // MTL4::CommitFeedback::error() text, empty = none
    double gpuMs = 0;
};

/// One command buffer + allocator + event, reused: begin (optionally with a LogState), encode, commit with feedback,
/// wait at most `timeoutMs`.
class Rig {
public:
    explicit Rig(soc::Context& ctx);
    ~Rig();
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;

    Outcome run(MTL::LogState* logState, const std::function<void(MTL4::CommandBuffer*)>& encode, u32 timeoutMs = 10000);

private:
    soc::Context& ctx_;
    MTL4::CommandAllocator* allocator_ = nullptr;
    MTL4::CommandBuffer* cmd_ = nullptr;
    MTL::SharedEvent* event_ = nullptr;
    u64 value_ = 0;
};

/// Encode one compute dispatch (1D) of `pipeline` with up to 3 buffer addresses bound at 0..2 of ctx.table().
void encodeDispatch(soc::Context& ctx, MTL4::CommandBuffer* cmd, MTL::ComputePipelineState* pipeline,
                    const std::vector<u64>& addresses, u32 threads, u32 threadsPerGroup);

/// Wait (bounded, `maxMs`) until `collector` has at least `expected` messages and then a short settling time, so late
/// messages are counted too.  Returns the final count.
u32 settleLogs(const std::shared_ptr<LogCollector>& collector, u32 expected, u32 maxMs = 2000);

/// Captures what the process writes to stderr (fd 2) into a temporary file between begin() and end().
class StderrCapture {
public:
    void begin();
    std::string end(); // restores fd 2, returns the text (truncated to 16 KiB)
private:
    int saved_ = -1;
    std::string path_;
};

bool contains(const std::string& text, const char* needle);

} // namespace f16d
