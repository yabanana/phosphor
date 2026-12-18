// F16-D1: does MSL logging (metal_logging, os_log_default.log_info) reach a MTL::LogState handler when a MTL4 command
// buffer is begun with MTL4::CommandBufferOptions::setLogState and the library was compiled with
// MTL::CompileOptions::setEnableLogging(true)?  Serves the diagnostic switch `--debug-shader-log PASS`
// (.scratch/f16/b0-spec.md sections 7 and 8).  A MEASUREMENT TOOL, not engine code.
//
// Cases (64-thread compute kernel d1_log, the first 8 threads log "thread %u value %u" with the value read from an input buffer):
//   A positive : library with logging, log state on the command buffer  -> exactly 8 messages, each content-checked
//                (every tid 0..7 once, value == input[tid]).
//   B control  : library with logging, a log state exists (handler attached) but the command buffer has NO log state -> 0 messages.
//   C control  : library WITHOUT logging, log state on the command buffer                                          -> 0 messages.
//   D levels   : kernel d1_levels logs at debug/info/default/error/fault; log state levels Debug, Info, Error: how many
//                messages arrive and with which level numbers (informational, recorded in the log lines).
// In every case the kernel stores in[tid]+1 to an output buffer, so a missing message is not a kernel that did not run.
// Negative control: B and C deliver 0 messages and ran; the positive case must deliver the expected count (Failed otherwise).

#include "d_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

namespace soc {
namespace {

using namespace f16d;

constexpr u32 kThreads = 64, kLogged = 8;

struct Caseresult {
    u32 messages = 0;
    bool kernelRan = false;
    Outcome outcome;
    std::string logStateError;
};

bool checkOutput(MTL::Buffer* in, MTL::Buffer* out, u32 n) {
    const auto* i = static_cast<const u32*>(in->contents());
    const auto* o = static_cast<const u32*>(out->contents());
    for (u32 t = 0; t < n; ++t)
        if (o[t] != i[t] + 1u) return false;
    return true;
}

void benchShaderLog(Context& ctx, Report& rep) {
    for (const char* name : {"MTL_LOG_LEVEL", "MTL_LOG_TO_STDERR", "MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION", "MTL_LOG_BUFFER_SIZE"}) {
        const char* v = std::getenv(name);
        ctx.log("F16-D1 env %s=%s", name, v ? v : "(unset)");
    }

    std::string error;
    MTL::Library* logLib = compileLibrary(ctx, "d1_shader_log.metal", true, &error);
    if (!logLib) {
        rep.status(Status::Failed, "library with logging does not compile at run time: " + error);
        rep.negative(false, "no library");
        return;
    }
    MTL::Library* plainLib = compileLibrary(ctx, "d1_shader_log.metal", false, &error);
    if (!plainLib) {
        rep.status(Status::Failed, "library without logging does not compile at run time: " + error);
        rep.negative(false, "no control library");
        return;
    }
    MTL::ComputePipelineState* logPso   = makeCompute(ctx, logLib, "d1_log", MTL::ShaderValidationDefault, &error);
    MTL::ComputePipelineState* plainPso = logPso ? makeCompute(ctx, plainLib, "d1_log", MTL::ShaderValidationDefault, &error) : nullptr;
    MTL::ComputePipelineState* levelPso = plainPso ? makeCompute(ctx, logLib, "d1_levels", MTL::ShaderValidationDefault, &error) : nullptr;
    if (!levelPso) {
        rep.status(Status::Failed, "pipeline creation failed: " + error);
        rep.negative(false, "no pipeline");
        return;
    }

    MTL::Buffer* in = ctx.randomBuffer(kThreads * 4);
    // keep the values small and distinct so the content check is meaningful
    {
        auto* p = static_cast<u32*>(in->contents());
        for (u32 t = 0; t < kThreads; ++t) p[t] = 1000u + t * 7u + (p[t] & 3u);
    }
    MTL::Buffer* out    = ctx.buffer(kThreads * 4);
    MTL::Buffer* count  = ctx.buffer(16);
    *static_cast<u32*>(count->contents()) = kLogged;

    Rig rig(ctx);

    auto runLog = [&](MTL::ComputePipelineState* pso, bool attachState, MTL::LogLevel level, const std::shared_ptr<LogCollector>& col,
                      Caseresult& res) {
        std::memset(out->contents(), 0, kThreads * 4);
        MTL::LogState* state = makeLogState(ctx, level, col, &res.logStateError);
        if (!state) return;
        res.outcome = rig.run(attachState ? state : nullptr, [&](MTL4::CommandBuffer* cmd) {
            encodeDispatch(ctx, cmd, pso, {in->gpuAddress(), out->gpuAddress(), count->gpuAddress()}, kThreads, kThreads);
        });
        res.messages  = settleLogs(col, attachState ? kLogged : 0);
        res.kernelRan = res.outcome.completed && checkOutput(in, out, kThreads);
    };

    // A positive.
    auto colA = std::make_shared<LogCollector>();
    Caseresult a;
    runLog(logPso, true, MTL::LogLevelDebug, colA, a);
    bool contentOk = true;
    std::string contentWhy;
    {
        std::set<u32> seen;
        const auto* inv = static_cast<const u32*>(in->contents());
        for (const auto& m : colA->snapshot()) {
            unsigned t = 0, v = 0;
            if (std::sscanf(m.text.c_str(), "thread %u value %u", &t, &v) != 2 || t >= kLogged || v != inv[t] || !seen.insert(t).second) {
                contentOk = false;
                if (contentWhy.empty()) contentWhy = "unexpected message '" + m.text + "'";
            }
        }
        if (seen.size() != kLogged && contentWhy.empty()) contentWhy = "saw " + std::to_string(seen.size()) + " distinct threads";
        if (seen.size() != kLogged) contentOk = false;
    }
    ctx.log("F16-D1 A positive (logging library, log state on the command buffer): %u messages (expected %u), kernel ran %d, content %s%s, "
            "feedback error '%s', log state error '%s'",
            a.messages, kLogged, a.kernelRan, contentOk ? "OK" : "WRONG: ", contentOk ? "" : contentWhy.c_str(),
            a.outcome.feedbackError.c_str(), a.logStateError.c_str());
    for (const auto& m : colA->snapshot()) {
        ctx.log("F16-D1 A   message: subsystem='%s' category='%s' level=%ld text='%s'", m.subsystem.c_str(), m.category.c_str(), m.level, m.text.c_str());
        break; // one sample line; the full count is above
    }

    // B control: handler attached to a log state, command buffer without a log state.
    auto colB = std::make_shared<LogCollector>();
    Caseresult b;
    runLog(logPso, false, MTL::LogLevelDebug, colB, b);
    ctx.log("F16-D1 B control (logging library, NO log state on the command buffer): %u messages (expected 0), kernel ran %d, feedback error '%s'",
            b.messages, b.kernelRan, b.outcome.feedbackError.c_str());

    // C control: library compiled without logging, log state on the command buffer.
    auto colC = std::make_shared<LogCollector>();
    Caseresult c;
    runLog(plainPso, true, MTL::LogLevelDebug, colC, c);
    ctx.log("F16-D1 C control (library WITHOUT logging, log state on the command buffer): %u messages (expected 0), kernel ran %d, feedback error '%s'",
            c.messages, c.kernelRan, c.outcome.feedbackError.c_str());

    // D levels: informational.
    const struct {
        MTL::LogLevel level;
        const char* name;
    } kLevels[] = {{MTL::LogLevelDebug, "Debug"}, {MTL::LogLevelInfo, "Info"}, {MTL::LogLevelError, "Error"}};
    for (const auto& lv : kLevels) {
        auto col = std::make_shared<LogCollector>();
        std::string err;
        MTL::LogState* state = makeLogState(ctx, lv.level, col, &err);
        if (!state) {
            ctx.log("F16-D1 D levels state=%s: %s", lv.name, err.c_str());
            continue;
        }
        Outcome o = rig.run(state, [&](MTL4::CommandBuffer* cmd) {
            encodeDispatch(ctx, cmd, levelPso, {out->gpuAddress()}, 8, 8);
        });
        const u32 n = settleLogs(col, 5);
        std::string detail;
        for (const auto& m : col->snapshot()) detail += "[" + m.subsystem + "/" + m.category + " L" + std::to_string(m.level) + " '" + m.text + "'] ";
        ctx.log("F16-D1 D levels (state level %s): %u of 5 messages, completed %d, feedback error '%s': %s", lv.name, n, o.completed,
                o.feedbackError.c_str(), detail.c_str());
    }

    const bool positive = a.messages == kLogged && contentOk && a.kernelRan;
    const bool controls = b.messages == 0 && c.messages == 0 && b.kernelRan && c.kernelRan;
    rep.value("A.messages", "messages", double(a.messages));
    rep.value("B.messages", "messages", double(b.messages), {}, false);
    rep.value("C.messages", "messages", double(c.messages), {}, false);
    if (!positive)
        rep.status(Status::Failed, "positive case: " + std::to_string(a.messages) + " messages (expected " + std::to_string(kLogged) + "), kernel ran " +
                                       std::to_string(a.kernelRan) + (contentOk ? "" : ", " + contentWhy));
    rep.negative(controls, "without logging library: " + std::to_string(c.messages) + " messages, without a command-buffer log state: " + std::to_string(b.messages) +
                               " messages (both must be 0 and the kernel must have run: " + std::to_string(b.kernelRan && c.kernelRan) + ")");
    rep.note("API: MTL::CompileOptions::setEnableLogging, Device::newLogState, LogState::addLogHandler, MTL4::CommandBufferOptions::setLogState; "
             "offline: metal -std=metal4.0 -fmetal-enable-logging (os_log is a no-op without __METAL_ENABLE_LOGGING__)");
}

} // namespace

SOC_BENCH("F16-D1", "shader_log", "MSL os_log reaching a LogState on MTL4 command buffers (library compiled with logging)", benchShaderLog);

} // namespace soc
