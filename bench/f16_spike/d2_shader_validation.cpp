// F16-D2: per-pipeline shader validation (MTL4::PipelineOptions::setShaderValidation) on ONE compute pipeline, with a
// deliberate out-of-bounds store.  Serves `--debug-shader-validation PASS` (.scratch/f16/b0-spec.md sections 7, 8).
// A MEASUREMENT TOOL, not engine code.
//
// Memory layout (nothing outside the spike's own allocation is ever written): one placement MTL::Heap holding
//   target  256 B (64 words)   <- the buffer bound to the kernel; its length is exactly 256 B
//   tail    256 B at the next heap-buffer alignment boundary after target (the out-of-bounds stores of the faulty
//                              case land in the gap and in this buffer, which only the spike owns and reads back)
//   guard   256 B further on   <- must never change (checked in every case)
// ASSUMPTION (to be confirmed on the device): shader validation checks a store against the length of the BUFFER bound at
// the argument-table slot (not against the whole allocation or heap), so a store at byte offset >= 256 of `target` is
// reported although the address lies inside the heap.  If it only tracks resident allocations (the heap), case A is
// not reported and the spike says so (Failed): then the per-pipeline switch cannot catch buffer overruns inside a heap.
//
// Cases (compute, <= ~4400 threads each, every dispatch bounded; stderr is captured around each run):
//   C false-positive control : validation Enabled on the CORRECT function d2_ok (count = 64)        -> not reported
//   E in-bounds run           : validation Enabled on the faulty-capable d2_oob with count = 64      -> not reported
//   B negative control        : validation Disabled on d2_oob with the out-of-bounds count           -> not reported (the stores land in tail)
//   B2 default (informational): ShaderValidationDefault on d2_oob, out-of-bounds count            -> recorded (reported only if MTL_SHADER_VALIDATION=1)
//   D constant array          : program-scope `constant` table read in a compute kernel, validation Enabled vs Disabled vs CPU
//   A positive                : validation Enabled on d2_oob with the out-of-bounds count            -> expected: reported   (run LAST: may abort)
// "Reported" = any of: MTL4::CommitFeedback::error(), a message on a LogState attached to the command buffer, or text on stderr
// mentioning validation / bounds.  Each channel is logged separately.  A surviving process is itself a result: the line
// "F16-D2 A ..." says whether the process continued.

#include "d_common.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace soc {
namespace {

using namespace f16d;

struct Params {
    u32 count, pad0, pad1, pad2;
};

struct Report3 {
    Outcome outcome;
    u32 logMessages = 0;
    std::string firstLog;
    std::string stderrText;
    bool stderrKeyword = false;
    bool reported() const { return !outcome.feedbackError.empty() || logMessages > 0 || stderrKeyword; }
    bool completed() const { return outcome.completed; }
};

bool hasKeyword(const std::string& text) {
    std::string t = text;
    std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return std::tolower(c); });
    return t.find("validation") != std::string::npos || t.find("bounds") != std::string::npos || t.find("out-of-bounds") != std::string::npos;
}

std::string oneLine(std::string s, size_t max = 400) {
    for (char& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    if (s.size() > max) s.resize(max);
    return s;
}

u64 roundUp(u64 v, u64 a) { return a ? (v + a - 1) / a * a : v; }

void benchValidation(Context& ctx, Report& rep) {
    MTL::Device* dev = ctx.device();
    std::string error;
    MTL::Library* lib = compileLibrary(ctx, "d2_shader_validation.metal", false, &error);
    if (!lib) {
        rep.status(Status::Failed, "d2 library: " + error);
        rep.negative(false, "no library");
        return;
    }
    struct Pso {
        const char* name;
        const char* function;
        MTL::ShaderValidation validation;
        MTL::ComputePipelineState* pso = nullptr;
    };
    Pso pCorrect{"ok+enabled", "d2_ok", MTL::ShaderValidationEnabled};
    Pso pInBounds{"oob+enabled", "d2_oob", MTL::ShaderValidationEnabled};
    Pso pDisabled{"oob+disabled", "d2_oob", MTL::ShaderValidationDisabled};
    Pso pDefault{"oob+default", "d2_oob", MTL::ShaderValidationDefault};
    Pso pFaulty{"oob+enabled(faulty)", "d2_oob", MTL::ShaderValidationEnabled};
    Pso pConstOn{"const+enabled", "d2_const", MTL::ShaderValidationEnabled};
    Pso pConstOff{"const+disabled", "d2_const", MTL::ShaderValidationDisabled};
    for (Pso* p : {&pCorrect, &pInBounds, &pDisabled, &pDefault, &pFaulty, &pConstOn, &pConstOff}) {
        p->pso = makeCompute(ctx, lib, p->function, p->validation, &error);
        if (!p->pso) {
            rep.status(Status::Failed, std::string("pipeline ") + p->name + ": " + error);
            rep.negative(false, "no pipeline");
            return;
        }
        ctx.log("F16-D2 pipeline %s created (shaderValidation option %ld)", p->name, long(p->validation));
    }

    // --- heap layout -----------------------------------------------------------
    const MTL::ResourceOptions ro = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked;
    const MTL::SizeAndAlign sa    = dev->heapBufferSizeAndAlign(256, ro);
    const u64 align               = std::max<u64>(sa.align, 256);
    const u64 tailOff             = roundUp(256, align);
    const u64 guardOff            = roundUp(tailOff + std::max<u64>(sa.size, 256), align);
    const u64 heapSize            = roundUp(guardOff + std::max<u64>(sa.size, 256), 16384);
    MTL::HeapDescriptor* hd       = MTL::HeapDescriptor::alloc()->init();
    hd->setType(MTL::HeapTypePlacement);
    hd->setStorageMode(MTL::StorageModeShared);
    hd->setHazardTrackingMode(MTL::HazardTrackingModeUntracked);
    hd->setSize(heapSize);
    MTL::Heap* heap = ctx.heap(hd);
    hd->release();
    MTL::Buffer* target = heap->newBuffer(256, ro, 0);
    MTL::Buffer* tail   = heap->newBuffer(256, ro, tailOff);
    MTL::Buffer* guard  = heap->newBuffer(256, ro, guardOff);
    if (!target || !tail || !guard) {
        rep.status(Status::Failed, "heap placement buffers could not be created");
        rep.negative(false, "no buffers");
        return;
    }
    ctx.keep(target);
    ctx.keep(tail);
    ctx.keep(guard);
    ctx.log("F16-D2 layout: heapBufferSizeAndAlign(256) = {size %lu, align %lu}; tail at +%lu, guard at +%lu, heap %lu B; target length %lu",
            static_cast<unsigned long>(sa.size), static_cast<unsigned long>(sa.align), static_cast<unsigned long>(tailOff),
            static_cast<unsigned long>(guardOff), static_cast<unsigned long>(heapSize), static_cast<unsigned long>(target->length()));

    const u32 tailWords  = static_cast<u32>(tailOff / 4);
    const u32 oobCount   = tailWords + 64; // thread t stores word t of `target`: words 64.. are past its 256 B
    const u32 inCount    = 64;
    MTL::Buffer* params  = ctx.buffer(16);
    Rig rig(ctx);
    bool guardIntact = true;

    auto fillMemory = [&] {
        std::memset(target->contents(), 0x11, 256);
        std::memset(tail->contents(), 0x22, 256);
        std::memset(guard->contents(), 0x33, 256);
    };
    auto tailWritten = [&] {
        const auto* t = static_cast<const u32*>(tail->contents());
        u32 n = 0;
        for (u32 i = 0; i < 64; ++i) n += (t[i] >> 24) == 0xD2u;
        return n;
    };
    auto checkGuard = [&] {
        const auto* g = static_cast<const u8*>(guard->contents());
        for (u32 i = 0; i < 256; ++i)
            if (g[i] != 0x33) return false;
        return true;
    };

    auto runCase = [&](const char* label, MTL::ComputePipelineState* pso, u32 count) {
        fillMemory();
        static_cast<Params*>(params->contents())->count = count;
        std::string err;
        auto col = std::make_shared<LogCollector>();
        MTL::LogState* state = makeLogState(ctx, MTL::LogLevelDebug, col, &err);
        Report3 r;
        ctx.log("F16-D2 running %s (count %u)", label, count);
        StderrCapture cap;
        cap.begin();
        r.outcome = rig.run(state, [&](MTL4::CommandBuffer* cmd) {
            encodeDispatch(ctx, cmd, pso, {target->gpuAddress(), params->gpuAddress()}, count, 64);
        });
        r.logMessages = settleLogs(col, 0, 300);
        r.stderrText  = cap.end();
        r.stderrKeyword = hasKeyword(r.stderrText);
        const auto msgs = col->snapshot();
        if (!msgs.empty()) r.firstLog = msgs.front().text;
        guardIntact = guardIntact && checkGuard();
        ctx.log("F16-D2 %s: completed %d, feedback error '%s', log-state messages %u ('%s'), stderr %zu B%s ('%s'), words stored in tail %u/64, guard %s",
                label, r.outcome.completed, oneLine(r.outcome.feedbackError).c_str(), r.logMessages, oneLine(r.firstLog).c_str(),
                r.stderrText.size(), r.stderrKeyword ? " (validation keyword)" : "", oneLine(r.stderrText).c_str(), tailWritten(),
                checkGuard() ? "intact" : "MODIFIED");
        return r;
    };

    const Report3 c  = runCase("C  validation enabled, correct pipeline", pCorrect.pso, inCount);
    const Report3 e  = runCase("E  validation enabled, faulty-capable pipeline, in-bounds run", pInBounds.pso, inCount);
    const Report3 b  = runCase("B  validation DISABLED, out-of-bounds run (negative control)", pDisabled.pso, oobCount);
    const u32 bTail  = tailWritten();
    const Report3 b2 = runCase("B2 validation DEFAULT, out-of-bounds run", pDefault.pso, oobCount);

    // D: program-scope constant array, compute.
    MTL::Buffer* idx = ctx.randomBuffer(256 * 4, 0xD2D2D2D2ull);
    MTL::Buffer* res = ctx.buffer(256 * 4);
    static const u32 kTable[16] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u, 0x55555555u, 0x66666666u, 0x77777777u, 0x88888888u,
                                   0x99999999u, 0xAAAAAAAAu, 0xBBBBBBBBu, 0xCCCCCCCCu, 0xDDDDDDDDu, 0xEEEEEEEEu, 0x01234567u, 0x89ABCDEFu};
    auto runConst = [&](const char* label, MTL::ComputePipelineState* pso, u32* mismatches) {
        std::memset(res->contents(), 0, 256 * 4);
        Outcome o = rig.run(nullptr, [&](MTL4::CommandBuffer* cmd) {
            encodeDispatch(ctx, cmd, pso, {idx->gpuAddress(), res->gpuAddress()}, 256, 64);
        });
        const auto* iv = static_cast<const u32*>(idx->contents());
        const auto* ov = static_cast<const u32*>(res->contents());
        u32 bad = 0;
        for (u32 t = 0; t < 256; ++t) bad += ov[t] != (kTable[iv[t] & 15u] ^ t);
        *mismatches = bad;
        ctx.log("F16-D2 D %s: completed %d, feedback error '%s', %u/256 results differ from the CPU", label, o.completed,
                oneLine(o.feedbackError).c_str(), bad);
        return o;
    };
    u32 constOn = 0, constOff = 0;
    runConst("constant array, validation enabled", pConstOn.pso, &constOn);
    runConst("constant array, validation disabled", pConstOff.pso, &constOff);

    // A positive, last.
    ctx.log("F16-D2 about to run A (validation ENABLED, out-of-bounds stores); if the process dies after this line, validation aborts");
    const Report3 a = runCase("A  validation ENABLED, out-of-bounds run (positive)", pFaulty.pso, oobCount);
    const u32 aTail = tailWritten();
    ctx.log("F16-D2 A result: reported %d (feedback error %d, log %u, stderr keyword %d), the out-of-bounds stores executed: %u/64 words in tail "
            "(B disabled: %u/64); the process continued", a.reported(), !a.outcome.feedbackError.empty(), a.logMessages, a.stderrKeyword, aTail, bTail);

    const bool falsePositives = c.reported() || e.reported();
    const bool disabledQuiet  = !b.reported();
    rep.value("A.reported", "bool", a.reported());
    rep.value("B.reported", "bool", b.reported(), {}, false);
    rep.value("C.reported", "bool", c.reported(), {}, false);
    rep.value("E.reported", "bool", e.reported(), {}, false);
    rep.value("B2.reported", "bool", b2.reported(), {}, false);
    rep.value("D.mismatches_enabled", "results", constOn, {}, false);
    rep.value("D.mismatches_disabled", "results", constOff, {}, false);
    if (!guardIntact) rep.status(Status::Failed, "the guard buffer changed: an out-of-bounds store left the tail buffer");
    else if (!a.reported()) rep.status(Status::Failed, "per-pipeline shader validation did NOT report the out-of-bounds store (case A)");
    else if (falsePositives) rep.status(Status::Failed, "validation reported a correct dispatch (false positive)");
    if (constOn != 0 || constOff != 0)
        rep.note("program-scope constant array in a compute kernel: " + std::to_string(constOn) + " wrong results with validation, " + std::to_string(constOff) + " without");
    rep.negative(a.reported() && disabledQuiet && !falsePositives,
                 std::string("enabled+faulty reported: ") + (a.reported() ? "yes" : "NO (control failed)") + "; disabled+faulty reported: " + (b.reported() ? "YES (control failed)" : "no") +
                     "; correct+enabled reported: " + (c.reported() ? "YES" : "no") + "; in-bounds+enabled reported: " + (e.reported() ? "YES" : "no"));
    rep.note("API: MTL4::PipelineOptions::setShaderValidation via MTL4::ComputePipelineDescriptor::setOptions; reporting channels: CommitFeedback::error, LogState, stderr");
}

} // namespace

SOC_BENCH("F16-D2", "shader_validation", "Per-pipeline shader validation reports a deliberate out-of-bounds store", benchValidation);

} // namespace soc
