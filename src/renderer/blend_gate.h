#pragma once
// ---------------------------------------------------------------------------
// The gate of the run-time activation of transparency and its counters.  The engine sets it before every per-frame SceneStore::sync
// (Engine::syncScene) from the modules that own the pipelines: a held delta is applied only by a sync whose readiness is complete, so
// its first frame binds final pipelines only.  Portable: no Metal or Apple header.
// ---------------------------------------------------------------------------
#include "core/types.h"
#include "renderer/gpu_types.h"

#include <cstdio>
#include <string>

namespace phosphor {

/// The two halves of the gate of one SceneStore::sync (setBlendGate, setRoutedBlendGate): each is open or closed and covers one
/// pipeline feature union (~0u: every union).  The default is the gate of a run without the Transparency module, closed for the
/// whole run.
struct SyncGates {
    bool blendOpen   = false;
    u32  blendUnion  = ~0u;
    bool routedOpen  = false;
    u32  routedUnion = ~0u;
    bool depthCopy   = true; // the opaque depth copy, which a routed volume also reads, is final
};

/// The forms a half waits for: those of its list bits and, when a blended frame can follow, those of TRANSPARENCY_BLEND.  A scene
/// that cannot reach one never requests the latter, so its half must not wait for them.
struct GateForms {
    u32  listBits = 0;
    bool blend    = false;
};

/// What a frame that applies the held deltas would bind.  Ready means final, failed (a failed compile does not hold forever) or
/// usable under --debug-flexible-pipelines; an absent owner is ready.
struct SyncGateInputs {
    u32  currentUnion = 0;     // the pipeline feature union drawn now
    u32  targetUnion  = 0;     // the one every held delta leaves once applied
    bool unionReady   = false; // the target union is the current one, or its union-keyed pipelines are ready
    bool formsReady   = false; // the pipelines keyed by neither a union nor list bits are ready
    bool depthCopy    = false;
    GateForms blend, routed;
};

/// `lit(union, listBits)` and `kernels(listBits)` answer whether the lit pair and the list kernels of one key are ready.
///
/// The BLEND half opens for the target union alone: nothing requests the current union's pair at new list bits, so waiting for it
/// would hold the edit forever.  The routed half falls back on the current union: a run-time rebuild places the routed instances
/// drawn now again while the pipelines of a held delta compile.
template <class Lit, class Kernels>
[[nodiscard]] SyncGates composeSyncGates(const SyncGateInputs& in, Lit&& lit, Kernels&& kernels) {
    const auto litReady = [&](const GateForms& f, u32 featureUnion) {
        return lit(featureUnion, f.listBits) && (!f.blend || lit(featureUnion, TRANSPARENCY_BLEND));
    };
    const auto othersReady = [&](const GateForms& f) {
        return in.formsReady && kernels(f.listBits) && (!f.blend || kernels(TRANSPARENCY_BLEND));
    };
    const bool routedTarget = in.unionReady && litReady(in.routed, in.targetUnion);
    return {.blendOpen   = in.unionReady && othersReady(in.blend) && litReady(in.blend, in.targetUnion),
            .blendUnion  = in.targetUnion,
            .routedOpen  = othersReady(in.routed) && (routedTarget || litReady(in.routed, in.currentUnion)),
            .routedUnion = routedTarget ? in.targetUnion : in.currentUnion,
            .depthCopy   = in.depthCopy};
}

/// The run's gate counters (the TRANSPARENCY-GATE line).  The held frames are TransparencyPassState::heldFrames().
struct BlendGateCounters {
    u64 applies               = 0; // syncs that released the held deltas: one held before the sync, none after it, at least one applied
    u64 appliedAbsentFrames   = 0; // frames with an applied blended instance while the Transparency pass is absent (R20)
    u64 uncoveredBlendFrames  = 0; // frames with an applied blended instance while ShadowPasses::coverageSunReady() is false
    u64 activationAllocations = 0; // the sum of the TRANSPARENCY-ACTIVATION lines: whole-frame GPU allocations of the marked frames

    /// After each per-frame sync: the held deltas before and after it (SceneStore::heldEditCount) and the applied ones before and after it
    /// (SceneStore::heldAppliedCount).  F16 R7 residual review 7: whichever half released them (a routed delta applies while the BLEND
    /// gate is closed), and never a sync whose held deltas only ended by a destroy or a revert.
    void sync(u32 heldBefore, u32 heldAfter, u64 appliedBefore, u64 appliedAfter) {
        if (heldBefore > 0u && heldAfter == 0u && appliedAfter > appliedBefore) ++applies;
    }
    /// Once per frame, after TransparencyPasses::prepareFrame.
    void frame(u32 blendedInstances, bool passPresent, bool coverageSunReady) {
        if (blendedInstances == 0u) return;
        if (!passPresent) ++appliedAbsentFrames;
        if (!coverageSunReady) ++uncoveredBlendFrames;
    }
};

/// Whether the end-of-run line is printed: a held frame, any counter, or the gate-off control (whose line is its evidence).
[[nodiscard]] inline bool blendGateLineWanted(const BlendGateCounters& c, u64 heldFrames, bool gateOffControl) {
    return gateOffControl || heldFrames > 0u || c.applies > 0u || c.appliedAbsentFrames > 0u || c.uncoveredBlendFrames > 0u ||
           c.activationAllocations > 0u;
}

/// "TRANSPARENCY-GATE held-frames H | applies A | applied-absent-frames X | uncovered-blend-frames U | activation-allocations N"
[[nodiscard]] inline std::string blendGateLine(const BlendGateCounters& c, u64 heldFrames) {
    char buf[256] = {};
    std::snprintf(buf, sizeof(buf),
                  "TRANSPARENCY-GATE held-frames %llu | applies %llu | applied-absent-frames %llu | uncovered-blend-frames %llu | "
                  "activation-allocations %llu",
                  static_cast<unsigned long long>(heldFrames), static_cast<unsigned long long>(c.applies),
                  static_cast<unsigned long long>(c.appliedAbsentFrames), static_cast<unsigned long long>(c.uncoveredBlendFrames),
                  static_cast<unsigned long long>(c.activationAllocations));
    return buf;
}

/// "TRANSPARENCY-ACTIVATION frame F | allocations N | measured 0|1": F = the 0-based index of the marked frame among ALL produced
/// frames (Engine::presentedFrames_ while it was produced, warm-up included), N = the GPU allocations from that frame's
/// sync to the next one (or to the end of the run).
[[nodiscard]] inline std::string activationLine(u64 frame, u64 allocations, bool measured) {
    char buf[160] = {};
    std::snprintf(buf, sizeof(buf), "TRANSPARENCY-ACTIVATION frame %llu | allocations %llu | measured %u",
                  static_cast<unsigned long long>(frame), static_cast<unsigned long long>(allocations), measured ? 1u : 0u);
    return buf;
}

} // namespace phosphor
