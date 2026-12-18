#pragma once
// ---------------------------------------------------------------------------
// F16 ticket 22 -- the BLEND gate of the run-time activation (directive R7, decision 11) and its counters.  SceneStore holds the gate
// (ticket 06's hook, setBlendGate); the engine sets it before every per-frame sync from the readiness below, composed by the OIT lane
// (src/app/engine_f16_oit.cpp) from the modules that own the pipelines: a held BLEND edit is applied only by a sync whose readiness is
// complete, so its first frame binds final pipelines only (directive R20).  Portable: no Metal or Apple header.
// ---------------------------------------------------------------------------
#include "core/types.h"
#include "renderer/gpu_types.h"

#include <cstdio>
#include <string>

namespace phosphor {

/// Readiness of the pipelines a held BLEND edit needs, for the frame's gate bits (transparentGateBits, renderer/transparent_list.h)
/// and the scene's feature union.  Every member defaults to false; the lane reports an absent owner as true.
struct TransparencyReadiness {
    bool pass              = false; // TransparencyPasses::passReady(): 09a's clear, resolve and composite and the argument tables
    bool lit               = false; // TransparencyPasses::litReadyFor(union, bits): 14a's lit mesh and indexed pair and its dummies
    bool kernels           = false; // MeshRenderer::transparentKernelsReadyFor(bits): 08's candidate and 11's order kernels
    bool overflowFallback  = false; // VisibilityRenderer::transparentOverflowReadyFor(bits) (13a's skip twin)
    bool overflowReceivers = false; // ShadowPasses::transparentOverflowReadyFor(bits) (true without a shadow module)
    bool overflowMaterials = false; // DirectLightingPasses::transparentOverflowReadyFor(bits) (true without a DI module)
    bool coverageSun       = false; // ShadowPasses::coverageSunPrewarmed(): 18a's full-payload RT sun kernel is final (true without one)
    bool coverageMap       = false; // ShadowPasses::coverageMapReady() && coverageMapPrewarmed(): 18b's transmittance-map pipelines
                                    // are final (true without a shadow module or off the cascaded path)
};

/// Ticket 22's transparencyReady(): every member is true.
[[nodiscard]] inline bool transparencyReady(const TransparencyReadiness& r) {
    return r.pass && r.lit && r.kernels && r.overflowFallback && r.overflowReceivers && r.overflowMaterials && r.coverageSun &&
           r.coverageMap;
}

/// The gate of one sync: closed without the Transparency module (--transparency off, the forward path: ticket 06's whole-run rule),
/// open under the control --debug-transparency-corrupt blend-gate-off (ticket 03), otherwise transparencyReady(r).
[[nodiscard]] inline bool blendGateOpen(bool module, bool gateOffControl, const TransparencyReadiness& r) {
    return module && (gateOffControl || transparencyReady(r));
}

/// F16.46 (WP UNION): whether the union-keyed owners cover the target union of the held deltas (transparentTargetUnion: the pipeline union
/// once every held delta applies) -- the visibility resolve and overflow fallback, the alpha raster variants, the DI guide producers and
/// lobe kernels, the shadow receiver variants and transmission kernels, the reflection and denoiser lobe kernels (each owner's
/// unionPipelinesReady).  True when the target is the current union (nothing moves), when every union-keyed pipeline a frame at the target
/// binds is final or can never become final (`ownersReady`: a failed compile does not hold forever), or under the negative control
/// --debug-transparency-corrupt union-unwaited (the owners are neither prewarmed nor waited for: the state before WP UNION).
[[nodiscard]] inline bool unionOwnersCover(u32 currentUnion, u32 targetUnion, bool ownersReady, bool unwaitedControl) {
    return unwaitedControl || targetUnion == currentUnion || ownersReady;
}

/// F16.46 (WP UNION): the BLEND gate with the owners' term.  The gate covers the target union (Engine::f16BlendGateUnion), so it stays
/// closed while the owners do not cover it: a held delta that leaves that union would apply before its union-keyed pipelines are final.
/// The gate-off control stays open (nothing is waited for).
[[nodiscard]] inline bool blendGateOpenForUnion(bool module, bool gateOffControl, const TransparencyReadiness& r, bool unionCover) {
    return blendGateOpen(module, gateOffControl, r) && (gateOffControl || unionCover);
}

/// F16 R7 residual review (second re-review, INFO): the readiness of the routed half of the gate (Engine::f16RoutedBlendGate), composed
/// here so a portable test checks it by behaviour.  The routed gate value's forms (`routedBits`) always count; the TRANSPARENCY_BLEND
/// forms only when `blendForms` (a BLEND frame is reachable: transparentBlendFrameReachable, R7 residual review 2 -- a liquid-only scene
/// or --transmission raster never requests them, so a spawn or a rebuild there must not wait for them).  The lit pairs are those of the
/// target union when final, else those of the current union (litTarget says which); the overflow-opaque control covers the three owners;
/// the no-full-twins control exempts the visibility owner's TRANSPARENCY_BLEND twin (the one it never requests).
/// `ready(term, featureUnion, listBits)` answers one owner for one list-bit value (an absent owner answers true; featureUnion is read by
/// the lit term only).
enum class RoutedGateTerm : u8 { Lit, Kernels, OverflowFallback, OverflowReceivers, OverflowMaterials };
struct RoutedGateInputs {
    u32  routedBits = 0, targetUnion = 0, currentUnion = 0;
    bool blendForms = false, overflowControl = false, noFullTwins = false;
    bool pass = false, coverageSun = false, coverageMap = false; // union- and bit-independent members
    // F16.46 (WP UNION): unionOwnersCover for the target union; false: the half covers the current union only (litTarget false), so a
    // delta that moves the union waits there.  Defaults to true (the composition before WP UNION).
    bool unionCover = true;
};
struct RoutedGateComposition {
    TransparencyReadiness readiness;
    bool litTarget = false; // the target union's lit pairs are final (the half covers the target union, else the current one)
};
template <class Ready>
[[nodiscard]] RoutedGateComposition composeRoutedGate(const RoutedGateInputs& in, Ready&& ready) {
    const auto withBlend = [&](RoutedGateTerm term, u32 featureUnion, bool exempt) {
        return ready(term, featureUnion, in.routedBits) && (!in.blendForms || exempt || ready(term, featureUnion, TRANSPARENCY_BLEND));
    };
    RoutedGateComposition c;
    c.litTarget                     = in.unionCover && withBlend(RoutedGateTerm::Lit, in.targetUnion, false); // F16.46 (WP UNION)
    TransparencyReadiness& r        = c.readiness;
    r.pass                          = in.pass;
    r.lit                           = c.litTarget || withBlend(RoutedGateTerm::Lit, in.currentUnion, false);
    r.kernels                       = withBlend(RoutedGateTerm::Kernels, 0u, false);
    r.overflowFallback              = in.overflowControl || withBlend(RoutedGateTerm::OverflowFallback, 0u, in.noFullTwins);
    r.overflowReceivers             = in.overflowControl || withBlend(RoutedGateTerm::OverflowReceivers, 0u, false);
    r.overflowMaterials             = in.overflowControl || withBlend(RoutedGateTerm::OverflowMaterials, 0u, false);
    r.coverageSun                   = in.coverageSun;
    r.coverageMap                   = in.coverageMap;
    return c;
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
/// beginF16BlendSync to the next one (or to the end of the run), measured = Engine::measuring() on that frame.
[[nodiscard]] inline std::string activationLine(u64 frame, u64 allocations, bool measured) {
    char buf[160] = {};
    std::snprintf(buf, sizeof(buf), "TRANSPARENCY-ACTIVATION frame %llu | allocations %llu | measured %u",
                  static_cast<unsigned long long>(frame), static_cast<unsigned long long>(allocations), measured ? 1u : 0u);
    return buf;
}

} // namespace phosphor
