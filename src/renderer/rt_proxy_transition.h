#pragma once

#include "renderer/render_modes.h"
#include "renderer/rt_proxy.h"
#include "scene/components.h"

namespace phosphor {
class ECS;
class GpuScene;
class SceneStore;

[[nodiscard]] const char* rtProxyTransitionName(RtProxyTransition transition);

struct RtProxyTransitionStatus {
    RtProxyTransition mode = RtProxyTransition::None;
    u32 mesh = ~0u, sourceIndices = 0, initialIndices = 0, finalIndices = 0;
    u32 materialRecords = 0, instanceRecords = 0;
    bool applied = false, promoted = false, materialFull = false, instancesFull = false, verified = false;
    // F16 closure (OIT5, fifth review item 4): syncs at which the edit (or its undo) waited because a forced full was pending
    // (its records would vanish in whole buffers), and promotions undone because the check iteration was unacquired (its
    // deltas never reached the GPU).  Printed as forced_full / unacquired_redo.
    u32 forcedDeferrals = 0, unacquiredRedos = 0;
    std::string error;
};

// Diagnostic controller only: ordinary rendering never constructs this class.
// Hooks: arm after initial RT load, beforeSync after benchmark simulation,
// afterSync AFTER the engine's ordinary protection/reload branch, afterReadback
// once that same frame's GPU instance/material snapshot and RtChecker are ready.
// Merely passing RtChecker is insufficient: both promotion and upload mode
// must have been observed. finish() fails closed if interrupted/incomplete.
// F16 closure (OIT5, fifth review item 4): the edit is applied only on a sync
// that is not a forced full (SceneStore::fullUploadRequested), so its upload
// mode is always the one under test; noteUnacquired (the engine's branch
// without a drawable) undoes a promotion whose deltas never reached the GPU
// and the edit is applied again (undo, then redo, both on delta syncs).
// Sixth review item 3: the k-th application uses value set k % 2 (MASK
// cutoff 0.5 / 0.375, emissive red 2 / 3, reassignment to the prepared or
// the redo material, a new full-upload material), so a redo always differs
// from what the forced full uploaded (the previous application): a lost
// undo/redo scatter leaves the GPU at the forced full's value and fails.
class RtProxyTransitionCheck {
public:
    bool arm(RtProxyTransition mode, ECS&, GpuScene&, const SceneStore&, const RtProxyGeometry&);
    bool beforeSync(u32 framesOnBench, ECS&, GpuScene&, const SceneStore&);
    bool afterSync(const SceneStore&, const RtProxyGeometry&);
    void noteUnacquired();
    bool afterReadback(std::span<const GPUInstance>, std::span<const GPUMaterial>, bool checkerPassed);
    bool finish();
    [[nodiscard]] const RtProxyTransitionStatus& status() const { return status_; }
    [[nodiscard]] bool complete() const { return status_.verified && status_.error.empty(); }
    [[nodiscard]] std::string line() const;
private:
    bool fail(std::string);
    RtProxyTransitionStatus status_;
    EntityID target_ = INVALID_ENTITY;
    u32 preparedMaterial_ = ~0u, expectedSlot_ = ~0u, expectedGeneration_ = 0, expectedMaterialIndex_ = ~0u;
    u32 originalMaterialIndex_ = ~0u, checkFrame_ = ~0u; // fifth review item 4: the undo target, the frame of the applied edit
    // Sixth review item 3: the value set of the current application -- the expected MASK cutoff, emissive red, assigned material,
    // and the reassignment's material for odd applications (prepared at arm, like preparedMaterial_).
    float expectedCutoff_ = 0.5f, expectedEmissive_ = 2.0f;
    u32 expectedAssigned_ = ~0u, redoMaterial_ = ~0u;
    bool undo_ = false, promotedThisSync_ = false;
    GPUMaterial baseMaterial_{}, expectedMaterial_{};
};
} // namespace phosphor
