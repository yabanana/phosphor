#pragma once

#include "core/types.h"
#include "renderer/gpu_types.h"

namespace phosphor {

// F16 ticket 18a (decision 10): the host side of the ray rules of blended instances (MATERIAL_FLAG_BLEND).  The GPU side is the
// intersection function (shaders/rt_intersections.metal rtBlendHit / rt_alpha_lite) and the TLAS option (shaders/rt_scene.metal).

// RED STUBS (18a step 1): the base behaviour.
[[nodiscard]] inline bool blendedCastersRequested([[maybe_unused]] bool transparencyEffective, [[maybe_unused]] u32 blendedInstances,
                                                  [[maybe_unused]] u32 heldBlendInstances) {
    return false;
}

[[nodiscard]] inline bool transmittedShadowCasters(u32 featureUnion, [[maybe_unused]] bool transparencyEffective,
                                                   [[maybe_unused]] u32 blendedInstances, [[maybe_unused]] u32 heldBlendInstances) {
    return (featureUnion & MATERIAL_FEATURE_TRANSMISSION) != 0u;
}

[[nodiscard]] inline u32 rtCorruption(u32 debugRtCorrupt, bool diagnostic, [[maybe_unused]] u32 transparencyCorrupt) {
    return diagnostic ? debugRtCorrupt : RT_CORRUPT_NONE;
}

[[nodiscard]] inline u32 rtTransmittanceFlags(bool dedup, bool inject, [[maybe_unused]] u32 transparencyCorrupt) {
    return (dedup ? 0u : RT_TRANSMITTANCE_NO_DEDUP) | (inject ? RT_TRANSMITTANCE_INJECT_DUPLICATE : 0u);
}

} // namespace phosphor
