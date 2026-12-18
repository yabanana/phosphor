#pragma once

#include "core/types.h"
#include "renderer/gpu_types.h"

namespace phosphor {

// F16 ticket 18a (decision 10): the host side of the ray rules of blended instances (MATERIAL_FLAG_BLEND).  The GPU side is the
// intersection function (shaders/rt_intersections.metal rtBlendHit / rt_alpha_lite) and the TLAS option (shaders/rt_scene.metal).

/// Instances request blended casters: the transparency module is effective (visibility path and --transparency on) and an instance's
/// material has MATERIAL_FLAG_BLEND applied or held by the blend gate (SceneStore::blendedInstanceCount() /
/// heldBlendInstanceCount(), ticket 06).  With --transparency off the counts are not consulted.  Ticket 18b requests the CSM
/// transmittance pipelines on the same predicate.
[[nodiscard]] inline bool blendedCastersRequested(bool transparencyEffective, u32 blendedInstances, u32 heldBlendInstances) {
    return transparencyEffective && (blendedInstances > 0u || heldBlendInstances > 0u);
}

/// The full-payload transmitted shadow kernels (shadow_sun_rt, subsurface_walk_glass) serve the scene: a transmissive feature in the
/// union (F15 ticket 24), or blended casters requested (a lite kernel cannot attenuate a coverage shadow ray).
[[nodiscard]] inline bool transmittedShadowCasters(u32 featureUnion, bool transparencyEffective, u32 blendedInstances,
                                                   u32 heldBlendInstances) {
    return (featureUnion & MATERIAL_FEATURE_TRANSMISSION) != 0u ||
           blendedCastersRequested(transparencyEffective, blendedInstances, heldBlendInstances);
}

/// GPURtParams::corruption: the --debug-rt-corrupt value under --debug-rt (F9, unchanged), else RT_CORRUPT_BLEND_OPAQUE under
/// --debug-transparency-corrupt tlas-opaque (the SHD-3 control: blended instances keep the Opaque TLAS option), else RT_CORRUPT_NONE.
[[nodiscard]] inline u32 rtCorruption(u32 debugRtCorrupt, bool diagnostic, u32 transparencyCorrupt) {
    if (diagnostic && debugRtCorrupt != RT_CORRUPT_NONE) return debugRtCorrupt;
    return transparencyCorrupt == TRANSPARENCY_CORRUPT_TLAS_OPAQUE ? RT_CORRUPT_BLEND_OPAQUE : RT_CORRUPT_NONE;
}

/// GPURtParams::transmittanceFlags: F15's two debug bits plus RT_TRANSMITTANCE_BLEND_OPAQUE under --debug-transparency-corrupt
/// caster-opaque (the SHD-1 control with RT shadows: a blended hit is a blocker for every ray type).
[[nodiscard]] inline u32 rtTransmittanceFlags(bool dedup, bool inject, u32 transparencyCorrupt) {
    return (dedup ? 0u : RT_TRANSMITTANCE_NO_DEDUP) | (inject ? RT_TRANSMITTANCE_INJECT_DUPLICATE : 0u) |
           (transparencyCorrupt == TRANSPARENCY_CORRUPT_CASTER_OPAQUE ? RT_TRANSMITTANCE_BLEND_OPAQUE : 0u);
}

} // namespace phosphor
