#pragma once

// The untextured path of renderer/decal_apply.h, the oracle of the textured row loop: no shader calls it.  Compiled as C++ and as MSL;
// decal_apply.h undefines its macros, so the two that the code below needs are defined again.

#include "renderer/decal_apply.h"

#ifdef __METAL_VERSION__
#define DECAL_APPLY_DEV device
#define DECAL_APPLY_CLAMP(x, lo, hi) metal::clamp((x), (lo), (hi))
#else
#define DECAL_APPLY_DEV
#define DECAL_APPLY_CLAMP(x, lo, hi) std::fmin(std::fmax((x), (lo)), (hi))
#endif
namespace phosphor {
/// One row blended over `s` (the channels of `d.flags` only).
inline DecalSurface decalBlendRow(const DECAL_APPLY_DEV GPUDecal& d, DecalSurface s) {
    PHOSPHOR_FP_STRICT
    const float w = d.opacity * d.baseColor[3];
    const float k = 1.0f - w;
    if ((d.flags & DECAL_CHANNEL_BASE_COLOR) != 0u) {
        s.r = s.r * k + d.baseColor[0] * w;
        s.g = s.g * k + d.baseColor[1] * w;
        s.b = s.b * k + d.baseColor[2] * w;
    }
    if ((d.flags & DECAL_CHANNEL_ROUGHNESS) != 0u)
        s.roughness = DECAL_APPLY_CLAMP(s.roughness * k + d.roughness * w, DECAL_ROUGHNESS_MIN, 1.0f);
    if ((d.flags & DECAL_CHANNEL_METALLIC) != 0u)
        s.metallic = DECAL_APPLY_CLAMP(s.metallic * k + d.metallic * w, 0.0f, 1.0f);
    if ((d.flags & DECAL_CHANNEL_OCCLUSION) != 0u) s.occlusion = s.occlusion * k + d.occlusion * w;
    return s;
}
/// White for every index; the gradients are not read.
struct DecalWhiteTexels {
    DecalTexel sample(u32, DecalUv, DecalUv, DecalUv) const { return decalWhiteTexel(); }
};
/// decalApply with the white fetch and no gradients.  A row without texture multiplies by the white texel's 1.0f, which is exact, so
/// the result is that of decalBlendRow bit for bit.  A row with a normal texture gets the white texel too (tangent-space (1, 1, 1)):
/// only the surface and `applied` are evidence.
inline DecalApplyResult decalApplyConstant(const DECAL_APPLY_DEV GPUDecal* rows, u32 count, DecalMaskPair mask, DecalVec3 worldPos,
                                           DecalSurface s) {
    PHOSPHOR_FP_STRICT
    const DecalWhiteTexels white{};
    return decalApply(rows, count, mask, worldPos, s, decalNoGradients(), 1.0f, white);
}
} // namespace phosphor
#undef DECAL_APPLY_DEV
#undef DECAL_APPLY_CLAMP
