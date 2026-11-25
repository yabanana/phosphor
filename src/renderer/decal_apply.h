#pragma once

// F16 ticket 38b1, RED STUB: the final names with inert bodies (the green commit replaces them).
#include "renderer/decal_math.h"
#include "renderer/gpu_types.h"
#ifdef __METAL_VERSION__
#define DECAL_APPLY_FN static __attribute__((unused))
#define DECAL_APPLY_DEV device
#else
#define DECAL_APPLY_FN inline
#define DECAL_APPLY_DEV
#endif
namespace phosphor {
PHOSPHOR_GPU_CONSTANT u32 DECAL_APPLY_CHANNELS =
    DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION;
PHOSPHOR_GPU_CONSTANT float DECAL_ROUGHNESS_MIN = 0.04f;
struct DecalSurface {
    float r, g, b;
    float roughness, metallic, occlusion;
};
struct DecalApplyResult {
    DecalSurface surface;
    u32          applied;
};
DECAL_APPLY_FN DecalSurface decalBlendRow(const DECAL_APPLY_DEV GPUDecal&, DecalSurface s) { return s; }
DECAL_APPLY_FN DecalMaskPair decalMaskAt(const DECAL_APPLY_DEV u32*, u32, u32, u32, u32) {
    DecalMaskPair m;
    m.lo = 0u;
    m.hi = 0u;
    return m;
}
DECAL_APPLY_FN DecalApplyResult decalApplyConstant(const DECAL_APPLY_DEV GPUDecal*, u32, DecalMaskPair, DecalVec3, DecalSurface s) {
    DecalApplyResult out;
    out.surface = s;
    out.applied = 0u;
    return out;
}
} // namespace phosphor
#undef DECAL_APPLY_FN
#undef DECAL_APPLY_DEV
