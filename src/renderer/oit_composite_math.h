#pragma once
// F16 ticket 09a: inert stub of the resolve and composite arithmetic (red commit); the behaviour arrives with the portable step.
#include "renderer/fp_strict.h"
#include "renderer/gpu_types.h"

#ifdef __METAL_VERSION__
#define PHOSPHOR_OIT_FN static __attribute__((unused))
#else
#define PHOSPHOR_OIT_FN [[nodiscard]] inline
#endif

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 OIT_DEBUG_ROWS = 1;

struct OitAccum {
    float r;
    float g;
    float b;
    float t;
};

PHOSPHOR_OIT_FN OitAccum oitResolveBegin() {
    return OitAccum{};
}

PHOSPHOR_OIT_FN OitAccum oitResolveStep(OitAccum, float, float, float, float) {
    return OitAccum{};
}

PHOSPHOR_OIT_FN u32 oitRowOccupied(float) {
    return 0u;
}

PHOSPHOR_OIT_FN float oitDebugRows(float, float, float, float) {
    return 0.0f;
}

PHOSPHOR_OIT_FN bool oitCompositeIdentity(float, float, float, float) {
    return false;
}

PHOSPHOR_OIT_FN float oitCompositeChannel(float, float, float) {
    return 0.0f;
}

} // namespace phosphor

#undef PHOSPHOR_OIT_FN
