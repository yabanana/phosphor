#pragma once
// F16 ticket 23: the shared maths of the opaque colour pyramid (STUBS of the red commit: every function returns 0 / false).
#include "renderer/gpu_types.h"

namespace phosphor {

PHOSPHOR_GPU_CONSTANT float kOpaquePyramidMaxValue = 65504.0f;
PHOSPHOR_GPU_CONSTANT u32   kOpaquePyramidGroup    = 16;

inline u32   opaquePyramidLevels(u32, u32) { return 0; }
inline u32   opaquePyramidLevelSize(u32, u32) { return 0; }
inline float opaquePyramidWeight(u32, u32) { return 0.0f; }
inline u32   opaquePyramidTap(u32, u32, u32) { return 0; }
inline bool  opaquePyramidNonFinite(u32) { return false; }
inline float opaquePyramidLevel0(float, u32) { return 0.0f; }

} // namespace phosphor
