#pragma once

#include "renderer/gpu_types.h"

#include <array>

namespace phosphor {

// One acquired view, shared by lighting, captures and diagnostics. All data is owned:
// an encoder or a readback may need it after the caller has returned.
struct RenderView {
    u32 slot = 0;
    u64 index = 0;
    u32 presented = 0;
    u32 view = 0;
    u64 scene = 0;
    u32 width = 0, height = 0;
    u32 backingWidth = 0, backingHeight = 0;
    bool cut = false, explicitCut = false; // A motion cut alone leaves explicitCut false.
    bool reset = false; // Lighting reset, including an atmosphere clock jump.
    bool historyValid = false;
    float nearPlane = 0.1f;
    std::array<float, 2> jitterPixels{};
    float unjitteredVP[16]{};
    FrameConstants constants{}; // viewProjection includes the raster jitter.
};

} // namespace phosphor
