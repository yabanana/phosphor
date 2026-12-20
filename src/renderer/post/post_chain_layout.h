#pragma once
// F17 (ticket 04): the five GPU parameter blocks shared by the whole post chain (C++ and MSL). Scalars only.
#include "renderer/gpu_types.h"

namespace phosphor {

struct GPUPostChainParams {
    u32 outputWidth, outputHeight;       // pixels of the chain colour (output size)
    u32 renderWidth, renderHeight;       // pixels of the active region of depth and motion (render size)
    float renderToOutputX, renderToOutputY; // render size / output size per axis, dimensionless
    float exposure;                      // multiplier applied by pre-exposure this frame; 0 = not known on the CPU
    float deltaTime;                     // seconds since the previous frame; 0 when paused
    u32 historyValid;                    // 1 when the previous frame's motion and matrices describe this view
    u32 frameIndex;                      // frame index of the run, truncated to 32 bits
    float nearPlane;                     // metres; view distance = nearPlane / depth
    u32 flags;                           // POST_CHAIN_FLAG_* bits (ticket 06)
    float jitterX, jitterY;              // raster jitter in render pixels, +right +down
};
PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostChainParams) == 56, "GPUPostChainParams");

struct GPULensParams {
    float focalLength;    // metres
    float fNumber;        // dimensionless
    float focusDistance;  // metres
    float sensorHeight;   // metres
    float cocScalePx;     // output pixels, diameter of a point at infinity
    float maxCocRadiusPx; // output pixels, clamp of |coc| / 2
    u32 bladeCount;       // 0 = circular, else 3..16
    float bladeRotation;  // radians
};
PHOSPHOR_STATIC_ASSERT(sizeof(GPULensParams) == 32, "GPULensParams");

struct GPUBloomParams {
    float strength;      // dimensionless
    float dirtIntensity; // dimensionless
    u32 levels;          // mip levels of the pyramid
    u32 pad;             // 0
};
PHOSPHOR_STATIC_ASSERT(sizeof(GPUBloomParams) == 16, "GPUBloomParams");

struct GPUMotionBlurParams {
    float shutterFraction; // fraction of the frame time, (0, 1]
    float maxRadiusPx;     // half-spread R, output pixels
    u32 samples;           // samples along the blur vector
    u32 tileSize;          // output pixels per tile side
};
PHOSPHOR_STATIC_ASSERT(sizeof(GPUMotionBlurParams) == 16, "GPUMotionBlurParams");

struct GPUDisplayOpsParams {
    float lutEvMin, lutEvMax;    // stops about 0.18
    u32 lutEnabled, pad;         // 1 when a look table is bound; pad is 0
    float chromaticStrength;     // [0, 1]
    float vignetteStrength;      // [0, 1]
    float tanHalfFovY;           // dimensionless
    float aspect;                // output width / output height
};
PHOSPHOR_STATIC_ASSERT(sizeof(GPUDisplayOpsParams) == 32, "GPUDisplayOpsParams");

} // namespace phosphor
