#pragma once

// ---------------------------------------------------------------------------
// Order-independent transparency: the blending-array layout of the explicit imageblock.
// Shared C++/MSL (includes gpu_types.h only).
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 OIT_ROWS                     = 4;
PHOSPHOR_GPU_CONSTANT u32 OIT_TILE_WIDTH               = 32;
PHOSPHOR_GPU_CONSTANT u32 OIT_TILE_HEIGHT              = 16;
PHOSPHOR_GPU_CONSTANT u32 OIT_EXPLICIT_BYTES           = 48; // sizeof(OitBlendingArray)
PHOSPHOR_GPU_CONSTANT u32 OIT_ACCUMULATION_BYTES       = 8;  // the RGBA16F accumulation attachment
PHOSPHOR_GPU_CONSTANT u32 OIT_SAMPLE_BYTES             = 56; // OIT_EXPLICIT_BYTES + OIT_ACCUMULATION_BYTES

#ifdef __METAL_VERSION__
/// Four blending rows, row 0 nearest.  c0..c3: premultiplied signed colour (rgb) and transmittance (a); z0..z3: reverse-Z depth, +0 =
/// empty row, the sign bit of z3 is the overflow mark.  Eight named members, each in raster order group 0: no array and no nested
/// struct (a nested struct member does not carry the group, F16-S1 / decision 01).
struct OitBlendingArray {
    half4 c0 [[raster_order_group(0)]];
    half4 c1 [[raster_order_group(0)]];
    half4 c2 [[raster_order_group(0)]];
    half4 c3 [[raster_order_group(0)]];
    float z0 [[raster_order_group(0)]];
    float z1 [[raster_order_group(0)]];
    float z2 [[raster_order_group(0)]];
    float z3 [[raster_order_group(0)]];
};
#else
/// C++ mirror: size and offsets only (a half is 16 bits).
struct OitBlendingArray {
    u16 c0[4], c1[4], c2[4], c3[4];
    float z0, z1, z2, z3;
};
#endif
static_assert(sizeof(OitBlendingArray) == 48, "OitBlendingArray layout");
static_assert(OIT_EXPLICIT_BYTES + OIT_ACCUMULATION_BYTES == OIT_SAMPLE_BYTES, "OIT sample bytes");

} // namespace phosphor
