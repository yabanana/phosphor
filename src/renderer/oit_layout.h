#pragma once

// ---------------------------------------------------------------------------
// F16 (ticket 02): order-independent transparency, the blending-array layout of the explicit
// imageblock and the portable capacity predicate.  Shared C++/MSL (includes gpu_types.h only).
//
// The imageblock sample is the explicit struct below plus the colour attachments, rounded up to
// 8 bytes (F16-S1, bench/f16_spike/f16_common.cpp).  A pass whose sample or tile memory exceeds the
// measured limits silently runs nothing, so a pipeline is refused BEFORE it is built through
// imageblockFits (the refusal itself is ticket 07's).
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"

#ifndef __METAL_VERSION__
#include <span>
#endif

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 OIT_ROWS                     = 4;
PHOSPHOR_GPU_CONSTANT u32 OIT_TILE_WIDTH               = 32;
PHOSPHOR_GPU_CONSTANT u32 OIT_TILE_HEIGHT              = 16;
PHOSPHOR_GPU_CONSTANT u32 OIT_EXPLICIT_BYTES           = 48; // sizeof(OitBlendingArray)
PHOSPHOR_GPU_CONSTANT u32 OIT_ACCUMULATION_BYTES       = 8;  // the RGBA16F accumulation attachment
PHOSPHOR_GPU_CONSTANT u32 OIT_SAMPLE_BYTES             = 56; // OIT_EXPLICIT_BYTES + OIT_ACCUMULATION_BYTES
PHOSPHOR_GPU_CONSTANT u32 IMAGEBLOCK_SAMPLE_LIMIT      = 64;
PHOSPHOR_GPU_CONSTANT u32 IMAGEBLOCK_TILE_MEMORY_LIMIT = 32768;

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

#ifndef __METAL_VERSION__
/// Bytes per pixel the driver reserves for the imageblock sample: the explicit struct plus the sum of the colour attachments' bytes
/// per pixel rounded up to 8 (RGBA8Unorm 4, RGBA16Float 8, RGBA32Float 16, R8Unorm 1).  The depth attachment is never passed (it costs
/// nothing, F16-S1 set D).
constexpr u32 imageblockSampleBytes(u32 explicitBytes, std::span<const u32> colourBytes) {
    u32 sum = 0;
    for (const u32 b : colourBytes) sum += b;
    return explicitBytes + ((sum + 7u) & ~7u);
}

/// True when a render pass with this tile size, explicit imageblock and colour attachments runs (F16-S1 measured predicate,
/// bench/f16_spike/f16_common.cpp): the tile is one of the measured sizes (32x32, 32x16, 16x16) AND the sample is at most
/// IMAGEBLOCK_SAMPLE_LIMIT bytes AND tile pixels x sample is at most IMAGEBLOCK_TILE_MEMORY_LIMIT.
constexpr bool imageblockFits(u32 tileWidth, u32 tileHeight, u32 explicitBytes, std::span<const u32> colourBytes) {
    const bool measuredTile = (tileWidth == 32 && tileHeight == 32) || (tileWidth == 32 && tileHeight == 16) ||
                              (tileWidth == 16 && tileHeight == 16);
    if (!measuredTile || explicitBytes > IMAGEBLOCK_SAMPLE_LIMIT) return false;
    const u32 sample = imageblockSampleBytes(explicitBytes, colourBytes);
    return sample <= IMAGEBLOCK_SAMPLE_LIMIT && tileWidth * tileHeight * sample <= IMAGEBLOCK_TILE_MEMORY_LIMIT;
}
#endif

} // namespace phosphor
