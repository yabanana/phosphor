#pragma once
// F16 ticket 26: the opaque colour pyramid sample of a thin-walled raster-transport fragment (decision 07: one sample at the fragment's
// own pixel with the roughness level of detail).  MSL only; the arithmetic is renderer/raster_transport_math.h.  Included by
// shaders/transparency_shading.h.
#include "renderer/raster_transport_math.h"

constexpr sampler kRasterTransportSampler(filter::linear, mip_filter::linear, address::clamp_to_edge);

// bgR: level 0 read exactly at `pixel` when lod is 0, else one trilinear sample at the pixel centre of level 0's grid (width x height).
static __attribute__((unused)) float3 rasterTransportThin(texture2d<float> pyramid, uint2 pixel, float lod, uint width, uint height) {
    if (lod == 0.0f) return pyramid.read(pixel, 0u).rgb;
    const float2 uv = (float2(pixel) + 0.5f) / float2(float(width), float(height));
    return pyramid.sample(kRasterTransportSampler, uv, level(lod)).rgb;
}
