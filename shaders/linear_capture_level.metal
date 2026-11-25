// F16 ticket 23: --capture-linear-signal opaque-pyramid --capture-linear-level N.  The float32 readback of ONE mip level of the opaque
// colour pyramid (shaders/opaque_pyramid.metal).  The source stays the whole mip chain; the level is chosen by mip index (no texture view,
// no new allocation, the precedent of shaders/hiz.metal).  shaders/linear_capture.metal and its kernel are not touched: every other
// capture signal keeps capture_linear_hdr and its two-word extent.
//
// Host: src/platform/metal/linear_capture.cpp (LinearCapture::Config::levelSource).  Slots: buffer(0) is exactly the host
// std::array<u32,4> {levelWidth, levelHeight, level, 0}; buffer(1) is float4 (RGBA32Float readback); texture(0) is the pyramid.

#include <metal_stdlib>
using namespace metal;

kernel void capture_linear_hdr_level(constant uint4& extentLevel [[buffer(0)]],
                                     device float4* output [[buffer(1)]],
                                     texture2d<float, access::read> source [[texture(0)]],
                                     uint2 pixel [[thread_position_in_grid]]) {
    if (any(pixel >= extentLevel.xy)) return;
    output[pixel.y * extentLevel.x + pixel.x] = source.read(pixel, extentLevel.z);
}
