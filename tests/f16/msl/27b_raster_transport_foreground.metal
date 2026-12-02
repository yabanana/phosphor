// F16 ticket 27b: the foreground and fallback helpers of renderer/raster_transport_math.h in one MSL translation unit.  Syntax check only
// (ctest f16_27b_msl_foreground, -Wall -Werror); this file is never part of the metallib.  One kernel calls every function ticket 27b adds
// to the shared header with run-time inputs.
#include <metal_stdlib>

#include "renderer/raster_transport_math.h"

using namespace metal;
using namespace phosphor;

kernel void test_raster_transport_foreground(device float* out [[buffer(0)]], constant float4& in [[buffer(1)]],
                                             constant uint2& size [[buffer(2)]]) {
    const RasterTransportTexel texel = rasterTransportTexel(in.x, in.y, size.x, size.y);
    out[0] = rasterTransportEdgeWeight(in.x, in.y, in.z) + float(texel.x + texel.y);
    out[1] = (rasterTransportOnScreen(in.x, in.y, in.z) ? 1.0f : 0.0f) + (rasterTransportInFront(in.z, in.w) ? 2.0f : 0.0f);
}
