// F16 ticket 26: the shared raster-transport header in one MSL translation unit.  Syntax check only (ctest f16_26_msl_math, -Wall
// -Werror); this file is never part of the metallib.  One kernel calls every function of renderer/raster_transport_math.h with run-time
// inputs.
#include <metal_stdlib>

#include "renderer/raster_transport_math.h"

using namespace metal;
using namespace phosphor;

kernel void test_raster_transport_math(device float* out [[buffer(0)]], constant float4& in [[buffer(1)]], constant uint4& bits [[buffer(2)]]) {
    const RasterTransportRgb c{in.x, in.y, in.z};
    const RasterTransportRow row = rasterTransportRow(c, c, c, c, rasterTransportCoverage(in.w, bits.x));
    out[0] = rasterTransportLod(in.x, in.y, bits.y, bits.z) + rasterTransportLuminance(c);
    out[1] = row.r + row.g + row.b + row.t;
    out[2] = rasterTransportDiscard(in.w, in.x, bits.x) ? 1.0f : 0.0f; // F16 ticket 26c
}
