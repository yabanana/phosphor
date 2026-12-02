// F16 ticket 28: the liquid helpers of renderer/raster_transport_math.h and shaders/raster_transport.h in one MSL translation unit.
// Syntax check only (ctest f16_28_msl_liquid, -Wall -Werror); this file is never part of the metallib.  One fragment calls every
// function ticket 28 adds to the two headers with run-time inputs.
#include <metal_stdlib>

#include "renderer/raster_transport_math.h"

using namespace metal;
using namespace phosphor;

#include "raster_transport.h"

struct LiquidTestIn {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
};

fragment float4 test_raster_transport_liquid(LiquidTestIn in [[stage_in]], constant FrameConstants& frame [[buffer(0)]],
                                             constant uint4& bits [[buffer(1)]], texture2d<float> depth [[texture(0)]]) {
    const RasterTransportView view = rasterTransportView(frame);
    const float x = rasterTransportLiquidThickness(in.position.z, depth.read(uint2(in.position.xy), 0u).x, in.worldPos, in.normal, in.normal,
                                                   1.33f, view);
    const float y = rasterTransportLiquidPath(float(bits.x), in.position.z, float(bits.y) * 1e-3f, in.normal.x, in.normal.y);
    return float4(x, y, rasterTransportLiquid(bits.w) ? 1.0f : 0.0f, 1.0f);
}
