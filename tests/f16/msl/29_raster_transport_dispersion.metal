// F16 ticket 29: the dispersion helpers of renderer/raster_transport_math.h and shaders/raster_transport.h in one MSL translation unit.
// Syntax check only (ctest f16_29_msl_dispersion, -Wall -Werror); this file is never part of the metallib.  One fragment calls every
// function ticket 29 adds with run-time inputs.
#include <metal_stdlib>
#include "renderer/raster_transport_math.h"

using namespace metal;
using namespace phosphor;

#include "raster_transport.h"

struct DispersionTestIn {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
    uint   materialIndex [[flat]];
};

fragment float4 test_raster_transport_dispersion(DispersionTestIn in [[stage_in]], constant FrameConstants& frame [[buffer(0)]],
                                                 constant uint4& bits [[buffer(1)]], const device GPUMaterial* materials [[buffer(2)]],
                                                 texture2d<float> pyramid [[texture(0)]], texture2d<float> depth [[texture(1)]]) {
    const RasterTransportView view = rasterTransportView(frame);
    const float dispersion = rasterTransportDispersion(frame, materials[in.materialIndex]);
    const float ior = rasterTransportDispersionIor(1.5f, dispersion, bits.w);
    const float3 bg = rasterTransportDispersive(pyramid, depth, in.worldPos, in.normal, ior, dispersion, float3(0.2f), 0.3f, bits.z, view,
                                                uint2(in.position.xy), bits.x, bits.y, in.position.z, float3(0.5f));
    return float4(bg, ior);
}
