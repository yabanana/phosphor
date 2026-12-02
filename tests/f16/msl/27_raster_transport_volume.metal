// F16 ticket 27: the volume helpers of renderer/raster_transport_math.h and shaders/raster_transport.h in one MSL translation unit.
// Syntax check only (ctest f16_27_msl_volume, -Wall -Werror); this file is never part of the metallib.  One fragment calls every
// function ticket 27 adds with run-time inputs.
#include <metal_stdlib>
#include "renderer/raster_transport_math.h"

using namespace metal;
using namespace phosphor;

#include "raster_transport.h"

struct VolumeTestIn {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
};

fragment float4 test_raster_transport_volume(VolumeTestIn in [[stage_in]], constant FrameConstants& frame [[buffer(0)]],
                                             constant uint4& bits [[buffer(1)]], texture2d<float> pyramid [[texture(0)]],
                                             texture2d<float> depth [[texture(1)]], constant GPUTransparencyParams& params [[buffer(2)]]) {
    const RasterTransportView view = rasterTransportView(frame);
    float clipW = 0.0f;
    const float2 uv = rasterTransportExitUv(in.worldPos, in.normal, normalize(view.eye - in.worldPos), 1.5f, 0.2f, view.viewProjection, clipW);
    const RasterTransportFallback fallback = rasterTransportFallback(params);
    const float3 bg = rasterTransportVolume(pyramid, depth, in.worldPos, in.normal, 1.33f, 0.2f, float(bits.z), view, uint2(in.position.xy),
                                            bits.x, bits.y, in.position.z, fallback.physicalGI ? fallback.environment : float3(0.0f));
    const float boundary = rasterTransportVolumeBoundary(bits.w) ? 1.0f : 0.0f;
    return float4(bg + float3(uv, clipW), boundary);
}
