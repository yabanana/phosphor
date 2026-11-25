// F16 ticket 38a: --capture-linear-signal guide-albedo | guide-normal | guide-material | guide-emission.
// Copies one field of the DI surface record the lighting consumes (GPUDISurface, renderer/gpu_types.h) into an
// RGBA32Float texture that the linear capture reads back (it keeps RGB, alpha = valid is dropped).  p.z selects the field:
//   0 albedo, 1 shading normal, 2 material (roughness, metallic, occlusion bits of pad[0]), 3 emission (unpacked from pad[1]).
// Slots: buffer 0 uint4 (width, height, field, 0), buffer 1 the DI surfaces, texture 0 the output.
// An invalid record writes 0 in every channel; LinearCapture keeps RGB.
// The fields are bit copies: no arithmetic on a copied float.
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/emission_pack.h"
using namespace metal;
using namespace phosphor;

static_assert(sizeof(GPUDISurface) == 96, "GPUDISurface layout (renderer/gpu_types.h)");

kernel void di_guide_capture(constant uint4& p [[buffer(0)]], const device GPUDISurface* surfaces [[buffer(1)]],
                             texture2d<float, access::write> output [[texture(0)]],
                             uint2 pixel [[thread_position_in_grid]]) {
    if (any(pixel >= p.xy)) return;
    const GPUDISurface s = surfaces[pixel.y * p.x + pixel.x];
    float4 value = float4(0.0f);
    if (s.valid != 0u) {
        if (p.z == 0u) value = float4(s.albedo[0], s.albedo[1], s.albedo[2], 1.0f);
        else if (p.z == 1u) value = float4(s.shadingNormal[0], s.shadingNormal[1], s.shadingNormal[2], 1.0f);
        else if (p.z == 2u) value = float4(s.roughness, s.metallic, as_type<float>(s.pad[0]), 1.0f);
        else value = float4(unpackEmission3(s.pad[1]), 1.0f);
    }
    output.write(value, pixel);
}
