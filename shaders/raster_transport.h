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

// F16 ticket 27: the frame the raster transport projects with -- FrameConstants::viewProjection (the matrix that rasterised the frame,
// column-major as the transparent stages' loadMatrix) and the camera position -- by value, so that shaders/transparency_shading.h never
// names an address space (14a P4).  Not called loadMatrix: transparency_lit_vc.metal defines that name after including this header.
struct RasterTransportView {
    float4x4 viewProjection;
    float3   eye;
};

static __attribute__((unused)) RasterTransportView rasterTransportView(constant FrameConstants& frame) {
    constant float* m = frame.viewProjection;
    return RasterTransportView{float4x4(float4(m[0], m[1], m[2], m[3]), float4(m[4], m[5], m[6], m[7]), float4(m[8], m[9], m[10], m[11]),
                                        float4(m[12], m[13], m[14], m[15])),
                               float3(frame.cameraPosition[0], frame.cameraPosition[1], frame.cameraPosition[2])};
}

static __attribute__((unused)) RasterTransportVec rasterTransportVecOf(float3 v) { return RasterTransportVec{v.x, v.y, v.z}; }

// F16 ticket 27: the exit point's uv (decision 07: one refraction at the entry, the exit from the thickness hint; ticket 25 step 4):
// d = refract(-V, N, 1 / max(ior, 1)) (-V when zero), clip = viewProjection * (P + normalize(d) * thickness, 1), uv = clip.xy / clip.w *
// (0.5, -0.5) + 0.5.  clipW = clip.w (ticket 27b's off-screen test: an exit point at or behind the camera plane has clipW <= 1e-6).
static __attribute__((unused)) float2 rasterTransportExitUv(float3 P, float3 N, float3 V, float ior, float thickness, float4x4 viewProjection,
                                                           thread float& clipW) {
    const RasterTransportVec d = rasterTransportDirection(rasterTransportVecOf(V), rasterTransportVecOf(N), ior);
    const RasterTransportVec e = rasterTransportExit(rasterTransportVecOf(P), d, thickness);
    const float4 clip = viewProjection * float4(e.x, e.y, e.z, 1.0f);
    clipW = clip.w;
    const RasterTransportUv uv = rasterTransportClipUv(clip.x, clip.y, clip.w);
    return float2(uv.u, uv.v);
}

// F16 ticket 27: bgR of a volume fragment with a thickness -- one trilinear sample of the pyramid at the exit point's uv, clamped to the
// region, at the roughness level of detail.  Declared interim state until ticket 27b: no depth is consulted (foreground test) and there
// is no edge fade (off-screen fallback); an exit point at or behind the camera plane (clipW <= 1e-6) samples the fragment's own pixel
// centre (R8).
static __attribute__((unused)) float3 rasterTransportVolume(texture2d<float> pyramid, float3 worldPos, float3 normal, float ior, float thickness,
                                                           float lod, RasterTransportView view, uint2 pixel, uint width, uint height) {
    float clipW = 0.0f;
    const float2 uv = rasterTransportExitUv(worldPos, normal, normalize(view.eye - worldPos), ior, thickness, view.viewProjection, clipW);
    const float2 own = (float2(pixel) + 0.5f) / float2(float(width), float(height));
    return pyramid.sample(kRasterTransportSampler, clipW > 1e-6f ? clamp(uv, 0.0f, 1.0f) : own, level(lod)).rgb;
}
