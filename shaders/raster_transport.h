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

// F16 ticket 27b: the radiance inputs of the off-screen fallback (decision 07 item 5) -- GPUTransparencyParams::environment and the
// TRANSPARENCY_PARAM_PHYSICAL_GI bit, the two values every lit body hands shadeSurface -- by value, as RasterTransportView.
struct RasterTransportFallback {
    float3 environment;
    bool   physicalGI;
};

static __attribute__((unused)) RasterTransportFallback rasterTransportFallback(constant GPUTransparencyParams& p) {
    return RasterTransportFallback{float3(p.environment[0], p.environment[1], p.environment[2]),
                                   (p.flags & TRANSPARENCY_PARAM_PHYSICAL_GI) != 0u};
}

// F16 ticket 27b (decision 07 items 4 and 5, ticket 25 steps 5 and 7): bgR of a volume fragment with a thickness.  On screen, the
// opaque depth copy at the exit point's texel makes the foreground test: an opaque surface in front of the fragment (relative margin
// 1e-3 of its view depth) gives the unrefracted sample, the fragment's own pixel exactly as a thin-walled fragment (rasterTransportThin),
// weight 1.  Otherwise w = rasterTransportEdgeWeight blends the clamped pyramid sample with `fallback`, the declared environment along
// the refracted direction (transparencyFallbackRadiance): w = 0 off screen and at or behind the camera plane (`fallback` exactly: no
// texel read, no sample; F16 ticket 27c: a NaN w too, NaN-safe form), w = 1 deeper than the 0.05 band (the sample exactly), a linear blend inside the band.
static __attribute__((unused)) float3 rasterTransportVolume(texture2d<float> pyramid, texture2d<float> opaqueDepth, float3 worldPos,
                                                           float3 normal, float ior, float thickness, float lod, RasterTransportView view,
                                                           uint2 pixel, uint width, uint height, float fragmentDepth, float3 fallback) {
    float clipW = 0.0f;
    const float2 uv = rasterTransportExitUv(worldPos, normal, normalize(view.eye - worldPos), ior, thickness, view.viewProjection, clipW);
    if (rasterTransportOnScreen(uv.x, uv.y, clipW)) {
        const RasterTransportTexel texel = rasterTransportTexel(uv.x, uv.y, width, height);
        if (rasterTransportInFront(opaqueDepth.read(uint2(texel.x, texel.y), 0u).x, fragmentDepth))
            return rasterTransportThin(pyramid, pixel, lod, width, height);
    }
    const float w = rasterTransportEdgeWeight(uv.x, uv.y, clipW);
    if (!(w > 0.0f)) return fallback;
    const float3 sampled = pyramid.sample(kRasterTransportSampler, clamp(uv, 0.0f, 1.0f), level(lod)).rgb;
    return w >= 1.0f ? sampled : w * sampled + (1.0f - w) * fallback;
}

// F16 ticket 28 (decision 07 "Liquids", directive R17): the path length of a liquid fragment for one index of refraction, from the raw
// depths of the fragment and of the opaque depth copy at the fragment's own pixel (support id
// liquid_depth_lookup_at_own_pixel_not_refracted_texel: the refracted texel depends on the length being computed; the caller reads the copy
// once), the view distance, and the cosines of the view and refracted directions (rasterTransportDirection: refract(-V, N, 1 / max(ior, 1))
// with the shading normal N) against the plane of the surface (the interpolated vertex normal; magnitudes only).
static __attribute__((unused)) float rasterTransportLiquidThickness(float fragmentDepth, float depthOpaque, float3 worldPos, float3 vertexNormal,
                                                                   float3 normal, float ior, RasterTransportView view) {
    const float3 toEye = view.eye - worldPos;
    const float viewDistance = length(toEye);
    const float3 v = toEye / viewDistance;
    const float3 plane = normalize(vertexNormal);
    const RasterTransportVec r = rasterTransportDirection(rasterTransportVecOf(v), rasterTransportVecOf(normal), ior);
    return rasterTransportLiquidPath(viewDistance, fragmentDepth, depthOpaque, abs(dot(plane, v)), abs(dot(plane, float3(r.x, r.y, r.z))));
}
