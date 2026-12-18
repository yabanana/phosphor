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

// F16 ticket 29: the KHR_materials_dispersion value of a lit fragment's material -- GPUMaterialExt1::dispersion (ticket 02, offset 68)
// read straight from record 1 as shadeSurface reads it (frame.materialExtensions + extensionIndex + 1), only for a volume boundary
// (TRANSMISSION and VOLUME in the feature bits, rasterTransportVolumeBoundary: the record exists); 0 for every other material.
static __attribute__((unused)) float rasterTransportDispersion(constant FrameConstants& frame, const device GPUMaterial& m) {
    if (!rasterTransportVolumeBoundary(m.flags) || m.extensionIndex == MATERIAL_EXTENSION_INVALID) return 0.0f;
    return reinterpret_cast<const device GPUMaterialExt1*>(frame.materialExtensions + m.extensionIndex + 1u)->dispersion;
}

// F16 ticket 29 (support ids three_pyramid_taps_per_channel_ior, green_channel_decides_path_foreground_and_fade): bgR of a dispersive
// volume fragment.  The green channel (the material's ior) decides as rasterTransportVolume does: its exit point's texel makes the
// foreground test (an opaque surface in front gives the fragment's own pixel, rasterTransportThin at the green level of detail,
// weight 1) and its uv gives the edge weight w (not above 0: `fallback` exactly; NaN-safe).  Otherwise each colour channel samples the
// pyramid once at its own exit point and level of detail (rasterTransportDispersionIor) and keeps its own channel; a red or blue exit
// point at or behind the camera plane samples at the green uv.  Channel c travels thickness[c] (r, g, b): the volume's hint for all three,
// a liquid's scene path for the channel's ior (ticket 28: three paths, three exit points; one depth sample).
static __attribute__((unused)) float3 rasterTransportDispersive(texture2d<float> pyramid, texture2d<float> opaqueDepth, float3 worldPos,
                                                               float3 normal, float ior, float dispersion, float3 thickness,
                                                               float roughness, uint levels, RasterTransportView view, uint2 pixel,
                                                               uint width, uint height, float fragmentDepth, float3 fallback) {
    const float3 eyeOffset = view.eye - worldPos;
    const float3 V = eyeOffset * rsqrt(dot(eyeOffset, eyeOffset));
    const float lodG = rasterTransportLod(roughness, ior, width, levels);
    float clipW = 0.0f;
    const float2 uv = rasterTransportExitUv(worldPos, normal, V, ior, thickness.y, view.viewProjection, clipW);
    if (rasterTransportOnScreen(uv.x, uv.y, clipW)) {
        const RasterTransportTexel texel = rasterTransportTexel(uv.x, uv.y, width, height);
        if (rasterTransportInFront(opaqueDepth.read(uint2(texel.x, texel.y), 0u).x, fragmentDepth))
            return rasterTransportThin(pyramid, pixel, lodG, width, height);
    }
    const float w = rasterTransportEdgeWeight(uv.x, uv.y, clipW);
    if (!(w > 0.0f)) return fallback;
    const float iorR = rasterTransportDispersionIor(ior, dispersion, 0u);
    const float iorB = rasterTransportDispersionIor(ior, dispersion, 2u);
    float clipR = 0.0f;
    float clipB = 0.0f;
    const float2 uvR = rasterTransportExitUv(worldPos, normal, V, iorR, thickness.x, view.viewProjection, clipR);
    const float2 uvB = rasterTransportExitUv(worldPos, normal, V, iorB, thickness.z, view.viewProjection, clipB);
    const float2 uvG = clamp(uv, 0.0f, 1.0f);
    const float red = pyramid.sample(kRasterTransportSampler, clipR > 1e-6f ? clamp(uvR, 0.0f, 1.0f) : uvG,
                                     level(rasterTransportLod(roughness, iorR, width, levels))).r;
    const float green = pyramid.sample(kRasterTransportSampler, uvG, level(lodG)).g;
    const float blue = pyramid.sample(kRasterTransportSampler, clipB > 1e-6f ? clamp(uvB, 0.0f, 1.0f) : uvG,
                                      level(rasterTransportLod(roughness, iorB, width, levels))).b;
    const float3 sampled = float3(red, green, blue);
    return w < 1.0f ? w * sampled + (1.0f - w) * fallback : sampled;
}
