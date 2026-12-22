#pragma once
// F16 ticket 14a: the shared pieces of the lit fragments of the "Transparency" pass (shaders/transparency_lit_body.inc).
// MSL only; include after material_shading.h (ShadingResult, TextureHandle).
//   TransparencyVertexOut       the stage-in of the transparent stages: shaders/transparency_draw.metal's struct, member for
//                               member (a stage interface is matched by member: the meshlet.metal / forward_fs precedent);
//                               pinned by tests/test_transparency_lit.cpp.
//   TRANSPARENCY_FRAGMENT_ARGS  the frozen fragment signature (ticket 14a): every slot ticket 02 declares for a transparent-
//                               surface fragment (renderer/transparency_bindings.h), in 02's names; later tickets bind the
//                               dummies' slots to real resources and change bodies, never this list.  The stage-in type is
//                               the parameter (14b's COLOR_0 twin passes its own).
//                               F16 ticket 26 appended texture 7 (TF_TEX_PYRAMID, the opaque colour pyramid).
//                               F16 ticket 27b appended texture 8 (TF_TEX_OPAQUE_DEPTH, the opaque depth copy of ticket 23b).
//                               F16 battery fix F3: the textures moved into the TF_TEXTURES handle table (an ICB-capable
//                               pipeline refuses a fragment that reads an argument-table texture); every body opens with
//                               TRANSPARENCY_FRAGMENT_TEXTURES, which declares the same names, so the bodies are unchanged.
//   transparencyRow             the row of a shaded fragment: a = saturate(alpha), colour a * C (emission included), each
//                               colour channel clamped to the half range and rounded to half.
//   transparencyRowAt           F16 ticket 26: the row every lit body inserts -- the raster-transport row of a transmissive
//                               fragment on a pipeline with TRANSPARENCY_RASTER_TRANSPORT, transparencyRow otherwise.
//                               F16 ticket 27: its two trailing parameters, worldPos and a RasterTransportView (shaders/
//                               raster_transport.h), let a volume fragment with a thickness sample the pyramid at its exit point.
//                               F16 ticket 27b: opaqueDepth, fragmentDepth and a RasterTransportFallback go before them (foreground, fallback).
//                               F16 ticket 28: a liquid fragment (rasterTransportLiquid) takes its path from the opaque depth
//                               copy at its own pixel; parameter vertexNormal (the plane of the surface) goes before opaqueDepth.
//   transparencyFog             F16 ticket 17: the premultiplied colour of a fogged row, a (C T + (1 - transmittedWeight) I)
//                               (decision 05); transparencyRowFog is transparencyRow with it, and transparencyRowAt takes the
//                               body's fog switch and (I, T) (shaders/fog_lookup.h, included below).
//   transparencyCutOut          F16 ticket 26c: the alpha cut-out of every lit body -- 14a's a == 0 on a pipeline without
//                               TRANSPARENCY_RASTER_TRANSPORT, the glTF alpha mode (renderer/raster_transport_math.h) with it.
//   transparencyVolumeBoundary  F16 ticket 27: the back face of a volume boundary is discarded on a raster-transport pipeline whatever
//                               its doubleSided flag (decision 07 item 5b); every lit body ORs it into its facing discard.
//   transparencyFallbackRadiance  F16 ticket 27b: L_env of the off-screen fallback (the environment term shadeSurface gives).
//   transparencyLiquidBackground  F16 ticket 28: bgR of a liquid -- 27b's volume sample at the liquid path's exit point.
//   transparencyDispersiveBackground  F16 ticket 29: bgR of a dispersive volume -- one pyramid tap per colour channel at its own exit
//                               point (KHR_materials_dispersion); transparencyRowAt's parameter `dispersion` (rasterTransportDispersion).
#ifndef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE
#error "F16 ticket 26: a lit Transparency module defines PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE before including material_shading.h"
#endif
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"
#include "oit_imageblock.h"
#include "renderer/transparency_bindings.h"
#include "gi_common.h" // F16 ticket 16: giIrradiance (called unchanged), the DDGI lookup of the lit fragments
#include "raster_transport.h"
#include "fog_lookup.h"
#include "transparency_footprint.h" // F16.43 decision C: the footprint and coverage of the opaque alpha test

struct TransparencyVertexOut {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint   materialIndex [[flat]];
    uint   mirrored [[flat]];
    float volumeScale [[flat]];
};

// The stage-in of the COLOR_0 twins: the outputs of transparency_mesh_vc and transparency_vs_vc.
struct TransparencyVertexOutVC {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint   materialIndex [[flat]];
    uint   mirrored [[flat]];
    float volumeScale [[flat]];
    float4 color;
};

#define TRANSPARENCY_FRAGMENT_ARGS(StageIn)                                                                                  \
    StageIn in [[stage_in]], bool frontFacing [[front_facing]], OitBlendingArray ib [[imageblock_data]],                    \
        constant FrameConstants& frame [[buffer(MR_FRAME)]], const device GPUMaterial* materials [[buffer(MR_MATERIALS)]],  \
        const device GPULight* lights [[buffer(MR_LIGHTS)]], const device TextureHandle* textures [[buffer(MR_TEXTURES)]],  \
        constant GPUTransparencyParams& p [[buffer(TF_PARAMS)]], constant GPUShadowParams& shadow [[buffer(TF_SHADOW)]],    \
        constant GPUProbeGridParams& probeGrid [[buffer(TF_PROBE_GRID)]],                                                   \
        const device GPUProbeState* probeStates [[buffer(TF_PROBE_STATES)]],                                                \
        constant GPUFogParams& fog [[buffer(TF_FOG_PARAMS)]],                                                               \
        const device GPUFogIntegrated* fogIntegrated [[buffer(TF_FOG_INTEGRATED)]],                                         \
        const device GPUFogCell* fogCells [[buffer(TF_FOG_CELLS)]],                                                         \
        const device TransparencySurfaceTextures& surfaceTextures [[buffer(TF_TEXTURES)]]

// F16 battery fix F3 (2026-12-02): the TF_TEXTURES handle table, one MTLResourceID per texture slot of
// renderer/transparency_bindings.h in slot order (the host writes TF_TEXTURE_BIND_COUNT handles).  Metal refuses an
// ICB-capable render pipeline whose fragment reads an argument-table texture ("Fragment shader cannot be used with indirect
// command buffers"; 13b's indexed lit pipelines failed with every texture-reading specialisation), not one that reads a handle.
struct TransparencySurfaceTextures {
    texture2d<float> hiz;         // MR_TEX_HIZ: never read by a surface fragment
    texture2d<float> irradiance;  // TF_TEX_IRRADIANCE
    texture2d<float> moments;     // TF_TEX_MOMENTS
    depth2d<float>   cascade0;    // TF_TEX_CASCADE0
    depth2d<float>   cascade1;    // TF_TEX_CASCADE1
    depth2d<float>   cascade2;    // TF_TEX_CASCADE2
    depth2d<float>   cascade3;    // TF_TEX_CASCADE3
    texture2d<float> pyramid;     // TF_TEX_PYRAMID
    texture2d<float> opaqueDepth; // TF_TEX_OPAQUE_DEPTH
    texture2d<float> reserved;    // TF_TEX_RESERVED: never read
};

// The first statement of every body: the frozen signature's texture names, read from the handle table (a body that does not
// read one of them leaves it unused).
#define TRANSPARENCY_FRAGMENT_TEXTURES                                                                                       \
    __attribute__((unused)) texture2d<float> irradiance  = surfaceTextures.irradiance;                                        \
    __attribute__((unused)) texture2d<float> moments     = surfaceTextures.moments;                                           \
    __attribute__((unused)) depth2d<float>   cascade0    = surfaceTextures.cascade0;                                          \
    __attribute__((unused)) depth2d<float>   cascade1    = surfaceTextures.cascade1;                                          \
    __attribute__((unused)) depth2d<float>   cascade2    = surfaceTextures.cascade2;                                          \
    __attribute__((unused)) depth2d<float>   cascade3    = surfaceTextures.cascade3;                                          \
    __attribute__((unused)) texture2d<float> pyramid     = surfaceTextures.pyramid;                                           \
    __attribute__((unused)) texture2d<float> opaqueDepth = surfaceTextures.opaqueDepth

struct TransparencyRow {
    half3 premul;        // a * C, each channel clamped to the half range (oitHalfRange) before the rounding
    half  transmittance; // 1 - a
};

static __attribute__((unused)) TransparencyRow transparencyRow(ShadingResult value) {
    const float a = saturate(value.alpha);
    const float3 premul = a * value.color;
    return TransparencyRow{half3(half(oitHalfRange(premul.r)), half(oitHalfRange(premul.g)), half(oitHalfRange(premul.b))),
                           half(1.0f - a)};
}

// F16 ticket 17: the premultiplied colour of a fogged row (decision 05): a (C T + (1 - transmittedWeight) I) with fog = (I, T), the
// four-column prefix of fogLookup at the fragment's view depth.  A row without a transmitted weight (14a's blended row, ticket 26c's
// zero-weight row) passes transmittedWeight 0 (a (C T + I)); ticket 26's raster row passes the luminance of its transmitted weight and
// adds its refraction terms outside.  The caller clamps and rounds.
static __attribute__((unused)) float3 transparencyFog(float3 C, float a, float transmittedWeight, float4 fog) {
    return a * (C * fog.w + (1.0f - transmittedWeight) * fog.xyz);
}

// F16 ticket 17: transparencyRow with the fog (TRANSPARENCY_PARAM_FOG): colour transparencyFog(C, a, 0, fog) clamped to the half range
// and rounded per channel as transparencyRow does; the transmittance is transparencyRow's (the fog does not change it, decision 05).
// a = saturate(value.alpha) as in transparencyRow: transparencyRowAt passes `value` (14a's row) or ticket 26c's `covered`.
static __attribute__((unused)) TransparencyRow transparencyRowFog(ShadingResult value, float4 fog) {
    const float3 premul = transparencyFog(value.color, saturate(value.alpha), 0.0f, fog);
    return TransparencyRow{half3(half(oitHalfRange(premul.r)), half(oitHalfRange(premul.g)), half(oitHalfRange(premul.b))),
                           transparencyRow(value).transmittance};
}

// F16 ticket 27b: L_env of the raster transport's off-screen fallback (decision 07 item 5) -- the radiance shadeSurface gives the
// transmitted environment term (material_shading.h: physicalGI ? environment : hemisphere(transDirection)), along the refracted
// direction of rasterTransportExitUv (refract(-V, N, 1 / max(ior, 1)), -V when zero), normalised as transDirection is.
static __attribute__((unused)) float3 transparencyFallbackRadiance(float3 worldPos, float3 normal, float ior, RasterTransportView view,
                                                                  RasterTransportFallback fallback) {
    const RasterTransportVec d =
        rasterTransportDirection(rasterTransportVecOf(normalize(view.eye - worldPos)), rasterTransportVecOf(normal), ior);
    return fallback.physicalGI ? fallback.environment : hemisphere(normalize(float3(d.x, d.y, d.z)));
}

// F16 ticket 28: bgR of a liquid fragment -- 27b's volume sample (foreground test, edge fade, fallback radiance) at the exit point of the
// liquid's scene path `path` (rasterTransportLiquidThickness) instead of the thickness hint; level of detail and fallback as a volume's.
static __attribute__((unused)) float3 transparencyLiquidBackground(texture2d<float> pyramid, texture2d<float> opaqueDepth, float3 worldPos,
                                                                   float3 normal, float ior, float roughness, float path,
                                                                   RasterTransportView view, uint2 pixel, uint width, uint height,
                                                                   uint levels, float fragmentDepth, RasterTransportFallback fallback) {
    return rasterTransportVolume(pyramid, opaqueDepth, worldPos, normal, ior, path, rasterTransportLod(roughness, ior, width, levels), view,
                                 pixel, width, height, fragmentDepth, transparencyFallbackRadiance(worldPos, normal, ior, view, fallback));
}

// F16 ticket 29: bgR of a dispersive volume fragment (a liquid's too, ticket 28) -- rasterTransportDispersive with the off-screen
// fallback radiance of the green channel (transparencyFallbackRadiance at the material's ior).
static __attribute__((unused)) float3 transparencyDispersiveBackground(texture2d<float> pyramid, texture2d<float> opaqueDepth,
                                                                      float3 worldPos, float3 normal, float greenIor, float dispersion,
                                                                      float3 thickness, float roughness, RasterTransportView view,
                                                                      uint2 pixel, uint width, uint height, uint levels,
                                                                      float fragmentDepth, RasterTransportFallback fallback) {
    return rasterTransportDispersive(pyramid, opaqueDepth, worldPos, normal, greenIor, dispersion, thickness, roughness, levels, view,
                                     pixel, width, height, fragmentDepth,
                                     transparencyFallbackRadiance(worldPos, normal, greenIor, view, fallback));
}

// F16 ticket 26: the row of a lit body.  On a pipeline whose constant 28 carries TRANSPARENCY_RASTER_TRANSPORT, a transmissive fragment
// whose shadeSurface handed over a transmitted weight (material_shading.h, keyed on both bits of constant 28) is a raster-transport fragment:
// bg0 = level 0 of the opaque colour pyramid at its pixel, bgR = rasterTransportThin at the roughness level of detail for a thin-walled
// fragment (no volume feature, or a volume of thickness 0), rasterTransportVolume at the exit point for a volume fragment with a thickness (ticket 27); coverage rasterTransportCoverage, signed colour
// rasterTransportRow, each colour channel clamped to the half range above.  Every other fragment: transparencyRow, unchanged.
// Review F4 (i): with levels 0 (no pyramid in the parameter word) neither bg0 nor bgR reads the texture (both 0): the untinted,
// unblurred scalar row, colour a C and transmittance 1 - a (1 - t_l).
// F16 ticket 26c (residue R10): on a pipeline with the bit, a fragment without a transmitted weight (a transmission texel of 0, a
// metallic surface) takes transparencyRow at the coverage above: a routed material that is not blended keeps coverage 1.
static __attribute__((unused)) TransparencyRow transparencyRowAt(ShadingResult value, texture2d<float> pyramid, uint2 pixel, uint width,
                                                                uint height, uint levels, uint materialFlags, bool fogOn, float4 fog,
                                                                float dispersion,
                                                                float3 vertexNormal,
                                                                texture2d<float> opaqueDepth, float fragmentDepth,
                                                                RasterTransportFallback fallback,
                                                                float3 worldPos, RasterTransportView view) {
    if ((kTransparency & TRANSPARENCY_RASTER_TRANSPORT) == 0u) {
        if (fogOn) return transparencyRowFog(value, fog); // F16 ticket 17: the fogged blended row
        return transparencyRow(value);
    }
    const float a = rasterTransportCoverage(value.alpha, materialFlags);
    if (!lobeHas(value.lobes.features, MATERIAL_FEATURE_TRANSMISSION) || all(value.transmittedWeight == float3(0.0f))) {
        ShadingResult covered = value;
        covered.alpha = a; // saturate(a) == saturate(alpha) for a blended material, 1 for any other
        if (fogOn) return transparencyRowFog(covered, fog); // F16 ticket 17: the fogged row at the alpha mode's coverage
        return transparencyRow(covered);
    }
    const float3 bg0 = levels != 0u ? pyramid.read(pixel, 0u).rgb : float3(0.0f);
    // F16 ticket 28 (decision 07 "Liquids"): a liquid fragment takes its path length from ONE read of the opaque depth copy at its own
    // pixel and its absorption over that path (shadeSurface handed the weight over without the hint's, material_shading.h); tested before
    // 27's thick predicate, so a thickness hint of 0 never makes a liquid's bgR thin-walled (bgR only: shadeSurface's analytic lights
    // keep the hint's thin-walled rule, transThin in material_shading.h, brief 28 R14).  No read without the pyramid (review F4 (i)).
    const bool liquid = levels != 0u && rasterTransportLiquid(materialFlags);
    const float liquidDepth = liquid ? opaqueDepth.read(pixel, 0u).x : 0.0f;
    const float liquidPath =
        liquid ? rasterTransportLiquidThickness(fragmentDepth, liquidDepth, worldPos, vertexNormal, value.normal, value.lobes.ior, view) : 0.0f;
    if (liquid)
        value.transmittedWeight *= bsdfVolumeAbsorption(
            float3(value.lobes.attenuationColor[0], value.lobes.attenuationColor[1], value.lobes.attenuationColor[2]),
            value.lobes.attenuationDistance, liquidPath);
    const bool thick = lobeHas(value.lobes.features, MATERIAL_FEATURE_VOLUME) && value.lobes.volumeThickness > 0.0f;
    // F16 ticket 29 (KHR_materials_dispersion; ticket 28's "three x, three exit points"): a volume or liquid fragment with dispersion > 0
    // takes one pyramid tap per colour channel; channel c travels dispersiveThickness[c] -- the volume's hint, or the liquid's scene path
    // for the channel's ior from the ONE depth sample ticket 28 read (green: liquidPath).  Dispersion 0 keeps the arms below (brief 29 R4).
    const bool dispersive = (thick || liquid) && dispersion > 0.0f;
    const float3 dispersiveThickness =
        dispersive && liquid
            ? float3(rasterTransportLiquidThickness(fragmentDepth, liquidDepth, worldPos, vertexNormal, value.normal,
                                                    rasterTransportDispersionIor(value.lobes.ior, dispersion, 0u), view),
                     liquidPath,
                     rasterTransportLiquidThickness(fragmentDepth, liquidDepth, worldPos, vertexNormal, value.normal,
                                                    rasterTransportDispersionIor(value.lobes.ior, dispersion, 2u), view))
            : float3(value.lobes.volumeThickness);
    const float3 bgR = levels == 0u ? float3(0.0f)
                       : dispersive
                           ? transparencyDispersiveBackground(pyramid, opaqueDepth, worldPos, value.normal, value.lobes.ior, dispersion,
                                                              dispersiveThickness, value.roughness, view, pixel, width, height, levels,
                                                              fragmentDepth, fallback)
                       : liquid
                           ? transparencyLiquidBackground(pyramid, opaqueDepth, worldPos, value.normal, value.lobes.ior, value.roughness,
                                                          liquidPath, view, pixel, width, height, levels, fragmentDepth, fallback)
                       : thick
                           ? rasterTransportVolume(pyramid, opaqueDepth, worldPos, value.normal, value.lobes.ior,
                                                   value.lobes.volumeThickness,
                                                   rasterTransportLod(value.roughness, value.lobes.ior, width, levels), view, pixel,
                                                   width, height, fragmentDepth,
                                                   transparencyFallbackRadiance(worldPos, value.normal, value.lobes.ior, view, fallback))
                           : rasterTransportThin(pyramid, pixel, rasterTransportLod(value.roughness, value.lobes.ior, width, levels),
                                                 width, height);
    const RasterTransportRow row =
        rasterTransportRow(RasterTransportRgb{value.color.r, value.color.g, value.color.b},
                           RasterTransportRgb{value.transmittedWeight.r, value.transmittedWeight.g, value.transmittedWeight.b},
                           RasterTransportRgb{bgR.r, bgR.g, bgR.b}, RasterTransportRgb{bg0.r, bg0.g, bg0.b}, a);
    // F16 ticket 17 (ticket 26's fog rule): with the fog the colour is transparencyFog(C, a, t_l, fog) + a (T_rgb bgR - t_l bg0), t_l the
    // luminance of the transmitted weight T_rgb; the transmittance stays the raster row's.
    const float tl =
        rasterTransportLuminance(RasterTransportRgb{value.transmittedWeight.r, value.transmittedWeight.g, value.transmittedWeight.b});
    const float3 colour = fogOn ? transparencyFog(value.color, a, tl, fog) + a * (value.transmittedWeight * bgR - tl * bg0)
                                : float3(row.r, row.g, row.b);
    return TransparencyRow{half3(half(oitHalfRange(colour.r)), half(oitHalfRange(colour.g)), half(oitHalfRange(colour.b))), half(row.t)};
}

// F16 ticket 26c: the alpha cut-out of a lit body (each lit body discards on it right after shadeSurface, before its row).  On a
// pipeline without TRANSPARENCY_RASTER_TRANSPORT every fragment is blended: 14a's rule a == 0 (no coverage, no row) in 14a's own
// expression, so those pipelines keep 14a's code; with the bit, the glTF alpha mode (renderer/raster_transport_math.h).
static __attribute__((unused)) bool transparencyCutOut(float alpha, float alphaCutoff, uint materialFlags) {
    if ((kTransparency & TRANSPARENCY_RASTER_TRANSPORT) == 0u) return saturate(alpha) == 0.0f;
    return rasterTransportDiscard(alpha, alphaCutoff, materialFlags);
}

// F16 ticket 27 (decision 07 item 5b): the back face of a volume boundary is discarded on a raster-transport pipeline whatever its
// doubleSided flag (KHR_materials_volume); the lit bodies OR it into their facing discard.  Constant 28 without
// TRANSPARENCY_RASTER_TRANSPORT specialises it to false (frames without a routed instance keep 14a's single-sided rule exactly).
static __attribute__((unused)) bool transparencyVolumeBoundary(uint materialFlags) {
    return (kTransparency & TRANSPARENCY_RASTER_TRANSPORT) != 0u && rasterTransportVolumeBoundary(materialFlags);
}
