#pragma once
// F16 ticket 14a: the shared pieces of the lit fragments of the "Transparency" pass (shaders/transparency_lit.metal; 14b's
// COLOR_0 twin and 15a's RT twin reuse them).  MSL only; include after material_shading.h (ShadingResult, TextureHandle).
//   TransparencyVertexOut       the stage-in of the transparent stages: shaders/transparency_draw.metal's struct, member for
//                               member (a stage interface is matched by member: the meshlet.metal / forward_fs precedent);
//                               pinned by tests/test_transparency_lit.cpp.
//   OitOut                      the fragment's output, the four rows (MSL 5.6.3.2).
//   TRANSPARENCY_FRAGMENT_ARGS  the frozen fragment signature (ticket 14a): every slot ticket 02 declares for a transparent-
//                               surface fragment (renderer/transparency_bindings.h), in 02's names; later tickets bind the
//                               dummies' slots to real resources and change bodies, never this list.  The stage-in type is
//                               the parameter (14b's COLOR_0 twin passes its own).
//                               F16 ticket 26 appended texture 7 (TF_TEX_PYRAMID, the opaque colour pyramid).
//   transparencyRow             the row of a shaded fragment: a = saturate(alpha), colour a * C (emission included), each
//                               colour channel clamped to the half range and rounded to half as 09b's unlit fragment does.
//   transparencyRowAt           F16 ticket 26: the row every lit body inserts -- the raster-transport row of a transmissive
//                               fragment on a pipeline with TRANSPARENCY_RASTER_TRANSPORT, transparencyRow otherwise.
//   transparencyCutOut          F16 ticket 26c: the alpha cut-out of every lit body -- 14a's a == 0 on a pipeline without
//                               TRANSPARENCY_RASTER_TRANSPORT, the glTF alpha mode (renderer/raster_transport_math.h) with it.
#ifndef PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE
#error "F16 ticket 26: a lit Transparency module defines PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE before including material_shading.h"
#endif
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"
#include "renderer/transparency_bindings.h"
#include "gi_common.h" // F16 ticket 16: giIrradiance (called unchanged), the DDGI lookup of the lit fragments
#include "raster_transport.h"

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

struct OitOut {
    OitBlendingArray ib [[imageblock_data]];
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
        texture2d<float> irradiance [[texture(TF_TEX_IRRADIANCE)]], texture2d<float> moments [[texture(TF_TEX_MOMENTS)]],    \
        depth2d<float> cascade0 [[texture(TF_TEX_CASCADE0)]], depth2d<float> cascade1 [[texture(TF_TEX_CASCADE1)]],         \
        depth2d<float> cascade2 [[texture(TF_TEX_CASCADE2)]], depth2d<float> cascade3 [[texture(TF_TEX_CASCADE3)]],         \
        texture2d<float> pyramid [[texture(TF_TEX_PYRAMID)]]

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

// F16 ticket 26: the row of a lit body.  On a pipeline whose constant 28 carries TRANSPARENCY_RASTER_TRANSPORT, a transmissive fragment
// whose shadeSurface handed over a transmitted weight (material_shading.h, keyed on both bits of constant 28) is a raster-transport fragment:
// bg0 = level 0 of the opaque colour pyramid at its pixel, bgR = rasterTransportThin at the roughness level of detail for a thin-walled
// fragment (no volume feature), bg0 for a volume fragment (ticket 27 replaces it); coverage rasterTransportCoverage, signed colour
// rasterTransportRow, each colour channel clamped to the half range above.  Every other fragment: transparencyRow, unchanged.
// Review F4 (i): with levels 0 (no pyramid in the parameter word) neither bg0 nor bgR reads the texture (both 0): the untinted,
// unblurred scalar row, colour a C and transmittance 1 - a (1 - t_l).
// F16 ticket 26c (residue R10): on a pipeline with the bit, a fragment without a transmitted weight (a transmission texel of 0, a
// metallic surface) takes transparencyRow at the coverage above: a routed material that is not blended keeps coverage 1.
static __attribute__((unused)) TransparencyRow transparencyRowAt(ShadingResult value, texture2d<float> pyramid, uint2 pixel, uint width,
                                                                uint height, uint levels, uint materialFlags) {
    if ((kTransparency & TRANSPARENCY_RASTER_TRANSPORT) == 0u) return transparencyRow(value);
    const float a = rasterTransportCoverage(value.alpha, materialFlags);
    if (!lobeHas(value.lobes.features, MATERIAL_FEATURE_TRANSMISSION) || all(value.transmittedWeight == float3(0.0f))) {
        ShadingResult covered = value;
        covered.alpha = a; // saturate(a) == saturate(alpha) for a blended material, 1 for any other
        return transparencyRow(covered);
    }
    const float3 bg0 = levels != 0u ? pyramid.read(pixel, 0u).rgb : float3(0.0f);
    const float3 bgR = levels == 0u ? float3(0.0f)
                       : lobeHas(value.lobes.features, MATERIAL_FEATURE_VOLUME)
                           ? bg0
                           : rasterTransportThin(pyramid, pixel, rasterTransportLod(value.roughness, value.lobes.ior, width, levels),
                                                 width, height);
    const RasterTransportRow row =
        rasterTransportRow(RasterTransportRgb{value.color.r, value.color.g, value.color.b},
                           RasterTransportRgb{value.transmittedWeight.r, value.transmittedWeight.g, value.transmittedWeight.b},
                           RasterTransportRgb{bgR.r, bgR.g, bgR.b}, RasterTransportRgb{bg0.r, bg0.g, bg0.b}, a);
    return TransparencyRow{half3(half(oitHalfRange(row.r)), half(oitHalfRange(row.g)), half(oitHalfRange(row.b))), half(row.t)};
}

// F16 ticket 26c: the alpha cut-out of a lit body (each lit body discards on it right after shadeSurface, before its row).  On a
// pipeline without TRANSPARENCY_RASTER_TRANSPORT every fragment is blended: 14a's rule a == 0 (no coverage, no row) in 14a's own
// expression, so those pipelines keep 14a's code; with the bit, the glTF alpha mode (renderer/raster_transport_math.h).
static __attribute__((unused)) bool transparencyCutOut(float alpha, float alphaCutoff, uint materialFlags) {
    if ((kTransparency & TRANSPARENCY_RASTER_TRANSPORT) == 0u) return saturate(alpha) == 0.0f;
    return rasterTransportDiscard(alpha, alphaCutoff, materialFlags);
}
