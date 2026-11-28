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
//   transparencyRow             the row of a shaded fragment: a = saturate(alpha), colour a * C (emission included), each
//                               colour channel clamped to the half range and rounded to half as 09b's unlit fragment does.
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"
#include "renderer/transparency_bindings.h"
#include "gi_common.h" // F16 ticket 16: giIrradiance (called unchanged), the DDGI lookup of the lit fragments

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
        depth2d<float> cascade2 [[texture(TF_TEX_CASCADE2)]], depth2d<float> cascade3 [[texture(TF_TEX_CASCADE3)]]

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
