// F16 ticket 15b: transparency_lit_csm_fs, the lit fragment of the "Transparency" pass when the shadow mode is CSM without RT (the
// CSM pair of TransparencyPasses: shaders/transparency_draw.metal's mesh and indexed stages, nothing linked).  Its body is
// transparency_lit_fs's (shaders/transparency_lit.metal, ticket 14a) with one change: the sun term is multiplied by the hard
// comparison of the fragment with the CSM cascade depth maps (TRANSPARENCY_PARAM_SUN_CSM; visibility 1 without it, the
// --debug-transparency-corrupt visibility control) under the opaque receiver's cascade choice, normal offset and bias
// (csmSurfaceVisibility, shaders/shadow_csm_lookup.h; decision 06, directive S6): no PCSS filter, no cascade blend, no transmittance
// map.  transparency_lit_csm_fs_vc is its COLOR_0 twin (ticket 14b's transparency_lit_fs_vc with the same change; the _vc CSM pair
// takes its mesh and vertex stages from shaders/transparency_lit_vc.metal).  Its own module: every existing module's AIR stays
// byte-identical.  Loops: 09b's skew loop and the lookup's four-cascade search, both bounded; no barrier, no wait.
// F16 ticket 26: shadeSurface hands the transmitted weight of a Transparency-pass fragment to the row (material_shading.h).
#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "material_shading.h"
#pragma clang diagnostic pop
#include "transparency_shading.h"
#include "shadow_csm_lookup.h"

constant uint OIT_SKEW_MAX = 100000u; // --debug-oit-skew range of ticket 03 (the loop's hard bound), as transparency_draw.metal

// The hard cascade lookup of one fragment: the geometric normal from the world-position derivatives (the interpolated normal where
// they are degenerate), the view depth of the reverse-Z infinite projection (clip w = 1 / position.w), csmSurfaceVisibility.
static float transparencyCsmVisibility(float3 worldPos, float3 dpdx, float3 dpdy, float3 shadingNormal, float viewDepth,
                                       constant GPUShadowParams& shadow, depth2d<float> map0, depth2d<float> map1,
                                       depth2d<float> map2, depth2d<float> map3) {
    float3 normal = cross(dpdx, dpdy);
    if (dot(normal, normal) < 1e-20f) normal = shadingNormal; // a degenerate derivative (the opaque receiver discards those)
    return csmSurfaceVisibility(worldPos, normalize(normal), viewDepth, shadow, map0, map1, map2, map3);
}

fragment OitOut transparency_lit_csm_fs(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOut)) {
    TRANSPARENCY_FRAGMENT_TEXTURES; // F16 battery fix F3: the TF_TEXTURES handles under the frozen signature's names
    // Raster derivatives first, in uniform control flow (09b's order): shadeSurface samples with them.  F16.43 decision C: the
    // footprint and coverage of this frame's opaque alpha test (shaders/transparency_footprint.h), before any discard.
    const TransparencyFootprint footprint = transparencyFootprint(p, in.uv, materials, in.materialIndex, textures, frame);
    const float2 uvDx = footprint.uvDx;
    const float2 uvDy = footprint.uvDy;
    const float3 dpdx = dfdx(in.worldPos); // F16 ticket 15b: the lookup's geometric normal, in uniform control flow too
    const float3 dpdy = dfdy(in.worldPos);
    // F16 ticket 16: the geometric normal of the DDGI lookup, from the world-position derivatives (uniform control flow too).
    const float3 giGeometric = cross(dfdx(in.worldPos), dfdy(in.worldPos));
    // Facing (A2; ticket 19 verifies): the F5 mirrored rule decides the back face of a single-sided material.
    const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);
    if (((materials[in.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u || transparencyVolumeBoundary(materials[in.materialIndex].flags)) && !front)
        discard_fragment();
    // F16 ticket 15b: the sun visibility (LIT-2 @csm); 1 without TRANSPARENCY_PARAM_SUN_CSM.
    const float sunVisibility = (p.flags & TRANSPARENCY_PARAM_SUN_CSM) != 0u
                                    ? transparencyCsmVisibility(in.worldPos, dpdx, dpdy, in.normal, 1.0f / in.position.w, shadow,
                                                                cascade0, cascade1, cascade2, cascade3)
                                    : 1.0f;
    // F16 ticket 16 (LIT-3): with a GI mode on (TRANSPARENCY_PARAM_GI) the diffuse indirect term is giIrradiance of this frame's
    // probe atlas (current atlas) at the world position and the geometric normal turned towards the camera: ddgi_resolve's
    // arguments (shaders/ddgi.metal) and the receiver prepass's orientation (shaders/forward_surface.inc).  The lookup normalises
    // and returns 0 for a degenerate normal.  --debug-transparency-corrupt gi-normal looks up at -N (LIT-3's control).
    const bool gi = (p.flags & TRANSPARENCY_PARAM_GI) != 0u;
    float3 giE = float3(0.0f);
    if (gi) {
        const float3 eye(frame.cameraPosition[0], frame.cameraPosition[1], frame.cameraPosition[2]);
        float3 giNormal = giGeometric;
        if (dot(giNormal, eye - in.worldPos) < 0.0f) giNormal = -giNormal;
        if (p.corrupt == TRANSPARENCY_CORRUPT_GI_NORMAL) giNormal = -giNormal;
        giE = giIrradiance(in.worldPos, giNormal, probeGrid, probeStates, irradiance, moments, true);
    }
    const SurfaceInput surface{in.worldPos, in.normal, in.tangent, in.uv, uvDx, uvDy,
                               in.materialIndex, in.mirrored, frontFacing, in.volumeScale};
    ShadingResult value =
        shadeSurface(surface, frame, materials, lights, textures, false, float3(sunVisibility), p.sunIndex, false, float3(0.0f), gi, giE,
                     false, (p.flags & TRANSPARENCY_PARAM_PHYSICAL_GI) != 0u, false,
                     float3(p.environment[0], p.environment[1], p.environment[2]), p.sunAngularRadius);
    value.alpha = transparencyCoverage(footprint, value.alpha); // F16.43 decision C: the opaque alpha test's coverage
    // F16 ticket 26c: the alpha cut-out (transparency_shading.h): 14a's a == 0, or the glTF alpha mode under raster transport
    if (transparencyCutOut(value.alpha, materials[in.materialIndex].alphaCutoff, materials[in.materialIndex].flags)) discard_fragment();
    // F16 ticket 17 (FOG-1, decision 05): with --fog on (TRANSPARENCY_PARAM_FOG) the row carries the froxel fog in front of the
    // fragment: (I, T) = fogLookup at its pixel and view depth (clip w of the reverse-Z infinite projection, clamped to the far
    // distance as fog_apply clamps the opaque one); transparencyRowAt inserts a (C T + I) and keeps the transmittance.
    const bool fogOn = (p.flags & TRANSPARENCY_PARAM_FOG) != 0u;
    const float4 fogLT =
        fogOn ? fogLookup(uint2(in.position.xy), min(fog.farDistance, 1.0f / in.position.w), fog, fogIntegrated, fogCells)
              : float4(0.0f, 0.0f, 0.0f, 1.0f);
    const TransparencyRow row = transparencyRowAt(value, pyramid, uint2(in.position.xy), p.regionWidth, p.regionHeight, p.pyramidLevels,
                                                  materials[in.materialIndex].flags, fogOn, fogLT,
                                                  rasterTransportDispersion(frame, materials[in.materialIndex]),
                                                  in.normal, opaqueDepth, in.position.z,
                                                  rasterTransportFallback(p), in.worldPos, rasterTransportView(frame));
    // --debug-oit-skew N (decision 02 answer 2; 09b's mesh-path raster-order gate): N dummy iterations before the imageblock
    // access, on materials of even index.
    float skew = in.position.x;
    if ((in.materialIndex & 1u) == 0u) {
        const uint n = min(p.skewIterations, OIT_SKEW_MAX);
        for (uint i = 0u; i < n; ++i) skew = skew * 1.0001f + 0.25f;
    }
    if (skew < 0.0f) discard_fragment(); // never true (skew >= position.x >= 0): keeps the dummy loop alive
    const OitRow f =
        OitRow{float(row.premul.r), float(row.premul.g), float(row.premul.b), float(row.transmittance), in.position.z};
    OitRows rows;
    rows.r0 = OitRow{float(ib.c0.r), float(ib.c0.g), float(ib.c0.b), float(ib.c0.a), ib.z0};
    rows.r1 = OitRow{float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a), ib.z1};
    rows.r2 = OitRow{float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a), ib.z2};
    rows.r3 = OitRow{float(ib.c3.r), float(ib.c3.g), float(ib.c3.b), float(ib.c3.a), ib.z3};
    rows = oitInsert(rows, f);
    OitOut out;
    out.ib.c0 = half4(half(oitHalfRange(rows.r0.r)), half(oitHalfRange(rows.r0.g)), half(oitHalfRange(rows.r0.b)), half(rows.r0.t));
    out.ib.c1 = half4(half(oitHalfRange(rows.r1.r)), half(oitHalfRange(rows.r1.g)), half(oitHalfRange(rows.r1.b)), half(rows.r1.t));
    out.ib.c2 = half4(half(oitHalfRange(rows.r2.r)), half(oitHalfRange(rows.r2.g)), half(oitHalfRange(rows.r2.b)), half(rows.r2.t));
    out.ib.c3 = half4(half(oitHalfRange(rows.r3.r)), half(oitHalfRange(rows.r3.g)), half(oitHalfRange(rows.r3.b)), half(rows.r3.t));
    out.ib.z0 = rows.r0.z;
    out.ib.z1 = rows.r1.z;
    out.ib.z2 = rows.r2.z;
    out.ib.z3 = rows.r3.z;
    return out;
}

// F16 ticket 15b (ticket 14b's COLOR_0 twins): shaders/transparency_lit_vc.metal's stage-in, member for member (P1 compares the two
// structs): the vertex outputs of transparency_mesh_vc / transparency_vs_vc, the stages of the _vc CSM pair.
struct TransparencyVertexOutVC {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint   materialIndex [[flat]];
    uint   mirrored [[flat]];
    float volumeScale [[flat]];
    float4 color; // F16 ticket 14b (COLOR_0): the vertex colour, the _vc entry points only
};

fragment OitOut transparency_lit_csm_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)) {
    TRANSPARENCY_FRAGMENT_TEXTURES; // F16 battery fix F3: the TF_TEXTURES handles under the frozen signature's names
    // Raster derivatives first, in uniform control flow (09b's order): shadeSurface samples with them.  F16.43 decision C: the
    // footprint and coverage of this frame's opaque alpha test (shaders/transparency_footprint.h), before any discard.
    const TransparencyFootprint footprint = transparencyFootprint(p, in.uv, materials, in.materialIndex, textures, frame);
    const float2 uvDx = footprint.uvDx;
    const float2 uvDy = footprint.uvDy;
    const float3 dpdx = dfdx(in.worldPos); // F16 ticket 15b: the lookup's geometric normal, in uniform control flow too
    const float3 dpdy = dfdy(in.worldPos);
    // F16 ticket 16: the geometric normal of the DDGI lookup, from the world-position derivatives (uniform control flow too).
    const float3 giGeometric = cross(dfdx(in.worldPos), dfdy(in.worldPos));
    // Facing (A2; ticket 19 verifies): the F5 mirrored rule decides the back face of a single-sided material.
    const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);
    if (((materials[in.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u || transparencyVolumeBoundary(materials[in.materialIndex].flags)) && !front)
        discard_fragment();
    // F16 ticket 15b: the sun visibility (LIT-2 @csm); 1 without TRANSPARENCY_PARAM_SUN_CSM.
    const float sunVisibility = (p.flags & TRANSPARENCY_PARAM_SUN_CSM) != 0u
                                    ? transparencyCsmVisibility(in.worldPos, dpdx, dpdy, in.normal, 1.0f / in.position.w, shadow,
                                                                cascade0, cascade1, cascade2, cascade3)
                                    : 1.0f;
    // F16 ticket 16 (LIT-3): with a GI mode on (TRANSPARENCY_PARAM_GI) the diffuse indirect term is giIrradiance of this frame's
    // probe atlas (current atlas) at the world position and the geometric normal turned towards the camera: ddgi_resolve's
    // arguments (shaders/ddgi.metal) and the receiver prepass's orientation (shaders/forward_surface.inc).  The lookup normalises
    // and returns 0 for a degenerate normal.  --debug-transparency-corrupt gi-normal looks up at -N (LIT-3's control).
    const bool gi = (p.flags & TRANSPARENCY_PARAM_GI) != 0u;
    float3 giE = float3(0.0f);
    if (gi) {
        const float3 eye(frame.cameraPosition[0], frame.cameraPosition[1], frame.cameraPosition[2]);
        float3 giNormal = giGeometric;
        if (dot(giNormal, eye - in.worldPos) < 0.0f) giNormal = -giNormal;
        if (p.corrupt == TRANSPARENCY_CORRUPT_GI_NORMAL) giNormal = -giNormal;
        giE = giIrradiance(in.worldPos, giNormal, probeGrid, probeStates, irradiance, moments, true);
    }
    SurfaceInput surface{in.worldPos, in.normal, in.tangent, in.uv, uvDx, uvDy,
                         in.materialIndex, in.mirrored, frontFacing, in.volumeScale};
    surface.vertexColor = in.color; // F16 ticket 14b (COLOR_0): read by shadeSurface only under kVertexColor
    ShadingResult value =
        shadeSurface(surface, frame, materials, lights, textures, false, float3(sunVisibility), p.sunIndex, false, float3(0.0f), gi, giE,
                     false, (p.flags & TRANSPARENCY_PARAM_PHYSICAL_GI) != 0u, false,
                     float3(p.environment[0], p.environment[1], p.environment[2]), p.sunAngularRadius);
    value.alpha = transparencyCoverage(footprint, value.alpha, in.color.a); // F16.43 decision C: the opaque alpha test's coverage
    // F16 ticket 26c: the alpha cut-out (transparency_shading.h): 14a's a == 0, or the glTF alpha mode under raster transport
    if (transparencyCutOut(value.alpha, materials[in.materialIndex].alphaCutoff, materials[in.materialIndex].flags)) discard_fragment();
    // F16 ticket 17 (FOG-1, decision 05): with --fog on (TRANSPARENCY_PARAM_FOG) the row carries the froxel fog in front of the
    // fragment: (I, T) = fogLookup at its pixel and view depth (clip w of the reverse-Z infinite projection, clamped to the far
    // distance as fog_apply clamps the opaque one); transparencyRowAt inserts a (C T + I) and keeps the transmittance.
    const bool fogOn = (p.flags & TRANSPARENCY_PARAM_FOG) != 0u;
    const float4 fogLT =
        fogOn ? fogLookup(uint2(in.position.xy), min(fog.farDistance, 1.0f / in.position.w), fog, fogIntegrated, fogCells)
              : float4(0.0f, 0.0f, 0.0f, 1.0f);
    const TransparencyRow row = transparencyRowAt(value, pyramid, uint2(in.position.xy), p.regionWidth, p.regionHeight, p.pyramidLevels,
                                                  materials[in.materialIndex].flags, fogOn, fogLT,
                                                  rasterTransportDispersion(frame, materials[in.materialIndex]),
                                                  in.normal, opaqueDepth, in.position.z,
                                                  rasterTransportFallback(p), in.worldPos, rasterTransportView(frame));
    // --debug-oit-skew N (decision 02 answer 2; 09b's mesh-path raster-order gate): N dummy iterations before the imageblock
    // access, on materials of even index.
    float skew = in.position.x;
    if ((in.materialIndex & 1u) == 0u) {
        const uint n = min(p.skewIterations, OIT_SKEW_MAX);
        for (uint i = 0u; i < n; ++i) skew = skew * 1.0001f + 0.25f;
    }
    if (skew < 0.0f) discard_fragment(); // never true (skew >= position.x >= 0): keeps the dummy loop alive
    const OitRow f =
        OitRow{float(row.premul.r), float(row.premul.g), float(row.premul.b), float(row.transmittance), in.position.z};
    OitRows rows;
    rows.r0 = OitRow{float(ib.c0.r), float(ib.c0.g), float(ib.c0.b), float(ib.c0.a), ib.z0};
    rows.r1 = OitRow{float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a), ib.z1};
    rows.r2 = OitRow{float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a), ib.z2};
    rows.r3 = OitRow{float(ib.c3.r), float(ib.c3.g), float(ib.c3.b), float(ib.c3.a), ib.z3};
    rows = oitInsert(rows, f);
    OitOut out;
    out.ib.c0 = half4(half(oitHalfRange(rows.r0.r)), half(oitHalfRange(rows.r0.g)), half(oitHalfRange(rows.r0.b)), half(rows.r0.t));
    out.ib.c1 = half4(half(oitHalfRange(rows.r1.r)), half(oitHalfRange(rows.r1.g)), half(oitHalfRange(rows.r1.b)), half(rows.r1.t));
    out.ib.c2 = half4(half(oitHalfRange(rows.r2.r)), half(oitHalfRange(rows.r2.g)), half(oitHalfRange(rows.r2.b)), half(rows.r2.t));
    out.ib.c3 = half4(half(oitHalfRange(rows.r3.r)), half(oitHalfRange(rows.r3.g)), half(oitHalfRange(rows.r3.b)), half(rows.r3.t));
    out.ib.z0 = rows.r0.z;
    out.ib.z1 = rows.r1.z;
    out.ib.z2 = rows.r2.z;
    out.ib.z3 = rows.r3.z;
    return out;
}
