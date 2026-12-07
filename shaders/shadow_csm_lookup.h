#pragma once
// F16 ticket 15b: the hard CSM cascade lookup of a transparent fragment (decision 06: one depth comparison, no PCSS filter, no cascade
// blend, no transmittance map) with the OPAQUE receiver's rules (directive S6), copied as code from shaders/shadows.metal, whose
// helpers are file-static there (tests/test_transparency_lit_csm.cpp compares every copied statement with the live kernel text):
//   csmSurfaceVisibility  shadow_csm_pcss's search: the first cascade c with splitNear <= viewDepth <= splitFar; outside every cascade,
//                         or without a valid sun (SHADOW_FLAG_LIGHT_VALID), 1;
//   csmCascadeVisibility  shadowPcss's receiver: the geometric normal turned towards the sun, the normalBiasWorld offset, the projection
//                         and its clip test, the slope-scaled bias; then ONE nearest tap compared with shadowDepthVisible
//                         (renderer/shadow_math.h): 1 or 0;
//   csmLookupTap          shadowMapRead (nearest, clamp to edge);   csmLookupMatrix  shadowMatrix.
// F16.46 (closure attempt 7, WP CSM, D11): the opaque kernel's centre tap now carries the receiver to the centre of the texel it reads along its own
// plane (shadowPlaneTap, a one-sided carry) and this lookup does NOT: it keeps the F15 receiver statements up to the bias and one nearest tap with the
// F15 rule (the text-identity test pins that).  The carry removes the self-shadowing of a receiver that is also a caster (a tilted floor reading its own
// depth); a blended receiver is never in the depth maps (coverage lives in the transmittance map, decision 10), so this tap cannot meet its own depth.
// Bounded residual: a non-casting blended receiver on a tilted opaque caster reads a shadow edge up to one texel of plane change (texel * slope, in
// depth) darker than the opaque neighbour does; lit-shadow@csm (LIT-2, blended pane against opaque pane) stays within its gates.
// MSL only; include after material_shading.h (its `using namespace metal; using namespace phosphor;`).  Included by
// shaders/transparency_lit_csm.metal only: shaders/shadows.metal and shaders/fog.metal do not change (the fog keeps its point rule).
#include "renderer/shadow_math.h"

inline float4x4 csmLookupMatrix(constant float* m) {
    return float4x4(float4(m[0],m[1],m[2],m[3]),float4(m[4],m[5],m[6],m[7]),
                    float4(m[8],m[9],m[10],m[11]),float4(m[12],m[13],m[14],m[15]));
}

inline float csmLookupTap(depth2d<float,access::sample> map0,depth2d<float,access::sample> map1,
                          depth2d<float,access::sample> map2,depth2d<float,access::sample> map3,
                          float2 uv,uint cascade) {
    constexpr sampler smp(coord::normalized,filter::nearest,address::clamp_to_edge);
    switch(cascade) {
        case 0: return map0.sample(smp,uv);
        case 1: return map1.sample(smp,uv);
        case 2: return map2.sample(smp,uv);
        default: return map3.sample(smp,uv);
    }
}

inline float csmCascadeVisibility(float3 point,float3 normal,uint cascade,constant GPUShadowParams& p,
                                  depth2d<float,access::sample> map0,depth2d<float,access::sample> map1,
                                  depth2d<float,access::sample> map2,depth2d<float,access::sample> map3) {
    const GPUShadowCascade c=p.cascades[cascade];
    const float3 light=normalize(float3(p.lightDirection[0],p.lightDirection[1],p.lightDirection[2]));
    if(dot(normal,light)<0) normal=-normal;
    const float3 receiver=point+normal*c.normalBiasWorld;
    const float4 clip=csmLookupMatrix(p.cascades[cascade].viewProjection)*float4(receiver,1);
    const float2 uv=clip.xy*float2(0.5f,-0.5f)+0.5f;
    if(any(uv<0)||any(uv>1)||clip.z<0||clip.z>1) return 1;
    const float slope=sqrt(max(0.0f,1-dot(normal,light)*dot(normal,light)))/max(abs(dot(normal,light)),0.2f);
    const float bias=(c.biasWorld+c.texelWorld*slope*0.25f)/max(c.depthRange,1e-6f);
    return shadowDepthVisible(clip.z,csmLookupTap(map0,map1,map2,map3,uv,cascade),bias)?1.0f:0.0f;
}

inline float csmSurfaceVisibility(float3 worldPos, float3 geometricNormal, float viewDepth, constant GPUShadowParams& shadow,
                                  depth2d<float> m0, depth2d<float> m1, depth2d<float> m2, depth2d<float> m3) {
    if ((shadow.flags & SHADOW_FLAG_LIGHT_VALID) == 0u) return 1.0f;
    for(uint c=0;c<4;++c) if(viewDepth>=shadow.cascades[c].splitNear && viewDepth<=shadow.cascades[c].splitFar)
        return csmCascadeVisibility(worldPos,geometricNormal,c,shadow,m0,m1,m2,m3);
    return 1.0f;
}
