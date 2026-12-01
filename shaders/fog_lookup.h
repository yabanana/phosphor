#pragma once
// F16 ticket 17: the froxel fog lookup, shared by the fog kernels (shaders/fog.metal), the lit transparent fragments (through
// shaders/transparency_shading.h), the Transparency composite's fog-opaque-depth control (shaders/transparency.metal) and ticket 35b's
// particle stage.  MSL only.
//   fogSlice, fogIndex, fogRay, fogPrefix  shaders/fog.metal's helpers, moved verbatim (fog.metal includes this header: its AIR is
//                                          unchanged, brief 17's probe and gate 17-BASE-AIR).
//   fogLookup                              fog_apply's four-column blend: (L, T) = the in-scattered radiance and the transmittance
//                                          from the camera to `viewDepth` at `pixel` of the render size (GPUFogParams::outputWidth /
//                                          outputHeight), bilinear over the four nearest froxel columns of the integrated prefix.
//                                          fog_apply keeps its own copy of these statements (declared duplication, pinned equal by
//                                          tests/test_transparency_fog.cpp: moving the call changes fog_apply's AIR).
//   fogOpaqueViewDepth                     fog_apply's view depth of the opaque surface at `pixel` (its copy, pinned equal too).
//   fogOpaqueRow                           FOG-1's negative control (--debug-transparency-corrupt fog-opaque-depth): the accumulated
//                                          transparent colour fogged at the OPAQUE depth, C' = C T(0, d_o) + (1 - T_total) I(0, d_o).
// Bounded loops only (fogLookup's four corners); no barrier, no wait.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "atmosphere_common.h"
#pragma clang diagnostic pop

static __attribute__((unused)) float fogSlice(float normalized,constant GPUFogParams& p){return p.nearDistance*pow(p.farDistance/p.nearDistance,saturate(normalized));}
static __attribute__((unused)) uint fogIndex(uint3 c,constant GPUFogParams& p){return (c.z*p.gridY+c.y)*p.gridX+c.x;}
static __attribute__((unused)) float3 fogRay(uint2 cell,constant GPUFogParams& p){return atmoPixelRay(cell,uint2(p.gridX,p.gridY),p.inverseViewProjection,atmoVec(p.cameraPosition));}
static __attribute__((unused)) GPUFogIntegrated fogPrefix(uint2 column,float viewDepth,constant GPUFogParams& p,
    const device GPUFogIntegrated* integrated,const device GPUFogCell* cells) {
    float3 L=0;float T=1;
    const float3 ray=fogRay(column,p);const float viewCos=max(1e-5f,-(atmoMatrix(p.view)*float4(ray,0)).z);
    if(viewDepth>p.nearDistance){const uint z=min(uint(log(viewDepth/p.nearDistance)/log(p.farDistance/p.nearDistance)*p.gridZ),p.gridZ-1u);
        if(z>0){const GPUFogIntegrated previous=integrated[fogIndex(uint3(column,z-1),p)];L=float3(previous.radiance[0],previous.radiance[1],previous.radiance[2]);T=previous.transmittance;}
        const GPUFogCell cell=cells[fogIndex(uint3(column,z),p)];const float ds=max(0.0f,(viewDepth-fogSlice(float(z)/p.gridZ,p))/viewCos);
        const float segment=exp(-cell.extinction*ds),factor=volumeIntegralFactor(cell.extinction,ds);
        L+=T*float3(cell.source[0],cell.source[1],cell.source[2])*factor;T*=segment;}
    GPUFogIntegrated out{};out.radiance[0]=L.x;out.radiance[1]=L.y;out.radiance[2]=L.z;out.transmittance=T;return out;
}
static __attribute__((unused)) float4 fogLookup(uint2 pixel,float viewDepth,constant GPUFogParams& p,const device GPUFogIntegrated* integrated,
    const device GPUFogCell* cells) {
    const float2 coordinate=(float2(pixel)+0.5f)/float2(p.outputWidth,p.outputHeight)*float2(p.gridX,p.gridY)-0.5f;
    const int2 base=int2(floor(coordinate));const float2 f=fract(coordinate);float3 L=0;float T=0;
    for(uint corner=0;corner<4;++corner){const uint2 bit(corner&1u,(corner>>1u)&1u);
        const uint2 column=uint2(clamp(base+int2(bit),int2(0),int2(p.gridX-1,p.gridY-1)));
        const float weight=(bit.x?f.x:1-f.x)*(bit.y?f.y:1-f.y);const GPUFogIntegrated value=fogPrefix(column,viewDepth,p,integrated,cells);
        L+=weight*float3(value.radiance[0],value.radiance[1],value.radiance[2]);T+=weight*value.transmittance;}
    return float4(L,T);
}
static __attribute__((unused)) float fogOpaqueViewDepth(uint2 pixel,texture2d<float,access::read> depth,constant GPUFogParams& p) {
    const float3 camera=atmoVec(p.cameraPosition);
    const float3 ray=atmoPixelRay(pixel,uint2(p.outputWidth,p.outputHeight),p.inverseViewProjection,camera);
    const float viewCos=max(1e-5f,-(atmoMatrix(p.view)*float4(ray,0)).z);
    const float rayDistance=atmoOpaqueDistance(pixel,uint2(p.outputWidth,p.outputHeight),depth,p.inverseViewProjection,camera,p.farDistance/viewCos);
    const float viewDepth=min(p.farDistance,rayDistance*viewCos);
    return viewDepth;
}
static __attribute__((unused)) half4 fogOpaqueRow(half4 accumulated,uint2 pixel,texture2d<float,access::read> depth,constant GPUFogParams& p,
    const device GPUFogIntegrated* integrated,const device GPUFogCell* cells) {
    if(pixel.x>=p.outputWidth||pixel.y>=p.outputHeight)return accumulated; // outside the render size: no row was written there
    const float4 fog=fogLookup(pixel,fogOpaqueViewDepth(pixel,depth,p),p,integrated,cells);
    const float3 colour=float3(accumulated.rgb)*fog.w+(1.0f-float(accumulated.a))*fog.xyz;
    return half4(half3(colour),accumulated.a);
}
