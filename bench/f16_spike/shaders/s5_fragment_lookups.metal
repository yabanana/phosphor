// F16-S5: can a FRAGMENT function do the three lighting lookups of a forward transparent pass, and at what cost?
//   (a) one any-hit shadow ray (engine rtTrace + the alpha-test intersection function rt_alpha_lite, RtPayloadLite)
//   (b) giIrradiance (shaders/gi_common.h:51, UNCHANGED)
//   (c) the froxel fog prefix (shaders/fog.metal fogPrefix + the 4-column blend of fog_apply)
// The same body (s5Body) is instantiated as fragment functions (s5_frag_m<mask>_s<store>) and as the compute reference
// kernel s5_ref, so the only difference between the two results is the shader stage.
//
// The host compiles this file with S5_HAS_GI / S5_HAS_RAY set to 0 or 1 (prepended #defines) so that a lookup that cannot
// be compiled in a fragment translation unit is reported (exact error text) while the others keep working.
// Includes shared by both lookups come first and unconditionally (the host expands includes textually, once).
#include "rt_common.h"
#include "texture_transform_core.h"
#include "renderer/layer_blend.h"
#include "layer_resolve.h"
#include "atmosphere_common.h"
#if S5_HAS_GI
#include "gi_common.h"
#endif
#if S5_HAS_RAY
#include "rt_intersections.metal"
#endif

// Mask bits of a variant.
constant constexpr uint S5_FOG = 1u, S5_GI = 2u, S5_RAY = 4u;

struct S5Params {
    GPUFogParams fog;   // camera (inverseViewProjection, view, cameraPosition), grid and slice distances; slotCount = TLAS instances
    float sun[3];       // unit vector towards the sun
    float groundY;      // analytic horizontal plane
};

struct S5Pixel {
    float3 world;
    float3 normal;
    float viewDepth;
    bool valid;
};

// One pixel -> the point where its camera ray meets the plane y = groundY.  Shared by the fragment and the kernel.
inline S5Pixel s5Pixel(uint2 pixel, constant S5Params& sp) {
    S5Pixel o{};
    const float3 camera = atmoVec(sp.fog.cameraPosition);
    const float3 ray = atmoPixelRay(pixel, uint2(sp.fog.outputWidth, sp.fog.outputHeight), sp.fog.inverseViewProjection, camera);
    if (!(ray.y < -1e-3f)) return o; // sky: no surface, no lookup (invalid)
    const float t = (sp.groundY - camera.y) / ray.y;
    o.world = camera + ray * t;
    const float viewCos = max(1e-5f, -(atmoMatrix(sp.fog.view) * float4(ray, 0)).z);
    o.viewDepth = min(sp.fog.farDistance, t * viewCos);
    o.normal = normalize(float3(0.3f * sin(o.world.x * 1.7f), 1.0f, 0.3f * cos(o.world.z * 1.3f)));
    o.valid = true;
    return o;
}

// ---- (c) froxel fog.  fogSlice, fogIndex, fogRay: shaders/fog.metal lines 5-7; fogPrefix: lines 139-149 (verbatim). ----
static float fogSlice(float normalized,constant GPUFogParams& p){return p.nearDistance*pow(p.farDistance/p.nearDistance,saturate(normalized));}
static uint fogIndex(uint3 c,constant GPUFogParams& p){return (c.z*p.gridY+c.y)*p.gridX+c.x;}
static float3 fogRay(uint2 cell,constant GPUFogParams& p){return atmoPixelRay(cell,uint2(p.gridX,p.gridY),p.inverseViewProjection,atmoVec(p.cameraPosition));}
static GPUFogIntegrated fogPrefix(uint2 column,float viewDepth,constant GPUFogParams& p,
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
// The 4-column bilinear blend of fog_apply (shaders/fog.metal lines 156-163), at the fragment's own view depth.  Returns (L, T).
inline float4 s5FogLookup(uint2 pixel, float viewDepth, constant GPUFogParams& p,
                          const device GPUFogIntegrated* integrated, const device GPUFogCell* cells) {
    const float2 coordinate=(float2(pixel)+0.5f)/float2(p.outputWidth,p.outputHeight)*float2(p.gridX,p.gridY)-0.5f;
    const int2 base=int2(floor(coordinate));const float2 f=fract(coordinate);float3 L=0;float T=0;
    for(uint corner=0;corner<4;++corner){const uint2 bit(corner&1u,(corner>>1u)&1u);
        const uint2 column=uint2(clamp(base+int2(bit),int2(0),int2(p.gridX-1,p.gridY-1)));
        const float weight=(bit.x?f.x:1-f.x)*(bit.y?f.y:1-f.y);const GPUFogIntegrated value=fogPrefix(column,viewDepth,p,integrated,cells);
        L+=weight*float3(value.radiance[0],value.radiance[1],value.radiance[2]);T+=weight*value.transmittance;}
    return float4(L, T);
}

#if S5_HAS_RAY
// ---- (a) one any-hit shadow ray with the engine's trace function and the alpha intersection function table. ----
inline float4 s5ShadowLookup(S5Pixel px, constant S5Params& sp, instance_acceleration_structure as,
                             intersection_function_table<triangle_data, instancing> ift,
                             const device GPUInstance* instances) {
    const float3 o = rtOffsetRay(px.world, float3(0.0f, 1.0f, 0.0f));
    GPURtRay r{};
    r.ox = o.x; r.oy = o.y; r.oz = o.z; r.tmin = 0.0f;
    r.dx = sp.sun[0]; r.dy = sp.sun[1]; r.dz = sp.sun[2]; r.tmax = 1000.0f;
    r.mask = RT_MASK_SHADOW; r.type = RT_PROBE_SHADOW; r.coneWidth = 0.0f;
    RtPayloadLite payload{};
    const GPURtHit hit = rtTrace(r, as, ift, instances, sp.fog.slotCount, payload);
    return float4(hit.hit != 0u ? 0.0f : 1.0f, o);
}
#endif

struct S5VOut {
    float4 position [[position]];
};

vertex S5VOut s5_vs(uint vid [[vertex_id]]) {
    S5VOut o;
    const float2 p = float2(vid == 1u ? 3.0f : -1.0f, vid == 2u ? 3.0f : -1.0f);
    o.position = float4(p, 0.0f, 1.0f);
    return o;
}

#define S5_ARGS \
    constant S5Params& sp [[buffer(0)]], constant GPUProbeGridParams& gp [[buffer(1)]], \
    const device GPUProbeState* states [[buffer(2)]], const device GPUFogCell* cells [[buffer(3)]], \
    const device GPUFogIntegrated* integrated [[buffer(4)]], instance_acceleration_structure as [[buffer(5)]], \
    intersection_function_table<triangle_data, instancing> ift [[buffer(6)]], const device GPUInstance* instances [[buffer(7)]], \
    device float4* outFog [[buffer(8)]], device float4* outGi [[buffer(9)]], device float4* outRay [[buffer(10)]], \
    device float4* inWorld [[buffer(11)]], device float4* inNormal [[buffer(12)]], device float4* outPos [[buffer(13)]], \
    texture2d<float> irr [[texture(0)]], texture2d<float> mom [[texture(1)]]
#define S5_PASS sp, gp, states, cells, integrated, as, ift, instances, outFog, outGi, outRay, inWorld, inNormal, outPos, irr, mom

template <uint MASK, bool STORE>
inline float4 s5Body(uint2 pixel, S5_ARGS) {
    const uint index = pixel.y * sp.fog.outputWidth + pixel.x;
    S5Pixel px = s5Pixel(pixel, sp);
    if (STORE) {
        // Check variants: the stage's own analytic inputs are only recorded (outPos); the lookups read the inputs the compute
        // prepass s5_inputs wrote, so fragment and compute evaluate the lookups at bit-identical inputs.
        outPos[index] = px.valid ? float4(px.world, px.viewDepth) : float4(0.0f);
        const float4 w = inWorld[index], n = inNormal[index];
        px.world = w.xyz; px.viewDepth = w.w; px.normal = n.xyz; px.valid = n.w > 0.5f;
    }
    // The pixel-input cost (ray reconstruction) lives in every variant, base included.
    float3 color = px.valid ? px.world * 1e-3f + px.viewDepth * 1e-3f : float3(0.0f);
    float4 rf = float4(0.0f), rg = float4(0.0f), rr = float4(0.0f);
    if (px.valid) {
        if (MASK & S5_FOG) {
            rf = s5FogLookup(pixel, px.viewDepth, sp.fog, integrated, cells);
            color += rf.rgb + rf.w * 0.5f;
        }
#if S5_HAS_GI
        if (MASK & S5_GI) {
            rg = float4(giIrradiance(px.world, px.normal, gp, states, irr, mom), 0.0f);
            color += rg.rgb;
        }
#endif
#if S5_HAS_RAY
        if (MASK & S5_RAY) {
            rr = s5ShadowLookup(px, sp, as, ift, instances);
            color += rr.x;
        }
#endif
    }
    if (STORE) {
        outFog[index] = rf;
        outGi[index] = rg;
        outRay[index] = rr;
    }
    // Timing variants: a never-taken buffer write (the host leaves corruption = 0).  Without any side effect the GPU's hidden-surface
    // removal drops every layer but the last one of the full-screen draws (measured: L=4 cost the same as L=1), which would make
    // "ms per layer" meaningless.  Every variant, base included, carries it.
    if (!STORE && sp.fog.corruption == 0xF16u) outFog[0] = float4(color, 1.0f);
    return float4(color, 1.0f);
}

#define S5_FRAG(NAME, MASK, STORE) \
    fragment float4 NAME(S5VOut in [[stage_in]], S5_ARGS) { return s5Body<MASK, STORE>(uint2(in.position.xy), S5_PASS); }

S5_FRAG(s5_frag_m0_s0, 0u, false)
S5_FRAG(s5_frag_m1_s0, 1u, false)
S5_FRAG(s5_frag_m2_s0, 2u, false)
S5_FRAG(s5_frag_m4_s0, 4u, false)
S5_FRAG(s5_frag_m7_s0, 7u, false)
S5_FRAG(s5_frag_m1_s1, 1u, true)
S5_FRAG(s5_frag_m2_s1, 2u, true)
S5_FRAG(s5_frag_m4_s1, 4u, true)
S5_FRAG(s5_frag_m7_s1, 7u, true)

// The compute reference: every enabled lookup of the same body at the same pixel.
kernel void s5_ref(uint2 tid [[thread_position_in_grid]], S5_ARGS) {
    if (tid.x >= sp.fog.outputWidth || tid.y >= sp.fog.outputHeight) return;
    (void)s5Body<7u, true>(tid, S5_PASS);
}

// Compute prepass of the check runs: the analytic pixel inputs, computed once in a compute kernel.
kernel void s5_inputs(uint2 tid [[thread_position_in_grid]], S5_ARGS) {
    if (tid.x >= sp.fog.outputWidth || tid.y >= sp.fog.outputHeight) return;
    const S5Pixel px = s5Pixel(tid, sp);
    const uint index = tid.y * sp.fog.outputWidth + tid.x;
    inWorld[index] = px.valid ? float4(px.world, px.viewDepth) : float4(0.0f);
    inNormal[index] = float4(px.normal, px.valid ? 1.0f : 0.0f);
}
