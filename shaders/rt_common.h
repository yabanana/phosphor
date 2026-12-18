#pragma once
#include <metal_stdlib>
#include <metal_raytracing>
#include "renderer/gpu_types.h"
#include "renderer/rt_geometry.h"
#include "renderer/transmission_math.h"

using namespace metal;
using namespace raytracing;
using namespace phosphor;

// F9 public shader ABI (no private pointer block):
// rt_trace_rays: AS0, rays1, hits2, GPURtProbeParams3, IFT4, instances5,
//               meshes6, vertices7, RT indices8, counters9.
// IFT function 0 rt_alpha_generic: materials0, texture handles1, vertices2,
//               RT indices3, instances4, GPURtMesh5, GPURtParams6.
// Texture handles match SceneRenderer's bindless array of 64-bit resource IDs.
// Host validates mesh/index/vertex ranges and material texture indices on upload.
struct RtTextureHandle { texture2d<float> tex; };
static_assert(sizeof(RtTextureHandle) == 8, "RT texture handle ABI");
static_assert(sizeof(GPURtInstanceDesc) == 72, "RT packed instance descriptor ABI");
static_assert(sizeof(GPURtRay) == 48 && sizeof(GPURtHit) == 32, "RT ray/hit ABI");

// Payload is local to traversal, not a host ABI. Counters are accumulated per
// ray, then reduced by SIMD-group; alpha tests do not atomically contend.
// F15.1 (ticket 14): RT_PROBE_SHADOW_TRANSMITTED rays also carry the log-space RGB transmittance accumulated by the intersection function
// (zero = transmittance 1), the bounded list of the (slot, primitive) pairs already accounted (the duplicate filter, see rt_intersections.metal)
//.  Plain `RtPayload payload{}` stays valid for every other ray type.
constant constexpr uint kRtTransmitList = 8u;
struct RtPayload {
    float coneWidth;
    uint type;
    uint alphaTests;
    uint opaqueAlphaTests;
    float lnTransmittance[3];
    float openSigma[3];                 // net open sigma_t of the media entered and not left (ticket 14 closure: a segment that ends inside a volume)
    uint listCount;
    uint2 listed[kRtTransmitList];      // (slot, primitive)
    float direction[3];                 // the world ray direction (set by rtTrace for the intersection function)
};
// F15 ticket 24 / closure: the Apple GPU compiler (MetalToolchain 27.2.47) fails with an internal compiler error on reflection_rt_lobe with
// rt_alpha_generic linked (constant 22 = 1) at 132 and 136 bytes (the trigger is not a simple alignment rule); 144 and 128 bytes compile.  The payload
// SIZE is a per-ray cost of every pipeline that links it (chess back-light, docs/opt-log.md 2026-11-16: 144 -> 128 bytes = -3.7 ms in
// `Local clustered RT shading`), so the layout is the 128-byte one (the three spike counters and the pad word removed).  Validated: metal-tt archive
// translation in the build AND the runtime JIT of reflection_rt_lobe (--no-pipeline-archive, specular-grid-sun, PIPELINES failures 0).  A change here
// must be re-validated the same way, then this pin updated.
static_assert(sizeof(RtPayload) == 128, "RtPayload layout changed: re-validate metal-tt + runtime JIT of reflection_rt_lobe (Apple GPU compiler ICE), then update this pin");

// F15 ticket 24: the payload of a kernel that never needs the transmittance of a ray (no transmittance, no dedup list, no direction): the
// pre-ticket-14 16 bytes.  The payload size alone slows every traversal of the pipeline (RTAO +0.43 ms on Sponza D2, docs/opt-log.md), so a
// kernel that traces such rays with RtPayloadLite links `rt_alpha_lite` (the same alpha test) instead of `rt_alpha_generic`; the payload type
// is part of the intersection function's signature, so ALL traces of one pipeline use the same one.  A RT_PROBE_SHADOW_TRANSMITTED ray traced
// with it is a plain any-hit shadow ray (transmittance 1: exact for a scene without transmissive materials).
struct RtPayloadLite {
    float coneWidth;
    uint type;
    uint alphaTests;
    uint opaqueAlphaTests;
};
static_assert(sizeof(RtPayloadLite) == 16, "RtPayloadLite layout");
inline void rtSetPayloadDirection(thread RtPayload& payload, float3 d) { payload.direction[0] = d.x; payload.direction[1] = d.y; payload.direction[2] = d.z; }
inline void rtSetPayloadDirection(thread RtPayloadLite&, float3) {}
inline float3 rtShadowTransmittance(thread const RtPayloadLite&, float = 0.0f) { return float3(1.0f); }

inline float3 rtPosition(const device GPUVertex& v) { return float3(v.px, v.py, v.pz); }
inline float3 rtWorldPoint(const device GPUInstance& i, float3 p) {
    const device float* m = i.modelMatrix;
    return float3(m[0], m[1], m[2]) * p.x + float3(m[4], m[5], m[6]) * p.y +
           float3(m[8], m[9], m[10]) * p.z + float3(m[12], m[13], m[14]);
}

// Waechter & Binder, Ray Tracing Gems ch. 6. Apply to the reconstructed WORLD
// point and geometric WORLD normal, after choosing the outgoing hemisphere.
inline float3 rtOffsetRay(float3 p, float3 n) {
    const float origin = 1.0f / 32.0f, floatScale = 1.0f / 65536.0f;
    const int3 offset = int3(256.0f * n);
    const int3 bits = as_type<int3>(p);
    const float3 pi = as_type<float3>(bits + select(offset, -offset, p < 0.0f));
    return select(pi, p + floatScale * n, abs(p) < origin);
}

inline GPURtHit rtMiss(float distance = -1.0f) {
    GPURtHit h{};
    h.t = distance;
    h.slot = ~0u;
    h.primitive = ~0u;
    return h;
}

// Preserve F9 WORLD winding; convert only where a consumer needs material side.
inline bool rtMaterialFrontFacing(GPURtHit hit,const device GPUInstance* instances,uint slotCount) {
    return hit.hit!=0u && hit.slot<slotCount &&
        phosphor::rtMaterialFrontFacing(hit.frontFacing,instances[hit.slot].flags);
}

inline float rtConeLod(float width, float distance, float3 a, float3 b, float3 c,
                       float2 uv0, float2 uv1, float2 uv2, uint2 textureSize) {
    const float worldArea2 = length(cross(b - a, c - a));
    const float2 du = uv1 - uv0, dv = uv2 - uv0;
    const float uvArea2 = abs(du.x * dv.y - du.y * dv.x);
    if (!(width > 0.0f && worldArea2 > 0.0f && uvArea2 > 0.0f)) return 0.0f;
    const float texelWorld = sqrt(worldArea2 / (uvArea2 * float(textureSize.x) * float(textureSize.y)));
    return max(0.0f, log2(max(distance * width, 1e-12f) / max(texelWorld, 1e-20f)));
}

// Match the raster alpha arithmetic, including its half precision texel.
// LOD is explicit: no spatial derivatives exist in intersection functions.
constexpr sampler kRtAlphaSampler(filter::linear, mip_filter::linear, address::repeat);



// All triangles use the generic alpha function at IFT slot 0. Hardware opacity
// on an instance bypasses it entirely. Explicit instance Opaque/NonOpaque
// overrides allow a mesh to be shared by opaque and MASK materials dynamically.
template<typename Payload>
inline GPURtHit rtTrace(const GPURtRay r, instance_acceleration_structure as,
                        intersection_function_table<triangle_data, instancing> ift,
                        const device GPUInstance* instances, uint slotCount,
                        thread Payload& payload) {
    if (!(r.tmax >= r.tmin && r.tmin >= 0.0f) || r.mask == 0u) return rtMiss(-2.0f);
    const float3 origin(r.ox, r.oy, r.oz), direction(r.dx, r.dy, r.dz);
    if (!all(isfinite(origin)) || !all(isfinite(direction)) || dot(direction, direction) <= 0.0f)
        return rtMiss(-2.0f);
    intersector<triangle_data, instancing> traversal;
    traversal.assume_geometry_type(geometry_type::triangle);
    if (r.type == RT_PROBE_PRIMARY) traversal.set_triangle_cull_mode(triangle_cull_mode::back);
    if (r.type == RT_PROBE_SHADOW || r.type == RT_PROBE_SHADOW_TRANSMITTED) traversal.accept_any_intersection(true);
    payload.coneWidth = r.coneWidth;
    payload.type = r.type;
    rtSetPayloadDirection(payload, direction);
    const auto result = traversal.intersect(ray(origin, direction, r.tmin, r.tmax), as, r.mask, ift, payload);
    if (result.type != intersection_type::triangle || result.user_instance_id >= slotCount) return rtMiss();
    GPURtHit hit{};
    hit.t = result.distance;
    hit.u = result.triangle_barycentric_coord.x;
    hit.v = result.triangle_barycentric_coord.y;
    hit.slot = result.user_instance_id;
    hit.primitive = result.primitive_id;
    hit.generation = instances[hit.slot].generation;
    // The raster reverses its cull mode for mirrored objects. Hardware RT
    // culls in object space (no descriptor CCW override), then we report the
    // world-geometric facing as S2 did. This does not change ray culling.
    hit.frontFacing = (result.triangle_front_facing !=
                       ((instances[hit.slot].flags & INSTANCE_FLAG_MIRRORED) != 0u)) ? 1u : 0u;
    hit.hit = 1u;
    return hit;
}

// F15.1 (ticket 14): the RGB transmittance accumulated along a RT_PROBE_SHADOW_TRANSMITTED ray (1 for a ray that crossed no transmissive
// surface; the caller multiplies it only when the ray ended without an opaque hit).
// `endDistance` = the length of the segment (a local endpoint): a medium entered and not left before it is attenuated over the rest of the
// segment (transmissionShadowOpenLn).  0 for the sun, whose ray never ends inside a medium (no open correction, the pre-closure behaviour).
inline float3 rtShadowTransmittance(thread const RtPayload& payload, float endDistance = 0.0f) {
    const float3 open(transmissionShadowOpenLn(payload.openSigma[0], endDistance), transmissionShadowOpenLn(payload.openSigma[1], endDistance),
                      transmissionShadowOpenLn(payload.openSigma[2], endDistance));
    const float3 ln = min(float3(payload.lnTransmittance[0], payload.lnTransmittance[1], payload.lnTransmittance[2]) + open, 0.0f);
    return exp(ln);
}

// Refine a returned surface hit in ray-relative world coordinates. Hardware
// still owns traversal/face/alpha selection; visibility-only rays keep its fast path.
inline GPURtHit rtRefineSurfaceHit(const GPURtRay r,GPURtHit hit,
    const device GPUInstance* instances,uint slotCount,
    const device GPURtMesh* meshes,const device GPUVertex* vertices,const device uint* indices,uint meshCount) {
    if(!hit.hit||hit.slot>=slotCount||r.type==RT_PROBE_SHADOW||r.type==RT_PROBE_SHADOW_TRANSMITTED)return hit;
    const device GPUInstance& instance=instances[hit.slot];
    if(instance.meshIndex>=meshCount||instance.generation!=hit.generation)return hit;
    const GPURtMesh mesh=meshes[instance.meshIndex];
    if(hit.primitive>=mesh.indexCount/3u)return hit;
    const uint first=mesh.indexOffset+3u*hit.primitive;
    const float3 a=rtPosition(vertices[mesh.vertexOffset+indices[first]]);
    const float3 b=rtPosition(vertices[mesh.vertexOffset+indices[first+1]]);
    const float3 c=rtPosition(vertices[mesh.vertexOffset+indices[first+2]]);
    const device float* m=instance.modelMatrix;
    const float3 x(m[0],m[1],m[2]),y(m[4],m[5],m[6]),z(m[8],m[9],m[10]);
    const float3 translation=float3(m[12],m[13],m[14])-float3(r.ox,r.oy,r.oz);
    const float3 relative=fma(x,a.x,fma(y,a.y,fma(z,a.z,translation)));
    const float3 ab=b-a,ac=c-a;
    const float3 e1=fma(x,ab.x,fma(y,ab.y,z*ab.z)),e2=fma(x,ac.x,fma(y,ac.y,z*ac.z));
    const float3 direction(r.dx,r.dy,r.dz),normal=cross(e1,e2);
    const float determinant=dot(normal,direction);
    if(!isfinite(determinant)||abs(determinant)<=1e-20f)return hit;
    const float t=dot(normal,relative)/determinant;
    const float3 point=fma(direction,t,-relative);
    const float3 magnitude=abs(normal);
    const uint drop=magnitude.x>magnitude.y?(magnitude.x>magnitude.z?0u:2u):(magnitude.y>magnitude.z?1u:2u);
    uint a0=(drop+1u)%3u,a1=(drop+2u)%3u;
    const bool swapEdges=max(abs(e2[a0]),abs(e2[a1]))>max(abs(e1[a0]),abs(e1[a1]));
    const float3 firstEdge=swapEdges?e2:e1,secondEdge=swapEdges?e1:e2;
    if(abs(firstEdge[a1])>abs(firstEdge[a0])){const uint tmp=a0;a0=a1;a1=tmp;}
    if(firstEdge[a0]==0)return hit;
    const float ratio=firstEdge[a1]/firstEdge[a0];
    const float divisor=fma(-ratio,secondEdge[a0],secondEdge[a1]);
    if(divisor==0)return hit;
    const float second=fma(-ratio,point[a0],point[a1])/divisor;
    const float firstWeight=fma(-secondEdge[a0],second,point[a0])/firstEdge[a0];
    const float u=swapEdges?second:firstWeight,v=swapEdges?firstWeight:second;
    if(isfinite(t)&&isfinite(u)&&isfinite(v)&&t>=r.tmin&&t<=r.tmax&&u>=0&&v>=0&&u+v<=1) {
        hit.t=t;hit.u=u;hit.v=v;
    }
    return hit;
}

template<typename Payload>
inline GPURtHit rtTraceSurface(const GPURtRay r, instance_acceleration_structure as,
    intersection_function_table<triangle_data,instancing> ift,
    const device GPUInstance* instances,uint slotCount,thread Payload& payload,
    const device GPURtMesh* meshes,const device GPUVertex* vertices,const device uint* indices,uint meshCount) {
    return rtRefineSurfaceHit(r,rtTrace(r,as,ift,instances,slotCount,payload),
                             instances,slotCount,meshes,vertices,indices,meshCount);
}

// Geometry fetch shared by secondary ray generation and the debug view. Proxy
// primitive IDs refer to the RT index stream, never the raster index stream.
inline bool rtSurface(GPURtHit hit, const device GPUInstance* instances, const device GPURtMesh* meshes,
                       const device GPUVertex* vertices, const device uint* indices,
                       uint slotCount, uint meshCount, thread float3& point, thread float3& normal) {
    if (hit.hit == 0u || hit.slot >= slotCount) return false;
    const device GPUInstance& instance = instances[hit.slot];
    if (instance.meshIndex >= meshCount || instance.generation != hit.generation) return false;
    const device GPURtMesh& mesh = meshes[instance.meshIndex];
    if (hit.primitive >= mesh.indexCount / 3u) return false;
    const uint base = mesh.indexOffset + 3u * hit.primitive;
    const float3 a = rtWorldPoint(instance, rtPosition(vertices[mesh.vertexOffset + indices[base]]));
    const float3 b = rtWorldPoint(instance, rtPosition(vertices[mesh.vertexOffset + indices[base + 1u]]));
    const float3 c = rtWorldPoint(instance, rtPosition(vertices[mesh.vertexOffset + indices[base + 2u]]));
    point = a * (1.0f - hit.u - hit.v) + b * hit.u + c * hit.v;
    const float3 n = cross(b - a, c - a);
    if (dot(n, n) <= 1e-30f) return false;
    normal = normalize(n);
    return all(isfinite(point)) && all(isfinite(normal));
}
