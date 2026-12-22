// transparency_lit_rt_fs and its COLOR_0 twin, the lit fragments when RT is active and --shadows is not off (rt_alpha_lite
// statically linked; it rejects blended hits): the sun term takes one lite any-hit ray towards the sun centre, from the origin rule
// of the opaque kernel (shadowSunRt, shaders/shadows.metal).  No loop besides the lit body's.
// shadeSurface hands the transmitted weight of a Transparency-pass fragment to the row (material_shading.h).
#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "material_shading.h"
#include "rt_common.h"
#pragma clang diagnostic pop
#include "transparency_shading.h"

// One deterministic lite any-hit ray from the fragment towards the sun centre: 1 lit, 0 shadowed; 1 without a valid sun.
static float transparencySunVisibility(float3 worldPos, float3 dpdx, float3 dpdy, float3 shadingNormal, constant GPUShadowParams& shadow,
                                       instance_acceleration_structure tlas,
                                       intersection_function_table<triangle_data, instancing> ift,
                                       const device GPUInstance* instances) {
    if ((shadow.flags & SHADOW_FLAG_LIGHT_VALID) == 0u) return 1.0f;
    const float3 towardSun = normalize(float3(shadow.lightDirection[0], shadow.lightDirection[1], shadow.lightDirection[2]));
    float3 normal = cross(dpdx, dpdy);
    if (dot(normal, normal) < 1e-20f) normal = shadingNormal; // a degenerate derivative (the opaque receiver discards those)
    normal = normalize(normal);
    if (dot(normal, towardSun) < 0.0f) normal = -normal;
    const float3 origin = rtOffsetRay(worldPos, normal);
    GPURtRay ray{};
    ray.ox = origin.x; ray.oy = origin.y; ray.oz = origin.z; ray.tmin = 0.0f;
    ray.dx = towardSun.x; ray.dy = towardSun.y; ray.dz = towardSun.z; ray.tmax = shadow.maxTraceDistance;
    ray.mask = RT_MASK_SHADOW; ray.type = RT_PROBE_SHADOW; ray.coneWidth = 0.0f;
    RtPayloadLite payload{};
    const GPURtHit hit = rtTrace(ray, tlas, ift, instances, shadow.slotCount, payload);
    return hit.hit != 0u ? 0.0f : 1.0f;
}

#define TL_SUN_RT
#define TL_ENTRY transparency_lit_rt_fs
#include "transparency_lit_body.inc"

#define TL_SUN_RT
#define TL_VERTEX_COLOR
#define TL_ENTRY transparency_lit_rt_fs_vc
#include "transparency_lit_body.inc"
