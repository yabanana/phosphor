// F14-K2 (s8_engine_di.cpp): the engine's brute-force DI shading kernel and
// its RT library, compiled from the engine sources with the engine flags, and
// the smallest reduction that reproduced the defect.
#include "../../../shaders/rt_scene.metal"
#include "../../../shaders/rt_intersections.metal"
#include "../../../shaders/light_cluster.metal"

static bool simpleVisible(GPUDISurface surface, DISample sample, instance_acceleration_structure tlas,
                          intersection_function_table<triangle_data, instancing> ift, const device GPUInstance* instances, uint slotCount) {
    const float3 origin = diVec(surface.position) + float3(0, 1e-3f, 0);
    const float3 to = sample.position - origin;
    const float distance = length(to);
    GPURtRay ray{};
    ray.ox = origin.x; ray.oy = origin.y; ray.oz = origin.z;
    const float3 d = to / distance;
    ray.dx = d.x; ray.dy = d.y; ray.dz = d.z;
    ray.tmin = 0; ray.tmax = distance * 0.999f;
    ray.mask = RT_MASK_SHADOW; ray.type = RT_PROBE_SHADOW; ray.coneWidth = 0;
    RtPayload payload{};
    const GPURtHit hit = rtTrace(ray, tlas, ift, instances, slotCount, payload);
    return hit.hit == 0u && hit.t != -2.0f;
}

// Constant sample and response, one shadow ray per light, and the engine's error
// atomics, which no thread executes because every value is finite: that dead
// code alone made every repeat diverge under shader validation.
kernel void f14_k2_reduction(constant GPUDIParams& p [[buffer(0)]],
                             const device GPUDISurface* surfaces [[buffer(1)]],
                             const device GPUSampledLight* lights [[buffer(2)]],
                             const device GPUInstance* instances [[buffer(7)]],
                             instance_acceleration_structure tlas [[buffer(8)]],
                             intersection_function_table<triangle_data, instancing> ift [[buffer(9)]],
                             device float4* outBuffer [[buffer(10)]],
                             device atomic_uint* signalErrors [[buffer(15)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= p.width * p.height) return;
    const GPUDISurface surface = surfaces[tid];
    float3 value(0);
    if (surface.valid) {
        for (uint i = 0; i < p.lightCount; ++i) {
            if (lights[i].type == LIGHT_DIRECTIONAL) continue;
            if (!diLightFinite(lights[i])) atomic_fetch_add_explicit(signalErrors + 3, 1u, memory_order_relaxed);
            const DISample sample = diSampleLight(lights[i], float2(0.37f, 0.61f), diVec(surface.position));
            const float3 contribution = sample.valid ? float3(1.0f, 0.5f, 0.25f) : float3(0);
            diRecordNonfinite(contribution, signalErrors, 0u);
            if (sample.valid && sample.pdfArea > 0 && simpleVisible(surface, sample, tlas, ift, instances, p.slotCount)) {
                value += contribution;
                diRecordNonfinite(value, signalErrors, 2u);
            }
        }
    }
    outBuffer[tid] = float4(value, 1);
}
