// F16 ticket 35a: the particle lighting of the "Particle lighting" pass (owner E5, decision 08: an isotropic scatterer lit at its
// centre, once per particle, in compute; renderer/particle_light_math.h is the model, renderer/particle_light_layout.h the slots).
//   particle_light     one thread per pool index; an alive particle of an EMITTER_FLAG_LIT emitter gets
//                      light = E_sun / (4 pi) + Lbar with V = 1 (declared without RT), Lbar = the six-axis DDGI mean at its centre
//                      (giIrradiance, currentAtlas = true, as fogGi) with PARTICLE_PARAM_GI, else the declared environment; an
//                      alive unlit particle gets the zero record; indices >= alive write nothing.
//   particle_light_rt  the same with V = one lite any-hit shadow ray from the centre (unbiased: a volume point has no normal, as
//                      fogRtVisibility) towards the sun, RT_MASK_SHADOW, RtPayloadLite (rt_alpha_lite linked); no ray when
//                      E_sun = 0 (V = 1).
// No local-light DI (declared exclusion, decision 08).  The only loop is the six axes (giIrradiance's eight probes inside); no
// barrier, no wait, no atomic.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "gi_common.h"
#pragma clang diagnostic pop
#include "renderer/particle_layout.h"
#include "renderer/particle_light_layout.h"
#include "renderer/particle_light_math.h"

static_assert(PL_PARAMS == 0 && PL_EMITTERS == 1 && PL_POOL == 2 && PL_STATE == 3 && PL_LIT == 4 && PL_PROBE_GRID == 5 &&
                  PL_PROBE_STATES == 6 && PL_SLOT_COUNT == 7 && PL_INSTANCES == 8 && PL_TLAS == 9 && PL_IFT == 10 &&
                  PL_TEX_IRRADIANCE == 0 && PL_TEX_MOMENTS == 1,
              "particle lighting slots (attribute slots are literals)");
static_assert(sizeof(GPUParticle) == 48 && sizeof(GPUEmitter) == 208 && sizeof(GPUParticleParams) == 256 && sizeof(GPUParticleLit) == 16,
              "layouts (PHOSPHOR_STATIC_ASSERT is empty in MSL)");

// Lbar: the declared environment without PARTICLE_PARAM_GI; with it the order-0 mean of the six axis irradiances at the centre (0 for a
// grid with fewer than two probes on an axis: giIrradiance's corner base needs two, fogGi's guard).
static float3 particleAmbient(float3 centre, constant GPUParticleParams& p, constant GPUProbeGridParams& grid,
                              const device GPUProbeState* states, texture2d<float> irradiance, texture2d<float> moments) {
    if ((p.flags & PARTICLE_PARAM_GI) == 0u) return float3(p.environment[0], p.environment[1], p.environment[2]);
    if (grid.countX < 2u || grid.countY < 2u || grid.countZ < 2u) return float3(0.0f);
    float3 e[6];
    for (uint axis = 0u; axis < 6u; ++axis) {
        float3 normal = float3(0.0f);
        normal[axis >> 1u] = (axis & 1u) != 0u ? -1.0f : 1.0f;
        e[axis] = giIrradiance(centre, normal, grid, states, irradiance, moments, true);
    }
    return float3(particleAxisMean(e[0].x, e[1].x, e[2].x, e[3].x, e[4].x, e[5].x),
                  particleAxisMean(e[0].y, e[1].y, e[2].y, e[3].y, e[4].y, e[5].y),
                  particleAxisMean(e[0].z, e[1].z, e[2].z, e[3].z, e[4].z, e[5].z));
}

static GPUParticleLit particleLitRecord(float3 sunIrradiance, float visibility, float3 ambient) {
    return GPUParticleLit{{particleLightChannel(sunIrradiance.x, visibility, ambient.x),
                           particleLightChannel(sunIrradiance.y, visibility, ambient.y),
                           particleLightChannel(sunIrradiance.z, visibility, ambient.z)},
                          visibility};
}

// The emitter of an alive particle (its slot clamped to the table: GPU safety) is lit.
static bool particleLitEmitter(const device GPUParticle& q, constant GPUParticleParams& p, const device GPUEmitter* emitters) {
    return (emitters[min(q.emitter & (PARTICLE_EMITTER_SLOTS - 1u), p.emitterCount - 1u)].flags & EMITTER_FLAG_LIT) != 0u;
}

kernel void particle_light(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                           const device GPUParticle* pool [[buffer(2)]], const device uint* state [[buffer(3)]],
                           device GPUParticleLit* lit [[buffer(4)]], constant GPUProbeGridParams& grid [[buffer(5)]],
                           const device GPUProbeState* states [[buffer(6)]], texture2d<float> irradiance [[texture(0)]],
                           texture2d<float> moments [[texture(1)]], uint tid [[thread_position_in_grid]]) {
    const uint alive = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    if (tid >= alive || p.emitterCount == 0u) return;
    const device GPUParticle& q = pool[tid];
    if (!particleLitEmitter(q, p, emitters)) {
        lit[tid] = GPUParticleLit{{0.0f, 0.0f, 0.0f}, 0.0f};
        return;
    }
    const float3 centre        = float3(q.position[0], q.position[1], q.position[2]);
    const float3 sunIrradiance = float3(p.sunIrradiance[0], p.sunIrradiance[1], p.sunIrradiance[2]);
    lit[tid] = particleLitRecord(sunIrradiance, 1.0f, particleAmbient(centre, p, grid, states, irradiance, moments));
}

kernel void particle_light_rt(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                              const device GPUParticle* pool [[buffer(2)]], const device uint* state [[buffer(3)]],
                              device GPUParticleLit* lit [[buffer(4)]], constant GPUProbeGridParams& grid [[buffer(5)]],
                              const device GPUProbeState* states [[buffer(6)]], constant uint& slotCount [[buffer(7)]],
                              const device GPUInstance* instances [[buffer(8)]], instance_acceleration_structure tlas [[buffer(9)]],
                              intersection_function_table<triangle_data, instancing> ift [[buffer(10)]],
                              texture2d<float> irradiance [[texture(0)]], texture2d<float> moments [[texture(1)]],
                              uint tid [[thread_position_in_grid]]) {
    const uint alive = min(state[PARTICLE_STATE_ALIVE], p.capacity);
    if (tid >= alive || p.emitterCount == 0u) return;
    const device GPUParticle& q = pool[tid];
    if (!particleLitEmitter(q, p, emitters)) {
        lit[tid] = GPUParticleLit{{0.0f, 0.0f, 0.0f}, 0.0f};
        return;
    }
    const float3 centre        = float3(q.position[0], q.position[1], q.position[2]);
    const float3 sunIrradiance = float3(p.sunIrradiance[0], p.sunIrradiance[1], p.sunIrradiance[2]);
    float visibility = 1.0f;
    if (any(sunIrradiance > 0.0f)) {
        GPURtRay ray{};
        ray.ox        = centre.x;
        ray.oy        = centre.y;
        ray.oz        = centre.z;
        ray.dx        = p.sunDirection[0];
        ray.dy        = p.sunDirection[1];
        ray.dz        = p.sunDirection[2];
        ray.tmin      = 0.0f;
        ray.tmax      = PARTICLE_SUN_TRACE_DISTANCE;
        ray.mask      = RT_MASK_SHADOW;
        ray.type      = RT_PROBE_SHADOW;
        ray.coneWidth = 0.0f;
        RtPayloadLite payload{};
        const GPURtHit hit = rtTrace(ray, tlas, ift, instances, slotCount, payload);
        visibility = hit.hit != 0u ? 0.0f : 1.0f;
    }
    lit[tid] = particleLitRecord(sunIrradiance, visibility, particleAmbient(centre, p, grid, states, irradiance, moments));
}
