// F16 ticket 33a: the particle appearance contract (renderer/particle_appearance.h) compiled as MSL in one translation
// unit with the headers ticket 33b's particle shader includes with it.  Syntax check only (ctest
// f16_33a_msl_particle_appearance, -Wall -Werror); this file is never part of the metallib.
#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/particle_math.h"
#include "renderer/particle_order_math.h"
#include "renderer/oit_layout.h"
#include "renderer/oit_composite_math.h"
#include "renderer/oit_rows.h"
#include "renderer/particle_appearance.h"

using namespace metal;
using namespace phosphor;

kernel void particle_appearance_probe(const device GPUParticle* pool [[buffer(0)]],
                                      const device GPUEmitter* emitters [[buffer(1)]],
                                      constant GPUParticleParams& p [[buffer(2)]], device float* out [[buffer(3)]],
                                      uint tid [[thread_position_in_grid]]) {
    const device GPUParticle& q = pool[tid];
    const device GPUEmitter&  e = emitters[particleEmitterSlot(q.emitter)];
    const float        f      = particleLifeFraction(q.age, q.lifetime);
    const float        radius = particleRadius(q.size, e.sizeStart, e.sizeEnd, f);
    const ParticleTint tint   = particleTint(e, f);
    const bool drawn = particleDrawn(p.viewRow[0], p.viewRow[1], p.viewRow[2], p.viewRow[3], q.position[0], q.position[1],
                                     q.position[2], p.nearPlane);
    float sum = 0.0f;
    for (uint c = 0u; c < PARTICLE_QUAD_CORNERS; ++c) {
        const float su = particleCornerU(c);
        const float sv = particleCornerV(c);
        sum += particleCornerAxis(q.position[0], radius, 1.0f, 0.0f, su, sv);
        sum += particleCoverage(0.5f * su, 0.5f * sv) + (particleCovered(su, sv) ? 1.0f : 0.0f);
    }
    const ParticleRow row = particleRow(tint, 0.5f, e.flags);
    OitRows rows = OitRows{oitEmptyRow(), oitEmptyRow(), oitEmptyRow(), oitEmptyRow()};
    rows = oitInsert(rows, OitRow{float(half(oitHalfRange(row.r))), float(half(oitHalfRange(row.g))),
                                  float(half(oitHalfRange(row.b))), float(half(row.t)), 0.5f});
    out[tid] = drawn ? sum + rows.r0.r + rows.r0.t + particleMix(0.0f, 1.0f, f) : 0.0f;
}
