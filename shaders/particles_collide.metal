// particles_collide.metal -- F16 ticket 34: the depth-collision entry of the "Particle step" pass.
//
// particle_update_depth is particle_update (shaders/particles.metal) with three parameters appended (the collided counter, the opaque
// depth copy and the normal guide) and four insertions (the collided count, the old position, the collision of a survivor of an
// emitter with EMITTER_FLAG_COLLIDE_DEPTH, and the per-SIMD-group counter add); tests/test_particle_collide.cpp (doctest j) pins both:
// an edit of the base kernel must be copied here.  The other three kernels of the step are the base's.  The pipeline is requested
// only while an emitter collides (src/platform/metal/particle_passes.cpp); every division of the collision is in
// renderer/particle_collide.h (rules 2-5 of ticket 34), none is in this file.

#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/particle_collide.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_math.h"

using namespace metal;
using namespace phosphor;

// The attribute slots below are literals (an attribute needs a constant expression); keep them equal to the layout header.
static_assert(sizeof(GPUParticle) == 48, "GPUParticle layout");
static_assert(sizeof(GPUEmitter) == 208, "GPUEmitter layout");
static_assert(sizeof(GPUParticleParams) == 256, "GPUParticleParams layout");
static_assert(PARTICLE_MAX_GROUPS <= PARTICLE_STEP_GROUP, "the compaction scan is one group");
static_assert(PARTICLE_STEP_GROUP == 1024, "the particle kernels are written for 32 SIMD-groups of 32");
static_assert(PS_PARAMS == 0 && PS_EMITTERS == 1 && PS_SOURCE == 2 && PS_DEST == 3 && PS_FLAGS == 4 && PS_GROUPS == 5 &&
                  PS_STATE == 6 && PS_COUNTERS == 7,
              "particle kernel slots");
static_assert(PS_DEPTH_COPY == 0 && PS_NORMAL_GUIDE == 1, "particle collision texture slots");

// Rules 2-5 for one survivor of a colliding emitter (dt > 0): 1 when it collided (position, velocity and
// PARTICLE_FLAG_BOUNCED written).
static uint particleDepthCollide(constant GPUParticleParams& p, const device GPUEmitter& e, device GPUParticle& q,
                                 thread const float* p0, texture2d<float, access::read> depth,
                                 texture2d<float, access::read> guide) {
    float p1[3] = {q.position[0], q.position[1], q.position[2]};
    float v[3]  = {q.velocity[0], q.velocity[1], q.velocity[2]};
    uint px = 0u;
    uint py = 0u;
    if (!particleCollidePixel(p, p1, px, py)) return 0u;
    float S[3] = {0.0f, 0.0f, 0.0f};
    if (!particleCollideSurface(p, px, py, depth.read(uint2(px, py)).x, S)) return 0u;
    float n[3]  = {0.0f, 0.0f, 0.0f};
    bool guided = false;
    if ((p.flags & PARTICLE_PARAM_COLLIDE_GUIDE) != 0u) {
        const float4 g = guide.read(uint2(px, py));
        guided         = g.w > 0.5f && particleCollideUnit(g.x, g.y, g.z, n);
    }
    if (!guided) {
        const uint qx = px + PARTICLE_COLLIDE_TAP < p.depthWidth ? px + PARTICLE_COLLIDE_TAP : px - PARTICLE_COLLIDE_TAP;
        const uint qy = py + PARTICLE_COLLIDE_TAP < p.depthHeight ? py + PARTICLE_COLLIDE_TAP : py - PARTICLE_COLLIDE_TAP;
        float Sx[3] = {0.0f, 0.0f, 0.0f};
        float Sy[3] = {0.0f, 0.0f, 0.0f};
        if (!particleCollideSurface(p, qx, py, depth.read(uint2(qx, py)).x, Sx)) return 0u;
        if (!particleCollideSurface(p, px, qy, depth.read(uint2(px, qy)).x, Sy)) return 0u;
        if (!particleCollideTapNormal(S, Sx, Sy, n)) return 0u;
    }
    particleCollideOrient(p, px, py, S, n);
    if (!particleCollide(p0, p1, v, q.size, S, n, e.restitution, e.collisionThickness, p.dt)) return 0u;
    q.position[0] = p1[0];
    q.position[1] = p1[1];
    q.position[2] = p1[2];
    q.velocity[0] = v[0];
    q.velocity[1] = v[1];
    q.velocity[2] = v[2];
    q.flags |= PARTICLE_FLAG_BOUNCED;
    return 1u;
}

// particle_update with the collision of rules 2-5 behind EMITTER_FLAG_COLLIDE_DEPTH (see the header comment).
kernel void particle_update_depth(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                                  device GPUParticle* source [[buffer(2)]], device uint* flags [[buffer(4)]],
                                  device uint* groups [[buffer(5)]], const device uint* state [[buffer(6)]],
                                  uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                  device atomic_uint* counters [[buffer(7)]], texture2d<float, access::read> depth [[texture(0)]],
                                  texture2d<float, access::read> guide [[texture(1)]]) {
    threadgroup uint sums[32];
    const uint alive = state[PARTICLE_STATE_ALIVE];
    bool survive     = false;
    uint collided    = 0u;
    if (tid < p.capacity && tid < alive) {
        if (p.dt > 0.0f) {
            device GPUParticle& q = source[tid];
            const uint slot       = particleEmitterSlot(q.emitter);
            const float p0[3]     = {q.position[0], q.position[1], q.position[2]};
            survive = slot < p.emitterCount &&
                      particleIntegrate(q, emitters[slot], p.gravity[0], p.gravity[1], p.gravity[2], p.dt);
            if (survive && (emitters[slot].flags & EMITTER_FLAG_COLLIDE_DEPTH) != 0u)
                collided = particleDepthCollide(p, emitters[slot], q, p0, depth, guide);
        } else {
            survive = true;
        }
    }
    if (tid < p.capacity) flags[tid] = survive ? 1u : 0u;
    const uint n = simd_sum(survive ? 1u : 0u);
    if (lane == 0u) sums[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint t = simd_sum(sums[lane]);
        if (lane == 0u) groups[gid] = t;
    }
    const uint c = simd_sum(collided);
    if (lane == 0u && c != 0u) atomic_fetch_add_explicit(&counters[PARTICLE_COUNTER_COLLIDED], c, memory_order_relaxed);
}
