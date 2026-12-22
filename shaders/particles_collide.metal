// particles_collide.metal -- the depth-collision entry of the "Particle step" pass.
//
// particle_update_depth is the update of particle_step_body.h with a step that also collides, followed by the collided count.  The
// other three kernels of the step are those of particles.metal.  The pipeline is requested only while an emitter collides
// (src/platform/metal/particle_passes.cpp); every division of the collision is in renderer/particle_collide.h, none is in this file.

#include "particle_step_body.h"
#include "renderer/particle_collide.h"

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

struct ParticleDepthStep {
    texture2d<float, access::read> depth;
    texture2d<float, access::read> guide;
    uint collided;

    __attribute__((always_inline)) bool operator()(constant GPUParticleParams& p, const device GPUEmitter& e,
                                                   device GPUParticle& q) thread {
        const float p0[3] = {q.position[0], q.position[1], q.position[2]};
        ParticleIntegrateStep integrate;
        const bool survive = integrate(p, e, q);
        if (survive && (e.flags & EMITTER_FLAG_COLLIDE_DEPTH) != 0u) collided = particleDepthCollide(p, e, q, p0, depth, guide);
        return survive;
    }
};

kernel void particle_update_depth(constant GPUParticleParams& p [[buffer(0)]], const device GPUEmitter* emitters [[buffer(1)]],
                                  device GPUParticle* source [[buffer(2)]], device uint* flags [[buffer(4)]],
                                  device uint* groups [[buffer(5)]], const device uint* state [[buffer(6)]],
                                  uint tid [[thread_position_in_grid]], uint gid [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                  device atomic_uint* counters [[buffer(7)]], texture2d<float, access::read> depth [[texture(0)]],
                                  texture2d<float, access::read> guide [[texture(1)]]) {
    threadgroup uint sums[32];
    ParticleDepthStep step = {depth, guide, 0u};
    particleUpdateBody(p, emitters, source, flags, groups, state, sums, tid, gid, sg, lane, step);
    const uint c = simd_sum(step.collided);
    if (lane == 0u && c != 0u) atomic_fetch_add_explicit(&counters[PARTICLE_COUNTER_COLLIDED], c, memory_order_relaxed);
}
