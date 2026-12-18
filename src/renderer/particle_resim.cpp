#include "renderer/particle_resim.h"

#include "renderer/particle_collide.h"
#include "renderer/particle_math.h"

#include <algorithm>

namespace phosphor {

namespace {

// Ticket 34: rules 4-5 against the analytic plane; `before` is the particle as it was before the step (p0 = its position).
void collideWithPlane(GPUParticle& p, const GPUParticle& before, const GPUEmitter& e, const PlaneCollider& plane, float dt) {
    if (particleCollidePlane(before.position, p.position, p.velocity, p.size, plane.height, e.restitution, e.collisionThickness, dt))
        p.flags |= PARTICLE_FLAG_BOUNCED;
}

} // namespace

ParticleResim::ParticleResim(u32 capacity) : pool_(capacity) {}

void ParticleResim::step(std::span<const GPUEmitter> emitters, const Params& params) {
    // Rule 1 / 5 / 6: a step with dt = 0 writes nothing (no orphan kill, no arithmetic, no counter, no clock).
    if (!(params.dt > 0.0f)) return;

    if (counters_.size() < emitters.size()) counters_.resize(emitters.size());
    static const GPUEmitter kNoEmitter{}; // flags 0: not VALID, so every particle that names it is an orphan

    // 1 update + 2 stable compaction.
    u32 write = 0;
    for (u32 i = 0; i < alive_; ++i) {
        GPUParticle p = pool_[i];
        const u32 slot = particleEmitterSlot(p.emitter);
        const GPUEmitter& e = slot < emitters.size() ? emitters[slot] : kNoEmitter;
        if (particleIntegrate(p, e, params.gravity[0], params.gravity[1], params.gravity[2], params.dt)) {
            if (params.collider != nullptr && (e.flags & EMITTER_FLAG_COLLIDE_DEPTH) != 0u) collideWithPlane(p, pool_[i], e, *params.collider, params.dt); // ticket 34
            pool_[write++] = p;
        } else {
            if (counters_.size() <= slot) counters_.resize(slot + 1u);
            ++counters_[slot].died;
        }
    }

    // 3 spawn, ascending slot order: the table's prefix sums place every emitter's newborns.
    const u64 cap = pool_.size();
    u64 total = 0;
    for (u32 slot = 0; slot < emitters.size(); ++slot) {
        const GPUEmitter& e = emitters[slot];
        const u64 count = e.spawnCount;
        if (count == 0) continue;
        const u64 first = static_cast<u64>(write) + e.spawnFirst;
        const u64 valid = first < cap ? std::min(count, cap - first) : 0;
        for (u64 j = 0; j < valid; ++j)
            particleSpawn(e, slot, e.firstBirthIndex + static_cast<u32>(j), pool_[static_cast<size_t>(first + j)]);
        counters_[slot].spawned += count;
        counters_[slot].dropped += count - valid;
        total += count;
    }
    alive_ = static_cast<u32>(std::min<u64>(cap, write + total));
    ++stepIndex_;
}

} // namespace phosphor
