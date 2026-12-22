#include "renderer/emitter_table.h"

#include "core/log.h"
#include "scene/components.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <glm/gtc/type_ptr.hpp>

namespace phosphor {

namespace {

constexpr float kHalfPi = 1.57079632679489661923f;

void fill(GPUEmitter& g, const ParticleEmitterComponent& c, const glm::mat4* world) {
    const u32 generation = g.generation;
    std::memset(&g, 0, sizeof(g));
    const glm::mat4 m = world ? *world : glm::mat4{1.0f};
    std::memcpy(g.localToWorld, glm::value_ptr(m), sizeof(g.localToWorld));
    g.shapeExtent[0] = c.shapeExtent.x;
    g.shapeExtent[1] = c.shapeExtent.y;
    g.shapeExtent[2] = c.shapeExtent.z;
    g.shape          = c.shape;
    g.velocity[0]    = c.velocity.x;
    g.velocity[1]    = c.velocity.y;
    g.velocity[2]    = c.velocity.z;
    g.spreadAngle    = std::clamp(c.spreadAngle, 0.0f, kHalfPi);
    g.lifetimeMin    = c.lifetimeMin;
    g.lifetimeMax    = c.lifetimeMax;
    g.gravityScale   = c.gravityScale;
    g.drag           = c.drag;
    g.sizeStart      = c.sizeStart;
    g.sizeEnd        = c.sizeEnd;
    g.restitution    = c.restitution;
    g.collisionThickness = c.collisionThickness;
    std::memcpy(g.colorStart, glm::value_ptr(c.colorStart), sizeof(g.colorStart));
    std::memcpy(g.colorEnd, glm::value_ptr(c.colorEnd), sizeof(g.colorEnd));
    g.emissiveStrength = c.emissiveStrength;
    g.speedJitter      = c.speedJitter;
    g.sizeJitter       = c.sizeJitter;
    g.softDistance     = c.softDistance;
    g.seed             = c.seed;
    g.generation       = generation;
    g.flags            = c.flags | EMITTER_FLAG_VALID;
    g.reserved0        = 0;
    g.sinSpread        = std::sin(g.spreadAngle); // the only trigonometry of the particle system: on the CPU
}

} // namespace

u32 EmitterTable::slotOf(EntityID entity) const {
    const auto it = entityToSlot_.find(entity);
    return it == entityToSlot_.end() ? ~0u : it->second;
}

EmitterTable::Capacities EmitterTable::capacities() const {
    return Capacities{emitters_.capacity(), slots_.capacity(), fresh_.capacity(), entityToSlot_.bucket_count()};
}

void EmitterTable::release(u32 slot) {
    SlotState& s = slots_[slot];
    entityToSlot_.erase(s.entity);
    GPUEmitter& g = emitters_[slot];
    const u32 generation = g.generation + 1u;
    std::memset(&g, 0, sizeof(g));
    g.generation = generation;
    s = SlotState{};
}

void EmitterTable::bind(u32 slot, EntityID entity, u32 incarnation) {
    SlotState& s = slots_[slot];
    s = SlotState{};
    s.entity      = entity;
    s.incarnation = incarnation;
    s.used        = true;
    entityToSlot_[entity] = slot;
}

u32 EmitterTable::allocate() {
    for (u32 i = 0; i < slots_.size(); ++i)
        if (!slots_[i].used) return i;
    if (slots_.size() >= PARTICLE_EMITTER_SLOTS) return ~0u;
    slots_.emplace_back();
    GPUEmitter g{};
    g.generation = 1;
    emitters_.push_back(g);
    return static_cast<u32>(slots_.size() - 1);
}

std::span<const GPUEmitter> EmitterTable::sync(const ECS& ecs, float dt) {
    const auto& array      = ecs.getArray<ParticleEmitterComponent>();
    const auto& transforms = ecs.getArray<TransformComponent>();
    const auto& hierarchy  = ecs.getArray<HierarchyComponent>();
    const auto& motion     = ecs.getArray<MotionComponent>();
    // W4-R10: an entity under a hierarchy or with procedural motion is not an emitter (its world matrix exists only on the GPU).
    const auto rejects = [&](EntityID e) { return hierarchy.has(e) || motion.has(e); };
    const u32 previousRejected = rejected_;
    rejected_ = 0;
    for (EntityID e : array.entities())
        if (rejects(e)) ++rejected_;
    if (rejected_ != 0 && rejected_ != previousRejected)
        LOG_WARN("EmitterTable: %u emitter(s) with a HierarchyComponent or MotionComponent are ignored (world matrix only on the GPU)", rejected_);

    // A component removed and added again in this ECS frame is a new emitter even though entity and incarnation match.
    for (EntityID e : array.changes().removed) {
        const auto it = entityToSlot_.find(e);
        if (it != entityToSlot_.end() && array.has(e)) slots_[it->second].rebind = true;
    }
    // Existing slots: release the lost ones, rebind the recycled ones.
    for (u32 slot = 0; slot < slots_.size(); ++slot) {
        SlotState& s = slots_[slot];
        if (!s.used) continue;
        if (!array.has(s.entity) || rejects(s.entity)) {
            release(slot);
        } else if (s.rebind || ecs.incarnation(s.entity) != s.incarnation) {
            const EntityID entity = s.entity;
            emitters_[slot].generation += 1u;
            bind(slot, entity, ecs.incarnation(entity));
        }
    }
    // New entities, in ascending id order, take the lowest free slots.
    unslotted_ = 0; // emitters without a slot in THIS sync (an emitter that stays without one is counted once per sync)
    fresh_.clear();
    for (EntityID e : array.entities())
        if (!entityToSlot_.contains(e) && !rejects(e)) fresh_.push_back(e);
    std::sort(fresh_.begin(), fresh_.end());
    for (EntityID e : fresh_) {
        const u32 slot = allocate();
        if (slot == ~0u) {
            ++unslotted_;
            continue;
        }
        bind(slot, e, ecs.incarnation(e));
    }

    // Authored parameters, spawn counts, prefix sums.
    const bool step = dt > 0.0f;
    u64 total = 0;
    for (u32 slot = 0; slot < slots_.size(); ++slot) {
        SlotState&  s = slots_[slot];
        GPUEmitter& g = emitters_[slot];
        if (!s.used) {
            g.spawnCount = 0;
            g.spawnFirst = static_cast<u32>(std::min<u64>(total, ~0u));
            continue;
        }
        s.phaseBefore   = s.phase;
        s.emittedBefore = s.emitted;
        const ParticleEmitterComponent& c = array.get(s.entity);
        const TransformComponent* t       = transforms.tryGet(s.entity);
        fill(g, c, t ? &t->worldMatrix : nullptr);
        u64 count = 0;
        const double births = static_cast<double>(c.rate) * static_cast<double>(dt);
        if (step && births > 0.0) {                    // false for a zero, negative or NaN rate
            s.phase = std::min(s.phase + births, 4294967295.0); // spawnCount is a u32; also bounds an infinite rate
            const double whole = std::floor(s.phase);
            s.phase -= whole;
            count = static_cast<u64>(whole);
        }
        g.spawnCount      = static_cast<u32>(count);
        g.firstBirthIndex = static_cast<u32>(s.emitted);
        g.spawnFirst      = static_cast<u32>(std::min<u64>(total, ~0u));
        s.emitted += count;
        total += count;
    }
    totalSpawn_ = static_cast<u32>(std::min<u64>(total, ~0u));
    return emitters_;
}

void EmitterTable::rewindStep() {
    for (u32 slot = 0; slot < slots_.size(); ++slot) {
        SlotState& s = slots_[slot];
        if (s.used) {
            s.phase   = s.phaseBefore;
            s.emitted = s.emittedBefore;
        }
        emitters_[slot].spawnCount = 0;
    }
    totalSpawn_ = 0;
}

} // namespace phosphor
