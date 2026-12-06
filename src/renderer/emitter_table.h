#pragma once

// F16.3 (ticket 30): the emitter table.  Every step, EmitterTable::sync turns the ParticleEmitterComponents of the ECS
// into one GPUEmitter per slot (stable slots, generations, spawn counts, birth counters) that ticket 31a uploads and
// the CPU re-simulator (renderer/particle_resim.h) reads.  Portable: no Metal header.
//
// Slots.  An emitter keeps its slot while its entity (same incarnation) keeps the component.  The lowest free slot is
// given to a new entity (new entities of one sync in ascending EntityID order).  A slot whose entity lost the
// component or was destroyed becomes invalid (flags without EMITTER_FLAG_VALID, no spawns) and its generation is
// bumped; a slot whose entity id was recycled (a new incarnation), or whose component was removed and added again
// within one ECS frame (ComponentChanges::removed), is rebound in place: generation bumped, emit clock and birth
// counter restarted.  The table never shrinks: the span always covers every slot used so far, invalid ones included.
// Call sync at most once per ECS frame (before ECS::endFrame): the `removed` list is consulted on every call.
//
// Hierarchy and procedural motion (ticket 31a, W4-R10).  The world matrix of an entity under a HierarchyComponent or with a
// MotionComponent exists only on the GPU (SceneStore / transform kernels) and only for instance slots, which an emitter does not
// have: there is no resolved matrix to read here.  An entity whose ParticleEmitterComponent coexists with either component is
// therefore not an emitter: it is never bound (no slot), an already bound one is released exactly as when it loses the component
// (its particles die as orphans at the next step with dt > 0), and rejected() counts such entities in the last sync (one
// LOG_WARN when the count changes to a non-zero value).  An entity without a TransformComponent keeps the identity matrix.
//
// Spawn clock (step contract rule 5 and 6): emitTime += double(dt) on a step with dt > 0 only, spawnCount =
// floor(rate * emitTime) - emitted.  A call with dt <= 0 (pause, or a frame in which no step runs) keeps every emit
// clock and spawns nothing.
//
// Allocation: the containers grow only when a slot is added (high-water mark of the slot count) or an entity is bound;
// a sync that finds an unchanged ECS allocates nothing (O7).

#include "renderer/gpu_types.h"
#include "scene/ecs.h"

#include <cstddef>
#include <span>
#include <unordered_map>
#include <vector>

namespace phosphor {

class EmitterTable {
public:
    /// Capacities of every growing member, to prove that a warm sync allocates nothing.
    struct Capacities {
        size_t emitters = 0;
        size_t slots = 0;
        size_t fresh = 0;
        size_t map = 0; // bucket count of the entity -> slot map
        friend bool operator==(const Capacities&, const Capacities&) = default;
    };

    /// Rebuilds the table from `ecs` (const access: registers and marks nothing).  `dt` in seconds, <= 0 = no step.
    /// Returns the table in slot order; valid until the next sync.
    std::span<const GPUEmitter> sync(const ECS& ecs, float dt);
    /// F16 closure (OIT5, third review item 1): undo the step of the last sync (its frame never reached the GPU): every slot's emit
    /// clock and consumed births return to their values before that sync, the spawn counts to 0.  Bindings and generations stay (they
    /// follow the ECS; the next sync uploads them whole).
    void rewindStep();

    [[nodiscard]] std::span<const GPUEmitter> emitters() const { return emitters_; }
    /// Sum of spawnCount over the slots (the GPUParticleParams::totalSpawn of this step).
    [[nodiscard]] u32 totalSpawn() const { return totalSpawn_; }
    /// Slot of an entity, ~0u when it has none.
    [[nodiscard]] u32 slotOf(EntityID entity) const;
    /// Emit clock of a slot (s) and the number of births it has consumed (dropped ones included).
    [[nodiscard]] double emitTime(u32 slot) const { return slots_.at(slot).emitTime; }
    [[nodiscard]] u64    emitted(u32 slot) const { return slots_.at(slot).emitted; }
    /// Emitters without a slot in the last sync (more than PARTICLE_EMITTER_SLOTS), skipped; reset at every sync.
    [[nodiscard]] u32 unslotted() const { return unslotted_; }
    /// Entities with an emitter component and a HierarchyComponent or MotionComponent in the last sync (not emitters, see above);
    /// reset at every sync.
    [[nodiscard]] u32 rejected() const { return rejected_; }
    [[nodiscard]] Capacities capacities() const;

private:
    struct SlotState {
        EntityID entity = INVALID_ENTITY;
        u32      incarnation = 0;
        bool     used = false;
        bool     rebind = false;
        double   emitTime = 0.0;
        u64      emitted = 0;
        double   emitTimeBefore = 0.0; // F16 closure (OIT5): emitTime and emitted before the last sync (rewindStep)
        u64      emittedBefore = 0;
    };

    void   release(u32 slot);
    void   bind(u32 slot, EntityID entity, u32 incarnation);
    u32    allocate();

    std::vector<GPUEmitter>            emitters_;
    std::vector<SlotState>             slots_;
    std::unordered_map<EntityID, u32>  entityToSlot_;
    std::vector<EntityID>              fresh_;
    u32                                totalSpawn_ = 0;
    u32                                unslotted_ = 0;
    u32                                rejected_ = 0;
};

} // namespace phosphor
