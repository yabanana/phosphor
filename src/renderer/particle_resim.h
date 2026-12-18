#pragma once

// F16.3 (ticket 30): the portable CPU particle re-simulator.  It advances a pool from the emitter table with the step
// contract of the ticket (renderer/particle_math.h holds the arithmetic shared with the GPU kernels of 31a):
//   1 update (dt > 0 only): orphan kill, semi-implicit Euler, death at age >= lifetime;
//   2 stable compaction;
//   3 spawn, emitters in ascending slot order, newborns at alive' + spawnFirst + j, indices >= capacity dropped;
// and the step clock of rule 6: n counts the executed steps with dt > 0; a step with dt = 0 writes nothing.

#include "renderer/emitter_table.h"
#include "renderer/gpu_types.h"

#include <span>
#include <vector>

namespace phosphor {

/// Ticket 34: the analytic plane y = height with normal (0, 1, 0), the reference of PAR-3; step() applies it to the survivors of
/// EMITTER_FLAG_COLLIDE_DEPTH emitters (renderer/particle_collide.h).
struct PlaneCollider { float height = 0.0f; };

class ParticleResim {
public:
    /// The CPU fill of the fields of GPUParticleParams that the re-simulator reads.
    struct Params {
        float                dt = 0.0f; // 0 = paused: the step writes nothing
        float                gravity[3] = {0.0f, -9.81f, 0.0f};
        const PlaneCollider* collider = nullptr; // ticket 34
    };

    /// Per-emitter-slot counters, accumulated over the generations of a slot.  alive of a slot = spawned - dropped -
    /// died; `spawned` counts every birth index consumed, dropped ones included.
    struct Counters {
        u64 spawned = 0;
        u64 dropped = 0;
        u64 died = 0;
    };

    explicit ParticleResim(u32 capacity);

    void step(std::span<const GPUEmitter> emitters, const Params& params);
    void step(const EmitterTable& table, const Params& params) { step(table.emitters(), params); }

    /// The alive particles, [0, alive()), in pool order.
    [[nodiscard]] std::span<const GPUParticle> pool() const { return {pool_.data(), alive_}; }
    [[nodiscard]] u32 alive() const { return alive_; }
    [[nodiscard]] u32 capacity() const { return static_cast<u32>(pool_.size()); }
    /// Index n of the next step with dt > 0 (= the number of such steps executed so far).
    [[nodiscard]] u64 stepIndex() const { return stepIndex_; }
    [[nodiscard]] u64 dropped(u32 slot) const { return slot < counters_.size() ? counters_[slot].dropped : 0; }
    [[nodiscard]] Counters counters(u32 slot) const { return slot < counters_.size() ? counters_[slot] : Counters{}; }
    [[nodiscard]] u32 counterSlots() const { return static_cast<u32>(counters_.size()); }

private:
    std::vector<GPUParticle> pool_;
    std::vector<Counters>    counters_;
    u32                      alive_ = 0;
    u64                      stepIndex_ = 0;
};

} // namespace phosphor
