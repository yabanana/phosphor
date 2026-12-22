#pragma once

// F16.3 (ticket 31a): the CPU side of the "Particle step" module, portable (no Metal header) so that the frame logic is tested
// through the real code (tests/test_particle_step.cpp) and shared with nothing but the engine.  It owns the emitter table, the
// step clock of ticket 30's rule 6, the held-frame accounting of directives R13 / R20, the ping-pong of the two pools, the
// per-frame-slot record of what the GPU was asked to do, and the run totals read back from the counters.
//
// Frame order (platform/metal/particle_passes.cpp, src/app/engine_f16_particles.cpp):
//   sync(ecs, active, pipelinesFinal, dt, frameIndex)   after the bench update and the scene sync of the frame
//   params(capacity, frameIndex), recordSlot(slot)      in prepareFrame, only while present()
//   consume(slot, counterWords)                         when the slot's previous frame has completed
//
// Step clock.  stepIndex() counts the steps executed so far (a step has dt > 0 and a present pass); a held frame (a scene with an
// emitter whose pipelines are not all final) syncs the table with dt = 0: the spawn phases, the step index and the pool do not move
// and the frame is counted in deferredFramesTotal.  The source pool does not flip in sync: it flips in recordSlot, which the module
// calls for every encoded frame (dt = 0 frames included, they encode the same pass).
//
// Lost step.  A sync that stepped (present, dt > 0) must be followed by recordSlot before the next sync, otherwise the frame never
// reached the GPU (a failed context_->beginFrame returns after the clocks advanced): the next sync returns false.

#include "renderer/emitter_table.h"
#include "renderer/gpu_types.h"
#include "renderer/particle_resim.h"
#include "scene/ecs.h"

#include <optional>
#include <span>
#include <vector>

namespace phosphor {

class ParticleStepControl {
public:
    struct Totals {
        u64 aliveLast = 0;
        u64 spawnedTotal = 0;
        u64 droppedTotal = 0;
        u64 stepsTotal = 0;
        u64 firstStepFrame = 0;
        u64 deferredFramesTotal = 0;
        u64 collidedTotal = 0; // ticket 34: PARTICLE_COUNTER_COLLIDED over the consumed frames
    };

    explicit ParticleStepControl(u32 frameSlots);

    /// The (const) ECS holds a ParticleEmitterComponent; const access never registers an array.
    [[nodiscard]] static bool wantsActivation(const ECS& ecs);

    /// The module allocated its buffers and requested its pipelines (bumps version()).
    void noteActivated();
    /// Scene load (GPU idle): a fresh emitter table, step clock 0, source pool 0, no slot records; present() false (version bump when
    /// it was true).  The run totals are kept.
    void reset();

    /// One frame.  Nothing (returns true) when `!active`.  With `!pipelinesFinal` the table syncs with dt = 0 and the frame is a held
    /// frame when the table is non-empty afterwards; otherwise the table syncs with `dt`.  Returns false for a lost step (see above).
    [[nodiscard]] bool sync(const ECS& ecs, bool active, bool pipelinesFinal, float dt, u32 frameIndex);
    /// F16 closure (OIT5, third review item 1): the frame of the last sync was never produced (Engine::frame without a drawable).  A
    /// step it took is undone (EmitterTable::rewindStep, the step index and stepsTotal), a held frame it counted is uncounted: the
    /// iteration is a dt = 0 frame for the particles (R13), so the next sync is not a lost step and the pool matches the step index.
    void dropUnsubmittedSync();

    /// The pass of this frame was encoded into `slot`: remembers the emitter count and flips the source pool.
    void recordSlot(u32 slot);
    /// The counters of `slot`'s previous frame.  A slot without a record: true, no change.  Else the record is forgotten and the result
    /// is false when WRITTEN != 1 or DROPPED differs from the sum of dropped[e] over the recorded emitter count.
    [[nodiscard]] bool consume(u32 slot, std::span<const u32> words);

    /// Ticket 31b (--debug-particles): from now on recordSlot also steps a ParticleResim(capacity) with the frame's table and stepDt().
    void enableTwin(u32 capacity);
    /// Ticket 31b: the CPU twin; nullptr without enableTwin.
    [[nodiscard]] const ParticleResim* twin() const;
    /// Ticket 31b: the scene's cumulative drops per emitter slot as the GPU wrote them: consumed frames plus the recorded frames whose
    /// counter words (`slotWords[slot]`) are complete and consistent.  Empty without the twin.
    [[nodiscard]] std::vector<u64> droppedBySlot(std::span<const std::span<const u32>> slotWords) const;

    [[nodiscard]] bool present() const { return present_; }
    [[nodiscard]] float stepDt() const { return stepDt_; }
    [[nodiscard]] u64 stepIndex() const { return stepIndex_; }
    [[nodiscard]] u32 sourcePool() const { return sourcePool_; }
    [[nodiscard]] u64 version() const { return version_; }
    [[nodiscard]] const EmitterTable& table() const { return table_; }
    [[nodiscard]] Totals totals() const { return totals_; }

    /// The per-step constants (zero-filled; 32, 34 and 35a fill their own fields).
    [[nodiscard]] GPUParticleParams params(u32 capacity, u32 frameIndex) const;

private:
    struct SlotRecord {
        bool valid = false;
        u32  emitters = 0;
    };

    void setPresent(bool present);

    EmitterTable            table_;
    std::vector<SlotRecord> records_;
    Totals                  totals_;
    float                   stepDt_ = 0.0f;
    u64                     stepIndex_ = 0;
    u64                     version_ = 0;
    u32                     sourcePool_ = 0;
    bool                    present_ = false;
    bool                    stepPending_ = false; // the last sync stepped and no recordSlot followed yet
    bool                    heldLast_ = false;    // F16 closure (OIT5): the last sync counted a held frame (dropUnsubmittedSync)
    std::optional<ParticleResim> twin_;           // ticket 31b (enableTwin)
    u32                     twinCapacity_ = 0;
    std::vector<u64>        droppedBySlot_;       // cumulative per emitter slot over the consumed frames (twin only)
};

} // namespace phosphor
