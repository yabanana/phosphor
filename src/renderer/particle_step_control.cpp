#include "renderer/particle_step_control.h"

#include "renderer/particle_layout.h"
#include "renderer/particle_resim.h"
#include "scene/components.h"

#include <algorithm>
#include <cstring>

namespace phosphor {

ParticleStepControl::ParticleStepControl(u32 frameSlots) : records_(std::max(frameSlots, 1u)) {}

bool ParticleStepControl::wantsActivation(const ECS& ecs) { return ecs.getArray<ParticleEmitterComponent>().size() != 0; }

void ParticleStepControl::noteActivated() { ++version_; }

void ParticleStepControl::setPresent(bool present) {
    if (present == present_) return;
    present_ = present;
    ++version_;
}

void ParticleStepControl::reset() {
    table_ = EmitterTable{};
    for (SlotRecord& r : records_) r = SlotRecord{};
    stepDt_ = 0.0f;
    stepIndex_ = 0;
    sourcePool_ = 0;
    stepPending_ = false;
    setPresent(false);
}

bool ParticleStepControl::sync(const ECS& ecs, bool active, bool pipelinesFinal, float dt, u32 frameIndex) {
    // A step of the previous sync that was never recorded for a frame slot: the frame did not reach the GPU.
    const bool lost = stepPending_;
    stepPending_ = false;
    stepDt_ = 0.0f;
    if (!active) return !lost;

    if (!pipelinesFinal) {
        // Held frame (R13, R20): the table syncs with dt = 0, so no emit clock, no step index and no pool moves.
        table_.sync(ecs, 0.0f);
        if (!table_.emitters().empty()) ++totals_.deferredFramesTotal;
        setPresent(false);
        return !lost;
    }

    table_.sync(ecs, dt);
    setPresent(!table_.emitters().empty());
    if (present_ && dt > 0.0f) {
        stepDt_ = dt;
        if (totals_.stepsTotal == 0) totals_.firstStepFrame = frameIndex;
        ++stepIndex_;
        ++totals_.stepsTotal;
        stepPending_ = true;
    }
    return !lost;
}

void ParticleStepControl::recordSlot(u32 slot) {
    if (slot < records_.size()) {
        records_[slot].valid = true;
        records_[slot].emitters = static_cast<u32>(table_.emitters().size());
    }
    stepPending_ = false;
    sourcePool_ ^= 1u;
}

bool ParticleStepControl::consume(u32 slot, std::span<const u32> words) {
    if (slot >= records_.size() || !records_[slot].valid) return true;
    const u32 emitters = records_[slot].emitters;
    records_[slot] = SlotRecord{};
    if (words.size() < static_cast<size_t>(PARTICLE_COUNTER_HEADER) + emitters || words.size() <= PARTICLE_COUNTER_WRITTEN) return false;
    if (words[PARTICLE_COUNTER_WRITTEN] != 1u) return false;
    u64 dropped = 0;
    for (u32 e = 0; e < emitters; ++e) dropped += words[PARTICLE_COUNTER_HEADER + e];
    if (dropped != words[PARTICLE_COUNTER_DROPPED]) return false;
    totals_.aliveLast = words[PARTICLE_COUNTER_ALIVE];
    totals_.spawnedTotal += words[PARTICLE_COUNTER_SPAWNED];
    totals_.droppedTotal += words[PARTICLE_COUNTER_DROPPED];
    return true;
}

// Red commit of ticket 31b: inert bodies.
void ParticleStepControl::enableTwin(u32) {}
const ParticleResim* ParticleStepControl::twin() const { return nullptr; }
std::vector<u64> ParticleStepControl::droppedBySlot(std::span<const std::span<const u32>>) const { return {}; }

GPUParticleParams ParticleStepControl::params(u32 capacity, u32 frameIndex) const {
    GPUParticleParams p;
    std::memset(&p, 0, sizeof(p));
    const ParticleResim::Params cpu{}; // the single source of the CPU twin's gravity
    for (int i = 0; i < 3; ++i) p.gravity[i] = cpu.gravity[i];
    p.dt = stepDt();
    p.capacity = capacity;
    p.emitterCount = static_cast<u32>(table_.emitters().size());
    p.totalSpawn = present_ ? table_.totalSpawn() : 0u;
    p.aliveSource = sourcePool_;
    p.frameIndex = frameIndex;
    return p;
}

} // namespace phosphor
