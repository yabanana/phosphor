// F16 particle lane: the Engine members of the particle pool (ticket 31a first: the "Particle step" pass).
#include "app/engine.h"
#include "core/log.h"
#include "platform/metal/particle_passes.h"
#include "platform/metal/pipeline_cache.h"
#include "renderer/particle_step_control.h"

#include <memory>

namespace phosphor {

void Engine::initF16Particles() {
    // `--transparency off`: particles are drawn only by the Transparency pass, so no module at all (emitters in the scene are ignored,
    // 03's report reason "transparency off", no launch refusal).  No visibility path: no module either (03's reason "forward path").
    if (!visibility_ || scenario_ || !options_.particles || !options_.transparency) return;
    particles_ = std::make_unique<ParticlePasses>(*context_, *pipelines_, options_);
}

void Engine::loadF16Particles() {
    if (particles_) particles_->loadScene(*ecs_);
}

u64 Engine::f16ParticleStep() const { return particles_ ? particles_->stepIndex() : 0; }

void Engine::syncF16Particles(float dt) {
    if (!particles_) return;
    if (!particles_->sync(*ecs_, dt, static_cast<u32>(presentedFrames_))) {
        // The previous frame advanced the particle clocks and never reached the GPU (a failed beginFrame): the pool no longer matches the
        // step index, which every comparison to the CPU re-simulation relies on.
        LOG_ERROR("Particle step: a step was lost (the frame that advanced the step clock was never submitted)");
        exitCode_ = 1;
    }
}

void Engine::prepareF16Particles(u32 slot, u64 frameIndex) {
    if (particles_ && particles_->present()) particles_->prepareFrame(slot, frameIndex);
}

void Engine::bindF16Particles() {
    if (particles_ && particles_->present()) particles_->bindFrame(*graphExecutor_);
}

void Engine::addF16ParticlePasses() {
    // R20: only while present() (every pipeline final, a non-empty table); GraphKey::particleResources rebuilds the graph when that flips.
    if (particles_ && particles_->present()) particles_->addToGraph(frameGraph_);
}

void Engine::consumeF16Particles(u32 slot) {
    if (!particles_) return;
    if (!particles_->consumeCounters(slot)) {
        LOG_ERROR("Particle step: the counters of slot %u are not consistent (the GPU did not write the step, or dropped != sum of dropped[e])", slot);
        exitCode_ = 1;
    }
}

void Engine::fillF16ParticleReport(ParticlesReport& report) const {
    if (!particles_) return;
    const ParticleStepControl::Totals t = particles_->totals();
    report.aliveLast = t.aliveLast;
    report.spawnedTotal = t.spawnedTotal;
    report.droppedTotal = t.droppedTotal;
    report.stepsTotal = t.stepsTotal;
    report.firstStepFrame = t.firstStepFrame;
    report.deferredFramesTotal = t.deferredFramesTotal;
}

} // namespace phosphor
