// F16 particle lane: the Engine members of the particle pool (ticket 31a first: the "Particle step" pass).
#include "app/engine.h"
#include "core/log.h"
#include "platform/metal/mesh_renderer.h"       // F16 ticket 33b: setParticleCapacity
#include "platform/metal/opaque_depth_copy.h"
#include "platform/metal/particle_passes.h"
#include "platform/metal/pipeline_cache.h"
#include "platform/metal/shadow_passes.h"
#include "platform/metal/transparency_passes.h" // F16 ticket 33b: the particle draw
#include "renderer/particle_check.h"
#include "renderer/particle_order_reference.h"
#include "renderer/particle_step_control.h"
#include "renderer/scene_store.h" // F16 ticket 35a: slotCapacity
#include "scene/camera.h"
#include "testbench/testbench.h"

#include <cstdio>
#include <memory>

namespace phosphor {

void Engine::initF16Particles() {
    // `--transparency off`: particles are drawn only by the Transparency pass, so no module at all (emitters in the scene are ignored,
    // 03's report reason "transparency off", no launch refusal).  No visibility path: no module either (03's reason "forward path").
    if (!visibility_ || scenario_ || !options_.particles || !options_.transparency) return;
    particles_ = std::make_unique<ParticlePasses>(*context_, *pipelines_, options_);
    particles_->setLightingSources(rt_.get(), gi_.get()); // F16 ticket 35a: run-constant (rt_ with --rt on, gi_ with a GI mode)
    if (transparency_) transparency_->setParticleSource(particles_.get()); // F16 ticket 33b: the pool the particle draw reads (initF16Oit ran before)
}

void Engine::loadF16Particles() {
    if (particles_) particles_->loadScene(*ecs_);
    // F16 ticket 33b: the pool's static reservation out of the 4 M cap (ticket 12, directive R12), set once the pool exists.
    if (particles_ && mesh_ && particles_->capacity() != mesh_->particleCapacity()) mesh_->setParticleCapacity(particles_->capacity());
    // F16 ticket 33b: a scene loaded with an emitter (the module active) prewarms the Transparency pass and the particle draw, waited for
    // (decision 11 R7: a declared scene never defers); the module stays active after its first emitter, so later loads find them final.
    if (particles_ && transparency_ && particles_->capacity() != 0u) transparency_->requestParticles(true);
}

u64 Engine::f16ParticleStep() const { return particles_ ? particles_->stepIndex() : 0; }

void Engine::syncF16Particles(float dt) {
    if (!particles_) return;
    // Ticket 31b (review M5, ticket 30 rules 1, 5, 6): a paused bench holds the particle clock: dt = 0 reaches the emitter table and the step.
    const float particleDt = activeBench_ && activeBench_->particlesPaused() ? 0.0f : dt;
    particles_->setDepthCopyReady(depthCopy_ && depthCopy_->ready()); // ticket 34 (R20): the copy's pipeline was final at its last update
    if (!particles_->sync(*ecs_, particleDt, static_cast<u32>(presentedFrames_))) {
        // The previous frame advanced the particle clocks and never reached the GPU (a failed beginFrame): the pool no longer matches the
        // step index, which every comparison to the CPU re-simulation relies on.
        LOG_ERROR("Particle step: a step was lost (the frame that advanced the step clock was never submitted)");
        exitCode_ = 1;
    }
    // F16 ticket 33b: the first run-time emitter activates the pool (a counted structure change): its reservation from this frame on.
    if (mesh_ && particles_->capacity() != mesh_->particleCapacity()) mesh_->setParticleCapacity(particles_->capacity());
}

void Engine::prepareF16Particles(u32 slot, u64 frameIndex) {
    if (particles_ && particles_->present()) particles_->prepareFrame(slot, frameIndex);
}

void Engine::setF16ParticleView(const FrameConstants& constants) {
    if (particles_) particles_->setOrderView(constants.view, camera_->getNear());
}

void Engine::prepareF16ParticleLighting(const GiEnvironment& environment) {
    // F16 ticket 35a: the frame's lights (after the scene sync, the atmosphere's sun included), the declared environment and the slot
    // capacity of the sun ray's rtTrace, before prepareFrame writes the step constants.
    if (particles_) particles_->setLightingFrame(lights_, environment.skyRadiance, store_->slotCapacity());
}

bool Engine::f16ParticleLightingWanted() const {
    // F16 ticket 35b (the 35a review's item 2): engine.cpp evaluates the declared environment for prepareF16ParticleLighting only while
    // this frame's sync found a lit emitter (setLightingFrame does nothing otherwise).
    return particles_ && particles_->litScene();
}

void Engine::bindF16Particles() {
    if (particles_ && particles_->present()) particles_->bindFrame(*graphExecutor_);
}

// Ticket 34: the matrix the depth was rendered with (jitter included), the active region (the copy is backing-sized); the guide exists
// with the shadow module.
void Engine::prepareF16ParticleCollision(const FrameConstants& constants, u32 renderWidth, u32 renderHeight) {
    if (particles_) particles_->setCollisionCamera(constants.viewProjection, renderWidth, renderHeight, shadows_ != nullptr);
}

void Engine::addF16ParticlePasses() {
    // R20: only while present() (every pipeline final, a non-empty table); GraphKey::particleResources rebuilds the graph when that flips.
    if (particles_) particles_->setCollisionInputs(depthCopy_ ? depthCopy_->texture() : rg::TextureRef{}, shadows_ ? shadows_->geometricNormal() : rg::TextureRef{}); // ticket 34
    if (particles_ && particles_->present()) particles_->addToGraph(frameGraph_);
}

void Engine::consumeF16Particles(u32 slot) {
    if (!particles_) return;
    if (!particles_->consumeCounters(slot)) {
        LOG_ERROR("Particle step: the counters of slot %u are not consistent (the GPU did not write the step, or dropped != sum of dropped[e])", slot);
        exitCode_ = 1;
    }
}

bool Engine::checkF16Particles() {
    // The cadence of --debug-gpu-scene: frame 599 for N = 600, every frame for N = 1.
    if (!particles_ || options_.debugParticles == 0 || (presentedFrames_ + 1) % options_.debugParticles != 0) return true;
    const ParticlePasses::CheckOutcome outcome = particles_->check(presentedFrames_);
    if (!outcome.checked) return true; // nothing was stepped this frame: no line
    // stdout: brief 31c's backend and the controls read this line.
    std::printf("%s\n", formatParticleCheckLine(outcome.result, outcome.order).c_str());
    std::fflush(stdout);
    if (!outcome.dumpError.empty()) {
        LOG_ERROR("Particle check: --debug-particles-dump: %s", outcome.dumpError.c_str());
        return false;
    }
    return outcome.result.pass() && outcome.order.pass();
}

void Engine::printF16ParticleSummary() const {
    if (particles_ && particles_->checks() > 0)
        std::printf("%s\n", formatParticleSummary(particles_->checks(), particles_->checkFailures()).c_str());
}

void Engine::fillF16ParticleReport(ParticlesReport& report) const {
    if (!particles_) return;
    if (transparency_) report.drawnLast = transparency_->particleDrawnLast(); // F16 ticket 33b: particles.drawn_last (03's field)
    report.checks = particles_->checks();
    report.checkFailures = particles_->checkFailures();
    report.sorted = particles_->orderRan();
    report.slices = report.sorted ? PARTICLE_SORT_SLICES : 0u; // ticket 32
    const ParticleStepControl::Totals t = particles_->totals();
    report.aliveLast = t.aliveLast;
    report.spawnedTotal = t.spawnedTotal;
    report.droppedTotal = t.droppedTotal;
    report.stepsTotal = t.stepsTotal;
    report.firstStepFrame = t.firstStepFrame;
    report.deferredFramesTotal = t.deferredFramesTotal;
    report.collidedTotal = t.collidedTotal; // ticket 34
}

} // namespace phosphor
