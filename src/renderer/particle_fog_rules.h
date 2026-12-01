#pragma once
// F16 ticket 35b: the portable rules of the particle soft fade (phosphor_core: no Metal or Apple header), so that the doctests
// (tests/test_particle_fog.cpp) run the code the engine runs: whether the scene holds a soft emitter and the readiness term of the opaque
// depth copy.  The Metal side: platform/metal/particle_passes.cpp (the module), platform/metal/transparency_passes_particles.cpp (the
// draw) and app/engine_f16_glass.cpp (the consumer bit); the shader: shaders/particles_raster.metal; the model: renderer/particle_fog_math.h.
#include "scene/components.h"
#include "scene/ecs.h"

#include <span>

namespace phosphor {

/// The (const) ECS holds a ParticleEmitterComponent with softDistance > 0 (const access registers nothing; ticket 34's pattern).
[[nodiscard]] inline bool particleSceneSoft(const ECS& ecs) {
    const std::span<const ParticleEmitterComponent> all = ecs.getArray<ParticleEmitterComponent>().data();
    for (const ParticleEmitterComponent& e : all)
        if (e.softDistance > 0.0f) return true;
    return false;
}

/// Directive R20: while a soft emitter exists, a step (the module: the copy ready at its last update) and the particle draw (the
/// Transparency module: the copy present in this frame) need the opaque depth copy.
[[nodiscard]] constexpr bool particleSoftReady(bool soft, bool depthCopy) { return !soft || depthCopy; }

} // namespace phosphor
