#pragma once

// F16.3 (ticket 34): the portable rules of the depth collision of the "Particle step" module (platform/metal/particle_passes): when
// the scene collides, when a step may run, the step constants that the kernel reads and the graph reads of the pass.  No Metal header:
// tests/test_particle_collide.cpp runs them through the real code.

#include "core/types.h"
#include "renderer/gpu_types.h"
#include "rendergraph/render_graph.h"
#include "scene/ecs.h"

namespace phosphor {

/// Ticket 34: the (const) ECS holds a ParticleEmitterComponent with EMITTER_FLAG_COLLIDE_DEPTH (const access registers nothing).
[[nodiscard]] bool particleSceneCollides(const ECS& ecs);
/// Directive R20: while the scene collides, a step needs particle_update_depth final and the opaque depth copy ready.
[[nodiscard]] constexpr bool particleCollisionReady(bool collides, bool depthPipelineFinal, bool depthCopyReady) {
    return !collides || (depthPipelineFinal && depthCopyReady);
}
/// viewProjection (16 words), inverseViewProjection = float(glm::inverse(glm::dmat4 of it)), depthWidth / depthHeight,
/// flags |= PARTICLE_PARAM_COLLIDE (| PARTICLE_PARAM_COLLIDE_GUIDE with `guide`); every other word unchanged.
void fillParticleCollisionParams(GPUParticleParams& params, const float viewProjection[16], u32 width, u32 height, bool guide);
/// Inside the "Particle step" setup while the scene collides: b.read(depthCopy, ShaderRead, StageDispatch) and, when valid,
/// b.read(guide, ShaderRead, StageDispatch).
void declareParticleCollisionReads(rg::PassBuilder& b, rg::TextureRef depthCopy, rg::TextureRef guide);

} // namespace phosphor
