#include "renderer/particle_collision_rules.h"

#include "renderer/particle_collide.h"
#include "scene/components.h"

#include <glm/glm.hpp>

#include <cstring>
#include <span>

namespace phosphor {

bool particleSceneCollides(const ECS& ecs) {
    const std::span<const ParticleEmitterComponent> all = ecs.getArray<ParticleEmitterComponent>().data();
    for (const ParticleEmitterComponent& e : all)
        if ((e.flags & EMITTER_FLAG_COLLIDE_DEPTH) != 0u) return true;
    return false;
}

void fillParticleCollisionParams(GPUParticleParams& params, const float viewProjection[16], u32 width, u32 height, bool guide) {
    glm::dmat4 m(1.0);
    for (int column = 0; column < 4; ++column)
        for (int row = 0; row < 4; ++row) m[column][row] = static_cast<double>(viewProjection[4 * column + row]);
    const glm::dmat4 inverse = glm::inverse(m);
    for (int column = 0; column < 4; ++column)
        for (int row = 0; row < 4; ++row) params.inverseViewProjection[4 * column + row] = static_cast<float>(inverse[column][row]);
    std::memcpy(params.viewProjection, viewProjection, sizeof(params.viewProjection));
    params.depthWidth = width;
    params.depthHeight = height;
    params.flags |= PARTICLE_PARAM_COLLIDE | (guide ? PARTICLE_PARAM_COLLIDE_GUIDE : 0u);
}

void declareParticleCollisionReads(rg::PassBuilder& b, rg::TextureRef depthCopy, rg::TextureRef guide) {
    b.read(depthCopy, rg::Usage::ShaderRead, rg::StageDispatch);
    if (guide.valid()) b.read(guide, rg::Usage::ShaderRead, rg::StageDispatch);
}

} // namespace phosphor
