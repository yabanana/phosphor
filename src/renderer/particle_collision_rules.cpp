#include "renderer/particle_collision_rules.h"

#include "renderer/particle_collide.h"
#include "scene/components.h"

#include <glm/glm.hpp>

#include <cstring>

namespace phosphor {

// RED STUB: inert until the next commit.
bool particleSceneCollides(const ECS&) { return false; }

void fillParticleCollisionParams(GPUParticleParams&, const float[16], u32, u32, bool) {}

void declareParticleCollisionReads(rg::PassBuilder&, rg::TextureRef, rg::TextureRef) {}

} // namespace phosphor
