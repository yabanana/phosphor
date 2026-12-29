#pragma once

#include "scene/scene_builder.h"

#include <algorithm>
#include <cmath>
#include <glm/gtc/constants.hpp>

namespace phosphor {

// A light shines along its local -Z.  orientLight and sunPose aim it the same way with a different roll, and their results
// are not bit-identical: a bench keeps the one its reference images were made with.

// The shortest turn that aims a light from `towardLight` at the origin.
inline glm::quat orientLight(glm::vec3 towardLight) {
    const glm::vec3 direction = -glm::normalize(towardLight), forward(0.0f, 0.0f, -1.0f);
    const float cosine = std::clamp(glm::dot(forward, direction), -1.0f, 1.0f);
    if (cosine > 0.999999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (cosine < -0.999999f) return glm::angleAxis(glm::pi<float>(), glm::vec3(0.0f, 1.0f, 0.0f));
    return glm::angleAxis(std::acos(cosine), glm::normalize(glm::cross(forward, direction)));
}

inline EntityID spawnSun(ECS& ecs, glm::vec3 towardSun, float irradiance) {
    return spawn(ecs, Trs{.rotation = orientLight(towardSun)}.matrix(), LightComponent{.intensity = irradiance});
}

// The pose of a light that shines along the unit vector `direction`, with its local X level.
inline glm::mat4 sunPose(glm::vec3 direction) {
    return Trs{.rotation = glm::quatLookAt(direction, glm::vec3(0.0f, 1.0f, 0.0f))}.matrix();
}

} // namespace phosphor
