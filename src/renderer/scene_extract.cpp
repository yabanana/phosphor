#include "renderer/scene_extract.h"
#include "renderer/material_record.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <algorithm>
#include <optional>
#include <utility>

namespace phosphor {

namespace {

// Where the local -Z of a light points; none when the matrix flattens it.
std::optional<glm::vec3> lightDirection(const glm::mat4& matrix) {
    const glm::vec3 forward = glm::mat3(matrix) * glm::vec3(0.0f, 0.0f, -1.0f);
    if (glm::dot(forward, forward) == 0.0f) return std::nullopt;
    return glm::normalize(forward);
}

} // namespace

GPUMaterial toGPUMaterial(const MaterialComponent& mat) {
    BaseMaterial base;
    const glm::vec4& colour = mat.baseColorFactor;
    base.baseColor         = {colour.r, colour.g, colour.b, colour.a};
    base.metallic          = mat.metallicFactor;
    base.roughness         = mat.roughnessFactor;
    base.normalScale       = mat.normalScale;
    base.occlusionStrength = mat.occlusionStrength;
    base.emissive          = {mat.emissiveFactor.x, mat.emissiveFactor.y, mat.emissiveFactor.z};
    base.alphaCutoff       = mat.alphaCutoff;
    if (mat.blend) base.alphaMode = MaterialAlphaMode::Blend;
    base.doubleSided = mat.doubleSided;
    return baseRecord(base, {.baseColor         = mat.baseColorTexIndex,
                             .metallicRoughness = mat.metallicRoughnessTexIndex,
                             .normal            = mat.normalTexIndex,
                             .occlusion         = mat.occlusionTexIndex,
                             .emissive          = mat.emissiveTexIndex});
}

void extractLights(const ECS& ecs, std::vector<GPULight>& out) {
    const auto& transforms = ecs.getArray<TransformComponent>();
    const auto& lights     = ecs.getArray<LightComponent>();
    out.clear();
    out.reserve(lights.size());
    for (u32 i = 0; i < lights.size(); ++i) {
        const EntityID entity = lights.entities()[i];
        const auto& lc = lights.data()[i];

        glm::vec3 position{0.0f};
        glm::vec3 direction{0.0f, -1.0f, 0.0f};
        if (transforms.has(entity)) {
            const glm::mat4& matrix = transforms.get(entity).local;
            position  = glm::vec3(matrix[3]);
            direction = lightDirection(matrix).value_or(direction);
        }

        GPULight gl{};
        gl.type           = static_cast<u32>(lc.type);
        gl.position[0]    = position.x;
        gl.position[1]    = position.y;
        gl.position[2]    = position.z;
        gl.direction[0]   = direction.x;
        gl.direction[1]   = direction.y;
        gl.direction[2]   = direction.z;
        gl.color[0]       = lc.color.r;
        gl.color[1]       = lc.color.g;
        gl.color[2]       = lc.color.b;
        gl.intensity      = lc.intensity;
        gl.range          = lc.range;
        gl.innerCone      = lc.innerConeAngle;
        gl.outerCone      = lc.outerConeAngle;
        out.push_back(gl);
    }
}

u32 unsupportedLights(const ECS& ecs) {
    const auto& transforms  = ecs.getArray<TransformComponent>();
    const auto& hierarchies = ecs.getArray<HierarchyComponent>();
    const auto& motions     = ecs.getArray<MotionComponent>();
    u32 count = 0;
    const auto& lights = ecs.getArray<LightComponent>();
    for (const EntityID entity : lights.entities()) {
        const TransformComponent* xform = transforms.tryGet(entity);
        const bool aimed = lights.get(entity).type != LightType::Point;
        if (hierarchies.has(entity) || motions.has(entity) || (aimed && xform && !lightDirection(xform->local))) ++count;
    }
    return count;
}

bool selectTransparentLights(std::span<const GPULight> lights, glm::vec3 camera, u32 limit, u32 sunIn, bool dropSun,
                             std::vector<GPULight>& out, u32& sunOut) {
    out.clear();
    const u32 count = static_cast<u32>(lights.size());
    u32 dropped = 0xFFFFFFFFu;
    if (dropSun) {
        if (sunIn < count) {
            dropped = sunIn;
        } else {
            for (u32 i = 0; i < count; ++i) {
                if (lights[i].type == LIGHT_DIRECTIONAL) {
                    dropped = i;
                    break;
                }
            }
        }
    }
    u32 locals = 0;
    for (const GPULight& light : lights)
        if (light.type != LIGHT_DIRECTIONAL) ++locals;
    if (dropped == 0xFFFFFFFFu && locals <= limit) {
        sunOut = sunIn;
        return false;
    }
    sunOut = 0xFFFFFFFFu;
    for (u32 i = 0; i < count; ++i) {
        if (lights[i].type != LIGHT_DIRECTIONAL || i == dropped) continue;
        if (i == sunIn) sunOut = static_cast<u32>(out.size());
        out.push_back(lights[i]);
    }
    std::vector<std::pair<float, u32>> nearest; // (squared distance, list index): the pair order breaks ties by index
    nearest.reserve(locals);
    for (u32 i = 0; i < count; ++i) {
        if (lights[i].type == LIGHT_DIRECTIONAL || i == dropped) continue;
        const glm::vec3 d = glm::vec3(lights[i].position[0], lights[i].position[1], lights[i].position[2]) - camera;
        nearest.emplace_back(glm::dot(d, d), i);
    }
    std::sort(nearest.begin(), nearest.end());
    const size_t keep = std::min<size_t>(nearest.size(), limit);
    for (size_t k = 0; k < keep; ++k) {
        if (nearest[k].second == sunIn) sunOut = static_cast<u32>(out.size());
        out.push_back(lights[nearest[k].second]);
    }
    return true;
}

} // namespace phosphor
