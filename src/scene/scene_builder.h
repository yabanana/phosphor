#pragma once

#include "renderer/gpu_scene.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"

#include <concepts>
#include <stdexcept>
#include <variant>

namespace phosphor {

// A material of GpuScene's library (GpuScene::addMaterial).
struct LibraryMaterial {
    u32 index = 0;
};

struct MeshObject {
    MeshHandle mesh  = INVALID_MESH_HANDLE;
    glm::mat4  local{1.0f};
    std::variant<MaterialComponent, LibraryMaterial> material; // the entity's own, or a shared one
    bool castsShadows = true;
    bool isStatic     = false;
};

inline MeshHandle addMesh(GpuScene& scene, const MeshData& mesh) {
    return scene.uploadMesh(mesh.positions, mesh.normals, mesh.tangents, mesh.uvs, mesh.indices);
}

// A material that samples the 1x1 default textures: the scene must have called TextureManager::createDefaultTextures.
inline MaterialComponent defaultTexturedMaterial(const TextureManager& textures, const glm::vec4& baseColor, float metallic,
                                                 float roughness) {
    return {.baseColorFactor           = baseColor,
            .metallicFactor            = metallic,
            .roughnessFactor           = roughness,
            .baseColorTexIndex         = textures.getDefaultWhite(),
            .normalTexIndex            = textures.getDefaultNormal(),
            .metallicRoughnessTexIndex = textures.getDefaultMR()};
}

// Creates a visible instance.  Throws std::invalid_argument, creating nothing, when the mesh or the library material is not in `scene`.
inline EntityID spawn(ECS& ecs, const GpuScene& scene, MeshObject object) {
    if (object.mesh >= scene.getMeshCount()) {
        throw std::invalid_argument("spawn: unknown mesh; upload it with addMesh first");
    }
    const LibraryMaterial* shared = std::get_if<LibraryMaterial>(&object.material);
    if (shared && shared->index >= scene.materials().size()) {
        throw std::invalid_argument("spawn: unknown library material; add it with GpuScene::addMaterial first");
    }

    MeshInstanceComponent instance{.meshHandle = object.mesh};
    instance.setVisible(true);
    instance.setCastsShadows(object.castsShadows);
    instance.setStatic(object.isStatic);
    if (shared) instance.materialIndex = shared->index;

    const EntityID entity = ecs.createEntity();
    ecs.addComponent(entity, TransformComponent{object.local});
    ecs.addComponent(entity, std::move(instance));
    if (!shared) ecs.addComponent(entity, std::move(std::get<MaterialComponent>(object.material)));
    return entity;
}

template <typename T>
    requires std::same_as<T, LightComponent> || std::same_as<T, DecalComponent> || std::same_as<T, ParticleEmitterComponent>
EntityID spawn(ECS& ecs, const glm::mat4& local, T component) {
    const EntityID entity = ecs.createEntity();
    ecs.addComponent(entity, TransformComponent{local});
    ecs.addComponent(entity, std::move(component));
    return entity;
}

inline void setLocal(ECS& ecs, EntityID entity, const glm::mat4& local) {
    ecs.getComponent<TransformComponent>(entity).worldMatrix = local;
}

} // namespace phosphor
