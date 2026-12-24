#include "testbench/scene_viewer.h"
#include "scene/gltf_loader.h"
#include "scene/scene_builder.h"
#include "renderer/material_description_io.h"
#include "core/log.h"

#include <cmath>
#include <filesystem>
#include <limits>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace phosphor {

void SceneViewer::setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    textures.createDefaultTextures();

    // Try to load known glTF assets in order of preference
    static const char* kAssetPaths[] = {
        "assets/Sponza.gltf",
        "assets/sponza/Sponza.gltf",
        "assets/DamagedHelmet.glb",
        "assets/damaged_helmet/DamagedHelmet.glb",
        "assets/FlightHelmet.gltf",
    };

    const auto load = [&](const std::string &path) {
        LOG_INFO("SceneViewer: loading '%s'...", path.c_str());
        // A declared rig (--corpus-rig) lights every model with the same sun: the file's own punctual lights are not imported.
        loadGltf(path, gpuScene, textures, ecs, rig_.enabled ? PunctualLights::Ignore : PunctualLights::Import);
        loadedPath_ = path;
        LOG_INFO("SceneViewer: loaded '%s' successfully", path.c_str());
    };
    if (!scenePath_.empty()) {
        if (scenePath_ != "procedural") load(scenePath_);
    } else {
        for (const char *path : kAssetPaths) {
            if (!std::filesystem::exists(path)) continue;
            try {
                load(path);
                break;
            } catch (const std::exception &refusal) {
                LOG_ERROR("%s", refusal.what());
                gpuScene.clear(); // or findMaterial would answer with a material of the refused file
            }
        }
    }

    // F15.1 (ticket 05): --material-overrides edits the loaded materials before the
    // scene store mirrors the library, so the edited records are the scene's first
    // upload (later edits go through the same setMaterialDescription path as deltas).
    if (!materialOverridesPath_.empty()) {
        if (loadedPath_.empty())
            throw std::runtime_error("--material-overrides needs a loaded glTF scene: " + materialOverridesPath_);
        std::ifstream file(materialOverridesPath_, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot read material overrides " + materialOverridesPath_);
        std::stringstream json;
        json << file.rdbuf();
        // Texture paths in the file are relative to its directory.
        const std::filesystem::path dir = std::filesystem::path(materialOverridesPath_).parent_path();
        const TexturePathResolver resolve = [&](const std::string& path, bool sRGB) {
            return textures.loadTexture((dir / path).string(), sRGB);
        };
        std::string error;
        const u64 before = gpuScene.materialEditVersion();
        if (!applyMaterialOverridesToScene(json.str(), gpuScene, resolve, error))
            throw std::runtime_error("material overrides " + materialOverridesPath_ + ": " + error);
        LOG_INFO("SceneViewer: applied material overrides '%s' (%llu material edits)", materialOverridesPath_.c_str(),
                 static_cast<unsigned long long>(gpuScene.materialEditVersion() - before));
    }

    if (loadedPath_.empty()) {
        LOG_INFO("SceneViewer: no glTF assets found, creating procedural fallback");
        setupProceduralFallback(ecs, gpuScene, textures);
    }

    // F15.3 (ticket 22): --corpus-rig frames the loaded model from its world bounds (the mesh-local boxes through each instance's world
    // matrix) and replaces the default sun by the declared one (testbench/corpus_rig.h).
    if (rig_.enabled) {
        glm::vec3 minimum(std::numeric_limits<float>::max()), maximum(std::numeric_limits<float>::lowest());
        const auto& bounds = gpuScene.meshLocalBounds();
        const ECS& world = ecs;
        const auto& instances = world.getArray<MeshInstanceComponent>();
        for (u32 i = 0; i < instances.size(); ++i) {
            const MeshLocalBounds& box = bounds[instances.data()[i].meshHandle];
            const glm::mat4& local = world.getComponent<TransformComponent>(instances.entities()[i]).worldMatrix;
            for (u32 corner = 0; corner < 8; ++corner) {
                const glm::vec3 point = glm::vec3(local * glm::vec4((corner & 1) ? box.maximum.x : box.minimum.x,
                                                                    (corner & 2) ? box.maximum.y : box.minimum.y,
                                                                    (corner & 4) ? box.maximum.z : box.minimum.z, 1.0f));
                minimum = glm::min(minimum, point);
                maximum = glm::max(maximum, point);
            }
        }
        constexpr float fovY = glm::radians(60.0f); // the engine camera's (Engine::init)
        rigView_ = frameCorpusRig(minimum, maximum, rig_.yawDegrees, rig_.pitchDegrees, fovY, rig_.aspect);
        LOG_INFO("CORPUS_RIG: %u instances, bounds min (%.4f %.4f %.4f) max (%.4f %.4f %.4f), camera distance %.4f", instances.size(), minimum.x, minimum.y,
                 minimum.z, maximum.x, maximum.y, maximum.z, rigView_.distance);
    }

    // --- Directional light ---
    // A file that brought its own KHR_lights_punctual lights is lit by them, not by the default sun.
    if (std::as_const(ecs).getArray<LightComponent>().size() > 0) return;
    const glm::vec3 travel = rig_.enabled ? -rigView_.towardSun : glm::normalize(glm::vec3(-0.4f, -1.0f, -0.4f));
    const glm::vec3 up = std::abs(travel.y) > 0.999f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    spawn(ecs, Trs{{10.0f, 20.0f, 10.0f}, glm::quatLookAt(travel, up)}.matrix(),
          LightComponent{.color     = rig_.enabled ? glm::vec3(1.0f) : glm::vec3(1.0f, 0.96f, 0.92f),
                         .intensity = rig_.enabled ? CorpusRig::sunIrradiance : 5.0f});
}

void SceneViewer::update([[maybe_unused]] float dt, [[maybe_unused]] ECS& ecs) {
    // Static scene, no animations
}

CameraSetup SceneViewer::getDefaultCamera() const {
    CameraSetup cam{};
    if (loadedPath_.empty()) {
        // Procedural fallback
        cam.position = glm::vec3(0.0f, 4.0f, 10.0f);
        cam.target   = glm::vec3(0.0f, 1.0f, 0.0f);
        cam.distance = 10.0f;
        cam.orbit    = false;
    } else if (rig_.enabled) {
        cam.position = rigView_.position;
        cam.target   = rigView_.target;
        cam.distance = rigView_.distance;
        cam.orbit    = false;
    } else {
        // Sponza-style interior
        cam.position = glm::vec3(0.0f, 3.0f, 0.0f);
        cam.target   = glm::vec3(0.0f, 3.0f, -5.0f);
        cam.distance = 10.0f;
        cam.orbit    = false;
    }
    return cam;
}

void SceneViewer::setupProceduralFallback(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) {
    const MeshHandle cube   = addMesh(gpuScene, ProceduralMeshes::generateCube(1.0f));
    const MeshHandle sphere = addMesh(gpuScene, ProceduralMeshes::generateSphere(0.8f, 32, 16));
    const MeshHandle ground = addMesh(gpuScene, ProceduralMeshes::generatePlane(30.0f, 30.0f, 1, 1));

    spawn(ecs, gpuScene, {.mesh         = ground,
                          .material     = withDefaultTextures(textures, {.baseColorFactor = {0.5f, 0.5f, 0.5f, 1.0f},
                                                                         .roughnessFactor = 0.9f}),
                          .castsShadows = false,
                          .isStatic     = true});

    const auto place = [&](MeshHandle mesh, glm::vec3 position, glm::vec3 color, float metallic, float roughness) {
        spawn(ecs, gpuScene, {.mesh     = mesh,
                              .local    = Trs{.position = position}.matrix(),
                              .material = withDefaultTextures(textures, {.baseColorFactor = glm::vec4(color, 1.0f),
                                                                         .metallicFactor  = metallic,
                                                                         .roughnessFactor = roughness})});
    };
    place(cube, {-3.0f, 1.0f, 0.0f}, {0.8f, 0.2f, 0.2f}, 0.1f, 0.5f);
    place(cube, {0.0f, 1.0f, -3.0f}, {0.2f, 0.8f, 0.2f}, 0.1f, 0.5f);
    place(cube, {3.0f, 1.5f, 0.0f}, {0.2f, 0.2f, 0.8f}, 0.1f, 0.5f);
    place(sphere, {-1.5f, 0.8f, 3.0f}, {0.9f, 0.85f, 0.7f}, 1.0f, 0.2f);
    place(sphere, {1.5f, 0.8f, 3.0f}, {0.9f, 0.85f, 0.7f}, 1.0f, 0.6f);
}

} // namespace phosphor
