#pragma once

#include "core/types.h"

#include <string>
#include <vector>

namespace phosphor {

class ECS;
class GpuScene;
class TextureManager;

/// Whether the KHR_lights_punctual lights of a file become entities.
enum class PunctualLights { Import, Ignore };

/// Adds the default scene of a glTF 2.0 file (.gltf or .glb) to `gpuScene`, `textures` and `ecs`, and returns its entities:
/// one per drawn primitive and per light.  Any error refuses the file: std::runtime_error with the path and the reason, and
/// no entity of the file is left.  What it had added to `gpuScene` stays until GpuScene::clear(), its textures as long as
/// `textures`.
std::vector<EntityID> loadGltf(const std::string& path, GpuScene& gpuScene, TextureManager& textures, ECS& ecs,
                               PunctualLights lights = PunctualLights::Import);

} // namespace phosphor
