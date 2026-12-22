#pragma once

// The feature-class manifest entry of a live scene (renderer/material_class_manifest.h): the feature
// masks of the materials the persistent SceneStore holds.

#include "renderer/material_class_manifest.h"
#include "renderer/scene_store.h"

#include <string>

namespace phosphor::matclass {

/// The entry of a scene held by `store` (every live material is one class member).
[[nodiscard]] SceneEntry entryFromStore(std::string name, std::string family, const SceneStore& store);

} // namespace phosphor::matclass
