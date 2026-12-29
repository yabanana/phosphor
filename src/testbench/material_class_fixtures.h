#pragma once

// Feature-class manifests of the fixture benches (renderer/material_class_manifest.h).  Portable and GPU-free: a
// bench is set up on an ECS and a SceneStore syncs it exactly like the engine does before the live materials are read.

#include "renderer/material_class_manifest.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor::matclass {

/// The fixture families: "material" (MaterialValidation::scenarios()), "transmission", "shadow" and "terrain".
[[nodiscard]] std::vector<std::string> fixtureFamilies();
/// Scenarios of a family, in declaration order (throws std::invalid_argument for an unknown family).
[[nodiscard]] std::span<const std::string_view> fixtureScenarios(std::string_view family);
/// One manifest per family: an entry named "<family>:<scenario>" for each of its scenarios, in the same order.
[[nodiscard]] Manifest exportFixtureFamily(std::string_view family);

} // namespace phosphor::matclass
