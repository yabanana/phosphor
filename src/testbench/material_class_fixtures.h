#pragma once

// Feature-class manifests of the fixture benches (renderer/material_class_manifest.h).  Portable and GPU-free: a bench is set
// up on an ECS and a SceneStore syncs it exactly like the engine does before the live materials are read.

#include "renderer/material_class_manifest.h"

#include <string>
#include <string_view>
#include <vector>

namespace phosphor::matclass {

/// The fixture families of the F15 benches: "material" (MaterialValidation::scenarios()), "transmission", "shadow" and "terrain".
[[nodiscard]] std::vector<std::string> fixtureFamilies();
/// Scenarios of a family, in declaration order.
[[nodiscard]] std::vector<std::string> fixtureScenarios(std::string_view family);
/// Sets the fixture bench up (throws std::invalid_argument for an unknown family or scenario), syncs a SceneStore and
/// returns its entry named "<family>:<scenario>".
[[nodiscard]] SceneEntry exportFixtureScene(std::string_view family, std::string_view scenario);
/// One manifest per family (scenes in declaration order).
[[nodiscard]] Manifest exportFixtureFamily(std::string_view family);

} // namespace phosphor::matclass
