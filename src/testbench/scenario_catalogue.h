#pragma once

#include "core/types.h"

#include <string_view>

namespace phosphor {

enum class ScenarioFamily : u8 {
    None, Terrain, Chess, Transmission, Transparency, Particle, Decal, TransmissiveShadow, GlassReceiver, Material,
};

// What a --material-scenario name means.
struct ScenarioFacts {
    ScenarioFamily family = ScenarioFamily::None; // None: unknown name
    float environment = 0.0f;                     // radiance of the declared isotropic environment
    bool toggles = false;                         // the rig declares a --material-toggle-every target
    bool specularGrid = false;                    // --material-toggle-every edits the grid
};

[[nodiscard]] ScenarioFacts materialScenario(std::string_view name);

} // namespace phosphor
