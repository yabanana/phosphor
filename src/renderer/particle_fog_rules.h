#pragma once
// F16 ticket 35b: INERT STUB of the portable rules of the particle soft fade (the red step of brief 35b): the declarations of item 2 with
// bodies that decide nothing.  Replaced by the real text in the portable step.
#include "scene/components.h"
#include "scene/ecs.h"

#include <span>

namespace phosphor {

[[nodiscard]] inline bool particleSceneSoft(const ECS&) { return false; }

[[nodiscard]] constexpr bool particleSoftReady(bool, bool) { return true; }

} // namespace phosphor
