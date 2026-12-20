#pragma once

// F17 ticket 35: the six motion blur scenes as typed functions of the scene time, and the bench class built from them.
// Every pose is a function of time so that the accumulation reference (ticket 09e) can render any sub-frame.

#include "core/types.h"
#include "renderer/gpu_scene.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"
#include "testbench/testbench.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cmath>
#include <optional>
#include <string_view>
#include <vector>

namespace phosphor::post_motion {

enum class Fixture : u8 { Object, Camera, Spin, Disocclusion, Cut, Paused };
struct Box        { glm::vec3 centre, halfExtent, color; };
struct CameraPose { glm::vec3 position, target; bool cut; };
struct Light      { glm::vec3 direction, color; float intensity; };
inline constexpr u32 kWidth = 1280, kHeight = 720;
inline constexpr float kFovYDegrees = 60.0f;
inline constexpr double kStep = 1.0 / 60.0;
inline constexpr double kCutTime = 12.5 / 60.0;

inline Light sceneLight() { return Light{glm::vec3(0.0f), glm::vec3(0.0f), 0.0f}; }
inline const char *fixtureName(Fixture f) { (void)f; return ""; }
inline std::optional<Fixture> fixtureFromName(std::string_view name) { (void)name; return std::nullopt; }
inline std::vector<Box> staticBoxes(Fixture f) { (void)f; return {}; }
inline u32 moverCount(Fixture f) { (void)f; return 0; }
inline Box moverBox(Fixture f, u32 index) { (void)f; (void)index; return Box{glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)}; }
inline glm::mat4 boxModel(const Box &box) { (void)box; return glm::mat4(1.0f); }
inline glm::mat4 moverTransform(Fixture f, u32 index, double t) { (void)f; (void)index; (void)t; return glm::mat4(1.0f); }
inline CameraPose cameraPose(Fixture f, double t, u64 updates) {
    (void)f; (void)t; (void)updates;
    return CameraPose{glm::vec3(0.0f), glm::vec3(0.0f), false};
}
inline double spinEndError(double radiusPx, double anglePerFrame, double shutter) {
    (void)radiusPx; (void)anglePerFrame; (void)shutter;
    return -1.0;
}
class PostMotionFixtureBench;

} // namespace phosphor::post_motion
