#pragma once

// F17 ticket 35: the six motion blur scenes as typed functions of the scene time, and the bench class built from them.
// Every pose is a function of time so that the accumulation reference (ticket 09e) can render any sub-frame.

#include "core/types.h"
#include "scene/scene_builder.h"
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

namespace detail {

inline constexpr double kPi = 3.14159265358979323846;

inline glm::vec3 pickets_color(u32 i) { return (i % 2 == 0) ? glm::vec3(0.9f) : glm::vec3(0.1f); }

// Path (translation) of mover `index` at scene time t, in double precision, then narrowed once.
inline glm::vec3 moverPosition(Fixture f, u32 index, double t) {
    switch (f) {
    case Fixture::Object:
        return glm::vec3(float(-3.0 + 12.0 * t), index == 0 ? 1.5f : 2.85f, 0.0f);
    case Fixture::Spin:
        return glm::vec3(0.0f, 1.5f, 0.0f);
    case Fixture::Disocclusion:
        return glm::vec3(float(-6.0 + double(index) + 10.0 * t), 1.5f, -1.0f);
    default:
        return glm::vec3(0.0f);
    }
}

// Rotation of the movers about +Z at scene time t: only the spinning bar turns (12 degrees per frame).
inline float moverAngle(Fixture f, double t) {
    return f == Fixture::Spin ? float(4.0 * kPi * t) : 0.0f;
}

inline float cameraX(double t) {
    const double p = t - std::floor(t);
    return float(p < 0.5 ? -1.5 + 6.0 * p : 4.5 - 6.0 * p);
}

} // namespace detail

inline Light sceneLight() {
    return Light{glm::normalize(glm::vec3(-0.5f, -1.0f, -0.5f)), glm::vec3(1.0f, 0.95f, 0.9f), 3.0f};
}

inline const char *fixtureName(Fixture f) {
    switch (f) {
    case Fixture::Object: return "mb-object";
    case Fixture::Camera: return "mb-camera";
    case Fixture::Spin: return "mb-spin";
    case Fixture::Disocclusion: return "mb-disocclusion";
    case Fixture::Cut: return "mb-cut";
    case Fixture::Paused: return "mb-paused";
    }
    return "";
}

inline std::optional<Fixture> fixtureFromName(std::string_view name) {
    constexpr Fixture all[6] = {Fixture::Object, Fixture::Camera, Fixture::Spin,
                                Fixture::Disocclusion, Fixture::Cut, Fixture::Paused};
    for (Fixture f : all)
        if (name == fixtureName(f)) return f;
    return std::nullopt;
}

inline std::vector<Box> staticBoxes(Fixture f) {
    std::vector<Box> boxes;
    for (u32 i = 0; i < 17; ++i)
        boxes.push_back(Box{glm::vec3(-8.0f + float(i), 1.5f, -4.0f), glm::vec3(0.25f, 1.5f, 0.25f), detail::pickets_color(i)});
    boxes.push_back(Box{glm::vec3(0.0f, -0.05f, 0.0f), glm::vec3(20.0f, 0.05f, 20.0f), glm::vec3(0.4f)});
    if (f == Fixture::Camera || f == Fixture::Paused) {
        for (int x = -2; x <= 2; ++x)
            boxes.push_back(Box{glm::vec3(float(x), 0.75f, 1.0f), glm::vec3(0.15f, 0.75f, 0.15f), glm::vec3(0.2f, 0.5f, 0.9f)});
    } else if (f == Fixture::Disocclusion) {
        boxes.push_back(Box{glm::vec3(0.0f, 1.5f, 1.0f), glm::vec3(0.1f, 1.5f, 0.1f), glm::vec3(0.1f, 0.6f, 0.2f)});
    }
    return boxes;
}

inline u32 moverCount(Fixture f) {
    switch (f) {
    case Fixture::Object: return 2;
    case Fixture::Spin: return 1;
    case Fixture::Disocclusion: return 9;
    default: return 0;
    }
}

inline Box moverBox(Fixture f, u32 index) {
    if (index >= moverCount(f)) return Box{glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)};
    const glm::vec3 centre = detail::moverPosition(f, index, 0.0);
    switch (f) {
    case Fixture::Object:
        if (index == 0) return Box{centre, glm::vec3(0.5f), glm::vec3(1.0f, 0.3f, 0.1f)};
        return Box{centre, glm::vec3(0.02f, 0.02f, 0.002f), glm::vec3(1.0f)};
    case Fixture::Spin:
        return Box{centre, glm::vec3(1.0f, 0.1f, 0.05f), glm::vec3(1.0f, 0.9f, 0.2f)};
    case Fixture::Disocclusion:
        return Box{centre, glm::vec3(0.25f, 1.0f, 0.05f),
                   (index % 2 == 0) ? glm::vec3(0.9f, 0.2f, 0.2f) : glm::vec3(0.9f, 0.9f, 0.2f)};
    default:
        return Box{glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)};
    }
}

// Unit cube (side 1) -> box: the scale is TWICE the half extent.
inline glm::mat4 boxModel(const Box &box) {
    return glm::translate(glm::mat4(1.0f), box.centre) * glm::scale(glm::mat4(1.0f), 2.0f * box.halfExtent);
}

inline glm::mat4 moverTransform(Fixture f, u32 index, double t) {
    if (index >= moverCount(f)) return glm::mat4(1.0f);
    return glm::translate(glm::mat4(1.0f), detail::moverPosition(f, index, t)) *
           glm::rotate(glm::mat4(1.0f), detail::moverAngle(f, t), glm::vec3(0.0f, 0.0f, 1.0f)) *
           glm::scale(glm::mat4(1.0f), 2.0f * moverBox(f, index).halfExtent);
}

inline CameraPose cameraPose(Fixture f, double t, u64 updates) {
    const glm::vec3 defaultPosition(0.0f, 1.5f, 4.0f);
    switch (f) {
    case Fixture::Camera: {
        const glm::vec3 position(detail::cameraX(t), 1.5f, 4.0f);
        return CameraPose{position, position + glm::vec3(0.0f, 0.0f, -1.0f), false};
    }
    case Fixture::Paused: {
        const glm::vec3 position(-1.5f + 0.02f * float(updates), 1.5f, 4.0f);
        return CameraPose{position, position + glm::vec3(0.0f, 0.0f, -1.0f), false};
    }
    case Fixture::Cut: {
        const bool after = t >= kCutTime;
        const double yaw = (120.0 * t + (after ? 90.0 : 0.0)) * detail::kPi / 180.0;
        const glm::vec3 direction(float(std::sin(yaw)), 0.0f, float(-std::cos(yaw)));
        return CameraPose{defaultPosition, defaultPosition + direction, after && (t - kStep < kCutTime)};
    }
    default:
        return CameraPose{defaultPosition, glm::vec3(0.0f, 1.5f, 0.0f), false};
    }
}

// Largest distance (pixels) between a filter sample and the true arc at the end of the shutter interval.
inline double spinEndError(double radiusPx, double anglePerFrame, double shutter) {
    const double half = anglePerFrame / 2.0;
    const double sh = std::sin(half);
    const double radial = radiusPx * (shutter * sh * sh + 1.0 - std::cos(shutter * half));
    const double tangential = radiusPx * ((shutter / 2.0) * std::sin(anglePerFrame) - std::sin(shutter * half));
    return std::hypot(radial, tangential);
}

// A TestBench built from the functions above: one entity per box, one directional light, movers rewritten from the
// description at the accumulated scene time on every update.
class PostMotionFixtureBench final : public TestBench {
public:
    explicit PostMotionFixtureBench(Fixture f) : fixture_(f) {}

    void setup(ECS &ecs, GpuScene &gpuScene, TextureManager &textures) override {
        const MeshHandle cube = gpuScene.uploadMesh(ProceduralMeshes::generateCube(0.5f));
        const auto addBox = [&](const Box& box, bool isStatic, bool castsShadows) {
            const MaterialComponent material = withDefaultTextures(
                textures, {.baseColorFactor = glm::vec4(box.color, 1.0f), .metallicFactor = 0.0f, .roughnessFactor = 0.8f});
            return spawn(ecs, gpuScene, {.mesh = cube, .local = boxModel(box), .material = material,
                                         .castsShadows = castsShadows, .isStatic = isStatic});
        };
        const auto statics = staticBoxes(fixture_);
        for (u32 i = 0; i < statics.size(); ++i)
            addBox(statics[i], true, i != 17); // only the ground casts no shadow
        for (u32 i = 0; i < moverCount(fixture_); ++i)
            movers_.push_back(addBox(moverBox(fixture_, i), false, true));

        const Light light = sceneLight();
        const auto aim = glm::quatLookAt(light.direction, glm::vec3(0.0f, 1.0f, 0.0f));
        spawn(ecs, Trs{glm::vec3(5.0f, 10.0f, 5.0f), aim}.matrix(),
              LightComponent{.type = LightType::Directional, .color = light.color, .intensity = light.intensity});
    }

    BenchEvents update(const BenchStep& step, ECS& ecs) override {
        for (u32 i = 0; i < movers_.size(); ++i)
            setLocal(ecs, movers_[i], moverTransform(fixture_, i, step.now));
        return {};
    }

    [[nodiscard]] const char *getName() const override { return fixtureName(fixture_); }

    [[nodiscard]] CameraSetup getDefaultCamera() const override {
        CameraSetup cam{};
        cam.position = glm::vec3(0.0f, 1.5f, 4.0f);
        cam.target = glm::vec3(0.0f, 1.5f, 0.0f);
        cam.distance = 4.0f;
        cam.orbit = false;
        return cam;
    }

    std::optional<CameraShot> scriptedCamera(double t, u32 update) const override {
        const CameraPose pose = cameraPose(fixture_, t, update);
        // The engine compares consecutive shot indices, including the frame after the cut.
        const u32 shot = fixture_ == Fixture::Cut && t >= kCutTime ? 1u : 0u;
        return CameraShot{pose.position, pose.target, shot};
    }

private:
    Fixture fixture_;
    std::vector<EntityID> movers_;
};

} // namespace phosphor::post_motion
