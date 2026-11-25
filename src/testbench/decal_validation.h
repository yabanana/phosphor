#pragma once

#include "core/types.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "testbench/testbench.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

// F16.4 (ticket 37) decal bench (bench 2 with --material-scenario decal-mask-64 | decal-mask-near | decal-mask-behind |
// decal-mask-appear | cost-decals).  A bench class beside TransparencyValidation (ticket 04), not rows of it: its OIT tables, fixed
// camera and ten-name doctests are frozen (the 31a precedent).  Mirrored by the runner module of brief 37b.
//   decal-mask-64      floor 8 x 8 m (32 x 32 quads) at y = 0, lit, base colour 0.5, roughness 0.8; 64 decals k = 8 j + i on a 0.9 m
//                      grid, projecting down onto the floor; camera (0, 2.5, 4) -> (0, 0, 0); no light, environment 0.
//   decal-mask-near    one decal 4 x 4 x 4 m centred on the camera (rule 2 of ticket 36: every tile carries bit 0).
//   decal-mask-behind  one decal 1 x 1 x 1 m behind the camera (rule 1: no tile carries a bit; the pass still runs).
//   decal-mask-appear  `decal-mask-64`'s first decal, created by the 61st call of `update` (frame 60, frame-keyed; never again).
//   cost-decals        the budget room (floor, back wall, two side walls, a sun) and 64 decals of 1.0264 x 0.57735 m on the back wall
//                      covering 25 % of a 1920 x 1080 frame; `cost-decals/bg=1` is the same room without the decals.
//
// SOURCE ONLY / NOT VERIFIED on a device until the runner has captured the rigs.

/// One decal of a rig: the box (centre, size, rotation) and the component.
struct DecalRigDecal {
    glm::vec3      centre{0.0f};
    glm::vec3      size{1.0f};
    glm::quat      rotation{1.0f, 0.0f, 0.0f, 0.0f};
    DecalComponent component;
};

/// A scenario with its optional `/bg=1` field resolved.
struct DecalScenarioSpec {
    std::string      name;           // the full scenario string
    std::string_view base;           // one of the five names
    bool             bg = false;     // cost-decals/bg=1: no decal entities
    glm::vec3        cameraPosition{0.0f};
    glm::vec3        cameraTarget{0.0f};
    float            environment = 0.0f;
    bool             room = false;   // the cost rig's four planes and its sun
    bool             floor = false;  // the mask rigs' 8 x 8 m floor
    i32              appearAtUpdate = -1; // index of the `update` call that creates the decals (-1: they exist after setup)
    std::vector<DecalRigDecal> decals;    // in creation order
};

class DecalValidation final : public TestBench {
public:
    explicit DecalValidation(std::string scenario);
    /// The five names, plus `cost-decals/bg=1` (no other field, on no other rig).
    [[nodiscard]] static bool validScenario(std::string_view scenario);
    [[nodiscard]] static std::span<const std::string_view> scenarios();
    /// Declared constants of a scenario (throws std::invalid_argument when unknown).
    [[nodiscard]] static DecalScenarioSpec spec(std::string_view scenario);
    /// The environment the scenario declares: 0.5 for both cost-decals forms, else 0 (0 when unknown).
    [[nodiscard]] static float environmentRadiance(std::string_view scenario);

    void setup(ECS&, GpuScene&, TextureManager&) override;
    void update(float dt, ECS& ecs) override;
    void teardown(ECS&, GpuScene&) override;
    [[nodiscard]] const char* getName() const override { return name_.c_str(); }
    [[nodiscard]] const char* assetSource() const override { return "procedural-decal-validation-v1"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override;

    /// The decal entities that exist now (creation order).
    [[nodiscard]] std::span<const EntityID> decals() const { return decals_; }
    [[nodiscard]] const DecalScenarioSpec& scenarioSpec() const { return spec_; }

    /// The `update` call (0-based) that creates the decals of `decal-mask-appear`.
    static constexpr i32 AppearUpdate = 60;

private:
    void createDecals(ECS& ecs);

    std::string           scenario_, name_;
    DecalScenarioSpec     spec_;
    std::vector<EntityID> geometry_;
    std::vector<EntityID> decals_;
    EntityID              sun_ = INVALID_ENTITY;
    i32                   updates_ = 0;
    bool                  setUp_ = false;
};

} // namespace phosphor
