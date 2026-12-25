#pragma once

#include "testbench/testbench.h"
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {
// F10/F12 analytic scene corpus. SOURCE ONLY / NON VERIFIED: these are test
// fixtures, not GPU references or acceptance evidence. World units = metres,
// linear material/emission values; no external assets. The alpha-mip fixture
// uploads a deterministic procedural texture with an analytically distinct mip1.
// Root registers this subclass for --lighting-scene SCENARIO with bench6.
class LightingValidation final : public TestBench {
public:
    explicit LightingValidation(std::string_view scenario);
    [[nodiscard]] static bool validScenario(std::string_view scenario);
    [[nodiscard]] static std::vector<std::string_view> scenarios();

    void setup(ECS&, GpuScene&, TextureManager&) override;
    void update(float dt, ECS&) override;
    [[nodiscard]] const char* getName() const override { return name_.c_str(); }
    [[nodiscard]] const char* assetSource() const override { return "procedural-lighting-validation-v1"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override;
    bool scriptedCamera(double time, glm::vec3& position, glm::vec3& target, bool& cut) const override;

    [[nodiscard]] double elapsedSeconds() const { return time_; }
    [[nodiscard]] EntityID emissivePanel() const { return panel_; }
    [[nodiscard]] EntityID sun() const { return sun_; }
    [[nodiscard]] EntityID movingCaster() const { return mover_; }
    [[nodiscard]] EntityID thinWall() const { return thinWall_; }
    [[nodiscard]] EntityID embeddedSolid() const { return embeddedSolid_; }
    [[nodiscard]] EntityID alphaReceiver() const { return alphaReceiver_; }

    // The root runner MUST explicitly select/inspect a probe at this anchor;
    // an automatically fitted DDGI grid is not guaranteed to contain it.
    [[nodiscard]] glm::vec3 embeddedProbeAnchor() const { return {0.9f, 1.0f, -0.8f}; }
    // update() runs before render frame0. Only positive-dt updates count.
    static constexpr u32 EmissiveStepFrame = 256;
    static constexpr float ThinWallThickness = 0.01f;
    static constexpr float NominalSunAngularRadius = 0.00465f;
    static constexpr float SceneUnitsInMetres = 1.0f;
    static constexpr u32 AlphaTextureSide = 256;
    static constexpr float AlphaMipCutoff = 0.75f;

private:
    struct Builder; // the scene under construction and its two meshes
    struct Scene;   // a scenario: its name, builder, camera and motion
    static std::span<const Scene> scenes();
    static const Scene& sceneNamed(std::string_view name);

    void cornell(const Builder&);
    void thinWalls(const Builder&);
    void movablePanel(const Builder&);
    void disocclusion(const Builder&);
    void polarPanel(const Builder&, const glm::quat& turn);
    void polarPanelZ(const Builder&);
    void polarPanelX(const Builder&);
    void motionRest(const Builder&);
    void offscreenCaster(const Builder&);
    void shadowPenumbra(const Builder&);
    void alphaMipShadow(const Builder&);
    void shadowBias(const Builder&);
    void sunlitBoxes(const Builder&);

    float phase() const;
    void stepEmission(ECS&);
    void moveSun(ECS&);
    void movePanel(ECS&);
    void moveRestingBox(ECS&);
    void moveOccluder(ECS&);

    const Scene& scene_;
    std::string name_;
    EntityID panel_ = INVALID_ENTITY, sun_ = INVALID_ENTITY, mover_ = INVALID_ENTITY;
    EntityID alphaReceiver_ = INVALID_ENTITY;
    EntityID thinWall_ = INVALID_ENTITY, embeddedSolid_ = INVALID_ENTITY;
    double time_ = 0;
    mutable u32 cameraSegment_ = ~0u;
    u64 positiveStepUpdates_ = 0;
};

} // namespace phosphor
