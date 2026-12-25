#pragma once
#include "testbench/testbench.h"
#include <span>
#include <string_view>
#include <vector>

namespace phosphor {
// F13 analytic corpus, WRITTEN / NON VERIFIED. Root registers this subclass
// for --reflection-scene NAME on bench6. All distances are WORLD metres; RGB
// factors/emission are linear. Every mesh is visible AND casts shadows so the
// independent reference does not silently change ray-role semantics.
class ReflectionValidation final : public TestBench {
public:
    explicit ReflectionValidation(std::string_view scenario);
    static bool validScenario(std::string_view);
    static std::vector<std::string_view> scenarios();
    void setup(ECS&,GpuScene&,TextureManager&) override;
    void update(float dt,ECS&) override;
    const char* getName()const override{return name_.c_str();}
    const char* assetSource()const override{return "procedural-reflection-validation-v1";}
    CameraSetup getDefaultCamera()const override;
    bool scriptedCamera(double time,glm::vec3& position,glm::vec3& target,bool& cut)const override;
    std::span<const EntityID> roughnessSurfaces()const{return roughness_;}
    EntityID mirror()const{return mirror_;}
    EntityID emissivePanel()const{return panel_;}
    EntityID sun()const{return sun_;}
    EntityID occluder()const{return occluder_;}
    double elapsedSeconds()const{return time_;}
    bool aoTemporalControl()const;
    u64 aoTemporalOrdinal()const{return positiveUpdates_?positiveUpdates_-1:0;}
    float aoTemporalWallX()const{return aoTemporalOrdinal()<AOWallStep?.8f:8.f;}
    static constexpr u64 AOWallStep=32;
    static constexpr float AOTemporalRadius=2;
    static constexpr float UnitsInMetres=1.0f;
    static constexpr float MirrorPlaneZ=0.0f;
    static constexpr double LightStepSeconds=2.0,CameraCutSeconds=4.0,ScriptPeriodSeconds=8.0;
private:
    struct Builder; // the scene under construction and its meshes
    struct Scene;   // a scenario: its name, builder, camera and motion
    static std::span<const Scene> scenes();
    static const Scene& sceneNamed(std::string_view name);

    void mirrorAndEmitter(const Builder&,bool staticEmitter);
    void mirrorRoom(const Builder&);
    void roughnessRow(const Builder&);
    void aoCavity(const Builder&);
    void probeParallax(const Builder&);
    void movingLight(const Builder&);
    void disocclusion(const Builder&);
    void wideEmission(const Builder&);
    void aoTemporalWall(const Builder&);
    void specularEnvironment(const Builder&);
    void fogDepths(const Builder&);
    void roughEmitter(const Builder&);
    void probeBox(const Builder&);
    void coatEmitter(const Builder&);

    void stepWall(ECS&);
    void moveLight(ECS&);
    void moveOccluder(ECS&);

    const Scene& scene_;
    std::string name_;
    std::vector<EntityID> roughness_;
    EntityID mirror_=INVALID_ENTITY,panel_=INVALID_ENTITY,sun_=INVALID_ENTITY,occluder_=INVALID_ENTITY;
    double time_=0;u32 lightStep_=0;u64 positiveUpdates_=0;
    mutable u32 cameraSegment_=~0u;
};
} // namespace phosphor
