#include "testbench/bench_run.h"
#include "options/launch_options.h"
#include "renderer/atmosphere.h"
#include "renderer/scene_store.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace phosphor {
namespace {

void aim(Camera& camera, const CameraSetup& setup) {
    auto dir = setup.target - setup.position;
    dir = glm::length(dir) > 1e-4f ? glm::normalize(dir) : glm::vec3(0, 0, -1);
    if (setup.orbit) {
        camera.setOrbit(setup.target, setup.distance);
        dir = -dir; // Orbit angles point from the target to the eye.
    } else {
        camera.setPosition(setup.position);
    }
    camera.setYawPitch(glm::degrees(std::atan2(dir.z, dir.x)), glm::degrees(std::asin(dir.y)));
}

CameraShot temporalShot(const TestBench& bench, TestBenchType type, double time) {
    auto base = bench.getDefaultCamera();
    if (type == TestBenchType::SceneViewer) {
        base.position = {-8, 2.2f, 0};
        base.target = {8, 2.2f, 0};
    } else if (base.orbit) {
        base.position = base.target + glm::vec3(0, 2, base.distance);
    }
    const auto phase = static_cast<u32>(time / 2.0);
    if (phase == 0) {
        base.position.x += float(time) * 1.2f;
    } else if (phase == 1) {
        base.position += glm::vec3(3, 0.8f, 2);
        base.position.z += float(time - 2) * 0.7f;
    } else if (phase == 2) {
        base.position += glm::vec3(-2, 0, 1);
        base.target += glm::vec3(std::sin(float(time) * 5) * 2, 0, 0);
    } else {
        base.position.x += float(8 - time) * 0.8f;
    }
    return {base.position, base.target, phase};
}

void aimFixture(Camera& camera, const CameraSetup& base, const LaunchOptions& o, const BenchStep& step) {
    auto dir = base.target - base.position;
    dir = glm::length(dir) > 1e-6f ? glm::normalize(dir) : glm::vec3(0, 0, -1);
    double yaw = std::atan2(double(dir.z), double(dir.x));
    double pitch = std::asin(std::clamp(double(dir.y), -1.0, 1.0));
    if (o.cameraAimSun) {
        DayNightSettings settings;
        settings.dayLengthSeconds = o.atmoDayLength;
        settings.startDayFraction = double(o.atmoStartHour) / 24;
        const double seconds = atmosphereClockSeconds(step.now, step.frame, o.atmoDayLength, o.timeJumpEveryN, o.atmoFreezeClock);
        const auto sun = DayNightClock(settings).sample(seconds).sunDirection;
        yaw = std::atan2(sun.z, sun.x);
        pitch = std::asin(std::clamp(sun.y, -1.0, 1.0)) + glm::radians(double(*o.cameraAimSun));
    } else if (o.cameraPitch) {
        pitch = glm::radians(double(*o.cameraPitch));
    }
    yaw += glm::radians(double(o.cameraYawRate)) * step.now;
    camera.setPosition(base.position);
    camera.setYawPitch(float(glm::degrees(yaw)), float(glm::degrees(std::clamp(pitch, -glm::radians(85.0), glm::radians(85.0)))));
}

} // namespace

BenchRun::BenchRun(TestBenchType type, const LaunchOptions& o, float aspect)
    : options_(o), type_(type), camera_(glm::radians(60.0f), aspect, 0.05f) {
    bench_ = createTestBench(type, {.scenePath = o.scenePath,
                                    .terrainTexturesPath = o.terrainTexturesPath,
                                    .materialOverridesPath = o.materialOverridesPath,
                                    .corpusRig = {o.corpusRig, o.corpusYaw, o.corpusPitch, aspect},
                                    .lightingScenario = o.lightingScene,
                                    .reflectionScenario = o.reflectionScene,
                                    .materialScenario = o.materialScene,
                                    .materialMotion = o.materialMotion,
                                    .transmissionMotion = o.transmissionMotion,
                                    .materialToggleEvery = o.materialToggleEvery,
                                    .runUpdates = o.benchmark() ? o.warmup + o.frames : 0u,
                                    .oitOrder = o.debugOitOrder,
                                    .localLightCount = o.localLightCount,
                                    .areaLights = o.areaLights,
                                    .stationaryLights = o.stationaryLights,
                                    .million = o.million,
                                    .cullingScript = o.cullingScript});
}

void BenchRun::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    bench_->setup(ecs, scene, textures);
    const auto base = bench_->getDefaultCamera();
    orbit_ = base.orbit;
    aim(camera_, base);
}

BenchRun::Step BenchRun::advance(const Input& input, float measuredDt, u32 presented, float aspect) {
    // A reference cycle samples a single scene time. A lost first sample still advances the simulation.
    const bool first = presented % options_.settledReference == 0;
    float dt = options_.fixedTimestep ? 1.0f / 60.0f : measuredDt;
    if (!first) dt = 0;
    BenchStep step{.update = updates_, .before = time_, .now = time_ + dt, .dt = dt, .frame = presented};
    const auto shot = options_.temporalScript ? temporalShot(*bench_, type_, std::fmod(step.now, 8.0))
                                               : bench_->scriptedCamera(step.now, step.update);
    bool cut = false;
    if (shot) {
        // The global script starts in phase zero. A bench's first shot establishes its own starting point.
        cut = (options_.temporalScript || step.update > 0) && lastShot_ != shot->index;
        lastShot_ = shot->index;
        aim(camera_, {.position = shot->position, .target = shot->target});
        orbit_ = false;
    } else if (orbit_) {
        camera_.updateOrbit(input);
    } else {
        camera_.updateFPS(input, dt);
    }
    if (options_.cameraPitch || options_.cameraYawRate != 0 || options_.cameraAimSun) {
        if (shot) throw std::invalid_argument("F14 camera controls require a non-scripted fixture camera");
        aimFixture(camera_, bench_->getDefaultCamera(), options_, step);
        orbit_ = false;
    }
    camera_.setAspect(aspect);
    ++updates_;
    time_ = step.now;
    return {step, cut, first && options_.settledReference > 1};
}

BenchEvents BenchRun::update(BenchStep step, ECS& ecs, const SceneStore& store, u64 particleStep) {
    step.particleStep = particleStep;
    step.heldEdits = store.heldEditCount();
    step.routedInstances = store.rasterTransportInstances();
    step.featureUnion = store.pipelineFeatureUnion();
    return bench_->update(step, ecs);
}

const Camera& BenchRun::renderCamera() {
    if (!options_.planetCameraHeight) return camera_;
    auto position = camera_.getPosition();
    position.y = float(double(*options_.planetCameraHeight) + double(options_.cameraClimb) * time_);
    camera_.setPosition(position);
    return camera_;
}

} // namespace phosphor
