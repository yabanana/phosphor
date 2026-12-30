#include "testbench/bench_run.h"
#include "core/input.h"
#include "null_texture_manager.h"
#include "options/launch_options.h"
#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"
#include <doctest/doctest.h>
#include <cmath>

using namespace phosphor;

TEST_CASE("bench run: submitted and simulated frames have different clocks") {
    LaunchOptions options;
    options.cullingScript = true;
    BenchRun run(TestBenchType::CullingViz, options, 1);
    Input input;
    const auto first = run.advance(input, 5.75f, 0, 1);
    CHECK_FALSE(first.cameraCut);
    CHECK(first.simulation.update == 0);
    CHECK(first.simulation.before == 0);
    CHECK(first.simulation.now == 5.75);
    CHECK(run.camera().getPosition().z == -22);
    const auto lost = run.advance(input, 0.25f, 1, 2);
    CHECK(lost.cameraCut);
    CHECK(run.camera().getPosition().x == 300);
    const auto retry = run.advance(input, 0, 1, 2);
    CHECK_FALSE(retry.cameraCut);
    CHECK(retry.simulation.update == 2);
    CHECK(retry.simulation.frame == 1);
    CHECK(retry.simulation.now == 6);
    CHECK(retry.simulation.dt == 0);
    CHECK(run.camera().getProjection()[0][0] * 2 == run.camera().getProjection()[1][1]);
}

TEST_CASE("bench run: temporal script wins and wraps at eight seconds") {
    LaunchOptions options;
    options.temporalScript = options.cullingScript = true;
    BenchRun run(TestBenchType::SceneViewer, options, 1);
    Input input;
    CHECK_FALSE(run.advance(input, 1, 0, 1).cameraCut);
    CHECK(run.camera().getPosition().x == doctest::Approx(-6.8));
    CHECK(run.advance(input, 1, 1, 1).cameraCut);
    CHECK(run.camera().getPosition().x == -5);
    CHECK(run.advance(input, 2, 2, 1).cameraCut);
    CHECK(run.camera().getPosition().x == -10);
    CHECK(run.advance(input, 2, 3, 1).cameraCut);
    CHECK(run.camera().getPosition().x == doctest::Approx(-6.4));
    CHECK(run.advance(input, 2, 4, 1).cameraCut);
    CHECK(run.camera().getPosition().x == -8);
}

TEST_CASE("bench run: scripted cameras reject the fixture overrides") {
    LaunchOptions options;
    options.cullingScript = true;
    options.cameraPitch = 15;
    BenchRun run(TestBenchType::CullingViz, options, 1);
    CHECK_THROWS_WITH_AS((void)run.advance(Input{}, 1, 0, 1), "F14 camera controls require a non-scripted fixture camera",
                         std::invalid_argument);
}

TEST_CASE("bench run: the camera and the ECS consume the same simulated step") {
    LaunchOptions options;
    options.planetCameraHeight = 20;
    options.cameraClimb = 3;
    ECS ecs;
    GpuScene scene;
    SceneStore store;
    test::NullTextureManager textures;
    BenchRun run(TestBenchType::TorusDemo, options, 1);
    run.setup(ecs, scene, textures);
    store.sync(ecs, scene);
    ecs.endFrame();
    const auto next = run.advance(Input{}, 0.5f, 0, 1);
    CHECK(glm::length(run.camera().getPosition()) == doctest::Approx(5.5));
    CHECK(glm::dot(glm::normalize(run.camera().getPosition()), run.camera().getFront()) == doctest::Approx(-1));
    const auto events = run.update(next.simulation, ecs, store, 0);
    CHECK_FALSE(events.toggled);
    store.sync(ecs, scene);
    CHECK(store.stats().hasGpuWork());
    CHECK(store.verifyAgainstEcs(ecs, scene).empty());
    CHECK(run.renderCamera().getPosition().y == 21.5f);
}

TEST_CASE("bench run: the first temporal phase can cut but the first bench shot cannot") {
    Input input;
    LaunchOptions options;
    options.cullingScript = true;
    BenchRun bench(TestBenchType::CullingViz, options, 1);
    CHECK_FALSE(bench.advance(input, 6, 0, 1).cameraCut);
    LaunchOptions global;
    global.temporalScript = true;
    BenchRun temporal(TestBenchType::TorusDemo, global, 1);
    CHECK(temporal.advance(input, 2, 0, 1).cameraCut);
    CHECK_FALSE(temporal.advance(input, 0, 0, 1).cameraCut);
}

TEST_CASE("bench run: fixture angles use elapsed time and clamp at 85 degrees") {
    LaunchOptions options;
    options.cameraPitch = 90;
    options.cameraYawRate = 10;
    BenchRun run(TestBenchType::TorusDemo, options, 1);
    (void)run.advance(Input{}, 1, 0, 1);
    const auto before = run.camera().getFront();
    (void)run.advance(Input{}, 0, 0, 1);
    CHECK(run.camera().getFront() == before);
    CHECK(before.y == doctest::Approx(std::sin(glm::radians(85.0f))));
    (void)run.advance(Input{}, 1, 1, 1);
    CHECK(run.camera().getFront().x != before.x);
}

TEST_CASE("bench run: a reference cycle freezes time, not update numbers") {
    LaunchOptions options;
    options.settledReference = 3;
    options.fixedTimestep = true;
    BenchRun run(TestBenchType::TorusDemo, options, 1);
    const auto lost = run.advance(Input{}, 1, 0, 1);
    const auto first = run.advance(Input{}, 2, 0, 1);
    const auto held = run.advance(Input{}, 3, 1, 1);
    const auto last = run.advance(Input{}, 4, 2, 1);
    const auto next = run.advance(Input{}, 5, 3, 1);
    CHECK(lost.resetReference);
    CHECK(first.resetReference);
    CHECK_FALSE(held.resetReference);
    CHECK_FALSE(last.resetReference);
    CHECK(next.resetReference);
    CHECK(first.simulation.dt == 1.0f / 60.0f);
    CHECK(first.simulation.now == 2 * double(first.simulation.dt));
    CHECK(held.simulation.dt == 0);
    CHECK(last.simulation.now == first.simulation.now);
    CHECK(next.simulation.before == first.simulation.now);
    CHECK(next.simulation.update == 4);
    LaunchOptions live;
    BenchRun single(TestBenchType::TorusDemo, live, 1);
    CHECK_FALSE(single.advance(Input{}, 0.25f, 0, 1).resetReference);
}
