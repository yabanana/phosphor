#include <doctest/doctest.h>

#include "null_texture_manager.h"
#include "renderer/gpu_scene.h"
#include "renderer/scene_extract.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"
#include "scene/scene_builder.h"
#include "testbench/million_instances.h"
#include "testbench/testbench.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <utility>
#include <string>

using namespace phosphor;
using phosphor::test::NullTextureManager;

TEST_CASE("every test bench builds a renderable scene") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));

        ECS ecs;
        GpuScene scene;
        NullTextureManager textures;

        TestBenchParams params;
        params.instances = 2000; // bench 8 defaults to 1M instances: too slow for a unit test
        auto bench = createTestBench(type, params);
        REQUIRE(bench);
        bench->setup(ecs, scene, textures);
        bench->update(1.0f / 60.0f, ecs);

        FrameScene frame;
        extractFrameScene(ecs, scene, frame);

        CHECK(scene.getMeshCount() > 0);
        CHECK(!frame.instances.empty());
        CHECK(!frame.lights.empty());
        u32 drawn = 0;
        for (const DrawBatch& b : frame.batches) {
            CHECK(b.meshIndex < scene.getMeshCount());
            drawn += b.instanceCount;
        }
        CHECK(drawn == frame.instances.size());
        for (const GPUInstance& inst : frame.instances) {
            CHECK(inst.materialIndex < frame.materials.size());
        }
        for (const GPUMaterial& m : frame.materials) {
            for (u32 tex : {m.baseColorTex, m.normalTex, m.metallicRoughnessTex}) {
                CHECK((tex == INVALID_TEXTURE_INDEX || tex < textures.textureCount()));
            }
        }

        bench->teardown(ecs, scene);
    }
}

TEST_CASE("rf.48.benches_have_no_refusals") {
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));

        ECS ecs;
        GpuScene scene;
        NullTextureManager textures;
        TestBenchParams params;
        params.instances = 2000;
        auto bench = createTestBench(type, params);
        bench->setup(ecs, scene, textures);
        bench->update(1.0f / 60.0f, ecs);

        SceneStore store;
        store.sync(ecs, scene);
        CHECK(store.instanceCount() > 0);
        CHECK(store.refusals() == 0);

        bench->teardown(ecs, scene);
    }
}

// PHOSPHOR_SCENARIO_DUMP=<dir> writes <dir>/updated.<bench>: every matrix of the eight benches after 1, 2 and 3 updates.
TEST_CASE("rf.90a.updated_matrices") {
    const char* directory = std::getenv("PHOSPHOR_SCENARIO_DUMP");
    if (!directory) return;
    std::filesystem::create_directories(directory);
    for (int i = 0; i < testBenchCount(); ++i) {
        const auto type = static_cast<TestBenchType>(i);
        CAPTURE(testBenchName(type));
        ECS ecs;
        GpuScene scene;
        NullTextureManager textures;
        TestBenchParams params;
        params.instances = 2000;
        params.churn = 10; // bench 8: recreated instances take the same path as the first ones
        auto bench = createTestBench(type, params);
        bench->setup(ecs, scene, textures);
        std::ofstream out(std::filesystem::path(directory) / ("updated." + std::to_string(i)), std::ios::binary);
        for (int update = 1; update <= 3; ++update) {
            bench->update(1.0f / 60.0f, ecs);
            const auto& transforms = std::as_const(ecs).getArray<TransformComponent>();
            for (u32 k = 0; k < transforms.size(); ++k) {
                out << update << ' ' << transforms.entities()[k] << std::hexfloat;
                for (int column = 0; column < 4; ++column)
                    for (int row = 0; row < 4; ++row) out << ' ' << transforms.data()[k].worldMatrix[column][row];
                out << std::defaultfloat << '\n';
            }
        }
        out.close();
        CHECK(out.good());
        bench->teardown(ecs, scene);
    }
}

TEST_CASE("rf.91.spawn_is_visible_and_validated") {
    ECS ecs;
    GpuScene scene;
    const MeshHandle cube = addMesh(scene, ProceduralMeshes::generateCube(1.0f));
    const u32 shared = scene.addMaterial(GPUMaterial{});

    spawn(ecs, scene, {.mesh = cube, .material = LibraryMaterial{shared}});
    SceneStore store;
    store.sync(ecs, scene);
    REQUIRE(store.instanceCount() == 1);
    const MeshInstanceComponent& instance = std::as_const(ecs).getArray<MeshInstanceComponent>().data()[0];
    CHECK(instance.isVisible());
    CHECK(instance.castsShadows());
    CHECK_FALSE(instance.isStatic());
    CHECK(instance.materialIndex == shared);

    CHECK_THROWS_AS(spawn(ecs, scene, {.mesh = scene.getMeshCount()}), std::invalid_argument);
    CHECK_THROWS_AS(spawn(ecs, scene, {.mesh = cube, .material = LibraryMaterial{shared + 1}}), std::invalid_argument);
}

TEST_CASE("rf.91.failed_spawn_creates_nothing") {
    ECS ecs;
    GpuScene scene;
    CHECK_THROWS(spawn(ecs, scene, {}));
    const MeshHandle cube = addMesh(scene, ProceduralMeshes::generateCube(1.0f));
    CHECK_THROWS(spawn(ecs, scene, {.mesh = cube, .material = LibraryMaterial{0}}));
    CHECK(ecs.entityCount() == 0);
}

TEST_CASE("rf.91.clear_restarts_ids_not_incarnations") {
    ECS ecs;
    u32 newest = 0;
    for (int i = 0; i < 3; ++i) {
        const EntityID entity = ecs.createEntity();
        ecs.addComponent(entity, TransformComponent{});
        newest = ecs.incarnation(entity);
    }
    ecs.destroyEntity(1);
    ecs.endFrame();

    ecs.clear();
    CHECK(ecs.entityCount() == 0);
    CHECK(std::as_const(ecs).getArray<TransformComponent>().changes().removed.size() == 2);
    CHECK(std::as_const(ecs).getArray<TransformComponent>().size() == 0);
    for (EntityID expected = 0; expected < 4; ++expected) {
        const EntityID entity = ecs.createEntity();
        CHECK(entity == expected);
        CHECK(ecs.incarnation(entity) > newest);
    }
}

namespace {

template <typename A, typename B>
bool sameBytes(const A& a, const B& b) {
    return std::ranges::equal(std::as_bytes(std::span(a)), std::as_bytes(std::span(b)));
}

// The torus demo written component by component: the reference for the bench.
EntityID explicitTorusScene(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    textures.createDefaultTextures();
    const auto mesh = [&](const MeshData& m) {
        return scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices);
    };
    const auto object = [&](MeshHandle handle, const glm::mat4& local, u32 flags, glm::vec4 colour, float metallic,
                            float roughness) {
        const EntityID entity = ecs.createEntity();
        ecs.addComponent(entity, TransformComponent{local});
        ecs.addComponent(entity, MeshInstanceComponent{.meshHandle = handle, .flags = flags});
        ecs.addComponent(entity, MaterialComponent{.baseColorFactor = colour,
                                                   .metallicFactor = metallic,
                                                   .roughnessFactor = roughness,
                                                   .baseColorTexIndex = textures.getDefaultWhite(),
                                                   .normalTexIndex = textures.getDefaultNormal(),
                                                   .metallicRoughnessTexIndex = textures.getDefaultMR()});
        return entity;
    };
    const EntityID torus = object(mesh(ProceduralMeshes::generateTorus(1.5f, 0.5f, 64, 32)),
                                  Trs{.position = {0.0f, 1.5f, 0.0f}}.matrix(), 0b011, {1.0f, 0.766f, 0.336f, 1.0f},
                                  1.0f, 0.3f); // visible, casts shadows
    object(mesh(ProceduralMeshes::generatePlane(20.0f, 20.0f, 1, 1)), glm::mat4{1.0f}, 0b101, {0.4f, 0.4f, 0.4f, 1.0f},
           0.0f, 0.8f); // visible, static

    const EntityID light = ecs.createEntity();
    const glm::quat aim =
        glm::quatLookAt(glm::normalize(glm::vec3(-0.5f, -1.0f, -0.5f)), glm::vec3(0.0f, 1.0f, 0.0f));
    ecs.addComponent(light, TransformComponent{Trs{glm::vec3(5.0f, 10.0f, 5.0f), aim}.matrix()});
    ecs.addComponent(light, LightComponent{.color = {1.0f, 0.95f, 0.9f}, .intensity = 3.0f});
    return torus;
}

} // namespace

TEST_CASE("rf.91.torus_demo_store_is_unchanged") {
    ECS expected, actual;
    GpuScene expectedScene, actualScene;
    NullTextureManager expectedTextures, actualTextures;
    const EntityID torus = explicitTorusScene(expected, expectedScene, expectedTextures);
    auto bench = createTestBench(TestBenchType::TorusDemo);
    bench->setup(actual, actualScene, actualTextures);
    CHECK(sameBytes(actualScene.vertices(), expectedScene.vertices()));

    SceneStore expectedStore, actualStore;
    const auto compare = [&] {
        expectedStore.sync(expected, expectedScene);
        actualStore.sync(actual, actualScene);
        expected.endFrame();
        actual.endFrame();
        CHECK(sameBytes(actualStore.instances(), expectedStore.instances()));
        CHECK(sameBytes(actualStore.materials(), expectedStore.materials()));
        CHECK(sameBytes(actualStore.nodes(), expectedStore.nodes()));
        FrameScene expectedFrame, actualFrame;
        extractFrameScene(expected, expectedScene, expectedFrame);
        extractFrameScene(actual, actualScene, actualFrame);
        CHECK(sameBytes(actualFrame.lights, expectedFrame.lights));
    };
    compare();

    constexpr float dt = 1.0f / 60.0f;
    bench->update(dt, actual);
    expected.getComponent<TransformComponent>(torus).worldMatrix =
        Trs{{0.0f, 1.5f, 0.0f}, glm::angleAxis(dt * 0.5f, glm::vec3(0.0f, 1.0f, 0.0f))}.matrix();
    compare();
}

// ---------------------------------------------------------------------------
// Bench 8, "1M Instances (dynamic)" (F5.6), with small parameters.
// ---------------------------------------------------------------------------

namespace {

struct Bench8 {
    ECS ecs;
    GpuScene scene;
    NullTextureManager textures;
    std::unique_ptr<TestBench> bench;

    explicit Bench8(const TestBenchParams& params) {
        bench = createTestBench(TestBenchType::MillionInstances, params);
        bench->setup(ecs, scene, textures);
    }
};

TestBenchParams smallParams(u32 instances = 2000) {
    TestBenchParams p;
    p.instances = instances;
    return p;
}

u32 hierarchyDepth(ECS& ecs, EntityID e) {
    u32 depth = 0;
    while (ecs.hasComponent<HierarchyComponent>(e)) {
        e = ecs.getComponent<HierarchyComponent>(e).parent.id();
        ++depth;
        if (depth > 64) break; // a cycle would never end
    }
    return depth;
}

} // namespace

TEST_CASE("bench 8: factory and name table") {
    CHECK(testBenchCount() == 8);
    CHECK(static_cast<int>(TestBenchType::MillionInstances) == 7);
    CHECK(std::string(testBenchName(TestBenchType::MillionInstances)) == "1M Instances (dynamic)");
    CHECK(std::string(testBenchName(7)) == "1M Instances (dynamic)");
    auto bench = createTestBench(TestBenchType::MillionInstances);
    REQUIRE(bench);
    CHECK(std::string(bench->getName()) == "1M Instances (dynamic)");
    // The default parameters are the 1M scene.
    CHECK(dynamic_cast<MillionInstances&>(*bench).instances() == 1000000);
    CHECK(dynamic_cast<MillionInstances&>(*bench).meshes() == 8);
    CHECK(dynamic_cast<MillionInstances&>(*bench).dynamicCpuPercent() == doctest::Approx(1.0f));
}

TEST_CASE("bench 8: --scene-burst creates the extra leaf roots once, on the given update, and keeps them (F16 closure OIT5)") {
    TestBenchParams p = smallParams(2000);
    p.burst   = 500;
    p.burstAt = 3;
    Bench8 b(p);
    auto& bench = dynamic_cast<MillionInstances&>(*b.bench);
    CHECK(bench.burst() == 500u);
    CHECK(bench.burstAt() == 3u);
    const auto roots = [&] {
        u32 n = 0;
        for (EntityID e : b.ecs.getArray<MeshInstanceComponent>().entities()) n += b.ecs.hasComponent<HierarchyComponent>(e) ? 0u : 1u;
        return n;
    };
    const u32 rootsBefore = roots();
    for (u32 update = 0; update < 3; ++update) {
        b.bench->update(1.0f / 60.0f, b.ecs);
        CHECK(bench.liveInstances() == 2000u); // updates 0..2: no burst
    }
    b.bench->update(1.0f / 60.0f, b.ecs); // update 3
    CHECK(bench.liveInstances() == 2500u);
    CHECK(b.ecs.getArray<MeshInstanceComponent>().size() == 2500u);
    CHECK(roots() == rootsBefore + 500u); // leaf roots: no parent
    for (u32 update = 4; update < 8; ++update) b.bench->update(1.0f / 60.0f, b.ecs);
    CHECK(bench.liveInstances() == 2500u); // once
    // Control: without the option nothing is added.
    Bench8 plain(smallParams(2000));
    for (u32 update = 0; update < 8; ++update) plain.bench->update(1.0f / 60.0f, plain.ecs);
    CHECK(dynamic_cast<MillionInstances&>(*plain.bench).liveInstances() == 2000u);
}

TEST_CASE("bench 8: sixth review burst rigs -- count / every, one mesh per burst, own or no materials (F16 closure OIT5)") {
    TestBenchParams p = smallParams(2000);
    p.burst = 100;
    p.burstAt = 2;
    p.burstCount = 2;
    p.burstEvery = 3;
    p.burstMesh = 1;
    p.burstMaterial = 1; // own
    Bench8 b(p);
    auto& bench = dynamic_cast<MillionInstances&>(*b.bench);
    CHECK(bench.burstCount() == 2u);
    const u32 materialsBefore = static_cast<u32>(b.ecs.getArray<MaterialComponent>().size());
    std::vector<u32> live;
    for (u32 update = 0; update < 9; ++update) {
        b.bench->update(1.0f / 60.0f, b.ecs);
        live.push_back(bench.liveInstances());
    }
    CHECK(live == std::vector<u32>{2000, 2000, 2100, 2100, 2100, 2200, 2200, 2200, 2200}); // updates 2 and 5
    CHECK(b.ecs.getArray<MaterialComponent>().size() == materialsBefore + 200u);    // every burst root owns one
    // Burst 0 on mesh 1, burst 1 on mesh 2 (entity ids grow: the 200 newest entities are the bursts, in order).
    std::vector<std::pair<EntityID, u32>> burstRoots;
    for (EntityID e : b.ecs.getArray<MeshInstanceComponent>().entities())
        burstRoots.push_back({e, b.ecs.getComponent<MeshInstanceComponent>(e).meshHandle});
    std::sort(burstRoots.begin(), burstRoots.end());
    REQUIRE(burstRoots.size() == 2200u);
    const u32 base = burstRoots[2000].second - 1; // mesh handle of mesh 0
    for (u32 i = 0; i < 100; ++i) {
        CHECK(burstRoots[2000 + i].second == base + 1);
        CHECK(burstRoots[2100 + i].second == base + 2);
    }
    // Material none: no burst root owns a material.
    TestBenchParams q = smallParams(2000);
    q.burst = 300;
    q.burstAt = 0;
    q.burstMaterial = 2;
    Bench8 c(q);
    const u32 before = static_cast<u32>(c.ecs.getArray<MaterialComponent>().size());
    c.bench->update(1.0f / 60.0f, c.ecs);
    CHECK(dynamic_cast<MillionInstances&>(*c.bench).liveInstances() == 2300u);
    CHECK(c.ecs.getArray<MaterialComponent>().size() == before);
}

TEST_CASE("bench 8: --scene-burst-motion -- one moving spawn per update (F16 closure OIT5 seventh review)") {
    TestBenchParams p = smallParams(2000);
    p.burst = 1;
    p.burstAt = 0;
    p.burstCount = 5;
    p.burstEvery = 1;
    p.burstMotion = true;
    Bench8 b(p);
    auto& bench = dynamic_cast<MillionInstances&>(*b.bench);
    REQUIRE(bench.burstMotion());
    const u32 moving = static_cast<u32>(b.ecs.getArray<MotionComponent>().size());
    for (u32 update = 0; update < 7; ++update) {
        b.bench->update(1.0f / 60.0f, b.ecs);
        CHECK(bench.liveInstances() == 2000u + std::min(update + 1, 5u));
        CHECK(b.ecs.getArray<MotionComponent>().size() == moving + std::min(update + 1, 5u)); // one moving root per update
    }
    // The burst roots are moving roots: translation 0, the motion places them.
    u32 checked = 0;
    for (EntityID e : b.ecs.getArray<MotionComponent>().entities()) {
        if (b.ecs.getComponent<TransformComponent>(e).worldMatrix[3] == glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)) ++checked;
    }
    CHECK(checked == static_cast<u32>(b.ecs.getArray<MotionComponent>().size()));
    // Control: without the option the burst roots have no motion.
    p.burstMotion = false;
    Bench8 c(p);
    const u32 before = static_cast<u32>(c.ecs.getArray<MotionComponent>().size());
    for (u32 update = 0; update < 7; ++update) c.bench->update(1.0f / 60.0f, c.ecs);
    CHECK(dynamic_cast<MillionInstances&>(*c.bench).liveInstances() == 2005u);
    CHECK(c.ecs.getArray<MotionComponent>().size() == before);
}

TEST_CASE("bench 8: --scene-static-hierarchy hangs the satellites off static roots outside the churn pool (F16 closure OIT5)") {
    TestBenchParams p = smallParams(2000);
    p.staticHierarchy = true;
    p.churn = 64;
    Bench8 b(p);
    CHECK(dynamic_cast<MillionInstances&>(*b.bench).staticHierarchy());
    u32 satellites = 0, staticParents = 0;
    std::set<EntityID> parents;
    for (EntityID e : b.ecs.getArray<HierarchyComponent>().entities()) {
        ++satellites;
        const EntityID parent = b.ecs.getComponent<HierarchyComponent>(e).parent.id();
        CHECK_FALSE(b.ecs.hasComponent<MotionComponent>(parent)); // no motion parent anywhere
        if (!b.ecs.hasComponent<HierarchyComponent>(parent)) parents.insert(parent);
    }
    staticParents = static_cast<u32>(parents.size());
    CHECK(satellites == 200u);
    CHECK(staticParents > 0u);
    // The churn never destroys a parent: every satellite keeps its parent over many updates.
    for (u32 update = 0; update < 40; ++update) b.bench->update(1.0f / 60.0f, b.ecs);
    for (EntityID e : b.ecs.getArray<HierarchyComponent>().entities())
        CHECK(b.ecs.getArray<MeshInstanceComponent>().has(b.ecs.getComponent<HierarchyComponent>(e).parent.id()));
    CHECK(b.ecs.getArray<HierarchyComponent>().size() == 200u);
    // Control: without the option the depth-1 parents are moving roots.
    Bench8 plain(smallParams(2000));
    u32 motionParents = 0;
    for (EntityID e : plain.ecs.getArray<HierarchyComponent>().entities()) {
        const EntityID parent = plain.ecs.getComponent<HierarchyComponent>(e).parent.id();
        motionParents += plain.ecs.hasComponent<MotionComponent>(parent) ? 1u : 0u;
    }
    CHECK(motionParents > 0u);
}

TEST_CASE("bench 8: --scene-static-touch moves every static parent once, on update 0 (F16 closure OIT5)") {
    TestBenchParams p = smallParams(2000);
    p.staticHierarchy   = true;
    p.staticTouch       = true;
    p.dynamicCpuPercent = 0.0f;
    Bench8 b(p);
    auto& bench = dynamic_cast<MillionInstances&>(*b.bench);
    REQUIRE(bench.staticTouch());
    REQUIRE(bench.staticParents() > 0u);
    std::set<EntityID> parents;
    for (EntityID e : b.ecs.getArray<HierarchyComponent>().entities()) {
        const EntityID parent = b.ecs.getComponent<HierarchyComponent>(e).parent.id();
        if (!b.ecs.hasComponent<HierarchyComponent>(parent)) parents.insert(parent);
    }
    CHECK(parents.size() == bench.staticParents());
    std::map<EntityID, float> y;
    for (EntityID e : parents) y[e] = b.ecs.getComponent<TransformComponent>(e).worldMatrix[3].y;
    b.ecs.endFrame();
    b.bench->update(1.0f / 60.0f, b.ecs); // update 0: every static parent moves, nothing else
    for (EntityID e : parents) CHECK(b.ecs.getComponent<TransformComponent>(e).worldMatrix[3].y == doctest::Approx(y[e] + 0.5f));
    b.ecs.endFrame();
    b.bench->update(1.0f / 60.0f, b.ecs); // update 1: once
    for (EntityID e : parents) CHECK(b.ecs.getComponent<TransformComponent>(e).worldMatrix[3].y == doctest::Approx(y[e] + 0.5f));
    // Control: without --scene-static-touch the parents stay.
    p.staticTouch = false;
    Bench8 c(p);
    CHECK_FALSE(dynamic_cast<MillionInstances&>(*c.bench).staticTouch());
    std::map<EntityID, float> y0;
    for (EntityID e : c.ecs.getArray<HierarchyComponent>().entities()) {
        const EntityID parent = c.ecs.getComponent<HierarchyComponent>(e).parent.id();
        if (!c.ecs.hasComponent<HierarchyComponent>(parent)) y0[parent] = c.ecs.getComponent<TransformComponent>(parent).worldMatrix[3].y;
    }
    c.bench->update(1.0f / 60.0f, c.ecs);
    for (const auto& [e, value] : y0) CHECK(c.ecs.getComponent<TransformComponent>(e).worldMatrix[3].y == value);
}

TEST_CASE("bench 8: --scene-blend makes every N-th library material BLEND, nothing else changes (F16 closure OIT5)") {
    Bench8 plain(smallParams(2000));
    TestBenchParams p = smallParams(2000);
    p.blendEvery = 16;
    Bench8 blend(p);
    CHECK(dynamic_cast<MillionInstances&>(*blend.bench).blendEvery() == 16u);
    REQUIRE(plain.scene.materials().size() == 256);
    REQUIRE(blend.scene.materials().size() == 256);
    u32 blended = 0;
    for (u32 i = 0; i < 256; ++i) {
        GPUMaterial a = plain.scene.materials()[i];
        const GPUMaterial& b = blend.scene.materials()[i];
        const bool want = i % 16 == 15;
        CHECK((a.flags & MATERIAL_FLAG_BLEND) == 0u);
        CHECK(((b.flags & MATERIAL_FLAG_BLEND) != 0u) == want);
        blended += want ? 1u : 0u;
        if (want) {
            CHECK(b.baseColor[3] == 0.5f);
            a.flags |= MATERIAL_FLAG_BLEND;
            a.baseColor[3] = 0.5f;
        }
        CHECK(std::memcmp(&a, &b, sizeof(GPUMaterial)) == 0); // the same random draws: only the BLEND records differ
    }
    CHECK(blended == 16u);
    // The same instances (the material switch draws no random number).
    const auto& ia = plain.ecs.getArray<MeshInstanceComponent>();
    const auto& ib = blend.ecs.getArray<MeshInstanceComponent>();
    REQUIRE(ia.size() == ib.size());
    for (u32 i = 0; i < ia.size(); ++i) CHECK(ia.data()[i].materialIndex == ib.data()[i].materialIndex);
}

TEST_CASE("bench 8: setup creates the requested population") {
    Bench8 b(smallParams(2000));
    ECS& ecs = b.ecs;
    auto& inst = ecs.getArray<MeshInstanceComponent>();
    auto& motion = ecs.getArray<MotionComponent>();
    auto& hier = ecs.getArray<HierarchyComponent>();
    auto& xf = ecs.getArray<TransformComponent>();

    CHECK(inst.size() == 2000);
    CHECK(b.scene.getMeshCount() == 8);
    CHECK(b.scene.materials().size() == 256);

    // Satellites ~10 %, depth 1..3, parents are instances; motion only on roots.
    CHECK(hier.size() == 200);
    u32 maxDepth = 0, depth2 = 0;
    for (u32 i = 0; i < hier.size(); ++i) {
        const EntityID e = hier.entities()[i];
        const EntityID parent = hier.data()[i].parent.id();
        CHECK(ecs.hasComponent<MeshInstanceComponent>(parent));
        const u32 d = hierarchyDepth(ecs, e);
        maxDepth = std::max(maxDepth, d);
        depth2 += d == 2;
        CHECK(d >= 1);
        CHECK(d <= 3);
        CHECK_FALSE(ecs.hasComponent<MotionComponent>(e));
    }
    CHECK(maxDepth <= 3);
    CHECK(depth2 > 0); // satellites of satellites exist
    // The root of every chain moves.
    for (const EntityID e : hier.entities()) {
        EntityID root = e;
        while (ecs.hasComponent<HierarchyComponent>(root)) root = ecs.getComponent<HierarchyComponent>(root).parent.id();
        CHECK(ecs.hasComponent<MotionComponent>(root));
    }

    // Motion: ~90 % of the roots, translation 0 in the transform, valid class.
    const u32 roots = inst.size() - hier.size();
    CHECK(motion.size() == roots * 9 / 10);
    for (u32 i = 0; i < motion.size(); ++i) {
        const EntityID e = motion.entities()[i];
        CHECK_FALSE(ecs.hasComponent<HierarchyComponent>(e));
        CHECK(motion.data()[i].speedClass < 64);
        CHECK(motion.data()[i].radius > 0.0f);
        CHECK(ecs.getComponent<TransformComponent>(e).worldMatrix[3] == glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    }

    // ~5 % mirrored, ~1 % own materials, ~5 % of the library double sided.
    u32 mirrored = 0;
    for (const TransformComponent& t : xf.data()) {
        if (glm::determinant(glm::mat3(t.worldMatrix)) < 0.0f) ++mirrored;
    }
    CHECK(mirrored > 20);
    CHECK(mirrored < 250);
    CHECK(ecs.getArray<MaterialComponent>().size() > 0);
    CHECK(ecs.getArray<MaterialComponent>().size() < 100);
    u32 doubleSided = 0;
    for (const GPUMaterial& m : b.scene.materials()) doubleSided += (m.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0;
    CHECK(doubleSided > 0);
    CHECK(doubleSided < 40);
    for (const MeshInstanceComponent& m : inst.data()) {
        CHECK(m.meshHandle < b.scene.getMeshCount());
        CHECK(m.materialIndex < b.scene.materials().size());
        CHECK(m.isVisible());
    }

    // Lights: one directional plus point lights.
    u32 directional = 0, point = 0;
    for (const LightComponent& l : ecs.getArray<LightComponent>().data()) {
        directional += l.type == LightType::Directional;
        point += l.type == LightType::Point;
    }
    CHECK(directional == 1);
    CHECK(point >= 1);

    // The camera sits inside / next to the slab.
    const CameraSetup cam = b.bench->getDefaultCamera();
    const float e = dynamic_cast<MillionInstances&>(*b.bench).extent();
    CHECK(std::abs(cam.position.x) <= e);
    CHECK(std::abs(cam.position.z) <= 1.5f * e);

    // The extracted frame is consistent.
    FrameScene frame;
    extractFrameScene(ecs, b.scene, frame);
    CHECK(frame.instances.size() == 2000);
    u32 mirroredInstances = 0;
    for (const GPUInstance& gi : frame.instances) mirroredInstances += (gi.flags & INSTANCE_FLAG_MIRRORED) != 0;
    CHECK(mirroredInstances > 0);

    b.bench->teardown(ecs, b.scene);
    CHECK(inst.size() == 0);
    CHECK(xf.size() == 0);
    CHECK(motion.size() == 0);
    CHECK(hier.size() == 0);
    CHECK(ecs.getArray<LightComponent>().size() == 0);
    CHECK(ecs.getArray<MaterialComponent>().size() == 0);
}

TEST_CASE("bench 8: --scene-meshes gives K distinct low-poly meshes") {
    for (const u32 k : {1u, 8u, 100u, 1024u}) {
        CAPTURE(k);
        TestBenchParams p = smallParams(3000);
        p.meshes = k;
        Bench8 b(p);
        REQUIRE(b.scene.getMeshCount() == k);
        const auto& infos = b.scene.meshInfos();
        std::set<u64> hashes;
        for (u32 m = 0; m < k; ++m) {
            const u32 tris = infos[m].indexCount / 3;
            CHECK(tris >= 8);
            CHECK(tris <= 48);
            const u32 begin = infos[m].vertexOffset;
            const u32 end = m + 1 < k ? infos[m + 1].vertexOffset : static_cast<u32>(b.scene.vertices().size());
            u64 h = 1469598103934665603ull; // FNV-1a over the vertex bytes
            const auto* bytes = reinterpret_cast<const unsigned char*>(&b.scene.vertices()[begin]);
            for (size_t i = 0; i < static_cast<size_t>(end - begin) * sizeof(GPUVertex); ++i) {
                h = (h ^ bytes[i]) * 1099511628211ull;
            }
            hashes.insert(h);
        }
        CHECK(hashes.size() == k); // no two meshes alike
    }
    // More than 1024 is clamped.
    TestBenchParams p = smallParams(100);
    p.meshes = 5000;
    CHECK(dynamic_cast<MillionInstances&>(*createTestBench(TestBenchType::MillionInstances, p)).meshes() == 1024);
}

TEST_CASE("bench 8: the CPU-dynamic subset changes exactly dynamicCpuPercent of the transforms") {
    auto snapshot = [](ECS& ecs) {
        std::map<EntityID, glm::mat4> out;
        auto& a = ecs.getArray<TransformComponent>();
        for (u32 i = 0; i < a.size(); ++i) out[a.entities()[i]] = a.data()[i].worldMatrix;
        return out;
    };
    for (const float pct : {0.0f, 1.0f, 5.0f, 100.0f}) {
        CAPTURE(pct);
        TestBenchParams p = smallParams(2000);
        p.dynamicCpuPercent = pct;
        Bench8 b(p);
        const auto before = snapshot(b.ecs);
        b.bench->update(1.0f / 60.0f, b.ecs);
        const auto after = snapshot(b.ecs);
        u32 changed = 0;
        for (const auto& [e, q] : before) changed += after.at(e) != q;
        CHECK(changed == static_cast<u32>(std::llround(2000.0 * pct / 100.0)));
    }
    // The window advances: after 100 frames at 1 % every instance was touched.
    Bench8 b(smallParams(2000));
    std::set<EntityID> touched;
    auto prev = snapshot(b.ecs);
    for (int f = 0; f < 100; ++f) {
        b.bench->update(1.0f / 60.0f, b.ecs);
        const auto now = snapshot(b.ecs);
        for (const auto& [e, q] : now) {
            if (q != prev.at(e)) touched.insert(e);
        }
        prev = now;
    }
    // 2000 instances + 5 lights (lights are never touched).
    CHECK(touched.size() == 2000);
}

TEST_CASE("bench 8: deterministic, and churn keeps the count with leaf-only turnover") {
    TestBenchParams p = smallParams(2000);
    p.churn = 25;
    Bench8 a(p), c(p);
    for (int f = 0; f < 3; ++f) {
        a.bench->update(1.0f / 60.0f, a.ecs);
        c.bench->update(1.0f / 60.0f, c.ecs);
    }
    auto& xa = a.ecs.getArray<TransformComponent>();
    auto& xc = c.ecs.getArray<TransformComponent>();
    REQUIRE(xa.size() == xc.size());
    for (u32 i = 0; i < xa.size(); ++i) {
        CHECK(xa.entities()[i] == xc.entities()[i]);
        CHECK(xa.data()[i].worldMatrix == xc.data()[i].worldMatrix);
    }

    // One more frame on `a`: what disappeared were plain leaves.
    struct Info { bool motion, hier, parent; };
    std::map<EntityID, Info> before;
    std::set<EntityID> parents;
    for (const HierarchyComponent& h : a.ecs.getArray<HierarchyComponent>().data()) parents.insert(h.parent.id());
    for (const EntityID e : a.ecs.getArray<MeshInstanceComponent>().entities()) {
        before[e] = {a.ecs.hasComponent<MotionComponent>(e), a.ecs.hasComponent<HierarchyComponent>(e),
                     parents.count(e) > 0};
    }
    a.ecs.endFrame(); // only this frame's changes below
    a.bench->update(1.0f / 60.0f, a.ecs);
    auto& inst = a.ecs.getArray<MeshInstanceComponent>();
    CHECK(inst.size() == 2000);
    // Ids are recycled (ECS free list): count the removals and additions
    // the ECS change lists report for this frame.
    const auto changes = std::as_const(a.ecs).getArray<MeshInstanceComponent>().changes();
    const u32 destroyed = static_cast<u32>(changes.removed.size());
    const u32 created   = static_cast<u32>(changes.added.size());
    for (const EntityID e : changes.removed) {
        REQUIRE(before.count(e));
        CHECK_FALSE(before[e].motion);
        CHECK_FALSE(before[e].hier);
        CHECK_FALSE(before[e].parent);
    }
    for (const EntityID e : changes.added) {
        CHECK_FALSE(a.ecs.hasComponent<MotionComponent>(e));
        CHECK_FALSE(a.ecs.hasComponent<HierarchyComponent>(e));
        CHECK(a.ecs.hasComponent<TransformComponent>(e));
    }
    CHECK(destroyed == 25);
    CHECK(created == 25);
    // Every remaining satellite still has a live parent.
    for (const HierarchyComponent& h : a.ecs.getArray<HierarchyComponent>().data()) {
        CHECK(a.ecs.hasComponent<MeshInstanceComponent>(h.parent.id()));
    }
    a.bench->teardown(a.ecs, a.scene);
    CHECK(inst.size() == 0);
}
