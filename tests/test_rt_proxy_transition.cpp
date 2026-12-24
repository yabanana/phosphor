#include <doctest/doctest.h>
#include <array>
#include <vector>
#include <cstring>
#include "renderer/rt_proxy_transition.h"
#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"

using namespace phosphor;
using Stage = RtProxyTransitionStage;

namespace {
struct Fixture {
    ECS ecs;
    GpuScene scene;
    SceneStore store;
    RtProxyManifest manifest;
    RtProxyGeometry proxy;
    Fixture() {
        std::vector<glm::vec3> positions;
        std::vector<u32> indices;
        constexpr u32 n = 12;
        for (u32 y = 0; y <= n; ++y) for (u32 x = 0; x <= n; ++x) positions.emplace_back(x,0,y);
        for (u32 y = 0; y < n; ++y) for (u32 x = 0; x < n; ++x) {
            const u32 a = y*(n+1)+x, b=a+1, c=a+n+1, d=c+1;
            indices.insert(indices.end(),{a,c,b,b,c,d});
        }
        scene.uploadMesh(positions, {}, {}, {}, indices);
        auto material = GPUMaterial{};
        material.baseColor[3] = 1;
        material.baseColorTex = material.normalTex = material.metallicRoughnessTex =
            material.occlusionTex = material.emissiveTex = INVALID_TEXTURE_INDEX;
        // A library large enough to exercise the real material-delta threshold.
        for (u32 i = 0; i < 32; ++i) scene.addMaterial(material);
        const auto entity = ecs.createEntity();
        ecs.addComponent(entity, TransformComponent{});
        MeshInstanceComponent instance;
        instance.meshHandle = 0; instance.materialIndex = 0; instance.flags = 3;
        ecs.addComponent(entity, std::move(instance));
        sync();
        const std::array levels{RtProxyLevel::R10};
        // Synthetic unit fixture only; no production manifest or GPU claim.
        manifest = rtMakeProxyManifest(scene, levels, {1,1,0,0,0,0}, "unit-plane", "unit-plane-cpu-fixture");
        reload();
    }
    void sync() { store.sync(ecs,scene); ecs.endFrame(); }
    void reload() {
        proxy = rtBuildProxyGeometry(scene,&manifest,rtProxyProtectedMeshes(scene.getMeshCount(),store.instances(),store.materials()));
    }
    void stage(RtProxyTransitionCheck& control,RtProxyTransition mode) {
        REQUIRE(control.arm(mode,ecs,scene,store,proxy));
        sync(); // settle the deliberately non-protecting preparation
        REQUIRE(control.afterSync(store,proxy));
        REQUIRE(control.beforeSync(7,ecs,scene,store));
        CHECK(control.status().stage == Stage::Waiting);
        REQUIRE(control.beforeSync(8,ecs,scene,store));
        sync();
    }
};
}

TEST_CASE("RT proxy transition exercises material delta assignment and full-upload paths") {
    for (auto mode : {RtProxyTransition::Mask,RtProxyTransition::Emissive,RtProxyTransition::Reassign,RtProxyTransition::FullUpload}) {
        CAPTURE(rtProxyTransitionName(mode));
        Fixture f;
        RtProxyTransitionCheck control;
        REQUIRE(f.proxy.proxyTriangles < f.proxy.fullTriangles);
        f.stage(control,mode);
        f.reload(); // models the existing engine guard, not an action of the controller
        REQUIRE(control.afterSync(f.store,f.proxy));
        CHECK(control.status().stage == Stage::Promoted);
        CHECK_FALSE(control.complete());
        REQUIRE(control.afterReadback(f.store.instances(),f.store.materials(),true));
        CHECK(control.complete());
        CHECK(control.finish());
        CHECK(control.status().finalIndices == control.status().sourceIndices);
        CHECK(control.line().find(" | PASS") != std::string::npos);
        if (mode == RtProxyTransition::FullUpload) {
            CHECK(control.status().materialFull);
            CHECK(control.status().instancesFull);
            CHECK(control.status().materialRecords == 0);
            CHECK(control.status().instanceRecords == 0);
        }
    }
}

namespace {
// The mode-specific upload path of the checked sync (what tools/f9_check.py also judges from the line).
void checkUploadPath(const RtProxyTransitionCheck& control, RtProxyTransition mode) {
    const auto& st = control.status();
    if (mode == RtProxyTransition::FullUpload) {
        CHECK(st.materialFull);
        CHECK(st.instancesFull);
        CHECK(st.materialRecords == 0);
        CHECK(st.instanceRecords == 0);
    } else if (mode == RtProxyTransition::Reassign) {
        CHECK_FALSE(st.instancesFull);
        CHECK(st.instanceRecords > 0);
    } else {
        CHECK_FALSE(st.materialFull);
        CHECK(st.materialRecords > 0);
    }
}
} // namespace

TEST_CASE("F16 closure OIT5 fifth review item 4: with a forced full pending the edit waits for a sync that takes the path under test") {
    for (auto mode : {RtProxyTransition::Mask,RtProxyTransition::Emissive,RtProxyTransition::Reassign,RtProxyTransition::FullUpload}) {
        CAPTURE(rtProxyTransitionName(mode));
        Fixture f;
        RtProxyTransitionCheck control;
        REQUIRE(control.arm(mode,f.ecs,f.scene,f.store,f.proxy));
        f.sync();
        REQUIRE(control.afterSync(f.store,f.proxy));
        // The previous iteration was unacquired: the engine requested a whole upload, so the coming sync is a forced full.
        f.store.requestFullUpload();
        REQUIRE(f.store.fullUploadRequested());
        REQUIRE(control.beforeSync(8,f.ecs,f.scene,f.store));
        CHECK(control.status().stage == Stage::Waiting); // deferred
        CHECK(control.status().forcedDeferrals == 1u);
        f.sync();
        REQUIRE(f.store.stats().forcedFull);
        CHECK_FALSE(f.store.fullUploadRequested());
        CHECK(control.afterSync(f.store,f.proxy)); // nothing applied: nothing checked
        CHECK(control.status().stage == Stage::Waiting);
        REQUIRE(control.beforeSync(9,f.ecs,f.scene,f.store));
        CHECK(control.status().stage == Stage::Applied);
        f.sync();
        REQUIRE_FALSE(f.store.stats().forcedFull);
        f.reload();
        REQUIRE(control.afterSync(f.store,f.proxy));
        CHECK(control.status().stage == Stage::Promoted);
        checkUploadPath(control,mode);
        REQUIRE(control.afterReadback(f.store.instances(),f.store.materials(),true));
        CHECK(control.complete());
        CHECK(control.finish());
        CHECK(control.line().find(" verified 1 forced_full 1 unacquired_redo 0 | PASS") != std::string::npos);
    }
}

TEST_CASE("F16 closure OIT5 fifth review item 4: a promotion whose iteration was unacquired is undone and applied again on delta syncs") {
    for (auto mode : {RtProxyTransition::Mask,RtProxyTransition::Emissive,RtProxyTransition::Reassign,RtProxyTransition::FullUpload}) {
        CAPTURE(rtProxyTransitionName(mode));
        Fixture f;
        RtProxyTransitionCheck control;
        f.stage(control,mode); // the edit applied on frame 8 and synced
        f.reload();
        REQUIRE(control.afterSync(f.store,f.proxy));
        REQUIRE(control.status().stage == Stage::Promoted);
        // That iteration had no drawable: its deltas never reached the GPU; the engine requests a whole upload.
        control.noteUnacquired();
        CHECK(control.status().stage == Stage::Undo);
        CHECK(control.line().find(" applied 0 promoted 0 verified 0 ") != std::string::npos);
        CHECK(control.status().unacquiredRedos == 1u);
        f.store.requestFullUpload();
        REQUIRE(control.beforeSync(9,f.ecs,f.scene,f.store)); // the forced full: the undo waits
        CHECK(control.status().forcedDeferrals == 1u);
        f.sync();
        REQUIRE(f.store.stats().forcedFull);
        // Sixth review item 3: what the forced full put on the GPU -- the state a lost undo/redo scatter would leave there.
        const std::vector<GPUInstance> forcedInstances(f.store.instances().begin(), f.store.instances().end());
        const std::vector<GPUMaterial> forcedMaterials(f.store.materials().begin(), f.store.materials().end());
        REQUIRE(control.afterSync(f.store,f.proxy));
        control.noteUnacquired(); // a later unacquired iteration without a promotion changes nothing
        CHECK(control.status().unacquiredRedos == 1u);
        REQUIRE(control.beforeSync(10,f.ecs,f.scene,f.store)); // the undo: the prepared state again
        CHECK(control.status().stage == Stage::Waiting);
        f.sync();
        REQUIRE_FALSE(f.store.stats().forcedFull);
        if (mode == RtProxyTransition::Reassign || mode == RtProxyTransition::FullUpload) CHECK(f.store.stats().instanceRecords > 0);
        else CHECK(f.store.stats().materialRecords > 0);
        REQUIRE(control.afterSync(f.store,f.proxy));
        REQUIRE(control.beforeSync(11,f.ecs,f.scene,f.store)); // the redo
        CHECK(control.status().stage == Stage::Applied);
        f.sync();
        REQUIRE_FALSE(f.store.stats().forcedFull);
        REQUIRE(control.afterSync(f.store,f.proxy)); // the mesh is still promoted (no demotion without a reload)
        CHECK(control.status().stage == Stage::Promoted);
        checkUploadPath(control,mode);
        // Sixth review item 3: the redo uses the other value set, so the GPU state the forced full left (a lost undo/redo
        // scatter) differs from the redo's CPU snapshot and must fail; a copy of the controller judges it, the real one passes.
        {
            RtProxyTransitionCheck stale = control;
            CHECK_FALSE(stale.afterReadback(forcedInstances,forcedMaterials,true));
            CHECK(stale.line().find(" differs from the same-frame CPU snapshot") != std::string::npos);
        }
        REQUIRE(control.afterReadback(f.store.instances(),f.store.materials(),true));
        CHECK(control.complete());
        CHECK(control.finish());
        CHECK(control.line().find(" verified 1 forced_full 1 unacquired_redo 1 | PASS") != std::string::npos);
        // Once verified, an unacquired iteration is no longer a redo.
        control.noteUnacquired();
        CHECK(control.status().unacquiredRedos == 1u);
        CHECK(control.complete());
    }
}

TEST_CASE("F16 closure OIT5 sixth review item 3: each application alternates its value set, the redo never repeats the lost one") {
    for (auto mode : {RtProxyTransition::Mask,RtProxyTransition::Emissive,RtProxyTransition::Reassign,RtProxyTransition::FullUpload}) {
        CAPTURE(rtProxyTransitionName(mode));
        Fixture f;
        RtProxyTransitionCheck control;
        f.stage(control,mode);
        f.reload();
        REQUIRE(control.afterSync(f.store,f.proxy));
        const EntityID target = f.ecs.getArray<MeshInstanceComponent>().entities()[0];
        const auto slotMaterial = [&] { return f.store.materials()[f.store.instances()[f.store.slotOf(target)].materialIndex]; };
        const u32 firstIndex = f.store.instances()[f.store.slotOf(target)].materialIndex;
        const GPUMaterial first = slotMaterial();
        // Two unacquired promotions in a row: application 1 (the first redo), then application 2 (the second).
        std::vector<u32> indices{firstIndex};
        std::vector<GPUMaterial> materials{first};
        for (u32 redo = 1; redo <= 2; ++redo) {
            CAPTURE(redo);
            control.noteUnacquired();
            f.store.requestFullUpload();
            REQUIRE(control.beforeSync(8 + 3 * redo - 2,f.ecs,f.scene,f.store)); // the forced full
            f.sync();
            REQUIRE(control.afterSync(f.store,f.proxy));
            REQUIRE(control.beforeSync(8 + 3 * redo - 1,f.ecs,f.scene,f.store)); // the undo
            f.sync();
            REQUIRE(control.afterSync(f.store,f.proxy));
            REQUIRE(control.beforeSync(8 + 3 * redo,f.ecs,f.scene,f.store)); // the redo
            f.sync();
            f.reload();
            REQUIRE(control.afterSync(f.store,f.proxy));
            REQUIRE(control.status().stage == Stage::Promoted);
            indices.push_back(f.store.instances()[f.store.slotOf(target)].materialIndex);
            materials.push_back(slotMaterial());
        }
        CHECK(control.status().unacquiredRedos == 2u);
        for (u32 k = 1; k <= 2; ++k) { // each application differs from the previous one (what its forced full uploaded)
            CAPTURE(k);
            const bool sameRecord = std::memcmp(&materials[k], &materials[k - 1], sizeof(GPUMaterial)) == 0;
            CHECK((indices[k] != indices[k - 1] || !sameRecord));
            if (mode == RtProxyTransition::Mask) CHECK(materials[k].alphaCutoff == (k % 2 ? 0.375f : 0.5f));
            if (mode == RtProxyTransition::Emissive) CHECK(materials[k].emissive[0] == (k % 2 ? 3.0f : 2.0f));
            if (mode == RtProxyTransition::Reassign) CHECK(indices[k] == (k % 2 ? indices[0] + 1 : indices[0])); // redo material
            if (mode == RtProxyTransition::FullUpload) CHECK(indices[k] > indices[k - 1]);                          // a new one
        }
        REQUIRE(control.afterReadback(f.store.instances(),f.store.materials(),true));
        CHECK(control.complete());
        CHECK(control.line().find(" unacquired_redo 2 | PASS") != std::string::npos);
    }
}

TEST_CASE("F16 closure OIT5 fifth review item 4: a forced full on the check frame fails, naming the frame; full buffers fail delta modes") {
    // beforeSync never applies the edit with a request pending; a request appearing after it (a broken invariant) must fail.
    // (FullUpload's edit grows the library: that sync rebuilds, which drops the request -- fifth review item 5 -- and uploads
    // everything as its own full, the mode's expected path.)
    for (auto mode : {RtProxyTransition::Mask,RtProxyTransition::Emissive,RtProxyTransition::Reassign,RtProxyTransition::FullUpload}) {
        CAPTURE(rtProxyTransitionName(mode));
        Fixture f;
        RtProxyTransitionCheck control;
        REQUIRE(control.arm(mode,f.ecs,f.scene,f.store,f.proxy));
        f.sync();
        REQUIRE(control.afterSync(f.store,f.proxy));
        REQUIRE(control.beforeSync(8,f.ecs,f.scene,f.store));
        REQUIRE(control.status().stage == Stage::Applied);
        f.store.requestFullUpload();
        f.sync();
        f.reload();
        if (mode == RtProxyTransition::FullUpload) {
            CHECK_FALSE(f.store.stats().forcedFull);
            CHECK_FALSE(f.store.fullUploadRequested());
            CHECK(control.afterSync(f.store,f.proxy));
            checkUploadPath(control,mode);
            continue;
        }
        REQUIRE(f.store.stats().forcedFull);
        CHECK_FALSE(control.afterSync(f.store,f.proxy));
        CHECK_FALSE(control.finish());
        CHECK(control.line().find(" | FAIL: forced full upload on the check frame 8") != std::string::npos);
    }
    // Control: without a forced full a delta-path mode still rejects full buffers -- a library growth (the FullUpload mode's own
    // path) under Mask expectations fails.
    Fixture f;
    RtProxyTransitionCheck control;
    REQUIRE(control.arm(RtProxyTransition::Mask,f.ecs,f.scene,f.store,f.proxy));
    f.sync();
    REQUIRE(control.afterSync(f.store,f.proxy));
    REQUIRE(control.beforeSync(8,f.ecs,f.scene,f.store));
    auto material = GPUMaterial{};
    material.baseColor[3] = 1;
    material.baseColorTex = material.normalTex = material.metallicRoughnessTex = material.occlusionTex = material.emissiveTex =
        INVALID_TEXTURE_INDEX;
    f.scene.addMaterial(material); // a library growth: full buffers, not forced
    f.sync();
    REQUIRE_FALSE(f.store.stats().forcedFull);
    REQUIRE(f.store.stats().fullMaterials);
    f.reload();
    CHECK_FALSE(control.afterSync(f.store,f.proxy));
    CHECK(control.line().find("material edit did not use material deltas") != std::string::npos);
}

TEST_CASE("RT proxy transition keeps a promotion whose own frame reached the GPU") {
    for (auto mode : {RtProxyTransition::Mask,RtProxyTransition::Emissive,RtProxyTransition::Reassign,RtProxyTransition::FullUpload}) {
        CAPTURE(rtProxyTransitionName(mode));
        Fixture f;
        RtProxyTransitionCheck control;
        f.stage(control,mode);
        f.reload();
        REQUIRE(control.afterSync(f.store,f.proxy));
        REQUIRE(control.beforeSync(9,f.ecs,f.scene,f.store)); // Frame 8 was submitted; frame 9 finds no drawable.
        f.sync();
        REQUIRE(control.afterSync(f.store,f.proxy));
        control.noteUnacquired();
        CHECK(control.status().stage == Stage::Promoted);
        CHECK(control.status().unacquiredRedos == 0u);
        CHECK(control.line().find(" applied 1 promoted 1 verified 0 ") != std::string::npos);
        REQUIRE(control.afterReadback(f.store.instances(),f.store.materials(),true));
        CHECK(control.complete());
        CHECK(control.line().find(" applied 1 promoted 1 verified 1 ") != std::string::npos);
    }
}

TEST_CASE("RT proxy transition cannot pass from a checker result alone") {
    Fixture f;
    RtProxyTransitionCheck control;
    REQUIRE(control.arm(RtProxyTransition::Mask,f.ecs,f.scene,f.store,f.proxy));
    CHECK(control.afterReadback(f.store.instances(),f.store.materials(),true));
    CHECK_FALSE(control.complete());
    CHECK_FALSE(control.finish());
    CHECK(control.line().find(" | FAIL") != std::string::npos);
}

TEST_CASE("RT proxy transition rejects missing promotion and stale GPU material") {
    SUBCASE("no engine reload") {
        Fixture f; RtProxyTransitionCheck control;
        f.stage(control,RtProxyTransition::Mask);
        CHECK_FALSE(control.afterSync(f.store,f.proxy));
        CHECK_FALSE(control.finish());
    }
    SUBCASE("GPU upload stale") {
        Fixture f; RtProxyTransitionCheck control;
        f.stage(control,RtProxyTransition::Emissive);
        f.reload();
        REQUIRE(control.afterSync(f.store,f.proxy));
        auto stale = std::vector<GPUMaterial>(f.store.materials().begin(),f.store.materials().end());
        for (auto& m : stale) m.emissive[0] = 0;
        CHECK_FALSE(control.afterReadback(f.store.instances(),stale,true));
        CHECK_FALSE(control.complete());
    }
    SUBCASE("actual RT checker failure") {
        Fixture f; RtProxyTransitionCheck control;
        f.stage(control,RtProxyTransition::FullUpload);
        f.reload();
        REQUIRE(control.afterSync(f.store,f.proxy));
        CHECK_FALSE(control.afterReadback(f.store.instances(),f.store.materials(),false));
    }
    SUBCASE("no measured proxy") {
        Fixture f; RtProxyTransitionCheck control;
        f.proxy = rtBuildProxyGeometry(f.scene);
        CHECK_FALSE(control.arm(RtProxyTransition::Mask,f.ecs,f.scene,f.store,f.proxy));
    }
}
