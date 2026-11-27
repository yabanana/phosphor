// F16 ticket 18b (engine side): the CSM rules of blended casters.  Portable doctests (no GPU): the portable rules of renderer/shadow_math.h,
// the four bench rigs through the real store, the launcher forms the runner side relies on and the source scans of the shader and host
// edits.  Every literal is typed from the ticket or the brief, never produced by the code under test.
#include "core/launch_options.h"
#include "null_texture_manager.h"
#include "renderer/gpu_types.h"
#include "renderer/rt_blend_rules.h"
#include "renderer/shadow_math.h"
#include "testbench/transmissive_shadow_validation.h"

#include "renderer/gpu_scene.h"
#include "renderer/scene_store.h"
#include "scene/ecs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

// ---- T1 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18b: shadowCasterCoverage and shadowCoverageActivates") {
    const u32 transmission = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;
    for (const u32 flags : {MATERIAL_FLAG_BLEND, MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED, MATERIAL_FLAG_BLEND | transmission, 0xFFFFFFFFu}) {
        CAPTURE(flags);
        CHECK(shadowCasterCoverage(flags));
    }
    const u32 five = MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_UNLIT | MATERIAL_FLAG_LAYER_TRANSFORM |
                     MATERIAL_FLAG_SCENE_THICKNESS;
    for (const u32 flags : {0u, MATERIAL_FLAG_DOUBLE_SIDED, MATERIAL_FLAG_TEXTURE_TRANSFORM, MATERIAL_FLAG_UNLIT, MATERIAL_FLAG_LAYER_TRANSFORM,
                            MATERIAL_FLAG_SCENE_THICKNESS, five, MATERIAL_FEATURES_ALL << MATERIAL_FEATURE_SHIFT, 0xFFFFFFFFu & ~MATERIAL_FLAG_BLEND}) {
        CAPTURE(flags);
        CHECK_FALSE(shadowCasterCoverage(flags));
    }
    // A blended AND transmissive material: both predicates hold (the order of the shader tests decides).
    CHECK(shadowCasterCoverage(MATERIAL_FLAG_BLEND | transmission));
    CHECK(shadowCasterTransmissive(MATERIAL_FLAG_BLEND | transmission, 0u, 0.0f));

    CHECK(shadowCoverageActivates(MATERIAL_FLAG_BLEND, 0.25f));
    CHECK(shadowCoverageActivates(MATERIAL_FLAG_BLEND, 1.0f));
    CHECK(shadowCoverageActivates(MATERIAL_FLAG_BLEND | MATERIAL_FLAG_DOUBLE_SIDED, 1e-6f));
    CHECK(shadowCoverageActivates(0xFFFFFFFFu, 0.5f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, 0.0f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, -0.0f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, -0.5f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_BLEND, std::numeric_limits<float>::quiet_NaN()));
    CHECK_FALSE(shadowCoverageActivates(0u, 1.0f));
    CHECK_FALSE(shadowCoverageActivates(MATERIAL_FLAG_DOUBLE_SIDED, 1.0f));
    CHECK_FALSE(shadowCoverageActivates(0xFFFFFFFFu & ~MATERIAL_FLAG_BLEND, 1.0f));
}

// ---- T2 ---------------------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 18b: shadowCorruption, the typed table and the identity with the base expression") {
    CHECK(shadowCorruption(0u, true, 0u) == 0u);
    CHECK(shadowCorruption(0u, true, 7u) == 5u);
    CHECK(shadowCorruption(0u, false, 7u) == 0u);
    CHECK(shadowCorruption(1u, true, 7u) == 1u);
    CHECK(shadowCorruption(4u, true, 7u) == 4u);
    CHECK(shadowCorruption(5u, true, 0u) == 0u);
    CHECK(shadowCorruption(5u, true, 7u) == 5u);
    CHECK(shadowCorruption(7u, false, 0u) == 0u);
    CHECK(shadowCorruption(0u, true, 8u) == 0u);
    CHECK(shadowCorruption(3u, false, 8u) == 3u);
    for (u32 l = 0u; l <= 7u; ++l) {
        for (const bool cascaded : {false, true}) {
            for (u32 t = 0u; t <= 12u; ++t) {
                if (cascaded && t == 7u) continue;
                CAPTURE(l);
                CAPTURE(cascaded);
                CAPTURE(t);
                CHECK(shadowCorruption(l, cascaded, t) == (l <= 4u ? l : 0u));
            }
        }
    }
    for (u32 l = 1u; l <= 4u; ++l) {
        CAPTURE(l);
        CHECK(shadowCorruption(l, true, 7u) == l);
    }
}

// ---- T5 ---------------------------------------------------------------------------------------------------------------------------

namespace {

// A bench set up on a CPU scene and synced into a store, as the engine does.
struct BenchRig {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    test::NullTextureManager textures;
    TransmissiveShadowValidation bench;
    explicit BenchRig(const std::string& name, bool gateOpen = true) : bench(name) {
        store.setBlendGate(gateOpen);
        bench.setup(ecs, scene, textures);
        store.sync(ecs, scene);
    }
    [[nodiscard]] std::vector<u32> validSlots() const {
        std::vector<u32> slots;
        const auto instances = store.instances();
        for (u32 i = 0; i < instances.size(); ++i)
            if ((instances[i].flags & INSTANCE_FLAG_VALID) != 0u) slots.push_back(i);
        return slots;
    }
    // The valid slots whose instance casts and whose material satisfies the predicate (mode 0: activates the map, 1: coverage caster,
    // 2: transmissive caster, the control).
    [[nodiscard]] u32 count(int mode) const {
        u32 n = 0;
        const auto instances = store.instances();
        const auto materials = store.materials();
        for (const u32 slot : validSlots()) {
            const GPUInstance& i = instances[slot];
            if ((i.flags & 2u) == 0u || i.materialIndex >= materials.size()) continue;
            const GPUMaterial& m = materials[i.materialIndex];
            bool hit = false;
            if (mode == 0) hit = shadowCoverageActivates(m.flags, m.baseColor[3]);
            else if (mode == 1) hit = shadowCasterCoverage(m.flags);
            else hit = shadowCasterTransmissive(m.flags, m.extensionIndex, m.alphaCutoff);
            if (hit) ++n;
        }
        return n;
    }
};

} // namespace

TEST_CASE("F16 18b: the rigs through the real store give the typed activation counts") {
    struct Row {
        const char* name;
        u32 activates, coverage;
        bool requested;
    };
    const std::array<Row, 4> rows{Row{"coverage-shadow-panes-sun", 5u, 5u, true}, Row{"coverage-shadow-opaque-twin", 4u, 4u, true},
                                  Row{"blend-ghost", 0u, 1u, true}, Row{"blend-ghost-none", 0u, 0u, false}};
    for (const Row& row : rows) {
        CAPTURE(row.name);
        {
            const BenchRig rig(row.name);
            CHECK(rig.count(0) == row.activates);
            CHECK(rig.count(1) == row.coverage);
        }
        {
            const BenchRig closed(row.name, false);
            CHECK(closed.count(0) == 0u);
            CHECK(closed.count(1) == 0u);
            CHECK(blendedCastersRequested(true, closed.store.blendedInstanceCount(), closed.store.heldBlendInstanceCount()) == row.requested);
            CHECK_FALSE(blendedCastersRequested(false, closed.store.blendedInstanceCount(), closed.store.heldBlendInstanceCount()));
        }
    }
    // The held counts of the closed gate: 5 / 4 / 1 / 0.
    const std::array<u32, 4> held{5u, 4u, 1u, 0u};
    for (size_t k = 0; k < rows.size(); ++k) {
        CAPTURE(rows[k].name);
        const BenchRig closed(rows[k].name, false);
        CHECK(closed.store.heldBlendInstanceCount() == held[k]);
    }
    // Control: the panes are not glass.
    {
        const BenchRig rig("coverage-shadow-panes-sun");
        CHECK(rig.count(2) == 0u);
    }
    // The F15 rigs: no map activation by this ticket.
    using Bench = TransmissiveShadowValidation;
    for (const auto& list : {Bench::scenarios(), Bench::indirectScenarios()}) {
        for (const std::string_view name : list) {
            const BenchRig rig{std::string(name)};
            CAPTURE(name);
            CHECK(rig.count(0) == 0u);
            CHECK(rig.count(1) == 0u);
        }
    }
}
