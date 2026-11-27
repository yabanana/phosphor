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

// ---- T4 ---------------------------------------------------------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

using Args = std::vector<std::string>;

void append(Args& a, const Args& more) { a.insert(a.end(), more.begin(), more.end()); }

// Appends the extras; an option already present has its value replaced (a flag without a value is appended once).
void apply(Args& a, const Args& extra) {
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2u : 1u;
    }
}

Args f15CsmCommand(const Args& extra) {
    Args a = {"--scene", "procedural", "--bench", "2", "--material-scenario", "coverage-shadow-panes-sun", "--render-path", "visibility",
              "--geometry-path", "mesh", "--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
              "--lighting-denoise", "off", "--reflection-samples", "8", "--lighting-seed", "1", "--post", "--upscaler", "native", "--resolution",
              "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--debug-lighting", "1",
              "--pipeline-sync", "--specular-ms", "on", "--capture-linear", "OUT/coverage/engine.pfm", "--capture-linear-frame", "127",
              "--capture-linear-accumulate", "8", "--capture-linear-signal", "hdr", "--export-reference", "OUT/coverage/snapshot",
              "--export-reference-frame", "127", "--report", "OUT/coverage/report.json"};
    apply(a, extra);
    return a;
}

Args ghostCsmCommand(const std::string& scenario, const Args& extra) {
    Args a = {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
              "--resolution", "1280x720", "--frames", "64", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
              "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
    append(a, {"--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise",
               "off", "--atmosphere", "on", "--atmo-freeze-clock", "--fog", "on", "--clouds", "off"});
    apply(a, extra);
    return a;
}

bool accepted(const Args& command, std::string& error) {
    LaunchOptions o;
    return parseArgs(command, o, error);
}

void expectAccepted(const Args& command, const std::string& label) {
    std::string error;
    const bool ok = accepted(command, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

void expectRefused(const Args& command, const std::string& label, const std::string& fragment) {
    std::string error;
    const bool ok = accepted(command, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK_FALSE(ok);
    CHECK(error.find(fragment) != std::string::npos);
}

} // namespace

TEST_CASE("F16 18b: the launcher accepts every command of the runner side and refuses the declared ones") {
    const Args control = {"--debug-transparency-corrupt", "caster-opaque"};
    expectAccepted(f15CsmCommand({}), "f15 csm plain");
    expectAccepted(f15CsmCommand(control), "f15 csm caster-opaque");
    for (const char* extra : {"--shadow-cache", "--force-family", "--debug-async-compute", "--debug-graph-transients"}) {
        Args e;
        if (std::string(extra) == "--shadow-cache") e = {extra, "on"};
        else if (std::string(extra) == "--force-family") e = {extra, "apple9"};
        else e = {extra};
        expectAccepted(f15CsmCommand(e), extra);
        Args withControl = e;
        append(withControl, control);
        expectAccepted(f15CsmCommand(withControl), extra);
    }
    expectAccepted(ghostCsmCommand("blend-ghost", {}), "ghost csm plain");
    expectAccepted(ghostCsmCommand("blend-ghost", {"--debug-transmittance-map", "off"}), "ghost csm transmittance map off");
    expectAccepted(ghostCsmCommand("blend-ghost", control), "ghost csm caster-opaque");
    expectAccepted(ghostCsmCommand("blend-ghost-none", {}), "ghost none csm plain");

    // Refusals: each differs from an accepted command by the named options only.
    expectRefused(f15CsmCommand({"--rt", "on", "--shadows", "rt", "--shadow-cache", "on"}), "shadow cache without csm",
                  "--shadow-cache on requires --shadows csm");
    expectRefused(ghostCsmCommand("blend-ghost", {"--rt", "on", "--shadows", "rt", "--debug-transmittance-map", "off"}), "map off without csm",
                  "--debug-transmittance-map off requires --shadows csm");
    {
        Args off = {"--shadows", "off"};
        append(off, control);
        expectRefused(ghostCsmCommand("blend-ghost", off), "caster-opaque without shadows", "requires --shadows rt|csm");
    }
}
