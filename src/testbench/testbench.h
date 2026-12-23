#pragma once

#include "core/oit_order.h"
#include "core/types.h"
#include "testbench/corpus_rig.h"
#include <glm/glm.hpp>
#include <memory>
#include <string>

namespace phosphor {

class ECS;
class GpuScene;
class TextureManager;

// ---------------------------------------------------------------------------
// TestBenchType -- enumerates the built-in demo scenes.
// ---------------------------------------------------------------------------

enum class TestBenchType : int {
    TorusDemo   = 0,
    PBRGrid     = 1,
    StressTest  = 2,
    SceneViewer = 3,
    ManyLights  = 4,
    CornellBox  = 5,
    CullingViz  = 6,
    MillionInstances = 7,
    COUNT
};

/// Human-readable name for a test bench type.
const char* testBenchName(TestBenchType type);

// Overloads used by UIPanels (linked against, declared extern in ui_panels.cpp)
const char* testBenchName(int index);
int testBenchCount();

// ---------------------------------------------------------------------------
// CameraSetup -- initial camera placement returned by each test bench.
// ---------------------------------------------------------------------------

struct CameraSetup {
    glm::vec3 position{0.0f, 2.0f, 5.0f};
    glm::vec3 target{0.0f, 0.0f, 0.0f};
    float     distance = 5.0f;
    bool      orbit    = false; // true = orbit camera, false = FPS camera
};

// ---------------------------------------------------------------------------
// TestBench -- abstract base for demo scenes.
// ---------------------------------------------------------------------------

class TestBench {
public:
    virtual ~TestBench() = default;
    [[nodiscard]] virtual const char *assetSource() const { return "procedural"; }

    /// Populate the ECS and upload geometry/materials to the GPU scene.
    virtual void setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) = 0;

    /// Per-frame update (animations, rotations, etc.).
    virtual void update(float dt, ECS& ecs) = 0;

    /// F16 ticket 31a (step contract rule 6 of ticket 30): the number of particle steps executed so far, set by the engine before
    /// every `update`.  A bench that scripts its emitters keys the script on it (not on the frame, which held frames shift).
    virtual void setSimulationStep(u64 step) { (void)step; }

    /// F16 ticket 31b (review M5): true while the bench holds the particle clock; the engine then passes dt = 0 to the emitter table and
    /// the particle step (ticket 30 rules 1, 5, 6). Read after every `update`. Only the pause variant of the particle bench overrides it.
    [[nodiscard]] virtual bool particlesPaused() const { return false; }

    /// Called before the engine clears the ECS and the GPU scene: override only to release what the bench holds outside them.
    virtual void teardown(ECS& ecs, GpuScene& gpuScene) {
        (void)ecs;
        (void)gpuScene;
    }

    /// Display name shown in the UI.
    [[nodiscard]] virtual const char* getName() const = 0;

    /// Suggested initial camera placement.
    [[nodiscard]] virtual CameraSetup getDefaultCamera() const = 0;

    /// F16 ticket 04: true once after an `update` that toggled the scene (a material edit, a visibility flip), so the engine
    /// records the frame as a switch event with `fromBench == toBench` and `analyzeHitches` applies unchanged
    /// (tools/f16_activation_check.sh).  Reading clears it.
    virtual bool takeToggleEvent() { return false; }

    /// F16 R7 (third closing review, item 1): called right before every `update` with the index of the frame being produced (the
    /// engine's presented frames, warm-up included) and the materials whose BLEND edit the gate holds after the previous frame's sync
    /// (SceneStore::heldBlendMaterialCount): a bench can sequence an edit after an earlier held edit has been APPLIED.  F16.46 (WP EXCL
    /// review): activation-toggle defers its next flip on it (testbench/toggle_schedule.h).
    virtual void observeBlendGate(u64 frame, u32 heldBlendMaterials) {
        (void)frame;
        (void)heldBlendMaterials;
    }
    /// F16 R7 residual review N1: called right before observeBlendGate with the instances drawn routed after the previous frame's sync
    /// (SceneStore::rasterTransportInstances): a bench can check that no part of a held delta moves the route.
    virtual void observeRoutedInstances(u32 routedInstances) { (void)routedInstances; }
    /// F16.46 (WP UNION) review round 3 (L1): called with observeRoutedInstances, the pipeline feature union after the previous frame's
    /// sync (SceneStore::pipelineFeatureUnion): route-toggle/hold=K reports the union at its edit and at its apply.
    virtual void observePipelineUnion(u32 pipelineUnion) { (void)pipelineUnion; }
    /// F16.46: the updates a flip waited before ActivationToggleWaitBound released it, 0 when none did.  Read after every `update`;
    /// reading clears it.
    virtual u32 takeToggleTimeout() { return 0; }
    /// F16.46: read when the run is over: true when a flip is due but never fired (the schedule was cut), `waited` its updates waited.
    virtual bool pendingToggle(u32& waited) const {
        waited = 0;
        return false;
    }

    /// F16 closure (rule O7): true when the bench creates decal entities after `setup` (an appearance or a toggle script), so the engine
    /// takes the decal module's buffers at scene load instead of inside the measured frames of the update that creates the first row.
    [[nodiscard]] virtual bool createsDecalsLate() const { return false; }

    /// F6: a scripted camera for the simulated time `t` (seconds since the
    /// bench started).  Returns false when the bench has none (the user
    /// camera is used).  `cut` is set on the frame the script teleports the
    /// camera (the renderer resets its temporal history).
    virtual bool scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut) const {
        (void)t;
        (void)position;
        (void)target;
        (void)cut;
        return false;
    }
};

/// F5.6: parameters of the benches that take any (bench 8, "1M Instances");
/// the other benches ignore them.  Zero / negative = the bench's default.
struct TestBenchParams {
    std::string scenePath;
    std::string terrainTexturesPath;   // F15.4 ticket 23: unpacked CC0 terrain sets (empty = the procedural stand-ins)
    std::string materialOverridesPath; // F15.1: applied by the scene viewer over the loaded glTF (empty = none)
    CorpusRigRequest corpusRig;        // F15.3 ticket 22: declared rig and bounds framing of the Khronos corpus run
    std::string lightingScenario,reflectionScenario,materialScenario;
    bool materialMotion = false;     // F15.1 (ticket 17/18): --material-motion (camera orbit on a material scenario)
    bool transmissionMotion = false; // F15.1 ticket 13: --transmission-motion (camera orbit + moving emissive panel on a transmission fixture)
    u32 materialToggleEvery = 0; // F15.1: specular grids edit/toggle the extension every N frames (0 = never)
    u32 runUpdates = 0;          // F16 R7 residual review: --warmup + --frames of a benchmark run (0 = interactive, unbounded)
    OitOrder oitOrder;           // F16 ticket 03: --debug-oit-order, the creation order of the transparency bench's blended instances (04)
    u32 localLightCount = 1024;
    bool areaLights = false, stationaryLights = false;
    u32   instances         = 0;     // --instances
    u32   meshes            = 0;     // --scene-meshes
    float dynamicCpuPercent = -1.0f; // --dynamic-cpu (0..100)
    u32   churn             = 0;     // --churn: instances destroyed + created per frame
    u32   blendEvery        = 0;     // --scene-blend: every N-th library material BLEND (F16 closure, OIT5; 0 = none)
    u32   burst             = 0;     // --scene-burst: extra leaf instances created once (F16 closure, OIT5 fifth review; 0 = none)
    u32   burstAt           = 0;     // --scene-burst-at: the bench update (0-based, every iteration) that creates them
    // F16 closure (OIT5, sixth review): rigs of the GPU scene upload paths (bench 8 only; defaults = the fifth-review burst).
    u32   burstCount        = 1;     // --scene-burst-count: bursts, burstEvery updates apart
    u32   burstEvery        = 0;     // --scene-burst-every: updates between bursts (>= 1 when burstCount > 1)
    u32   burstMesh         = ~0u;   // --scene-burst-mesh K: burst k's roots all use mesh (K + k) % meshes (~0u = random)
    u32   burstMaterial     = 0;     // --scene-burst-material: 0 random (~1 % own, the default), 1 own (every root), 2 none
    bool  burstMotion       = false; // --scene-burst-motion: burst roots carry a MotionComponent (OIT5 seventh review)
    bool  staticHierarchy   = false; // --scene-static-hierarchy: the satellites hang off static roots instead of moving ones
    bool  staticTouch       = false; // --scene-static-touch: every static parent moves once, on update 0 (its children recomputed)
    bool  cullingScript     = false; // --culling-script: bench 7's scripted F6 scenario
};

/// Factory: create a concrete TestBench by type enum.
std::unique_ptr<TestBench> createTestBench(TestBenchType type);
std::unique_ptr<TestBench> createTestBench(TestBenchType type, const TestBenchParams& params);

} // namespace phosphor
