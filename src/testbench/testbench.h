#pragma once

#include "core/oit_order.h"
#include "core/types.h"
#include "testbench/corpus_rig.h"
#include "testbench/million_instances_params.h"
#include <glm/glm.hpp>
#include <memory>
#include <optional>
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

/// What the engine knows when it updates the active bench.
struct BenchStep {
    u32    update = 0;          // updates of this bench before this one, frames without a drawable included
    double before = 0, now = 0; // simulated seconds since the bench started, at the end of the last update and of this one
    float  dt     = 0;          // now - before
    u64    particleStep = 0;    // particle steps executed so far
    u64    frame        = 0;    // frames presented so far, warm-up included
    // The scene after the last frame:
    u32    heldEdits       = 0; // material edits and placements that wait for their pipelines
    u32    routedInstances = 0; // instances drawn by the raster transport
    u32    featureUnion    = 0; // features that the pipelines in use must have
};

/// What an update did beyond the scene itself.
struct BenchEvents {
    bool toggled = false;         // a scripted edit: the frame is recorded as a switch from the bench to itself
    u32  timedOutAfter = 0;       // the updates a flip waited before the bound released it, which fails the run (0 = none)
    bool particlesPaused = false; // the emitters and the particle step get dt = 0
};

/// What a scripted camera sees.  A change of `index` from an update to the next is a teleport: the renderer resets its temporal history.
struct CameraShot {
    glm::vec3 position, target;
    u32       index = 0;
};

// ---------------------------------------------------------------------------
// TestBench -- abstract base for demo scenes.
// ---------------------------------------------------------------------------

class TestBench {
public:
    virtual ~TestBench() = default;
    [[nodiscard]] virtual const char *assetSource() const { return "procedural"; }

    /// Populate the ECS and upload geometry/materials to the GPU scene.  Called once per object, on an empty ECS and
    /// GPU scene: a bench may treat every entity as its own.
    virtual void setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) = 0;

    /// Moves the scene on by one step and says what the engine must know of it.  The default is a static scene.
    virtual BenchEvents update(const BenchStep& /*step*/, ECS& /*ecs*/) { return {}; }

    /// Display name shown in the UI.
    [[nodiscard]] virtual const char* getName() const = 0;

    /// Suggested initial camera placement.
    [[nodiscard]] virtual CameraSetup getDefaultCamera() const = 0;

    /// Asked when the run is over: the updates that a flip which is due has waited without firing, which means that the run cut the
    /// schedule short; nothing when no flip is due.
    [[nodiscard]] virtual std::optional<u32> pendingToggle() const { return std::nullopt; }

    /// F16 closure (rule O7): true when the bench creates decal entities after `setup` (an appearance or a toggle script), so the engine
    /// takes the decal module's buffers at scene load instead of inside the measured frames of the update that creates the first row.
    [[nodiscard]] virtual bool createsDecalsLate() const { return false; }

    /// Where a scripted camera stands on update `update` (0-based), `time` simulated seconds after the bench started; nothing when the
    /// user's camera is used.  A function of the two alone: the engine compares two consecutive updates to find a cut.
    [[nodiscard]] virtual std::optional<CameraShot> scriptedCamera(double time, u32 update) const {
        (void)time;
        (void)update;
        return std::nullopt;
    }
};

/// What the command line can change in a bench; each bench reads its own fields.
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
    MillionInstancesParams million;
    bool cullingScript = false; // --culling-script: bench 7's scripted F6 scenario
};

/// Factory: create a concrete TestBench by type enum.
std::unique_ptr<TestBench> createTestBench(TestBenchType type);
std::unique_ptr<TestBench> createTestBench(TestBenchType type, const TestBenchParams& params);

} // namespace phosphor
