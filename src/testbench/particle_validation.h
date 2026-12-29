#pragma once

#include "core/types.h"
#include "renderer/particle_resim.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/testbench.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

// F16.3 (ticket 31a) particle bench (bench 2 with --material-scenario particles-pool | particles-pool-late | particles-budget).
// A bench class beside TransparencyValidation (ticket 04), not rows of it: its OIT tables, fixed camera and ten-name doctests are
// frozen.  Mirrored by tools/f16_keys/31a.py (tests/test_transparency_validation.cpp compares the names).
//   particles-pool       ticket 30's `pool` fixture (E0 / E1 / E2, rotated -90 deg about X), capacity 4096, a floor 10 x 10 m at y = 0,
//                        camera (0, 2, 8) -> (0, 1, 0); E1 is destroyed before step n = 300 and re-created before n = 301.
//   particles-pool-late  the same, the emitters created at frame 120 (frame-keyed: no step precedes it), the script keyed on the step
//                        index counted from the first executed step.
//   particles-budget     one alpha emitter (BOX centre (0, 1.5, -4), half extent (4, 2, 2), rate 32768 /s, lifetime 2 s) in front of an
//                        unlit backdrop 12 x 7 m at z = -3, camera (0, 1.5, 6) -> (0, 1.5, 0), capacity 65536; `/bg=1`: no emitter,
//                        `/n=1048576`: rate 524288 /s and capacity 1048576 (each field at most once, not both).
//   particles-pool/pause=1  (ticket 31b, particles-pool only, at most once) the same rig with TestBench::particlesPaused() true on frames
//                        400-429: the engine passes dt = 0 to the emitter table and the step, the pool holds at step 400.  The CPU run
//                        (runParticleRig, particle_resim_cli) is step-indexed and ignores the field.
//   particles-pool/orbit=1  (ticket 32, particles-pool only, at most once, combinable with /pause=1) the same rig with the camera on a
//                        circle of radius 8 m at height 2 m around (0, 1, 0), one revolution in 600 frames (the bench's scriptedCamera).
// Every material is unlit and opaque, environment 0, no light.
//
// Ticket 34 (collisionScenarios(), a second name list of the same bench, run only by script keys): the four bounce rigs share one emitter
// (POINT at (x, 4, 0), rate 60 /s, lifetime 4 s, velocity (0.5, 0, 0), radius 0.025 m, restitution 0.5, thickness 0.25 m, seed 41,
// EMITTER_FLAG_COLLIDE_DEPTH), capacity 4096 and the camera (0, 6, 8) -> (0, 0.5, 0).
//   particles-bounce            x = 0, an unlit floor 20 x 20 m at y = 0; `/mirror=1` mirrors the floor quad (scale x = -20)
//   particles-bounce-lit        the same with a lit floor (base colour 0.5, roughness 1, metallic 0) and one directional sun
//                               (direction normalize(0.3, -1, 0.2), colour 1, intensity 3)
//   particles-bounce-offscreen  a floor 100 x 100 m, the emitter at x = 30 (off screen); `/onscreen=1`: x = 0 (the control)
//   particles-bounce-late       particles-bounce with the emitter created at frame 60 (ParticleRigSpec::createFrame)
// Two fields: ParticleRigSpec::bounceFloor / bounceMirror / bounceLit / createFrame, and `collide` for `particles-budget/collide=1`
// (the budget emitter with EMITTER_FLAG_COLLIDE_DEPTH, thickness 0.25 m, restitution 0.5: the cost arm of ticket 34's band rotation).
//
// Ticket 33a (imageScenarios(), a third name list of the same bench, run only by script keys; no field): the image
// rigs of PAR-4, static particles (BOX centre (0, 1.5, 0), rate 2 /s, lifetime 60 s, velocity 0, gravity 0, colour and
// size constant over life) in front of the backdrop and under the camera of particles-budget, capacity 4096.
//   particles-image-sparse  three emitters, half extent (2.5, 1.2, 1), radius 0.5 m, colours (4, 0.5, 0.5) /
//                           (0.5, 3, 0.5) / (0.4, 0.6, 5), opacity 0.6 / 0.4 / 0.8, the third additive, seeds 21-23
//                           (12 particles at step 120)
//   particles-image-dense   four alpha emitters, half extent (2, 1, 1), radius 1.6 m, opacity 0.35, colours
//                           (3, 1, 0.5) / (0.5, 2, 1) / (1, 0.5, 4) / (2, 2, 2), seeds 31-34 (16 particles at step 120)
//
// Ticket 33b: `late=1` on either image rig (at most once): the same rig with the emitters created at frame 60
// (ParticleRigSpec::createFrame = ImageLateFrame, frame-keyed: no step precedes it), the fixture of the key particles-image-late.
//
// F16 ticket 35a (litScenarios(), a fourth name list of the same bench, run only by script keys): the lit rigs of PAR-5, one static lit
// emitter each (33a's static rule: lifetime 60 s, no motion; colour 0.9, opacity 0.8, EMITTER_FLAG_LIT), capacity 4096, lit opaque
// single-sided materials (metallic 0, roughness 1, no emission).
//   particles-lit-sun  BOX centre (0, 1, 0), half extent (2, 0, 1), rate 6 /s, radius 0.4 m, seed 51 (12 particles at step 120); a floor
//                      20 x 20 m at y = 0 and a blocker box 1.5 x 0.2 x 3 m at (-1, 2.5, 0), both of base colour 0.02; one directional
//                      sun, direction normalize(0.2, -1, 0.1), colour 1, intensity 10; environment 0; camera (0, 3.5, 5) -> (0, 1, 0).
//                      `late=1` (at most once): the emitter created at frame 60 (LitLateFrame), the fixture of particles-lit-sun-late.
//   particles-lit-gi   the open DDGI furnace: BOX centre (0, 1.8, 0), half extent (0.9, 0.45, 0.3), rate 3 /s, radius 0.3 m, seed 52 (12
//                      at step 256); two walls 0.1 x 1.2 x 2.4 m of base colour 1 at (-1.8, 1.8, 0) and (1.8, 1.8, 0); no floor, no light;
//                      declared environment 0.5 (environmentRadiance); camera (0, 1.8, 3) -> (0, 1.8, 0).
//   F16 closure attempt 7 (PAR-5 re-fixture, .scratch/f16/closure-a7/reports/PAR5.md): the ticket's sheet of 24 particles (rate 12 /s) made
//   gate (b)'s region of interest void by construction (1-pixel rims of 24 overlapping discs 11.4 % of the covered pixels, plus the
//   shadow-edge particles: kept 0.7229 < 0.9), and the furnace's coplanar sheet (half extent z 0) put every particle in one depth slice
//   (every overlap a depth tie: kept 0.4699).  The sun sheet keeps the first 12 births of the same seed (rate 6 /s); the furnace sheet
//   gets a depth extent of 0.3 m (x, y of every birth unchanged: BOX channels 3 and 4).  The clip below keeps the 12 /s sheet.
// `particles-budget/lit=1` (at most once, not with bg=1): the budget emitter with EMITTER_FLAG_LIT (the lit cost arm of the band rotation).
//
// F16 ticket 35b (mediaScenarios(), a fifth name list of the same bench, run only by script keys): the fog and soft-fade rigs of PAR-6 /
// PAR-7, 33a's three sparse emitters (static, the third additive, 12 particles at step 120), capacity 4096, unlit opaque surfaces of base
// colour 0.25.
//   particles-fog    the emitters and camera of particles-image-sparse; the backdrop at (0, 1.5, -30), 48 x 28 m (view depth 36 m).
//   particles-soft   the emitters' box centre (0, 0.3, 0), half extent (2.5, 0.3, 1), softDistance 0.5 m; a floor 30 x 30 m at y = 0;
//                    camera (0, 6, 2) -> (0, 0, 0).  `late=1` (at most once): the emitters created at frame 60 (SoftLateFrame).
// `particles-lit-sun/clip=1` (at most once, not with late=1): the particle clip of decision 04 item 5 -- particles-lit-sun (its lit sheet
// at the ticket's rate 12 /s: 24 lit births at step 120) plus one unlit
// ADDITIVE emitter (BOX centre (1.2, 1.6, 0.5), half extent (0.4, 0.2, 0), rate 3 /s, radius 0.25 m, colour (0.6, 0.8, 1), opacity 0.5,
// seed 53), capacity 30 (full at step 120), and the sun's travel direction clipLightDirection(n) at step n, set by update().
//
// SOURCE ONLY / NOT VERIFIED on a device until tools/f16_check.py has captured the rigs.

/// One emitter of a rig: the component and the transform of its entity.
struct ParticleRigEmitter {
    ParticleEmitterComponent component;
    glm::vec3                position{0.0f};
    glm::quat                rotation{1.0f, 0.0f, 0.0f, 0.0f};
};
EntityID spawnEmitter(ECS& ecs, const ParticleRigEmitter& emitter);

/// A 1 x 1 quad in the XY plane, normal +Z.
[[nodiscard]] MeshData unitQuad();

/// A rig with its `/key=value` fields resolved.  Portable: the same script drives the bench and `particle_resim_cli`.
struct ParticleRigSpec {
    std::string                   name;       // the full scenario string
    std::string_view              base;       // one of the three names
    bool                          bg = false; // /bg=1: no emitter
    bool                          bigPool = false; // /n=1048576
    u32                           capacity = 0;  // the capacity the rig's commands use (--particle-capacity)
    bool                          late = false;  // the emitters are created at frame 120 instead of at load
    bool                          pause = false; // /pause=1 (particles-pool only, ticket 31b): frames 400-429 hold the clock
    bool                          orbit = false; // /orbit=1 (particles-pool only, ticket 32): the orbit camera
    bool                          script = false; // the E1 destroy / create script of the `pool` fixture
    std::vector<ParticleRigEmitter> emitters;
    glm::vec3                     cameraPosition{0.0f};
    glm::vec3                     cameraTarget{0.0f};
    bool                          floor = false;    // 10 x 10 m quad at y = 0
    bool                          backdrop = false; // 12 x 7 m quad at z = -3
    float                         bounceFloor = 0.0f; // ticket 34: side of the floor quad at the origin (> 0: a bounce rig)
    bool                          bounceMirror = false; // ticket 34: the floor quad is mirrored (scale x = -side)
    bool                          bounceLit = false; // ticket 34: lit floor and one directional sun
    u32                           createFrame = 0; // ticket 34: the emitters are created at this frame (0 = at load)
    bool                          collide = false; // ticket 34: particles-budget/collide=1
    bool                          litSun = false;     // F16 ticket 35a: particles-lit-sun (dark lit floor, blocker box, one sun)
    bool                          litGi = false;      // F16 ticket 35a: particles-lit-gi (the two albedo-1 walls of the open furnace)
    float                         environment = 0.0f; // F16 ticket 35a: the declared environment radiance
    bool                          fogBackdrop = false; // F16 ticket 35b: particles-fog's backdrop (48 x 28 m at z = -30)
    bool                          softFloor = false;   // F16 ticket 35b: particles-soft's floor (30 x 30 m at y = 0)
    bool                          clipLight = false;   // F16 ticket 35b: particles-lit-sun/clip=1 (the moving sun)
};

/// The emitter script of a rig on an ECS (steps keyed on the step index of ticket 30's rule 6).
class ParticleRigScript {
public:
    /// `seedOffset` is added to emitter 0's seed (the negative control of the count keys).
    explicit ParticleRigScript(ParticleRigSpec spec, u32 seedOffset = 0);
    /// Creates every emitter of the spec (ascending order).
    void createEmitters(ECS& ecs);
    /// The `pool` script: E1 destroyed before n = 300, re-created with the same parameters before n = 301; each action is applied
    /// once even when `n` repeats (held frames).
    void beforeStep(ECS& ecs, u64 n);

    [[nodiscard]] const ParticleRigSpec& spec() const { return spec_; }
    [[nodiscard]] EntityID entity(u32 index) const { return entities_.at(index); }
    [[nodiscard]] bool created() const { return created_; }

private:
    ParticleRigSpec       spec_;
    std::vector<EntityID> entities_;
    bool                  created_ = false;
    bool                  destroyedE1_ = false;
    bool                  recreatedE1_ = false;
};

class ParticleValidation final : public TestBench {
public:
    explicit ParticleValidation(std::string scenario);
    /// The three names, optionally followed by `/bg=1` or `/n=1048576` on particles-budget (each at most once, not both) or by `/pause=1` on
    /// particles-pool (ticket 31b, at most once).
    [[nodiscard]] static bool validScenario(std::string_view scenario);
    [[nodiscard]] static std::span<const std::string_view> scenarios();
    /// Ticket 34: the four bounce rigs, a second name list of the same bench (run only by script keys, not in scenarios()).
    [[nodiscard]] static std::span<const std::string_view> collisionScenarios();
    /// Ticket 33a: the two image rigs of PAR-4, a third name list of the same bench (run only by script keys, not in scenarios()).
    [[nodiscard]] static std::span<const std::string_view> imageScenarios();
    /// F16 ticket 35a: the two lit rigs of PAR-5, a fourth name list of the same bench (run only by script keys, not in scenarios()).
    [[nodiscard]] static std::span<const std::string_view> litScenarios();
    /// F16 ticket 35a: the declared environment radiance of a scenario (0.5 for particles-lit-gi; 0 for every other name, unknown included).
    [[nodiscard]] static float environmentRadiance(std::string_view scenario);
    /// F16 ticket 35b: the fog and soft-fade rigs of PAR-6 / PAR-7, a fifth name list of the same bench (script keys only, not in scenarios()).
    [[nodiscard]] static std::span<const std::string_view> mediaScenarios();
    /// F16 ticket 35b: the clip's sun travel direction at step n: normalize(0.2 + 0.6 sin(2 pi (n - ClipFirstStep) / ClipPeriod), -1, 0.1),
    /// computed in double.
    [[nodiscard]] static glm::vec3 clipLightDirection(u64 n);
    /// Declared constants of a scenario (throws std::invalid_argument when unknown).
    [[nodiscard]] static ParticleRigSpec spec(std::string_view scenario);

    void setup(ECS&, GpuScene&, TextureManager&) override;
    void update(float dt, ECS& ecs) override;
    /// Rule 6 of ticket 30: the number of steps executed so far, set by the engine before `update`.  The scripts key on it.
    void setSimulationStep(u64 n) override { step_ = n; }
    /// Ticket 31b (review M5): `/pause=1` holds the particle clock on frames 400-429 (update calls 401-430).
    [[nodiscard]] bool particlesPaused() const override {
        return script_.spec().pause && updates_ > PauseFirstFrame && updates_ <= PauseFirstFrame + PauseFrames;
    }
    [[nodiscard]] const char* getName() const override { return name_.c_str(); }
    [[nodiscard]] const char* assetSource() const override { return "procedural-particle-validation-v1"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override;
    /// Ticket 32: the orbit camera of `/orbit=1` (frame-keyed: the time is unused); false on every other rig.
    bool scriptedCamera(double, glm::vec3& position, glm::vec3& target, bool& cut) const override;
    /// The frame whose camera is used: `frame` without pause; with pause the camera holds the frame of 400 on frames 400-430.
    [[nodiscard]] static u32 orbitFrame(u32 frame, bool pause);
    /// The orbit camera of `frame` (angle = 2 pi orbitFrame / OrbitFrames, computed in double).
    static void orbitCamera(u32 frame, bool pause, glm::vec3& position, glm::vec3& target);
    /// One revolution of the orbit, in frames.
    static constexpr u32 OrbitFrames = 600;
    /// The orbit radius in metres.
    static constexpr float OrbitRadius = 8.0f;

    [[nodiscard]] std::string_view scenario() const { return scenario_; }
    [[nodiscard]] const ParticleRigScript& script() const { return script_; }

    /// The frame (0-based call of `update`) at which the late rig creates its emitters.
    static constexpr u32 LateCreationFrame = 120;
    /// The pause window of `/pause=1`: frames 400-429 (after the step-keyed destroy / re-create of E1 at steps 300 / 301).
    static constexpr u32 PauseFirstFrame = 400;
    static constexpr u32 PauseFrames = 30;
    /// Ticket 34: the frame at which particles-bounce-late creates its emitter.
    static constexpr u32 BounceLateFrame = 60;
    /// F16 ticket 33b: the frame at which `particles-image-sparse/late=1` (and the dense twin) creates its emitters (the late image key).
    static constexpr u32 ImageLateFrame = 60;
    /// F16 ticket 35a: the frame at which particles-lit-sun/late=1 creates its emitter (the late lit key).
    static constexpr u32 LitLateFrame = 60;
    /// F16 ticket 35b: the frame at which particles-soft/late=1 creates its emitters (the late soft key).
    static constexpr u32 SoftLateFrame = 60;
    /// F16 ticket 35b: the clip's light sweep: phase 0 at step ClipFirstStep (the pool is full), one period every ClipPeriod steps.
    static constexpr u64 ClipFirstStep = 120;
    static constexpr u64 ClipPeriod = 240;
    static constexpr float Step = 1.0f / 60.0f;

private:
    std::string       scenario_, name_;
    ParticleRigScript script_;
    u64               step_ = 0;
    u32               updates_ = 0;
    EntityID          clipSun_ = INVALID_ENTITY; // F16 ticket 35b: the moving sun of particles-lit-sun/clip=1
};

/// The result of one CPU run of a rig (ParticleResim, ticket 30) over `steps` steps of 1/60 s.
struct ParticleRigRun {
    u32                         capacity = 0;
    u64                         steps = 0;
    u32                         alive = 0;
    u64                         spawned = 0, dropped = 0, died = 0; // sums over the slots, cumulative
    std::vector<ParticleResim::Counters> counters; // per slot, cumulative
    std::vector<GPUParticle>    pool;              // the alive particles, pool order
};

/// Runs a rig on the CPU: an ECS, every rig's emitters created before step 0 (the late rig's frame 120 is the engine's only: no step
/// precedes it), then per step n `beforeStep(n)`, `EmitterTable::sync(1/60)`, `ECS::endFrame()`, `ParticleResim::step`, `perStep`.
/// Throws std::invalid_argument for an unknown scenario.
[[nodiscard]] ParticleRigRun runParticleRig(std::string_view scenario, u64 steps, u32 seedOffset = 0,
                                            const std::function<void(u64, const ParticleResim&)>& perStep = {});

/// Ticket 34: the options of a CPU run (the analytic plane of PAR-3 and the restitution of its control).
struct ParticleRigRunOptions {
    u32                  seedOffset = 0;
    const PlaneCollider* collider = nullptr; // ParticleResim::Params::collider
    float                restitution = -1.0f; // >= 0: every emitter's restitution (control restitution-1)
};
/// runParticleRig with the options (its body copied; the spec's emitters get `restitution` before the script is built).
[[nodiscard]] ParticleRigRun runParticleRigWith(std::string_view scenario, u64 steps, const ParticleRigRunOptions& options,
                                                const std::function<void(u64, const ParticleResim&)>& perStep = {});

} // namespace phosphor
