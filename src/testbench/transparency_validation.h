#pragma once

#include "core/oit_order.h"
#include "core/types.h"
#include "scene/procedural.h"
#include "testbench/material_validation.h"
#include "testbench/particle_validation.h" // F16 ticket 45: costEmitters()
#include "testbench/testbench.h"
#include "testbench/toggle_schedule.h"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace phosphor {

// F16.1 (ticket 04) transparency validation bench (bench 2 with --material-scenario oit-NAME[/key=value...]).  Frozen blending
// arrays for the OIT gates of decision 12: an opaque unlit checker backdrop at z = -3 behind blended unlit planes (P0..P7, all
// through one centre, so the engine's back-to-front sort of ticket 11 ties) or screen-aligned quads (Q0..Q63 from an integer
// generator).  1280x720, camera (0, 1, 5) looking at (0, 1, 0), vertical field of view 60 degrees, no lights (except the lit
// `/light=1` variant), environment 0.  Every blended primitive is an instance of ONE shared unit-quad mesh with its own library
// material (lowered unlit, authored with the description's alphaMode blend which sets MATERIAL_FLAG_BLEND), so all instances of a rig fall in one SceneStore bucket
// and their slots follow entity creation order, which `--debug-oit-order` (TestBenchParams::oitOrder) controls.
// Mirrored by tools/f16_keys/*.py (tests/test_transparency_validation.cpp compares the names).
//
// SOURCE ONLY / NOT VERIFIED on a device until tools/f16_check.py has captured the rigs.

/// One blended plane of the frozen table: the unit quad scaled to a half extent, centred on C = (0, 1, 0), rotated by
/// R = Ry(yaw) * Rx(pitch).
struct TransparencyPlane {
    glm::vec3 colour{1.0f};
    float     alpha = 1.0f;
    float     yawDegrees = 0.0f;
    float     pitchDegrees = 0.0f;
};

/// One screen-aligned quad: a pixel rectangle [x0, x1) x [y0, y1) (edges on multiples of 16 px, clipped to the screen) seen at
/// the view distance `distance` (metres along the camera axis).
struct TransparencyQuad {
    i32       x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    glm::vec3 colour{1.0f};
    float     alpha = 1.0f;
    float     distance = 3.0f;
};

/// F16 ticket 19: one quad of the cull-class rigs: the unit quad scaled to `side` metres (x scale -side when `mirrored`: a negative
/// determinant, INSTANCE_FLAG_MIRRORED), centred on `centre`, facing +z (`facesCamera`) or turned 180 degrees about +y (facing -z), with a
/// double-sided material when `doubleSided`.
struct CullQuad {
    glm::vec3 centre{0.0f};
    float     side = 1.0f;
    bool      facesCamera = true;
    bool      mirrored = false;
    bool      doubleSided = false;
    glm::vec3 colour{1.0f};
};

/// A rig with its `/key=value` fields resolved.
struct TransparencyScenarioSpec {
    enum class QuadOrder { Generated, Sorted, Front };
    std::string name;            // the full scenario string
    std::string_view base;       // one of the ten names or pyr-checker (the test environment rig is oit-backdrop)
    u32  planes = 0;             // P0..P(planes-1)
    u32  quads = 0;              // Q0..Q(quads-1)
    bool absorbers = false;      // the quads have colour 0
    bool occluder = false;       // the opaque quad of oit-occluded
    QuadOrder quadOrder = QuadOrder::Generated;
    bool dup = false;            // /dup=1: P0 is created twice
    bool bg = false;             // /bg=1: no blended primitive
    bool light = false;          // /light=1: lit materials, planes of half extent 2 m, one point light
    bool pyramidChecker = false; // F16 ticket 23: the pyr-checker rig (no blended primitive)
    bool paneRoom = false;       // F16 ticket 20a: pane-room (/bg=1: without the panes)
    bool clipOrbit = false;      // F16 ticket 20b: clip-blend-orbit (pane-room's room, lit panes, pane A textured, the orbit camera)
    bool clipGlass = false;      // F16 ticket 26b: clip-glass-orbit (clip-blend-orbit's room, lights and orbit; pane G of raster glass, a checker wall)
    std::string_view fog;        // F16 ticket 17: fog-pane | fog-pane-bg | fog-pane-black | fog-pane-400, empty otherwise
    bool fogOpaque = false;      // F16 ticket 17: fog-pane-400/opaque=1
    bool latticeQuads = false;   // F16 ticket 11: oit-quads/n=N, Q0..Q(N-1) of latticeQuads(N) (quads = N)
    std::string_view route;      // F16 ticket 24: route-glass | route-twin-blend | route-mixed | route-toggle, empty otherwise
    bool mirror = false;         // F16 ticket 24: /mirror=1: the slab scaled (-1, 1, RouteSlabDepth)
    // F16 R7 (review findings 2 and 4): route-toggle fields.  /routed=1: the slab and the sphere are blended (routed under --transmission
    // auto) and the cells lit (featureless), so the pane is the only featured material that can reach the visibility buffer; /blend=1: the pane starts blended (with
    // /routed=1 every featured material is routed at the load); /thin=1: the pane also carries a weight-1 thin subsurface lobe.
    bool routeRouted = false;
    bool routeBlend = false;
    bool routeThin = false;
    // F16 R7 (second review, finding 1): /strip=1 (alone): the cells lit and the slab and the sphere without transmission (featureless),
    // so the pane is the only featured material, and the toggle removes and restores the pane's extension instead of flipping BLEND: the
    // FULL feature union goes TRANS -> 0 -> TRANS (a latched lobe guide with an empty union, then a resize).
    bool routeStrip = false;
    // F16 R7 (third review, finding 1): /solo=1 (without /routed=1 or /strip=1): the cells lit and the slab and the sphere blended
    // WITHOUT transmission (featureless, in the BLEND list, never routed), so the pane is the only routable instance and the only featured
    // material.  With /blend=1 the pane is blended (routed) from the load: the first toggle un-blends it, which activates the lobe guide
    // (full union) and takes the list bits from BLEND | RASTER_TRANSPORT to BLEND in the same frame.  Without /blend=1 (third closing
    // review, item 4) the pane starts opaque: a BLEND-only load whose first toggle routes the pane through a new BLEND edit.
    bool routeSolo = false;
    // F16 R7 (second closing review, item 1): /late=1 (alone, or with /declared=1): the slab and the sphere keep plain route-toggle's
    // library materials as liquids (transmission and a scene-depth volume thickness, ticket 28; NOT blended: routed as liquids) and the
    // pane's entity material has no transmission (never routed), opaque at the load: a routed load without a blended material, so
    // TRANSPARENCY_BLEND is not reachable at the load.  The schedule replaces the toggle: update N (= --material-toggle-every) blends the pane (a run-time BLEND add while the
    // slab and the sphere are routed), update N + 1 destroys the slab and the sphere (an un-routing edit, never held: the list bits go to
    // BLEND; their library materials stay, so no feature union changes), nothing after.  /declared=1: the pane is blended at the load,
    // update N changes nothing, update N + 1 is the same: the reference whose final frame the run-time add must equal.
    bool routeLate = false;
    bool routeLateDeclared = false;
    // F16 R7 residual review (generalised routed hold): /hold=K (alone): /solo=1's BLEND-only load (the slab and the sphere blended and
    // featureless, the pane opaque and transmissive) plus two unused library materials -- route-hold-volume (opaque, transmission and a
    // volume: TRANSMISSION | VOLUME are in the feature union from the load) and route-hold-glass (blended and transmissive: routed once
    // instanced) -- and one routed delta at update N (= --material-toggle-every) instead of the toggle, observed until applied
    // ("ROUTE-HOLD K add-frame A applied-frame P held-observed H", or "ROUTE-HOLD FAIL" past the bound): trans (the slab's library
    // material gains transmission), liquid (transmission and a scene-depth volume: a routed liquid, the opaque depth copy), thick (the
    // pane's entity material gains a scene-depth volume: routed by its thickness), spawn (a sphere of route-hold-glass created), own (a
    // sphere created with its own blended transmissive material), move (the sphere moved to route-hold-glass), rebuild (trans with the
    // slab material's double-sided flag flipped: a run-time SceneStore rebuild).  No feature union changes in any of them.
    // R7 residual review: sheen (item 1: the pane's entity material blended with SHEEN, a lobe bit new to the scene: the BLEND gate and
    // the routed half both hold it), tt (item 3: the slab's material gains transmission and per-slot texture transforms: the texture-
    // transform marker is new), nb-spawn / nb-rebuild (item 2: a layout without any blended material -- the slab a routed liquid, the
    // sphere opaque and featureless, no route-hold-glass -- then a sphere of the drawn liquid created, or the unused route-hold-volume's
    // double-sided flag flipped: a rebuild; neither is held).  sheen and tt add an unused opaque carrier of their bit (route-hold-carrier:
    // SHEEN, or per-slot transforms), so no union changes; sheen-new is sheen without it (SHEEN new to the union at the apply: the
    // diagnostic of the union-keyed pipelines the gate does not cover).  F16.46 (WP UNION): the gate now covers them (sheen-new is a rig);
    // tt-new is tt without its carrier (the texture-transform marker new to the union at the apply); shrink is sheen whose edit first
    // removes the carrier's SHEEN (an opaque library edit, never held: the union shrinks until the held pane edit applies).  Review round 2
    // (D2): trans-new is trans on a layout without any blended or transmissive material (the slab and the sphere opaque and featureless,
    // the pane without transmission, no route-hold-volume or route-hold-glass): the edit brings TRANSMISSION and the first blended casters
    // to the union, so the owners' term waits for the transmission-dependent kernels (shadow_temporal, shadow_sun_rt).
    // R7 residual review N1: nb-glass -- nb-*'s layout, the drawn liquid's library material edited into blended glass (Blend, the volume's
    // thickness a hint: no scene thickness): a new BLEND bit that adds no routed form (both routed, the same feature bits); the BLEND gate
    // holds it whole, so the slab stays drawn as the routed liquid until both halves allow the glass.
    // Every kind: the routed instances observed while the delta is held must equal those observed before the edit (the "ROUTE-HOLD K
    // routed-at-edit E held-checks H moved M" line at the apply; "ROUTE-HOLD FAIL K the route moved while held" at the first difference).
    // R7 final review 2: nb-liquid-rebuild -- nb-*'s layout, the drawn liquid edited into a plain blended material (no transmission),
    // held whole by N1, then at the first update that observes it held a run-time rebuild (route-hold-volume's double-sided flip,
    // "ROUTE-HOLD K rebuild at frame F"; at the apply "ROUTE-HOLD K rebuild-frame F checks-after-rebuild C"): the route must not move.
    std::string_view routeHold;
    std::string_view raster;     // F16 ticket 25b: ras-thin-smooth | ras-thin-rough | ras-blended-pane | ras-budget-pane, empty otherwise
    bool untinted = false;       // F16 ticket 25b: /untinted=1 on ras-thin-smooth (every pane's base colour white)
    bool grazing = false;        // F16 ticket 27 (grazing): /grazing=1 on ras-thin-smooth (every pane yawed about its own Y axis by RasterGrazingYawDegrees)
    bool rasterBack = false;     // F16 ticket 26 (brief 26a1): /back=1 on ras-thin-overlap (only the copy of ras-p1)
    std::string_view rasterVolume; // F16 ticket 27: ras-volume-slab | ras-absorption, empty otherwise
    bool volumeDoubleSided = false; // F16 ticket 27: /double-sided=1 (slab 0's material double-sided)
    bool absorptionClear = false;   // F16 ticket 27: /clear=1 (every attenuation distance +inf)
    float budgetThickness = 0.0f;   // F16 ticket 27: ras-budget-pane/thickness=0.05 (the glass's volume thickness)
    std::string_view rasterExit;    // F16 ticket 27b: ras-foreground | ras-offscreen | ras-volume-toggle, empty otherwise
    std::string_view toggleState;   // F16 ticket 27b: /state= of ras-volume-toggle (empty: it toggles)
    bool rasterEmitter = false;     // F16 ticket 27b: ras-foreground/emitter=1 (one 33a unlit hard emitter beside the slab, brief 27b R16)
    bool rasterEmitterSoft = false; // F16 closure (27c case iv): ras-foreground/emitter=soft (the same emitter with a soft-fade distance)
    std::string_view rasterLiquid;  // F16 ticket 28: ras-liquid-flat-bed, empty otherwise
    bool liquidHintZero = false;    // F16 ticket 28: /hint=0 (the closed box of thickness 0)
    bool budgetLiquid = false;      // F16 ticket 28: ras-budget-pane/liquid=1
    float dispersion0 = 0.0f, dispersion1 = 0.0f; // F16 ticket 29: ras-dispersion's slab dispersions (20 and 1; both 0 with /dispersion=0)
    float budgetDispersion = 0.0f;  // F16 ticket 29: ras-budget-pane/thickness=0.05/dispersion=1
    float liquidDispersion = 0.0f;  // F16 ticket 29: ras-liquid-flat-bed/dispersion=20
    enum class Lit { None, Grid, Limit, Shadow, GiRoom };
    Lit  lit = Lit::None;        // F16 ticket 14a: the lit rigs (lit-grid-*: sphere grid; lit-limit-N: one pane and N point lights)
    float litAlpha = 1.0f;       // the grid spheres' base alpha
    bool litBlend = false;       // the grid spheres and the pane are blended (false: lit-grid-opaque)
    u32  litLights = 0;          // lit-limit-N: N point lights
    std::string_view activation; // F16 ticket 22: activation-toggle | tiny-quad, empty otherwise
    bool declared = false;       // F16 ticket 22: activation-toggle/declared=1: an unused library material with alphaMode BLEND
    bool activationGrow = false; // F16 closure (OIT5, second review 1(e)): activation-toggle/grow=1 (see ActivationGrowColumns)
    std::string_view state;      // F16 ticket 22: opaque | blend | absent for activation-toggle/state=..., empty otherwise
    std::string_view cost;       // F16 ticket 45: cost-quad64 | cost-pane-1 | cost-pane-2 | cost-four-panes | cost-glass-pane | cost-particles, empty otherwise
    bool costVolume = false;     // F16 ticket 45: cost-glass-pane/volume=1 (volume thickness CostGlassThickness)
    bool costBigPool = false;    // F16 ticket 45: cost-particles/n=1048576 (rate CostBigRate per emitter)
    enum class LitMaterials { Base, Features, Textured };
    LitMaterials litMaterials = LitMaterials::Base; // F16 ticket 14b: lit-features-* (specular-grid-sun's materials), lit-textured-*
    bool litTtTwin  = false;     // F16 ticket 14b: lit-textured-alpha1/tt-twin=1: column 0 on the inverted checker through a whole-period offset (D10)
    bool litTtPlain = false;     // F16 ticket 14b: lit-textured-alpha1/tt-plain=1: column 0 untransformed, on the checker (control)
    bool litXfCandidate = false; // D10 (closure round): lit-textured-alpha1/xf-candidate=1: column 0 on the checker through scale 2, a quarter turn and an offset
    bool litXfTwin  = false;     // D10: lit-textured-alpha1/xf-twin=1: column 0 on the checker pre-baked through that matrix, under an offset-only transform
    enum class Cull { None, Classes, Lit, Mixed };
    Cull cull = Cull::None;      // F16 ticket 19: cull-classes | cull-lit-opaque, cull-lit-alpha1 | cull-mixed-overflow
    bool cullLitBlend = false;   // F16 ticket 19: cull-lit-alpha1 (L1..L3 blended, alpha 1); false for cull-lit-opaque
    bool cullQ5Single = false;   // F16 ticket 19: cull-classes/q5-single=1: Q5 takes its single-sided twin material from the start
    bool cullToggle = false;     // F16 ticket 19: cull-classes/toggle=1: Q5 alternates its two materials every CullToggleEvery updates
    bool cullNormalTex = false;  // F16 ticket 19: cull-lit-*/normal-tex=1: L1..L3 carry the constant normal texture
    float planeHalfExtent = 20.0f;
    float environment = 0.0f;    // constant isotropic radiance of the declared environment
    std::string_view toggleTarget; // empty: the rig has no toggle target (the toggle rigs of 22, 24, 27b, 38c declare theirs)
    std::vector<MaterialPointLight> pointLights;
    // F16 ticket 12: oit-partial-render (TransparencyValidation::PartialRenderRig): P_far, `partialBursts` burst instances, P_near.
    bool partialRender = false;
    u32  partialBursts = 0;  // BurstCount; 0 with /bursts=0 or /bg=1; BurstCount + 1 with /over=1
    bool partialFar = false; // false with /no-far=1 or /bg=1
    bool partialNear = false; // false with /bg=1
    bool partialParticles = false; // F16 ticket 33b: /particles=1 adds 31a's particles-budget emitter (the particles-cap rig)
};

class TransparencyValidation final : public TestBench {
public:
    /// `toggleEvery` > 0 only for a rig with a toggle target (route-toggle, activation-toggle and activation-toggle/declared=1),
    /// std::invalid_argument otherwise.
    /// `runUpdates`: the run's update count (--warmup + --frames; 0 = unbounded).  F16 R7 residual review: a route-toggle/late=1 or /hold=
    /// schedule that cannot fit in it (the add, one held update, the apply and the un-routing update: toggleEvery + 3) is rejected, and the
    /// apply bound is clamped to the updates left after the add (lateBound()).
    explicit TransparencyValidation(std::string scenario, OitOrder order = {}, u32 toggleEvery = 0, u32 runUpdates = 0);
    [[nodiscard]] u32 lateBound() const { return lateBound_; }
    /// R7 residual review N1: route-toggle/hold=K -- the routed instances observed while the delta was held differed from those observed
    /// before the edit (a held delta moved the route: "ROUTE-HOLD FAIL K the route moved while held ..."), and the held frames checked.
    [[nodiscard]] bool holdRouteMoved() const { return holdRouteMoved_; }
    [[nodiscard]] u32 holdRouteChecks() const { return holdRouteChecks_; }
    /// R7 final review 2: route-toggle/hold=nb-liquid-rebuild -- the frame of the run-time rebuild made while the delta was held (0:
    /// none) and the route checks on held frames after it.
    [[nodiscard]] u64 holdRebuildFrame() const { return holdRebuildFrame_; }
    [[nodiscard]] u32 holdChecksAfterRebuild() const { return holdChecksAfterRebuild_; }
    /// True for the ten names, optionally followed by `/order=sorted|front` (oit-quads, oit-absorbers), `/dup=1` (plane rigs),
    /// `/bg=1` (any), `/light=1` (oit-planes-1..4); and for the test environment rig while a ScopedTestEnvironment is alive.
    [[nodiscard]] static bool validScenario(std::string_view scenario);
    /// The ten names (never the test environment rig).
    [[nodiscard]] static std::span<const std::string_view> scenarios();
    /// F16 ticket 14a: the six lit rigs (lit-grid-opaque, lit-grid-alpha1, lit-grid-half, lit-limit-12, lit-limit-8ref, lit-limit-7ref),
    /// bases like pyr-checker: valid scenarios, not among the ten.
    [[nodiscard]] static std::span<const std::string_view> litScenarios();
    /// F16 ticket 14b: the four lit variant rigs (lit-features-opaque, lit-features-alpha1, lit-textured-opaque, lit-textured-alpha1), bases
    /// like the lit rigs (valid scenarios, not among the ten, not in litScenarios()); lit-textured-alpha1 takes /tt-twin=1, /tt-plain=1, /xf-candidate=1 or /xf-twin=1.
    [[nodiscard]] static std::span<const std::string_view> litVariantScenarios();
    /// F16 ticket 19: the four cull-class rigs (cull-classes, cull-lit-opaque, cull-lit-alpha1, cull-mixed-overflow), bases like the lit
    /// rigs (valid scenarios, not among the ten nor in the other lists).  Fields, at most one: cull-classes /bg=1, /toggle=1 or
    /// /q5-single=1; cull-mixed-overflow /bg=1; cull-lit-opaque and cull-lit-alpha1 /normal-tex=1.
    [[nodiscard]] static std::span<const std::string_view> cullScenarios();
    /// F16 ticket 19: Q1..Q8 of cull-classes (the ticket's table, in creation order; the cube is created between Q6 and Q7).
    [[nodiscard]] static std::array<CullQuad, 8> cullClassQuads();
    /// F16 ticket 19: M0..M5 of cull-mixed-overflow, front to back (their creation order).
    [[nodiscard]] static std::array<CullQuad, 6> cullMixedQuads();
    /// F16 ticket 19: the CullNormalSide x CullNormalSide RGBA8 texels of cull-lit-*/normal-tex=1: every texel (CullNormalR, CullNormalG,
    /// CullNormalB, 255), registered linear (not sRGB).
    [[nodiscard]] static std::vector<u8> cullNormalTexels();
    /// F16 ticket 15a: the three lit-shadow rigs (lit-shadow-opaque, lit-shadow-alpha1, lit-shadow-half), bases like the lit rigs (valid
    /// scenarios, not among the ten, not in litScenarios()); lit-shadow-half takes /bg=1 (no pane).
    [[nodiscard]] static std::span<const std::string_view> litShadowScenarios();
    /// F16 ticket 16: the three gi-room rigs (gi-room-opaque, gi-room-alpha1, gi-room-half), bases like the lit rigs (valid scenarios, not
    /// among the ten, not in the lit lists); gi-room-half takes /bg=1 (no patch).
    [[nodiscard]] static std::span<const std::string_view> giRoomScenarios();
    /// F16 ticket 45: the six cost rigs of decision 13 (cost-quad64, cost-pane-1, cost-pane-2, cost-four-panes, cost-glass-pane,
    /// cost-particles): valid scenarios outside the ten and every other list, not runner keys (tools/f16_costs.py drives them).
    [[nodiscard]] static std::span<const std::string_view> costScenarios();
    /// F16 ticket 25b: the four raster-transport rigs (ras-thin-smooth, ras-thin-rough, ras-blended-pane, ras-budget-pane), bases like
    /// the lit rigs (valid scenarios, not among the ten, not in the lit lists).
    [[nodiscard]] static std::span<const std::string_view> rasterScenarios();
    /// F16 ticket 17 (brief 17b): the four fog-pane rigs (fog-pane, fog-pane-bg, fog-pane-black, fog-pane-400), bases like the lit rigs
    /// (valid scenarios, not among the ten, not in the other lists); fog-pane-400 takes /opaque=1 (the far pane opaque).
    [[nodiscard]] static std::span<const std::string_view> fogScenarios();
    /// F16 ticket 14b: the 512 x 512 RGBA8 base-colour checker of lit-textured: texel (x, y) holds LitCheckerDark when
    /// (x / LitCheckerCell + y / LitCheckerCell) is even, else LitCheckerBright (linear bytes 51 / 230 = 0.2 / 0.902); `inverted` swaps the
    /// two; alpha 255.
    [[nodiscard]] static std::vector<u8> litChecker(bool inverted);
    /// D10: the RGBA8 texels of /xf-twin=1's column 0: litChecker(false) looked up through uv' = (-2 v, 2 u) (texel (x, y) holds the cell of the 2 x 2 block
    /// of the plain checker it covers: a quarter turn and a scale of two), so that sampling it at uv + (0, LitXfTwinOffsetV) equals sampling the plain
    /// checker at the candidate's transformed uv.
    [[nodiscard]] static std::vector<u8> litXfTwinChecker();
    /// F16 ticket 27: the two volume rigs (ras-volume-slab, ras-absorption), bases like the raster rigs (valid scenarios, not among the
    /// ten, not in rasterScenarios() nor the other lists).  Fields, each at most once: ras-volume-slab /double-sided=1 and /mirror=1,
    /// ras-absorption /clear=1 (tools/f16_keys/27.py).
    [[nodiscard]] static std::span<const std::string_view> rasterVolumeScenarios();
    /// F16 ticket 27b: the two capture rigs of ticket 27b (ras-foreground, ras-offscreen), bases like the volume rigs (valid scenarios, not
    /// among the ten, not in the other lists).  ras-foreground takes `/mirror=1`, `/emitter=1` or `/emitter=soft` (one field, once); ras-offscreen takes none.
    /// `ras-volume-toggle` (and its static references `/state=opaque|blend|absent`) is a script rig and is NOT listed: ticket 04's doctest
    /// compares the listed bases with the runner's scene bases (tools/f16_keys/27b.py).
    [[nodiscard]] static std::span<const std::string_view> rasterExitScenarios();
    /// F16 ticket 28: the liquid rig (ras-liquid-flat-bed), a base like the exit rigs (a valid scenario, not among the ten, not in the other
    /// lists).  It takes `/hint=0` (the closed box of thickness 0) or `/mirror=1` (one field, once, never both); F16 ticket 29: also
    /// `/dispersion=20`, alone or with `/hint=0` (either order).  `ras-budget-pane/liquid=1` (a budget glass made liquid) is a field of
    /// 25b's rig, not listed here (tools/f16_keys/28.py).
    [[nodiscard]] static std::span<const std::string_view> rasterLiquidScenarios();
    /// F16 ticket 29: the dispersion rig (ras-dispersion; its fields /dispersion=0 and /mirror=1).
    [[nodiscard]] static std::span<const std::string_view> rasterDispersionScenarios();
    /// Declared constants of a scenario (throws std::invalid_argument when unknown).
    [[nodiscard]] static TransparencyScenarioSpec spec(std::string_view scenario);
    /// Radiance of the scene's declared isotropic environment (0 for an unknown scenario).
    [[nodiscard]] static float environmentRadiance(std::string_view scenario);
    /// The entity or library material the rig's toggle event edits; empty = none (always empty for the ten OIT rigs).
    [[nodiscard]] static std::string_view toggleTarget(std::string_view scenario);

    /// Test seam for the launcher's environment rule: while alive (single-threaded), "oit-test-environment" is a valid scenario
    /// (the oit-backdrop rig) that declares `radiance`.
    class ScopedTestEnvironment {
    public:
        explicit ScopedTestEnvironment(float radiance);
        ~ScopedTestEnvironment();
        ScopedTestEnvironment(const ScopedTestEnvironment&) = delete;
        ScopedTestEnvironment& operator=(const ScopedTestEnvironment&) = delete;
    };

    void setup(ECS&, GpuScene&, TextureManager&) override;
    void update(float dt, ECS& ecs) override;
    bool takeToggleEvent() override;
    void observeBlendGate(u64 frame, u32 heldBlendMaterials) override; // F16 R7 (third closing review, item 1): route-toggle/late=1
    void observeRoutedInstances(u32 routedInstances) override { observedRouted_ = routedInstances; } // R7 residual review N1: /hold=K
    void observePipelineUnion(u32 pipelineUnion) override { observedUnion_ = pipelineUnion; } // F16.46 review round 3 (L1): /hold=K
    // F16.46 (WP EXCL review): activation-toggle's flips wait for a held BLEND edit (ActivationToggleSchedule over observeBlendGate's held
    // count); the other toggle rigs (cull-classes/toggle=1, ras-volume-toggle, route-toggle) keep their fixed schedule.
    u32 takeToggleTimeout() override { return paneSchedule_.takeTimeout(); }
    bool pendingToggle(u32& waited) const override { return paneSchedule_.pending(waited); }
    void teardown(ECS&, GpuScene&) override;
    [[nodiscard]] const char* getName() const override { return name_.c_str(); }
    [[nodiscard]] const char* assetSource() const override { return "procedural-transparency-validation-v1"; }
    [[nodiscard]] CameraSetup getDefaultCamera() const override;
    bool scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut) const override; // F16 ticket 20b: clip-blend-orbit's orbit

    [[nodiscard]] std::string_view scenario() const { return spec_.name; }
    /// Blended instances in creation order, and for each the index into the rig's listing (plane index, or quad index).
    [[nodiscard]] std::span<const EntityID> blended() const { return blended_; }
    [[nodiscard]] std::span<const u32> blendedListing() const { return listing_; }
    [[nodiscard]] std::span<const EntityID> backdrop() const { return backdrop_; }
    [[nodiscard]] EntityID occluder() const { return occluder_; }
    [[nodiscard]] EntityID pointLight() const { return light_; }
    [[nodiscard]] u32 meshHandle() const { return mesh_; }
    /// F16 ticket 24: pane, slab, sphere (route-mixed: + the blended pane), in creation order.
    [[nodiscard]] std::span<const EntityID> routeObjects() const { return route_; }
    /// F16 ticket 22: the 5 x 4 sphere grid (row by row from the lower left), the pane (INVALID_ENTITY for state=absent and the tiny-quad
    /// rigs), the tiny quad (INVALID_ENTITY for /bg=1 and the activation rigs) and the sun of the activation rigs.
    [[nodiscard]] std::span<const EntityID> activationSpheres() const { return spheres_; }
    [[nodiscard]] EntityID activationPane() const { return pane_; }
    /// F16 closure (OIT5, second review 1(e)): activation-toggle/grow=1's small spheres, row by row (opaque until update 2N, none from
    /// update 2N to 2N + 1, blended from update 2N + 1); empty for every other rig.
    [[nodiscard]] std::span<const EntityID> activationGrowSpheres() const { return grow_; }
    [[nodiscard]] EntityID tinyQuad() const { return quad_; }
    [[nodiscard]] EntityID sun() const { return sun_; }
    /// F16 ticket 19: the cull rigs' primitives in creation order (cull-classes: Q1..Q6, the cube, Q7, Q8; cull-lit-*: L1, L2, L3;
    /// cull-mixed-overflow: M0..M5; empty with /bg=1 and for every other rig) and Q5's two library materials (the double-sided one and its
    /// single-sided twin; ~0u outside cull-classes and with /bg=1).
    [[nodiscard]] std::span<const EntityID> cullPrimitives() const { return cullPrimitives_; }
    [[nodiscard]] u32 cullQ5Material(bool doubleSided) const { return doubleSided ? q5Double_ : q5Single_; }

    // --- frozen data (the doctests pin every number against literals typed from the ticket) ----------------------------------
    [[nodiscard]] static std::vector<TransparencyPlane> planeTable();           // P0..P7
    /// Q0..Q63 of the generator seeded `seed` (7 for the rigs): rectangles, colours, alphas and view distances.
    [[nodiscard]] static std::vector<TransparencyQuad> generateQuads(u32 seed = 7);
    /// F16 ticket 11 (oit-quads/n=N, the sort limit and its cost): `count` quads of LatticeQuadSize px on the LatticeCell-px
    /// lattice of the image, cell (r(LatticeColumns), r(LatticeRows)) of the generator seeded QuadSeed for quad k in order,
    /// colour and alpha of generateQuads(QuadSeed)[k % QuadCount], view distance 3 + 0.05 pi(k) with pi the Fisher-Yates
    /// permutation of `count` drawn from the same generator after the cells.
    [[nodiscard]] static std::vector<TransparencyQuad> latticeQuads(u32 count);
    /// The blended listing of a spec as plane or quad indices: P0..Pn-1 (P0 again for /dup=1), or the quads in the declared order.
    [[nodiscard]] static std::vector<u32> listing(const TransparencyScenarioSpec& spec);
    /// The creation order of a listing of `count` entries: indices into the listing (identity, reversed, or the Fisher-Yates
    /// permutation of the generator seeded `order.seed`).
    [[nodiscard]] static std::vector<u32> creationOrder(u32 count, OitOrder order);
    /// World placement of a quad rectangle: centre and size (the unit quad is scaled by size.xy).
    struct WorldRect { glm::vec3 centre; glm::vec2 size; };
    [[nodiscard]] static WorldRect quadWorldRect(const TransparencyQuad& quad);
    /// F16 ticket 45: quadWorldRect at CostImageWidth x CostImageHeight: pixel rectangle [x0, x1) x [y0, y1) at the view distance `distance`.
    [[nodiscard]] static WorldRect costQuadRect(i32 x0, i32 y0, i32 x1, i32 y1, float distance);
    /// F16 ticket 45: the 16 emitters of cost-particles (row-major from the lower left; bigPool: /n=1048576).
    [[nodiscard]] static std::vector<ParticleRigEmitter> costEmitters(bool bigPool);
    [[nodiscard]] static glm::quat planeRotation(const TransparencyPlane& plane);
    [[nodiscard]] static glm::vec3 backdropColour(u32 column, u32 row); // the two checker colours alternate

    static constexpr u32 ImageWidth = 1280, ImageHeight = 720;
    static constexpr float FovDegrees = 60.0f;
    // Camera at (0, CameraY, CameraZ) looking at (0, CameraY, 0); the planes are centred on (0, CameraY, 0).
    static constexpr float CameraY = 1.0f, CameraZ = 5.0f;
    static constexpr float BackdropZ = -3.0f;          // view depth 8 m
    static constexpr float CellSize = 0.4f;
    static constexpr int CheckerColumns = 44, CheckerRows = 24;
    static constexpr float PlaneHalfExtent = 20.0f, LitPlaneHalfExtent = 2.0f;
    static constexpr u32 QuadCount = 64, QuadSeed = 7;
    // F16 ticket 11: oit-quads/n=N, N in [1, LatticeQuadMax]; 80 x 45 cells of 16 px cover the 1280 x 720 image.
    static constexpr u32 LatticeQuadMax = 4096, LatticeCell = 16, LatticeQuadSize = 8, LatticeColumns = 80, LatticeRows = 45;
    /// The opaque quad of oit-occluded: pixels (320, 160)-(960, 560) at view distance 4.5 m, colour (0.5, 0.5, 0.5).
    [[nodiscard]] static TransparencyQuad occluderQuad();
    // The lit variant: one white point light, 20 W/sr, range 100 m, at (0, 1, -1.5); the planes' colours are divided by 4.
    [[nodiscard]] static glm::vec3 lightPosition() { return {0.0f, 1.0f, -1.5f}; }
    static constexpr float LightIntensity = 20.0f, LightRange = 100.0f, LitColourScale = 0.25f;
    // Ticket 23's fixture pyr-checker: camera (0, 1, 4) -> (0, 1, 0), cells of CellSize at BackdropZ (unlit, opaque), colour 2.0 when
    // column + row is even, else 1.0; PyramidColumns x PyramidRows cells from (PyramidX0, PyramidY0).  Not one of the ten OIT names.
    static constexpr std::string_view PyramidRig = "pyr-checker";
    static constexpr float PyramidCameraZ = 4.0f;
    static constexpr float PyramidX0 = -4.8f, PyramidY0 = -1.2f;
    static constexpr int PyramidColumns = 24, PyramidRows = 16;
    static constexpr float PyramidBright = 2.0f, PyramidDim = 1.0f;

    // F16 ticket 24: the transmission routing rigs (not among the ten names; the pyramid camera and backdrop of ticket 23).
    // route-glass: a transmissive pane (double-sided, thickness 0), slab (single-sided, 25 degrees yaw, scaled 1 x 1 x RouteSlabDepth)
    // and sphere (single-sided) in front of the backdrop; route-twin-blend: the same three objects as blended, non-transmissive,
    // unlit-equivalent twins (the identity of the unlit Transparency draw); route-mixed: route-glass plus a blended transmissive pane
    // (alpha RouteMixedAlpha); route-toggle: route-glass whose pane is an entity material whose blend flag flips every N updates.
    // `/mirror=1` (route-glass and route-twin-blend only) mirrors the slab.
    static constexpr std::string_view RouteGlass = "route-glass", RouteTwinBlend = "route-twin-blend", RouteMixed = "route-mixed",
                                      RouteToggle = "route-toggle";
    static constexpr float RouteEnvironment = 0.5f;
    static constexpr float RouteBaseR = 0.9f, RouteBaseG = 0.55f, RouteBaseB = 0.25f;
    static constexpr float RoutePaneX = -1.2f, RouteSphereX = 1.2f, RouteY = 1.0f;
    static constexpr float RouteSlabYawDegrees = 25.0f, RouteSlabDepth = 0.2f;
    // F16 R7 (third closing review, item 1): route-toggle/late=1 un-routes once the BLEND add is applied; an add still held this many
    // updates after it is a failure ("ROUTE-LATE FAIL").  Above the cold-cache activation (the gate applied the add near frame 180 of
    // the 500-frame lit rig after a shader change) and below that rig's length.
    static constexpr u32 LateApplyBound = 400;
    static constexpr float RouteSphereRadius = 0.4f;
    static constexpr u32 RouteSphereSlices = 48, RouteSphereStacks = 24;
    static constexpr float RouteSlabThickness = 1.0f, RouteSphereThickness = 0.8f;
    static constexpr float RouteMixedPaneY = 2.3f, RouteMixedAlpha = 0.5f;
    // R7 residual review: route-toggle/hold=sheen's sheen block, hold=tt's base-colour scale and emissive rotation (per-slot transforms).
    static constexpr float RouteSheenColour = 0.6f, RouteSheenRoughness = 0.4f, RouteTtScale = 2.0f, RouteTtRotation = 0.5f;
    static constexpr std::string_view RouteToggleTarget = "route-toggle pane entity material";

    // F16 ticket 14a: the lit rigs.  lit-grid-*: the 7 x 5 sphere grid of the material bench (radius MaterialValidation::SphereRadius,
    // spacing 1 m) from (0, LitGridCameraY, LitGridCameraZ) in front of a back plane at LitBackPlaneZ; lit-limit-N: one blended pane
    // seen from (0, LitPaneY, LitPaneCameraZ) with N point lights.
    static constexpr float LitGridCameraY = 2.0f, LitGridCameraZ = 5.5f;
    static constexpr float LitBackPlaneZ = -2.0f, LitBackPlaneWidth = 18.0f, LitBackPlaneHeight = 10.0f, LitBackPlaneAlbedo = 0.2f;
    static constexpr float LitPaneY = 1.5f, LitPaneSide = 3.0f, LitPaneCameraZ = 4.0f, LitPaneAlbedo = 0.8f, LitPaneRoughness = 0.5f;
    static constexpr float LitLimitIntensity = 5.0f, LitLimitRange = 10.0f;
    // F16 ticket 14b: lit-textured's checker (16 checks of 32 texels per side, period 64 texels) and column 0's KHR_texture_transform
    // offset (one check: the colours swap); lit-features carries specular-grid-sun's materials on the grid's columns 1..5.
    static constexpr u32 LitCheckerSide = 512, LitCheckerCell = 32;
    static constexpr u8  LitCheckerDark = 51, LitCheckerBright = 230;
    static constexpr float LitTtOffset = 1.0f / 16.0f;
    // Battery attempt 4, delegated decision D10: /tt-twin=1's column 0 takes KHR_texture_transform offset (LitTtTwinPeriod, 0), one whole
    // texture period (uv + 1 addresses the same texel under repeat): the twin is sampled on the transformed branch like the candidate.  A
    // raster fragment samples the plain branch with gradient2d(dfdx(uv), dfdy(uv)), which the compiler folds into the implicit-derivative
    // sample, and the transformed branch with explicit per-lane gradients: the two forms differ by up to 0.21 at checker edges (fragment probe,
    // .scratch/f16/decisions/2026-12-02-delegated-owner-decisions.md D10), so an untransformed twin measured the sample form, not the offset.
    static constexpr float LitTtTwinPeriod = 1.0f;
    // Battery decision D10, closed on the device in the closure round: the transformed branch of the texture sample carries its derivatives through the
    // matrix, and `lit-textured-tt` cannot see an error of that: the identity matrix leaves the derivatives alone and a plain twin differs by the sample
    // form.  /xf-candidate=1's column 0 takes KHR_texture_transform scale LitXfScale, rotation LitXfRotation (a quarter turn: uv' = (-2 v, 2 u)) and offset
    // (LitXfCandidateOffset, 0) on the plain checker; /xf-twin=1's column 0 carries the checker pre-baked through the same matrix (litXfTwinChecker:
    // T'(z) = T(M z), cells of half the size, inverted) under the offset-only transform (0, LitXfTwinOffsetV).  Both are sampled on the transformed branch, but
    // only the candidate's derivatives go through a matrix that is not the identity, so a derivative error cannot cancel; a scale of two and a quarter turn keep
    // the pair bit-comparable (one mip level up and one cell larger on the candidate: the footprint relative to the cell is equal).  The offsets differ by one
    // whole period of the checker (M * twin offset = (1/16, 0), candidate offset = that + 1/8), so an offset that leaks into the derivatives does not cancel either.
    static constexpr float LitXfScale = 2.0f, LitXfRotation = 1.57079632679f, LitXfCandidateOffset = 3.0f / 16.0f, LitXfTwinOffsetV = -1.0f / 32.0f;
    // F16 ticket 15a: the lit-shadow rigs: a 4 m blended (or opaque) pane at y = 0.5 over a 16 m floor, three opaque casters (a bar, a plate,
    // a sphere) between the sun and the pane, seen from (0, LitShadowCameraY, LitShadowCameraZ) towards (0, LitShadowPaneY, 0).
    static constexpr float LitShadowCameraY = 3.2f, LitShadowCameraZ = 4.2f, LitShadowCameraDistance = 4.993f;
    static constexpr float LitShadowPaneY = 0.5f, LitShadowPaneSide = 4.0f, LitShadowPaneAlbedo = 0.8f, LitShadowPaneRoughness = 0.6f;
    static constexpr float LitShadowFloorSide = 16.0f, LitShadowFloorAlbedo = 0.5f, LitShadowCasterAlbedo = 0.3f, LitShadowSunIntensity = 3.0f;
    // F16 ticket 16: the gi-room rigs: ticket 18a's room (interior x, z in [-2, 2], y in [0, 3]), three blended (or opaque) patches
    // P1..P3 at y = GiRoomPatchY, seen from (0, GiRoomCameraY, GiRoomCameraZ) towards (0, GiRoomTargetY, 0); an orbit camera reads the distance.
    static constexpr float GiRoomCameraY = 0.4f, GiRoomCameraZ = 3.5f, GiRoomTargetY = 2.2f, GiRoomCameraDistance = 3.936f;
    static constexpr float GiRoomPatchY = 2.7f, GiRoomPatchSide = 0.5f, GiRoomPatchSpacing = 1.0f, GiRoomPatchAlbedo = 0.8f;
    static constexpr float GiRoomSunIntensity = 3.0f;
    // F16 ticket 25b (decision 12, RAS-1 / RAS-2): the raster-transport rigs (tools/f16_keys/25b.py, tools/f16_raster_compare.py).  Panes
    // of the pyramid camera in front of an emissive checker (narrow: PyramidX0 / PyramidY0 cells of CellSize; wide: ras-budget-pane's
    // cells of RasterWideCell), declared environment RasterEnvironment, tint RasterTint*.
    static constexpr std::string_view RasterThinSmooth = "ras-thin-smooth", RasterThinRough = "ras-thin-rough", RasterBlendedPane = "ras-blended-pane",
                                      RasterBudgetPane = "ras-budget-pane";
    static constexpr float RasterEnvironment = 0.5f;
    static constexpr float RasterTintR = 0.9f, RasterTintG = 0.55f, RasterTintB = 0.25f;
    static constexpr float RasterWideCell = 0.8f, RasterWideX0 = -9.6f, RasterWideY0 = -2.4f;
    // F16 ticket 27 (grazing; the grazing-angle glass case of the F16.2 plan, report-only: tools/f16_keys/27.py
    // `ras-thin-smooth/grazing=1@report`): /grazing=1 on ras-thin-smooth turns every pane about its own vertical (Y) axis by
    // +RasterGrazingYawDegrees (panes right of the camera, x > 0) or -RasterGrazingYawDegrees (panes left of it), so each pane's normal
    // swings AWAY from the camera axis.  The camera (0, CameraY, PyramidCameraZ) = (0, 1, 4) sees the four pane centres (+-0.65, 1 +- 0.65, 0)
    // along the same angle by symmetry: cos(incidence) = (4 cos(yaw) - 0.65 sin(yaw)) / sqrt(4^2 + 0.65^2 + 0.65^2), which at 70.6 degrees
    // is an incidence of 79.96 degrees (about 80).  Positions, sizes and materials are unchanged; a pane's world extent becomes
    // +-0.5 cos(yaw) = +-0.166 m in x and +-0.5 sin(yaw) = +-0.472 m in z around its centre, so every corner stays inside the 60 degree frame
    // (|x| <= 0.82, z in [-0.48, 0.48], no pane touches another or the checker at z = -3).
    static constexpr float RasterGrazingYawDegrees = 70.6f;
    // F16 ticket 26 (brief 26a1): ras-thin-overlap = ras-thin-smooth's four panes plus a copy of ras-p1 (material ras-p1-copy) centred at
    // (RasterOverlapX, RasterOverlapY, RasterOverlapZ), behind ras-p1 on 5 904 pixels (tools/f16_raster_layers.py OVERLAP_COPY).
    static constexpr std::string_view RasterThinOverlap = "ras-thin-overlap";
    static constexpr float RasterOverlapX = 1.45f, RasterOverlapY = 1.65f, RasterOverlapZ = -0.3f;
    // F16 ticket 27 (decision 12 RAS-1 / RAS-3; tools/f16_keys/27.py): the volume rigs.  ras-volume-slab = 25b's narrow checker behind two
    // yawed single-sided cube slabs (half extent VolumeCubeHalfExtent scaled (1, 1, VolumeSlabDepth), thickness factor VolumeThicknessFactor);
    // ras-absorption = one emissive backdrop quad behind six slabs (side AbsorptionSide, depth AbsorptionDepth, yaw 0); RasterBudgetThickness
    // is ras-budget-pane/thickness=0.05's volume thickness.
    static constexpr std::string_view RasterVolumeSlab = "ras-volume-slab", RasterAbsorption = "ras-absorption";
    static constexpr float RasterBudgetThickness = 0.05f;
    static constexpr float VolumeCubeHalfExtent = 0.5f, VolumeThicknessFactor = 1.0f;
    static constexpr float VolumeSlabX = 0.75f, VolumeSlabY = 1.0f, VolumeSlabDepth = 0.2f, VolumeSlabYaw0 = 25.0f, VolumeSlabYaw1 = -35.0f;
    static constexpr float VolumeSlabIor0 = 1.5f, VolumeSlabIor1 = 1.33f, VolumeSlabRoughness1 = 0.3f;
    static constexpr float AbsorptionSide = 0.6f, AbsorptionDepth = 0.1f, AbsorptionX = 0.8f, AbsorptionY0 = 0.6f, AbsorptionY1 = 1.4f;
    static constexpr float AbsorptionBackdropWidth = 10.0f, AbsorptionBackdropHeight = 8.0f, AbsorptionRadiance = 1.0f, AbsorptionIor = 1.5f;
    // F16 ticket 27b (ticket 27b's Fixture; tools/f16_keys/27b.py): the exit rigs.  ras-foreground = 25b's narrow checker behind one yawed
    // single-sided slab (cube scaled Foreground*, thickness factor ForegroundThickness: 0.5 m world) with an emissive post (Post*, base black,
    // radiance PostRadiance) between the camera and the slab; ras-offscreen = 25b's wide checker behind a far slab (Offscreen*, thickness factor
    // OffscreenThickness: 2.0 m world) whose exit point leaves the screen; ras-volume-toggle = ras-volume-slab with an entity material on slab 0
    // (RasterVolumeToggleTarget: OPAQUE <-> BLEND).  Slab and post y = CameraY.  ras-foreground/emitter=1 (RB11, brief 27b R16's device check)
    // adds one 33a unlit hard emitter (ForegroundEmitter*) left of the slab and in front of the checker.
    static constexpr std::string_view RasterForeground = "ras-foreground", RasterOffscreen = "ras-offscreen", RasterVolumeToggle = "ras-volume-toggle";
    static constexpr std::string_view RasterVolumeToggleTarget = "ras-volume-toggle slab-0 entity material";
    // ForegroundSlabWidth was 1.6: battery attempt 4 (2026-12-04) measured the post's foreground silhouette at 340 of 33 286 mask pixels
    // (1.02 %, the RAS-1 precondition needs < 1 %: the rig is widened, never the threshold).  The silhouette follows the post's two
    // vertical edges across the slab's height, so it does not grow with the width: the reference over the attempt's own snapshot with
    // the slab widened to 2.0 gives 340 of 43 628 (0.78 %), foreground 3020, offscreen 0, no ROI pixel off the checker.
    static constexpr float ForegroundSlabWidth = 2.0f, ForegroundSlabHeight = 1.2f, ForegroundSlabDepth = 0.1f, ForegroundSlabYaw = 40.0f;
    static constexpr float ForegroundThickness = 5.0f, ForegroundRoughness = 0.15f, ForegroundIor = 1.5f;
    static constexpr float PostWidth = 0.15f, PostHeight = 1.6f, PostDepth = 0.15f, PostX = 0.2f, PostZ = 1.0f, PostRadiance = 4.0f;
    static constexpr float OffscreenSlabWidth = 2.0f, OffscreenSlabHeight = 1.6f, OffscreenSlabDepth = 0.05f, OffscreenSlabX = 3.2f;
    static constexpr float OffscreenSlabZ = -0.3f, OffscreenSlabYaw = -105.0f, OffscreenThickness = 40.0f, OffscreenIor = 1.5f;
    static constexpr float ForegroundEmitterX = -2.0f, ForegroundEmitterHalf = 0.3f, ForegroundEmitterRadius = 0.2f, ForegroundEmitterRate = 120.0f;
    // F16 closure round (ticket 27c case (iv): a routed volume beside a SOFT emitter in one frame): ras-foreground/emitter=soft gives the same emitter
    // a soft-fade distance.  The emitter plane (z = 0) is 3 m in front of the checker (BackdropZ), so 6 m fades the particles to half their opacity
    // against it: the fade is observable, and the particle draw reads the full-size depth copy the routed volume's fragments read too.
    static constexpr float ForegroundEmitterSoftDistance = 6.0f;
    // F16 ticket 28 (ticket 28's Fixture; tools/f16_keys/28.py, tools/f16_raster_reference.py `liquid`): ras-liquid-flat-bed = a water plane
    // (unit plane scaled LiquidWaterWidth x LiquidWaterDepth at y = 0, z = LiquidWaterZ; ior LiquidIor, scene-depth thickness source, hint
    // LiquidHint, attenuation LiquidAttenuation* over LiquidAttenuationDistance) over an unlit bed (a LiquidBedSide m plane at y = LiquidBedY,
    // z = LiquidBedZ, LiquidBedTextureSide^2 texels of LiquidBedMean + LiquidBedAmplitude sin sin with period LiquidBedPeriod).  /hint=0:
    // the water is the closed box of height LiquidBoxHeight centred at y = LiquidBoxY.  Camera (0, LiquidCameraY, LiquidCameraZ) towards
    // (0, 0, LiquidTargetZ).
    static constexpr std::string_view RasterLiquidFlatBed = "ras-liquid-flat-bed";
    static constexpr float LiquidWaterZ = -1.75f, LiquidWaterWidth = 4.8f, LiquidWaterDepth = 4.5f, LiquidBoxHeight = 0.45f, LiquidBoxY = -0.225f;
    static constexpr float LiquidBedY = -0.5f, LiquidBedZ = -2.0f, LiquidBedSide = 12.0f;
    static constexpr float LiquidIor = 1.33f, LiquidHint = 0.05f, LiquidAttenuationDistance = 1.0f;
    static constexpr float LiquidAttenuationR = 0.25f, LiquidAttenuationG = 0.6f, LiquidAttenuationB = 0.8f;
    static constexpr u32 LiquidBedTextureSide = 1024;
    static constexpr float LiquidBedMean = 0.6f, LiquidBedAmplitude = 0.3f, LiquidBedPeriod = 0.8f;
    static constexpr float LiquidCameraY = 3.0f, LiquidCameraZ = 2.0f, LiquidTargetZ = -1.0f, LiquidCameraDistance = 4.2426407f;
    // F16 ticket 29 (ticket 29's Fixture; tools/f16_keys/29.py): ras-dispersion = ras-volume-slab's checker, camera and environment behind two
    // yawed single-sided dispersive slabs (the cube scaled DispersionScaleX x DispersionScaleY x DispersionDepth, thickness factor
    // DispersionThicknessFactor: a 0.5 m world hint), ior DispersionIor, dispersion Dispersion0 (slab 0) and Dispersion1 (slab 1).
    // BudgetDispersion: ras-budget-pane/thickness=0.05/dispersion=1; LiquidDispersion: ras-liquid-flat-bed/dispersion=20.
    static constexpr std::string_view RasterDispersion = "ras-dispersion";
    static constexpr float DispersionSlabX = 0.75f, DispersionSlabY = 1.0f, DispersionYaw = 40.0f;
    static constexpr float DispersionScaleX = 1.0f, DispersionScaleY = 1.2f, DispersionDepth = 0.1f, DispersionThicknessFactor = 5.0f;
    static constexpr float DispersionIor = 1.5f, Dispersion0 = 20.0f, Dispersion1 = 1.0f, BudgetDispersion = 1.0f, LiquidDispersion = 20.0f;

    // F16 ticket 12: the partial-render fixture (decision 03; not one of the ten names), the camera and backdrop of the ten rigs.  P_far:
    // a screen-filling quad (partialFarQuad) at view distance 4 m, colour (2, 0.5, 0.25), alpha 0.5; the burst: partialBursts instances
    // of ONE grid mesh (burstGrid) covering the screen at 3 m (partialBurstQuad), identical transforms, alpha 0 (every fragment
    // discarded, every triangle binned); P_near: a screen-filling quad at 2 m, colour (0.25, 1.5, 3), alpha 0.25.  Every material
    // lowered unlit, blended, double-sided; created in the order P_far, bursts, P_near (--debug-oit-order does not apply).
    // `/bursts=0`, `/no-far=1`, `/over=1` (BurstCount + 1 bursts): at most one of them; `/bg=1`: the backdrop only.
    static constexpr std::string_view PartialRenderRig = "oit-partial-render";
    static constexpr u32 BurstColumns = 1024, BurstRows = 512, BurstCount = 4;
    static constexpr u32 BurstTriangles = 2u * BurstColumns * BurstRows - 1u;    // 1 048 575
    static constexpr u32 BurstVertices  = (BurstColumns + 1u) * (BurstRows + 1u); // 525 825
    [[nodiscard]] static TransparencyQuad partialFarQuad();
    [[nodiscard]] static TransparencyQuad partialBurstQuad();
    [[nodiscard]] static TransparencyQuad partialNearQuad();
    /// The burst grid: the unit square (-0.5..0.5 in x and y, z = 0, normal +Z, tangent (1, 0, 0, 1), V = 0 at the top, as the rigs'
    /// unit quad) cut into BurstColumns x BurstRows quads; quad (i, j) (j upwards, row-major) is the two counter-clockwise triangles
    /// (a, b, c), (a, c, d) of a = j (BurstColumns + 1) + i, b = a + 1, c = a + BurstColumns + 2, d = a + BurstColumns + 1; the very
    /// last triangle is removed.
    [[nodiscard]] static MeshData burstGrid();

    // F16 ticket 45 (decision 13; tools/f16_costs.py): the cost rigs at CostImageWidth x CostImageHeight under the camera of the ten rigs.
    // A lit room: floor y = 0 over x in [-CostRoomHalfWidth, CostRoomHalfWidth], z in [BackdropZ, CostFloorNearZ]; back wall at z = BackdropZ;
    // side walls at x = +-CostRoomHalfWidth over the floor's depth; walls CostWallHeight high; albedo CostRoomAlbedo, roughness
    // CostRoomRoughness (37's cost room, its floor and side walls ending at CostFloorNearZ); a sun towards normalize(CostSunX, CostSunY,
    // CostSunZ) of CostSunIrradiance; declared environment CostEnvironment (0 with /env=0).  Blended panes lit (CostPaneAlbedo,
    // CostPaneAlpha, CostPaneRoughness) on pixel rectangles (costQuadRect); /bg=1 omits the feature's primitives and keeps the rest.
    static constexpr std::string_view CostQuad64 = "cost-quad64", CostPane1 = "cost-pane-1", CostPane2 = "cost-pane-2",
                                      CostFourPanes = "cost-four-panes", CostGlassPane = "cost-glass-pane", CostParticles = "cost-particles";
    static constexpr u32   CostImageWidth = 1920, CostImageHeight = 1080;
    static constexpr float CostRoomHalfWidth = 6.0f, CostWallHeight = 8.0f, CostFloorNearZ = 1.0f;
    static constexpr float CostRoomAlbedo = 0.5f, CostRoomRoughness = 0.5f;
    static constexpr float CostSunX = -0.45f, CostSunY = 0.55f, CostSunZ = 0.70f, CostSunIrradiance = 3.0f;
    static constexpr float CostEnvironment = 0.5f;
    static constexpr float CostPaneAlbedo = 0.8f, CostPaneAlpha = 0.5f, CostPaneRoughness = 0.5f;
    static constexpr float CostGlassRoughness = 0.2f, CostGlassIor = 1.5f, CostGlassThickness = 0.05f;
    static constexpr u32   CostEmitterColumns = 4, CostEmitterRows = 4, CostEmitterSeed = 101;
    static constexpr float CostEmitterX0 = -3.0f, CostEmitterSpacingX = 2.0f, CostEmitterY0 = 0.6f, CostEmitterSpacingY = 0.8f;
    static constexpr float CostEmitterHalfX = 1.0f, CostEmitterHalfY = 0.4f, CostEmitterHalfZ = 0.2f;
    static constexpr float CostParticleLifetime = 4.0f, CostParticleRadius = 0.0107f, CostParticleAlbedo = 0.8f, CostParticleAlpha = 0.5f;
    static constexpr float CostParticleRate = 1024.0f, CostBigRate = 16384.0f; // per emitter: 16 x rate x lifetime = 65 536 / 1 048 576

    // F16 ticket 22: the activation rigs (not among the ten names).  activation-toggle: a 5 x 4 grid of opaque lit spheres at z =
    // ActivationSphereZ behind a lit single-sided pane whose ENTITY material flips OPAQUE <-> BLEND every N updates (only `blend`
    // changes), one sun; /declared=1 adds an unused library material with alphaMode BLEND (the pane's description); /state=opaque |
    // blend | absent are the static references (pane opaque, pane blended, no pane).  tiny-quad: the spheres and the sun with one
    // unlit blended quad of TinyQuadSize metres (64 x 64 px at 1920 x 1080 and 5 m); /bg=1 without it.  Camera (0, ActivationCameraY,
    // ActivationCameraZ) -> (0, ActivationCameraY, 0), vertical field of view 60 degrees, environment 0.
    static constexpr std::string_view ActivationToggle = "activation-toggle", TinyQuad = "tiny-quad";
    static constexpr std::string_view ActivationToggleTarget = "activation-toggle pane entity material";
    static constexpr float ActivationCameraY = 1.5f, ActivationCameraZ = 5.0f;
    static constexpr u32 ActivationColumns = 5, ActivationRows = 4;
    static constexpr float ActivationSphereRadius = 0.4f, ActivationSpacing = 1.0f, ActivationSphereZ = -2.0f;
    static constexpr float ActivationGridX0 = -2.0f, ActivationGridY0 = 0.0f;
    static constexpr u32 ActivationSphereSlices = 48, ActivationSphereStacks = 24;
    static constexpr float ActivationSphereBase = 0.7f, ActivationSphereRoughness = 0.5f;
    static constexpr float ActivationPaneWidth = 2.0f, ActivationPaneHeight = 1.5f;
    static constexpr float ActivationPaneR = 0.2f, ActivationPaneG = 0.5f, ActivationPaneB = 0.9f;
    static constexpr float ActivationPaneAlpha = 0.5f, ActivationPaneRoughness = 0.3f;
    static constexpr float ActivationSunIrradiance = 3.0f;
    static constexpr float ActivationSunX = 0.4f, ActivationSunY = 0.7f, ActivationSunZ = 0.6f; // towards the sun (normalised)
    static constexpr float TinyQuadSize = 0.342f;
    // F16 closure (OIT5, second review 1(e)): activation-toggle/grow=1 adds ActivationGrowColumns x ActivationGrowRows small spheres (the
    // grid's sphere mesh at ActivationGrowScale, ActivationGrowSpacing apart from (ActivationGrowX0, ActivationGrowY0, ActivationGrowZ),
    // each with an opaque ENTITY material).  The schedule of the toggle N: update N blends the pane (a run-time BLEND edit, the first
    // activation); update 2N destroys the small spheres; update 2N + 1 spawns as many BLENDED small spheres at the same places (recycled
    // entity ids, bucket slots and material records), so the transparent instances outgrow the order ICB sized at the first activation
    // (1 + 96 > TRANSPARENT_ORDER_MIN_COMMANDS): the ICB grows at run time inside the frame's listed activation.  Nothing after 2N + 1.
    static constexpr u32 ActivationGrowColumns = 12, ActivationGrowRows = 8;
    static constexpr float ActivationGrowScale = 0.25f, ActivationGrowSpacing = 0.45f;
    static constexpr float ActivationGrowX0 = -2.475f, ActivationGrowY0 = -0.1f, ActivationGrowZ = -1.0f;
    static constexpr float ActivationGrowAlpha = 0.5f;
    // F16 ticket 19: the cull-class rigs (not among the ten names).  cull-classes and cull-mixed-overflow: camera (0, CullCameraY, CullCameraZ)
    // -> (0, CullCameraY, 0), vertical field of view 60 degrees, environment 0, no light; an opaque floor (y = 0, CullFloorSide m square)
    // and back wall (z = CullWallZ, CullWallWidth x CullWallHeight m standing on the floor), lowered unlit and double-sided; the blended
    // unlit quads of cullClassQuads() / cullMixedQuads() (alpha CullAlpha) and, in cull-classes, the double-sided unit cube centred on
    // (0, CullCubeY, 0) rotated Ry(CullCubeYaw) Rx(CullCubePitch).  cull-lit-*: camera (0, CullLitCameraY, CullLitCameraZ) ->
    // (0, CullLitCameraY, 0); the same floor and wall lit (single-sided, roughness 1, metallic 0), L1..L3 (CullLitSide m quads at y =
    // CullQuadY, z = 0, x = -2, 0, 2: L1 single-sided facing +z, L2 the same mirrored, L3 double-sided facing -z; base CullLitBase,
    // roughness CullLitRoughness, metallic 0; blended alpha 1 in cull-lit-alpha1, opaque in cull-lit-opaque), a sun and one point light.
    static constexpr std::string_view CullClasses = "cull-classes", CullLitOpaque = "cull-lit-opaque", CullLitAlpha1 = "cull-lit-alpha1",
                                      CullMixedOverflow = "cull-mixed-overflow";
    static constexpr float CullCameraY = 1.8f, CullCameraZ = 7.0f;
    static constexpr float CullFloorSide = 16.0f, CullWallZ = -3.0f, CullWallWidth = 16.0f, CullWallHeight = 6.0f;
    static constexpr float CullFloorColour = 0.5f, CullWallColour = 0.4f;
    static constexpr float CullQuadY = 1.2f, CullAlpha = 0.5f;
    static constexpr float CullCubeY = 2.8f, CullCubeYaw = 30.0f, CullCubePitch = 20.0f, CullCubeColour = 0.6f;
    static constexpr u32 CullToggleEvery = 30;
    static constexpr float CullLitCameraY = 1.2f, CullLitCameraZ = 5.0f, CullLitSide = 1.5f, CullLitBase = 0.8f, CullLitRoughness = 0.5f;
    static constexpr float CullLitSunIrradiance = 3.0f, CullLitSunX = 0.4f, CullLitSunY = 0.5f, CullLitSunZ = 0.77f; // towards the sun
    static constexpr float CullLitPointX = 2.0f, CullLitPointY = 1.2f, CullLitPointZ = -1.5f;
    static constexpr float CullLitPointIntensity = 15.0f, CullLitPointRange = 8.0f;
    static constexpr u32 CullNormalSide = 4;
    static constexpr u8 CullNormalR = 166, CullNormalG = 153, CullNormalB = 246; // the normal (0.3, 0.2, 0.93) as round((n + 1) / 2 * 255)
    // F16 ticket 20a: pane-room, decision 04's reactive-mask room (ticket 20b's clips reuse it; not one of the ten names).  An opaque lit
    // floor (y = 0, PaneRoomChecks x PaneRoomChecks checks of PaneRoomCheck m centred on the origin, check (column, row) from (-8, -8)
    // PaneRoomCheckDark when column + row is even, else PaneRoomCheckBright) and back wall (z = PaneRoomWallZ, PaneRoomWallWidth x
    // PaneRoomWallHeight m standing on the floor, PaneRoomWallBase), roughness PaneRoomRoughness; two unlit blended panes (A: PaneAWidth
    // x PaneAHeight m at (PaneAX, PaneAY, PaneAZ) facing +z, single-sided; B: PaneBSide m square at (PaneBX, PaneBY, PaneBZ), yaw
    // PaneBYawDegrees about +y, double-sided); a sun and a point light; camera (0, PaneRoomCameraY, PaneRoomCameraZ) -> (0,
    // PaneRoomTargetY, 0), vertical field of view 60 degrees, environment 0.  /bg=1: without the panes.
    static constexpr std::string_view PaneRoom = "pane-room";
    static constexpr float PaneRoomCameraY = 1.6f, PaneRoomCameraZ = 4.5f, PaneRoomTargetY = 1.2f, PaneRoomCameraDistance = 4.518f;
    static constexpr u32   PaneRoomChecks = 16;
    static constexpr float PaneRoomCheck = 1.0f, PaneRoomCheckDark = 0.3f, PaneRoomCheckBright = 0.7f, PaneRoomRoughness = 0.8f;
    static constexpr float PaneRoomWallZ = -3.0f, PaneRoomWallWidth = 16.0f, PaneRoomWallHeight = 6.0f, PaneRoomWallBase = 0.5f;
    static constexpr float PaneAX = 0.0f, PaneAY = 1.2f, PaneAZ = 0.0f, PaneAWidth = 2.0f, PaneAHeight = 1.5f;
    static constexpr float PaneAR = 0.2f, PaneAG = 0.5f, PaneAB = 0.9f, PaneAAlpha = 0.5f;
    static constexpr float PaneBX = 1.2f, PaneBY = 1.2f, PaneBZ = -1.0f, PaneBSide = 1.5f, PaneBYawDegrees = -30.0f;
    static constexpr float PaneBR = 0.9f, PaneBG = 0.4f, PaneBB = 0.1f, PaneBAlpha = 0.8f;
    static constexpr float PaneRoomSunIrradiance = 3.0f, PaneRoomSunX = 0.4f, PaneRoomSunY = 0.7f, PaneRoomSunZ = 0.6f;
    static constexpr float PaneRoomPointX = -2.0f, PaneRoomPointY = 2.5f, PaneRoomPointZ = 2.0f;
    static constexpr float PaneRoomPointIntensity = 20.0f, PaneRoomPointRange = 12.0f;
    // F16 ticket 20b: clip-blend-orbit, decision 04 item 5's native blended-pane clip (not one of the ten names, in no rig list):
    // pane-room's floor, wall and lights with both panes LIT (metallic 0, roughness ClipPaneRoughness, alphas and colours of 20a's
    // panes; pane A's base colour factor times the ClipChecker texture, pane B untextured) and a scripted orbit about the back-wall
    // point (0, ClipOrbitCentreY, ClipOrbitCentreZ): position (ClipOrbitRadius sin phi, ClipOrbitHeight, ClipOrbitCentreZ +
    // ClipOrbitRadius cos phi), phi(t) = ClipOrbitAmplitudeDegrees sin(2 pi t / ClipOrbitPeriod), never a cut (clipOrbitCamera).  The
    // ClipChecker texture: ClipCheckerWidth x ClipCheckerHeight RGBA8 linear texels in cells of ClipCheckerCell, texel (x, y)
    // ClipCheckerDark when (x / ClipCheckerCell + y / ClipCheckerCell) is even, else ClipCheckerBright, alpha 255 (clipChecker).
    // Ticket 26b's glass clip reuses clipOrbitCamera and clipChecker; tools/f16_clip_check.py mirrors the camera and pane constants.
    static constexpr std::string_view ClipBlendOrbit = "clip-blend-orbit";
    static constexpr float ClipOrbitCentreY = 1.2f, ClipOrbitCentreZ = -3.0f, ClipOrbitRadius = 7.5f, ClipOrbitHeight = 1.6f;
    static constexpr double ClipOrbitAmplitudeDegrees = 12.0, ClipOrbitPeriod = 2.0;
    static constexpr float ClipOrbitDistance = 7.511f; // |(0, 0.4, 7.5)| = 7.51066: the default camera's distance to the centre
    static constexpr float ClipPaneRoughness = 0.3f;
    static constexpr u32 ClipCheckerWidth = 256, ClipCheckerHeight = 192, ClipCheckerCell = 16;
    static constexpr u8  ClipCheckerDark = 64, ClipCheckerBright = 255;
    /// F16 ticket 20b: the ClipChecker texture (ClipCheckerWidth x ClipCheckerHeight x 4 bytes, rows top first).
    [[nodiscard]] static std::vector<u8> clipChecker();
    /// F16 ticket 20b: the orbit pose at scene time `t` seconds (double precision, stored as float); target (0, ClipOrbitCentreY,
    /// ClipOrbitCentreZ).
    static void clipOrbitCamera(double t, glm::vec3& position, glm::vec3& target);
    // F16 ticket 26b: clip-glass-orbit, the raster-glass half of decision 04 item 5's native clip (not one of the ten names, in no rig
    // list): clip-blend-orbit's floor, lights and orbit camera (clipOrbitCamera) without panes A and B; the back wall cut into
    // ClipGlassWallColumns x ClipGlassWallRows checks of ClipGlassWallCell m (the floor's two materials; check (column, row) from
    // (-PaneRoomWallWidth / 2, 0) dark when column + row is even); pane G, one thin glass pane at pane A's placement (PaneA*), double-sided,
    // alphaMode opaque, transmission 1, ior ClipGlassIor, roughness ClipGlassRoughness, metallic 0, no volume, base colour (1, 1, 1) times
    // the ClipChecker texture (the raster transport draws it under --transmission raster).  tools/f16_clip_check.py mirrors the pane.
    static constexpr std::string_view ClipGlassOrbit = "clip-glass-orbit";
    static constexpr float ClipGlassWallCell = 0.25f, ClipGlassRoughness = 0.2f, ClipGlassIor = 1.5f;
    static constexpr u32   ClipGlassWallColumns = 64, ClipGlassWallRows = 24;
    // F16 ticket 17 (brief 17b): the fog-pane rigs (the FOG-1 / FOG-2 fixtures; not one of the ten names, in no rig list but
    // fogScenarios()): a lit opaque ground (y = 0, FogGroundSide m square, base FogGroundBase, roughness 1), a lit opaque back wall (z =
    // FogWallZ, FogWallWidth x FogWallHeight m standing on the ground, base FogWallBase; absent from fog-pane-400), a parked unlit opaque
    // 1 m quad behind the camera at (0, FogCameraY, FogParkedZ) (the same material feature union in every capture) and unlit panes facing
    // +z of colour (FogPaneR, FogPaneG, FogPaneB), alpha FogPaneAlpha: pane A and pane B (blended in fog-pane, opaque black in
    // fog-pane-black, absent from fog-pane-bg) and the far pane of fog-pane-400 (blended; opaque with /opaque=1); camera (0, FogCameraY,
    // 0) -> (0, FogCameraY, -1), vertical field of view 60 degrees, environment 0.  tools/f16_reference.py (FOG_PANES, FOG_PANE_400)
    // mirrors the panes.
    static constexpr float FogGroundSide = 400.0f, FogGroundBase = 0.5f;
    static constexpr float FogWallWidth = 200.0f, FogWallHeight = 60.0f, FogWallZ = -120.0f, FogWallBase = 0.6f;
    static constexpr float FogPaneR = 0.9f, FogPaneG = 0.3f, FogPaneB = 0.1f, FogPaneAlpha = 0.5f;
    static constexpr float FogPaneAX = -7.0f, FogPaneAY = 3.5f, FogPaneAZ = -20.0f, FogPaneAWidth = 10.0f, FogPaneAHeight = 6.0f;
    static constexpr float FogPaneBX = 22.0f, FogPaneBY = 8.0f, FogPaneBZ = -60.0f, FogPaneBWidth = 24.0f, FogPaneBHeight = 14.0f;
    static constexpr float FogPane400Y = 30.0f, FogPane400Z = -400.0f, FogPane400Width = 120.0f, FogPane400Height = 60.0f;
    static constexpr float FogParkedZ = 50.0f, FogCameraY = 1.7f;

private:
    void setupPaneRoom(ECS& ecs, GpuScene& scene, TextureManager& textures);
    void setupFog(ECS& ecs, GpuScene& scene);
    void setupPyramid(ECS& ecs, GpuScene& scene);
    void setupRoute(ECS& ecs, GpuScene& scene, TextureManager& textures);
    void setupRaster(ECS& ecs, GpuScene& scene);
    void setupRasterVolume(ECS& ecs, GpuScene& scene);
    void setupRasterExit(ECS& ecs, GpuScene& scene);
    void setupRasterLiquid(ECS& ecs, GpuScene& scene, TextureManager& textures);
    void setupLit(ECS& ecs, GpuScene& scene, TextureManager& textures);
    void setupCost(ECS& ecs, GpuScene& scene);
    void setupActivation(ECS& ecs, GpuScene& scene);
    void setupCull(ECS& ecs, GpuScene& scene, TextureManager& textures);
    void setupPlanes(ECS& ecs, GpuScene& scene); // the plane, quad and partial-render scenes

    const TransparencyScenarioSpec spec_;
    std::string name_;
    OitOrder order_;
    std::vector<EntityID> blended_, backdrop_;
    std::vector<EntityID> route_;
    std::vector<EntityID> lit_; // F16 ticket 14a: the lit rigs' entities that are not in blended_ (back plane, opaque spheres, lights)
    std::vector<EntityID> spheres_; // F16 ticket 22
    std::vector<EntityID> grow_;    // F16 closure (OIT5, second review 1(e)): activation-toggle/grow=1's small spheres
    u32 growMesh_ = ~0u;            // their mesh (the grid's sphere), for the spawn of update 2N + 1
    EntityID spawnGrowSphere(ECS& ecs, u32 index, bool blend);
    EntityID pane_ = INVALID_ENTITY, quad_ = INVALID_ENTITY, sun_ = INVALID_ENTITY; // F16 ticket 22
    EntityID toggleSlab_ = INVALID_ENTITY; // F16 ticket 27b
    MaterialDescriptionPtr routeStripped_;  // F16 R7 (second review): route-toggle/strip=1, the pane's extension while it is removed
    u32 toggleEvery_ = 0, updates_ = 0;
    bool toggleEvent_ = false;
    // F16 R7 (third closing review, item 1): route-toggle/late=1 -- the frame and held count observeBlendGate gave before this update,
    // the add's frame, the frames the add was observed held, and whether the add is still awaited (late=1 waits for its apply).
    u64 observedFrame_ = 0, lateAddFrame_ = 0;
    u32 observedHeld_ = 0, lateHeldObserved_ = 0;
    u32 observedRouted_ = 0, holdRoutedAtEdit_ = 0, holdRouteChecks_ = 0; // R7 residual review N1 (observeRoutedInstances)
    u32 observedUnion_ = 0, holdUnionAtEdit_ = 0; // F16.46 review round 3 (L1): observePipelineUnion, before the edit
    bool holdRouteMoved_ = false;
    u64 holdRebuildFrame_ = 0;       // R7 final review 2 (nb-liquid-rebuild)
    u32 holdChecksAfterRebuild_ = 0;
    void flipHoldVolumeSides();
    u32 lateBound_ = LateApplyBound; // R7 residual review: LateApplyBound clamped to the run (constructor)
    // F16 R7 residual: route-toggle/hold=K -- the scene (library edits at run time), the slab's and route-hold-glass's library materials,
    // the sphere mesh.
    GpuScene* holdScene_ = nullptr;
    u32 holdSlabMaterial_ = ~0u, holdGlassMaterial_ = ~0u, holdSphereMesh_ = ~0u;
    u32 holdVolumeMaterial_ = ~0u, holdTexture_ = ~0u; // R7 residual review 2 (nb-rebuild) and 3 (tt)
    u32 holdCarrierMaterial_ = ~0u; // F16.46 (WP UNION): route-hold-carrier (hold=shrink edits it)
    void applyRouteHoldEdit(ECS& ecs, std::string_view kind);
    bool lateAwaiting_ = false, lateFailed_ = false;
    ActivationToggleSchedule paneSchedule_; // F16.46 (WP EXCL review): activation-toggle's flips (toggleEvery_; inert for the other rigs)
    std::vector<u32> listing_;
    EntityID occluder_ = INVALID_ENTITY, light_ = INVALID_ENTITY;
    u32 mesh_ = ~0u;
    std::vector<EntityID> cullPrimitives_, cullScenery_; // F16 ticket 19: the cull rigs' primitives; their floor, wall and lights
    u32  q5Double_ = ~0u, q5Single_ = ~0u;               // F16 ticket 19: Q5's two library materials (cull-classes)
    bool cullToggle_ = false;                            // F16 ticket 19: cull-classes/toggle=1
};

} // namespace phosphor
