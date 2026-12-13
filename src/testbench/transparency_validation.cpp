#include "testbench/transparency_validation.h"
#include "testbench/particle_validation.h" // F16 ticket 33b: the particles-budget emitter of the particles-cap rig
#include "testbench/transmissive_shadow_validation.h" // F16 ticket 16: ticket 18a's roomCasters() (the gi-room walls)
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"
#include <cstdio>
#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace phosphor {
namespace {
// The names are mirrored by tools/f16_keys/*.py (tests/test_transparency_validation.cpp compares both).
constexpr std::array<std::string_view, 10> kAll{"oit-backdrop", "oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4",
                                                "oit-planes-6", "oit-planes-8",  "oit-quads",    "oit-absorbers", "oit-occluded"};
constexpr std::string_view kTestEnvironmentRig = "oit-test-environment";
// F16 ticket 14a: the lit rigs (bases outside the ten; mirrored by tools/f16_keys/14a.py).
constexpr std::array<std::string_view, 6> kLit{"lit-grid-opaque", "lit-grid-alpha1", "lit-grid-half", "lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"};
// Metallic per grid row and roughness per grid column of the lit-grid rigs; the hue k / 12 colours of lit-limit's point lights.
constexpr std::array<float, 5> kLitMetallic{0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
constexpr std::array<float, 7> kLitRoughness{0.1f, 0.2f, 0.35f, 0.5f, 0.7f, 0.85f, 1.0f};
constexpr std::array<std::array<float, 3>, 12> kLitHue{{{1.0f, 0.0f, 0.0f}, {1.0f, 0.5f, 0.0f}, {1.0f, 1.0f, 0.0f}, {0.5f, 1.0f, 0.0f},
                                                        {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.5f}, {0.0f, 1.0f, 1.0f}, {0.0f, 0.5f, 1.0f},
                                                        {0.0f, 0.0f, 1.0f}, {0.5f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.5f}}};
// F16 ticket 14b: the lit variant rigs (bases outside the ten and the six lit rigs; mirrored by tools/f16_keys/14b.py).
constexpr std::array<std::string_view, 4> kLitVariants{"lit-features-opaque", "lit-features-alpha1", "lit-textured-opaque", "lit-textured-alpha1"};
// F16 ticket 19: the cull-class rigs (bases outside the ten and the lit lists; mirrored by tools/f16_keys/19.py).
constexpr std::array<std::string_view, 4> kCull{"cull-classes", "cull-lit-opaque", "cull-lit-alpha1", "cull-mixed-overflow"};
// F16 ticket 15a: the lit-shadow rigs (bases outside the ten, the lit rigs and the variants; mirrored by tools/f16_keys/15a.py).
constexpr std::array<std::string_view, 3> kLitShadow{"lit-shadow-opaque", "lit-shadow-alpha1", "lit-shadow-half"};
// F16 ticket 16: the gi-room rigs (bases outside the ten and the lit rigs; mirrored by tools/f16_keys/16.py).
constexpr std::array<std::string_view, 3> kGiRoom{"gi-room-opaque", "gi-room-alpha1", "gi-room-half"};
// F16 ticket 16: the library material names of the five walls of roomCasters(), in its order.
constexpr std::array<const char*, 5> kGiRoomWalls{"gi-room-floor", "gi-room-ceiling", "gi-room-back", "gi-room-left", "gi-room-right"};
// F16 ticket 45: the cost rigs (bases outside the ten and every other list; driven by tools/f16_costs.py).
constexpr std::array<std::string_view, 6> kCost{"cost-quad64", "cost-pane-1", "cost-pane-2", "cost-four-panes", "cost-glass-pane", "cost-particles"};
// F16 ticket 45: a pixel rectangle [x0, x1) x [y0, y1) at a view distance.
struct CostRect {
    i32 x0, y0, x1, y1;
    float distance;
};
constexpr std::array<CostRect, 1> kCostQuad64{{{928, 508, 992, 572, 3.0f}}};
constexpr std::array<CostRect, 1> kCostPane1{{{0, 0, 1920, 1080, 3.0f}}};
constexpr std::array<CostRect, 2> kCostPane2{{{0, 0, 1920, 1080, 3.0f}, {0, 0, 1920, 1080, 3.5f}}};
// left, right, top, bottom: every pixel has exactly two fragments.
constexpr std::array<CostRect, 4> kCostFourPanes{{{0, 0, 960, 1080, 3.0f}, {960, 0, 1920, 1080, 3.2f}, {0, 0, 1920, 540, 3.4f}, {0, 540, 1920, 1080, 3.6f}}};
constexpr CostRect kCostGlass{0, 0, 960, 1080, 3.0f}; // the left half
// F16 ticket 25b: the raster-transport rigs (bases outside the ten and the lit rigs; mirrored by tools/f16_keys/25b.py, whose metric
// tools/f16_raster_compare.py duplicates the pane geometry below).
constexpr std::array<std::string_view, 4> kRaster{"ras-thin-smooth", "ras-thin-rough", "ras-blended-pane", "ras-budget-pane"};
// F16 ticket 25b: one glass pane (unit quad scaled to width x height at (x, y, 0)); T = the tint RasterTint*.
struct RasterPane {
    const char* name;
    float x, y, width, height, r, g, b, alpha, roughness, transmission, ior;
    bool blend;
};
constexpr float kT0 = TransparencyValidation::RasterTintR, kT1 = TransparencyValidation::RasterTintG, kT2 = TransparencyValidation::RasterTintB;
constexpr std::array<RasterPane, 4> kRasterThinSmooth{{
    {"ras-p0", -0.65f, 1.65f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.5f, false},
    {"ras-p1", 0.65f, 1.65f, 1.0f, 1.0f, kT0, kT1, kT2, 1.0f, 0.0f, 1.0f, 1.5f, false},
    {"ras-p2", -0.65f, 0.35f, 1.0f, 1.0f, kT0, kT1, kT2, 1.0f, 0.0f, 0.5f, 1.5f, false},
    {"ras-p3", 0.65f, 0.35f, 1.0f, 1.0f, kT0, kT1, kT2, 1.0f, 0.0f, 1.0f, 1.33f, false},
}};
constexpr std::array<RasterPane, 4> kRasterThinRough{{
    {"ras-p0", -0.65f, 1.65f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.2f, 1.0f, 1.5f, false},
    {"ras-p1", 0.65f, 1.65f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 1.0f, 1.5f, false},
    {"ras-p2", -0.65f, 0.35f, 1.0f, 1.0f, kT0, kT1, kT2, 1.0f, 0.2f, 1.0f, 1.33f, false},
    {"ras-p3", 0.65f, 0.35f, 1.0f, 1.0f, kT0, kT1, kT2, 1.0f, 0.5f, 0.5f, 1.5f, false},
}};
constexpr std::array<RasterPane, 2> kRasterBlended{{
    {"ras-b0", -0.65f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.2f, 1.0f, 1.5f, true},
    {"ras-b1", 0.65f, 1.0f, 1.0f, 1.0f, kT0, kT1, kT2, 0.5f, 0.5f, 1.0f, 1.5f, true},
}};
constexpr std::array<RasterPane, 1> kRasterBudget{{
    {"ras-budget-glass", -2.055f, 1.0f, 4.11f, 4.62f, 1.0f, 1.0f, 1.0f, 1.0f, 0.2f, 1.0f, 1.5f, false},
}};
// F16 ticket 26 (brief 26a1): the copy of ras-p1 of ras-thin-overlap (same description, z is TransparencyValidation::RasterOverlapZ).
constexpr RasterPane kRasterOverlapCopy{"ras-p1-copy", TransparencyValidation::RasterOverlapX, TransparencyValidation::RasterOverlapY,
                                        1.0f, 1.0f, kT0, kT1, kT2, 1.0f, 0.0f, 1.0f, 1.5f, false};
// F16 ticket 27: the volume rigs (bases outside the ten and every other list; mirrored by tools/f16_keys/27.py).
constexpr std::array<std::string_view, 2> kRasterVolume{"ras-volume-slab", "ras-absorption"};
// F16 ticket 27: ras-absorption's attenuation colour per row (lower, upper) and attenuation distance per column (exponents 2, 1, 1/3 over
// the 0.1 m path; tools/f16_keys/27.py ABSORPTION_COLOURS / ABSORPTION_DISTANCES).
constexpr std::array<std::array<float, 3>, 2> kAbsorptionColour{{{0.5f, 0.75f, 1.0f}, {1.0f, 0.65f, 0.4f}}};
constexpr std::array<float, 3> kAbsorptionDistance{0.05f, 0.1f, 0.3f};
// F16 ticket 27b: the two capture rigs of ticket 27b (bases outside the ten and every other list; mirrored by tools/f16_keys/27b.py).
constexpr std::array<std::string_view, 2> kRasterExit{"ras-foreground", "ras-offscreen"};
// F16 ticket 28: the liquid rig (a base outside the ten and every other list; mirrored by tools/f16_keys/28.py).
constexpr std::array<std::string_view, 1> kRasterLiquid{"ras-liquid-flat-bed"};
// F16 ticket 29: the dispersion rig (a base outside the ten and every other list; mirrored by tools/f16_keys/29.py).
constexpr std::array<std::string_view, 1> kRasterDispersion{"ras-dispersion"};
// specular-grid-sun (material_validation.cpp:476-481): ior per column, metallic / specular factor / specular colour per row.
constexpr std::array<float, 5> kFeatureIor{0.0f, 1.0f, 1.33f, 1.5f, 2.4f};
constexpr std::array<float, 5> kFeatureMetallic{0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
constexpr std::array<float, 5> kFeatureFactor{1.0f, 0.5f, 1.0f, 0.5f, 0.5f};
constexpr std::array<std::array<float, 3>, 5> kFeatureColour{{{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {2.0f, 2.0f, 2.0f}, {2.0f, 1.0f, 0.5f}, {2.0f, 2.0f, 2.0f}}};
// F16 ticket 17 (brief 17b): the fog-pane rigs (bases outside the ten and every other list; mirrored by tools/f16_keys/17.py).
constexpr std::array<std::string_view, 4> kFogPane{"fog-pane", "fog-pane-bg", "fog-pane-black", "fog-pane-400"};

// Test seam of ScopedTestEnvironment (single threaded by contract).
bool  g_testEnvironment = false;
float g_testEnvironmentRadiance = 0.0f;

// The frozen plane table of the ticket (colours and alphas dyadic: exact in float32 and half).
struct PlaneRow {
    float r, g, b, alpha, yawDegrees, pitchDegrees;
};
constexpr std::array<PlaneRow, 8> kPlaneRows{{
    {4.0f, 0.5f, 0.25f, 0.25f, +25.0f, 0.0f},
    {0.25f, 3.0f, 0.5f, 0.5f, -25.0f, 0.0f},
    {0.5f, 0.25f, 2.0f, 0.75f, 0.0f, +20.0f},
    {1.0f, 1.0f, 1.0f, 0.375f, 0.0f, -20.0f},
    {2.0f, 2.0f, 0.125f, 0.3125f, +12.0f, +12.0f},
    {0.125f, 2.0f, 2.0f, 0.625f, -12.0f, -12.0f},
    {3.0f, 0.125f, 3.0f, 0.1875f, +30.0f, -8.0f},
    {0.625f, 0.625f, 0.625f, 0.875f, -30.0f, +8.0f},
}};

// The integer generator of the ticket: s <- (1664525 s + 1013904223) mod 2^32, r(n) = (s >> 16) mod n.
struct Stream {
    u32 s;
    u32 r(u32 n) {
        s = s * 1664525u + 1013904223u;
        return (s >> 16) % n;
    }
};

std::vector<u32> fisherYates(u32 count, Stream& stream) {
    std::vector<u32> permutation(count);
    for (u32 i = 0; i < count; ++i) permutation[i] = i;
    for (u32 i = count; i-- > 1;) std::swap(permutation[i], permutation[stream.r(i + 1)]);
    return permutation;
}

enum class PartialVariant : u8 { Cap, NoBursts, NoFar, Over }; // F16 ticket 12: the fields of oit-partial-render

struct Parsed {
    bool ok = false;
    std::string_view base;
    bool cullQ5Single = false, cullToggle = false, cullNormalTex = false; // F16 ticket 19: the cull rigs' fields
    TransparencyScenarioSpec::QuadOrder quadOrder = TransparencyScenarioSpec::QuadOrder::Generated;
    bool dup = false, bg = false, light = false;
    u32 latticeQuads = 0; // F16 ticket 11: the N of /n=N (0 = the 64 generated quads)
    bool mirror = false;  // F16 ticket 24: /mirror=1 on route-glass and route-twin-blend
    bool routeRouted = false; // F16 R7: /routed=1 on route-toggle
    bool routeBlend = false;  // F16 R7: /blend=1 on route-toggle
    bool routeThin = false;   // F16 R7: /thin=1 on route-toggle
    bool routeStrip = false;  // F16 R7 (second review): /strip=1 on route-toggle (alone)
    bool routeSolo = false;   // F16 R7 (third review): /solo=1 on route-toggle (with or without /blend=1)
    bool routeLate = false, routeLateDeclared = false; // F16 R7 (second closing review): /late=1, /declared=1 on route-toggle
    std::string_view routeHold; // F16 R7 residual review: /hold=K on route-toggle (alone)
    PartialVariant partial = PartialVariant::Cap; // F16 ticket 12
    std::string_view activation; bool declared = false; std::string_view state; // F16 ticket 22
    bool activationGrow = false; // F16 closure (OIT5, second review 1(e)): activation-toggle/grow=1
    bool costEnv0 = false, costVolume = false, costBigPool = false; // F16 ticket 45
    bool fogOpaque = false; // F16 ticket 17 (brief 17b): /opaque=1 on fog-pane-400
    bool ttTwin = false, ttPlain = false; // F16 ticket 14b: /tt-twin=1, /tt-plain=1 on lit-textured-alpha1
    bool xfCandidate = false, xfTwin = false; // D10: /xf-candidate=1, /xf-twin=1 on lit-textured-alpha1
    bool partialParticles = false; // F16 ticket 33b: oit-partial-render/particles=1 (the particles-cap rig)
    bool untinted = false; // F16 ticket 25b: /untinted=1 on ras-thin-smooth
    bool grazing = false;  // F16 ticket 27 (grazing): /grazing=1 on ras-thin-smooth
    bool back = false; // F16 ticket 26 (brief 26a1): /back=1 on ras-thin-overlap
    bool volumeDoubleSided = false, absorptionClear = false, budgetThickness = false; // F16 ticket 27
    std::string_view toggleState; // F16 ticket 27b: ras-volume-toggle /state=opaque|blend|absent
    bool emitter = false;         // F16 ticket 27b: ras-foreground/emitter=1
    bool emitterSoft = false;     // F16 closure (27c case iv): ras-foreground/emitter=soft (sets `emitter` too)
    bool liquidHintZero = false, budgetLiquid = false; // F16 ticket 28
    bool dispersionZero = false, budgetDispersion = false, liquidDispersion = false; // F16 ticket 29
};

// F16 ticket 24: the stable view of a route rig name, empty when `base` is not one.
std::string_view routeStable(std::string_view base) {
    for (const std::string_view name : {TransparencyValidation::RouteGlass, TransparencyValidation::RouteTwinBlend,
                                        TransparencyValidation::RouteMixed, TransparencyValidation::RouteToggle})
        if (name == base) return name;
    return {};
}

// F16 ticket 14a: the stable view of a lit rig name, empty when `base` is not one.
std::string_view litStable(std::string_view base) {
    for (const std::string_view name : kLit)
        if (name == base) return name;
    for (const std::string_view name : kLitVariants) // F16 ticket 14b
        if (name == base) return name;
    return {};
}

// F16 ticket 19: the stable view of a cull rig name, empty when `base` is not one.
std::string_view cullStable(std::string_view base) {
    for (const std::string_view name : kCull)
        if (name == base) return name;
    return {};
}

// F16 ticket 15a: the stable view of a lit-shadow rig name, empty when `base` is not one.
std::string_view litShadowStable(std::string_view base) {
    for (const std::string_view name : kLitShadow)
        if (name == base) return name;
    return {};
}

// F16 ticket 16: the stable view of a gi-room rig name, empty when `base` is not one.
std::string_view giRoomStable(std::string_view base) {
    for (const std::string_view name : kGiRoom)
        if (name == base) return name;
    return {};
}

// F16 ticket 25b: the stable view of a raster rig name, empty when `base` is not one.
std::string_view rasterStable(std::string_view base) {
    for (const std::string_view name : kRaster)
        if (name == base) return name;
    if (base == TransparencyValidation::RasterThinOverlap) return TransparencyValidation::RasterThinOverlap; // F16 ticket 26 (brief 26a1)
    return {};
}

// F16 ticket 25b: the panes of a raster rig, in table order.
std::span<const RasterPane> rasterPanes(std::string_view raster) {
    if (raster == TransparencyValidation::RasterThinSmooth) return kRasterThinSmooth;
    if (raster == TransparencyValidation::RasterThinRough) return kRasterThinRough;
    if (raster == TransparencyValidation::RasterBlendedPane) return kRasterBlended;
    if (raster == TransparencyValidation::RasterBudgetPane) return kRasterBudget;
    if (raster == TransparencyValidation::RasterThinOverlap) return kRasterThinSmooth; // F16 ticket 26 (brief 26a1): setup adds the copy
    return {};
}

// F16 ticket 27: the stable view of a volume rig name, empty when `base` is not one.
std::string_view rasterVolumeStable(std::string_view base) {
    for (const std::string_view name : kRasterVolume)
        if (name == base) return name;
    return {};
}

// F16 ticket 27b: the stable view of an exit rig name (kRasterExit) or of ras-volume-toggle, empty when `base` is neither.
std::string_view rasterExitStable(std::string_view base) {
    for (const std::string_view name : kRasterExit)
        if (name == base) return name;
    if (base == TransparencyValidation::RasterVolumeToggle) return TransparencyValidation::RasterVolumeToggle;
    return {};
}

// F16 ticket 28: the stable view of the liquid rig name (kRasterLiquid), empty when `base` is not it.
std::string_view rasterLiquidStable(std::string_view base) {
    for (const std::string_view name : kRasterLiquid)
        if (name == base) return name;
    return {};
}

// F16 ticket 29: the stable view of the dispersion rig name (kRasterDispersion), empty when `base` is not it.
std::string_view rasterDispersionStable(std::string_view base) {
    for (const std::string_view name : kRasterDispersion)
        if (name == base) return name;
    return {};
}

// F16 ticket 22: the stable view of an activation-toggle state, empty for anything else.
std::string_view stableState(std::string_view v) {
    for (const std::string_view name : {std::string_view("opaque"), std::string_view("blend"), std::string_view("absent")})
        if (name == v) return name;
    return {};
}

// F16 ticket 45: the stable view of a cost rig name, empty when `base` is not one.
std::string_view costStable(std::string_view base) {
    for (const std::string_view name : kCost)
        if (name == base) return name;
    return {};
}

// F16 ticket 45: the pane rectangles of a cost rig, in table order (empty for the glass and particle rigs).
std::span<const CostRect> costPaneRects(std::string_view cost) {
    if (cost == TransparencyValidation::CostQuad64) return kCostQuad64;
    if (cost == TransparencyValidation::CostPane1) return kCostPane1;
    if (cost == TransparencyValidation::CostPane2) return kCostPane2;
    if (cost == TransparencyValidation::CostFourPanes) return kCostFourPanes;
    return {};
}

// F16 ticket 17 (brief 17b): the stable view of a fog-pane rig name, empty when `base` is not one.
std::string_view fogStable(std::string_view base) {
    for (const std::string_view name : kFogPane)
        if (name == base) return name;
    return {};
}

// F16 ticket 14a: the direction a directional or spot light travels is local -Z of its transform (glass_receiver_validation.cpp's helper).
glm::quat orientLight(glm::vec3 towardLight) {
    const glm::vec3 direction = -glm::normalize(towardLight);
    const glm::vec3 forward(0.0f, 0.0f, -1.0f);
    const float cosine = std::clamp(glm::dot(forward, direction), -1.0f, 1.0f);
    if (cosine > 0.999999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (cosine < -0.999999f) return glm::angleAxis(glm::pi<float>(), glm::vec3(0.0f, 1.0f, 0.0f));
    return glm::angleAxis(std::acos(cosine), glm::normalize(glm::cross(forward, direction)));
}

// F16 ticket 11: the N of /n=N -- decimal digits without a leading zero, 1 ... TransparencyValidation::LatticeQuadMax.
bool parseQuadCount(std::string_view value, u32& out) {
    if (value.empty() || value.size() > 4 || value[0] == '0') return false;
    u32 n = 0;
    for (const char c : value) {
        if (c < '0' || c > '9') return false;
        n = n * 10u + static_cast<u32>(c - '0');
    }
    if (n > TransparencyValidation::LatticeQuadMax) return false;
    out = n;
    return true;
}

bool isPlaneRig(std::string_view base) { return base.rfind("oit-planes-", 0) == 0 || base == "oit-occluded"; }
bool isLitRig(std::string_view base) { return base.size() == 12 && base.rfind("oit-planes-", 0) == 0 && base.back() >= '1' && base.back() <= '4'; }

// `name[/key=value...]`: each key at most once; `order` on the quad rigs, `dup` on the plane rigs, `light` on oit-planes-1..4, `bg` anywhere.
Parsed parse(std::string_view scenario) {
    Parsed out;
    const size_t slash = scenario.find('/');
    std::string_view base = scenario.substr(0, slash);
    if (base == kTestEnvironmentRig) {
        if (!g_testEnvironment || slash != std::string_view::npos) return out;
        out.base = kAll[0];
        out.ok = true;
        return out;
    }
    if (base == TransparencyValidation::PyramidRig) {
        // Ticket 23's rig: no field is accepted.
        if (slash != std::string_view::npos) return out;
        out.base = TransparencyValidation::PyramidRig;
        out.ok = true;
        return out;
    }
    if (base == TransparencyValidation::PaneRoom) {
        // F16 ticket 20a: pane-room takes `/bg=1` (no pane) and nothing else (the whole rest after the first `/`).
        out.base = TransparencyValidation::PaneRoom;
        if (slash != std::string_view::npos) {
            if (scenario.substr(slash + 1) == "bg=1") out.bg = true;
            else return out;
        }
        out.ok = true;
        return out;
    }
    if (base == TransparencyValidation::ClipBlendOrbit) {
        // F16 ticket 20b: clip-blend-orbit takes no field.
        if (slash != std::string_view::npos) return out;
        out.base = TransparencyValidation::ClipBlendOrbit;
        out.ok = true;
        return out;
    }
    if (base == TransparencyValidation::ClipGlassOrbit) {
        // F16 ticket 26b: clip-glass-orbit takes no field.
        if (slash != std::string_view::npos) return out;
        out.base = TransparencyValidation::ClipGlassOrbit;
        out.ok = true;
        return out;
    }
    if (const std::string_view fog = fogStable(base); !fog.empty()) {
        // F16 ticket 17 (brief 17b): the fog-pane rigs take no field, except `/opaque=1` on fog-pane-400 (the whole rest after the first `/`).
        out.base = fog;
        if (slash != std::string_view::npos) {
            if (fog == "fog-pane-400" && scenario.substr(slash + 1) == "opaque=1") out.fogOpaque = true;
            else return out;
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view route = routeStable(base); !route.empty()) {
        // F16 ticket 24: the route rigs take `/mirror=1` (route-glass and route-twin-blend only, at most once) and nothing else.
        // F16 R7: route-toggle takes `/routed=1`, `/blend=1` and `/thin=1` (each at most once, any order): the slab and the sphere
        // blended and the cells lit (routed under --transmission auto; lit cells are featureless: the pane is the last featured material
        // that can reach the visibility buffer),
        // the pane blended at the load (with /routed=1 every featured material is routed, the first toggle brings the pane back to the
        // visibility buffer) and a weight-1 thin subsurface lobe on the pane (a routed thin-subsurface material while it is blended).
        out.base = route;
        bool seenMirror = false, seenBlend = false, seenThin = false, seenRouted = false;
        std::string_view routeRest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
        while (slash != std::string_view::npos) {
            const size_t routeNext = routeRest.find('/');
            const std::string_view field = routeRest.substr(0, routeNext);
            if (field == "blend=1" && route == TransparencyValidation::RouteToggle && !seenBlend) {
                seenBlend      = true;
                out.routeBlend = true;
            } else if (field == "thin=1" && route == TransparencyValidation::RouteToggle && !seenThin) {
                seenThin      = true;
                out.routeThin = true;
            } else if (field == "routed=1" && route == TransparencyValidation::RouteToggle && !seenRouted) {
                seenRouted      = true;
                out.routeRouted = true;
            } else if (field == "strip=1" && route == TransparencyValidation::RouteToggle && !out.routeStrip) {
                out.routeStrip = true; // F16 R7 (second review, finding 1): alone (checked after the loop)
            } else if (field == "solo=1" && route == TransparencyValidation::RouteToggle && !out.routeSolo) {
                out.routeSolo = true; // F16 R7 (third review, finding 1): without /routed=1 or /strip=1 (checked after the loop)
            } else if (field == "late=1" && route == TransparencyValidation::RouteToggle && !out.routeLate) {
                out.routeLate = true; // F16 R7 (second closing review, item 1): alone or with /declared=1 (checked after the loop)
            } else if (field == "declared=1" && route == TransparencyValidation::RouteToggle && !out.routeLateDeclared) {
                out.routeLateDeclared = true; // F16 R7 (second closing review, item 1): with /late=1 (checked after the loop)
            } else if (field.starts_with("hold=") && route == TransparencyValidation::RouteToggle && out.routeHold.empty()) {
                // F16 R7 residual review: alone (checked after the loop); the value is one of the kinds, kept as a literal
                // R7 residual review items 1-3: sheen, tt, nb-spawn, nb-rebuild; N1: nb-glass; final review 2: nb-liquid-rebuild.
                // F16.46 (WP UNION): tt-new, shrink; review round 2 (D2): trans-new.
                static constexpr std::array<std::string_view, 17> kHold{"trans", "liquid", "thick", "spawn", "own", "move", "rebuild",
                                                                        "sheen", "tt", "nb-spawn", "nb-rebuild", "sheen-new", "nb-glass",
                                                                        "nb-liquid-rebuild", "tt-new", "shrink", "trans-new"};
                const auto kind = std::find(kHold.begin(), kHold.end(), field.substr(5));
                if (kind == kHold.end()) return out;
                out.routeHold = *kind;
            } else {
                if (field != "mirror=1" || seenMirror || (route != TransparencyValidation::RouteGlass && route != TransparencyValidation::RouteTwinBlend))
                    return out;
                seenMirror = true;
                out.mirror = true;
            }
            if (routeNext == std::string_view::npos) break;
            routeRest = routeRest.substr(routeNext + 1);
        }
        if (out.routeStrip && (out.routeRouted || out.routeBlend || out.routeThin)) return out; // /strip=1 changes the toggle: alone
        // /solo=1: the pane is the only routed instance -- with /blend=1 from the load; without it (F16 R7 third closing review, item 4)
        // the pane starts opaque, a BLEND-only load (the slab and the sphere blended, featureless) whose first toggle routes the pane.
        if (out.routeSolo && (out.routeRouted || out.routeStrip)) return out;
        if (out.routeLate && (out.routeSolo || out.routeBlend || out.routeRouted || out.routeStrip || out.routeThin)) return out; // /late=1: alone
        if (out.routeLateDeclared && !out.routeLate) return out;           // /declared=1: the reference of /late=1
        if (!out.routeHold.empty() && (out.routeSolo || out.routeBlend || out.routeRouted || out.routeStrip || out.routeThin || out.routeLate))
            return out; // F16 R7 residual: /hold=K alone
        out.ok = true;
        return out;
    }
    if (const std::string_view litBase = litStable(base); !litBase.empty()) {
        // F16 ticket 14a: the lit rigs take `/bg=1` (lit-grid-half only) and nothing else; ticket 14b: lit-textured-alpha1 takes
        // `/tt-twin=1`, `/tt-plain=1`, `/xf-candidate=1` or `/xf-twin=1` (one field, once).
        out.base = litBase;
        if (slash != std::string_view::npos) {
            const std::string_view field = scenario.substr(slash + 1);
            const bool textured = litBase == "lit-textured-alpha1";
            if (field == "bg=1" && litBase == "lit-grid-half") out.bg = true;
            else if (field == "tt-twin=1" && textured) out.ttTwin = true;
            else if (field == "tt-plain=1" && textured) out.ttPlain = true;
            else if (field == "xf-candidate=1" && textured) out.xfCandidate = true;
            else if (field == "xf-twin=1" && textured) out.xfTwin = true;
            else return out;
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view shadowBase = litShadowStable(base); !shadowBase.empty()) {
        // F16 ticket 15a: the lit-shadow rigs take `/bg=1` (lit-shadow-half only) and nothing else.
        out.base = shadowBase;
        if (slash != std::string_view::npos) {
            if (scenario.substr(slash + 1) == "bg=1" && shadowBase == "lit-shadow-half") out.bg = true;
            else return out;
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view roomBase = giRoomStable(base); !roomBase.empty()) {
        // F16 ticket 16: the gi-room rigs take `/bg=1` (gi-room-half only) and nothing else.
        out.base = roomBase;
        if (slash != std::string_view::npos) {
            if (scenario.substr(slash + 1) == "bg=1" && roomBase == "gi-room-half") out.bg = true;
            else return out;
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view rasterBase = rasterStable(base); !rasterBase.empty()) {
        // F16 ticket 25b: the raster rigs take `/mirror=1` (any), `/bg=1` (ras-budget-pane only, not with mirror) and `/untinted=1`
        // (ras-thin-smooth only), each at most once, in any order.  F16 ticket 27 (grazing): `/grazing=1` (ras-thin-smooth only), same rule.
        out.base = rasterBase;
        bool seenMirror = false, seenBg = false, seenUntinted = false;
        bool seenGrazing = false; // F16 ticket 27 (grazing)
        bool seenBack = false; // F16 ticket 26 (brief 26a1)
        bool seenThickness = false; // F16 ticket 27
        bool seenLiquid = false; // F16 ticket 28
        bool seenDispersion = false; // F16 ticket 29
        std::string_view rasterRest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
        while (slash != std::string_view::npos) {
            const size_t rasterNext = rasterRest.find('/');
            const std::string_view field = rasterRest.substr(0, rasterNext);
            if (field == "mirror=1") {
                if (seenMirror) return out;
                seenMirror = true;
                out.mirror = true;
            } else if (field == "bg=1" && rasterBase == TransparencyValidation::RasterBudgetPane) {
                if (seenBg) return out;
                seenBg = true;
                out.bg = true;
            } else if (field == "untinted=1" && rasterBase == TransparencyValidation::RasterThinSmooth) {
                if (seenUntinted) return out;
                seenUntinted = true;
                out.untinted = true;
            } else if (field == "grazing=1" && rasterBase == TransparencyValidation::RasterThinSmooth) { // F16 ticket 27 (grazing)
                if (seenGrazing) return out;
                seenGrazing = true;
                out.grazing = true;
            } else if (field == "back=1" && rasterBase == TransparencyValidation::RasterThinOverlap) { // F16 ticket 26 (brief 26a1)
                if (seenBack) return out;
                seenBack = true;
                out.back = true;
            } else if (field == "thickness=0.05" && rasterBase == TransparencyValidation::RasterBudgetPane) { // F16 ticket 27
                if (seenThickness) return out;
                seenThickness = true;
                out.budgetThickness = true;
            } else if (field == "liquid=1" && rasterBase == TransparencyValidation::RasterBudgetPane) { // F16 ticket 28
                if (seenLiquid) return out;
                seenLiquid = true;
                out.budgetLiquid = true;
            } else if (field == "dispersion=1" && rasterBase == TransparencyValidation::RasterBudgetPane) { // F16 ticket 29
                if (seenDispersion) return out;
                seenDispersion = true;
                out.budgetDispersion = true;
            } else {
                return out;
            }
            if (rasterNext == std::string_view::npos) break;
            rasterRest = rasterRest.substr(rasterNext + 1);
        }
        if (out.mirror && out.bg) return out; // no glass to mirror
        if (out.mirror && out.back) return out; // F16 ticket 26 (brief 26a1): /back=1 has no ras-p0 to mirror
        if (out.budgetThickness && out.bg) return out; // F16 ticket 27: no glass to thicken
        if (out.budgetLiquid && (out.bg || out.budgetThickness)) return out; // F16 ticket 28: no glass to make liquid, or two volume blocks
        if (out.budgetDispersion && !out.budgetThickness) return out; // F16 ticket 29: dispersion needs /thickness=0.05's volume block
        out.ok = true;
        return out;
    }
    if (const std::string_view volumeBase = rasterVolumeStable(base); !volumeBase.empty()) {
        // F16 ticket 27: ras-volume-slab takes `/double-sided=1` and `/mirror=1`, ras-absorption takes `/clear=1`, each at most once, in any order.
        out.base = volumeBase;
        const bool slab = volumeBase == TransparencyValidation::RasterVolumeSlab;
        bool seenDoubleSided = false, seenVolumeMirror = false, seenClear = false;
        std::string_view volumeRest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
        while (slash != std::string_view::npos) {
            const size_t volumeNext = volumeRest.find('/');
            const std::string_view field = volumeRest.substr(0, volumeNext);
            if (field == "double-sided=1" && slab) {
                if (seenDoubleSided) return out;
                seenDoubleSided = true;
                out.volumeDoubleSided = true;
            } else if (field == "mirror=1" && slab) {
                if (seenVolumeMirror) return out;
                seenVolumeMirror = true;
                out.mirror = true;
            } else if (field == "clear=1" && !slab) {
                if (seenClear) return out;
                seenClear = true;
                out.absorptionClear = true;
            } else {
                return out;
            }
            if (volumeNext == std::string_view::npos) break;
            volumeRest = volumeRest.substr(volumeNext + 1);
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view exitBase = rasterExitStable(base); !exitBase.empty()) {
        // F16 ticket 27b: ras-foreground takes `/mirror=1` or `/emitter=1`, ras-volume-toggle `/state=opaque|blend|absent` (one field, once:
        // the whole rest after the first `/`; the state is stableState's literal), ras-offscreen no field.
        out.base = exitBase;
        if (slash != std::string_view::npos) {
            const std::string_view field      = scenario.substr(slash + 1);
            const bool             foreground = exitBase == TransparencyValidation::RasterForeground;
            const bool             toggle     = exitBase == TransparencyValidation::RasterVolumeToggle && field.rfind("state=", 0) == 0;
            const std::string_view state      = toggle ? stableState(field.substr(6)) : std::string_view{};
            if (foreground && field == "mirror=1") out.mirror = true;
            else if (foreground && field == "emitter=1") out.emitter = true;
            else if (foreground && field == "emitter=soft") out.emitter = out.emitterSoft = true;
            else if (!state.empty()) out.toggleState = state;
            else return out;
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view liquidBase = rasterLiquidStable(base); !liquidBase.empty()) {
        // F16 ticket 28: ras-liquid-flat-bed takes `/hint=0` or `/mirror=1` (one field, once, never both: the whole rest after the first `/`
        // must equal one of them).  F16 ticket 29: `/dispersion=20` alone or with `/hint=0` (either order), never with `/mirror=1`.
        out.base = liquidBase;
        if (slash != std::string_view::npos) {
            const std::string_view field = scenario.substr(slash + 1);
            if (field == "hint=0") out.liquidHintZero = true;
            else if (field == "mirror=1") out.mirror = true;
            else if (field == "dispersion=20") out.liquidDispersion = true; // F16 ticket 29
            else if (field == "hint=0/dispersion=20" || field == "dispersion=20/hint=0") { // F16 ticket 29
                out.liquidHintZero   = true;
                out.liquidDispersion = true;
            }
            else return out;
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view dispersionBase = rasterDispersionStable(base); !dispersionBase.empty()) {
        // F16 ticket 29: ras-dispersion takes `/dispersion=0` and `/mirror=1`, each at most once, in any order.
        out.base = dispersionBase;
        bool seenZero = false, seenDispersionMirror = false;
        std::string_view dispersionRest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
        while (slash != std::string_view::npos) {
            const size_t dispersionNext = dispersionRest.find('/');
            const std::string_view field = dispersionRest.substr(0, dispersionNext);
            if (field == "dispersion=0") {
                if (seenZero) return out;
                seenZero = true;
                out.dispersionZero = true;
            } else if (field == "mirror=1") {
                if (seenDispersionMirror) return out;
                seenDispersionMirror = true;
                out.mirror = true;
            } else {
                return out;
            }
            if (dispersionNext == std::string_view::npos) break;
            dispersionRest = dispersionRest.substr(dispersionNext + 1);
        }
        out.ok = true;
        return out;
    }
    if (base == TransparencyValidation::PartialRenderRig) {
        // F16 ticket 12: oit-partial-render takes `/bursts=0`, `/no-far=1` or `/over=1` (at most one of them) and `/bg=1`, each once.
        out.base = TransparencyValidation::PartialRenderRig;
        bool seenVariant = false, seenBg = false;
        bool seenParticles = false; // F16 ticket 33b: `/particles=1`, at most once, with any other field
        std::string_view partialRest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
        while (slash != std::string_view::npos) {
            const size_t partialNext = partialRest.find('/');
            const std::string_view field = partialRest.substr(0, partialNext);
            if (field == "bg=1") {
                if (seenBg) return out;
                seenBg = true;
                out.bg = true;
            } else if (field == "bursts=0" || field == "no-far=1" || field == "over=1") {
                if (seenVariant) return out;
                seenVariant = true;
                out.partial = field == "bursts=0" ? PartialVariant::NoBursts : field == "no-far=1" ? PartialVariant::NoFar : PartialVariant::Over;
            } else if (field == "particles=1") { // F16 ticket 33b
                if (seenParticles) return out;
                seenParticles = true;
                out.partialParticles = true;
            } else {
                return out;
            }
            if (partialNext == std::string_view::npos) break;
            partialRest = partialRest.substr(partialNext + 1);
        }
        out.ok = true;
        return out;
    }
    if (const std::string_view costBase = costStable(base); !costBase.empty()) {
        // F16 ticket 45: the cost rigs take `/bg=1` (any), `/env=0` (cost-quad64), `/volume=1` (cost-glass-pane) and `/n=1048576`
        // (cost-particles), each at most once, in any order; `/volume=1` and `/n=1048576` are refused with `/bg=1`.
        out.base = costBase;
        bool seenBg = false, seenEnv = false, seenVolume = false, seenCount = false;
        std::string_view costRest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
        while (slash != std::string_view::npos) {
            const size_t costNext = costRest.find('/');
            const std::string_view field = costRest.substr(0, costNext);
            const bool bgField     = field == "bg=1" && !seenBg;
            const bool envField    = field == "env=0" && costBase == TransparencyValidation::CostQuad64 && !seenEnv;
            const bool volumeField = field == "volume=1" && costBase == TransparencyValidation::CostGlassPane && !seenVolume;
            const bool countField  = field == "n=1048576" && costBase == TransparencyValidation::CostParticles && !seenCount;
            if (!bgField && !envField && !volumeField && !countField) return out;
            seenBg = seenBg || bgField;
            seenEnv = seenEnv || envField;
            seenVolume = seenVolume || volumeField;
            seenCount = seenCount || countField;
            if (costNext == std::string_view::npos) break;
            costRest = costRest.substr(costNext + 1);
        }
        if (seenBg && (seenVolume || seenCount)) return out;
        out.bg = seenBg;
        out.costEnv0 = seenEnv;
        out.costVolume = seenVolume;
        out.costBigPool = seenCount;
        out.ok = true;
        return out;
    }
    if (base == TransparencyValidation::ActivationToggle || base == TransparencyValidation::TinyQuad) {
        // F16 ticket 22: at most ONE field: declared=1 and state=opaque|blend|absent (activation-toggle), bg=1 (tiny-quad); F16 closure
        // (OIT5, second review 1(e)): grow=1 (activation-toggle).
        const bool toggle = base == TransparencyValidation::ActivationToggle;
        out.activation    = toggle ? TransparencyValidation::ActivationToggle : TransparencyValidation::TinyQuad;
        out.base          = out.activation;
        if (slash == std::string_view::npos) {
            out.ok = true;
            return out;
        }
        const std::string_view field = scenario.substr(slash + 1);
        if (toggle && field == "declared=1") out.declared = true;
        else if (toggle && field == "grow=1") out.activationGrow = true;
        else if (toggle && field.rfind("state=", 0) == 0) {
            out.state = stableState(field.substr(6));
            if (out.state.empty()) return out;
        } else if (!toggle && field == "bg=1") out.bg = true;
        else return out;
        out.ok = true;
        return out;
    }
    if (const std::string_view cullBase = cullStable(base); !cullBase.empty()) {
        // F16 ticket 19: at most ONE field: bg=1, toggle=1 or q5-single=1 (cull-classes), bg=1 (cull-mixed-overflow), normal-tex=1 (cull-lit-*).
        out.base = cullBase;
        if (slash == std::string_view::npos) {
            out.ok = true;
            return out;
        }
        const std::string_view field = scenario.substr(slash + 1);
        const bool classes = cullBase == TransparencyValidation::CullClasses;
        const bool mixed   = cullBase == TransparencyValidation::CullMixedOverflow;
        if (field == "bg=1" && (classes || mixed)) out.bg = true;
        else if (field == "toggle=1" && classes) out.cullToggle = true;
        else if (field == "q5-single=1" && classes) out.cullQ5Single = true;
        else if (field == "normal-tex=1" && !classes && !mixed) out.cullNormalTex = true;
        else return out;
        out.ok = true;
        return out;
    }
    if (std::find(kAll.begin(), kAll.end(), base) == kAll.end()) return out;
    for (std::string_view name : kAll)
        if (name == base) out.base = name; // the stable view
    bool seenOrder = false, seenDup = false, seenBg = false, seenLight = false;
    bool seenCount = false; // F16 ticket 11: /n=N
    std::string_view rest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
    while (slash != std::string_view::npos) {
        const size_t next = rest.find('/');
        const std::string_view field = rest.substr(0, next);
        const size_t eq = field.find('=');
        if (eq == std::string_view::npos || eq == 0) return out;
        const std::string_view key = field.substr(0, eq), value = field.substr(eq + 1);
        if (key == "order") {
            if (seenOrder || (base != "oit-quads" && base != "oit-absorbers")) return out;
            seenOrder = true;
            if (value == "sorted") out.quadOrder = TransparencyScenarioSpec::QuadOrder::Sorted;
            else if (value == "front") out.quadOrder = TransparencyScenarioSpec::QuadOrder::Front;
            else return out;
        } else if (key == "dup" || key == "bg" || key == "light") {
            bool& seen = key == "dup" ? seenDup : key == "bg" ? seenBg : seenLight;
            bool& flag = key == "dup" ? out.dup : key == "bg" ? out.bg : out.light;
            if (seen || value != "1") return out;
            if ((key == "dup" && !isPlaneRig(base)) || (key == "light" && !isLitRig(base))) return out;
            seen = true;
            flag = true;
        } else if (key == "n") { // F16 ticket 11: N lattice quads on oit-quads (the sort limit and its cost)
            if (seenCount || base != "oit-quads" || !parseQuadCount(value, out.latticeQuads)) return out;
            seenCount = true;
        } else {
            return out;
        }
        if (next == std::string_view::npos) break;
        rest = rest.substr(next + 1);
    }
    if (out.light && (out.dup || seenOrder)) return out; // the lit variant takes neither a duplicated plane nor a quad order
    if (seenCount && seenOrder) return out; // F16 ticket 11: /n=N rigs keep the generated order
    out.ok = true;
    return out;
}

std::string_view stableBase(std::string_view base) {
    if (base == TransparencyValidation::PyramidRig) return TransparencyValidation::PyramidRig;
    if (base == TransparencyValidation::PaneRoom) return TransparencyValidation::PaneRoom; // F16 ticket 20a
    if (base == TransparencyValidation::ClipBlendOrbit) return TransparencyValidation::ClipBlendOrbit; // F16 ticket 20b
    if (base == TransparencyValidation::ClipGlassOrbit) return TransparencyValidation::ClipGlassOrbit; // F16 ticket 26b
    if (const std::string_view fog = fogStable(base); !fog.empty()) return fog; // F16 ticket 17 (brief 17b)
    if (const std::string_view route = routeStable(base); !route.empty()) return route; // F16 ticket 24
    if (const std::string_view lit = litStable(base); !lit.empty()) return lit; // F16 ticket 14a
    if (const std::string_view shadow = litShadowStable(base); !shadow.empty()) return shadow; // F16 ticket 15a
    if (const std::string_view room = giRoomStable(base); !room.empty()) return room; // F16 ticket 16
    if (const std::string_view raster = rasterStable(base); !raster.empty()) return raster; // F16 ticket 25b
    if (const std::string_view volume = rasterVolumeStable(base); !volume.empty()) return volume; // F16 ticket 27
    if (const std::string_view exitRig = rasterExitStable(base); !exitRig.empty()) return exitRig; // F16 ticket 27b
    if (const std::string_view liquidRig = rasterLiquidStable(base); !liquidRig.empty()) return liquidRig; // F16 ticket 28
    if (const std::string_view dispersionRig = rasterDispersionStable(base); !dispersionRig.empty()) return dispersionRig; // F16 ticket 29
    if (base == TransparencyValidation::PartialRenderRig) return TransparencyValidation::PartialRenderRig; // F16 ticket 12
    if (const std::string_view cost = costStable(base); !cost.empty()) return cost; // F16 ticket 45
    if (base == TransparencyValidation::ActivationToggle) return TransparencyValidation::ActivationToggle; // F16 ticket 22
    if (base == TransparencyValidation::TinyQuad) return TransparencyValidation::TinyQuad;
    if (const std::string_view cull = cullStable(base); !cull.empty()) return cull; // F16 ticket 19
    for (std::string_view name : kAll)
        if (name == base) return name;
    return kAll[0];
}

u32 planeCountOf(std::string_view base) {
    if (base == "oit-planes-1") return 1;
    if (base == "oit-planes-2") return 2;
    if (base == "oit-planes-3") return 3;
    if (base == "oit-planes-4" || base == "oit-occluded") return 4;
    if (base == "oit-planes-6") return 6;
    if (base == "oit-planes-8") return 8;
    return 0;
}

// One library material, authored as a description (F16 ticket 06, directive R5): unlit rigs are lowered onto the emission path by
// GpuScene::setMaterialDescription (lowerUnlit, as the glTF loader does for KHR_materials_unlit); the lit variant keeps the base
// colour.  `blend` is the description's alphaMode, which sets MATERIAL_FLAG_BLEND on the record.  The scene is given a placeholder
// record first (addMaterial stores a record as given) and the description route fills it: the base fields, the double-sided /
// unlit / blend bits and the slot defaults (INVALID_TEXTURE_INDEX: nothing registered setBaseTextureDefaults on a rig scene).
u32 addLibraryMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool lit, bool blend) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.doubleSided = true;
    d.base.unlit = !lit;
    d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 19: the lit material of cull-lit's L1..L3: base CullLitBase, roughness CullLitRoughness, metallic 0, alpha 1, BLEND or OPAQUE,
// the double-sided flag given, the normal texture `normalTexture` (INVALID_TEXTURE_INDEX: none).
u32 addCullLitMaterial(GpuScene& scene, const std::string& name, bool doubleSided, bool blend, u32 normalTexture) {
    MaterialDescription d;
    const float base           = TransparencyValidation::CullLitBase;
    d.base.baseColor           = {base, base, base, 1.0f};
    d.base.metallic            = 0.0f;
    d.base.roughness           = TransparencyValidation::CullLitRoughness;
    d.base.doubleSided         = doubleSided;
    d.base.unlit               = false;
    d.base.alphaMode           = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    d.base.normalTexture.index = normalTexture;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 24: the description of a route material: base colour RouteBase* with `alpha`, metallic 0, roughness 0, lit, Blend or Opaque,
// and (transmission) factor 1 with a volume of mesh-local `thickness` when it is positive.
MaterialDescription routeDescription(bool doubleSided, bool blend, float alpha, bool transmission, float thickness) {
    MaterialDescription d;
    d.base.baseColor = {TransparencyValidation::RouteBaseR, TransparencyValidation::RouteBaseG, TransparencyValidation::RouteBaseB, alpha};
    d.base.metallic  = 0.0f;
    d.base.roughness = 0.0f;
    d.base.doubleSided = doubleSided;
    d.base.unlit       = false;
    d.base.alphaMode   = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    if (transmission) d.transmission = TransmissionBlock{1.0f};
    if (transmission && thickness > 0.0f) d.volume = VolumeBlock{thickness};
    return d;
}

// R7 residual review: route-toggle/hold=sheen's sheen block and hold=tt's per-slot transforms (base colour scaled, emissive rotated).
void routeHoldSheen(MaterialDescription& d) {
    d.sheen.emplace();
    d.sheen->color     = {TransparencyValidation::RouteSheenColour, TransparencyValidation::RouteSheenColour, TransparencyValidation::RouteSheenColour};
    d.sheen->roughness = TransparencyValidation::RouteSheenRoughness;
}
void routeHoldTextureTransforms(MaterialDescription& d, u32 texture) {
    d.base.baseColorTexture.index     = texture;
    d.base.baseColorTexture.transform = UvTransform{{0.0f, 0.0f}, 0.0f, {TransparencyValidation::RouteTtScale, TransparencyValidation::RouteTtScale}};
    d.base.emissiveTexture.index      = texture;
    d.base.emissiveTexture.transform  = UvTransform{{0.0f, 0.0f}, TransparencyValidation::RouteTtRotation, {1.0f, 1.0f}};
}

// The placeholder record first (addMaterial stores a record as given), then the description route, which rebuilds the VALID support
// report from the description (GpuScene::setMaterialDescription).
u32 addRouteMaterial(GpuScene& scene, const std::string& name, bool doubleSided, bool blend, float alpha, bool transmission, float thickness) {
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, routeDescription(doubleSided, blend, alpha, transmission, thickness));
    return index;
}

// F16 ticket 14a: a lit, single-sided library material through the description route (the placeholder record first, as addRouteMaterial).
u32 addLitMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, float metallic, float roughness, bool blend) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = metallic;
    d.base.roughness = roughness;
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 45: the cost glass: base (1, 1, 1, 1), metallic 0, roughness CostGlassRoughness, double-sided, lit, opaque, transmission
// factor 1, an ior of CostGlassIor in the specular block, and (volume) a volume block of thickness CostGlassThickness (attenuation
// distance infinite).
u32 addCostGlass(GpuScene& scene, bool volume) {
    MaterialDescription d;
    d.base.baseColor = {1.0f, 1.0f, 1.0f, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = TransparencyValidation::CostGlassRoughness;
    d.base.doubleSided = true;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    d.transmission = TransmissionBlock{1.0f};
    d.specular.emplace();
    d.specular->ior = TransparencyValidation::CostGlassIor;
    if (volume) d.volume = VolumeBlock{TransparencyValidation::CostGlassThickness};
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, "cost-glass", MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 14b: specular-grid-sun's sphere of (row, column) (material_validation.cpp:969-975): copper, roughness 0.35, metallic per row,
// KHR_materials_ior per column (0 = the permanent Fresnel-1 mode), KHR_materials_specular factor and colour per row; single-sided.
u32 addLitFeatureMaterial(GpuScene& scene, const std::string& name, float alpha, u32 row, u32 column, bool blend) {
    MaterialDescription d;
    d.base.baseColor = {0.8f, 0.35f, 0.15f, alpha};
    d.base.metallic = kFeatureMetallic[row];
    d.base.roughness = 0.35f;
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    d.specular.emplace();
    d.specular->ior = kFeatureIor[column];
    d.specular->specularFactor = kFeatureFactor[row];
    d.specular->specularColor = kFeatureColour[row];
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 14b: the lit-textured sphere: base colour factor (1, 1, 1, alpha) times `baseTexture`, the constant normal `normalTexture`,
// lit-grid's metallic per row and roughness per column; a `transform` puts that KHR_texture_transform on the base colour slot
// only (the normal slot stays plain: a per-slot transform, analyzeTextureTransforms == PerSlot, applied on the GPU).
u32 addLitTexturedMaterial(GpuScene& scene, const std::string& name, float alpha, u32 row, u32 column, bool blend, u32 baseTexture,
                           u32 normalTexture, const std::optional<UvTransform>& transform) {
    MaterialDescription d;
    d.base.baseColor = {1.0f, 1.0f, 1.0f, alpha};
    d.base.metallic = kLitMetallic[row];
    d.base.roughness = kLitRoughness[column];
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    d.base.baseColorTexture.index = baseTexture;
    d.base.normalTexture.index = normalTexture;
    if (transform) d.base.baseColorTexture.transform = *transform;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 25b: an emissive checker cell material: base (0, 0, 0, 1), metallic 0, roughness 1, emissive = radiance (the F15 backdrop
// pattern, transmission_validation.cpp:427-430), opaque, single-sided, lit.
u32 addRasterChecker(GpuScene& scene, const std::string& name, float radiance) {
    MaterialDescription d;
    d.base.baseColor = {0.0f, 0.0f, 0.0f, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.emissive = {radiance, radiance, radiance};
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 25b: a thin glass pane: metallic 0, double-sided, transmission block and an ior in the specular block, no volume block
// (thickness 0), alphaMode Blend for the blended rig.  `untinted` makes the base colour white.  F16 ticket 27: a `thickness` above 0 adds a
// volume block of that thickness factor (ras-budget-pane/thickness=0.05); every other caller keeps the default 0 and no volume block.
u32 addRasterGlass(GpuScene& scene, const RasterPane& pane, bool untinted, float thickness = 0.0f) {
    MaterialDescription d;
    d.base.baseColor = untinted ? std::array<float, 4>{1.0f, 1.0f, 1.0f, pane.alpha} : std::array<float, 4>{pane.r, pane.g, pane.b, pane.alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = pane.roughness;
    d.base.doubleSided = true;
    d.base.unlit = false;
    d.base.alphaMode = pane.blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    d.transmission = TransmissionBlock{pane.transmission};
    d.specular.emplace();
    d.specular->ior = pane.ior;
    if (thickness > 0.0f) d.volume = VolumeBlock{thickness}; // F16 ticket 27
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, pane.name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 27b: the description of addVolumeGlass, also ras-volume-toggle's slab-0 entity material (one source of the description).
MaterialDescription volumeDescription(float ior, float roughness, bool doubleSided, const std::array<float, 3>& attenuationColour,
                                      float attenuationDistance, float thicknessFactor) {
    MaterialDescription d;
    d.base.baseColor = {1.0f, 1.0f, 1.0f, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = roughness;
    d.base.doubleSided = doubleSided;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    d.transmission = TransmissionBlock{1.0f};
    d.specular.emplace();
    d.specular->ior = ior;
    d.volume = VolumeBlock{thicknessFactor, attenuationColour, attenuationDistance};
    return d;
}

// F16 ticket 27: a volume glass slab: base (1, 1, 1, 1), metallic 0, `roughness`, `doubleSided`, lit, alphaMode Opaque, transmission factor
// 1, `ior` in the specular block and a volume block of thickness factor VolumeThicknessFactor (mesh-local units) with the given attenuation
// colour and distance in world units (+inf: no attenuation).
u32 addVolumeGlass(GpuScene& scene, const std::string& name, float ior, float roughness, bool doubleSided,
                   const std::array<float, 3>& attenuationColour, float attenuationDistance,
                   float thicknessFactor = TransparencyValidation::VolumeThicknessFactor) { // F16 ticket 27b: thicknessFactor
    const MaterialDescription d = volumeDescription(ior, roughness, doubleSided, attenuationColour, attenuationDistance, thicknessFactor); // F16 ticket 27b
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 28: the volume block of a liquid: thickness hint `hint` (mesh-local), the ticket's attenuation and the scene depth as the
// thickness source.
VolumeBlock liquidVolume(float hint) {
    VolumeBlock v;
    v.thickness           = hint;
    v.attenuationColor    = {TransparencyValidation::LiquidAttenuationR, TransparencyValidation::LiquidAttenuationG,
                             TransparencyValidation::LiquidAttenuationB};
    v.attenuationDistance = TransparencyValidation::LiquidAttenuationDistance;
    v.thicknessSource     = ThicknessSource::SceneDepth;
    return v;
}

// F16 ticket 28: the water: base (1, 1, 1, 1), metallic 0, roughness 0, lit, alphaMode Opaque, transmission factor 1, ior LiquidIor in the
// specular block and a liquid volume block (thickness hint `hint`, scene-depth source).  `doubleSided` is true only for /hint=0's closed box
// (RB13 of brief 28a1: every lit body discards the back faces of a single-sided material, so the m7 discriminator needs the flag).
u32 addLiquidWater(GpuScene& scene, const std::string& name, float hint, bool doubleSided) {
    MaterialDescription d;
    d.base.baseColor  = {1.0f, 1.0f, 1.0f, 1.0f};
    d.base.metallic   = 0.0f;
    d.base.roughness  = 0.0f;
    d.base.doubleSided = doubleSided;
    d.base.unlit      = false;
    d.base.alphaMode  = MaterialAlphaMode::Opaque;
    d.transmission    = TransmissionBlock{1.0f};
    SpecularBlock specular;
    specular.ior = TransparencyValidation::LiquidIor;
    d.specular   = specular;
    d.volume     = liquidVolume(hint);
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 28: the bed's LiquidBedTextureSide^2 RGBA8 texels, row j outer: texel (i, j) at x = LiquidBedSide (i + 0.5) / side - LiquidBedSide / 2,
// z = LiquidBedSide (j + 0.5) / side + (LiquidBedZ - LiquidBedSide / 2) (u = (x + 6) / 12, v = (z + 8) / 12 of the bed's plane), holding
// f = mean + amplitude sin(2 pi x / period) sin(2 pi z / period) on R = G = B, sRGB-encoded (f >= 0.3 > 0.0031308), alpha 255.  Computed in double.
std::vector<u8> liquidBedTexels() {
    const u32    side      = TransparencyValidation::LiquidBedTextureSide;
    const double span      = static_cast<double>(TransparencyValidation::LiquidBedSide);
    const double half      = 0.5 * span;
    const double originZ   = static_cast<double>(TransparencyValidation::LiquidBedZ) - half;
    const double mean      = static_cast<double>(TransparencyValidation::LiquidBedMean);
    const double amplitude = static_cast<double>(TransparencyValidation::LiquidBedAmplitude);
    const double period    = static_cast<double>(TransparencyValidation::LiquidBedPeriod);
    const double twoPi     = 2.0 * glm::pi<double>();
    std::vector<u8> rgba;
    rgba.reserve(static_cast<size_t>(side) * side * 4u);
    for (u32 j = 0; j < side; ++j) {
        const double z = span * (static_cast<double>(j) + 0.5) / static_cast<double>(side) + originZ;
        for (u32 i = 0; i < side; ++i) {
            const double x = span * (static_cast<double>(i) + 0.5) / static_cast<double>(side) - half;
            const double f = mean + amplitude * std::sin(twoPi * x / period) * std::sin(twoPi * z / period);
            const double s = 1.055 * std::pow(f, 1.0 / 2.4) - 0.055;
            const u8     v = static_cast<u8>(std::lround(255.0 * s));
            rgba.insert(rgba.end(), {v, v, v, u8{255}});
        }
    }
    return rgba;
}

// F16 ticket 28: the bed: KHR_materials_unlit (lowered by GpuScene onto the emission path) with the generated base colour texture
// (8-bit sRGB, the material sampler's repeat: every visible lookup is interior), base (1, 1, 1, 1), metallic 0, roughness 1.
u32 addLiquidBed(GpuScene& scene, TextureManager& textures) {
    const std::vector<u8> texels  = liquidBedTexels();
    const u32             texture = textures.loadTextureFromMemory(texels.data(), TransparencyValidation::LiquidBedTextureSide,
                                                                   TransparencyValidation::LiquidBedTextureSide, 4, true);
    MaterialDescription d;
    d.base.baseColor   = {1.0f, 1.0f, 1.0f, 1.0f};
    d.base.metallic    = 0.0f;
    d.base.roughness   = 1.0f;
    d.base.doubleSided = false;
    d.base.unlit       = true;
    d.base.alphaMode   = MaterialAlphaMode::Opaque;
    d.base.baseColorTexture.index = texture;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, "ras-liquid-bed", MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 29: a dispersive slab of ras-dispersion: volumeDescription's glass (ior DispersionIor, roughness 0, single-sided, no attenuation,
// thickness factor DispersionThicknessFactor) whose volume block carries KHR_materials_dispersion's `dispersion`.
u32 addDispersionGlass(GpuScene& scene, const std::string& name, float dispersion) {
    MaterialDescription d = volumeDescription(TransparencyValidation::DispersionIor, 0.0f, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY,
                                              TransparencyValidation::DispersionThicknessFactor);
    VolumeBlock volume = d.volume.value_or(VolumeBlock{});
    volume.dispersion  = dispersion;
    d.volume           = volume;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 20a: an unlit blended pane of pane-room through the description route (KHR_materials_unlit lowered onto the emission
// path, as addLibraryMaterial) with its own double-sided flag (pane A single-sided, pane B double-sided).
u32 addPaneMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool doubleSided) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.doubleSided = doubleSided;
    d.base.unlit = true;
    d.base.alphaMode = MaterialAlphaMode::Blend;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 20b: a lit blended pane of clip-blend-orbit through the description route (as addLitMaterial): base colour factor
// (colour, alpha), metallic 0, roughness TransparencyValidation::ClipPaneRoughness, the given double-sided flag, `baseTexture` on the
// base colour slot (INVALID_TEXTURE_INDEX: none).
u32 addClipPaneMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool doubleSided, u32 baseTexture) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = TransparencyValidation::ClipPaneRoughness;
    d.base.doubleSided = doubleSided;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Blend;
    d.base.baseColorTexture.index = baseTexture;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 26b: pane G of clip-glass-orbit through the description route (as addRasterGlass): base colour (1, 1, 1, 1) times
// `baseTexture`, metallic 0, roughness TransparencyValidation::ClipGlassRoughness, double-sided, lit, alphaMode opaque, transmission 1 and
// ior TransparencyValidation::ClipGlassIor in the specular block, no volume block (thickness 0).
u32 addClipGlassMaterial(GpuScene& scene, u32 baseTexture) {
    MaterialDescription d;
    d.base.baseColor = {1.0f, 1.0f, 1.0f, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = TransparencyValidation::ClipGlassRoughness;
    d.base.doubleSided = true;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    d.base.baseColorTexture.index = baseTexture;
    d.transmission = TransmissionBlock{1.0f};
    d.specular.emplace();
    d.specular->ior = TransparencyValidation::ClipGlassIor;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, "clip-glass-orbit-pane-g", MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

MeshData unitQuad() {
    MeshData m;
    m.positions = {{-0.5f, -0.5f, 0.0f}, {0.5f, -0.5f, 0.0f}, {0.5f, 0.5f, 0.0f}, {-0.5f, 0.5f, 0.0f}};
    m.normals.assign(4, glm::vec3(0.0f, 0.0f, 1.0f));
    m.tangents.assign(4, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f)); // bitangent = cross(N, T) towards decreasing V: V = 0 at the top
    m.uvs = {{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}};
    m.indices = {0, 1, 2, 0, 2, 3}; // counter-clockwise about +Z
    return m;
}
} // namespace

TransparencyValidation::ScopedTestEnvironment::ScopedTestEnvironment(float radiance) {
    g_testEnvironment = true;
    g_testEnvironmentRadiance = radiance;
}
TransparencyValidation::ScopedTestEnvironment::~ScopedTestEnvironment() {
    g_testEnvironment = false;
    g_testEnvironmentRadiance = 0.0f;
}

bool TransparencyValidation::takeToggleEvent() { return std::exchange(toggleEvent_, false); }

TransparencyValidation::TransparencyValidation(std::string scenario, OitOrder order, u32 toggleEvery, u32 runUpdates)
    : scenario_(std::move(scenario)), order_(order), toggleEvery_(toggleEvery), paneSchedule_(toggleEvery) {
    if (!validScenario(scenario_)) throw std::invalid_argument("Unknown transparency validation scenario: " + scenario_);
    name_ = "Transparency validation: " + scenario_;
    if (toggleEvery_ > 0 && spec(scenario_).toggleTarget.empty())
        throw std::invalid_argument("transparency toggling (--material-toggle-every) needs a rig with a toggle target: " + scenario_);
    // F16 R7 residual review: the late schedule (the add at update N, at least one held update, the apply, the un-routing update) must fit
    // in the run, and an add still held when the run ends must still print ROUTE-LATE FAIL: the bound is clamped to the run.
    if (toggleEvery_ > 0 && runUpdates > 0 && ((spec(scenario_).routeLate && !spec(scenario_).routeLateDeclared) || !spec(scenario_).routeHold.empty())) {
        if (runUpdates < toggleEvery_ + 3u)
            throw std::invalid_argument("route-toggle/late=1 or /hold: the schedule (add at update " + std::to_string(toggleEvery_) +
                                        ", held, applied, un-routed) does not fit in " + std::to_string(runUpdates) + " updates");
        lateBound_ = std::min(LateApplyBound, runUpdates - toggleEvery_ - 1u);
    }
}

bool TransparencyValidation::validScenario(std::string_view scenario) { return parse(scenario).ok; }
std::span<const std::string_view> TransparencyValidation::scenarios() { return kAll; }
std::span<const std::string_view> TransparencyValidation::litScenarios() { return kLit; }
std::span<const std::string_view> TransparencyValidation::litVariantScenarios() { return kLitVariants; }
std::span<const std::string_view> TransparencyValidation::cullScenarios() { return kCull; } // F16 ticket 19
std::span<const std::string_view> TransparencyValidation::litShadowScenarios() { return kLitShadow; }
std::span<const std::string_view> TransparencyValidation::giRoomScenarios() { return kGiRoom; } // F16 ticket 16
std::span<const std::string_view> TransparencyValidation::costScenarios() { return kCost; } // F16 ticket 45
std::span<const std::string_view> TransparencyValidation::rasterScenarios() { return kRaster; } // F16 ticket 25b
std::span<const std::string_view> TransparencyValidation::fogScenarios() { return kFogPane; } // F16 ticket 17 (brief 17b)

std::vector<u8> TransparencyValidation::litChecker(bool inverted) {
    std::vector<u8> rgba(static_cast<size_t>(LitCheckerSide) * LitCheckerSide * 4u);
    for (u32 y = 0; y < LitCheckerSide; ++y)
        for (u32 x = 0; x < LitCheckerSide; ++x) {
            const bool dark = ((x / LitCheckerCell + y / LitCheckerCell) % 2u == 0u) != inverted;
            const u8   v    = dark ? LitCheckerDark : LitCheckerBright;
            const size_t at = (static_cast<size_t>(y) * LitCheckerSide + x) * 4u;
            rgba[at] = v;
            rgba[at + 1] = v;
            rgba[at + 2] = v;
            rgba[at + 3] = 255;
        }
    return rgba;
}

std::vector<u8> TransparencyValidation::litXfTwinChecker() { // D10
    // T'(z) = T(M z), M = [[0, -2], [2, 0]]: texel (x, y) of T' covers u' in [-(2y + 2), -2y) and v' in [2x, 2x + 2) texels of T (repeat), a 2 x 2 block that lies
    // inside one cell of 32 texels, so its value is the cell's.
    std::vector<u8> rgba(static_cast<size_t>(LitCheckerSide) * LitCheckerSide * 4u);
    for (u32 y = 0; y < LitCheckerSide; ++y)
        for (u32 x = 0; x < LitCheckerSide; ++x) {
            const u32    tx   = (LitCheckerSide - ((2u * y + 2u) % LitCheckerSide)) % LitCheckerSide;
            const u32    ty   = (2u * x) % LitCheckerSide;
            const bool   dark = ((tx / LitCheckerCell + ty / LitCheckerCell) % 2u) == 0u;
            const u8     v    = dark ? LitCheckerDark : LitCheckerBright;
            const size_t at   = (static_cast<size_t>(y) * LitCheckerSide + x) * 4u;
            rgba[at] = v;
            rgba[at + 1] = v;
            rgba[at + 2] = v;
            rgba[at + 3] = 255;
        }
    return rgba;
}

std::span<const std::string_view> TransparencyValidation::rasterVolumeScenarios() { return kRasterVolume; } // F16 ticket 27
std::span<const std::string_view> TransparencyValidation::rasterExitScenarios() { return kRasterExit; } // F16 ticket 27b
std::span<const std::string_view> TransparencyValidation::rasterLiquidScenarios() { return kRasterLiquid; } // F16 ticket 28
std::span<const std::string_view> TransparencyValidation::rasterDispersionScenarios() { return kRasterDispersion; } // F16 ticket 29

std::vector<u8> TransparencyValidation::clipChecker() { // F16 ticket 20b
    std::vector<u8> rgba(static_cast<size_t>(ClipCheckerWidth) * ClipCheckerHeight * 4u);
    for (u32 y = 0; y < ClipCheckerHeight; ++y)
        for (u32 x = 0; x < ClipCheckerWidth; ++x) {
            const u8     v  = ((x / ClipCheckerCell + y / ClipCheckerCell) % 2u == 0u) ? ClipCheckerDark : ClipCheckerBright;
            const size_t at = (static_cast<size_t>(y) * ClipCheckerWidth + x) * 4u;
            rgba[at]     = v;
            rgba[at + 1] = v;
            rgba[at + 2] = v;
            rgba[at + 3] = 255;
        }
    return rgba;
}

void TransparencyValidation::clipOrbitCamera(double t, glm::vec3& position, glm::vec3& target) { // F16 ticket 20b
    const double phi = ClipOrbitAmplitudeDegrees * glm::pi<double>() / 180.0 * std::sin(2.0 * glm::pi<double>() * t / ClipOrbitPeriod);
    position = {static_cast<float>(static_cast<double>(ClipOrbitRadius) * std::sin(phi)), ClipOrbitHeight,
                static_cast<float>(static_cast<double>(ClipOrbitCentreZ) + static_cast<double>(ClipOrbitRadius) * std::cos(phi))};
    target   = {0.0f, ClipOrbitCentreY, ClipOrbitCentreZ};
}

TransparencyScenarioSpec TransparencyValidation::spec(std::string_view scenario) {
    const Parsed p = parse(scenario);
    if (!p.ok) throw std::invalid_argument("Unknown transparency validation scenario: " + std::string(scenario));
    TransparencyScenarioSpec s;
    s.name = std::string(scenario);
    s.base = stableBase(p.base);
    s.dup = p.dup;
    s.bg = p.bg;
    s.light = p.light;
    s.pyramidChecker = p.base == PyramidRig;
    s.paneRoom = p.base == PaneRoom; // F16 ticket 20a
    s.clipOrbit = p.base == ClipBlendOrbit; // F16 ticket 20b
    if (s.clipOrbit) s.paneRoom = true; // F16 ticket 20b: pane-room's room and lights
    s.clipGlass = p.base == ClipGlassOrbit; // F16 ticket 26b
    if (s.clipGlass) { // F16 ticket 26b: clip-blend-orbit's room, lights and orbit camera
        s.clipOrbit = true;
        s.paneRoom  = true;
    }
    if (const std::string_view fog = fogStable(p.base); !fog.empty()) { // F16 ticket 17 (brief 17b)
        s.fog = fog;
        s.fogOpaque = p.fogOpaque;
    }
    s.quadOrder = p.quadOrder;
    s.planes = planeCountOf(p.base);
    s.occluder = p.base == "oit-occluded";
    if (p.base == "oit-quads") s.quads = QuadCount;
    if (p.latticeQuads != 0) { // F16 ticket 11
        s.quads = p.latticeQuads;
        s.latticeQuads = true;
    }
    if (p.base == "oit-absorbers") {
        s.quads = QuadCount / 2;
        s.absorbers = true;
    }
    s.planeHalfExtent = p.light ? LitPlaneHalfExtent : PlaneHalfExtent;
    s.environment = scenario == kTestEnvironmentRig ? g_testEnvironmentRadiance : 0.0f;
    if (const std::string_view route = routeStable(p.base); !route.empty()) { // F16 ticket 24
        s.route       = route;
        s.mirror      = p.mirror;
        s.routeRouted = p.routeRouted; // F16 R7
        s.routeBlend  = p.routeBlend;
        s.routeThin   = p.routeThin;
        s.routeStrip  = p.routeStrip; // F16 R7 (second review)
        s.routeSolo   = p.routeSolo;  // F16 R7 (third review)
        s.routeLate         = p.routeLate; // F16 R7 (second closing review)
        s.routeLateDeclared = p.routeLateDeclared;
        s.routeHold = p.routeHold; // F16 R7 residual review
        s.environment = RouteEnvironment;
        if (route == RouteToggle) s.toggleTarget = RouteToggleTarget;
    }
    if (!litStable(p.base).empty()) { // F16 ticket 14a
        const bool grid = p.base.rfind("lit-grid-", 0) == 0;
        s.lit      = grid ? TransparencyScenarioSpec::Lit::Grid : TransparencyScenarioSpec::Lit::Limit;
        s.litBlend = p.base != "lit-grid-opaque";
        s.litAlpha = p.base == "lit-grid-half" ? 0.5f : 1.0f;
        if (p.base == "lit-limit-12") s.litLights = 12;
        if (p.base == "lit-limit-8ref") s.litLights = 8;
        if (p.base == "lit-limit-7ref") s.litLights = 7;
    }
    if (!litShadowStable(p.base).empty()) { // F16 ticket 15a
        s.lit      = TransparencyScenarioSpec::Lit::Shadow;
        s.litBlend = p.base != "lit-shadow-opaque";
        s.litAlpha = p.base == "lit-shadow-half" ? 0.5f : 1.0f;
    }
    if (!giRoomStable(p.base).empty()) { // F16 ticket 16
        s.lit      = TransparencyScenarioSpec::Lit::GiRoom;
        s.litBlend = p.base != "gi-room-opaque";
        s.litAlpha = p.base == "gi-room-half" ? 0.5f : 1.0f;
    }
    if (!rasterStable(p.base).empty()) { // F16 ticket 25b
        s.raster      = stableBase(p.base);
        s.mirror      = p.mirror;
        s.bg          = p.bg;
        s.untinted    = p.untinted;
        s.grazing     = p.grazing; // F16 ticket 27 (grazing)
        s.rasterBack  = p.back; // F16 ticket 26 (brief 26a1)
        s.budgetThickness = p.budgetThickness ? RasterBudgetThickness : 0.0f; // F16 ticket 27
        s.budgetLiquid = p.budgetLiquid; // F16 ticket 28
        s.budgetDispersion = p.budgetDispersion ? BudgetDispersion : 0.0f; // F16 ticket 29
        s.environment = RasterEnvironment;
    }
    if (!rasterVolumeStable(p.base).empty()) { // F16 ticket 27
        s.rasterVolume      = stableBase(p.base);
        s.mirror            = p.mirror;
        s.volumeDoubleSided = p.volumeDoubleSided;
        s.absorptionClear   = p.absorptionClear;
        s.environment       = s.rasterVolume == RasterVolumeSlab ? RasterEnvironment : 0.0f;
    }
    if (const std::string_view exitRig = rasterExitStable(p.base); !exitRig.empty()) { // F16 ticket 27b
        s.rasterExit    = exitRig;
        s.mirror        = p.mirror;
        s.toggleState   = p.toggleState;
        s.rasterEmitter = p.emitter;
        s.rasterEmitterSoft = p.emitterSoft;
        s.environment   = RasterEnvironment;
        if (exitRig == RasterVolumeToggle && p.toggleState.empty()) s.toggleTarget = RasterVolumeToggleTarget;
    }
    if (const std::string_view liquidRig = rasterLiquidStable(p.base); !liquidRig.empty()) { // F16 ticket 28
        s.rasterLiquid    = stableBase(p.base);
        s.mirror          = p.mirror;
        s.liquidHintZero  = p.liquidHintZero;
        s.liquidDispersion = p.liquidDispersion ? LiquidDispersion : 0.0f; // F16 ticket 29
        s.environment     = RasterEnvironment;
    }
    if (!rasterDispersionStable(p.base).empty()) { // F16 ticket 29: 27a1's volume branch of setup and its camera line take the rig
        s.rasterVolume = RasterDispersion;
        s.mirror       = p.mirror;
        s.dispersion0  = p.dispersionZero ? 0.0f : Dispersion0;
        s.dispersion1  = p.dispersionZero ? 0.0f : Dispersion1;
        s.environment  = RasterEnvironment;
    }
    if (p.base == PartialRenderRig) { // F16 ticket 12
        s.partialRender = true;
        s.partialBursts = p.bg || p.partial == PartialVariant::NoBursts ? 0u : p.partial == PartialVariant::Over ? BurstCount + 1u : BurstCount;
        s.partialFar    = !p.bg && p.partial != PartialVariant::NoFar;
        s.partialNear   = !p.bg;
        s.partialParticles = p.partialParticles; // F16 ticket 33b
    }
    if (!costStable(p.base).empty()) { // F16 ticket 45
        s.cost        = stableBase(p.base);
        s.costVolume  = p.costVolume;
        s.costBigPool = p.costBigPool;
        s.environment = p.costEnv0 ? 0.0f : CostEnvironment;
    }
    if (!p.activation.empty()) { // F16 ticket 22
        s.activation = p.activation;
        s.declared   = p.declared;
        s.activationGrow = p.activationGrow; // F16 closure (OIT5, second review 1(e))
        s.state      = p.state;
        s.bg         = p.bg;
        if (p.activation == ActivationToggle && p.state.empty()) s.toggleTarget = ActivationToggleTarget;
    }
    if (p.base.rfind("lit-features-", 0) == 0 || p.base.rfind("lit-textured-", 0) == 0) { // F16 ticket 14b: grid rigs with other materials
        s.lit          = TransparencyScenarioSpec::Lit::Grid;
        s.litBlend     = p.base == "lit-features-alpha1" || p.base == "lit-textured-alpha1";
        s.litMaterials = p.base.rfind("lit-features-", 0) == 0 ? TransparencyScenarioSpec::LitMaterials::Features
                                                                : TransparencyScenarioSpec::LitMaterials::Textured;
        s.litTtTwin    = p.ttTwin;
        s.litTtPlain   = p.ttPlain;
        s.litXfCandidate = p.xfCandidate;
        s.litXfTwin    = p.xfTwin;
    }
    if (const std::string_view cull = cullStable(p.base); !cull.empty()) { // F16 ticket 19
        s.cull          = cull == CullClasses         ? TransparencyScenarioSpec::Cull::Classes
                          : cull == CullMixedOverflow ? TransparencyScenarioSpec::Cull::Mixed
                                                      : TransparencyScenarioSpec::Cull::Lit;
        s.cullLitBlend  = cull == CullLitAlpha1;
        s.cullQ5Single  = p.cullQ5Single;
        s.cullToggle    = p.cullToggle;
        s.cullNormalTex = p.cullNormalTex;
    }
    if (p.light) {
        MaterialPointLight light;
        light.position = lightPosition();
        light.intensity = LightIntensity;
        light.range = LightRange;
        s.pointLights.push_back(light);
    }
    return s;
}

float TransparencyValidation::environmentRadiance(std::string_view scenario) { return validScenario(scenario) ? spec(scenario).environment : 0.0f; }
std::string_view TransparencyValidation::toggleTarget(std::string_view scenario) { return validScenario(scenario) ? spec(scenario).toggleTarget : std::string_view{}; }

std::vector<TransparencyPlane> TransparencyValidation::planeTable() {
    std::vector<TransparencyPlane> table;
    table.reserve(kPlaneRows.size());
    for (const PlaneRow& row : kPlaneRows) table.push_back({{row.r, row.g, row.b}, row.alpha, row.yawDegrees, row.pitchDegrees});
    return table;
}

std::vector<TransparencyQuad> TransparencyValidation::generateQuads(u32 seed) {
    Stream g{seed};
    std::vector<TransparencyQuad> quads(QuadCount);
    for (TransparencyQuad& q : quads) {
        const i32 x0 = 16 * static_cast<i32>(g.r(64));
        const i32 w = 16 * static_cast<i32>(4 + g.r(28));
        const i32 y0 = 16 * static_cast<i32>(g.r(32));
        const i32 h = 16 * static_cast<i32>(4 + g.r(20));
        q.x0 = x0;
        q.y0 = y0;
        q.x1 = std::min<i32>(x0 + w, static_cast<i32>(ImageWidth));
        q.y1 = std::min<i32>(y0 + h, static_cast<i32>(ImageHeight));
        q.colour.x = static_cast<float>(1 + g.r(63)) / 16.0f;
        q.colour.y = static_cast<float>(1 + g.r(63)) / 16.0f;
        q.colour.z = static_cast<float>(1 + g.r(63)) / 16.0f;
        q.alpha = static_cast<float>(1 + g.r(15)) / 16.0f;
    }
    const std::vector<u32> permutation = fisherYates(QuadCount, g);
    for (u32 i = 0; i < QuadCount; ++i) quads[i].distance = 3.0f + 0.05f * static_cast<float>(permutation[i]);
    return quads;
}

std::vector<TransparencyQuad> TransparencyValidation::latticeQuads(u32 count) {
    Stream g{QuadSeed};
    const std::vector<TransparencyQuad> palette = generateQuads(QuadSeed);
    std::vector<TransparencyQuad> quads(count);
    for (u32 k = 0; k < count; ++k) {
        const u32 column = g.r(LatticeColumns);
        const u32 row = g.r(LatticeRows);
        TransparencyQuad& q = quads[k];
        q.x0 = static_cast<i32>(LatticeCell * column);
        q.y0 = static_cast<i32>(LatticeCell * row);
        q.x1 = q.x0 + static_cast<i32>(LatticeQuadSize);
        q.y1 = q.y0 + static_cast<i32>(LatticeQuadSize);
        q.colour = palette[k % QuadCount].colour;
        q.alpha = palette[k % QuadCount].alpha;
    }
    const std::vector<u32> permutation = fisherYates(count, g);
    for (u32 k = 0; k < count; ++k) quads[k].distance = 3.0f + 0.05f * static_cast<float>(permutation[k]);
    return quads;
}

TransparencyQuad TransparencyValidation::occluderQuad() {
    TransparencyQuad q;
    q.x0 = 320;
    q.y0 = 160;
    q.x1 = 960;
    q.y1 = 560;
    q.colour = {0.5f, 0.5f, 0.5f};
    q.alpha = 1.0f;
    q.distance = 4.5f;
    return q;
}

TransparencyQuad TransparencyValidation::partialFarQuad() {
    TransparencyQuad q;
    q.x1       = static_cast<i32>(ImageWidth);
    q.y1       = static_cast<i32>(ImageHeight);
    q.colour   = {2.0f, 0.5f, 0.25f};
    q.alpha    = 0.5f;
    q.distance = 4.0f;
    return q;
}

TransparencyQuad TransparencyValidation::partialBurstQuad() {
    TransparencyQuad q;
    q.x1       = static_cast<i32>(ImageWidth);
    q.y1       = static_cast<i32>(ImageHeight);
    q.colour   = {1.0f, 1.0f, 1.0f};
    q.alpha    = 0.0f;
    q.distance = 3.0f;
    return q;
}

TransparencyQuad TransparencyValidation::partialNearQuad() {
    TransparencyQuad q;
    q.x1       = static_cast<i32>(ImageWidth);
    q.y1       = static_cast<i32>(ImageHeight);
    q.colour   = {0.25f, 1.5f, 3.0f};
    q.alpha    = 0.25f;
    q.distance = 2.0f;
    return q;
}

MeshData TransparencyValidation::burstGrid() {
    MeshData m;
    const u32 columns = BurstColumns + 1u;
    m.positions.reserve(BurstVertices);
    m.uvs.reserve(BurstVertices);
    for (u32 j = 0; j <= BurstRows; ++j) {
        for (u32 i = 0; i <= BurstColumns; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(BurstColumns);
            const float v = static_cast<float>(j) / static_cast<float>(BurstRows);
            m.positions.emplace_back(u - 0.5f, v - 0.5f, 0.0f);
            m.uvs.emplace_back(u, 1.0f - v); // V = 0 at the top, as unitQuad
        }
    }
    m.normals.assign(BurstVertices, glm::vec3(0.0f, 0.0f, 1.0f));
    m.tangents.assign(BurstVertices, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f));
    m.indices.reserve(size_t{3} * BurstTriangles + 3u);
    for (u32 j = 0; j < BurstRows; ++j) {
        for (u32 i = 0; i < BurstColumns; ++i) {
            const u32 a = j * columns + i;
            const u32 b = a + 1u;
            const u32 c = a + columns + 1u;
            const u32 d = a + columns;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d}); // counter-clockwise about +Z
        }
    }
    m.indices.resize(size_t{3} * BurstTriangles); // the very last triangle removed
    return m;
}

std::vector<u32> TransparencyValidation::listing(const TransparencyScenarioSpec& s) {
    std::vector<u32> out;
    if (s.bg) return out;
    if (s.partialRender) { // F16 ticket 12: 0 = P_far, 1 + k = burst k, 1 + partialBursts = P_near, in creation order
        if (s.partialFar) out.push_back(0);
        for (u32 k = 0; k < s.partialBursts; ++k) out.push_back(1u + k);
        if (s.partialNear) out.push_back(1u + s.partialBursts);
        return out;
    }
    for (u32 i = 0; i < s.planes; ++i) out.push_back(i);
    if (s.dup && s.planes > 0) out.push_back(0);
    if (s.quads > 0) {
        const std::vector<TransparencyQuad> quads = generateQuads(QuadSeed);
        for (u32 i = 0; i < s.quads; ++i) out.push_back(i);
        if (s.quadOrder == TransparencyScenarioSpec::QuadOrder::Sorted)
            std::stable_sort(out.begin(), out.end(), [&](u32 a, u32 b) { return quads[a].distance > quads[b].distance; }); // back to front
        else if (s.quadOrder == TransparencyScenarioSpec::QuadOrder::Front)
            std::stable_sort(out.begin(), out.end(), [&](u32 a, u32 b) { return quads[a].distance < quads[b].distance; });
    }
    return out;
}

std::vector<u32> TransparencyValidation::creationOrder(u32 count, OitOrder order) {
    std::vector<u32> out(count);
    for (u32 i = 0; i < count; ++i) out[i] = i;
    if (order.kind == OitOrderKind::Reversed) std::reverse(out.begin(), out.end());
    if (order.kind == OitOrderKind::Shuffle) {
        Stream stream{order.seed};
        out = fisherYates(count, stream);
    }
    return out;
}

TransparencyValidation::WorldRect TransparencyValidation::quadWorldRect(const TransparencyQuad& q) {
    // m = 2 d tan(fov / 2) / 720 metres per pixel at the distance d; X = (x - 640) m, Y = 1 - (y - 360) m, Z = 5 - d.
    const double m = 2.0 * double(q.distance) * std::tan(double(FovDegrees) * 0.5 * 3.14159265358979323846 / 180.0) / double(ImageHeight);
    const double xa = (double(q.x0) - 640.0) * m, xb = (double(q.x1) - 640.0) * m;
    const double ya = double(CameraY) - (double(q.y0) - 360.0) * m, yb = double(CameraY) - (double(q.y1) - 360.0) * m;
    return {{float(0.5 * (xa + xb)), float(0.5 * (ya + yb)), CameraZ - q.distance}, {float(xb - xa), float(ya - yb)}};
}

TransparencyValidation::WorldRect TransparencyValidation::costQuadRect(i32 x0, i32 y0, i32 x1, i32 y1, float distance) { // F16 ticket 45
    // m = 2 d tan(fov / 2) / CostImageHeight metres per pixel at the distance d; X = (x - W / 2) m, Y = CameraY - (y - H / 2) m, Z = CameraZ - d.
    const double m  = 2.0 * double(distance) * std::tan(double(FovDegrees) * 0.5 * 3.14159265358979323846 / 180.0) / double(CostImageHeight);
    const double cx = 0.5 * double(CostImageWidth), cy = 0.5 * double(CostImageHeight);
    const double xa = (double(x0) - cx) * m, xb = (double(x1) - cx) * m;
    const double ya = double(CameraY) - (double(y0) - cy) * m, yb = double(CameraY) - (double(y1) - cy) * m;
    return {{float(0.5 * (xa + xb)), float(0.5 * (ya + yb)), CameraZ - distance}, {float(xb - xa), float(ya - yb)}};
}

std::vector<ParticleRigEmitter> TransparencyValidation::costEmitters(bool bigPool) { // F16 ticket 45
    std::vector<ParticleRigEmitter> emitters;
    emitters.reserve(static_cast<size_t>(CostEmitterColumns) * CostEmitterRows);
    for (u32 row = 0; row < CostEmitterRows; ++row)
        for (u32 column = 0; column < CostEmitterColumns; ++column) {
            ParticleRigEmitter e;
            e.position = {CostEmitterX0 + static_cast<float>(column) * CostEmitterSpacingX, CostEmitterY0 + static_cast<float>(row) * CostEmitterSpacingY,
                          0.0f};
            e.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            ParticleEmitterComponent& c = e.component;
            c.shape              = EMITTER_SHAPE_BOX;
            c.shapeExtent        = {CostEmitterHalfX, CostEmitterHalfY, CostEmitterHalfZ};
            c.velocity           = {0.0f, 0.0f, 0.0f};
            c.spreadAngle        = 0.0f;
            c.rate               = bigPool ? CostBigRate : CostParticleRate;
            c.lifetimeMin        = CostParticleLifetime;
            c.lifetimeMax        = CostParticleLifetime;
            c.gravityScale       = 0.0f;
            c.drag               = 0.0f;
            c.sizeStart          = CostParticleRadius;
            c.sizeEnd            = CostParticleRadius;
            c.restitution        = 0.0f;
            c.collisionThickness = 0.0f;
            c.colorStart         = {CostParticleAlbedo, CostParticleAlbedo, CostParticleAlbedo, CostParticleAlpha};
            c.colorEnd           = c.colorStart;
            c.emissiveStrength   = 0.0f;
            c.speedJitter        = 0.0f;
            c.sizeJitter         = 0.0f;
            c.softDistance       = 0.0f;
            c.seed               = CostEmitterSeed + row * CostEmitterColumns + column;
            c.flags              = EMITTER_FLAG_LIT;
            emitters.push_back(e);
        }
    return emitters;
}

glm::quat TransparencyValidation::planeRotation(const TransparencyPlane& p) {
    return glm::angleAxis(glm::radians(p.yawDegrees), glm::vec3(0, 1, 0)) * glm::angleAxis(glm::radians(p.pitchDegrees), glm::vec3(1, 0, 0));
}

glm::vec3 TransparencyValidation::backdropColour(u32 column, u32 row) {
    return (column + row) % 2 == 0 ? glm::vec3(0.75f, 0.25f, 0.125f) : glm::vec3(0.125f, 0.25f, 1.0f);
}

std::array<CullQuad, 8> TransparencyValidation::cullClassQuads() {
    // {centre, side, facesCamera, mirrored, doubleSided, colour}: Q1..Q6 at y = CullQuadY, z = 0; Q7 / Q8 the submission-order pair (Q7 in
    // front, created first, slot order the reverse of the depth order).
    return {{{{-3.75f, CullQuadY, 0.0f}, 1.0f, true, false, false, {0.9f, 0.2f, 0.1f}},
             {{-2.25f, CullQuadY, 0.0f}, 1.0f, false, false, false, {0.1f, 0.9f, 0.2f}},
             {{-0.75f, CullQuadY, 0.0f}, 1.0f, true, true, false, {0.1f, 0.3f, 0.9f}},
             {{0.75f, CullQuadY, 0.0f}, 1.0f, false, true, false, {0.9f, 0.8f, 0.1f}},
             {{2.25f, CullQuadY, 0.0f}, 1.0f, false, false, true, {0.8f, 0.1f, 0.8f}},
             {{3.75f, CullQuadY, 0.0f}, 1.0f, true, false, true, {0.1f, 0.8f, 0.8f}},
             {{-2.5f, 4.2f, 0.5f}, 1.0f, true, false, false, {0.9f, 0.9f, 0.1f}},
             {{-2.2f, 4.2f, -0.5f}, 1.0f, true, false, false, {0.1f, 0.1f, 0.9f}}}};
}

std::array<CullQuad, 6> TransparencyValidation::cullMixedQuads() {
    // M0..M5: 2 m quads centred on (0, CullQuadY) at z = 0, -0.1, ..., -0.5, all facing the camera, Q1..Q6's colours in that order; single-sided,
    // double-sided, single-sided mirrored, double-sided, single-sided, double-sided (three classes interleaved in depth).
    return {{{{0.0f, CullQuadY, 0.0f}, 2.0f, true, false, false, {0.9f, 0.2f, 0.1f}},
             {{0.0f, CullQuadY, -0.1f}, 2.0f, true, false, true, {0.1f, 0.9f, 0.2f}},
             {{0.0f, CullQuadY, -0.2f}, 2.0f, true, true, false, {0.1f, 0.3f, 0.9f}},
             {{0.0f, CullQuadY, -0.3f}, 2.0f, true, false, true, {0.9f, 0.8f, 0.1f}},
             {{0.0f, CullQuadY, -0.4f}, 2.0f, true, false, false, {0.8f, 0.1f, 0.8f}},
             {{0.0f, CullQuadY, -0.5f}, 2.0f, true, false, true, {0.1f, 0.8f, 0.8f}}}};
}

std::vector<u8> TransparencyValidation::cullNormalTexels() {
    std::vector<u8> rgba;
    rgba.reserve(static_cast<size_t>(CullNormalSide) * CullNormalSide * 4u);
    for (u32 i = 0; i < CullNormalSide * CullNormalSide; ++i) rgba.insert(rgba.end(), {CullNormalR, CullNormalG, CullNormalB, u8{255}});
    return rgba;
}

void TransparencyValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    if (!blended_.empty() || !backdrop_.empty() || !route_.empty() || !lit_.empty() || occluder_ != INVALID_ENTITY || light_ != INVALID_ENTITY ||
        !spheres_.empty() || pane_ != INVALID_ENTITY || quad_ != INVALID_ENTITY || sun_ != INVALID_ENTITY || !cullPrimitives_.empty() ||
        !cullScenery_.empty())
        throw std::logic_error("Transparency fixture already set up");
    // F16 R7 residual review: a bench re-entry (--switch-every) runs its schedule again from update 0.
    updates_ = 0;
    toggleEvent_ = false;
    observedFrame_ = lateAddFrame_ = 0;
    observedHeld_ = lateHeldObserved_ = 0;
    observedRouted_ = holdRoutedAtEdit_ = holdRouteChecks_ = 0;
    observedUnion_ = holdUnionAtEdit_ = 0; // F16.46 review round 3 (L1)
    holdRouteMoved_ = false;
    holdRebuildFrame_ = 0;
    holdChecksAfterRebuild_ = 0;
    lateAwaiting_ = lateFailed_ = false;
    textures.createDefaultTextures(); // idempotent; the materials reference none of them
    const TransparencyScenarioSpec s = spec(scenario_);
    const MeshData quad = unitQuad();
    mesh_ = scene.uploadMesh(quad.positions, quad.normals, quad.tangents, quad.uvs, quad.indices);

    auto instance = [&](glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.position = position;
        transform.rotation = rotation;
        transform.scale = scale;
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
        MeshInstanceComponent mi;
        mi.meshHandle = mesh_;
        mi.materialIndex = material;
        mi.setVisible(true);
        mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
        mi.setStatic(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        return e;
    };

    if (s.paneRoom) {
        // F16 ticket 20a: pane-room.  The 256 floor checks row by row from (-8, -8), the back wall (both in backdrop_), the two panes
        // unless /bg=1 (A then B, in blended_), then the sun and the point light (lit_; a light takes no SceneStore slot).
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
        const u32 dark   = addLitMaterial(scene, "pane-room-check-dark", glm::vec3(PaneRoomCheckDark), 1.0f, 0.0f, PaneRoomRoughness, false);
        const u32 bright = addLitMaterial(scene, "pane-room-check-bright", glm::vec3(PaneRoomCheckBright), 1.0f, 0.0f, PaneRoomRoughness, false);
        const u32 wall   = addLitMaterial(scene, "pane-room-wall", glm::vec3(PaneRoomWallBase), 1.0f, 0.0f, PaneRoomRoughness, false);
        const float origin = -0.5f * float(PaneRoomChecks) * PaneRoomCheck; // -8 m: the floor is centred on the origin
        backdrop_.reserve(static_cast<size_t>(PaneRoomChecks) * PaneRoomChecks + 1u);
        for (u32 row = 0; row < PaneRoomChecks; ++row)
            for (u32 column = 0; column < PaneRoomChecks; ++column)
                backdrop_.push_back(instance({origin + (float(column) + 0.5f) * PaneRoomCheck, 0.0f, origin + (float(row) + 0.5f) * PaneRoomCheck}, up,
                                             {PaneRoomCheck, PaneRoomCheck, 1.0f}, (column + row) % 2 == 0 ? dark : bright));
        if (s.clipGlass) {
            // F16 ticket 26b: clip-glass-orbit's back wall is ClipGlassWallColumns x ClipGlassWallRows checks of ClipGlassWallCell m (the
            // floor's two materials, row by row from the lower left), then pane G of raster glass at pane A's placement (lit_).
            backdrop_.reserve(backdrop_.size() + static_cast<size_t>(ClipGlassWallColumns) * ClipGlassWallRows);
            for (u32 row = 0; row < ClipGlassWallRows; ++row)
                for (u32 column = 0; column < ClipGlassWallColumns; ++column)
                    backdrop_.push_back(instance({-0.5f * PaneRoomWallWidth + (float(column) + 0.5f) * ClipGlassWallCell,
                                                  (float(row) + 0.5f) * ClipGlassWallCell, PaneRoomWallZ},
                                                 identity, {ClipGlassWallCell, ClipGlassWallCell, 1.0f}, (column + row) % 2 == 0 ? dark : bright));
            const u32 checker = textures.loadTextureFromMemory(clipChecker().data(), ClipCheckerWidth, ClipCheckerHeight, 4, false);
            lit_.push_back(instance({PaneAX, PaneAY, PaneAZ}, identity, {PaneAWidth, PaneAHeight, 1.0f}, addClipGlassMaterial(scene, checker)));
        } else {
            backdrop_.push_back(instance({0.0f, 0.5f * PaneRoomWallHeight, PaneRoomWallZ}, identity, {PaneRoomWallWidth, PaneRoomWallHeight, 1.0f}, wall));
        }
        if (!s.bg && !s.clipGlass) {
            // F16 ticket 20b: clip-blend-orbit lights both panes (A through the ClipChecker texture); pane-room keeps 20a's unlit panes.
            const u32 checker = s.clipOrbit ? textures.loadTextureFromMemory(clipChecker().data(), ClipCheckerWidth, ClipCheckerHeight, 4, false)
                                            : INVALID_TEXTURE_INDEX;
            const u32 paneA = s.clipOrbit ? addClipPaneMaterial(scene, "clip-blend-orbit-pane-a", glm::vec3(PaneAR, PaneAG, PaneAB), PaneAAlpha, false, checker)
                                          : addPaneMaterial(scene, "pane-room-pane-a", glm::vec3(PaneAR, PaneAG, PaneAB), PaneAAlpha, false);
            const u32 paneB = s.clipOrbit ? addClipPaneMaterial(scene, "clip-blend-orbit-pane-b", glm::vec3(PaneBR, PaneBG, PaneBB), PaneBAlpha, true, INVALID_TEXTURE_INDEX)
                                          : addPaneMaterial(scene, "pane-room-pane-b", glm::vec3(PaneBR, PaneBG, PaneBB), PaneBAlpha, true);
            blended_.push_back(instance({PaneAX, PaneAY, PaneAZ}, identity, {PaneAWidth, PaneAHeight, 1.0f}, paneA));
            blended_.push_back(instance({PaneBX, PaneBY, PaneBZ}, glm::angleAxis(glm::radians(PaneBYawDegrees), glm::vec3(0.0f, 1.0f, 0.0f)),
                                        {PaneBSide, PaneBSide, 1.0f}, paneB));
        }
        const EntityID sun = ecs.createEntity();
        TransformComponent sunTransform;
        sunTransform.rotation = orientLight(glm::vec3(PaneRoomSunX, PaneRoomSunY, PaneRoomSunZ));
        sunTransform.updateMatrix();
        ecs.addComponent(sun, TransformComponent(sunTransform));
        LightComponent sunLight;
        sunLight.type      = LightType::Directional;
        sunLight.color     = glm::vec3(1.0f);
        sunLight.intensity = PaneRoomSunIrradiance;
        ecs.addComponent(sun, LightComponent(sunLight));
        lit_.push_back(sun);
        const EntityID point = ecs.createEntity();
        TransformComponent pointTransform;
        pointTransform.position = {PaneRoomPointX, PaneRoomPointY, PaneRoomPointZ};
        pointTransform.updateMatrix();
        ecs.addComponent(point, TransformComponent(pointTransform));
        LightComponent pointLight;
        pointLight.type      = LightType::Point;
        pointLight.color     = glm::vec3(1.0f);
        pointLight.intensity = PaneRoomPointIntensity;
        pointLight.range     = PaneRoomPointRange;
        ecs.addComponent(point, LightComponent(pointLight));
        lit_.push_back(point);
        return;
    }
    if (!s.fog.empty()) {
        // F16 ticket 17 (brief 17b): the fog-pane rigs.  In backdrop_: the ground, the back wall (not for fog-pane-400, where it would hide
        // the far pane) and the parked unlit quad (every rig: the opaque resolve module's feature union is the same in every capture); then
        // the panes of the rig: A and B blended (fog-pane, blended_), A and B opaque black (fog-pane-black, backdrop_), the far pane
        // (fog-pane-400: blended_, or backdrop_ and opaque with /opaque=1) or none (fog-pane-bg).  No light: the atmosphere module inserts
        // the physical sun.
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
        const glm::vec3 paneColour(FogPaneR, FogPaneG, FogPaneB);
        const bool farRig = s.fog == kFogPane[3];
        const u32 ground = addLitMaterial(scene, "fog-pane-ground", glm::vec3(FogGroundBase), 1.0f, 0.0f, 1.0f, false);
        backdrop_.push_back(instance({0.0f, 0.0f, 0.0f}, up, {FogGroundSide, FogGroundSide, 1.0f}, ground));
        if (!farRig) {
            const u32 wall = addLitMaterial(scene, "fog-pane-wall", glm::vec3(FogWallBase), 1.0f, 0.0f, 1.0f, false);
            backdrop_.push_back(instance({0.0f, 0.5f * FogWallHeight, FogWallZ}, identity, {FogWallWidth, FogWallHeight, 1.0f}, wall));
        }
        const u32 parked = addLibraryMaterial(scene, "fog-pane-parked", glm::vec3(0.5f), 1.0f, false, false);
        backdrop_.push_back(instance({0.0f, FogCameraY, FogParkedZ}, identity, {1.0f, 1.0f, 1.0f}, parked));
        if (s.fog == kFogPane[0] || s.fog == kFogPane[2]) {
            const bool blend = s.fog == kFogPane[0];
            const u32 pane = blend ? addPaneMaterial(scene, "fog-pane-pane", paneColour, FogPaneAlpha, false)
                                   : addLibraryMaterial(scene, "fog-pane-black", glm::vec3(0.0f), 1.0f, false, false);
            std::vector<EntityID>& list = blend ? blended_ : backdrop_;
            list.push_back(instance({FogPaneAX, FogPaneAY, FogPaneAZ}, identity, {FogPaneAWidth, FogPaneAHeight, 1.0f}, pane));
            list.push_back(instance({FogPaneBX, FogPaneBY, FogPaneBZ}, identity, {FogPaneBWidth, FogPaneBHeight, 1.0f}, pane));
        } else if (farRig) {
            const u32 pane = s.fogOpaque ? addLibraryMaterial(scene, "fog-pane-far-opaque", paneColour, 1.0f, false, false)
                                         : addPaneMaterial(scene, "fog-pane-far", paneColour, FogPaneAlpha, false);
            std::vector<EntityID>& list = s.fogOpaque ? backdrop_ : blended_;
            list.push_back(instance({0.0f, FogPane400Y, FogPane400Z}, identity, {FogPane400Width, FogPane400Height, 1.0f}, pane));
        }
        return;
    }
    if (s.pyramidChecker) {
        // Ticket 23's rig: 24 x 16 unlit opaque cells at z = -3, colour 2.0 when column + row is even, else 1.0 (06's description route).
        const u32 bright = addLibraryMaterial(scene, "pyr-checker-bright", glm::vec3(PyramidBright), 1.0f, false, false);
        const u32 dim    = addLibraryMaterial(scene, "pyr-checker-dim", glm::vec3(PyramidDim), 1.0f, false, false);
        for (int row = 0; row < PyramidRows; ++row)
            for (int column = 0; column < PyramidColumns; ++column)
                backdrop_.push_back(instance({PyramidX0 + (float(column) + 0.5f) * CellSize, PyramidY0 + (float(row) + 0.5f) * CellSize, BackdropZ},
                                             glm::quat(1, 0, 0, 0), {CellSize, CellSize, 1.0f}, (row + column) % 2 == 0 ? bright : dim));
        return;
    }
    if (!s.route.empty()) {
        // F16 ticket 24: the route rigs.  The backdrop is ticket 23's cells (its own two materials); then the pane (the unit quad, mesh_), the
        // slab (a cube scaled to RouteSlabDepth) and the sphere, each with its own library material (route-toggle: the pane is an entity
        // material), and for route-mixed a blended transmissive pane created last.
        // F16 R7: route-toggle/routed=1 lights the cells (the unlit lowering adds a specular block: SPECULAR_IOR on every cell), so the
        // pane is the only featured material that can reach the visibility buffer.
        // F16 R7 (second review): /strip=1 lights them too (the pane is then the only featured material of the scene); so does /solo=1.
        const bool litCells = s.routeRouted || s.routeStrip || s.routeSolo || !s.routeHold.empty(); // F16 R7 residual: /hold=K is /solo=1's layout
        const u32 bright = addLibraryMaterial(scene, "route-checker-bright", glm::vec3(PyramidBright), 1.0f, litCells, false);
        const u32 dim    = addLibraryMaterial(scene, "route-checker-dim", glm::vec3(PyramidDim), 1.0f, litCells, false);
        for (int row = 0; row < PyramidRows; ++row)
            for (int column = 0; column < PyramidColumns; ++column)
                backdrop_.push_back(instance({PyramidX0 + (float(column) + 0.5f) * CellSize, PyramidY0 + (float(row) + 0.5f) * CellSize, BackdropZ},
                                             glm::quat(1, 0, 0, 0), {CellSize, CellSize, 1.0f}, (row + column) % 2 == 0 ? bright : dim));
        const MeshData slabMesh   = ProceduralMeshes::generateCube(0.5f);
        const MeshData sphereMesh = ProceduralMeshes::generateSphere(RouteSphereRadius, RouteSphereSlices, RouteSphereStacks);
        const u32 slab   = scene.uploadMesh(slabMesh.positions, slabMesh.normals, slabMesh.tangents, slabMesh.uvs, slabMesh.indices);
        const u32 sphere = scene.uploadMesh(sphereMesh.positions, sphereMesh.normals, sphereMesh.tangents, sphereMesh.uvs, sphereMesh.indices);

        auto routeInstance = [&](u32 mesh, glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = rotation;
            transform.scale = scale;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
            MeshInstanceComponent mi;
            mi.meshHandle = mesh;
            mi.materialIndex = material;
            mi.setVisible(true);
            mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
            mi.setStatic(true);
            ecs.addComponent(e, MeshInstanceComponent(mi));
            route_.push_back(e);
            return e;
        };

        const bool twin = s.route == RouteTwinBlend;
        u32 paneMaterial = 0, slabMaterial = 0, sphereMaterial = 0;
        if (twin) {
            paneMaterial   = addRouteMaterial(scene, "route-twin-pane", true, true, 1.0f, false, 0.0f);
            slabMaterial   = addRouteMaterial(scene, "route-twin-slab", false, true, 1.0f, false, 0.0f);
            sphereMaterial = addRouteMaterial(scene, "route-twin-sphere", false, true, 1.0f, false, 0.0f);
        } else {
            if (s.route != RouteToggle) paneMaterial = addRouteMaterial(scene, "route-glass-pane", true, false, 1.0f, true, 0.0f);
            // F16 R7: route-toggle/routed=1 blends the slab and the sphere (routed under --transmission auto).
            // F16 R7 (second review): /strip=1 leaves them without transmission (featureless).
            // F16 R7 (third review): /solo=1 blends them without transmission (featureless, in the BLEND list, never routed): the pane is
            // the only routed instance, so un-blending it takes the list bits from BLEND | RASTER_TRANSPORT to BLEND.
            const bool holdLayout = !s.routeHold.empty(); // F16 R7 residual: /hold=K
            // R7 residual review 2: /hold=nb-*: no blended material at all -- the slab a routed liquid, the sphere opaque and featureless.
            const bool noBlend = s.routeHold.starts_with("nb-");
            // F16.46 (WP UNION) review round 2 (D2): /hold=trans-new: nothing blended, nothing transmissive -- the slab and the sphere
            // opaque and featureless, the pane without transmission, no route-hold-volume or route-hold-glass -- so trans's edit brings
            // TRANSMISSION and the first blended casters to the union (the transmission-dependent kernels of the owners' term).
            const bool transNew = s.routeHold == "trans-new";
            const bool slabBlend = (s.routeRouted || s.routeSolo || holdLayout) && !noBlend && !transNew;
            const bool slabTransmission = (!s.routeStrip && !s.routeSolo && !holdLayout) || noBlend;
            slabMaterial   = addRouteMaterial(scene, "route-glass-slab", false, slabBlend, 1.0f, slabTransmission, RouteSlabThickness);
            sphereMaterial = addRouteMaterial(scene, "route-glass-sphere", false, slabBlend, 1.0f, slabTransmission && !noBlend, RouteSphereThickness);
            if (noBlend) { // the slab's liquid: scene-depth thickness (routed without BLEND, ticket 28)
                MaterialDescription liquid = scene.materialDescriptions()[slabMaterial];
                liquid.volume->thicknessSource = ThicknessSource::SceneDepth;
                scene.setMaterialDescription(slabMaterial, liquid);
            }
            if (holdLayout) { // F16 R7 residual: the unused volume material (the union's VOLUME from the load) and route-hold-glass
                if (!transNew) holdVolumeMaterial_ = addRouteMaterial(scene, "route-hold-volume", false, false, 1.0f, true, RouteSlabThickness);
                if (!noBlend && !transNew) holdGlassMaterial_ = addRouteMaterial(scene, "route-hold-glass", true, true, RouteMixedAlpha, true, 0.0f);
                holdSlabMaterial_  = slabMaterial;
                holdSphereMesh_    = sphere;
                holdScene_         = &scene;
                if (s.routeHold == "tt" || s.routeHold == "tt-new") { // R7 residual review 3: the checker the slab's per-slot transforms sample
                    const std::vector<u8> plain = litChecker(false);
                    holdTexture_ = textures.loadTextureFromMemory(plain.data(), LitCheckerSide, LitCheckerSide, 4, false);
                }
                // R7 residual review: an unused opaque carrier of the bit the delta adds (route-hold-volume's rule), so the union holds it
                // from the load: sheen (SHEEN) and tt (the texture-transform marker).  sheen-new has none: its SHEEN is new to the union.
                // F16.46 (WP UNION): tt-new neither (the marker new to the union); shrink has sheen's carrier, which its edit removes.
                if (s.routeHold == "sheen" || s.routeHold == "tt" || s.routeHold == "shrink") {
                    MaterialDescription carrier = routeDescription(false, false, 1.0f, false, 0.0f);
                    if (s.routeHold != "tt") routeHoldSheen(carrier);
                    else routeHoldTextureTransforms(carrier, holdTexture_);
                    const u32 index = addRouteMaterial(scene, "route-hold-carrier", false, false, 1.0f, false, 0.0f);
                    scene.setMaterialDescription(index, carrier);
                    holdCarrierMaterial_ = index;
                }
            }
            if (s.routeLate) { // F16 R7 (second closing review, item 1): liquids (scene-depth thickness, ticket 28): routed without BLEND
                for (const u32 index : {slabMaterial, sphereMaterial}) {
                    MaterialDescription liquid = scene.materialDescriptions()[index];
                    liquid.volume->thicknessSource = ThicknessSource::SceneDepth;
                    scene.setMaterialDescription(index, liquid);
                }
            }
        }
        const EntityID pane = routeInstance(mesh_, {RoutePaneX, RouteY, 0.0f}, glm::quat(1, 0, 0, 0), {1.0f, 1.0f, 1.0f}, paneMaterial);
        routeInstance(slab, {0.0f, RouteY, 0.0f}, glm::angleAxis(glm::radians(RouteSlabYawDegrees), glm::vec3(0, 1, 0)),
                      {s.mirror ? -1.0f : 1.0f, 1.0f, RouteSlabDepth}, slabMaterial);
        routeInstance(sphere, {RouteSphereX, RouteY, 0.0f}, glm::quat(1, 0, 0, 0), {1.0f, 1.0f, 1.0f}, sphereMaterial);
        if (s.route == RouteMixed) {
            const u32 mixedMaterial = addRouteMaterial(scene, "route-mixed-pane", true, true, RouteMixedAlpha, true, 0.0f);
            routeInstance(mesh_, {0.0f, RouteMixedPaneY, 0.0f}, glm::quat(1, 0, 0, 0), {1.0f, 1.0f, 1.0f}, mixedMaterial);
        }
        if (s.route == RouteToggle) {
            // The pane's material is the entity's own (opaque to start; update() flips `blend`): the description of route-glass-pane.
            MaterialComponent material;
            material.baseColorFactor = glm::vec4(RouteBaseR, RouteBaseG, RouteBaseB, 1.0f);
            material.metallicFactor  = 0.0f;
            material.roughnessFactor = 0.0f;
            material.doubleSided     = true;
            material.blend           = s.routeBlend || s.routeLateDeclared; // F16 R7: route-toggle/blend=1 (and /late=1/declared=1) starts blended
            // F16 R7 (second closing review, item 1): /late=1: no transmission, so the blended pane is never routed.
            // F16.46 (WP UNION) review round 2 (D2): /hold=trans-new neither (the union without TRANSMISSION until the held edit applies).
            MaterialDescription paneDescription = routeDescription(true, false, 1.0f, !s.routeLate && s.routeHold != "trans-new", 0.0f);
            if (s.routeThin) { // F16 R7: route-toggle/thin=1
                SubsurfaceBlock thin;
                thin.mode   = SubsurfaceMode::Thin;
                thin.weight = 1.0f;
                paneDescription.subsurface = thin;
            }
            material.extension       = std::make_shared<MaterialDescription>(std::move(paneDescription));
            ecs.addComponent(pane, std::move(material));
        }
        return;
    }
    if (!s.raster.empty()) {
        // F16 ticket 25b: the raster-transport rigs.  An emissive checker of PyramidRows x PyramidColumns cells at BackdropZ (narrow:
        // CellSize cells from PyramidX0 / PyramidY0; wide, ras-budget-pane: RasterWideCell cells from RasterWideX0 / RasterWideY0), then
        // (unless /bg=1) one glass pane per table entry at (x, y, 0); /mirror=1 scales the first pane by -width (M * S, position kept).
        const bool  wide = s.raster == RasterBudgetPane;
        const float cell = wide ? RasterWideCell : CellSize;
        const float x0   = wide ? RasterWideX0 : PyramidX0;
        const float y0   = wide ? RasterWideY0 : PyramidY0;
        const u32 bright = addRasterChecker(scene, "ras-checker-bright", PyramidBright);
        const u32 dim    = addRasterChecker(scene, "ras-checker-dim", PyramidDim);
        backdrop_.reserve(static_cast<size_t>(PyramidRows) * static_cast<size_t>(PyramidColumns));
        for (int row = 0; row < PyramidRows; ++row)
            for (int column = 0; column < PyramidColumns; ++column)
                backdrop_.push_back(instance({x0 + (float(column) + 0.5f) * cell, y0 + (float(row) + 0.5f) * cell, BackdropZ}, glm::quat(1, 0, 0, 0),
                                             {cell, cell, 1.0f}, (row + column) % 2 == 0 ? bright : dim));
        if (!s.bg) {
            const std::span<const RasterPane> panes = s.rasterBack ? std::span<const RasterPane>{} : rasterPanes(s.raster); // F16 ticket 26 (brief 26a1): /back=1 keeps only the copy
            for (size_t k = 0; k < panes.size(); ++k) {
                const RasterPane& pane = panes[k];
                const u32 material     = addRasterGlass(scene, pane, s.untinted, s.budgetThickness); // F16 ticket 27: 0 except ras-budget-pane/thickness=0.05
                // F16 ticket 27 (grazing): /grazing=1 yaws every pane about its own Y axis, +RasterGrazingYawDegrees right of the camera
                // axis (x > 0) and -RasterGrazingYawDegrees left of it: the normal swings away from the camera (header comment).
                const glm::quat rotation = s.grazing ? glm::angleAxis(glm::radians(pane.x > 0.0f ? RasterGrazingYawDegrees : -RasterGrazingYawDegrees),
                                                                       glm::vec3(0.0f, 1.0f, 0.0f))
                                                     : glm::quat(1, 0, 0, 0);
                lit_.push_back(instance({pane.x, pane.y, 0.0f}, rotation,
                                        {k == 0 && s.mirror ? -pane.width : pane.width, pane.height, 1.0f}, material));
            }
            if (s.raster == RasterThinOverlap) { // F16 ticket 26 (brief 26a1): the copy of ras-p1 behind it
                const u32 copyMaterial = addRasterGlass(scene, kRasterOverlapCopy, false);
                lit_.push_back(instance({kRasterOverlapCopy.x, kRasterOverlapCopy.y, RasterOverlapZ}, glm::quat(1, 0, 0, 0),
                                        {kRasterOverlapCopy.width, kRasterOverlapCopy.height, 1.0f}, copyMaterial));
            }
            if (s.budgetLiquid) { // F16 ticket 28: ras-budget-pane/liquid=1: the budget glass carries a liquid volume block (thickness 0, scene depth)
                const std::optional<u32> glass = scene.findMaterial("ras-budget-glass");
                if (!glass.has_value()) throw std::logic_error("ras-budget-pane/liquid=1: ras-budget-glass is missing");
                MaterialDescription d = scene.materialDescriptions()[*glass];
                d.volume              = liquidVolume(0.0f);
                scene.setMaterialDescription(*glass, d);
            }
            if (s.budgetDispersion > 0.0f) { // F16 ticket 29: ras-budget-pane/thickness=0.05/dispersion=1: the budget glass's volume block disperses
                const std::optional<u32> glass = scene.findMaterial("ras-budget-glass");
                if (!glass.has_value()) throw std::logic_error("ras-budget-pane/dispersion=1: ras-budget-glass is missing");
                MaterialDescription d = scene.materialDescriptions()[*glass];
                VolumeBlock volume    = d.volume.value_or(VolumeBlock{});
                volume.dispersion     = s.budgetDispersion;
                d.volume              = volume;
                scene.setMaterialDescription(*glass, d);
            }
        }
        return;
    }
    if (!s.rasterVolume.empty()) {
        // F16 ticket 27: the volume rigs.  A cube of half extent VolumeCubeHalfExtent is uploaded once; the slabs are its instances (static,
        // visible, casting shadows) in lit_.  ras-volume-slab: 25b's narrow checker (backdrop_), then slab 0 (yaw VolumeSlabYaw0; /mirror=1
        // scales it (-1, 1, VolumeSlabDepth) in its local space, the position kept) and slab 1 (yaw VolumeSlabYaw1).  ras-absorption: one
        // emissive quad (backdrop_), then the six slabs row by row (k = 3 r + c).
        const MeshData cubeMesh = ProceduralMeshes::generateCube(VolumeCubeHalfExtent);
        const u32 cube = scene.uploadMesh(cubeMesh.positions, cubeMesh.normals, cubeMesh.tangents, cubeMesh.uvs, cubeMesh.indices);
        auto cubeInstance = [&](glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = rotation;
            transform.scale = scale;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
            MeshInstanceComponent mi;
            mi.meshHandle = cube;
            mi.materialIndex = material;
            mi.setVisible(true);
            mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
            mi.setStatic(true);
            ecs.addComponent(e, MeshInstanceComponent(mi));
            return e;
        };
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        const glm::vec3 up(0.0f, 1.0f, 0.0f);
        if (s.rasterVolume == RasterVolumeSlab) {
            const u32 bright = addRasterChecker(scene, "ras-checker-bright", PyramidBright);
            const u32 dim    = addRasterChecker(scene, "ras-checker-dim", PyramidDim);
            backdrop_.reserve(static_cast<size_t>(PyramidRows) * static_cast<size_t>(PyramidColumns));
            for (int row = 0; row < PyramidRows; ++row)
                for (int column = 0; column < PyramidColumns; ++column)
                    backdrop_.push_back(instance({PyramidX0 + (float(column) + 0.5f) * CellSize, PyramidY0 + (float(row) + 0.5f) * CellSize, BackdropZ},
                                                 identity, {CellSize, CellSize, 1.0f}, (row + column) % 2 == 0 ? bright : dim));
            const u32 slab0 = addVolumeGlass(scene, "ras-slab-0", VolumeSlabIor0, 0.0f, s.volumeDoubleSided, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY);
            const u32 slab1 = addVolumeGlass(scene, "ras-slab-1", VolumeSlabIor1, VolumeSlabRoughness1, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY);
            lit_.push_back(cubeInstance({-VolumeSlabX, VolumeSlabY, 0.0f}, glm::angleAxis(glm::radians(VolumeSlabYaw0), up),
                                        {s.mirror ? -1.0f : 1.0f, 1.0f, VolumeSlabDepth}, slab0));
            lit_.push_back(cubeInstance({VolumeSlabX, VolumeSlabY, 0.0f}, glm::angleAxis(glm::radians(VolumeSlabYaw1), up),
                                        {1.0f, 1.0f, VolumeSlabDepth}, slab1));
        } else if (s.rasterVolume == RasterDispersion) { // F16 ticket 29: ras-volume-slab's narrow checker, then the two dispersive slabs
            const u32 bright = addRasterChecker(scene, "ras-checker-bright", PyramidBright);
            const u32 dim    = addRasterChecker(scene, "ras-checker-dim", PyramidDim);
            backdrop_.reserve(static_cast<size_t>(PyramidRows) * static_cast<size_t>(PyramidColumns));
            for (int row = 0; row < PyramidRows; ++row)
                for (int column = 0; column < PyramidColumns; ++column)
                    backdrop_.push_back(instance({PyramidX0 + (float(column) + 0.5f) * CellSize, PyramidY0 + (float(row) + 0.5f) * CellSize, BackdropZ},
                                                 identity, {CellSize, CellSize, 1.0f}, (row + column) % 2 == 0 ? bright : dim));
            const u32 slab0 = addDispersionGlass(scene, "ras-dispersion-0", s.dispersion0);
            const u32 slab1 = addDispersionGlass(scene, "ras-dispersion-1", s.dispersion1);
            const glm::quat yaw = glm::angleAxis(glm::radians(DispersionYaw), up);
            lit_.push_back(cubeInstance({-DispersionSlabX, DispersionSlabY, 0.0f}, yaw,
                                        {s.mirror ? -DispersionScaleX : DispersionScaleX, DispersionScaleY, DispersionDepth}, slab0));
            lit_.push_back(cubeInstance({DispersionSlabX, DispersionSlabY, 0.0f}, yaw, {DispersionScaleX, DispersionScaleY, DispersionDepth}, slab1));
        } else {
            const u32 backdropMaterial = addRasterChecker(scene, "ras-absorption-backdrop", AbsorptionRadiance);
            backdrop_.push_back(instance({0.0f, CameraY, BackdropZ}, identity, {AbsorptionBackdropWidth, AbsorptionBackdropHeight, 1.0f}, backdropMaterial));
            for (size_t row = 0; row < 2; ++row)
                for (size_t column = 0; column < 3; ++column) {
                    std::string name("ras-abs-");
                    name += std::to_string(3 * row + column);
                    const u32 material = addVolumeGlass(scene, name, AbsorptionIor, 0.0f, false, kAbsorptionColour[row],
                                                        s.absorptionClear ? DESCRIPTION_INFINITY : kAbsorptionDistance[column]);
                    lit_.push_back(cubeInstance({(static_cast<float>(column) - 1.0f) * AbsorptionX, row == 0 ? AbsorptionY0 : AbsorptionY1, 0.0f}, identity,
                                                {AbsorptionSide, AbsorptionSide, AbsorptionDepth}, material));
                }
        }
        return;
    }
    if (!s.rasterExit.empty()) {
        // F16 ticket 27b: the exit rigs.  A cube of half extent VolumeCubeHalfExtent is uploaded once (the slabs and the post are its instances:
        // static, visible, casting shadows); the checker is 25b's emissive checker (narrow: CellSize cells from PyramidX0 / PyramidY0 for
        // ras-foreground and ras-volume-toggle, wide: RasterWideCell cells for ras-offscreen), in backdrop_.  ras-foreground: the emissive post
        // (backdrop_), the slab ras-fg-slab and, with /emitter=1, one 33a emitter (lit_).  ras-offscreen: the slab ras-off-slab (lit_).
        // ras-volume-toggle: ras-volume-slab's content, slab 0 carrying an entity material (24's route-toggle pattern) unless /state=absent.
        const MeshData cubeMesh = ProceduralMeshes::generateCube(VolumeCubeHalfExtent);
        const u32 cube = scene.uploadMesh(cubeMesh.positions, cubeMesh.normals, cubeMesh.tangents, cubeMesh.uvs, cubeMesh.indices);
        auto cubeInstance = [&](glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = rotation;
            transform.scale = scale;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
            MeshInstanceComponent mi;
            mi.meshHandle = cube;
            mi.materialIndex = material;
            mi.setVisible(true);
            mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
            mi.setStatic(true);
            ecs.addComponent(e, MeshInstanceComponent(mi));
            return e;
        };
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        const glm::vec3 up(0.0f, 1.0f, 0.0f);
        const bool  wide = s.rasterExit == RasterOffscreen;
        const float cell = wide ? RasterWideCell : CellSize;
        const float x0   = wide ? RasterWideX0 : PyramidX0;
        const float y0   = wide ? RasterWideY0 : PyramidY0;
        const u32 bright = addRasterChecker(scene, "ras-checker-bright", PyramidBright);
        const u32 dim    = addRasterChecker(scene, "ras-checker-dim", PyramidDim);
        backdrop_.reserve(static_cast<size_t>(PyramidRows) * static_cast<size_t>(PyramidColumns) + 1u);
        for (int row = 0; row < PyramidRows; ++row)
            for (int column = 0; column < PyramidColumns; ++column)
                backdrop_.push_back(instance({x0 + (float(column) + 0.5f) * cell, y0 + (float(row) + 0.5f) * cell, BackdropZ}, identity,
                                             {cell, cell, 1.0f}, (row + column) % 2 == 0 ? bright : dim));
        if (s.rasterExit == RasterForeground) {
            backdrop_.push_back(cubeInstance({PostX, CameraY, PostZ}, identity, {PostWidth, PostHeight, PostDepth},
                                             addRasterChecker(scene, "ras-post", PostRadiance)));
            const u32 slab = addVolumeGlass(scene, "ras-fg-slab", ForegroundIor, ForegroundRoughness, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY,
                                            ForegroundThickness);
            lit_.push_back(cubeInstance({0.0f, CameraY, 0.0f}, glm::angleAxis(glm::radians(ForegroundSlabYaw), up),
                                        {s.mirror ? -ForegroundSlabWidth : ForegroundSlabWidth, ForegroundSlabHeight, ForegroundSlabDepth}, slab));
            if (s.rasterEmitter) {
                // F16 ticket 27b (brief 27b R16's device check): one 33a unlit hard emitter -- particles-image-sparse's first (alpha, unlit,
                // softDistance 0, colour (4, 0.5, 0.5), opacity 0.6, lifetime 60 s, no motion, seed 21) -- at (ForegroundEmitterX, CameraY, 0),
                // left of the slab and in front of the checker; ForegroundEmitterRate gives particles inside the 8-frame captures.  Created
                // after every instance (an emitter entity takes no SceneStore slot), in lit_ (teardown destroys it).
                ParticleRigEmitter emitter = ParticleValidation::spec("particles-image-sparse").emitters.at(0);
                emitter.position              = {ForegroundEmitterX, CameraY, 0.0f};
                emitter.component.shapeExtent = {ForegroundEmitterHalf, ForegroundEmitterHalf, 0.0f};
                emitter.component.rate        = ForegroundEmitterRate;
                emitter.component.sizeStart   = ForegroundEmitterRadius;
                emitter.component.sizeEnd     = ForegroundEmitterRadius;
                if (s.rasterEmitterSoft) emitter.component.softDistance = ForegroundEmitterSoftDistance; // F16 closure (27c case iv)
                const EntityID e = ecs.createEntity();
                TransformComponent transform;
                transform.position = emitter.position;
                transform.rotation = emitter.rotation;
                transform.updateMatrix();
                ecs.addComponent(e, TransformComponent(transform));
                ecs.addComponent(e, ParticleEmitterComponent(emitter.component));
                lit_.push_back(e);
            }
        } else if (wide) {
            const u32 slab = addVolumeGlass(scene, "ras-off-slab", OffscreenIor, 0.0f, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY,
                                            OffscreenThickness);
            lit_.push_back(cubeInstance({OffscreenSlabX, CameraY, OffscreenSlabZ}, glm::angleAxis(glm::radians(OffscreenSlabYaw), up),
                                        {OffscreenSlabWidth, OffscreenSlabHeight, OffscreenSlabDepth}, slab));
        } else {
            if (s.toggleState != "absent") {
                addVolumeGlass(scene, "ras-slab-0", VolumeSlabIor0, 0.0f, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY);
                toggleSlab_ = cubeInstance({-VolumeSlabX, VolumeSlabY, 0.0f}, glm::angleAxis(glm::radians(VolumeSlabYaw0), up), {1.0f, 1.0f, VolumeSlabDepth}, 0u);
                MaterialComponent material;
                material.baseColorFactor = glm::vec4(1.0f);
                material.metallicFactor  = 0.0f;
                material.roughnessFactor = 0.0f;
                material.doubleSided     = false;
                material.blend           = s.toggleState == "blend";
                material.extension       = std::make_shared<MaterialDescription>(
                    volumeDescription(VolumeSlabIor0, 0.0f, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY, VolumeThicknessFactor));
                ecs.addComponent(toggleSlab_, std::move(material));
                lit_.push_back(toggleSlab_);
            }
            const u32 slab1 = addVolumeGlass(scene, "ras-slab-1", VolumeSlabIor1, VolumeSlabRoughness1, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY);
            lit_.push_back(cubeInstance({VolumeSlabX, VolumeSlabY, 0.0f}, glm::angleAxis(glm::radians(VolumeSlabYaw1), up), {1.0f, 1.0f, VolumeSlabDepth},
                                        slab1));
        }
        return;
    }
    if (!s.rasterLiquid.empty()) {
        // F16 ticket 28: the liquid rig.  The unit plane (generatePlane(1, 1, 1, 1): positions (x, 0, z), normal +Y) is uploaded once and, for
        // /hint=0, the unit cube once more; the instances are static, visible and casting shadows, identity rotation.  The bed (backdrop_): the
        // plane at (0, LiquidBedY, LiquidBedZ), scale (LiquidBedSide, 1, LiquidBedSide).  The water (lit_): the plane at (0, 0, LiquidWaterZ),
        // scale (LiquidWaterWidth, 1, LiquidWaterDepth), /mirror=1 scaling x by -LiquidWaterWidth about its own centre (M * S, position kept);
        // /hint=0: the closed box (the cube) at (0, LiquidBoxY, LiquidWaterZ), scale (LiquidWaterWidth, LiquidBoxHeight, LiquidWaterDepth), its
        // top face y = 0 over the same footprint, a thickness hint of 0 and a double-sided material (RB13).
        const MeshData planeMesh = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
        const u32 plane = scene.uploadMesh(planeMesh.positions, planeMesh.normals, planeMesh.tangents, planeMesh.uvs, planeMesh.indices);
        auto liquidInstance = [&](u32 mesh, glm::vec3 position, glm::vec3 scale, u32 material) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            transform.scale = scale;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
            MeshInstanceComponent mi;
            mi.meshHandle = mesh;
            mi.materialIndex = material;
            mi.setVisible(true);
            mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
            mi.setStatic(true);
            ecs.addComponent(e, MeshInstanceComponent(mi));
            return e;
        };
        const u32 bedMaterial = addLiquidBed(scene, textures);
        backdrop_.push_back(liquidInstance(plane, {0.0f, LiquidBedY, LiquidBedZ}, {LiquidBedSide, 1.0f, LiquidBedSide}, bedMaterial));
        if (s.liquidHintZero) {
            const MeshData cubeMesh = ProceduralMeshes::generateCube(0.5f);
            const u32 cube = scene.uploadMesh(cubeMesh.positions, cubeMesh.normals, cubeMesh.tangents, cubeMesh.uvs, cubeMesh.indices);
            const u32 waterMaterial = addLiquidWater(scene, "ras-liquid-water-0", 0.0f, true);
            lit_.push_back(liquidInstance(cube, {0.0f, LiquidBoxY, LiquidWaterZ}, {LiquidWaterWidth, LiquidBoxHeight, LiquidWaterDepth}, waterMaterial));
        } else {
            const u32 waterMaterial = addLiquidWater(scene, "ras-liquid-water", LiquidHint, false);
            lit_.push_back(liquidInstance(plane, {0.0f, 0.0f, LiquidWaterZ}, {s.mirror ? -LiquidWaterWidth : LiquidWaterWidth, 1.0f, LiquidWaterDepth},
                                          waterMaterial));
        }
        if (s.liquidDispersion > 0.0f) { // F16 ticket 29: ras-liquid-flat-bed/dispersion=20: the water's volume block disperses
            const std::optional<u32> water = scene.findMaterial(s.liquidHintZero ? "ras-liquid-water-0" : "ras-liquid-water");
            if (!water.has_value()) throw std::logic_error("ras-liquid-flat-bed/dispersion=20: the water material is missing");
            MaterialDescription d = scene.materialDescriptions()[*water];
            VolumeBlock volume    = d.volume.value_or(VolumeBlock{});
            volume.dispersion     = s.liquidDispersion;
            d.volume              = volume;
            scene.setMaterialDescription(*water, d);
        }
        return;
    }
    if (s.lit != TransparencyScenarioSpec::Lit::None) {
        // F16 ticket 14a: the lit rigs.  Instances first (no light takes a SceneStore slot), then the lights, in the brief's order.
        auto litInstance = [&](u32 mesh, glm::vec3 position, glm::vec3 scale, u32 material, std::vector<EntityID>& into) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            transform.scale = scale;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
            MeshInstanceComponent mi;
            mi.meshHandle = mesh;
            mi.materialIndex = material;
            mi.setVisible(true);
            mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
            mi.setStatic(true);
            ecs.addComponent(e, MeshInstanceComponent(mi));
            into.push_back(e);
        };
        auto litLight = [&](LightType type, glm::vec3 position, glm::quat rotation, glm::vec3 colour, float intensity, float range, float inner,
                            float outer) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = rotation;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform));
            LightComponent light;
            light.type = type;
            light.color = colour;
            light.intensity = intensity;
            light.range = range;
            light.innerConeAngle = inner;
            light.outerConeAngle = outer;
            ecs.addComponent(e, LightComponent(light));
            lit_.push_back(e);
        };
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        if (s.lit == TransparencyScenarioSpec::Lit::Shadow) {
            // F16 ticket 15a: floor, pane (blended unless lit-shadow-opaque; none with /bg=1), a bar, a plate and a sphere (opaque casters), the sun.
            auto litPlaced = [&](u32 mesh, glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material, std::vector<EntityID>& into) {
                const EntityID e = ecs.createEntity();
                TransformComponent transform;
                transform.position = position;
                transform.rotation = rotation;
                transform.scale = scale;
                transform.updateMatrix();
                ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
                MeshInstanceComponent mi;
                mi.meshHandle = mesh;
                mi.materialIndex = material;
                mi.setVisible(true);
                mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
                mi.setStatic(true);
                ecs.addComponent(e, MeshInstanceComponent(mi));
                into.push_back(e);
            };
            const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
            const MeshData cubeMesh = ProceduralMeshes::generateCube(0.5f);
            const u32 cube = scene.uploadMesh(cubeMesh.positions, cubeMesh.normals, cubeMesh.tangents, cubeMesh.uvs, cubeMesh.indices);
            const MeshData sphereMesh = ProceduralMeshes::generateSphere(0.5f, MaterialValidation::SphereSlices, MaterialValidation::SphereStacks);
            const u32 sphere = scene.uploadMesh(sphereMesh.positions, sphereMesh.normals, sphereMesh.tangents, sphereMesh.uvs, sphereMesh.indices);
            const u32 floorMaterial = addLitMaterial(scene, "lit-shadow-floor", glm::vec3(LitShadowFloorAlbedo), 1.0f, 0.0f, 1.0f, false);
            const u32 paneMaterial = addLitMaterial(scene, "lit-shadow-pane", glm::vec3(LitShadowPaneAlbedo), s.litAlpha, 0.0f, LitShadowPaneRoughness, s.litBlend);
            const u32 casterMaterial = addLitMaterial(scene, "lit-shadow-caster", glm::vec3(LitShadowCasterAlbedo), 1.0f, 0.0f, 1.0f, false);
            litPlaced(mesh_, {0.0f, 0.0f, 0.0f}, up, {LitShadowFloorSide, LitShadowFloorSide, 1.0f}, floorMaterial, lit_);
            if (!s.bg)
                litPlaced(mesh_, {0.0f, LitShadowPaneY, 0.0f}, up, {LitShadowPaneSide, LitShadowPaneSide, 1.0f}, paneMaterial, s.litBlend ? blended_ : lit_);
            litPlaced(cube, {-0.6f, 0.85f, 0.0f}, identity, {0.2f, 0.2f, 3.0f}, casterMaterial, lit_);
            litPlaced(cube, {-1.4f, 0.76f, 0.8f}, identity, {1.0f, 0.02f, 1.0f}, casterMaterial, lit_);
            litPlaced(sphere, {1.2f, 1.1f, 0.3f}, identity, glm::vec3(1.0f), casterMaterial, lit_);
            litLight(LightType::Directional, {0.0f, 0.0f, 0.0f}, orientLight(glm::normalize(glm::vec3(0.35f, 0.85f, 0.4f))), glm::vec3(1.0f),
                     LitShadowSunIntensity, 10.0f, 0.0f, 0.7854f);
            return;
        }
        if (s.lit == TransparencyScenarioSpec::Lit::GiRoom) {
            // F16 ticket 16: ticket 18a's room (five opaque walls), three patches (blended unless gi-room-opaque; none with /bg=1), the sun.
            auto roomPlaced = [&](u32 mesh, glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material, std::vector<EntityID>& into) {
                const EntityID e = ecs.createEntity();
                TransformComponent transform;
                transform.position = position;
                transform.rotation = rotation;
                transform.scale = scale;
                transform.updateMatrix();
                ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
                MeshInstanceComponent mi;
                mi.meshHandle = mesh;
                mi.materialIndex = material;
                mi.setVisible(true);
                mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
                mi.setStatic(true);
                ecs.addComponent(e, MeshInstanceComponent(mi));
                into.push_back(e);
            };
            const MeshData cubeMesh = ProceduralMeshes::generateCube(0.5f);
            const u32 cube = scene.uploadMesh(cubeMesh.positions, cubeMesh.normals, cubeMesh.tangents, cubeMesh.uvs, cubeMesh.indices);
            const std::vector<ShadowCaster> walls = TransmissiveShadowValidation::roomCasters();
            std::array<u32, 5> wallMaterials{};
            for (size_t i = 0; i < kGiRoomWalls.size(); ++i) wallMaterials[i] = addLitMaterial(scene, kGiRoomWalls[i], walls[i].opaqueBase, 1.0f, 0.0f, 1.0f, false);
            for (size_t i = 0; i < kGiRoomWalls.size(); ++i) roomPlaced(cube, walls[i].glass.center, identity, walls[i].glass.scale, wallMaterials[i], lit_);
            const u32 patchMaterial = addLitMaterial(scene, "gi-room-patch", glm::vec3(GiRoomPatchAlbedo), s.litAlpha, 0.0f, 1.0f, s.litBlend);
            if (!s.bg) {
                // The quad's +Z normal goes to n, its edges along (cos phi, sin phi, 0) and +Z.
                const std::array<glm::vec3, 3> normals{glm::vec3(0.0f, -1.0f, 0.0f), glm::normalize(glm::vec3(-0.6f, -0.8f, 0.0f)),
                                                       glm::normalize(glm::vec3(0.6f, -0.8f, 0.0f))};
                const std::array<float, 3> xs{0.0f, -GiRoomPatchSpacing, GiRoomPatchSpacing};
                for (size_t i = 0; i < normals.size(); ++i) {
                    const glm::vec3 n = normals[i];
                    const glm::quat rotation = glm::angleAxis(std::atan2(n.x, -n.y), glm::vec3(0.0f, 0.0f, 1.0f)) *
                                               glm::angleAxis(glm::radians(90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
                    roomPlaced(mesh_, {xs[i], GiRoomPatchY, 0.0f}, rotation, {GiRoomPatchSide, GiRoomPatchSide, 1.0f}, patchMaterial,
                               s.litBlend ? blended_ : lit_);
                }
            }
            litLight(LightType::Directional, {0.0f, 0.0f, 0.0f}, orientLight(glm::normalize(glm::vec3(0.0f, 0.35f, 0.94f))), glm::vec3(1.0f),
                     GiRoomSunIntensity, 10.0f, 0.0f, 0.7854f);
            return;
        }
        if (s.lit == TransparencyScenarioSpec::Lit::Grid) {
            if (!s.bg) {
                const MeshData sphereMesh = ProceduralMeshes::generateSphere(MaterialValidation::SphereRadius, MaterialValidation::SphereSlices,
                                                                              MaterialValidation::SphereStacks);
                const u32 sphere = scene.uploadMesh(sphereMesh.positions, sphereMesh.normals, sphereMesh.tangents, sphereMesh.uvs, sphereMesh.indices);
                // F16 ticket 14b: lit-features omits columns 0 and 6 (specular-grid-sun's five columns sit at x = -2 .. 2); lit-textured
                // registers its checker (and, for /tt-twin=1, the inverted checker) after the four defaults and uses the default normal.
                // Column 0: offset LitTtOffset (one check), the inverted checker through a whole period for /tt-twin=1 (D10), plain for /tt-plain=1.
                const bool features = s.litMaterials == TransparencyScenarioSpec::LitMaterials::Features;
                const bool textured = s.litMaterials == TransparencyScenarioSpec::LitMaterials::Textured;
                u32 checker = INVALID_TEXTURE_INDEX, inverted = INVALID_TEXTURE_INDEX, baked = INVALID_TEXTURE_INDEX;
                if (textured) {
                    const std::vector<u8> plain = litChecker(false);
                    checker = textures.loadTextureFromMemory(plain.data(), LitCheckerSide, LitCheckerSide, 4, false);
                    if (s.litTtTwin) {
                        const std::vector<u8> swapped = litChecker(true);
                        inverted = textures.loadTextureFromMemory(swapped.data(), LitCheckerSide, LitCheckerSide, 4, false);
                    }
                    if (s.litXfTwin) { // D10: the checker pre-baked through the candidate's matrix
                        const std::vector<u8> bakedTexels = litXfTwinChecker();
                        baked = textures.loadTextureFromMemory(bakedTexels.data(), LitCheckerSide, LitCheckerSide, 4, false);
                    }
                }
                for (u32 row = 0; row < 5; ++row)
                    for (u32 column = 0; column < 7; ++column) {
                        if (features && (column == 0 || column == 6)) continue;
                        std::string name = "lit-sphere-";
                        name += std::to_string(row);
                        name += '-';
                        name += std::to_string(column);
                        const bool twinColumn = column == 0 && s.litTtTwin;
                        const float offset    = column != 0 || s.litTtPlain ? 0.0f
                                                : (s.litTtTwin ? TransparencyValidation::LitTtTwinPeriod : TransparencyValidation::LitTtOffset);
                        std::optional<UvTransform> transform;
                        if (column == 0 && s.litXfCandidate) transform = UvTransform{{LitXfCandidateOffset, 0.0f}, LitXfRotation, {LitXfScale, LitXfScale}};
                        else if (column == 0 && s.litXfTwin) transform = UvTransform{{0.0f, LitXfTwinOffsetV}, 0.0f, {1.0f, 1.0f}};
                        else if (offset != 0.0f) transform = UvTransform{{offset, 0.0f}, 0.0f, {1.0f, 1.0f}};
                        u32 material = 0;
                        if (features) material = addLitFeatureMaterial(scene, name, s.litAlpha, row, column - 1, s.litBlend);
                        else if (textured)
                            material = addLitTexturedMaterial(scene, name, s.litAlpha, row, column, s.litBlend,
                                                              twinColumn ? inverted : (column == 0 && s.litXfTwin ? baked : checker),
                                                              textures.getDefaultNormal(), transform);
                        else
                            material = addLitMaterial(scene, name, glm::vec3(0.8f, 0.35f, 0.15f), s.litAlpha, kLitMetallic[row],
                                                      kLitRoughness[column], s.litBlend);
                        litInstance(sphere, {-3.0f + float(column), float(row), 0.0f}, glm::vec3(1.0f), material, s.litBlend ? blended_ : lit_);
                    }
            }
            const u32 backPlane = addLitMaterial(scene, "lit-back-plane", glm::vec3(LitBackPlaneAlbedo), 1.0f, 0.0f, 1.0f, false);
            litInstance(mesh_, {0.0f, LitGridCameraY, LitBackPlaneZ}, {LitBackPlaneWidth, LitBackPlaneHeight, 1.0f}, backPlane, lit_);
            litLight(LightType::Directional, {0.0f, 0.0f, 0.0f}, orientLight(glm::normalize(glm::vec3(-0.8f, 0.35f, -0.3f))), glm::vec3(1.0f), 3.0f, 10.0f,
                     0.0f, 0.7854f);
            litLight(LightType::Point, {-2.0f, 2.0f, 3.0f}, identity, {1.0f, 0.8f, 0.6f}, 20.0f, 12.0f, 0.0f, 0.7854f);
            litLight(LightType::Point, {2.5f, 3.5f, 2.5f}, identity, {0.6f, 0.8f, 1.0f}, 20.0f, 12.0f, 0.0f, 0.7854f);
            litLight(LightType::Spot, {0.0f, 5.0f, 3.0f}, orientLight({0.0f, 3.0f, 3.0f}), glm::vec3(1.0f), 40.0f, 15.0f, glm::radians(20.0f),
                     glm::radians(30.0f));
        } else {
            const u32 pane = addLitMaterial(scene, "lit-pane", glm::vec3(LitPaneAlbedo), 1.0f, 0.0f, LitPaneRoughness, true);
            litInstance(mesh_, {0.0f, LitPaneY, 0.0f}, {LitPaneSide, LitPaneSide, 1.0f}, pane, blended_);
            for (u32 k = 0; k < s.litLights; ++k)
                litLight(LightType::Point, {(k % 2 == 1 ? -1.0f : 1.0f) * 0.3f * float(k + 1), LitPaneY, 1.0f}, identity,
                         {kLitHue[k][0], kLitHue[k][1], kLitHue[k][2]}, LitLimitIntensity, LitLimitRange, 0.0f, 0.7854f);
        }
        return;
    }
    if (!s.cost.empty()) {
        // F16 ticket 45: the cost rigs.  The room (floor, back wall, left and right wall in backdrop_), unless /bg=1 the feature (panes in
        // blended_, the glass pane or the 16 emitters in lit_), then the sun (a light entity takes no SceneStore slot).
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
        const u32 room = addLitMaterial(scene, "cost-room", glm::vec3(CostRoomAlbedo), 1.0f, 0.0f, CostRoomRoughness, false);
        const float depth = CostFloorNearZ - BackdropZ;
        const float midZ  = 0.5f * (BackdropZ + CostFloorNearZ);
        const float wallY = 0.5f * CostWallHeight;
        backdrop_.reserve(4);
        backdrop_.push_back(instance({0.0f, 0.0f, midZ}, up, {2.0f * CostRoomHalfWidth, depth, 1.0f}, room));
        backdrop_.push_back(instance({0.0f, wallY, BackdropZ}, identity, {2.0f * CostRoomHalfWidth, CostWallHeight, 1.0f}, room));
        backdrop_.push_back(instance({-CostRoomHalfWidth, wallY, midZ}, glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 1.0f, 0.0f)),
                                     {depth, CostWallHeight, 1.0f}, room));
        backdrop_.push_back(instance({CostRoomHalfWidth, wallY, midZ}, glm::angleAxis(glm::radians(-90.0f), glm::vec3(0.0f, 1.0f, 0.0f)),
                                     {depth, CostWallHeight, 1.0f}, room));
        if (!s.bg) {
            const std::span<const CostRect> rects = costPaneRects(s.cost);
            if (!rects.empty()) {
                const u32 pane = addLitMaterial(scene, "cost-pane", glm::vec3(CostPaneAlbedo), CostPaneAlpha, 0.0f, CostPaneRoughness, true);
                for (const CostRect& rect : rects) {
                    const WorldRect r = costQuadRect(rect.x0, rect.y0, rect.x1, rect.y1, rect.distance);
                    blended_.push_back(instance(r.centre, identity, {r.size.x, r.size.y, 1.0f}, pane));
                }
            }
            if (s.cost == CostGlassPane) {
                // A mesh of its own at world size (object scale 1, so thickness_w = thickness x 1).
                const WorldRect r = costQuadRect(kCostGlass.x0, kCostGlass.y0, kCostGlass.x1, kCostGlass.y1, kCostGlass.distance);
                MeshData glass = unitQuad();
                for (glm::vec3& p : glass.positions) p = glm::vec3(p.x * r.size.x, p.y * r.size.y, 0.0f);
                const u32 glassMesh = scene.uploadMesh(glass.positions, glass.normals, glass.tangents, glass.uvs, glass.indices);
                const EntityID e = ecs.createEntity();
                TransformComponent transform;
                transform.position = r.centre;
                transform.rotation = identity;
                transform.scale    = glm::vec3(1.0f);
                transform.updateMatrix();
                ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
                MeshInstanceComponent mi;
                mi.meshHandle    = glassMesh;
                mi.materialIndex = addCostGlass(scene, s.costVolume);
                mi.setVisible(true);
                mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
                mi.setStatic(true);
                ecs.addComponent(e, MeshInstanceComponent(mi));
                lit_.push_back(e);
            }
            if (s.cost == CostParticles) {
                for (const ParticleRigEmitter& emitter : costEmitters(s.costBigPool)) {
                    const EntityID e = ecs.createEntity();
                    TransformComponent transform;
                    transform.position = emitter.position;
                    transform.rotation = emitter.rotation;
                    transform.updateMatrix();
                    ecs.addComponent(e, TransformComponent(transform));
                    ecs.addComponent(e, ParticleEmitterComponent(emitter.component));
                    lit_.push_back(e);
                }
            }
        }
        sun_ = ecs.createEntity();
        TransformComponent sunTransform;
        sunTransform.rotation = orientLight(glm::vec3(CostSunX, CostSunY, CostSunZ));
        sunTransform.updateMatrix();
        ecs.addComponent(sun_, TransformComponent(sunTransform));
        LightComponent sun;
        sun.type      = LightType::Directional;
        sun.color     = glm::vec3(1.0f);
        sun.intensity = CostSunIrradiance;
        ecs.addComponent(sun_, LightComponent(sun));
        return;
    }
    if (!s.activation.empty()) {
        // F16 ticket 22: the activation rigs.  20 opaque lit spheres (row 0..3, column 0..4), the declared unused BLEND material, the pane
        // (an entity material that update() flips) or the tiny quad, then the sun (a light entity takes no SceneStore slot).
        const MeshData sphereMesh = ProceduralMeshes::generateSphere(ActivationSphereRadius, ActivationSphereSlices, ActivationSphereStacks);
        const u32 sphere = scene.uploadMesh(sphereMesh.positions, sphereMesh.normals, sphereMesh.tangents, sphereMesh.uvs, sphereMesh.indices);
        const u32 sphereMaterial = addLitMaterial(scene, "activation-sphere", glm::vec3(ActivationSphereBase), 1.0f, 0.0f, ActivationSphereRoughness, false);
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        spheres_.reserve(static_cast<size_t>(ActivationColumns) * ActivationRows);
        for (u32 row = 0; row < ActivationRows; ++row)
            for (u32 column = 0; column < ActivationColumns; ++column) {
                const EntityID e = ecs.createEntity();
                TransformComponent transform;
                transform.position = {ActivationGridX0 + float(column) * ActivationSpacing, ActivationGridY0 + float(row) * ActivationSpacing, ActivationSphereZ};
                transform.rotation = identity;
                transform.scale    = glm::vec3(1.0f);
                transform.updateMatrix();
                ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
                MeshInstanceComponent mi;
                mi.meshHandle    = sphere;
                mi.materialIndex = sphereMaterial;
                mi.setVisible(true);
                mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
                mi.setStatic(true);
                ecs.addComponent(e, MeshInstanceComponent(mi));
                spheres_.push_back(e);
            }
        if (s.activationGrow) { // F16 closure (OIT5, second review 1(e)): the small opaque spheres, each with its entity material
            growMesh_ = sphere;
            grow_.reserve(static_cast<size_t>(ActivationGrowColumns) * ActivationGrowRows);
            for (u32 i = 0; i < ActivationGrowColumns * ActivationGrowRows; ++i) grow_.push_back(spawnGrowSphere(ecs, i, false));
        }
        if (s.declared)
            addLitMaterial(scene, "activation-declared", glm::vec3(ActivationPaneR, ActivationPaneG, ActivationPaneB), ActivationPaneAlpha, 0.0f,
                           ActivationPaneRoughness, true); // never referenced
        if (s.activation == ActivationToggle && s.state != "absent") {
            pane_ = instance({0.0f, ActivationCameraY, 0.0f}, identity, {ActivationPaneWidth, ActivationPaneHeight, 1.0f}, 0);
            MaterialComponent material;
            material.baseColorFactor = glm::vec4(ActivationPaneR, ActivationPaneG, ActivationPaneB, ActivationPaneAlpha);
            material.metallicFactor  = 0.0f;
            material.roughnessFactor = ActivationPaneRoughness;
            material.doubleSided     = false;
            material.blend           = s.state == "blend";
            material.extension       = nullptr;
            ecs.addComponent(pane_, std::move(material));
        }
        if (s.activation == TinyQuad && !s.bg) {
            const u32 quadMaterial = addLibraryMaterial(scene, "tiny-quad", glm::vec3(ActivationPaneR, ActivationPaneG, ActivationPaneB), ActivationPaneAlpha, false, true);
            quad_ = instance({0.0f, ActivationCameraY, 0.0f}, identity, {TinyQuadSize, TinyQuadSize, 1.0f}, quadMaterial);
        }
        sun_ = ecs.createEntity();
        TransformComponent sunTransform;
        sunTransform.rotation = orientLight(glm::vec3(ActivationSunX, ActivationSunY, ActivationSunZ));
        sunTransform.updateMatrix();
        ecs.addComponent(sun_, TransformComponent(sunTransform));
        LightComponent sun;
        sun.type      = LightType::Directional;
        sun.color     = glm::vec3(1.0f);
        sun.intensity = ActivationSunIrradiance;
        ecs.addComponent(sun_, LightComponent(sun));
        return;
    }
    if (s.cull != TransparencyScenarioSpec::Cull::None) {
        // F16 ticket 19: the cull rigs.  The floor and the wall first, then (not with /bg=1) the primitives in the ticket's order and, for
        // cull-lit-*, the sun and the point light (a light entity takes no SceneStore slot).
        auto place = [&](u32 mesh, glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material, std::vector<EntityID>& into) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = rotation;
            transform.scale    = scale;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
            MeshInstanceComponent mi;
            mi.meshHandle    = mesh;
            mi.materialIndex = material;
            mi.setVisible(true);
            mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
            mi.setStatic(true);
            ecs.addComponent(e, MeshInstanceComponent(mi));
            into.push_back(e);
        };
        auto light = [&](LightType type, glm::vec3 position, glm::quat rotation, float intensity, float range) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = rotation;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform));
            LightComponent component;
            component.type      = type;
            component.color     = glm::vec3(1.0f);
            component.intensity = intensity;
            component.range     = range;
            ecs.addComponent(e, LightComponent(component));
            cullScenery_.push_back(e);
        };
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        const glm::quat up   = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
        const glm::quat away = glm::angleAxis(glm::pi<float>(), glm::vec3(0.0f, 1.0f, 0.0f));    // the unit quad facing -Z
        auto placeQuad = [&](const CullQuad& q, u32 material) {
            place(mesh_, q.centre, q.facesCamera ? identity : away, {q.mirrored ? -q.side : q.side, q.side, 1.0f}, material, cullPrimitives_);
        };
        const bool lit = s.cull == TransparencyScenarioSpec::Cull::Lit;
        const u32 floorMaterial = lit ? addLitMaterial(scene, "cull-floor", glm::vec3(CullFloorColour), 1.0f, 0.0f, 1.0f, false)
                                      : addLibraryMaterial(scene, "cull-floor", glm::vec3(CullFloorColour), 1.0f, false, false);
        const u32 wallMaterial  = lit ? addLitMaterial(scene, "cull-wall", glm::vec3(CullWallColour), 1.0f, 0.0f, 1.0f, false)
                                      : addLibraryMaterial(scene, "cull-wall", glm::vec3(CullWallColour), 1.0f, false, false);
        place(mesh_, {0.0f, 0.0f, 0.0f}, up, {CullFloorSide, CullFloorSide, 1.0f}, floorMaterial, cullScenery_);
        place(mesh_, {0.0f, 0.5f * CullWallHeight, CullWallZ}, identity, {CullWallWidth, CullWallHeight, 1.0f}, wallMaterial, cullScenery_);
        if (s.bg) return;
        if (s.cull == TransparencyScenarioSpec::Cull::Classes) {
            const std::array<CullQuad, 8> quads = cullClassQuads();
            q5Double_   = addPaneMaterial(scene, "cull-q5", quads[4].colour, CullAlpha, true);
            q5Single_   = addPaneMaterial(scene, "cull-q5-single", quads[4].colour, CullAlpha, false);
            cullToggle_ = s.cullToggle;
            const MeshData cubeMesh = ProceduralMeshes::generateCube(0.5f);
            const u32 cube = scene.uploadMesh(cubeMesh.positions, cubeMesh.normals, cubeMesh.tangents, cubeMesh.uvs, cubeMesh.indices);
            for (u32 k = 0; k < 8; ++k) {
                if (k == 6) { // the cube between Q6 and Q7
                    const glm::quat tilt = glm::angleAxis(glm::radians(CullCubeYaw), glm::vec3(0.0f, 1.0f, 0.0f)) *
                                           glm::angleAxis(glm::radians(CullCubePitch), glm::vec3(1.0f, 0.0f, 0.0f));
                    place(cube, {0.0f, CullCubeY, 0.0f}, tilt, glm::vec3(1.0f),
                          addPaneMaterial(scene, "cull-cube", glm::vec3(CullCubeColour), CullAlpha, true), cullPrimitives_);
                }
                std::string name = "cull-q";
                name += std::to_string(k + 1);
                const u32 material = k == 4 ? (s.cullQ5Single ? q5Single_ : q5Double_)
                                            : addPaneMaterial(scene, name, quads[k].colour, CullAlpha, quads[k].doubleSided);
                placeQuad(quads[k], material);
            }
            return;
        }
        if (s.cull == TransparencyScenarioSpec::Cull::Mixed) {
            const std::array<CullQuad, 6> quads = cullMixedQuads();
            for (u32 k = 0; k < 6; ++k) {
                std::string name = "cull-m";
                name += std::to_string(k);
                placeQuad(quads[k], addPaneMaterial(scene, name, quads[k].colour, CullAlpha, quads[k].doubleSided));
            }
            return;
        }
        const std::vector<u8> texels = cullNormalTexels();
        const u32 normal = s.cullNormalTex ? textures.loadTextureFromMemory(texels.data(), CullNormalSide, CullNormalSide, 4, false)
                                           : INVALID_TEXTURE_INDEX;
        const u32 single   = addCullLitMaterial(scene, "cull-lit-single", false, s.cullLitBlend, normal);
        const u32 twoSided = addCullLitMaterial(scene, "cull-lit-double", true, s.cullLitBlend, normal);
        place(mesh_, {-2.0f, CullQuadY, 0.0f}, identity, {CullLitSide, CullLitSide, 1.0f}, single, cullPrimitives_);
        place(mesh_, {0.0f, CullQuadY, 0.0f}, identity, {-CullLitSide, CullLitSide, 1.0f}, single, cullPrimitives_);
        place(mesh_, {2.0f, CullQuadY, 0.0f}, away, {CullLitSide, CullLitSide, 1.0f}, twoSided, cullPrimitives_);
        light(LightType::Directional, {0.0f, 0.0f, 0.0f}, orientLight(glm::vec3(CullLitSunX, CullLitSunY, CullLitSunZ)), CullLitSunIrradiance, 10.0f);
        light(LightType::Point, {CullLitPointX, CullLitPointY, CullLitPointZ}, identity, CullLitPointIntensity, CullLitPointRange);
        return;
    }
    // Opaque backdrop: 44 x 24 cells of 0.4 m centred on (0, 1) at z = -3, two checker colours (unlit; lit with /light=1).
    const u32 materialA = addLibraryMaterial(scene, "oit-backdrop-a", backdropColour(0, 0), 1.0f, s.light, false);
    const u32 materialB = addLibraryMaterial(scene, "oit-backdrop-b", backdropColour(1, 0), 1.0f, s.light, false);
    const float x0 = -0.5f * CellSize * float(CheckerColumns), y0 = CameraY - 0.5f * CellSize * float(CheckerRows);
    for (int row = 0; row < CheckerRows; ++row)
        for (int column = 0; column < CheckerColumns; ++column)
            backdrop_.push_back(instance({x0 + (float(column) + 0.5f) * CellSize, y0 + (float(row) + 0.5f) * CellSize, BackdropZ}, glm::quat(1, 0, 0, 0),
                                         {CellSize, CellSize, 1.0f}, (row + column) % 2 == 0 ? materialA : materialB));

    auto placeQuad = [&](const TransparencyQuad& q, u32 material) {
        const WorldRect r = quadWorldRect(q);
        return instance(r.centre, glm::quat(1, 0, 0, 0), {r.size.x, r.size.y, 1.0f}, material);
    };
    if (s.occluder) {
        const TransparencyQuad q = occluderQuad();
        occluder_ = placeQuad(q, addLibraryMaterial(scene, "oit-occluder", q.colour, q.alpha, s.light, false));
    }
    if (s.partialRender) {
        // F16 ticket 12: P_far, the bursts (ONE grid mesh, identical transforms: equal sort keys, ties by slot), P_near, created in
        // that order (the submission order after ticket 11's sort); /bg=1 creates none of them.
        listing_ = listing(s);
        if (s.partialFar) {
            const TransparencyQuad q = partialFarQuad();
            blended_.push_back(placeQuad(q, addLibraryMaterial(scene, "oit-partial-far", q.colour, q.alpha, false, true)));
        }
        if (s.partialBursts > 0) {
            const MeshData grid   = burstGrid();
            const u32 gridMesh    = scene.uploadMesh(grid.positions, grid.normals, grid.tangents, grid.uvs, grid.indices);
            const TransparencyQuad q = partialBurstQuad();
            const u32 material    = addLibraryMaterial(scene, "oit-partial-burst", q.colour, q.alpha, false, true);
            const WorldRect r     = quadWorldRect(q);
            for (u32 k = 0; k < s.partialBursts; ++k) {
                const EntityID e = ecs.createEntity();
                TransformComponent transform;
                transform.position = r.centre;
                transform.scale    = {r.size.x, r.size.y, 1.0f};
                transform.updateMatrix();
                ecs.addComponent(e, TransformComponent(transform)); // trivially copyable: addComponent takes an rvalue, a copy is the move
                MeshInstanceComponent mi;
                mi.meshHandle    = gridMesh;
                mi.materialIndex = material;
                mi.setVisible(true);
                mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
                mi.setStatic(true);
                ecs.addComponent(e, MeshInstanceComponent(mi));
                blended_.push_back(e);
            }
        }
        if (s.partialNear) {
            const TransparencyQuad q = partialNearQuad();
            blended_.push_back(placeQuad(q, addLibraryMaterial(scene, "oit-partial-near", q.colour, q.alpha, false, true)));
        }
        if (s.partialParticles) {
            // F16 ticket 33b: the particles-cap rig -- 31a's particles-budget emitter, created after every instance (an emitter entity takes
            // no SceneStore slot); teardown destroys lit_ (every entity outside blended_).
            const ParticleRigEmitter budget = ParticleValidation::spec("particles-budget").emitters.at(0);
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = budget.position;
            transform.rotation = budget.rotation;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform));
            ecs.addComponent(e, ParticleEmitterComponent(budget.component));
            lit_.push_back(e);
        }
        return;
    }

    // Blended primitives: one library material per plane or quad, created in the order of the listing, instantiated in the
    // creation order of --debug-oit-order (one shared mesh and one bucket: the slot order, the tie order of ticket 11's sort).
    listing_ = listing(s);
    const std::vector<TransparencyQuad> quads = s.latticeQuads ? latticeQuads(s.quads) : generateQuads(QuadSeed); // F16 ticket 11: /n=N
    const std::vector<TransparencyPlane> table = planeTable();
    std::vector<u32> planeMaterial(8, ~0u), quadMaterial(std::max(QuadCount, s.quads), ~0u); // F16 ticket 11: one per lattice quad
    for (const u32 index : listing_) {
        if (s.quads == 0) {
            if (planeMaterial[index] == ~0u) {
                const TransparencyPlane& p = table[index];
                planeMaterial[index] = addLibraryMaterial(scene, "oit-plane-" + std::to_string(index), s.light ? p.colour * LitColourScale : p.colour, p.alpha, s.light, true);
            }
        } else if (quadMaterial[index] == ~0u) {
            const TransparencyQuad& q = quads[index];
            quadMaterial[index] = addLibraryMaterial(scene, "oit-quad-" + std::to_string(index), s.absorbers ? glm::vec3(0.0f) : q.colour, q.alpha, s.light, true);
        }
    }
    std::vector<u32> created;
    for (const u32 position : creationOrder(static_cast<u32>(listing_.size()), order_)) {
        const u32 index = listing_[position];
        created.push_back(index);
        if (s.quads == 0) {
            const TransparencyPlane& p = table[index];
            const float edge = 2.0f * s.planeHalfExtent;
            blended_.push_back(instance({0.0f, CameraY, 0.0f}, planeRotation(p), {edge, edge, 1.0f}, planeMaterial[index]));
        } else {
            blended_.push_back(placeQuad(quads[index], quadMaterial[index]));
        }
    }
    listing_ = std::move(created);

    // The lit variant's point light is created after every instance (a light entity takes no SceneStore slot).
    for (const MaterialPointLight& point : s.pointLights) {
        light_ = ecs.createEntity();
        TransformComponent transform;
        transform.position = point.position;
        transform.updateMatrix();
        ecs.addComponent(light_, TransformComponent(transform));
        LightComponent light;
        light.type = LightType::Point;
        light.color = glm::vec3(1.0f);
        light.intensity = point.intensity;
        light.range = point.range;
        ecs.addComponent(light_, LightComponent(light));
    }
}

void TransparencyValidation::update(float, ECS& ecs) {
    // F16 ticket 19: cull-classes/toggle=1 swaps Q5's library material (double-sided <-> its single-sided twin) every CullToggleEvery
    // updates (the schedule N, 2N, ...), through mutable ECS access; no --material-toggle-every.
    if (cullToggle_) {
        if (++updates_ % CullToggleEvery != 0) return;
        MeshInstanceComponent& mi = ecs.getComponent<MeshInstanceComponent>(cullPrimitives_.at(4)); // mutable access marks the change
        mi.materialIndex          = mi.materialIndex == q5Double_ ? q5Single_ : q5Double_;
        toggleEvent_              = true;
        return;
    }
    // F16 closure (OIT5, second review 1(e)): activation-toggle/grow=1 -- update N blends the pane, 2N destroys the small spheres, 2N + 1
    // spawns them blended (recycled ids, slots and material records); nothing after.
    if (toggleEvery_ != 0 && pane_ != INVALID_ENTITY && growMesh_ != ~0u) {
        ++updates_;
        if (updates_ == toggleEvery_) {
            ecs.getComponent<MaterialComponent>(pane_).blend = true; // mutable access marks the change
            toggleEvent_ = true;
        } else if (updates_ == 2u * toggleEvery_) {
            for (EntityID e : grow_) ecs.destroyEntity(e);
            toggleEvent_ = true;
        } else if (updates_ == 2u * toggleEvery_ + 1u) {
            for (u32 i = 0; i < grow_.size(); ++i) grow_[i] = spawnGrowSphere(ecs, i, true);
            toggleEvent_ = true;
        }
        return;
    }
    // F16 ticket 22: activation-toggle flips the pane's entity material every toggleEvery updates (MaterialValidation's schedule: N, 2N, ...).
    // F16.46 (WP EXCL review): a flip due while a gated BLEND edit is still held (observeBlendGate's count after the previous sync)
    // waits for its apply (testbench/toggle_schedule.h).
    if (toggleEvery_ != 0 && pane_ != INVALID_ENTITY) {
        if (!paneSchedule_.update(observedHeld_ > 0u)) return;
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(pane_); // mutable access marks the change
        m.blend              = !m.blend;
        toggleEvent_         = true;
        return;
    }
    // F16 ticket 27b: ras-volume-toggle flips slab 0's entity material every toggleEvery updates (MaterialValidation's schedule: N, 2N, ...).
    if (toggleEvery_ != 0 && toggleSlab_ != INVALID_ENTITY) {
        if (++updates_ % toggleEvery_ != 0) return;
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(toggleSlab_); // mutable access marks the change
        m.blend              = !m.blend;
        toggleEvent_         = true;
        return;
    }
    // F16 ticket 24: route-toggle flips the pane's entity material every toggleEvery updates (MaterialValidation's schedule: N, 2N, ...).
    if (toggleEvery_ == 0 || route_.empty() || spec(scenario_).route != RouteToggle) return;
    if (const std::string_view kind = spec(scenario_).routeHold; !kind.empty()) {
        // F16 R7 residual review: one routed delta at update N, then observed (the held count the engine reports after the previous
        // frame's sync) until it is applied; bounded like late=1.
        ++updates_;
        if (updates_ == toggleEvery_) {
            holdRoutedAtEdit_ = observedRouted_; // R7 residual review N1: the route before the edit (the previous frame's sync)
            holdUnionAtEdit_  = observedUnion_;  // F16.46 review round 3 (L1): the union before the edit
            applyRouteHoldEdit(ecs, kind);
            toggleEvent_  = true;
            lateAddFrame_ = observedFrame_;
            lateAwaiting_ = true;
            return;
        }
        if (!lateAwaiting_) return;
        if (observedHeld_ > 0u) {
            ++lateHeldObserved_;
            // R7 residual review N1: no part of a held delta moves the route (SceneStore::setMaterial's keepForm, the held placements).
            ++holdRouteChecks_;
            if (observedRouted_ != holdRoutedAtEdit_ && !holdRouteMoved_) {
                std::printf("ROUTE-HOLD FAIL %.*s the route moved while held: routed instances %u at frame %llu (%u before the edit)\n",
                            static_cast<int>(kind.size()), kind.data(), observedRouted_, static_cast<unsigned long long>(observedFrame_),
                            holdRoutedAtEdit_);
                std::fflush(stdout);
                holdRouteMoved_ = true;
            }
            // R7 final review 2: nb-liquid-rebuild -- a run-time rebuild at the first update that observes the delta held (the unused
            // route-hold-volume's double-sided flag flipped, nb-rebuild's edit); the route checks after it count.
            if (holdRebuildFrame_ != 0u && observedFrame_ > holdRebuildFrame_) ++holdChecksAfterRebuild_;
            if (kind == "nb-liquid-rebuild" && holdRebuildFrame_ == 0u) {
                flipHoldVolumeSides();
                holdRebuildFrame_ = observedFrame_;
                toggleEvent_      = true;
                std::printf("ROUTE-HOLD %.*s rebuild at frame %llu\n", static_cast<int>(kind.size()), kind.data(),
                            static_cast<unsigned long long>(observedFrame_));
                std::fflush(stdout);
            }
            if (updates_ >= toggleEvery_ + lateBound_ && !lateFailed_) {
                std::printf("ROUTE-HOLD FAIL %.*s add-frame %llu still held at frame %llu (bound %u frames)\n", static_cast<int>(kind.size()),
                            kind.data(), static_cast<unsigned long long>(lateAddFrame_), static_cast<unsigned long long>(observedFrame_), lateBound_);
                std::fflush(stdout);
                lateFailed_   = true;
                lateAwaiting_ = false;
            }
            return;
        }
        lateAwaiting_ = false;
        std::printf("ROUTE-HOLD %.*s add-frame %llu applied-frame %llu held-observed %u\n", static_cast<int>(kind.size()), kind.data(),
                    static_cast<unsigned long long>(lateAddFrame_), static_cast<unsigned long long>(observedFrame_ - 1u), lateHeldObserved_);
        std::printf("ROUTE-HOLD %.*s routed-at-edit %u held-checks %u moved %u\n", static_cast<int>(kind.size()), kind.data(), holdRoutedAtEdit_,
                    holdRouteChecks_, holdRouteMoved_ ? 1u : 0u);
        // F16.46 (WP UNION) review round 3 (L1): the pipeline feature union before the edit and after the sync that applied it (the
        // --transparency off rig: the non-BLEND part of the edit applies on the edit frame).
        std::printf("ROUTE-HOLD %.*s union-at-edit 0x%08x union-at-apply 0x%08x\n", static_cast<int>(kind.size()), kind.data(), holdUnionAtEdit_,
                    observedUnion_);
        if (kind == "nb-liquid-rebuild")
            std::printf("ROUTE-HOLD %.*s rebuild-frame %llu checks-after-rebuild %u\n", static_cast<int>(kind.size()), kind.data(),
                        static_cast<unsigned long long>(holdRebuildFrame_), holdChecksAfterRebuild_);
        std::fflush(stdout);
        return;
    }
    if (spec(scenario_).routeLate) { // F16 R7 (second closing review, item 1): one BLEND add, one un-routing edit, nothing after
        ++updates_;
        const auto unroute = [&] {
            ecs.destroyEntity(route_[1]); // the slab and the sphere: removing the routed instances is never held
            ecs.destroyEntity(route_[2]);
            route_.resize(1);
            toggleEvent_ = true;
        };
        if (spec(scenario_).routeLateDeclared) { // the reference: no add, the un-routing edit one update after the add's update
            if (updates_ == toggleEvery_ + 1u && route_.size() == 3u) {
                unroute();
                std::printf("ROUTE-LATE declared unroute-frame %llu\n", static_cast<unsigned long long>(observedFrame_));
                std::fflush(stdout);
            }
            return;
        }
        if (updates_ == toggleEvery_) {
            ecs.getComponent<MaterialComponent>(route_[0]).blend = true; // the pane (mutable access marks the change)
            toggleEvent_  = true;
            lateAddFrame_ = observedFrame_;
            lateAwaiting_ = true;
            return;
        }
        // Third closing review, item 1: the un-routing edit only once the add has been APPLIED (the held count the engine reports
        // after the previous frame's sync is 0 again), so the run proves the gate's hold: the add's sync is the frame before this one.
        // Bounded: an add still held LateApplyBound updates later is a failure (a non-allowlisted line), and nothing is un-routed.
        if (!lateAwaiting_ || route_.size() != 3u) return;
        if (observedHeld_ > 0u) {
            ++lateHeldObserved_;
            if (updates_ >= toggleEvery_ + lateBound_ && !lateFailed_) {
                std::printf("ROUTE-LATE FAIL add-frame %llu still held at frame %llu (bound %u frames)\n",
                            static_cast<unsigned long long>(lateAddFrame_), static_cast<unsigned long long>(observedFrame_), lateBound_);
                std::fflush(stdout);
                lateFailed_   = true;
                lateAwaiting_ = false;
            }
            return;
        }
        unroute();
        lateAwaiting_ = false;
        std::printf("ROUTE-LATE add-frame %llu applied-frame %llu unroute-frame %llu held-observed %u\n",
                    static_cast<unsigned long long>(lateAddFrame_), static_cast<unsigned long long>(observedFrame_ - 1u),
                    static_cast<unsigned long long>(observedFrame_), lateHeldObserved_);
        std::fflush(stdout);
        return;
    }
    if (++updates_ % toggleEvery_ != 0) return;
    MaterialComponent& m = ecs.getComponent<MaterialComponent>(route_[0]); // mutable access marks the change
    if (spec(scenario_).routeStrip) std::swap(m.extension, routeStripped_); // F16 R7 (second review): the extension removed / restored
    else m.blend = !m.blend;
    toggleEvent_         = true;
}

void TransparencyValidation::applyRouteHoldEdit(ECS& ecs, std::string_view kind) {
    // F16 R7 residual review: route-toggle/hold=K's delta (header comment).  Library edits go through GpuScene::setMaterialDescription
    // (SceneStore re-derives the library on the next sync); entity edits through mutable ECS access.
    const auto slabEdit = [&](bool doubleSided, float thickness, bool sceneDepth) {
        MaterialDescription d = routeDescription(doubleSided, true, 1.0f, true, thickness);
        if (sceneDepth && d.volume) d.volume->thicknessSource = ThicknessSource::SceneDepth;
        if (!holdScene_ || !holdScene_->setMaterialDescription(holdSlabMaterial_, d)) throw std::logic_error("route-toggle/hold: the slab edit failed");
    };
    const auto sphereEntity = [&](u32 material) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.position = {0.0f, RouteMixedPaneY, 0.0f};
        transform.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        transform.scale    = glm::vec3(1.0f);
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform));
        MeshInstanceComponent mi;
        mi.meshHandle    = holdSphereMesh_;
        mi.materialIndex = material;
        mi.setVisible(true);
        mi.setCastsShadows(true);
        mi.setStatic(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        route_.push_back(e); // destroyed by teardown
        return e;
    };
    if (kind == "trans" || kind == "trans-new") slabEdit(false, 0.0f, false); // review round 2 (D2): trans-new, the same edit
    else if (kind == "liquid") slabEdit(false, RouteSlabThickness, true);
    else if (kind == "rebuild") slabEdit(true, 0.0f, false); // the double-sided flip changes the slab's cull class: a SceneStore rebuild
    else if (kind == "thick") {
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(route_[0]); // mutable access marks the change
        MaterialDescription d = routeDescription(true, false, 1.0f, true, RouteSlabThickness);
        d.volume->thicknessSource = ThicknessSource::SceneDepth;
        m.extension = std::make_shared<MaterialDescription>(std::move(d));
    } else if (kind == "spawn") sphereEntity(holdGlassMaterial_);
    else if (kind == "own") {
        const EntityID e = sphereEntity(0u);
        MaterialComponent material;
        material.baseColorFactor = glm::vec4(RouteBaseR, RouteBaseG, RouteBaseB, RouteMixedAlpha);
        material.metallicFactor  = 0.0f;
        material.roughnessFactor = 0.0f;
        material.doubleSided     = true;
        material.blend           = true;
        material.extension       = std::make_shared<MaterialDescription>(routeDescription(true, true, RouteMixedAlpha, true, 0.0f));
        ecs.addComponent(e, std::move(material));
    } else if (kind == "move") {
        ecs.getComponent<MeshInstanceComponent>(route_[2]).materialIndex = holdGlassMaterial_; // the sphere (mutable access marks the change)
    } else if (kind == "sheen" || kind == "sheen-new" || kind == "shrink") {
        // F16.46 (WP UNION): shrink -- first the unused carrier loses its SHEEN (an opaque library edit, never held: the union shrinks at
        // this sync), then sheen's pane edit, held, whose release brings SHEEN back.  The frames between serve the smaller union.
        if (kind == "shrink") {
            if (!holdScene_ || holdCarrierMaterial_ == ~0u ||
                !holdScene_->setMaterialDescription(holdCarrierMaterial_, routeDescription(false, false, 1.0f, false, 0.0f)))
                throw std::logic_error("route-toggle/hold=shrink: the carrier edit failed");
        }
        // R7 residual review 1: the pane's entity material becomes blended with a lobe bit it lacks (SHEEN): a new BLEND record that adds
        // a routed form, held whole by whichever half is closed (sheen: the bit is in the union through route-hold-carrier; sheen-new:
        // new to the union, the diagnostic of a union change at the apply).
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(route_[0]); // mutable access marks the change
        MaterialDescription d = routeDescription(true, true, 1.0f, true, 0.0f);
        routeHoldSheen(d);
        m.blend     = true;
        m.extension = std::make_shared<MaterialDescription>(std::move(d));
    } else if (kind == "tt" || kind == "tt-new") { // F16.46 (WP UNION): tt-new -- the same edit, the marker new to the union
        // R7 residual review 3: the slab's library material gains transmission (routed: it is blended) and per-slot texture transforms
        // (the record's MATERIAL_FLAG_TEXTURE_TRANSFORM; the union's marker comes from route-hold-carrier).
        MaterialDescription d = routeDescription(false, true, 1.0f, true, 0.0f);
        routeHoldTextureTransforms(d, holdTexture_);
        if (!holdScene_ || !holdScene_->setMaterialDescription(holdSlabMaterial_, d)) throw std::logic_error("route-toggle/hold=tt: the slab edit failed");
    } else if (kind == "nb-spawn") {
        sphereEntity(holdSlabMaterial_); // R7 residual review 2: a sphere of the routed liquid already drawn
    } else if (kind == "nb-glass") {
        // R7 residual review N1: the drawn liquid becomes blended glass -- Blend, the same transmission and volume, the thickness a hint
        // (no scene thickness): routed before and after with the same feature bits, so the edit adds no routed form; only BLEND is new.
        slabEdit(false, RouteSlabThickness, false);
    } else if (kind == "nb-rebuild") {
        flipHoldVolumeSides(); // R7 residual review 2: a run-time SceneStore rebuild that changes no drawn record
    } else if (kind == "nb-liquid-rebuild") {
        // R7 final review 2: the drawn liquid becomes a plain blended material (no transmission: unrouted once applied) -- held whole by
        // N1 (its drawn record is routed); update() then forces a rebuild while it is held.
        MaterialDescription d = routeDescription(false, true, 1.0f, false, 0.0f);
        if (!holdScene_ || !holdScene_->setMaterialDescription(holdSlabMaterial_, d)) throw std::logic_error("route-toggle/hold=nb-liquid-rebuild: the edit failed");
    } else {
        throw std::logic_error("route-toggle/hold: unknown kind");
    }
    std::printf("ROUTE-HOLD %.*s edit at frame %llu\n", static_cast<int>(kind.size()), kind.data(), static_cast<unsigned long long>(observedFrame_));
    std::fflush(stdout);
}

void TransparencyValidation::flipHoldVolumeSides() {
    // R7 residual review 2 (nb-rebuild) and final review 2 (nb-liquid-rebuild): the unused route-hold-volume's double-sided flag flipped:
    // a run-time SceneStore rebuild (GpuScene's material edit flips a cull class) that changes no drawn record.
    MaterialDescription d = holdScene_ ? holdScene_->materialDescriptions()[holdVolumeMaterial_] : MaterialDescription{};
    d.base.doubleSided = !d.base.doubleSided;
    if (!holdScene_ || !holdScene_->setMaterialDescription(holdVolumeMaterial_, d)) throw std::logic_error("route-toggle/hold: the volume flip failed");
}

EntityID TransparencyValidation::spawnGrowSphere(ECS& ecs, u32 index, bool blend) {
    // F16 closure (OIT5, second review 1(e)): small sphere `index` of activation-toggle/grow=1 (row by row), its own entity material.
    const EntityID e = ecs.createEntity();
    TransformComponent transform;
    transform.position = {ActivationGrowX0 + float(index % ActivationGrowColumns) * ActivationGrowSpacing,
                          ActivationGrowY0 + float(index / ActivationGrowColumns) * ActivationGrowSpacing, ActivationGrowZ};
    transform.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    transform.scale    = glm::vec3(ActivationGrowScale);
    transform.updateMatrix();
    ecs.addComponent(e, TransformComponent(transform));
    MeshInstanceComponent mi;
    mi.meshHandle    = growMesh_;
    mi.materialIndex = 0;
    mi.setVisible(true);
    mi.setCastsShadows(true);
    ecs.addComponent(e, MeshInstanceComponent(mi));
    MaterialComponent material;
    material.baseColorFactor = glm::vec4(ActivationPaneR, ActivationPaneG, ActivationPaneB, blend ? ActivationGrowAlpha : 1.0f);
    material.metallicFactor  = 0.0f;
    material.roughnessFactor = ActivationPaneRoughness;
    material.doubleSided     = false; // the grid spheres' cull class: the spawn reuses their bucket's slots
    material.blend           = blend;
    material.extension       = nullptr;
    ecs.addComponent(e, std::move(material));
    return e;
}

void TransparencyValidation::observeBlendGate(u64 frame, u32 heldBlendMaterials) {
    observedFrame_ = frame;
    observedHeld_  = heldBlendMaterials;
}

void TransparencyValidation::teardown(ECS& ecs, GpuScene&) {
    for (EntityID e : blended_) ecs.destroyEntity(e);
    for (EntityID e : backdrop_) ecs.destroyEntity(e);
    for (EntityID e : route_) ecs.destroyEntity(e); // F16 ticket 24
    route_.clear();
    for (EntityID e : lit_) ecs.destroyEntity(e); // F16 ticket 14a
    lit_.clear();
    toggleSlab_ = INVALID_ENTITY; // F16 ticket 27b: the entity is in lit_, destroyed by the loop above
    routeStripped_.reset();       // F16 R7 (second review)
    holdScene_ = nullptr;         // F16 R7 residual
    holdSlabMaterial_ = holdGlassMaterial_ = holdSphereMesh_ = holdVolumeMaterial_ = holdTexture_ = holdCarrierMaterial_ = ~0u;
    if (occluder_ != INVALID_ENTITY) ecs.destroyEntity(occluder_);
    if (light_ != INVALID_ENTITY) ecs.destroyEntity(light_);
    for (EntityID e : spheres_) ecs.destroyEntity(e); // F16 ticket 22
    spheres_.clear();
    // F16 closure (OIT5, 1(e)): between the updates 2N and 2N + 1 the small spheres are already destroyed.
    if (const bool destroyed = growMesh_ != ~0u && toggleEvery_ != 0 && updates_ == 2u * toggleEvery_; !destroyed)
        for (EntityID e : grow_) ecs.destroyEntity(e);
    grow_.clear();
    growMesh_ = ~0u;
    if (pane_ != INVALID_ENTITY) ecs.destroyEntity(pane_);
    if (quad_ != INVALID_ENTITY) ecs.destroyEntity(quad_);
    if (sun_ != INVALID_ENTITY) ecs.destroyEntity(sun_);
    pane_ = quad_ = sun_ = INVALID_ENTITY;
    blended_.clear();
    backdrop_.clear();
    listing_.clear();
    occluder_ = light_ = INVALID_ENTITY;
    for (EntityID e : cullPrimitives_) ecs.destroyEntity(e); // F16 ticket 19
    for (EntityID e : cullScenery_) ecs.destroyEntity(e);
    cullPrimitives_.clear();
    cullScenery_.clear();
    q5Double_ = q5Single_ = ~0u;
    cullToggle_ = false;
}

CameraSetup TransparencyValidation::getDefaultCamera() const {
    if (const TransparencyScenarioSpec::Cull cull = spec(scenario_).cull; cull != TransparencyScenarioSpec::Cull::None) { // F16 ticket 19
        if (cull == TransparencyScenarioSpec::Cull::Lit) return {{0.0f, CullLitCameraY, CullLitCameraZ}, {0.0f, CullLitCameraY, 0.0f}, CullLitCameraZ, false};
        return {{0.0f, CullCameraY, CullCameraZ}, {0.0f, CullCameraY, 0.0f}, CullCameraZ, false};
    }
    if (!spec(scenario_).activation.empty()) return {{0.0f, ActivationCameraY, ActivationCameraZ}, {0.0f, ActivationCameraY, 0.0f}, ActivationCameraZ, false}; // F16 ticket 22
    if (spec(scenario_).lit == TransparencyScenarioSpec::Lit::Shadow)
        return {{0.0f, LitShadowCameraY, LitShadowCameraZ}, {0.0f, LitShadowPaneY, 0.0f}, LitShadowCameraDistance, false}; // F16 ticket 15a
    if (spec(scenario_).lit == TransparencyScenarioSpec::Lit::GiRoom)
        return {{0.0f, GiRoomCameraY, GiRoomCameraZ}, {0.0f, GiRoomTargetY, 0.0f}, GiRoomCameraDistance, false}; // F16 ticket 16
    if (const TransparencyScenarioSpec::Lit lit = spec(scenario_).lit; lit != TransparencyScenarioSpec::Lit::None) { // F16 ticket 14a
        if (lit == TransparencyScenarioSpec::Lit::Grid) return {{0.0f, LitGridCameraY, LitGridCameraZ}, {0.0f, LitGridCameraY, 0.0f}, LitGridCameraZ, false};
        return {{0.0f, LitPaneY, LitPaneCameraZ}, {0.0f, LitPaneY, 0.0f}, LitPaneCameraZ, false};
    }
    if (spec(scenario_).clipOrbit) return {{0.0f, ClipOrbitHeight, ClipOrbitCentreZ + ClipOrbitRadius}, {0.0f, ClipOrbitCentreY, ClipOrbitCentreZ}, ClipOrbitDistance, false}; // F16 ticket 20b: the orbit at phi = 0
    if (spec(scenario_).paneRoom) return {{0.0f, PaneRoomCameraY, PaneRoomCameraZ}, {0.0f, PaneRoomTargetY, 0.0f}, PaneRoomCameraDistance, false}; // F16 ticket 20a
    if (!spec(scenario_).fog.empty()) return {{0.0f, FogCameraY, 0.0f}, {0.0f, FogCameraY, -1.0f}, 1.0f, false}; // F16 ticket 17
    if (spec(scenario_).pyramidChecker || !spec(scenario_).route.empty() || !spec(scenario_).raster.empty()) return {{0.0f, CameraY, PyramidCameraZ}, {0.0f, CameraY, 0.0f}, PyramidCameraZ, false};
    if (!spec(scenario_).rasterVolume.empty()) return {{0.0f, CameraY, PyramidCameraZ}, {0.0f, CameraY, 0.0f}, PyramidCameraZ, false}; // F16 ticket 27
    if (!spec(scenario_).rasterExit.empty()) return {{0.0f, CameraY, PyramidCameraZ}, {0.0f, CameraY, 0.0f}, PyramidCameraZ, false}; // F16 ticket 27b
    if (!spec(scenario_).rasterLiquid.empty()) return {{0.0f, LiquidCameraY, LiquidCameraZ}, {0.0f, 0.0f, LiquidTargetZ}, LiquidCameraDistance, false}; // F16 ticket 28: (0, 3, 2) -> (0, 0, -1)
    return {{0.0f, CameraY, CameraZ}, {0.0f, CameraY, 0.0f}, CameraZ, false};
}

bool TransparencyValidation::scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut) const { // F16 ticket 20b
    cut = false; // a continuous orbit: never a camera cut
    if (!spec(scenario_).clipOrbit || !std::isfinite(t)) return false;
    clipOrbitCamera(t, position, target);
    return true;
}
} // namespace phosphor
