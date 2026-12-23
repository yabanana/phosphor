#include "testbench/transparency_validation.h"
#include "testbench/material_validation.h" // the sphere grid
#include "testbench/particle_validation.h"
#include "testbench/transmissive_shadow_validation.h" // roomCasters(): the walls of the gi-room rigs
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
#include <optional>
#include <stdexcept>
#include <utility>

namespace phosphor {
namespace {
using enum MaterialAlphaMode;

// The names are mirrored by tools/f16_keys/*.py (tests/test_transparency_validation.cpp compares both).
constexpr std::array<std::string_view, 10> kAll{"oit-backdrop", "oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4",
                                                "oit-planes-6", "oit-planes-8",  "oit-quads",    "oit-absorbers", "oit-occluded"};
constexpr std::string_view kTestEnvironmentRig = "oit-test-environment";
constexpr std::array<std::string_view, 4> kRoute{TransparencyValidation::RouteGlass, TransparencyValidation::RouteTwinBlend,
                                                 TransparencyValidation::RouteMixed, TransparencyValidation::RouteToggle};
// route-toggle/hold=K (see TransparencyScenarioSpec::routeHold).
constexpr std::array<std::string_view, 17> kRouteHold{"trans", "liquid", "thick", "spawn", "own", "move", "rebuild", "sheen", "tt",
                                                      "nb-spawn", "nb-rebuild", "sheen-new", "nb-glass", "nb-liquid-rebuild", "tt-new",
                                                      "shrink", "trans-new"};
// The /state= values of ras-volume-toggle and activation-toggle.
constexpr std::array<std::string_view, 3> kState{"opaque", "blend", "absent"};
// The lit rigs.
constexpr std::array<std::string_view, 6> kLit{"lit-grid-opaque", "lit-grid-alpha1", "lit-grid-half", "lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"};
// Metallic per grid row and roughness per grid column of the lit-grid rigs; the hue k / 12 colours of lit-limit's point lights.
constexpr std::array<float, 5> kLitMetallic{0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
constexpr std::array<float, 7> kLitRoughness{0.1f, 0.2f, 0.35f, 0.5f, 0.7f, 0.85f, 1.0f};
constexpr std::array<std::array<float, 3>, 12> kLitHue{{{1.0f, 0.0f, 0.0f}, {1.0f, 0.5f, 0.0f}, {1.0f, 1.0f, 0.0f}, {0.5f, 1.0f, 0.0f},
                                                        {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.5f}, {0.0f, 1.0f, 1.0f}, {0.0f, 0.5f, 1.0f},
                                                        {0.0f, 0.0f, 1.0f}, {0.5f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.5f}}};
// The lit variant rigs.
constexpr std::array<std::string_view, 4> kLitVariants{"lit-features-opaque", "lit-features-alpha1", "lit-textured-opaque", "lit-textured-alpha1"};
// The cull-class rigs.
constexpr std::array<std::string_view, 4> kCull{"cull-classes", "cull-lit-opaque", "cull-lit-alpha1", "cull-mixed-overflow"};
// The lit-shadow rigs.
constexpr std::array<std::string_view, 3> kLitShadow{"lit-shadow-opaque", "lit-shadow-alpha1", "lit-shadow-half"};
// The gi-room rigs.
constexpr std::array<std::string_view, 3> kGiRoom{"gi-room-opaque", "gi-room-alpha1", "gi-room-half"};
// The library material names of the five walls of roomCasters(), in its order.
constexpr std::array<const char*, 5> kGiRoomWalls{"gi-room-floor", "gi-room-ceiling", "gi-room-back", "gi-room-left", "gi-room-right"};
// The cost rigs (driven by tools/f16_costs.py).
constexpr std::array<std::string_view, 6> kCost{"cost-quad64", "cost-pane-1", "cost-pane-2", "cost-four-panes", "cost-glass-pane", "cost-particles"};
// A pixel rectangle [x0, x1) x [y0, y1) at a view distance.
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
// The raster-transport rigs.  tools/f16_raster_compare.py duplicates the pane geometry below.
constexpr std::array<std::string_view, 4> kRaster{"ras-thin-smooth", "ras-thin-rough", "ras-blended-pane", "ras-budget-pane"};
// One glass pane (unit quad scaled to width x height at (x, y, 0)); T = the tint RasterTint*.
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
// The copy of ras-p1 in ras-thin-overlap (same description, z is TransparencyValidation::RasterOverlapZ).
constexpr RasterPane kRasterOverlapCopy{"ras-p1-copy", TransparencyValidation::RasterOverlapX, TransparencyValidation::RasterOverlapY,
                                        1.0f, 1.0f, kT0, kT1, kT2, 1.0f, 0.0f, 1.0f, 1.5f, false};
// The volume rigs.
constexpr std::array<std::string_view, 2> kRasterVolume{"ras-volume-slab", "ras-absorption"};
// ras-absorption's attenuation colour per row (lower, upper) and attenuation distance per column (exponents 2, 1, 1/3 over the
// 0.1 m path; tools/f16_keys/27.py ABSORPTION_COLOURS / ABSORPTION_DISTANCES).
constexpr std::array<std::array<float, 3>, 2> kAbsorptionColour{{{0.5f, 0.75f, 1.0f}, {1.0f, 0.65f, 0.4f}}};
constexpr std::array<float, 3> kAbsorptionDistance{0.05f, 0.1f, 0.3f};
// The exit rigs.
constexpr std::array<std::string_view, 2> kRasterExit{"ras-foreground", "ras-offscreen"};
// The liquid rig.
constexpr std::array<std::string_view, 1> kRasterLiquid{"ras-liquid-flat-bed"};
// The dispersion rig.
constexpr std::array<std::string_view, 1> kRasterDispersion{"ras-dispersion"};
// specular-grid-sun's materials: ior per column, metallic / specular factor / specular colour per row.
constexpr std::array<float, 5> kFeatureIor{0.0f, 1.0f, 1.33f, 1.5f, 2.4f};
constexpr std::array<float, 5> kFeatureMetallic{0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
constexpr std::array<float, 5> kFeatureFactor{1.0f, 0.5f, 1.0f, 0.5f, 0.5f};
constexpr std::array<std::array<float, 3>, 5> kFeatureColour{{{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {2.0f, 2.0f, 2.0f}, {2.0f, 1.0f, 0.5f}, {2.0f, 2.0f, 2.0f}}};
// The fog-pane rigs.
constexpr std::array<std::string_view, 4> kFogPane{"fog-pane", "fog-pane-bg", "fog-pane-black", "fog-pane-400"};

// Test seam of ScopedTestEnvironment (single threaded by contract).
bool  g_testEnvironment = false;
float g_testEnvironmentRadiance = 0.0f;

// The frozen plane table (colours and alphas dyadic: exact in float32 and half).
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

// The integer generator of the quads: s <- (1664525 s + 1013904223) mod 2^32, r(n) = (s >> 16) mod n.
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

// The view in `names` equal to `name`, or an empty view: a specification holds no view of the caller's string.
std::string_view stableName(std::string_view name, std::span<const std::string_view> names) {
    const auto found = std::find(names.begin(), names.end(), name);
    return found == names.end() ? std::string_view{} : *found;
}

// The panes of a raster rig, in table order.
std::span<const RasterPane> rasterPanes(std::string_view raster) {
    if (raster == TransparencyValidation::RasterThinSmooth) return kRasterThinSmooth;
    if (raster == TransparencyValidation::RasterThinRough) return kRasterThinRough;
    if (raster == TransparencyValidation::RasterBlendedPane) return kRasterBlended;
    if (raster == TransparencyValidation::RasterBudgetPane) return kRasterBudget;
    if (raster == TransparencyValidation::RasterThinOverlap) return kRasterThinSmooth; // setup adds the copy of ras-p1
    return {};
}

// The pane rectangles of a cost rig, in table order (empty for the glass and particle rigs).
std::span<const CostRect> costPaneRects(std::string_view cost) {
    if (cost == TransparencyValidation::CostQuad64) return kCostQuad64;
    if (cost == TransparencyValidation::CostPane1) return kCostPane1;
    if (cost == TransparencyValidation::CostPane2) return kCostPane2;
    if (cost == TransparencyValidation::CostFourPanes) return kCostFourPanes;
    return {};
}

// The direction a directional or spot light travels is local -Z of its transform.
glm::quat orientLight(glm::vec3 towardLight) {
    const glm::vec3 direction = -glm::normalize(towardLight);
    const glm::vec3 forward(0.0f, 0.0f, -1.0f);
    const float cosine = std::clamp(glm::dot(forward, direction), -1.0f, 1.0f);
    if (cosine > 0.999999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (cosine < -0.999999f) return glm::angleAxis(glm::pi<float>(), glm::vec3(0.0f, 1.0f, 0.0f));
    return glm::angleAxis(std::acos(cosine), glm::normalize(glm::cross(forward, direction)));
}

// The N of /n=N: decimal digits without a leading zero, 1 ... TransparencyValidation::LatticeQuadMax.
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

u32 planeCountOf(std::string_view base) {
    if (base == "oit-planes-1") return 1;
    if (base == "oit-planes-2") return 2;
    if (base == "oit-planes-3") return 3;
    if (base == "oit-planes-4" || base == "oit-occluded") return 4;
    if (base == "oit-planes-6") return 6;
    if (base == "oit-planes-8") return 8;
    return 0;
}

// Calls `take` for each '/'-separated field after the rig name; false as soon as one is refused (an empty field included) or
// repeats the key of an earlier one.
template <typename Take>
bool takeFields(std::string_view scenario, Take&& take) {
    std::vector<std::string_view> keys;
    for (size_t slash = scenario.find('/'); slash != std::string_view::npos;) {
        const size_t           next  = scenario.find('/', slash + 1);
        const std::string_view field = scenario.substr(slash + 1, next - slash - 1);
        const std::string_view key   = field.substr(0, field.find('='));
        if (std::find(keys.begin(), keys.end(), key) != keys.end() || !take(field)) return false;
        keys.push_back(key);
        slash = next;
    }
    return true;
}

// `name[/key=value...]` resolved to its specification; no value for an unknown name or a refused field.
std::optional<TransparencyScenarioSpec> parseScenario(std::string_view scenario) {
    using T    = TransparencyValidation;
    using Spec = TransparencyScenarioSpec;
    const size_t           slash = scenario.find('/');
    const std::string_view base  = scenario.substr(0, slash);
    const bool             bare  = slash == std::string_view::npos;
    const std::string_view rest  = bare ? std::string_view{} : scenario.substr(slash + 1); // for the rigs that take one field
    Spec s;
    s.name = scenario;
    // A rig that takes nothing, or `field` alone when `allowed`.
    const auto optionalFlag = [&](std::string_view field, bool& flag, bool allowed) {
        flag = !bare;
        return bare || (allowed && rest == field);
    };

    if (base == kTestEnvironmentRig) {
        if (!g_testEnvironment || !bare) return std::nullopt;
        s.environment = g_testEnvironmentRadiance;
        return s;
    }
    if (base == T::PyramidRig) {
        if (!bare) return std::nullopt;
        s.pyramidChecker = true;
        return s;
    }
    if (base == T::PaneRoom) {
        if (!optionalFlag("bg=1", s.bg, true)) return std::nullopt;
        s.paneRoom = true;
        return s;
    }
    if (base == T::ClipBlendOrbit || base == T::ClipGlassOrbit) { // pane-room's room and lights under an orbit camera
        if (!bare) return std::nullopt;
        s.paneRoom = s.clipOrbit = true;
        s.clipGlass = base == T::ClipGlassOrbit;
        return s;
    }
    if (const std::string_view rig = stableName(base, kFogPane); !rig.empty()) {
        if (!optionalFlag("opaque=1", s.fogOpaque, rig == "fog-pane-400")) return std::nullopt;
        s.fog = rig;
        return s;
    }
    if (const std::string_view rig = stableName(base, kRoute); !rig.empty()) {
        const bool fields = takeFields(scenario, [&](std::string_view field) {
            if (field == "mirror=1") return (rig == T::RouteGlass || rig == T::RouteTwinBlend) && (s.mirror = true);
            if (rig != T::RouteToggle) return false;
            if (field == "routed=1") return s.routeRouted = true;
            if (field == "blend=1") return s.routeBlend = true;
            if (field == "thin=1") return s.routeThin = true;
            if (field == "strip=1") return s.routeStrip = true;
            if (field == "solo=1") return s.routeSolo = true;
            if (field == "late=1") return s.routeLate = true;
            if (field == "declared=1") return s.routeLateDeclared = true;
            if (!field.starts_with("hold=")) return false;
            s.routeHold = stableName(field.substr(5), kRouteHold);
            return !s.routeHold.empty();
        });
        const bool toggled = s.routeRouted || s.routeBlend || s.routeThin;
        if (!fields || (s.routeStrip && toggled) ||                    // /strip=1 changes the toggle
            (s.routeSolo && (s.routeRouted || s.routeStrip)) ||        // /solo=1: the pane is the only routed instance
            (s.routeLate && (toggled || s.routeStrip || s.routeSolo)) || // /late=1 replaces the toggle
            (s.routeLateDeclared && !s.routeLate) ||                   // /declared=1: the reference of /late=1
            (!s.routeHold.empty() && (toggled || s.routeStrip || s.routeSolo || s.routeLate)))
            return std::nullopt;
        s.route       = rig;
        s.environment = T::RouteEnvironment;
        if (rig == T::RouteToggle) s.toggleTarget = T::RouteToggleTarget;
        return s;
    }
    if (const std::string_view rig = stableName(base, kLit); !rig.empty()) {
        if (!optionalFlag("bg=1", s.bg, rig == "lit-grid-half")) return std::nullopt;
        s.lit       = rig.starts_with("lit-grid-") ? Spec::Lit::Grid : Spec::Lit::Limit;
        s.litBlend  = rig != "lit-grid-opaque";
        s.litAlpha  = rig == "lit-grid-half" ? 0.5f : 1.0f;
        s.litLights = rig == "lit-limit-12" ? 12 : rig == "lit-limit-8ref" ? 8 : rig == "lit-limit-7ref" ? 7 : 0;
        return s;
    }
    if (const std::string_view rig = stableName(base, kLitVariants); !rig.empty()) { // grid rigs with other materials
        if (!bare) {
            if (rig != "lit-textured-alpha1") return std::nullopt;
            if (rest == "tt-twin=1") s.litColumn0 = Spec::LitColumn0::TtTwin;
            else if (rest == "tt-plain=1") s.litColumn0 = Spec::LitColumn0::TtPlain;
            else if (rest == "xf-candidate=1") s.litColumn0 = Spec::LitColumn0::XfCandidate;
            else if (rest == "xf-twin=1") s.litColumn0 = Spec::LitColumn0::XfTwin;
            else return std::nullopt;
        }
        s.lit          = Spec::Lit::Grid;
        s.litBlend     = rig.ends_with("-alpha1");
        s.litMaterials = rig.starts_with("lit-features-") ? Spec::LitMaterials::Features : Spec::LitMaterials::Textured;
        return s;
    }
    if (const std::string_view rig = stableName(base, kLitShadow); !rig.empty()) {
        if (!optionalFlag("bg=1", s.bg, rig == "lit-shadow-half")) return std::nullopt;
        s.lit      = Spec::Lit::Shadow;
        s.litBlend = rig != "lit-shadow-opaque";
        s.litAlpha = rig == "lit-shadow-half" ? 0.5f : 1.0f;
        return s;
    }
    if (const std::string_view rig = stableName(base, kGiRoom); !rig.empty()) {
        if (!optionalFlag("bg=1", s.bg, rig == "gi-room-half")) return std::nullopt;
        s.lit      = Spec::Lit::GiRoom;
        s.litBlend = rig != "gi-room-opaque";
        s.litAlpha = rig == "gi-room-half" ? 0.5f : 1.0f;
        return s;
    }
    if (const std::string_view rig = base == T::RasterThinOverlap ? T::RasterThinOverlap : stableName(base, kRaster); !rig.empty()) {
        const bool budget = rig == T::RasterBudgetPane, smooth = rig == T::RasterThinSmooth;
        const bool fields = takeFields(scenario, [&](std::string_view field) {
            if (field == "mirror=1") return s.mirror = true;
            if (field == "bg=1") return budget && (s.bg = true);
            if (field == "untinted=1") return smooth && (s.untinted = true);
            if (field == "grazing=1") return smooth && (s.grazing = true);
            if (field == "back=1") return rig == T::RasterThinOverlap && (s.rasterBack = true);
            if (field == "liquid=1") return budget && (s.budgetLiquid = true);
            if (field == "thickness=0.05") {
                s.budgetThickness = T::RasterBudgetThickness;
                return budget;
            }
            if (field == "dispersion=1") {
                s.budgetDispersion = T::BudgetDispersion;
                return budget;
            }
            return false;
        });
        const bool thick = s.budgetThickness > 0.0f;
        if (!fields || (s.mirror && (s.bg || s.rasterBack)) ||   // no glass, or no ras-p0, to mirror
            (s.bg && (thick || s.budgetLiquid)) ||               // no glass to thicken or to make liquid
            (s.budgetLiquid && thick) ||                         // two volume blocks
            (s.budgetDispersion > 0.0f && !thick))               // dispersion needs the volume block
            return std::nullopt;
        s.raster      = rig;
        s.environment = T::RasterEnvironment;
        return s;
    }
    if (const std::string_view rig = stableName(base, kRasterVolume); !rig.empty()) {
        const bool slab   = rig == T::RasterVolumeSlab;
        const bool fields = takeFields(scenario, [&](std::string_view field) {
            if (field == "double-sided=1") return slab && (s.volumeDoubleSided = true);
            if (field == "mirror=1") return slab && (s.mirror = true);
            if (field == "clear=1") return !slab && (s.absorptionClear = true);
            return false;
        });
        if (!fields) return std::nullopt;
        s.rasterVolume = rig;
        s.environment  = slab ? T::RasterEnvironment : 0.0f;
        return s;
    }
    if (const std::string_view rig = base == T::RasterVolumeToggle ? T::RasterVolumeToggle : stableName(base, kRasterExit); !rig.empty()) {
        if (!bare) {
            const bool foreground = rig == T::RasterForeground;
            if (foreground && rest == "mirror=1") s.mirror = true;
            else if (foreground && rest == "emitter=1") s.rasterEmitter = true;
            else if (foreground && rest == "emitter=soft") s.rasterEmitter = s.rasterEmitterSoft = true;
            else if (rig == T::RasterVolumeToggle && rest.starts_with("state=")) s.toggleState = stableName(rest.substr(6), kState);
            if (!s.mirror && !s.rasterEmitter && s.toggleState.empty()) return std::nullopt;
        }
        s.rasterExit  = rig;
        s.environment = T::RasterEnvironment;
        if (rig == T::RasterVolumeToggle && bare) s.toggleTarget = T::RasterVolumeToggleTarget;
        return s;
    }
    if (const std::string_view rig = stableName(base, kRasterLiquid); !rig.empty()) {
        const bool fields = takeFields(scenario, [&](std::string_view field) {
            if (field == "hint=0") return s.liquidHintZero = true;
            if (field == "mirror=1") return s.mirror = true;
            if (field != "dispersion=20") return false;
            s.liquidDispersion = T::LiquidDispersion;
            return true;
        });
        if (!fields || (s.mirror && (s.liquidHintZero || s.liquidDispersion > 0.0f))) return std::nullopt;
        s.rasterLiquid = rig;
        s.environment  = T::RasterEnvironment;
        return s;
    }
    if (const std::string_view rig = stableName(base, kRasterDispersion); !rig.empty()) {
        s.dispersion0 = T::Dispersion0;
        s.dispersion1 = T::Dispersion1;
        const bool fields = takeFields(scenario, [&](std::string_view field) {
            if (field == "mirror=1") return s.mirror = true;
            if (field != "dispersion=0") return false;
            s.dispersion0 = s.dispersion1 = 0.0f;
            return true;
        });
        if (!fields) return std::nullopt;
        s.rasterVolume = rig; // built and framed by the volume rigs' code
        s.environment  = T::RasterEnvironment;
        return s;
    }
    if (base == T::PartialRenderRig) {
        std::string_view variant; // at most one of bursts=0, no-far=1, over=1
        const bool fields = takeFields(scenario, [&](std::string_view field) {
            if (field == "bg=1") return s.bg = true;
            if (field == "particles=1") return s.partialParticles = true;
            if (!variant.empty() || (field != "bursts=0" && field != "no-far=1" && field != "over=1")) return false;
            variant = field;
            return true;
        });
        if (!fields) return std::nullopt;
        s.partialRender = true;
        s.partialBursts = s.bg || variant == "bursts=0" ? 0u : variant == "over=1" ? T::BurstCount + 1u : T::BurstCount;
        s.partialFar    = !s.bg && variant != "no-far=1";
        s.partialNear   = !s.bg;
        return s;
    }
    if (const std::string_view rig = stableName(base, kCost); !rig.empty()) {
        s.environment = T::CostEnvironment;
        const bool fields = takeFields(scenario, [&](std::string_view field) {
            if (field == "bg=1") return s.bg = true;
            if (field == "env=0") {
                s.environment = 0.0f;
                return rig == T::CostQuad64;
            }
            if (field == "volume=1") return rig == T::CostGlassPane && (s.costVolume = true);
            if (field == "n=1048576") return rig == T::CostParticles && (s.costBigPool = true);
            return false;
        });
        if (!fields || (s.bg && (s.costVolume || s.costBigPool))) return std::nullopt;
        s.cost = rig;
        return s;
    }
    if (base == T::ActivationToggle || base == T::TinyQuad) {
        const bool toggle = base == T::ActivationToggle;
        s.activation = toggle ? T::ActivationToggle : T::TinyQuad;
        if (!bare) {
            if (toggle && rest == "declared=1") s.declared = true;
            else if (toggle && rest == "grow=1") s.activationGrow = true;
            else if (toggle && rest.starts_with("state=")) s.state = stableName(rest.substr(6), kState);
            else if (!toggle && rest == "bg=1") s.bg = true;
            if (!s.declared && !s.activationGrow && !s.bg && s.state.empty()) return std::nullopt;
        }
        if (toggle && s.state.empty()) s.toggleTarget = T::ActivationToggleTarget;
        return s;
    }
    if (const std::string_view rig = stableName(base, kCull); !rig.empty()) {
        const bool classes = rig == T::CullClasses, mixed = rig == T::CullMixedOverflow;
        if (!bare) {
            if (rest == "bg=1" && (classes || mixed)) s.bg = true;
            else if (rest == "toggle=1" && classes) s.cullToggle = true;
            else if (rest == "q5-single=1" && classes) s.cullQ5Single = true;
            else if (rest == "normal-tex=1" && !classes && !mixed) s.cullNormalTex = true;
            else return std::nullopt;
        }
        s.cull         = classes ? Spec::Cull::Classes : mixed ? Spec::Cull::Mixed : Spec::Cull::Lit;
        s.cullLitBlend = rig == T::CullLitAlpha1;
        return s;
    }

    const std::string_view rig = stableName(base, kAll);
    if (rig.empty()) return std::nullopt;
    s.planes   = planeCountOf(rig);
    s.occluder = rig == "oit-occluded";
    const bool fields = takeFields(scenario, [&](std::string_view field) {
        if (field == "bg=1") return s.bg = true;
        if (field == "dup=1") return s.planes > 0 && (s.dup = true);
        if (field == "light=1") return s.planes > 0 && s.planes <= 4 && !s.occluder && (s.light = true);
        if (field.starts_with("n=")) return rig == "oit-quads" && (s.latticeQuads = parseQuadCount(field.substr(2), s.quads));
        if (rig != "oit-quads" && rig != "oit-absorbers") return false;
        if (field == "order=sorted") s.quadOrder = Spec::QuadOrder::Sorted;
        else if (field == "order=front") s.quadOrder = Spec::QuadOrder::Front;
        else return false;
        return true;
    });
    if (!fields || (s.light && s.dup) || (s.latticeQuads && s.quadOrder != Spec::QuadOrder::Generated)) return std::nullopt;
    s.absorbers = rig == "oit-absorbers";
    if (s.absorbers) s.quads = T::QuadCount / 2;
    else if (rig == "oit-quads" && !s.latticeQuads) s.quads = T::QuadCount;
    return s;
}

std::array<float, 4> rgba(glm::vec3 colour, float alpha = 1.0f) { return {colour.x, colour.y, colour.z, alpha}; }
std::array<float, 4> grey(float level, float alpha = 1.0f) { return rgba(glm::vec3(level), alpha); }

MaterialDescription describe(const BaseMaterial& base) {
    MaterialDescription d;
    d.base = base;
    return d;
}

// `base` with full transmission; without `volume` a thin surface.
MaterialDescription transmissive(const BaseMaterial& base, const std::optional<VolumeBlock>& volume = std::nullopt) {
    MaterialDescription d = describe(base);
    d.transmission        = TransmissionBlock{1.0f};
    d.volume              = volume;
    return d;
}

// A transmissive dielectric with an ior of its own.
MaterialDescription glass(const BaseMaterial& base, float ior, const std::optional<VolumeBlock>& volume = std::nullopt) {
    MaterialDescription d = transmissive(base, volume);
    d.base.metallic       = 0.0f;
    d.specular            = SpecularBlock{ior};
    return d;
}

// Adds a library material authored as a description.  addMaterial stores a record as given, so the description route builds it: the
// base fields, the double-sided, unlit and blend bits, the slot defaults and the support report.  An unlit material is lowered onto the
// emission path, as the glTF loader does for KHR_materials_unlit.
u32 addDescribed(GpuScene& scene, const std::string& name, const MaterialDescription& d) {
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

u32 addMaterial(GpuScene& scene, const std::string& name, const BaseMaterial& base) { return addDescribed(scene, name, describe(base)); }

// The base of the route materials: colour RouteBase*, metallic 0, roughness 0, lit.
BaseMaterial routeBase(bool doubleSided, MaterialAlphaMode mode, float alpha = 1.0f) {
    using T = TransparencyValidation;
    return {.baseColor = {T::RouteBaseR, T::RouteBaseG, T::RouteBaseB, alpha}, .metallic = 0.0f, .roughness = 0.0f, .alphaMode = mode,
            .doubleSided = doubleSided};
}

// The sheen block of route-toggle/hold=sheen and the per-slot transforms of hold=tt (base colour scaled, emissive rotated).
void routeHoldSheen(MaterialDescription& d) {
    constexpr float colour = TransparencyValidation::RouteSheenColour;
    d.sheen = SheenBlock{.color = {colour, colour, colour}, .roughness = TransparencyValidation::RouteSheenRoughness};
}
void routeHoldTextureTransforms(MaterialDescription& d, u32 texture) {
    constexpr float scale = TransparencyValidation::RouteTtScale;
    d.base.baseColorTexture.index     = texture;
    d.base.baseColorTexture.transform = UvTransform{.scale = {scale, scale}};
    d.base.emissiveTexture.index      = texture;
    d.base.emissiveTexture.transform  = UvTransform{.rotation = TransparencyValidation::RouteTtRotation};
}

// A black, opaque, lit material that emits `radiance`.
u32 addEmissive(GpuScene& scene, const std::string& name, float radiance) {
    return addMaterial(scene, name, {.baseColor = grey(0.0f), .metallic = 0.0f, .emissive = {radiance, radiance, radiance}});
}

// A thin glass pane of a raster rig.
MaterialDescription rasterGlass(const RasterPane& pane) {
    MaterialDescription d = glass({.baseColor = {pane.r, pane.g, pane.b, pane.alpha}, .roughness = pane.roughness,
                                   .alphaMode = pane.blend ? Blend : Opaque, .doubleSided = true}, pane.ior);
    d.transmission->factor = pane.transmission;
    return d;
}

// The volume block of a liquid: thickness hint `hint` (mesh-local) and the scene depth as the thickness source.
VolumeBlock liquidVolume(float hint, float dispersion = 0.0f) {
    using T = TransparencyValidation;
    return {.thickness = hint, .attenuationColor = {T::LiquidAttenuationR, T::LiquidAttenuationG, T::LiquidAttenuationB},
            .attenuationDistance = T::LiquidAttenuationDistance, .thicknessSource = ThicknessSource::SceneDepth, .dispersion = dispersion};
}

// The bed's LiquidBedTextureSide^2 RGBA8 texels, row j outer: texel (i, j) at x = LiquidBedSide (i + 0.5) / side - LiquidBedSide / 2,
// z = LiquidBedSide (j + 0.5) / side + (LiquidBedZ - LiquidBedSide / 2) (u = (x + 6) / 12, v = (z + 8) / 12 of the bed's plane), holding
// f = mean + amplitude sin(2 pi x / period) sin(2 pi z / period) on R = G = B, sRGB-encoded (f >= 0.3 > 0.0031308), alpha 255.
// Computed in double.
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

glm::quat aboutX(float degrees) { return glm::angleAxis(glm::radians(degrees), glm::vec3(1.0f, 0.0f, 0.0f)); }
glm::quat aboutY(float degrees) { return glm::angleAxis(glm::radians(degrees), glm::vec3(0.0f, 1.0f, 0.0f)); }

MeshData unitQuad() {
    MeshData m;
    m.positions = {{-0.5f, -0.5f, 0.0f}, {0.5f, -0.5f, 0.0f}, {0.5f, 0.5f, 0.0f}, {-0.5f, 0.5f, 0.0f}};
    m.normals.assign(4, glm::vec3(0.0f, 0.0f, 1.0f));
    m.tangents.assign(4, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f)); // bitangent = cross(N, T) towards decreasing V: V = 0 at the top
    m.uvs = {{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}};
    m.indices = {0, 1, 2, 0, 2, 3}; // counter-clockwise about +Z
    return m;
}

u32 upload(GpuScene& scene, const MeshData& m) {
    return scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices);
}

// A visible, static, shadow-casting instance.
EntityID addInstance(ECS& ecs, u32 mesh, const Trs& pose, u32 material) {
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = pose.matrix()});
    MeshInstanceComponent mi;
    mi.meshHandle    = mesh;
    mi.materialIndex = material;
    mi.setVisible(true);
    mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
    mi.setStatic(true);
    ecs.addComponent(e, MeshInstanceComponent(mi));
    return e;
}

// A light entity takes no SceneStore slot, so it never changes the slot order of the instances.
EntityID addLight(ECS& ecs, const Trs& pose, const LightComponent& light) {
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = pose.matrix()});
    ecs.addComponent(e, LightComponent(light));
    return e;
}

EntityID addSun(ECS& ecs, glm::vec3 towardLight, float irradiance) {
    return addLight(ecs, {.rotation = orientLight(towardLight)}, {.type = LightType::Directional, .intensity = irradiance});
}

EntityID addEmitter(ECS& ecs, const ParticleRigEmitter& emitter) {
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{emitter.position, emitter.rotation}.matrix()});
    ecs.addComponent(e, ParticleEmitterComponent(emitter.component));
    return e;
}

// A vertical checker of square cells, row by row from its lower left corner (x0, y0).
struct CheckerWall {
    float x0, y0, z, cell;
    int   columns, rows;
};
constexpr CheckerWall kPyramidWall{TransparencyValidation::PyramidX0, TransparencyValidation::PyramidY0, TransparencyValidation::BackdropZ,
                                   TransparencyValidation::CellSize, TransparencyValidation::PyramidColumns,
                                   TransparencyValidation::PyramidRows};
constexpr CheckerWall kRasterWideWall{TransparencyValidation::RasterWideX0, TransparencyValidation::RasterWideY0,
                                      TransparencyValidation::BackdropZ, TransparencyValidation::RasterWideCell,
                                      TransparencyValidation::PyramidColumns, TransparencyValidation::PyramidRows};

// Appends the cells, instances of the unit quad `mesh`; `even` is the material where row + column is even.
void addCheckerWall(ECS& ecs, std::vector<EntityID>& cells, u32 mesh, const CheckerWall& wall, u32 even, u32 odd) {
    for (int row = 0; row < wall.rows; ++row)
        for (int column = 0; column < wall.columns; ++column)
            cells.push_back(addInstance(ecs, mesh,
                {.position = {wall.x0 + (float(column) + 0.5f) * wall.cell, wall.y0 + (float(row) + 0.5f) * wall.cell, wall.z},
                 .scale = {wall.cell, wall.cell, 1.0f}}, (row + column) % 2 == 0 ? even : odd));
}

// The emissive checker behind the raster rigs.
void addRasterBackdrop(ECS& ecs, GpuScene& scene, std::vector<EntityID>& cells, u32 mesh, const CheckerWall& wall) {
    const u32 bright = addEmissive(scene, "ras-checker-bright", TransparencyValidation::PyramidBright);
    const u32 dim    = addEmissive(scene, "ras-checker-dim", TransparencyValidation::PyramidDim);
    addCheckerWall(ecs, cells, mesh, wall, bright, dim);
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

TransparencyValidation::TransparencyValidation(std::string_view scenario, OitOrder order, u32 toggleEvery, u32 runUpdates)
    : spec_(spec(scenario)), order_(order), toggleEvery_(toggleEvery), paneSchedule_(toggleEvery) {
    name_ = "Transparency validation: " + spec_.name;
    if (toggleEvery_ > 0 && spec_.toggleTarget.empty())
        throw std::invalid_argument("transparency toggling (--material-toggle-every) needs a rig with a toggle target: " + spec_.name);
    // The late schedule (the add at update N, at least one held update, the apply, the un-routing update) must fit in the run, and an add
    // still held when the run ends must still print ROUTE-LATE FAIL: the bound is clamped to the run.
    if (toggleEvery_ > 0 && runUpdates > 0 && ((spec_.routeLate && !spec_.routeLateDeclared) || !spec_.routeHold.empty())) {
        if (runUpdates < toggleEvery_ + 3u)
            throw std::invalid_argument("route-toggle/late=1 or /hold: the schedule (add at update " + std::to_string(toggleEvery_) +
                                        ", held, applied, un-routed) does not fit in " + std::to_string(runUpdates) + " updates");
        lateBound_ = std::min(LateApplyBound, runUpdates - toggleEvery_ - 1u);
    }
}

bool TransparencyValidation::validScenario(std::string_view scenario) { return parseScenario(scenario).has_value(); }
std::span<const std::string_view> TransparencyValidation::scenarios() { return kAll; }
std::span<const std::string_view> TransparencyValidation::litScenarios() { return kLit; }
std::span<const std::string_view> TransparencyValidation::litVariantScenarios() { return kLitVariants; }
std::span<const std::string_view> TransparencyValidation::cullScenarios() { return kCull; }
std::span<const std::string_view> TransparencyValidation::litShadowScenarios() { return kLitShadow; }
std::span<const std::string_view> TransparencyValidation::giRoomScenarios() { return kGiRoom; }
std::span<const std::string_view> TransparencyValidation::costScenarios() { return kCost; }
std::span<const std::string_view> TransparencyValidation::rasterScenarios() { return kRaster; }
std::span<const std::string_view> TransparencyValidation::fogScenarios() { return kFogPane; }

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

std::vector<u8> TransparencyValidation::litXfTwinChecker() {
    // T'(z) = T(M z), M = [[0, -2], [2, 0]]: texel (x, y) of T' covers u' in [-(2y + 2), -2y) and v' in [2x, 2x + 2) texels of T
    // (repeat), a 2 x 2 block that lies inside one cell of 32 texels, so its value is the cell's.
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

std::span<const std::string_view> TransparencyValidation::rasterVolumeScenarios() { return kRasterVolume; }
std::span<const std::string_view> TransparencyValidation::rasterExitScenarios() { return kRasterExit; }
std::span<const std::string_view> TransparencyValidation::rasterLiquidScenarios() { return kRasterLiquid; }
std::span<const std::string_view> TransparencyValidation::rasterDispersionScenarios() { return kRasterDispersion; }

std::vector<u8> TransparencyValidation::clipChecker() {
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

void TransparencyValidation::clipOrbitCamera(double t, glm::vec3& position, glm::vec3& target) {
    const double phi = ClipOrbitAmplitudeDegrees * glm::pi<double>() / 180.0 * std::sin(2.0 * glm::pi<double>() * t / ClipOrbitPeriod);
    position = {static_cast<float>(static_cast<double>(ClipOrbitRadius) * std::sin(phi)), ClipOrbitHeight,
                static_cast<float>(static_cast<double>(ClipOrbitCentreZ) + static_cast<double>(ClipOrbitRadius) * std::cos(phi))};
    target   = {0.0f, ClipOrbitCentreY, ClipOrbitCentreZ};
}

TransparencyScenarioSpec TransparencyValidation::spec(std::string_view scenario) {
    std::optional<TransparencyScenarioSpec> s = parseScenario(scenario);
    if (!s) throw std::invalid_argument("Unknown transparency validation scenario: " + std::string(scenario));
    return std::move(*s);
}

float TransparencyValidation::environmentRadiance(std::string_view scenario) {
    const std::optional<TransparencyScenarioSpec> s = parseScenario(scenario);
    return s ? s->environment : 0.0f;
}

std::string_view TransparencyValidation::toggleTarget(std::string_view scenario) {
    const std::optional<TransparencyScenarioSpec> s = parseScenario(scenario);
    return s ? s->toggleTarget : std::string_view{};
}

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
    if (s.partialRender) { // 0 = P_far, 1 + k = burst k, 1 + partialBursts = P_near, in creation order
        if (s.partialFar) out.push_back(0);
        for (u32 k = 0; k < s.partialBursts; ++k) out.push_back(1u + k);
        if (s.partialNear) out.push_back(1u + s.partialBursts);
        return out;
    }
    for (u32 i = 0; i < s.planes; ++i) out.push_back(i);
    if (s.dup) out.push_back(0);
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

TransparencyValidation::WorldRect TransparencyValidation::costQuadRect(i32 x0, i32 y0, i32 x1, i32 y1, float distance) {
    // m = 2 d tan(fov / 2) / CostImageHeight metres per pixel at the distance d; X = (x - W / 2) m, Y = CameraY - (y - H / 2) m, Z = CameraZ - d.
    const double m  = 2.0 * double(distance) * std::tan(double(FovDegrees) * 0.5 * 3.14159265358979323846 / 180.0) / double(CostImageHeight);
    const double cx = 0.5 * double(CostImageWidth), cy = 0.5 * double(CostImageHeight);
    const double xa = (double(x0) - cx) * m, xb = (double(x1) - cx) * m;
    const double ya = double(CameraY) - (double(y0) - cy) * m, yb = double(CameraY) - (double(y1) - cy) * m;
    return {{float(0.5 * (xa + xb)), float(0.5 * (ya + yb)), CameraZ - distance}, {float(xb - xa), float(ya - yb)}};
}

std::vector<ParticleRigEmitter> TransparencyValidation::costEmitters(bool bigPool) {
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
    return aboutY(p.yawDegrees) * aboutX(p.pitchDegrees);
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
    if (mesh_ != ~0u) throw std::logic_error("Transparency fixture already set up");
    textures.createDefaultTextures(); // idempotent; the materials reference none of them
    const TransparencyScenarioSpec& s = spec_;
    mesh_ = upload(scene, unitQuad());

    if (s.paneRoom) return setupPaneRoom(ecs, scene, textures);
    if (!s.fog.empty()) return setupFog(ecs, scene);
    if (s.pyramidChecker) return setupPyramid(ecs, scene);
    if (!s.route.empty()) return setupRoute(ecs, scene, textures);
    if (!s.raster.empty()) return setupRaster(ecs, scene);
    if (!s.rasterVolume.empty() || s.rasterExit == RasterVolumeToggle) return setupRasterVolume(ecs, scene);
    if (!s.rasterExit.empty()) return setupRasterExit(ecs, scene);
    if (!s.rasterLiquid.empty()) return setupRasterLiquid(ecs, scene, textures);
    if (s.lit == TransparencyScenarioSpec::Lit::Shadow) return setupLitShadow(ecs, scene);
    if (s.lit == TransparencyScenarioSpec::Lit::GiRoom) return setupGiRoom(ecs, scene);
    if (s.lit == TransparencyScenarioSpec::Lit::Grid) return setupLitGrid(ecs, scene, textures);
    if (s.lit == TransparencyScenarioSpec::Lit::Limit) return setupLitLimit(ecs, scene);
    if (!s.cost.empty()) return setupCost(ecs, scene);
    if (!s.activation.empty()) return setupActivation(ecs, scene);
    if (s.cull != TransparencyScenarioSpec::Cull::None) return setupCull(ecs, scene, textures);
    setupPlanes(ecs, scene);
}

void TransparencyValidation::setupPlanes(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    const auto material = [&](const std::string& name, glm::vec3 colour, float alpha, MaterialAlphaMode mode) {
        return addMaterial(scene, name, {.baseColor = rgba(colour, alpha), .metallic = 0.0f, .alphaMode = mode, .doubleSided = true,
                                         .unlit = !s.light});
    };
    const auto placeQuad = [&](const TransparencyQuad& q, u32 mesh, u32 quadMaterial) {
        const WorldRect r = quadWorldRect(q);
        return addInstance(ecs, mesh, {.position = r.centre, .scale = {r.size.x, r.size.y, 1.0f}}, quadMaterial);
    };
    // Opaque backdrop: 44 x 24 cells of 0.4 m centred on (0, 1) at z = -3, two checker colours.
    const u32 materialA = material("oit-backdrop-a", backdropColour(0, 0), 1.0f, Opaque);
    const u32 materialB = material("oit-backdrop-b", backdropColour(1, 0), 1.0f, Opaque);
    constexpr CheckerWall wall{-0.5f * CellSize * float(CheckerColumns), CameraY - 0.5f * CellSize * float(CheckerRows), BackdropZ,
                               CellSize, CheckerColumns, CheckerRows};
    addCheckerWall(ecs, backdrop_, mesh_, wall, materialA, materialB);

    if (s.occluder) {
        const TransparencyQuad q = occluderQuad();
        occluder_ = placeQuad(q, mesh_, material("oit-occluder", q.colour, q.alpha, Opaque));
    }
    const std::vector<u32> order = listing(s);
    if (s.partialRender) {
        // P_far, the bursts (ONE grid mesh, identical transforms: equal sort keys, ties by slot), P_near, created in that order (the
        // submission order after the sort); /bg=1 creates none of them.
        listing_ = order;
        if (s.partialFar) {
            const TransparencyQuad q = partialFarQuad();
            blended_.push_back(placeQuad(q, mesh_, material("oit-partial-far", q.colour, q.alpha, Blend)));
        }
        if (s.partialBursts > 0) {
            const u32 gridMesh = upload(scene, burstGrid());
            const TransparencyQuad q = partialBurstQuad();
            const u32 burst = material("oit-partial-burst", q.colour, q.alpha, Blend);
            for (u32 k = 0; k < s.partialBursts; ++k) blended_.push_back(placeQuad(q, gridMesh, burst));
        }
        if (s.partialNear) {
            const TransparencyQuad q = partialNearQuad();
            blended_.push_back(placeQuad(q, mesh_, material("oit-partial-near", q.colour, q.alpha, Blend)));
        }
        // The particles-budget emitter, created after every instance (an emitter entity takes no SceneStore slot).
        if (s.partialParticles) rest_.push_back(addEmitter(ecs, ParticleValidation::spec("particles-budget").emitters.at(0)));
        return;
    }

    // Blended primitives: one library material per plane or quad, created in the order of the listing, instantiated in the
    // creation order of --debug-oit-order (one shared mesh and one bucket: the slot order, the tie order of the transparent sort).
    const std::vector<TransparencyQuad> quads = s.latticeQuads ? latticeQuads(s.quads) : generateQuads(QuadSeed);
    const std::vector<TransparencyPlane> planes = planeTable();
    std::vector<u32> materials(std::max(planes.size(), quads.size()), ~0u); // by plane or quad index
    for (const u32 index : order) {
        if (materials[index] != ~0u) continue; // P0 again
        const std::string suffix = std::to_string(index);
        if (s.planes > 0) {
            const TransparencyPlane& p = planes[index];
            materials[index] = material("oit-plane-" + suffix, s.light ? p.colour * LitColourScale : p.colour, p.alpha, Blend);
        } else {
            const TransparencyQuad& q = quads[index];
            materials[index] = material("oit-quad-" + suffix, s.absorbers ? glm::vec3(0.0f) : q.colour, q.alpha, Blend);
        }
    }
    const float edge = 2.0f * (s.light ? LitPlaneHalfExtent : PlaneHalfExtent);
    for (const u32 position : creationOrder(static_cast<u32>(order.size()), order_)) {
        const u32 index = order[position];
        listing_.push_back(index);
        blended_.push_back(s.planes == 0 ? placeQuad(quads[index], mesh_, materials[index])
                                         : addInstance(ecs, mesh_, {{0.0f, CameraY, 0.0f}, planeRotation(planes[index]), {edge, edge, 1.0f}},
                                                       materials[index]));
    }
    if (s.light)
        light_ = addLight(ecs, {.position = lightPosition()}, {.type = LightType::Point, .intensity = LightIntensity, .range = LightRange});
}

void TransparencyValidation::setupPaneRoom(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // The floor checks row by row from (-8, -8), the back wall (both in backdrop_), the panes unless /bg=1 (A then B, in blended_), then
    // the sun and the point light (rest_).
    const auto opaque = [&](const char* name, float level) {
        return addMaterial(scene, name, {.baseColor = grey(level), .metallic = 0.0f, .roughness = PaneRoomRoughness});
    };
    const u32 dark   = opaque("pane-room-check-dark", PaneRoomCheckDark);
    const u32 bright = opaque("pane-room-check-bright", PaneRoomCheckBright);
    const u32 wall   = opaque("pane-room-wall", PaneRoomWallBase);
    const float origin = -0.5f * float(PaneRoomChecks) * PaneRoomCheck; // -8 m: the floor is centred on the origin
    for (u32 row = 0; row < PaneRoomChecks; ++row)
        for (u32 column = 0; column < PaneRoomChecks; ++column)
            backdrop_.push_back(addInstance(ecs, mesh_,
                {{origin + (float(column) + 0.5f) * PaneRoomCheck, 0.0f, origin + (float(row) + 0.5f) * PaneRoomCheck}, aboutX(-90.0f),
                 {PaneRoomCheck, PaneRoomCheck, 1.0f}}, (column + row) % 2 == 0 ? dark : bright));
    const u32 checker = !s.clipOrbit ? INVALID_TEXTURE_INDEX
                                     : textures.loadTextureFromMemory(clipChecker().data(), ClipCheckerWidth, ClipCheckerHeight, 4, false);
    const Trs placeA{.position = {PaneAX, PaneAY, PaneAZ}, .scale = {PaneAWidth, PaneAHeight, 1.0f}};
    if (s.clipGlass) {
        // The back wall is a checker of the floor's two materials; pane G, raster glass at pane A's placement, is in rest_.
        constexpr CheckerWall glassWall{-0.5f * PaneRoomWallWidth, 0.0f, PaneRoomWallZ, ClipGlassWallCell, int(ClipGlassWallColumns),
                                        int(ClipGlassWallRows)};
        addCheckerWall(ecs, backdrop_, mesh_, glassWall, dark, bright);
        BaseMaterial paneG{.roughness = ClipGlassRoughness, .doubleSided = true};
        paneG.baseColorTexture.index = checker;
        rest_.push_back(addInstance(ecs, mesh_, placeA, addDescribed(scene, "clip-glass-orbit-pane-g", glass(paneG, ClipGlassIor))));
    } else {
        backdrop_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, 0.5f * PaneRoomWallHeight, PaneRoomWallZ},
                                                     .scale = {PaneRoomWallWidth, PaneRoomWallHeight, 1.0f}}, wall));
    }
    if (!s.bg && !s.clipGlass) {
        // clip-blend-orbit's panes are lit, pane A through the checker texture; pane-room's are unlit.
        const std::string prefix = s.clipOrbit ? "clip-blend-orbit-pane-" : "pane-room-pane-";
        const float roughness    = s.clipOrbit ? ClipPaneRoughness : 1.0f;
        BaseMaterial paneA{.baseColor = {PaneAR, PaneAG, PaneAB, PaneAAlpha}, .metallic = 0.0f, .roughness = roughness, .alphaMode = Blend,
                           .unlit = !s.clipOrbit};
        paneA.baseColorTexture.index = checker;
        const BaseMaterial paneB{.baseColor = {PaneBR, PaneBG, PaneBB, PaneBAlpha}, .metallic = 0.0f, .roughness = roughness,
                                 .alphaMode = Blend, .doubleSided = true, .unlit = !s.clipOrbit};
        blended_.push_back(addInstance(ecs, mesh_, placeA, addMaterial(scene, prefix + "a", paneA)));
        blended_.push_back(addInstance(ecs, mesh_, {{PaneBX, PaneBY, PaneBZ}, aboutY(PaneBYawDegrees), {PaneBSide, PaneBSide, 1.0f}},
                                       addMaterial(scene, prefix + "b", paneB)));
    }
    rest_.push_back(addSun(ecs, {PaneRoomSunX, PaneRoomSunY, PaneRoomSunZ}, PaneRoomSunIrradiance));
    rest_.push_back(addLight(ecs, {.position = {PaneRoomPointX, PaneRoomPointY, PaneRoomPointZ}},
                             {.type = LightType::Point, .intensity = PaneRoomPointIntensity, .range = PaneRoomPointRange}));
}

void TransparencyValidation::setupFog(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // In backdrop_: the ground, the back wall (not for fog-pane-400, where it would hide the far pane) and the parked unlit quad (every
    // rig: the opaque resolve module's feature union is the same in every capture).  Then the panes of the rig, blended (blended_) or
    // opaque (backdrop_).  No light: the atmosphere module inserts the physical sun.
    const bool farRig = s.fog == "fog-pane-400", black = s.fog == "fog-pane-black";
    const u32 ground = addMaterial(scene, "fog-pane-ground", {.baseColor = grey(FogGroundBase), .metallic = 0.0f});
    backdrop_.push_back(addInstance(ecs, mesh_, {.rotation = aboutX(-90.0f), .scale = {FogGroundSide, FogGroundSide, 1.0f}}, ground));
    if (!farRig) {
        const u32 wall = addMaterial(scene, "fog-pane-wall", {.baseColor = grey(FogWallBase), .metallic = 0.0f});
        backdrop_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, 0.5f * FogWallHeight, FogWallZ},
                                                     .scale = {FogWallWidth, FogWallHeight, 1.0f}}, wall));
    }
    const u32 parked = addMaterial(scene, "fog-pane-parked", {.baseColor = grey(0.5f), .doubleSided = true, .unlit = true});
    backdrop_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, FogCameraY, FogParkedZ}}, parked));
    if (s.fog == "fog-pane-bg") return;
    const bool opaque = black || s.fogOpaque;
    const char* name  = farRig ? (opaque ? "fog-pane-far-opaque" : "fog-pane-far") : black ? "fog-pane-black" : "fog-pane-pane";
    const glm::vec3 colour = black ? glm::vec3(0.0f) : glm::vec3(FogPaneR, FogPaneG, FogPaneB);
    const u32 pane = addMaterial(scene, name, {.baseColor = rgba(colour, opaque ? 1.0f : FogPaneAlpha), .alphaMode = opaque ? Opaque : Blend,
                                               .doubleSided = opaque, .unlit = true});
    const auto place = [&](glm::vec3 centre, float width, float height) {
        (opaque ? backdrop_ : blended_).push_back(addInstance(ecs, mesh_, {.position = centre, .scale = {width, height, 1.0f}}, pane));
    };
    if (farRig) return place({0.0f, FogPane400Y, FogPane400Z}, FogPane400Width, FogPane400Height);
    place({FogPaneAX, FogPaneAY, FogPaneAZ}, FogPaneAWidth, FogPaneAHeight);
    place({FogPaneBX, FogPaneBY, FogPaneBZ}, FogPaneBWidth, FogPaneBHeight);
}

void TransparencyValidation::setupPyramid(ECS& ecs, GpuScene& scene) {
    const auto cell = [&](const char* name, float level) {
        return addMaterial(scene, name, {.baseColor = grey(level), .doubleSided = true, .unlit = true});
    };
    const u32 bright = cell("pyr-checker-bright", PyramidBright), dim = cell("pyr-checker-dim", PyramidDim);
    addCheckerWall(ecs, backdrop_, mesh_, kPyramidWall, bright, dim);
}

void TransparencyValidation::setupRoute(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    const std::string_view hold = s.routeHold;
    // The pyramid checker with its own two materials; then the pane (the unit quad, mesh_), the slab (a cube scaled to RouteSlabDepth) and
    // the sphere, each with its own library material (route-toggle: the pane has an entity material), and for route-mixed a blended
    // transmissive pane created last.
    // Unlit cells carry a specular block (SPECULAR_IOR) from the lowering.  Lit ones are featureless, so the pane is the only featured
    // material that can reach the visibility buffer.
    const bool litCells = s.routeRouted || s.routeStrip || s.routeSolo || !hold.empty();
    const auto cell = [&](const char* name, float level) {
        return addMaterial(scene, name, {.baseColor = grey(level), .metallic = 0.0f, .doubleSided = true, .unlit = !litCells});
    };
    const u32 bright = cell("route-checker-bright", PyramidBright), dim = cell("route-checker-dim", PyramidDim);
    addCheckerWall(ecs, backdrop_, mesh_, kPyramidWall, bright, dim);
    const u32 slab   = upload(scene, ProceduralMeshes::generateCube(0.5f));
    const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(RouteSphereRadius, RouteSphereSlices, RouteSphereStacks));

    // /hold=nb-*: no blended material -- the slab a routed liquid, the sphere opaque and featureless.
    const bool noBlend = hold.starts_with("nb-");
    // /hold=trans-new: nothing blended and nothing transmissive, so its edit brings TRANSMISSION and the first blended casters to the
    // feature union (the transmission-dependent kernels wait for them).
    const bool transNew = hold == "trans-new";
    u32 paneMaterial = 0, slabMaterial = 0, sphereMaterial = 0;
    if (s.route == RouteTwinBlend) {
        paneMaterial   = addMaterial(scene, "route-twin-pane", routeBase(true, Blend));
        slabMaterial   = addMaterial(scene, "route-twin-slab", routeBase(false, Blend));
        sphereMaterial = addMaterial(scene, "route-twin-sphere", routeBase(false, Blend));
    } else {
        if (s.route != RouteToggle) paneMaterial = addDescribed(scene, "route-glass-pane", transmissive(routeBase(true, Opaque)));
        // /routed=1 blends the slab and the sphere (routed under --transmission auto).  /strip=1 leaves them without transmission.
        // /solo=1 and the other /hold= kinds blend them without transmission (in the BLEND list, never routed): the pane is the only
        // routed instance, so un-blending it takes the list bits from BLEND | RASTER_TRANSPORT to BLEND.
        const bool blend = s.routeRouted || s.routeSolo || (!hold.empty() && !noBlend && !transNew);
        const bool plain = s.routeStrip || s.routeSolo || !hold.empty();
        const BaseMaterial base = routeBase(false, blend ? Blend : Opaque);
        VolumeBlock volume; // a liquid (scene-depth thickness) is routed without BLEND
        volume.thicknessSource = noBlend || s.routeLate ? ThicknessSource::SceneDepth : ThicknessSource::Hint;
        volume.thickness       = RouteSlabThickness;
        slabMaterial           = addDescribed(scene, "route-glass-slab", plain && !noBlend ? describe(base) : transmissive(base, volume));
        volume.thickness       = RouteSphereThickness;
        sphereMaterial         = addDescribed(scene, "route-glass-sphere", plain ? describe(base) : transmissive(base, volume));
    }
    if (!hold.empty()) {
        holdScene_ = &scene;
        // Unused: it keeps VOLUME in the feature union from the load.
        if (!transNew)
            holdVolumeMaterial_ = addDescribed(scene, "route-hold-volume", transmissive(routeBase(false, Opaque), VolumeBlock{RouteSlabThickness}));
        if (!noBlend && !transNew)
            holdGlassMaterial_ = addDescribed(scene, "route-hold-glass", transmissive(routeBase(true, Blend, RouteMixedAlpha)));
        if (hold == "tt" || hold == "tt-new") // the checker the slab's per-slot transforms sample
            holdTexture_ = textures.loadTextureFromMemory(litChecker(false).data(), LitCheckerSide, LitCheckerSide, 4, false);
        // An unused opaque carrier of the bit the edit adds (SHEEN, or the texture-transform marker), so the union holds it from the
        // load.  sheen-new and tt-new have none: their bit is new to the union.  The edit of shrink removes the carrier's SHEEN.
        if (hold == "sheen" || hold == "tt" || hold == "shrink") {
            MaterialDescription carrier = describe(routeBase(false, Opaque));
            if (hold == "tt") routeHoldTextureTransforms(carrier, holdTexture_);
            else routeHoldSheen(carrier);
            holdCarrierMaterial_ = addDescribed(scene, "route-hold-carrier", carrier);
        }
    }
    route_.push_back(addInstance(ecs, mesh_, {.position = {RoutePaneX, RouteY, 0.0f}}, paneMaterial));
    route_.push_back(addInstance(ecs, slab, {{0.0f, RouteY, 0.0f}, aboutY(RouteSlabYawDegrees), {s.mirror ? -1.0f : 1.0f, 1.0f, RouteSlabDepth}},
                                 slabMaterial));
    route_.push_back(addInstance(ecs, sphere, {.position = {RouteSphereX, RouteY, 0.0f}}, sphereMaterial));
    if (s.route == RouteMixed)
        route_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, RouteMixedPaneY, 0.0f}},
                                     addDescribed(scene, "route-mixed-pane", transmissive(routeBase(true, Blend, RouteMixedAlpha)))));
    if (s.route == RouteToggle) {
        // The pane's material is the entity's own: update() edits it.
        // /late=1: without transmission the blended pane is never routed.  /hold=trans-new: the union has no TRANSMISSION before the edit.
        const BaseMaterial base = routeBase(true, Opaque);
        MaterialDescription description = s.routeLate || transNew ? describe(base) : transmissive(base);
        if (s.routeThin) description.subsurface.emplace().weight = 1.0f; // the default mode is Thin
        ecs.addComponent(route_[0], MaterialComponent{.baseColorFactor = {RouteBaseR, RouteBaseG, RouteBaseB, 1.0f}, .roughnessFactor = 0.0f,
                                                      .blend = s.routeBlend || s.routeLateDeclared, .doubleSided = true,
                                                      .extension = std::make_shared<MaterialDescription>(std::move(description))});
    }
}

void TransparencyValidation::setupRaster(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // The emissive checker, then (unless /bg=1) one glass pane per table entry at (x, y, 0); /mirror=1 scales the first pane by -width
    // (M * S, position kept).
    addRasterBackdrop(ecs, scene, backdrop_, mesh_, s.raster == RasterBudgetPane ? kRasterWideWall : kPyramidWall);
    if (s.bg) return;
    const std::span<const RasterPane> panes = rasterPanes(s.raster);
    for (size_t k = 0; k < panes.size() && !s.rasterBack; ++k) { // /back=1: only the copy
        const RasterPane& pane = panes[k];
        MaterialDescription d  = rasterGlass(pane);
        if (s.untinted) d.base.baseColor = {1.0f, 1.0f, 1.0f, pane.alpha};
        if (s.budgetThickness > 0.0f) d.volume = VolumeBlock{.thickness = s.budgetThickness, .dispersion = s.budgetDispersion};
        if (s.budgetLiquid) d.volume = liquidVolume(0.0f);
        // /grazing=1 yaws every pane about its own Y axis so that its normal swings away from the camera.
        const float yaw = !s.grazing ? 0.0f : pane.x > 0.0f ? RasterGrazingYawDegrees : -RasterGrazingYawDegrees;
        const float width = k == 0 && s.mirror ? -pane.width : pane.width;
        rest_.push_back(addInstance(ecs, mesh_, {{pane.x, pane.y, 0.0f}, aboutY(yaw), {width, pane.height, 1.0f}},
                                    addDescribed(scene, pane.name, d)));
    }
    if (s.raster == RasterThinOverlap) { // the copy of ras-p1 behind it
        const RasterPane& copy = kRasterOverlapCopy;
        rest_.push_back(addInstance(ecs, mesh_, {.position = {copy.x, copy.y, RasterOverlapZ}, .scale = {copy.width, copy.height, 1.0f}},
                                    addDescribed(scene, copy.name, rasterGlass(copy))));
    }
}

void TransparencyValidation::setupRasterVolume(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // The slabs are instances of one cube, in rest_.  ras-absorption: one emissive quad (backdrop_), then the six slabs row by row.  The
    // other rigs: the narrow checker (backdrop_), then two yawed slabs; /mirror=1 mirrors slab 0 in its local space, the position kept.
    // ras-volume-toggle is ras-volume-slab with an entity material on slab 0 (/state=absent: no slab 0).
    const u32 cube = upload(scene, ProceduralMeshes::generateCube(VolumeCubeHalfExtent));
    const float mirror = s.mirror ? -1.0f : 1.0f;
    if (s.rasterVolume == RasterAbsorption) {
        backdrop_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, CameraY, BackdropZ},
                                                     .scale = {AbsorptionBackdropWidth, AbsorptionBackdropHeight, 1.0f}},
                                        addEmissive(scene, "ras-absorption-backdrop", AbsorptionRadiance)));
        for (size_t row = 0; row < 2; ++row)
            for (size_t column = 0; column < 3; ++column) {
                const VolumeBlock volume{.thickness = VolumeThicknessFactor, .attenuationColor = kAbsorptionColour[row],
                                         .attenuationDistance = s.absorptionClear ? DESCRIPTION_INFINITY : kAbsorptionDistance[column]};
                const u32 material = addDescribed(scene, "ras-abs-" + std::to_string(3 * row + column),
                                                 glass({.roughness = 0.0f}, AbsorptionIor, volume));
                rest_.push_back(addInstance(ecs, cube,
                    {.position = {(static_cast<float>(column) - 1.0f) * AbsorptionX, row == 0 ? AbsorptionY0 : AbsorptionY1, 0.0f},
                     .scale = {AbsorptionSide, AbsorptionSide, AbsorptionDepth}}, material));
            }
        return;
    }
    addRasterBackdrop(ecs, scene, backdrop_, mesh_, kPyramidWall);
    if (s.rasterVolume == RasterDispersion) {
        const auto slab = [&](const char* name, float dispersion, float x, float scaleX) {
            const VolumeBlock volume{.thickness = DispersionThicknessFactor, .dispersion = dispersion};
            const u32 material = addDescribed(scene, name, glass({.roughness = 0.0f}, DispersionIor, volume));
            rest_.push_back(addInstance(ecs, cube, {{x, DispersionSlabY, 0.0f}, aboutY(DispersionYaw), {scaleX, DispersionScaleY, DispersionDepth}},
                                        material));
        };
        slab("ras-dispersion-0", s.dispersion0, -DispersionSlabX, mirror * DispersionScaleX);
        slab("ras-dispersion-1", s.dispersion1, DispersionSlabX, DispersionScaleX);
        return;
    }
    const VolumeBlock volume{VolumeThicknessFactor};
    if (s.toggleState != "absent") {
        const MaterialDescription glass0 = glass({.roughness = 0.0f, .doubleSided = s.volumeDoubleSided}, VolumeSlabIor0, volume);
        const u32 material = addDescribed(scene, "ras-slab-0", glass0);
        const bool toggle  = s.rasterExit == RasterVolumeToggle;
        rest_.push_back(addInstance(ecs, cube, {{-VolumeSlabX, VolumeSlabY, 0.0f}, aboutY(VolumeSlabYaw0), {mirror, 1.0f, VolumeSlabDepth}},
                                    toggle ? 0u : material));
        if (toggle)
            ecs.addComponent(rest_.front(), MaterialComponent{.roughnessFactor = 0.0f, .blend = s.toggleState == "blend",
                                                              .extension = std::make_shared<MaterialDescription>(glass0)});
    }
    rest_.push_back(addInstance(ecs, cube, {{VolumeSlabX, VolumeSlabY, 0.0f}, aboutY(VolumeSlabYaw1), {1.0f, 1.0f, VolumeSlabDepth}},
                                addDescribed(scene, "ras-slab-1", glass({.roughness = VolumeSlabRoughness1}, VolumeSlabIor1, volume))));
}

void TransparencyValidation::setupRasterExit(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // The slab and the post are instances of one cube.  In backdrop_: the emissive checker (wide for ras-offscreen) and the post of
    // ras-foreground; in rest_: the slab and, with /emitter=, the emitter.
    const u32 cube = upload(scene, ProceduralMeshes::generateCube(VolumeCubeHalfExtent));
    if (s.rasterExit == RasterOffscreen) {
        addRasterBackdrop(ecs, scene, backdrop_, mesh_, kRasterWideWall);
        const u32 slab = addDescribed(scene, "ras-off-slab", glass({.roughness = 0.0f}, OffscreenIor, VolumeBlock{OffscreenThickness}));
        rest_.push_back(addInstance(ecs, cube, {{OffscreenSlabX, CameraY, OffscreenSlabZ}, aboutY(OffscreenSlabYaw),
                                                {OffscreenSlabWidth, OffscreenSlabHeight, OffscreenSlabDepth}}, slab));
        return;
    }
    addRasterBackdrop(ecs, scene, backdrop_, mesh_, kPyramidWall);
    backdrop_.push_back(addInstance(ecs, cube, {.position = {PostX, CameraY, PostZ}, .scale = {PostWidth, PostHeight, PostDepth}},
                                    addEmissive(scene, "ras-post", PostRadiance)));
    const u32 slab = addDescribed(scene, "ras-fg-slab", glass({.roughness = ForegroundRoughness}, ForegroundIor, VolumeBlock{ForegroundThickness}));
    const float width = s.mirror ? -ForegroundSlabWidth : ForegroundSlabWidth;
    rest_.push_back(addInstance(ecs, cube, {{0.0f, CameraY, 0.0f}, aboutY(ForegroundSlabYaw), {width, ForegroundSlabHeight, ForegroundSlabDepth}},
                                slab));
    if (!s.rasterEmitter) return;
    // The first emitter of particles-image-sparse (alpha, unlit, hard), left of the slab and in front of the checker, with a rate
    // that gives particles inside the 8-frame captures.  Created after every instance (an emitter takes no SceneStore slot).
    ParticleRigEmitter emitter = ParticleValidation::spec("particles-image-sparse").emitters.at(0);
    emitter.position              = {ForegroundEmitterX, CameraY, 0.0f};
    emitter.component.shapeExtent = {ForegroundEmitterHalf, ForegroundEmitterHalf, 0.0f};
    emitter.component.rate        = ForegroundEmitterRate;
    emitter.component.sizeStart   = ForegroundEmitterRadius;
    emitter.component.sizeEnd     = ForegroundEmitterRadius;
    if (s.rasterEmitterSoft) emitter.component.softDistance = ForegroundEmitterSoftDistance;
    rest_.push_back(addEmitter(ecs, emitter));
}

void TransparencyValidation::setupRasterLiquid(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // The bed (backdrop_) and the water (rest_) are instances of the unit plane (normal +Y); /mirror=1 scales the water's x by -1 about its
    // own centre, /hint=0 replaces it by the closed box whose top face covers the same footprint at y = 0.
    const u32 plane = upload(scene, ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1));
    BaseMaterial bed{.unlit = true}; // 8-bit sRGB texels, the material sampler's repeat: every visible lookup is interior
    bed.baseColorTexture.index = textures.loadTextureFromMemory(liquidBedTexels().data(), LiquidBedTextureSide, LiquidBedTextureSide, 4, true);
    backdrop_.push_back(addInstance(ecs, plane, {.position = {0.0f, LiquidBedY, LiquidBedZ}, .scale = {LiquidBedSide, 1.0f, LiquidBedSide}},
                                    addMaterial(scene, "ras-liquid-bed", bed)));
    // Every lit body discards the back faces of a single-sided material, so the closed box is double-sided.
    const bool box   = s.liquidHintZero;
    const u32  mesh  = box ? upload(scene, ProceduralMeshes::generateCube(0.5f)) : plane;
    const u32  water = addDescribed(scene, box ? "ras-liquid-water-0" : "ras-liquid-water",
                                    glass({.roughness = 0.0f, .doubleSided = box}, LiquidIor,
                                          liquidVolume(box ? 0.0f : LiquidHint, s.liquidDispersion)));
    const float width = s.mirror ? -LiquidWaterWidth : LiquidWaterWidth;
    rest_.push_back(addInstance(ecs, mesh, {.position = {0.0f, box ? LiquidBoxY : 0.0f, LiquidWaterZ},
                                            .scale = {width, box ? LiquidBoxHeight : 1.0f, LiquidWaterDepth}}, water));
}

void TransparencyValidation::setupLitShadow(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // Floor, pane (blended unless lit-shadow-opaque; none with /bg=1), a bar, a plate and a sphere (opaque casters), the sun.
    const u32 cube = upload(scene, ProceduralMeshes::generateCube(0.5f));
    const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(0.5f, MaterialValidation::SphereSlices, MaterialValidation::SphereStacks));
    const u32 floor = addMaterial(scene, "lit-shadow-floor", {.baseColor = grey(LitShadowFloorAlbedo), .metallic = 0.0f});
    const u32 pane = addMaterial(scene, "lit-shadow-pane", {.baseColor = grey(LitShadowPaneAlbedo, s.litAlpha), .metallic = 0.0f,
                                                            .roughness = LitShadowPaneRoughness, .alphaMode = s.litBlend ? Blend : Opaque});
    const u32 caster = addMaterial(scene, "lit-shadow-caster", {.baseColor = grey(LitShadowCasterAlbedo), .metallic = 0.0f});
    rest_.push_back(addInstance(ecs, mesh_, {.rotation = aboutX(-90.0f), .scale = {LitShadowFloorSide, LitShadowFloorSide, 1.0f}}, floor));
    if (!s.bg)
        (s.litBlend ? blended_ : rest_).push_back(addInstance(ecs, mesh_,
            {{0.0f, LitShadowPaneY, 0.0f}, aboutX(-90.0f), {LitShadowPaneSide, LitShadowPaneSide, 1.0f}}, pane));
    rest_.push_back(addInstance(ecs, cube, {.position = {-0.6f, 0.85f, 0.0f}, .scale = {0.2f, 0.2f, 3.0f}}, caster));
    rest_.push_back(addInstance(ecs, cube, {.position = {-1.4f, 0.76f, 0.8f}, .scale = {1.0f, 0.02f, 1.0f}}, caster));
    rest_.push_back(addInstance(ecs, sphere, {.position = {1.2f, 1.1f, 0.3f}}, caster));
    rest_.push_back(addSun(ecs, {0.35f, 0.85f, 0.4f}, LitShadowSunIntensity));
}

void TransparencyValidation::setupGiRoom(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // Five opaque walls, three patches (blended unless gi-room-opaque; none with /bg=1), the sun.
    const u32 cube = upload(scene, ProceduralMeshes::generateCube(0.5f));
    const std::vector<ShadowCaster> walls = TransmissiveShadowValidation::roomCasters();
    for (size_t i = 0; i < kGiRoomWalls.size(); ++i)
        rest_.push_back(addInstance(ecs, cube, {.position = walls[i].glass.center, .scale = walls[i].glass.scale},
                                    addMaterial(scene, kGiRoomWalls[i], {.baseColor = rgba(walls[i].opaqueBase), .metallic = 0.0f})));
    const u32 patch = addMaterial(scene, "gi-room-patch", {.baseColor = grey(GiRoomPatchAlbedo, s.litAlpha), .metallic = 0.0f,
                                                           .alphaMode = s.litBlend ? Blend : Opaque});
    if (!s.bg) {
        // The quad's +Z normal goes to n, its edges along (cos phi, sin phi, 0) and +Z.
        const std::array<glm::vec3, 3> normals{glm::vec3(0.0f, -1.0f, 0.0f), glm::normalize(glm::vec3(-0.6f, -0.8f, 0.0f)),
                                               glm::normalize(glm::vec3(0.6f, -0.8f, 0.0f))};
        const std::array<float, 3> xs{0.0f, -GiRoomPatchSpacing, GiRoomPatchSpacing};
        for (size_t i = 0; i < normals.size(); ++i) {
            const glm::vec3 n = normals[i];
            const glm::quat rotation = glm::angleAxis(std::atan2(n.x, -n.y), glm::vec3(0.0f, 0.0f, 1.0f)) * aboutX(90.0f);
            (s.litBlend ? blended_ : rest_).push_back(addInstance(ecs, mesh_,
                {{xs[i], GiRoomPatchY, 0.0f}, rotation, {GiRoomPatchSide, GiRoomPatchSide, 1.0f}}, patch));
        }
    }
    rest_.push_back(addSun(ecs, {0.0f, 0.35f, 0.94f}, GiRoomSunIntensity));
}

void TransparencyValidation::setupLitGrid(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    if (!s.bg) {
        const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(MaterialValidation::SphereRadius, MaterialValidation::SphereSlices,
                                                                          MaterialValidation::SphereStacks));
        const bool features = s.litMaterials == TransparencyScenarioSpec::LitMaterials::Features;
        const bool textured = s.litMaterials == TransparencyScenarioSpec::LitMaterials::Textured;
        // lit-textured registers its checkers after the four default textures.
        const auto load = [&](const std::vector<u8>& texels) {
            return textures.loadTextureFromMemory(texels.data(), LitCheckerSide, LitCheckerSide, 4, false);
        };
        const u32 checker = textured ? load(litChecker(false)) : INVALID_TEXTURE_INDEX;
        MaterialTextureRef column0 = textureSlot(TextureColorSpace::SRGB);
        column0.index = checker;
        switch (s.litColumn0) {
        case TransparencyScenarioSpec::LitColumn0::Offset: column0.transform = UvTransform{.offset = {LitTtOffset, 0.0f}}; break;
        case TransparencyScenarioSpec::LitColumn0::TtTwin:
            column0.index     = load(litChecker(true));
            column0.transform = UvTransform{.offset = {LitTtTwinPeriod, 0.0f}};
            break;
        case TransparencyScenarioSpec::LitColumn0::TtPlain: break;
        case TransparencyScenarioSpec::LitColumn0::XfCandidate:
            column0.transform = UvTransform{{LitXfCandidateOffset, 0.0f}, LitXfRotation, {LitXfScale, LitXfScale}};
            break;
        case TransparencyScenarioSpec::LitColumn0::XfTwin:
            column0.index     = load(litXfTwinChecker());
            column0.transform = UvTransform{.offset = {0.0f, LitXfTwinOffsetV}};
            break;
        }
        for (u32 row = 0; row < 5; ++row)
            for (u32 column = 0; column < 7; ++column) {
                if (features && (column == 0 || column == 6)) continue; // specular-grid-sun's five columns sit at x = -2 .. 2
                MaterialDescription d = describe({.baseColor = {0.8f, 0.35f, 0.15f, s.litAlpha}, .metallic = kLitMetallic[row],
                                                  .roughness = kLitRoughness[column], .alphaMode = s.litBlend ? Blend : Opaque});
                if (features) { // the ior 0 is the permanent Fresnel-1 mode
                    d.base.metallic  = kFeatureMetallic[row];
                    d.base.roughness = 0.35f;
                    d.specular       = SpecularBlock{kFeatureIor[column - 1], kFeatureFactor[row], kFeatureColour[row]};
                }
                if (textured) {
                    d.base.baseColor = {1.0f, 1.0f, 1.0f, s.litAlpha};
                    if (column == 0) d.base.baseColorTexture = column0;
                    else d.base.baseColorTexture.index = checker;
                    d.base.normalTexture.index = textures.getDefaultNormal();
                }
                const u32 material = addDescribed(scene, "lit-sphere-" + std::to_string(row) + '-' + std::to_string(column), d);
                (s.litBlend ? blended_ : rest_).push_back(
                    addInstance(ecs, sphere, {.position = {-3.0f + float(column), float(row), 0.0f}}, material));
            }
    }
    const u32 backPlane = addMaterial(scene, "lit-back-plane", {.baseColor = grey(LitBackPlaneAlbedo), .metallic = 0.0f});
    rest_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, LitGridCameraY, LitBackPlaneZ},
                                             .scale = {LitBackPlaneWidth, LitBackPlaneHeight, 1.0f}}, backPlane));
    rest_.push_back(addSun(ecs, {-0.8f, 0.35f, -0.3f}, 3.0f));
    rest_.push_back(addLight(ecs, {.position = {-2.0f, 2.0f, 3.0f}},
                             {.type = LightType::Point, .color = {1.0f, 0.8f, 0.6f}, .intensity = 20.0f, .range = 12.0f}));
    rest_.push_back(addLight(ecs, {.position = {2.5f, 3.5f, 2.5f}},
                             {.type = LightType::Point, .color = {0.6f, 0.8f, 1.0f}, .intensity = 20.0f, .range = 12.0f}));
    rest_.push_back(addLight(ecs, {.position = {0.0f, 5.0f, 3.0f}, .rotation = orientLight({0.0f, 3.0f, 3.0f})},
                             {.type = LightType::Spot, .intensity = 40.0f, .range = 15.0f, .innerConeAngle = glm::radians(20.0f),
                              .outerConeAngle = glm::radians(30.0f)}));
}

void TransparencyValidation::setupLitLimit(ECS& ecs, GpuScene& scene) {
    const u32 pane = addMaterial(scene, "lit-pane", {.baseColor = grey(LitPaneAlbedo), .metallic = 0.0f, .roughness = LitPaneRoughness,
                                                     .alphaMode = Blend});
    blended_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, LitPaneY, 0.0f}, .scale = {LitPaneSide, LitPaneSide, 1.0f}}, pane));
    for (u32 k = 0; k < spec_.litLights; ++k)
        rest_.push_back(addLight(ecs, {.position = {(k % 2 == 1 ? -1.0f : 1.0f) * 0.3f * float(k + 1), LitPaneY, 1.0f}},
                                 {.type = LightType::Point, .color = {kLitHue[k][0], kLitHue[k][1], kLitHue[k][2]},
                                  .intensity = LitLimitIntensity, .range = LitLimitRange}));
}

void TransparencyValidation::setupCost(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // The room (floor, back wall, left and right wall in backdrop_), unless /bg=1 the feature (panes in blended_, the glass pane or the
    // emitters in rest_), then the sun.
    const u32 room = addMaterial(scene, "cost-room", {.baseColor = grey(CostRoomAlbedo), .metallic = 0.0f, .roughness = CostRoomRoughness});
    const float depth = CostFloorNearZ - BackdropZ;
    const float midZ  = 0.5f * (BackdropZ + CostFloorNearZ);
    const float wallY = 0.5f * CostWallHeight;
    const Trs surfaces[]{{{0.0f, 0.0f, midZ}, aboutX(-90.0f), {2.0f * CostRoomHalfWidth, depth, 1.0f}},
                         {.position = {0.0f, wallY, BackdropZ}, .scale = {2.0f * CostRoomHalfWidth, CostWallHeight, 1.0f}},
                         {{-CostRoomHalfWidth, wallY, midZ}, aboutY(90.0f), {depth, CostWallHeight, 1.0f}},
                         {{CostRoomHalfWidth, wallY, midZ}, aboutY(-90.0f), {depth, CostWallHeight, 1.0f}}};
    for (const Trs& surface : surfaces) backdrop_.push_back(addInstance(ecs, mesh_, surface, room));
    if (!s.bg) {
        const std::span<const CostRect> rects = costPaneRects(s.cost);
        if (!rects.empty()) {
            const u32 pane = addMaterial(scene, "cost-pane", {.baseColor = grey(CostPaneAlbedo, CostPaneAlpha), .metallic = 0.0f,
                                                              .roughness = CostPaneRoughness, .alphaMode = Blend});
            for (const CostRect& rect : rects) {
                const WorldRect r = costQuadRect(rect.x0, rect.y0, rect.x1, rect.y1, rect.distance);
                blended_.push_back(addInstance(ecs, mesh_, {.position = r.centre, .scale = {r.size.x, r.size.y, 1.0f}}, pane));
            }
        }
        if (s.cost == CostGlassPane) {
            // A mesh of its own at world size (object scale 1, so thickness_w = thickness x 1).
            const WorldRect r = costQuadRect(kCostGlass.x0, kCostGlass.y0, kCostGlass.x1, kCostGlass.y1, kCostGlass.distance);
            MeshData quad = unitQuad();
            for (glm::vec3& p : quad.positions) p = glm::vec3(p.x * r.size.x, p.y * r.size.y, 0.0f);
            MaterialDescription d = glass({.roughness = CostGlassRoughness, .doubleSided = true}, CostGlassIor);
            if (s.costVolume) d.volume = VolumeBlock{CostGlassThickness};
            const u32 mesh = upload(scene, quad);
            rest_.push_back(addInstance(ecs, mesh, {.position = r.centre}, addDescribed(scene, "cost-glass", d)));
        }
        if (s.cost == CostParticles)
            for (const ParticleRigEmitter& emitter : costEmitters(s.costBigPool)) rest_.push_back(addEmitter(ecs, emitter));
    }
    sun_ = addSun(ecs, {CostSunX, CostSunY, CostSunZ}, CostSunIrradiance);
}

void TransparencyValidation::setupActivation(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // Opaque lit spheres row by row, the declared unused BLEND material, the pane (an entity material that update() flips) or the tiny
    // quad, then the sun.
    constexpr std::array<float, 4> paneColour{ActivationPaneR, ActivationPaneG, ActivationPaneB, ActivationPaneAlpha};
    const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(ActivationSphereRadius, ActivationSphereSlices, ActivationSphereStacks));
    const u32 sphereMaterial = addMaterial(scene, "activation-sphere", {.baseColor = grey(ActivationSphereBase), .metallic = 0.0f,
                                                                        .roughness = ActivationSphereRoughness});
    for (u32 row = 0; row < ActivationRows; ++row)
        for (u32 column = 0; column < ActivationColumns; ++column)
            spheres_.push_back(addInstance(ecs, sphere, {.position = {ActivationGridX0 + float(column) * ActivationSpacing,
                                                                     ActivationGridY0 + float(row) * ActivationSpacing, ActivationSphereZ}},
                                           sphereMaterial));
    if (s.activationGrow) spawnGrowSpheres(ecs, false); // the small opaque spheres, each with its entity material
    if (s.declared) // never referenced
        addMaterial(scene, "activation-declared", {.baseColor = paneColour, .metallic = 0.0f, .roughness = ActivationPaneRoughness,
                                                   .alphaMode = Blend});
    if (s.activation == ActivationToggle && s.state != "absent") {
        pane_ = addInstance(ecs, mesh_, {.position = {0.0f, ActivationCameraY, 0.0f},
                                         .scale = {ActivationPaneWidth, ActivationPaneHeight, 1.0f}}, 0);
        ecs.addComponent(pane_, MaterialComponent{.baseColorFactor = {ActivationPaneR, ActivationPaneG, ActivationPaneB, ActivationPaneAlpha},
                                                  .roughnessFactor = ActivationPaneRoughness, .blend = s.state == "blend"});
    }
    if (s.activation == TinyQuad && !s.bg)
        quad_ = addInstance(ecs, mesh_, {.position = {0.0f, ActivationCameraY, 0.0f}, .scale = {TinyQuadSize, TinyQuadSize, 1.0f}},
                            addMaterial(scene, "tiny-quad", {.baseColor = paneColour, .alphaMode = Blend, .doubleSided = true, .unlit = true}));
    sun_ = addSun(ecs, {ActivationSunX, ActivationSunY, ActivationSunZ}, ActivationSunIrradiance);
}

void TransparencyValidation::setupCull(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // The floor and the wall, then (not with /bg=1) the primitives in creation order and, for cull-lit-*, the sun and the point light.
    const auto placeQuad = [&](const CullQuad& q, u32 material) {
        const float width = q.mirrored ? -q.side : q.side;
        cullPrimitives_.push_back(addInstance(ecs, mesh_, {q.centre, aboutY(q.facesCamera ? 0.0f : 180.0f), {width, q.side, 1.0f}}, material));
    };
    const bool lit = s.cull == TransparencyScenarioSpec::Cull::Lit;
    const auto opaque = [&](const char* name, float level) {
        return addMaterial(scene, name, {.baseColor = grey(level), .metallic = 0.0f, .doubleSided = !lit, .unlit = !lit});
    };
    const u32 floor = opaque("cull-floor", CullFloorColour), wall = opaque("cull-wall", CullWallColour);
    rest_.push_back(addInstance(ecs, mesh_, {.rotation = aboutX(-90.0f), .scale = {CullFloorSide, CullFloorSide, 1.0f}}, floor));
    rest_.push_back(addInstance(ecs, mesh_, {.position = {0.0f, 0.5f * CullWallHeight, CullWallZ},
                                             .scale = {CullWallWidth, CullWallHeight, 1.0f}}, wall));
    if (s.bg) return;
    const auto pane = [&](const std::string& name, glm::vec3 colour, bool doubleSided) {
        return addMaterial(scene, name, {.baseColor = rgba(colour, CullAlpha), .alphaMode = Blend, .doubleSided = doubleSided, .unlit = true});
    };
    if (s.cull == TransparencyScenarioSpec::Cull::Classes) {
        const std::array<CullQuad, 8> quads = cullClassQuads();
        q5Double_ = pane("cull-q5", quads[4].colour, true);
        q5Single_ = pane("cull-q5-single", quads[4].colour, false);
        const u32 cube = upload(scene, ProceduralMeshes::generateCube(0.5f));
        for (u32 k = 0; k < 8; ++k) {
            if (k == 6) // the cube between Q6 and Q7
                cullPrimitives_.push_back(addInstance(ecs, cube, {.position = {0.0f, CullCubeY, 0.0f},
                                                                  .rotation = aboutY(CullCubeYaw) * aboutX(CullCubePitch)},
                                                      pane("cull-cube", glm::vec3(CullCubeColour), true)));
            placeQuad(quads[k], k == 4 ? (s.cullQ5Single ? q5Single_ : q5Double_)
                                       : pane("cull-q" + std::to_string(k + 1), quads[k].colour, quads[k].doubleSided));
        }
        return;
    }
    if (s.cull == TransparencyScenarioSpec::Cull::Mixed) {
        const std::array<CullQuad, 6> quads = cullMixedQuads();
        for (u32 k = 0; k < 6; ++k) placeQuad(quads[k], pane("cull-m" + std::to_string(k), quads[k].colour, quads[k].doubleSided));
        return;
    }
    BaseMaterial base{.baseColor = grey(CullLitBase), .metallic = 0.0f, .roughness = CullLitRoughness,
                      .alphaMode = s.cullLitBlend ? Blend : Opaque};
    if (s.cullNormalTex)
        base.normalTexture.index = textures.loadTextureFromMemory(cullNormalTexels().data(), CullNormalSide, CullNormalSide, 4, false);
    const u32 single = addMaterial(scene, "cull-lit-single", base);
    base.doubleSided = true;
    const u32 twoSided = addMaterial(scene, "cull-lit-double", base);
    placeQuad({.centre = {-2.0f, CullQuadY, 0.0f}, .side = CullLitSide}, single);
    placeQuad({.centre = {0.0f, CullQuadY, 0.0f}, .side = CullLitSide, .mirrored = true}, single);
    placeQuad({.centre = {2.0f, CullQuadY, 0.0f}, .side = CullLitSide, .facesCamera = false}, twoSided);
    rest_.push_back(addSun(ecs, {CullLitSunX, CullLitSunY, CullLitSunZ}, CullLitSunIrradiance));
    rest_.push_back(addLight(ecs, {.position = {CullLitPointX, CullLitPointY, CullLitPointZ}},
                             {.type = LightType::Point, .intensity = CullLitPointIntensity, .range = CullLitPointRange}));
}

void TransparencyValidation::update(float, ECS& ecs) {
    ++updates_;
    // cull-classes/toggle=1 swaps Q5's library material (double-sided <-> its single-sided twin) every CullToggleEvery updates, without
    // --material-toggle-every.
    if (spec_.cullToggle) {
        if (updates_ % CullToggleEvery != 0) return;
        MeshInstanceComponent& mi = ecs.getComponent<MeshInstanceComponent>(cullPrimitives_.at(4)); // mutable access marks the change
        mi.materialIndex          = mi.materialIndex == q5Double_ ? q5Single_ : q5Double_;
        toggleEvent_              = true;
        return;
    }
    if (toggleEvery_ == 0) return;
    // activation-toggle/grow=1: update N blends the pane, 2N destroys the small spheres, 2N + 1 spawns them blended (recycled ids, slots
    // and material records); nothing after.
    if (spec_.activationGrow) {
        if (updates_ == toggleEvery_) {
            ecs.getComponent<MaterialComponent>(pane_).blend = true; // mutable access marks the change
        } else if (updates_ == 2u * toggleEvery_) {
            for (const EntityID e : grow_) ecs.destroyEntity(e);
            grow_.clear();
        } else if (updates_ == 2u * toggleEvery_ + 1u) {
            spawnGrowSpheres(ecs, true);
        } else {
            return;
        }
        toggleEvent_ = true;
        return;
    }
    if (const std::string_view kind = spec_.routeHold; !kind.empty()) {
        // One routed delta at update N, then observed (the held count the engine reports after the previous frame's sync) until it is
        // applied; bounded like /late=1.
        if (updates_ == toggleEvery_) {
            holdRoutedAtEdit_ = observedRouted_; // the route and the union before the edit (the previous frame's sync)
            holdUnionAtEdit_  = observedUnion_;
            applyRouteHoldEdit(ecs);
            toggleEvent_  = true;
            lateAddFrame_ = observedFrame_;
            lateAwaiting_ = true;
            return;
        }
        if (!lateAwaiting_) return;
        if (observedHeld_ > 0u) {
            ++lateHeldObserved_;
            // No part of a held delta moves the route (SceneStore::setMaterial's keepForm, the held placements).
            if (observedRouted_ != holdRoutedAtEdit_ && !holdRouteMoved_) {
                std::printf("ROUTE-HOLD FAIL %.*s the route moved while held: routed instances %u at frame %llu (%u before the edit)\n",
                            static_cast<int>(kind.size()), kind.data(), observedRouted_, static_cast<unsigned long long>(observedFrame_),
                            holdRoutedAtEdit_);
                std::fflush(stdout);
                holdRouteMoved_ = true;
            }
            // nb-liquid-rebuild: a run-time rebuild at the first update that observes the delta held; the route checks after it count.
            if (holdRebuildFrame_ != 0u && observedFrame_ > holdRebuildFrame_) ++holdChecksAfterRebuild_;
            if (kind == "nb-liquid-rebuild" && holdRebuildFrame_ == 0u) {
                flipHoldVolumeSides();
                holdRebuildFrame_ = observedFrame_;
                toggleEvent_      = true;
                std::printf("ROUTE-HOLD %.*s rebuild at frame %llu\n", static_cast<int>(kind.size()), kind.data(),
                            static_cast<unsigned long long>(observedFrame_));
                std::fflush(stdout);
            }
            if (updates_ >= toggleEvery_ + lateBound_) {
                std::printf("ROUTE-HOLD FAIL %.*s add-frame %llu still held at frame %llu (bound %u frames)\n", static_cast<int>(kind.size()),
                            kind.data(), static_cast<unsigned long long>(lateAddFrame_), static_cast<unsigned long long>(observedFrame_), lateBound_);
                std::fflush(stdout);
                lateAwaiting_ = false;
            }
            return;
        }
        lateAwaiting_ = false;
        std::printf("ROUTE-HOLD %.*s add-frame %llu applied-frame %llu held-observed %u\n", static_cast<int>(kind.size()), kind.data(),
                    static_cast<unsigned long long>(lateAddFrame_), static_cast<unsigned long long>(observedFrame_ - 1u), lateHeldObserved_);
        // Every update that observed the delta held also checked the route.
        std::printf("ROUTE-HOLD %.*s routed-at-edit %u held-checks %u moved %u\n", static_cast<int>(kind.size()), kind.data(), holdRoutedAtEdit_,
                    lateHeldObserved_, holdRouteMoved_ ? 1u : 0u);
        // The union after the sync that applied the edit (--transparency off: the non-BLEND part applies on the edit frame).
        std::printf("ROUTE-HOLD %.*s union-at-edit 0x%08x union-at-apply 0x%08x\n", static_cast<int>(kind.size()), kind.data(), holdUnionAtEdit_,
                    observedUnion_);
        if (kind == "nb-liquid-rebuild")
            std::printf("ROUTE-HOLD %.*s rebuild-frame %llu checks-after-rebuild %u\n", static_cast<int>(kind.size()), kind.data(),
                        static_cast<unsigned long long>(holdRebuildFrame_), holdChecksAfterRebuild_);
        std::fflush(stdout);
        return;
    }
    if (spec_.routeLate) { // one BLEND add, one un-routing edit, nothing after
        const auto unroute = [&] {
            ecs.destroyEntity(route_[1]); // the slab and the sphere: removing the routed instances is never held
            ecs.destroyEntity(route_[2]);
            route_.resize(1);
            toggleEvent_ = true;
        };
        if (spec_.routeLateDeclared) { // the reference: no add, the un-routing edit one update after the add's update
            if (updates_ != toggleEvery_ + 1u) return;
            unroute();
            std::printf("ROUTE-LATE declared unroute-frame %llu\n", static_cast<unsigned long long>(observedFrame_));
            std::fflush(stdout);
            return;
        }
        if (updates_ == toggleEvery_) {
            ecs.getComponent<MaterialComponent>(route_[0]).blend = true; // the pane (mutable access marks the change)
            toggleEvent_  = true;
            lateAddFrame_ = observedFrame_;
            lateAwaiting_ = true;
            return;
        }
        // The un-routing edit only once the add has been APPLIED (the held count the engine reports after the previous frame's sync is 0
        // again), so the run proves the gate's hold: the add's sync is the frame before this one.  Bounded: an add still held
        // LateApplyBound updates later is a failure (a non-allowlisted line), and nothing is un-routed.
        if (!lateAwaiting_) return;
        if (observedHeld_ > 0u) {
            ++lateHeldObserved_;
            if (updates_ >= toggleEvery_ + lateBound_) {
                std::printf("ROUTE-LATE FAIL add-frame %llu still held at frame %llu (bound %u frames)\n",
                            static_cast<unsigned long long>(lateAddFrame_), static_cast<unsigned long long>(observedFrame_), lateBound_);
                std::fflush(stdout);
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
    // The other toggles edit one entity material at the updates N, 2N, ...  A flip of activation-toggle due while a gated BLEND edit is
    // still held (observeBlendGate's count after the previous sync) waits for its apply (testbench/toggle_schedule.h).
    const bool activation = !spec_.activation.empty();
    if (activation ? !paneSchedule_.update(observedHeld_ > 0u) : updates_ % toggleEvery_ != 0) return;
    const EntityID     target = activation ? pane_ : spec_.rasterExit.empty() ? route_.front() : rest_.front(); // rest_: slab 0
    MaterialComponent& m      = ecs.getComponent<MaterialComponent>(target); // mutable access marks the change
    if (spec_.routeStrip) std::swap(m.extension, routeStripped_); // the extension removed / restored
    else m.blend = !m.blend;
    toggleEvent_ = true;
}

void TransparencyValidation::applyRouteHoldEdit(ECS& ecs) {
    const std::string_view kind = spec_.routeHold;
    // Library edits go through GpuScene::setMaterialDescription (SceneStore re-derives the library on the next sync); entity edits through
    // mutable ECS access.
    const u32 slabMaterial = std::as_const(ecs).getComponent<MeshInstanceComponent>(route_[1]).materialIndex;
    const auto addSphere = [&](u32 material) {
        const u32 mesh = std::as_const(ecs).getComponent<MeshInstanceComponent>(route_[2]).meshHandle;
        route_.push_back(addInstance(ecs, mesh, {.position = {0.0f, RouteMixedPaneY, 0.0f}}, material));
    };
    const VolumeBlock liquid{.thickness = RouteSlabThickness, .thicknessSource = ThicknessSource::SceneDepth};
    if (kind == "trans" || kind == "trans-new") {
        editHoldMaterial(slabMaterial, transmissive(routeBase(false, Blend)));
    } else if (kind == "liquid") {
        editHoldMaterial(slabMaterial, transmissive(routeBase(false, Blend), liquid));
    } else if (kind == "rebuild") { // the double-sided flip changes the slab's cull class: a SceneStore rebuild
        editHoldMaterial(slabMaterial, transmissive(routeBase(true, Blend)));
    } else if (kind == "thick") {
        ecs.getComponent<MaterialComponent>(route_[0]).extension = // mutable access marks the change
            std::make_shared<MaterialDescription>(transmissive(routeBase(true, Opaque), liquid));
    } else if (kind == "spawn") {
        addSphere(holdGlassMaterial_);
    } else if (kind == "own") {
        addSphere(0u);
        ecs.addComponent(route_.back(), MaterialComponent{
            .baseColorFactor = {RouteBaseR, RouteBaseG, RouteBaseB, RouteMixedAlpha}, .roughnessFactor = 0.0f, .blend = true, .doubleSided = true,
            .extension = std::make_shared<MaterialDescription>(transmissive(routeBase(true, Blend, RouteMixedAlpha)))});
    } else if (kind == "move") {
        ecs.getComponent<MeshInstanceComponent>(route_[2]).materialIndex = holdGlassMaterial_; // the sphere (mutable access marks the change)
    } else if (kind == "sheen" || kind == "sheen-new" || kind == "shrink") {
        // shrink: first the unused carrier loses its SHEEN (an opaque library edit, never held: the union shrinks at this sync), then
        // sheen's pane edit, held, whose release brings SHEEN back.  The frames between serve the smaller union.
        if (kind == "shrink") editHoldMaterial(holdCarrierMaterial_, describe(routeBase(false, Opaque)));
        // The pane's entity material becomes blended with a lobe bit it lacks (SHEEN): a new BLEND record that adds a routed form, held
        // whole by whichever half is closed.
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(route_[0]); // mutable access marks the change
        MaterialDescription d = transmissive(routeBase(true, Blend));
        routeHoldSheen(d);
        m.blend     = true;
        m.extension = std::make_shared<MaterialDescription>(std::move(d));
    } else if (kind == "tt" || kind == "tt-new") {
        // The slab's library material gains transmission (routed: it is blended) and per-slot texture transforms (the record's
        // MATERIAL_FLAG_TEXTURE_TRANSFORM).
        MaterialDescription d = transmissive(routeBase(false, Blend));
        routeHoldTextureTransforms(d, holdTexture_);
        editHoldMaterial(slabMaterial, d);
    } else if (kind == "nb-spawn") {
        addSphere(slabMaterial); // a sphere of the routed liquid already drawn
    } else if (kind == "nb-glass") {
        // The drawn liquid becomes blended glass -- Blend, the same transmission and volume, the thickness a hint (no scene thickness):
        // routed before and after with the same feature bits, so the edit adds no routed form; only BLEND is new.
        editHoldMaterial(slabMaterial, transmissive(routeBase(false, Blend), VolumeBlock{RouteSlabThickness}));
    } else if (kind == "nb-rebuild") {
        flipHoldVolumeSides();
    } else if (kind == "nb-liquid-rebuild") {
        // The drawn liquid becomes a plain blended material (no transmission: unrouted once applied), held whole because its drawn record
        // is routed; update() then forces a rebuild while it is held.
        editHoldMaterial(slabMaterial, describe(routeBase(false, Blend)));
    } else {
        throw std::logic_error("route-toggle/hold: unknown kind");
    }
    std::printf("ROUTE-HOLD %.*s edit at frame %llu\n", static_cast<int>(kind.size()), kind.data(), static_cast<unsigned long long>(observedFrame_));
    std::fflush(stdout);
}

void TransparencyValidation::flipHoldVolumeSides() {
    // The unused route-hold-volume's double-sided flag flipped: a run-time SceneStore rebuild (GpuScene's material edit flips a cull class)
    // that changes no drawn record.
    MaterialDescription d = holdScene_->materialDescriptions()[holdVolumeMaterial_];
    d.base.doubleSided = !d.base.doubleSided;
    editHoldMaterial(holdVolumeMaterial_, d);
}

void TransparencyValidation::editHoldMaterial(u32 material, const MaterialDescription& description) {
    if (!holdScene_->setMaterialDescription(material, description)) throw std::logic_error("route-toggle/hold: a material edit failed");
}

void TransparencyValidation::spawnGrowSpheres(ECS& ecs, bool blend) {
    MeshInstanceComponent mi;
    mi.meshHandle    = std::as_const(ecs).getComponent<MeshInstanceComponent>(spheres_.front()).meshHandle;
    mi.materialIndex = 0;
    mi.setVisible(true);
    mi.setCastsShadows(true);
    // Single-sided, the grid spheres' cull class: the spawn reuses their bucket's slots.
    const MaterialComponent material{.baseColorFactor = {ActivationPaneR, ActivationPaneG, ActivationPaneB, blend ? ActivationGrowAlpha : 1.0f},
                                     .roughnessFactor = ActivationPaneRoughness, .blend = blend};
    for (u32 row = 0; row < ActivationGrowRows; ++row)
        for (u32 column = 0; column < ActivationGrowColumns; ++column) {
            const Trs pose{.position = {ActivationGrowX0 + float(column) * ActivationGrowSpacing,
                                        ActivationGrowY0 + float(row) * ActivationGrowSpacing, ActivationGrowZ},
                           .scale = glm::vec3(ActivationGrowScale)};
            const EntityID e = ecs.createEntity();
            ecs.addComponent(e, TransformComponent{.worldMatrix = pose.matrix()});
            ecs.addComponent(e, MeshInstanceComponent(mi));
            ecs.addComponent(e, MaterialComponent(material));
            grow_.push_back(e);
        }
}

void TransparencyValidation::observeBlendGate(u64 frame, u32 heldBlendMaterials) {
    observedFrame_ = frame;
    observedHeld_  = heldBlendMaterials;
}

void TransparencyValidation::teardown(ECS& ecs, GpuScene&) {
    for (const std::vector<EntityID>* list : {&blended_, &backdrop_, &route_, &cullPrimitives_, &rest_, &spheres_, &grow_})
        for (const EntityID e : *list) ecs.destroyEntity(e);
    for (const EntityID e : {occluder_, light_, pane_, quad_, sun_}) ecs.destroyEntity(e); // no-op for INVALID_ENTITY
}

CameraSetup TransparencyValidation::getDefaultCamera() const {
    if (const TransparencyScenarioSpec::Cull cull = spec_.cull; cull != TransparencyScenarioSpec::Cull::None) {
        if (cull == TransparencyScenarioSpec::Cull::Lit) return {{0.0f, CullLitCameraY, CullLitCameraZ}, {0.0f, CullLitCameraY, 0.0f}, CullLitCameraZ, false};
        return {{0.0f, CullCameraY, CullCameraZ}, {0.0f, CullCameraY, 0.0f}, CullCameraZ, false};
    }
    if (!spec_.activation.empty()) return {{0.0f, ActivationCameraY, ActivationCameraZ}, {0.0f, ActivationCameraY, 0.0f}, ActivationCameraZ, false};
    if (spec_.lit == TransparencyScenarioSpec::Lit::Shadow)
        return {{0.0f, LitShadowCameraY, LitShadowCameraZ}, {0.0f, LitShadowPaneY, 0.0f}, LitShadowCameraDistance, false};
    if (spec_.lit == TransparencyScenarioSpec::Lit::GiRoom)
        return {{0.0f, GiRoomCameraY, GiRoomCameraZ}, {0.0f, GiRoomTargetY, 0.0f}, GiRoomCameraDistance, false};
    if (const TransparencyScenarioSpec::Lit lit = spec_.lit; lit != TransparencyScenarioSpec::Lit::None) {
        if (lit == TransparencyScenarioSpec::Lit::Grid) return {{0.0f, LitGridCameraY, LitGridCameraZ}, {0.0f, LitGridCameraY, 0.0f}, LitGridCameraZ, false};
        return {{0.0f, LitPaneY, LitPaneCameraZ}, {0.0f, LitPaneY, 0.0f}, LitPaneCameraZ, false};
    }
    if (spec_.clipOrbit) // the orbit at phi = 0
        return {{0.0f, ClipOrbitHeight, ClipOrbitCentreZ + ClipOrbitRadius}, {0.0f, ClipOrbitCentreY, ClipOrbitCentreZ}, ClipOrbitDistance, false};
    if (spec_.paneRoom) return {{0.0f, PaneRoomCameraY, PaneRoomCameraZ}, {0.0f, PaneRoomTargetY, 0.0f}, PaneRoomCameraDistance, false};
    if (!spec_.fog.empty()) return {{0.0f, FogCameraY, 0.0f}, {0.0f, FogCameraY, -1.0f}, 1.0f, false};
    if (spec_.pyramidChecker || !spec_.route.empty() || !spec_.raster.empty() || !spec_.rasterVolume.empty() || !spec_.rasterExit.empty())
        return {{0.0f, CameraY, PyramidCameraZ}, {0.0f, CameraY, 0.0f}, PyramidCameraZ, false};
    if (!spec_.rasterLiquid.empty()) return {{0.0f, LiquidCameraY, LiquidCameraZ}, {0.0f, 0.0f, LiquidTargetZ}, LiquidCameraDistance, false};
    return {{0.0f, CameraY, CameraZ}, {0.0f, CameraY, 0.0f}, CameraZ, false};
}

bool TransparencyValidation::scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut) const {
    cut = false; // a continuous orbit: never a camera cut
    if (!spec_.clipOrbit || !std::isfinite(t)) return false;
    clipOrbitCamera(t, position, target);
    return true;
}
} // namespace phosphor
