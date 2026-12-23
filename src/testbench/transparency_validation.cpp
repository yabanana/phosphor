#include "testbench/transparency_validation.h"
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

bool isPlaneRig(std::string_view base) { return base.rfind("oit-planes-", 0) == 0 || base == "oit-occluded"; }
bool isLitRig(std::string_view base) { return base.size() == 12 && base.rfind("oit-planes-", 0) == 0 && base.back() >= '1' && base.back() <= '4'; }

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
            // /routed=1: the slab and the sphere blended and the cells lit, so the pane is the last featured material that can
            // reach the visibility buffer.  /blend=1: the pane blended at the load.  /thin=1: a thin subsurface lobe on it.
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
            if (rest == "tt-twin=1") s.litTtTwin = true;
            else if (rest == "tt-plain=1") s.litTtPlain = true;
            else if (rest == "xf-candidate=1") s.litXfCandidate = true;
            else if (rest == "xf-twin=1") s.litXfTwin = true;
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
    u32 lattice = 0; // the N of /n=N
    const bool fields = takeFields(scenario, [&](std::string_view field) {
        if (field == "bg=1") return s.bg = true;
        if (field == "dup=1") return isPlaneRig(rig) && (s.dup = true);
        if (field == "light=1") return isLitRig(rig) && (s.light = true);
        if (field.starts_with("n=")) return rig == "oit-quads" && parseQuadCount(field.substr(2), lattice);
        if (rig != "oit-quads" && rig != "oit-absorbers") return false;
        if (field == "order=sorted") s.quadOrder = Spec::QuadOrder::Sorted;
        else if (field == "order=front") s.quadOrder = Spec::QuadOrder::Front;
        else return false;
        return true;
    });
    const bool ordered = s.quadOrder != Spec::QuadOrder::Generated;
    if (!fields || (s.light && s.dup) || (lattice != 0 && ordered)) return std::nullopt;
    s.planes   = planeCountOf(rig);
    s.occluder = rig == "oit-occluded";
    if (rig == "oit-quads") {
        s.quads        = lattice != 0 ? lattice : T::QuadCount;
        s.latticeQuads = lattice != 0;
    } else if (rig == "oit-absorbers") {
        s.quads     = T::QuadCount / 2;
        s.absorbers = true;
    }
    s.planeHalfExtent = s.light ? T::LitPlaneHalfExtent : T::PlaneHalfExtent;
    if (s.light) {
        MaterialPointLight light;
        light.position  = T::lightPosition();
        light.intensity = T::LightIntensity;
        light.range     = T::LightRange;
        s.pointLights.push_back(light);
    }
    return s;
}

// Adds a library material authored as a description.  addMaterial stores a record as given, so the description route builds it: the
// base fields, the double-sided, unlit and blend bits, the slot defaults and the support report.
u32 addDescribed(GpuScene& scene, const std::string& name, const MaterialDescription& d) {
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// A double-sided library material.  Without `lit` GpuScene lowers it onto the emission path, as the glTF loader does for
// KHR_materials_unlit.
u32 addLibraryMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool lit, bool blend) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.doubleSided = true;
    d.base.unlit = !lit;
    d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    return addDescribed(scene, name, d);
}

// The lit material of cull-lit's L1..L3: base CullLitBase, roughness CullLitRoughness, metallic 0, alpha 1, the normal texture
// `normalTexture` (INVALID_TEXTURE_INDEX: none).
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
    return addDescribed(scene, name, d);
}

// The description of a route material: base colour RouteBase* with `alpha`, metallic 0, roughness 0, lit, and (transmission) factor 1
// with a volume of mesh-local `thickness` when it is positive.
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

// The sheen block of route-toggle/hold=sheen and the per-slot transforms of hold=tt (base colour scaled, emissive rotated).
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

u32 addRouteMaterial(GpuScene& scene, const std::string& name, bool doubleSided, bool blend, float alpha, bool transmission, float thickness) {
    return addDescribed(scene, name, routeDescription(doubleSided, blend, alpha, transmission, thickness));
}

// A lit, single-sided library material.
u32 addLitMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, float metallic, float roughness, bool blend) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = metallic;
    d.base.roughness = roughness;
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    return addDescribed(scene, name, d);
}

// The cost glass: base (1, 1, 1, 1), metallic 0, double-sided, lit, opaque, transmission factor 1, and (volume) a volume block without
// attenuation.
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
    return addDescribed(scene, "cost-glass", d);
}

// specular-grid-sun's sphere of (row, column): copper, roughness 0.35, metallic per row, KHR_materials_ior per column (0 = the permanent
// Fresnel-1 mode), KHR_materials_specular factor and colour per row; single-sided.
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
    return addDescribed(scene, name, d);
}

// The lit-textured sphere: base colour factor (1, 1, 1, alpha) times `baseTexture`, the constant normal `normalTexture`, lit-grid's
// metallic per row and roughness per column.  `transform` goes on the base colour slot only: a per-slot transform, applied on the GPU.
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
    return addDescribed(scene, name, d);
}

// An emissive checker cell material: base (0, 0, 0, 1), metallic 0, roughness 1, emissive = radiance, opaque, single-sided, lit.
u32 addRasterChecker(GpuScene& scene, const std::string& name, float radiance) {
    MaterialDescription d;
    d.base.baseColor = {0.0f, 0.0f, 0.0f, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.emissive = {radiance, radiance, radiance};
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    return addDescribed(scene, name, d);
}

// A thin glass pane: metallic 0, double-sided, a transmission block, an ior in the specular block and no volume block (thickness 0).
MaterialDescription rasterGlass(const RasterPane& pane) {
    MaterialDescription d;
    d.base.baseColor = {pane.r, pane.g, pane.b, pane.alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = pane.roughness;
    d.base.doubleSided = true;
    d.base.unlit = false;
    d.base.alphaMode = pane.blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
    d.transmission = TransmissionBlock{pane.transmission};
    d.specular.emplace();
    d.specular->ior = pane.ior;
    return d;
}

// A glass slab: base (1, 1, 1, 1), metallic 0, lit, opaque, transmission factor 1 and a volume block.  The thickness factor is in
// mesh-local units, the attenuation distance in world units (+inf: no attenuation).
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

u32 addVolumeGlass(GpuScene& scene, const std::string& name, float ior, float roughness, bool doubleSided,
                   const std::array<float, 3>& attenuationColour, float attenuationDistance,
                   float thicknessFactor = TransparencyValidation::VolumeThicknessFactor) {
    return addDescribed(scene, name,
                        volumeDescription(ior, roughness, doubleSided, attenuationColour, attenuationDistance, thicknessFactor));
}

// The volume block of a liquid: thickness hint `hint` (mesh-local) and the scene depth as the thickness source.
VolumeBlock liquidVolume(float hint) {
    VolumeBlock v;
    v.thickness           = hint;
    v.attenuationColor    = {TransparencyValidation::LiquidAttenuationR, TransparencyValidation::LiquidAttenuationG,
                             TransparencyValidation::LiquidAttenuationB};
    v.attenuationDistance = TransparencyValidation::LiquidAttenuationDistance;
    v.thicknessSource     = ThicknessSource::SceneDepth;
    return v;
}

// The water: base (1, 1, 1, 1), metallic 0, roughness 0, lit, opaque, transmission factor 1 and a liquid volume block.  Every lit body
// discards the back faces of a single-sided material, so the closed box of /hint=0 needs `doubleSided`.
u32 addLiquidWater(GpuScene& scene, const std::string& name, float hint, bool doubleSided, float dispersion) {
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
    d.volume->dispersion = dispersion;
    return addDescribed(scene, name, d);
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

// The bed: unlit, with the generated base colour texture (8-bit sRGB, the material sampler's repeat: every visible lookup is interior).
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
    return addDescribed(scene, "ras-liquid-bed", d);
}

// A dispersive slab of ras-dispersion: single-sided smooth glass without attenuation.
u32 addDispersionGlass(GpuScene& scene, const std::string& name, float dispersion) {
    MaterialDescription d = volumeDescription(TransparencyValidation::DispersionIor, 0.0f, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY,
                                              TransparencyValidation::DispersionThicknessFactor);
    d.volume->dispersion = dispersion;
    return addDescribed(scene, name, d);
}

// An unlit blended pane.
u32 addPaneMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool doubleSided) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.doubleSided = doubleSided;
    d.base.unlit = true;
    d.base.alphaMode = MaterialAlphaMode::Blend;
    return addDescribed(scene, name, d);
}

// A lit blended pane of clip-blend-orbit, `baseTexture` on the base colour slot (INVALID_TEXTURE_INDEX: none).
u32 addClipPaneMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool doubleSided, u32 baseTexture) {
    MaterialDescription d;
    d.base.baseColor = {colour.x, colour.y, colour.z, alpha};
    d.base.metallic = 0.0f;
    d.base.roughness = TransparencyValidation::ClipPaneRoughness;
    d.base.doubleSided = doubleSided;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Blend;
    d.base.baseColorTexture.index = baseTexture;
    return addDescribed(scene, name, d);
}

// Pane G of clip-glass-orbit: base colour (1, 1, 1, 1) times `baseTexture`, metallic 0, double-sided, lit, opaque, transmission 1, no
// volume block (thickness 0).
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
    return addDescribed(scene, "clip-glass-orbit-pane-g", d);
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

u32 upload(GpuScene& scene, const MeshData& m) {
    return scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices);
}

// A visible, static, shadow-casting instance.
EntityID addStaticInstance(ECS& ecs, u32 mesh, glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{position, rotation, scale}.matrix()});
    MeshInstanceComponent mi;
    mi.meshHandle    = mesh;
    mi.materialIndex = material;
    mi.setVisible(true);
    mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
    mi.setStatic(true);
    ecs.addComponent(e, MeshInstanceComponent(mi));
    return e;
}

EntityID addLight(ECS& ecs, const Trs& pose, const LightComponent& light) {
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = pose.matrix()});
    ecs.addComponent(e, LightComponent(light));
    return e;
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
            cells.push_back(addStaticInstance(ecs, mesh,
                {wall.x0 + (float(column) + 0.5f) * wall.cell, wall.y0 + (float(row) + 0.5f) * wall.cell, wall.z},
                glm::quat(1, 0, 0, 0), {wall.cell, wall.cell, 1.0f}, (row + column) % 2 == 0 ? even : odd));
}

// The emissive checker behind the raster rigs.
void addRasterBackdrop(ECS& ecs, GpuScene& scene, std::vector<EntityID>& cells, u32 mesh, const CheckerWall& wall) {
    const u32 bright = addRasterChecker(scene, "ras-checker-bright", TransparencyValidation::PyramidBright);
    const u32 dim    = addRasterChecker(scene, "ras-checker-dim", TransparencyValidation::PyramidDim);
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
    if (mesh_ != ~0u) throw std::logic_error("Transparency fixture already set up");
    // A bench set up again (--switch-every) runs its schedule from update 0.
    updates_ = 0;
    toggleEvent_ = false;
    observedFrame_ = lateAddFrame_ = 0;
    observedHeld_ = lateHeldObserved_ = 0;
    observedRouted_ = holdRoutedAtEdit_ = holdRouteChecks_ = 0;
    observedUnion_ = holdUnionAtEdit_ = 0;
    holdRouteMoved_ = false;
    holdRebuildFrame_ = 0;
    holdChecksAfterRebuild_ = 0;
    lateAwaiting_ = lateFailed_ = false;
    textures.createDefaultTextures(); // idempotent; the materials reference none of them
    const TransparencyScenarioSpec& s = spec_;
    mesh_ = upload(scene, unitQuad());

    if (s.paneRoom) return setupPaneRoom(ecs, scene, textures);
    if (!s.fog.empty()) return setupFog(ecs, scene);
    if (s.pyramidChecker) return setupPyramid(ecs, scene);
    if (!s.route.empty()) return setupRoute(ecs, scene, textures);
    if (!s.raster.empty()) return setupRaster(ecs, scene);
    if (!s.rasterVolume.empty()) return setupRasterVolume(ecs, scene);
    if (!s.rasterExit.empty()) return setupRasterExit(ecs, scene);
    if (!s.rasterLiquid.empty()) return setupRasterLiquid(ecs, scene, textures);
    if (s.lit != TransparencyScenarioSpec::Lit::None) return setupLit(ecs, scene, textures);
    if (!s.cost.empty()) return setupCost(ecs, scene);
    if (!s.activation.empty()) return setupActivation(ecs, scene);
    if (s.cull != TransparencyScenarioSpec::Cull::None) return setupCull(ecs, scene, textures);
    setupPlanes(ecs, scene);
}

void TransparencyValidation::setupPlanes(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // Opaque backdrop: 44 x 24 cells of 0.4 m centred on (0, 1) at z = -3, two checker colours (unlit; lit with /light=1).
    const u32 materialA = addLibraryMaterial(scene, "oit-backdrop-a", backdropColour(0, 0), 1.0f, s.light, false);
    const u32 materialB = addLibraryMaterial(scene, "oit-backdrop-b", backdropColour(1, 0), 1.0f, s.light, false);
    constexpr CheckerWall wall{-0.5f * CellSize * float(CheckerColumns), CameraY - 0.5f * CellSize * float(CheckerRows), BackdropZ,
                               CellSize, CheckerColumns, CheckerRows};
    addCheckerWall(ecs, backdrop_, mesh_, wall, materialA, materialB);

    auto placeQuad = [&](const TransparencyQuad& q, u32 material) {
        const WorldRect r = quadWorldRect(q);
        return addStaticInstance(ecs, mesh_, r.centre, glm::quat(1, 0, 0, 0), {r.size.x, r.size.y, 1.0f}, material);
    };
    if (s.occluder) {
        const TransparencyQuad q = occluderQuad();
        occluder_ = placeQuad(q, addLibraryMaterial(scene, "oit-occluder", q.colour, q.alpha, s.light, false));
    }
    if (s.partialRender) {
        // P_far, the bursts (ONE grid mesh, identical transforms: equal sort keys, ties by slot), P_near, created in that order (the
        // submission order after the sort); /bg=1 creates none of them.
        listing_ = listing(s);
        if (s.partialFar) {
            const TransparencyQuad q = partialFarQuad();
            blended_.push_back(placeQuad(q, addLibraryMaterial(scene, "oit-partial-far", q.colour, q.alpha, false, true)));
        }
        if (s.partialBursts > 0) {
            const u32 gridMesh = upload(scene, burstGrid());
            const TransparencyQuad q = partialBurstQuad();
            const u32 material = addLibraryMaterial(scene, "oit-partial-burst", q.colour, q.alpha, false, true);
            const WorldRect r = quadWorldRect(q);
            for (u32 k = 0; k < s.partialBursts; ++k)
                blended_.push_back(addStaticInstance(ecs, gridMesh, r.centre, glm::quat(1, 0, 0, 0), {r.size.x, r.size.y, 1.0f}, material));
        }
        if (s.partialNear) {
            const TransparencyQuad q = partialNearQuad();
            blended_.push_back(placeQuad(q, addLibraryMaterial(scene, "oit-partial-near", q.colour, q.alpha, false, true)));
        }
        // The particles-budget emitter, created after every instance (an emitter entity takes no SceneStore slot).
        if (s.partialParticles) lit_.push_back(addEmitter(ecs, ParticleValidation::spec("particles-budget").emitters.at(0)));
        return;
    }

    // Blended primitives: one library material per plane or quad, created in the order of the listing, instantiated in the
    // creation order of --debug-oit-order (one shared mesh and one bucket: the slot order, the tie order of the transparent sort).
    listing_ = listing(s);
    const std::vector<TransparencyQuad> quads = s.latticeQuads ? latticeQuads(s.quads) : generateQuads(QuadSeed);
    const std::vector<TransparencyPlane> table = planeTable();
    std::vector<u32> planeMaterial(8, ~0u), quadMaterial(std::max(QuadCount, s.quads), ~0u);
    for (const u32 index : listing_) {
        if (s.quads == 0) {
            if (planeMaterial[index] == ~0u) {
                const TransparencyPlane& p = table[index];
                planeMaterial[index] = addLibraryMaterial(scene, "oit-plane-" + std::to_string(index),
                                                          s.light ? p.colour * LitColourScale : p.colour, p.alpha, s.light, true);
            }
        } else if (quadMaterial[index] == ~0u) {
            const TransparencyQuad& q = quads[index];
            quadMaterial[index] = addLibraryMaterial(scene, "oit-quad-" + std::to_string(index),
                                                     s.absorbers ? glm::vec3(0.0f) : q.colour, q.alpha, s.light, true);
        }
    }
    std::vector<u32> created;
    for (const u32 position : creationOrder(static_cast<u32>(listing_.size()), order_)) {
        const u32 index = listing_[position];
        created.push_back(index);
        if (s.quads == 0) {
            const TransparencyPlane& p = table[index];
            const float edge = 2.0f * s.planeHalfExtent;
            blended_.push_back(addStaticInstance(ecs, mesh_, {0.0f, CameraY, 0.0f}, planeRotation(p), {edge, edge, 1.0f},
                                                 planeMaterial[index]));
        } else {
            blended_.push_back(placeQuad(quads[index], quadMaterial[index]));
        }
    }
    listing_ = std::move(created);

    // The lit variant's point light is created after every instance (a light entity takes no SceneStore slot).
    for (const MaterialPointLight& point : s.pointLights)
        light_ = addLight(ecs, {.position = point.position},
                          {.type = LightType::Point, .intensity = point.intensity, .range = point.range});
}

void TransparencyValidation::setupPaneRoom(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // The floor checks row by row from (-8, -8), the back wall (both in backdrop_), the panes unless /bg=1 (A then B, in blended_), then
    // the sun and the point light (lit_; a light takes no SceneStore slot).
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
    const u32 dark   = addLitMaterial(scene, "pane-room-check-dark", glm::vec3(PaneRoomCheckDark), 1.0f, 0.0f, PaneRoomRoughness, false);
    const u32 bright = addLitMaterial(scene, "pane-room-check-bright", glm::vec3(PaneRoomCheckBright), 1.0f, 0.0f, PaneRoomRoughness, false);
    const u32 wall   = addLitMaterial(scene, "pane-room-wall", glm::vec3(PaneRoomWallBase), 1.0f, 0.0f, PaneRoomRoughness, false);
    const float origin = -0.5f * float(PaneRoomChecks) * PaneRoomCheck; // -8 m: the floor is centred on the origin
    for (u32 row = 0; row < PaneRoomChecks; ++row)
        for (u32 column = 0; column < PaneRoomChecks; ++column)
            backdrop_.push_back(addStaticInstance(ecs, mesh_,
                {origin + (float(column) + 0.5f) * PaneRoomCheck, 0.0f, origin + (float(row) + 0.5f) * PaneRoomCheck},
                up, {PaneRoomCheck, PaneRoomCheck, 1.0f},
                (column + row) % 2 == 0 ? dark : bright));
    if (s.clipGlass) {
        // The back wall is a checker of the floor's two materials; pane G, raster glass at pane A's placement, is in lit_.
        constexpr CheckerWall glassWall{-0.5f * PaneRoomWallWidth, 0.0f, PaneRoomWallZ, ClipGlassWallCell, int(ClipGlassWallColumns),
                                        int(ClipGlassWallRows)};
        addCheckerWall(ecs, backdrop_, mesh_, glassWall, dark, bright);
        const u32 checker = textures.loadTextureFromMemory(clipChecker().data(), ClipCheckerWidth, ClipCheckerHeight, 4, false);
        lit_.push_back(addStaticInstance(ecs, mesh_, {PaneAX, PaneAY, PaneAZ}, identity, {PaneAWidth, PaneAHeight, 1.0f},
                                         addClipGlassMaterial(scene, checker)));
    } else {
        backdrop_.push_back(addStaticInstance(ecs, mesh_, {0.0f, 0.5f * PaneRoomWallHeight, PaneRoomWallZ}, identity,
                                              {PaneRoomWallWidth, PaneRoomWallHeight, 1.0f}, wall));
    }
    if (!s.bg && !s.clipGlass) {
        const glm::vec3 colourA(PaneAR, PaneAG, PaneAB), colourB(PaneBR, PaneBG, PaneBB);
        u32 paneA = 0, paneB = 0;
        if (s.clipOrbit) { // lit panes, A through the checker texture
            const u32 checker = textures.loadTextureFromMemory(clipChecker().data(), ClipCheckerWidth, ClipCheckerHeight, 4, false);
            paneA = addClipPaneMaterial(scene, "clip-blend-orbit-pane-a", colourA, PaneAAlpha, false, checker);
            paneB = addClipPaneMaterial(scene, "clip-blend-orbit-pane-b", colourB, PaneBAlpha, true, INVALID_TEXTURE_INDEX);
        } else {
            paneA = addPaneMaterial(scene, "pane-room-pane-a", colourA, PaneAAlpha, false);
            paneB = addPaneMaterial(scene, "pane-room-pane-b", colourB, PaneBAlpha, true);
        }
        blended_.push_back(addStaticInstance(ecs, mesh_, {PaneAX, PaneAY, PaneAZ}, identity, {PaneAWidth, PaneAHeight, 1.0f}, paneA));
        blended_.push_back(addStaticInstance(ecs, mesh_, {PaneBX, PaneBY, PaneBZ},
                                             glm::angleAxis(glm::radians(PaneBYawDegrees), glm::vec3(0.0f, 1.0f, 0.0f)),
                                             {PaneBSide, PaneBSide, 1.0f}, paneB));
    }
    lit_.push_back(addLight(ecs, {.rotation = orientLight(glm::vec3(PaneRoomSunX, PaneRoomSunY, PaneRoomSunZ))},
                            {.type = LightType::Directional, .intensity = PaneRoomSunIrradiance}));
    lit_.push_back(addLight(ecs, {.position = {PaneRoomPointX, PaneRoomPointY, PaneRoomPointZ}},
                            {.type = LightType::Point, .intensity = PaneRoomPointIntensity, .range = PaneRoomPointRange}));
}

void TransparencyValidation::setupFog(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // In backdrop_: the ground, the back wall (not for fog-pane-400, where it would hide the far pane) and the parked unlit quad (every
    // rig: the opaque resolve module's feature union is the same in every capture).  Then the panes of the rig: A and B blended
    // (fog-pane, blended_), A and B opaque black (fog-pane-black, backdrop_), the far pane (fog-pane-400: blended_, or backdrop_ and
    // opaque with /opaque=1) or none (fog-pane-bg).  No light: the atmosphere module inserts the physical sun.
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
    const glm::vec3 paneColour(FogPaneR, FogPaneG, FogPaneB);
    const bool farRig = s.fog == kFogPane[3];
    const u32 ground = addLitMaterial(scene, "fog-pane-ground", glm::vec3(FogGroundBase), 1.0f, 0.0f, 1.0f, false);
    backdrop_.push_back(addStaticInstance(ecs, mesh_, {0.0f, 0.0f, 0.0f}, up, {FogGroundSide, FogGroundSide, 1.0f}, ground));
    if (!farRig) {
        const u32 wall = addLitMaterial(scene, "fog-pane-wall", glm::vec3(FogWallBase), 1.0f, 0.0f, 1.0f, false);
        backdrop_.push_back(addStaticInstance(ecs, mesh_, {0.0f, 0.5f * FogWallHeight, FogWallZ}, identity,
                                              {FogWallWidth, FogWallHeight, 1.0f}, wall));
    }
    const u32 parked = addLibraryMaterial(scene, "fog-pane-parked", glm::vec3(0.5f), 1.0f, false, false);
    backdrop_.push_back(addStaticInstance(ecs, mesh_, {0.0f, FogCameraY, FogParkedZ}, identity, {1.0f, 1.0f, 1.0f}, parked));
    if (s.fog == kFogPane[0] || s.fog == kFogPane[2]) {
        const bool blend = s.fog == kFogPane[0];
        const u32 pane = blend ? addPaneMaterial(scene, "fog-pane-pane", paneColour, FogPaneAlpha, false)
                               : addLibraryMaterial(scene, "fog-pane-black", glm::vec3(0.0f), 1.0f, false, false);
        std::vector<EntityID>& list = blend ? blended_ : backdrop_;
        list.push_back(addStaticInstance(ecs, mesh_, {FogPaneAX, FogPaneAY, FogPaneAZ}, identity,
                                         {FogPaneAWidth, FogPaneAHeight, 1.0f}, pane));
        list.push_back(addStaticInstance(ecs, mesh_, {FogPaneBX, FogPaneBY, FogPaneBZ}, identity,
                                         {FogPaneBWidth, FogPaneBHeight, 1.0f}, pane));
    } else if (farRig) {
        const u32 pane = s.fogOpaque ? addLibraryMaterial(scene, "fog-pane-far-opaque", paneColour, 1.0f, false, false)
                                     : addPaneMaterial(scene, "fog-pane-far", paneColour, FogPaneAlpha, false);
        std::vector<EntityID>& list = s.fogOpaque ? backdrop_ : blended_;
        list.push_back(addStaticInstance(ecs, mesh_, {0.0f, FogPane400Y, FogPane400Z}, identity,
                                         {FogPane400Width, FogPane400Height, 1.0f}, pane));
    }
}

void TransparencyValidation::setupPyramid(ECS& ecs, GpuScene& scene) {
    const u32 bright = addLibraryMaterial(scene, "pyr-checker-bright", glm::vec3(PyramidBright), 1.0f, false, false);
    const u32 dim    = addLibraryMaterial(scene, "pyr-checker-dim", glm::vec3(PyramidDim), 1.0f, false, false);
    addCheckerWall(ecs, backdrop_, mesh_, kPyramidWall, bright, dim);
}

void TransparencyValidation::setupRoute(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // The pyramid checker with its own two materials; then the pane (the unit quad, mesh_), the slab (a cube scaled to RouteSlabDepth) and
    // the sphere, each with its own library material (route-toggle: the pane has an entity material), and for route-mixed a blended
    // transmissive pane created last.
    const bool holdLayout = !s.routeHold.empty();
    // Unlit cells carry a specular block (SPECULAR_IOR) from the lowering.  Lit ones are featureless, so the pane is the only featured
    // material that can reach the visibility buffer.
    const bool litCells = s.routeRouted || s.routeStrip || s.routeSolo || holdLayout;
    const u32 bright = addLibraryMaterial(scene, "route-checker-bright", glm::vec3(PyramidBright), 1.0f, litCells, false);
    const u32 dim    = addLibraryMaterial(scene, "route-checker-dim", glm::vec3(PyramidDim), 1.0f, litCells, false);
    addCheckerWall(ecs, backdrop_, mesh_, kPyramidWall, bright, dim);
    const u32 slab   = upload(scene, ProceduralMeshes::generateCube(0.5f));
    const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(RouteSphereRadius, RouteSphereSlices, RouteSphereStacks));

    u32 paneMaterial = 0, slabMaterial = 0, sphereMaterial = 0;
    if (s.route == RouteTwinBlend) {
        paneMaterial   = addRouteMaterial(scene, "route-twin-pane", true, true, 1.0f, false, 0.0f);
        slabMaterial   = addRouteMaterial(scene, "route-twin-slab", false, true, 1.0f, false, 0.0f);
        sphereMaterial = addRouteMaterial(scene, "route-twin-sphere", false, true, 1.0f, false, 0.0f);
    } else {
        if (s.route != RouteToggle) paneMaterial = addRouteMaterial(scene, "route-glass-pane", true, false, 1.0f, true, 0.0f);
        // /hold=nb-*: no blended material -- the slab a routed liquid, the sphere opaque and featureless.
        const bool noBlend = s.routeHold.starts_with("nb-");
        // /hold=trans-new: nothing blended and nothing transmissive, so its edit brings TRANSMISSION and the first blended casters to the
        // feature union (the transmission-dependent kernels wait for them).
        const bool transNew = s.routeHold == "trans-new";
        // /routed=1 blends the slab and the sphere (routed under --transmission auto).  /strip=1 leaves them without transmission.
        // /solo=1 and the other /hold= kinds blend them without transmission (in the BLEND list, never routed): the pane is the only
        // routed instance, so un-blending it takes the list bits from BLEND | RASTER_TRANSPORT to BLEND.
        const bool blend        = (s.routeRouted || s.routeSolo || holdLayout) && !noBlend && !transNew;
        const bool transmission = (!s.routeStrip && !s.routeSolo && !holdLayout) || noBlend;
        MaterialDescription slabGlass   = routeDescription(false, blend, 1.0f, transmission, RouteSlabThickness);
        MaterialDescription sphereGlass = routeDescription(false, blend, 1.0f, transmission && !noBlend, RouteSphereThickness);
        // A liquid (scene-depth thickness) is routed without BLEND.
        if (noBlend || s.routeLate) slabGlass.volume->thicknessSource = ThicknessSource::SceneDepth;
        if (s.routeLate) sphereGlass.volume->thicknessSource = ThicknessSource::SceneDepth;
        slabMaterial   = addDescribed(scene, "route-glass-slab", slabGlass);
        sphereMaterial = addDescribed(scene, "route-glass-sphere", sphereGlass);
        if (holdLayout) {
            // Unused: it keeps VOLUME in the feature union from the load.
            if (!transNew) holdVolumeMaterial_ = addRouteMaterial(scene, "route-hold-volume", false, false, 1.0f, true, RouteSlabThickness);
            if (!noBlend && !transNew)
                holdGlassMaterial_ = addRouteMaterial(scene, "route-hold-glass", true, true, RouteMixedAlpha, true, 0.0f);
            holdSlabMaterial_ = slabMaterial;
            holdSphereMesh_   = sphere;
            holdScene_        = &scene;
            if (s.routeHold == "tt" || s.routeHold == "tt-new") { // the checker the slab's per-slot transforms sample
                const std::vector<u8> plain = litChecker(false);
                holdTexture_ = textures.loadTextureFromMemory(plain.data(), LitCheckerSide, LitCheckerSide, 4, false);
            }
            // An unused opaque carrier of the bit the edit adds (SHEEN, or the texture-transform marker), so the union holds it from the
            // load.  sheen-new and tt-new have none: their bit is new to the union.  The edit of shrink removes the carrier's SHEEN.
            if (s.routeHold == "sheen" || s.routeHold == "tt" || s.routeHold == "shrink") {
                MaterialDescription carrier = routeDescription(false, false, 1.0f, false, 0.0f);
                if (s.routeHold != "tt") routeHoldSheen(carrier);
                else routeHoldTextureTransforms(carrier, holdTexture_);
                holdCarrierMaterial_ = addDescribed(scene, "route-hold-carrier", carrier);
            }
        }
    }
    const EntityID pane = addStaticInstance(ecs, mesh_, {RoutePaneX, RouteY, 0.0f}, glm::quat(1, 0, 0, 0), {1.0f, 1.0f, 1.0f},
                                            paneMaterial);
    route_.push_back(pane);
    route_.push_back(addStaticInstance(ecs, slab, {0.0f, RouteY, 0.0f},
                                       glm::angleAxis(glm::radians(RouteSlabYawDegrees), glm::vec3(0, 1, 0)),
                                       {s.mirror ? -1.0f : 1.0f, 1.0f, RouteSlabDepth}, slabMaterial));
    route_.push_back(addStaticInstance(ecs, sphere, {RouteSphereX, RouteY, 0.0f}, glm::quat(1, 0, 0, 0), {1.0f, 1.0f, 1.0f},
                                       sphereMaterial));
    if (s.route == RouteMixed) {
        const u32 mixedMaterial = addRouteMaterial(scene, "route-mixed-pane", true, true, RouteMixedAlpha, true, 0.0f);
        route_.push_back(addStaticInstance(ecs, mesh_, {0.0f, RouteMixedPaneY, 0.0f}, glm::quat(1, 0, 0, 0), {1.0f, 1.0f, 1.0f},
                                           mixedMaterial));
    }
    if (s.route == RouteToggle) {
        // The pane's material is the entity's own: update() edits it.
        MaterialComponent material;
        material.baseColorFactor = glm::vec4(RouteBaseR, RouteBaseG, RouteBaseB, 1.0f);
        material.metallicFactor  = 0.0f;
        material.roughnessFactor = 0.0f;
        material.doubleSided     = true;
        material.blend           = s.routeBlend || s.routeLateDeclared;
        // /late=1: without transmission the blended pane is never routed.  /hold=trans-new: the union has no TRANSMISSION before the edit.
        MaterialDescription paneDescription = routeDescription(true, false, 1.0f, !s.routeLate && s.routeHold != "trans-new", 0.0f);
        if (s.routeThin) {
            SubsurfaceBlock thin;
            thin.mode   = SubsurfaceMode::Thin;
            thin.weight = 1.0f;
            paneDescription.subsurface = thin;
        }
        material.extension = std::make_shared<MaterialDescription>(std::move(paneDescription));
        ecs.addComponent(pane, std::move(material));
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
        MaterialDescription glass = rasterGlass(pane);
        if (s.untinted) glass.base.baseColor = {1.0f, 1.0f, 1.0f, pane.alpha};
        if (s.budgetThickness > 0.0f) glass.volume = VolumeBlock{s.budgetThickness};
        if (s.budgetDispersion > 0.0f) glass.volume->dispersion = s.budgetDispersion; // /dispersion=1 needs /thickness=0.05
        if (s.budgetLiquid) glass.volume = liquidVolume(0.0f);
        const u32 material = addDescribed(scene, pane.name, glass);
        // /grazing=1 yaws every pane about its own Y axis so that its normal swings away from the camera.
        const float yaw = !s.grazing ? 0.0f : pane.x > 0.0f ? RasterGrazingYawDegrees : -RasterGrazingYawDegrees;
        lit_.push_back(addStaticInstance(ecs, mesh_, {pane.x, pane.y, 0.0f}, glm::angleAxis(glm::radians(yaw), glm::vec3(0.0f, 1.0f, 0.0f)),
                                         {k == 0 && s.mirror ? -pane.width : pane.width, pane.height, 1.0f}, material));
    }
    if (s.raster == RasterThinOverlap) { // the copy of ras-p1 behind it
        const RasterPane& copy = kRasterOverlapCopy;
        lit_.push_back(addStaticInstance(ecs, mesh_, {copy.x, copy.y, RasterOverlapZ}, glm::quat(1, 0, 0, 0),
                                         {copy.width, copy.height, 1.0f}, addDescribed(scene, copy.name, rasterGlass(copy))));
    }
}

void TransparencyValidation::setupRasterVolume(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // The slabs are instances of one cube, in lit_.  ras-absorption: one emissive quad (backdrop_), then the six slabs row by row.  The
    // other rigs: the narrow checker (backdrop_), then two yawed slabs; /mirror=1 mirrors slab 0 in its local space, the position kept.
    const u32 cube = upload(scene, ProceduralMeshes::generateCube(VolumeCubeHalfExtent));
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    if (s.rasterVolume != RasterAbsorption) addRasterBackdrop(ecs, scene, backdrop_, mesh_, kPyramidWall);
    if (s.rasterVolume == RasterVolumeSlab) {
        const u32 slab0 = addVolumeGlass(scene, "ras-slab-0", VolumeSlabIor0, 0.0f, s.volumeDoubleSided, {1.0f, 1.0f, 1.0f},
                                         DESCRIPTION_INFINITY);
        const u32 slab1 = addVolumeGlass(scene, "ras-slab-1", VolumeSlabIor1, VolumeSlabRoughness1, false, {1.0f, 1.0f, 1.0f},
                                         DESCRIPTION_INFINITY);
        lit_.push_back(addStaticInstance(ecs, cube, {-VolumeSlabX, VolumeSlabY, 0.0f}, glm::angleAxis(glm::radians(VolumeSlabYaw0), up),
                                         {s.mirror ? -1.0f : 1.0f, 1.0f, VolumeSlabDepth}, slab0));
        lit_.push_back(addStaticInstance(ecs, cube, {VolumeSlabX, VolumeSlabY, 0.0f}, glm::angleAxis(glm::radians(VolumeSlabYaw1), up),
                                         {1.0f, 1.0f, VolumeSlabDepth}, slab1));
    } else if (s.rasterVolume == RasterDispersion) {
        const u32 slab0 = addDispersionGlass(scene, "ras-dispersion-0", s.dispersion0);
        const u32 slab1 = addDispersionGlass(scene, "ras-dispersion-1", s.dispersion1);
        const glm::quat yaw = glm::angleAxis(glm::radians(DispersionYaw), up);
        lit_.push_back(addStaticInstance(ecs, cube, {-DispersionSlabX, DispersionSlabY, 0.0f}, yaw,
                                         {s.mirror ? -DispersionScaleX : DispersionScaleX, DispersionScaleY, DispersionDepth}, slab0));
        lit_.push_back(addStaticInstance(ecs, cube, {DispersionSlabX, DispersionSlabY, 0.0f}, yaw,
                                         {DispersionScaleX, DispersionScaleY, DispersionDepth}, slab1));
    } else {
        const u32 backdropMaterial = addRasterChecker(scene, "ras-absorption-backdrop", AbsorptionRadiance);
        backdrop_.push_back(addStaticInstance(ecs, mesh_, {0.0f, CameraY, BackdropZ}, identity,
                                              {AbsorptionBackdropWidth, AbsorptionBackdropHeight, 1.0f}, backdropMaterial));
        for (size_t row = 0; row < 2; ++row)
            for (size_t column = 0; column < 3; ++column) {
                std::string name("ras-abs-");
                name += std::to_string(3 * row + column);
                const u32 material = addVolumeGlass(scene, name, AbsorptionIor, 0.0f, false, kAbsorptionColour[row],
                                                    s.absorptionClear ? DESCRIPTION_INFINITY : kAbsorptionDistance[column]);
                lit_.push_back(addStaticInstance(ecs, cube,
                    {(static_cast<float>(column) - 1.0f) * AbsorptionX, row == 0 ? AbsorptionY0 : AbsorptionY1, 0.0f},
                    identity, {AbsorptionSide, AbsorptionSide, AbsorptionDepth}, material));
            }
    }
}

void TransparencyValidation::setupRasterExit(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // The slabs and the post are instances of one cube.  In backdrop_: the emissive checker (wide for ras-offscreen) and the post of
    // ras-foreground; in lit_: the slabs and, with /emitter=, the emitter.  ras-volume-toggle is ras-volume-slab with an entity material on
    // slab 0 (none with /state=absent).
    const u32 cube = upload(scene, ProceduralMeshes::generateCube(VolumeCubeHalfExtent));
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    const bool wide = s.rasterExit == RasterOffscreen;
    addRasterBackdrop(ecs, scene, backdrop_, mesh_, wide ? kRasterWideWall : kPyramidWall);
    if (s.rasterExit == RasterForeground) {
        backdrop_.push_back(addStaticInstance(ecs, cube, {PostX, CameraY, PostZ}, identity, {PostWidth, PostHeight, PostDepth},
                                              addRasterChecker(scene, "ras-post", PostRadiance)));
        const u32 slab = addVolumeGlass(scene, "ras-fg-slab", ForegroundIor, ForegroundRoughness, false, {1.0f, 1.0f, 1.0f},
                                        DESCRIPTION_INFINITY, ForegroundThickness);
        lit_.push_back(addStaticInstance(ecs, cube, {0.0f, CameraY, 0.0f}, glm::angleAxis(glm::radians(ForegroundSlabYaw), up),
                                         {s.mirror ? -ForegroundSlabWidth : ForegroundSlabWidth, ForegroundSlabHeight, ForegroundSlabDepth},
                                         slab));
        if (s.rasterEmitter) {
            // The first emitter of particles-image-sparse (alpha, unlit, hard), left of the slab and in front of the checker, with a rate
            // that gives particles inside the 8-frame captures.  Created after every instance (an emitter takes no SceneStore slot).
            ParticleRigEmitter emitter = ParticleValidation::spec("particles-image-sparse").emitters.at(0);
            emitter.position              = {ForegroundEmitterX, CameraY, 0.0f};
            emitter.component.shapeExtent = {ForegroundEmitterHalf, ForegroundEmitterHalf, 0.0f};
            emitter.component.rate        = ForegroundEmitterRate;
            emitter.component.sizeStart   = ForegroundEmitterRadius;
            emitter.component.sizeEnd     = ForegroundEmitterRadius;
            if (s.rasterEmitterSoft) emitter.component.softDistance = ForegroundEmitterSoftDistance;
            lit_.push_back(addEmitter(ecs, emitter));
        }
    } else if (wide) {
        const u32 slab = addVolumeGlass(scene, "ras-off-slab", OffscreenIor, 0.0f, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY,
                                        OffscreenThickness);
        lit_.push_back(addStaticInstance(ecs, cube, {OffscreenSlabX, CameraY, OffscreenSlabZ},
                                         glm::angleAxis(glm::radians(OffscreenSlabYaw), up),
                                         {OffscreenSlabWidth, OffscreenSlabHeight, OffscreenSlabDepth}, slab));
    } else {
        if (s.toggleState != "absent") {
            addVolumeGlass(scene, "ras-slab-0", VolumeSlabIor0, 0.0f, false, {1.0f, 1.0f, 1.0f}, DESCRIPTION_INFINITY);
            toggleSlab_ = addStaticInstance(ecs, cube, {-VolumeSlabX, VolumeSlabY, 0.0f},
                                            glm::angleAxis(glm::radians(VolumeSlabYaw0), up), {1.0f, 1.0f, VolumeSlabDepth},
                                            0u);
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
        const u32 slab1 = addVolumeGlass(scene, "ras-slab-1", VolumeSlabIor1, VolumeSlabRoughness1, false, {1.0f, 1.0f, 1.0f},
                                         DESCRIPTION_INFINITY);
        lit_.push_back(addStaticInstance(ecs, cube, {VolumeSlabX, VolumeSlabY, 0.0f},
                                         glm::angleAxis(glm::radians(VolumeSlabYaw1), up), {1.0f, 1.0f, VolumeSlabDepth},
                                         slab1));
    }
}

void TransparencyValidation::setupRasterLiquid(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // The bed (backdrop_) and the water (lit_) are instances of the unit plane (normal +Y); /mirror=1 scales the water's x by -1 about its
    // own centre, /hint=0 replaces it by the closed box whose top face covers the same footprint at y = 0.
    const u32 plane = upload(scene, ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1));
    const u32 bedMaterial = addLiquidBed(scene, textures);
    backdrop_.push_back(addStaticInstance(ecs, plane, {0.0f, LiquidBedY, LiquidBedZ}, glm::quat(1, 0, 0, 0),
                                          {LiquidBedSide, 1.0f, LiquidBedSide}, bedMaterial));
    if (s.liquidHintZero) {
        const u32 cube = upload(scene, ProceduralMeshes::generateCube(0.5f));
        const u32 waterMaterial = addLiquidWater(scene, "ras-liquid-water-0", 0.0f, true, s.liquidDispersion);
        lit_.push_back(addStaticInstance(ecs, cube, {0.0f, LiquidBoxY, LiquidWaterZ}, glm::quat(1, 0, 0, 0),
                                         {LiquidWaterWidth, LiquidBoxHeight, LiquidWaterDepth}, waterMaterial));
    } else {
        const u32 waterMaterial = addLiquidWater(scene, "ras-liquid-water", LiquidHint, false, s.liquidDispersion);
        lit_.push_back(addStaticInstance(ecs, plane, {0.0f, 0.0f, LiquidWaterZ}, glm::quat(1, 0, 0, 0),
                                         {s.mirror ? -LiquidWaterWidth : LiquidWaterWidth, 1.0f, LiquidWaterDepth},
                                         waterMaterial));
    }
}

void TransparencyValidation::setupLit(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // Instances first (no light takes a SceneStore slot), then the lights.
    const auto sun = [&](glm::vec3 towardLight, float intensity) {
        lit_.push_back(addLight(ecs, {.rotation = orientLight(glm::normalize(towardLight))},
                                {.type = LightType::Directional, .intensity = intensity}));
    };
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    if (s.lit == TransparencyScenarioSpec::Lit::Shadow) {
        // Floor, pane (blended unless lit-shadow-opaque; none with /bg=1), a bar, a plate and a sphere (opaque casters), the sun.
        const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
        const u32 cube = upload(scene, ProceduralMeshes::generateCube(0.5f));
        const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(0.5f, MaterialValidation::SphereSlices,
                                                                          MaterialValidation::SphereStacks));
        const u32 floorMaterial = addLitMaterial(scene, "lit-shadow-floor", glm::vec3(LitShadowFloorAlbedo), 1.0f, 0.0f, 1.0f, false);
        const u32 paneMaterial = addLitMaterial(scene, "lit-shadow-pane", glm::vec3(LitShadowPaneAlbedo), s.litAlpha, 0.0f,
                                                LitShadowPaneRoughness, s.litBlend);
        const u32 casterMaterial = addLitMaterial(scene, "lit-shadow-caster", glm::vec3(LitShadowCasterAlbedo), 1.0f, 0.0f, 1.0f, false);
        lit_.push_back(addStaticInstance(ecs, mesh_, {0.0f, 0.0f, 0.0f}, up, {LitShadowFloorSide, LitShadowFloorSide, 1.0f},
                                         floorMaterial));
        if (!s.bg)
            (s.litBlend ? blended_ : lit_).push_back(addStaticInstance(ecs, mesh_, {0.0f, LitShadowPaneY, 0.0f}, up,
                {LitShadowPaneSide, LitShadowPaneSide, 1.0f}, paneMaterial));
        lit_.push_back(addStaticInstance(ecs, cube, {-0.6f, 0.85f, 0.0f}, identity, {0.2f, 0.2f, 3.0f}, casterMaterial));
        lit_.push_back(addStaticInstance(ecs, cube, {-1.4f, 0.76f, 0.8f}, identity, {1.0f, 0.02f, 1.0f}, casterMaterial));
        lit_.push_back(addStaticInstance(ecs, sphere, {1.2f, 1.1f, 0.3f}, identity, glm::vec3(1.0f), casterMaterial));
        sun({0.35f, 0.85f, 0.4f}, LitShadowSunIntensity);
        return;
    }
    if (s.lit == TransparencyScenarioSpec::Lit::GiRoom) {
        // Five opaque walls, three patches (blended unless gi-room-opaque; none with /bg=1), the sun.
        const u32 cube = upload(scene, ProceduralMeshes::generateCube(0.5f));
        const std::vector<ShadowCaster> walls = TransmissiveShadowValidation::roomCasters();
        std::array<u32, 5> wallMaterials{};
        for (size_t i = 0; i < kGiRoomWalls.size(); ++i)
            wallMaterials[i] = addLitMaterial(scene, kGiRoomWalls[i], walls[i].opaqueBase, 1.0f, 0.0f, 1.0f, false);
        for (size_t i = 0; i < kGiRoomWalls.size(); ++i)
            lit_.push_back(addStaticInstance(ecs, cube, walls[i].glass.center, identity, walls[i].glass.scale, wallMaterials[i]));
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
                (s.litBlend ? blended_ : lit_).push_back(addStaticInstance(ecs, mesh_, {xs[i], GiRoomPatchY, 0.0f}, rotation,
                    {GiRoomPatchSide, GiRoomPatchSide, 1.0f}, patchMaterial));
            }
        }
        sun({0.0f, 0.35f, 0.94f}, GiRoomSunIntensity);
        return;
    }
    if (s.lit == TransparencyScenarioSpec::Lit::Grid) {
        if (!s.bg) {
            const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(MaterialValidation::SphereRadius,
                                                                              MaterialValidation::SphereSlices,
                                                                              MaterialValidation::SphereStacks));
            // lit-features omits columns 0 and 6: specular-grid-sun's five columns sit at x = -2 .. 2.  lit-textured registers its
            // checkers after the four default textures and uses the default normal.  Its column 0 has the offset LitTtOffset (one check),
            // the inverted checker through a whole period for /tt-twin=1, none for /tt-plain=1.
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
                if (s.litXfTwin) { // the checker pre-baked through the matrix of /xf-candidate=1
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
                    if (column == 0 && s.litXfCandidate)
                        transform = UvTransform{{LitXfCandidateOffset, 0.0f}, LitXfRotation, {LitXfScale, LitXfScale}};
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
                    (s.litBlend ? blended_ : lit_).push_back(addStaticInstance(ecs, sphere, {-3.0f + float(column), float(row), 0.0f},
                                                                               glm::quat(1, 0, 0, 0), glm::vec3(1.0f), material));
                }
        }
        const u32 backPlane = addLitMaterial(scene, "lit-back-plane", glm::vec3(LitBackPlaneAlbedo), 1.0f, 0.0f, 1.0f, false);
        lit_.push_back(addStaticInstance(ecs, mesh_, {0.0f, LitGridCameraY, LitBackPlaneZ}, glm::quat(1, 0, 0, 0),
                                         {LitBackPlaneWidth, LitBackPlaneHeight, 1.0f}, backPlane));
        sun({-0.8f, 0.35f, -0.3f}, 3.0f);
        lit_.push_back(addLight(ecs, {.position = {-2.0f, 2.0f, 3.0f}},
                                {.type = LightType::Point, .color = {1.0f, 0.8f, 0.6f}, .intensity = 20.0f, .range = 12.0f}));
        lit_.push_back(addLight(ecs, {.position = {2.5f, 3.5f, 2.5f}},
                                {.type = LightType::Point, .color = {0.6f, 0.8f, 1.0f}, .intensity = 20.0f, .range = 12.0f}));
        lit_.push_back(addLight(ecs, {.position = {0.0f, 5.0f, 3.0f}, .rotation = orientLight({0.0f, 3.0f, 3.0f})},
                                {.type = LightType::Spot, .intensity = 40.0f, .range = 15.0f, .innerConeAngle = glm::radians(20.0f),
                                 .outerConeAngle = glm::radians(30.0f)}));
    } else {
        const u32 pane = addLitMaterial(scene, "lit-pane", glm::vec3(LitPaneAlbedo), 1.0f, 0.0f, LitPaneRoughness, true);
        blended_.push_back(addStaticInstance(ecs, mesh_, {0.0f, LitPaneY, 0.0f}, glm::quat(1, 0, 0, 0),
                                             {LitPaneSide, LitPaneSide, 1.0f}, pane));
        for (u32 k = 0; k < s.litLights; ++k)
            lit_.push_back(addLight(ecs, {.position = {(k % 2 == 1 ? -1.0f : 1.0f) * 0.3f * float(k + 1), LitPaneY, 1.0f}},
                                    {.type = LightType::Point, .color = {kLitHue[k][0], kLitHue[k][1], kLitHue[k][2]},
                                     .intensity = LitLimitIntensity, .range = LitLimitRange}));
    }
}

void TransparencyValidation::setupCost(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // The room (floor, back wall, left and right wall in backdrop_), unless /bg=1 the feature (panes in blended_, the glass pane or the
    // emitters in lit_), then the sun (a light entity takes no SceneStore slot).
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const glm::quat up = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
    const u32 room = addLitMaterial(scene, "cost-room", glm::vec3(CostRoomAlbedo), 1.0f, 0.0f, CostRoomRoughness, false);
    const float depth = CostFloorNearZ - BackdropZ;
    const float midZ  = 0.5f * (BackdropZ + CostFloorNearZ);
    const float wallY = 0.5f * CostWallHeight;
    backdrop_.push_back(addStaticInstance(ecs, mesh_, {0.0f, 0.0f, midZ}, up, {2.0f * CostRoomHalfWidth, depth, 1.0f}, room));
    backdrop_.push_back(addStaticInstance(ecs, mesh_, {0.0f, wallY, BackdropZ}, identity,
                                          {2.0f * CostRoomHalfWidth, CostWallHeight, 1.0f}, room));
    backdrop_.push_back(addStaticInstance(ecs, mesh_, {-CostRoomHalfWidth, wallY, midZ},
                                          glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 1.0f, 0.0f)),
                                          {depth, CostWallHeight, 1.0f}, room));
    backdrop_.push_back(addStaticInstance(ecs, mesh_, {CostRoomHalfWidth, wallY, midZ},
                                          glm::angleAxis(glm::radians(-90.0f), glm::vec3(0.0f, 1.0f, 0.0f)),
                                          {depth, CostWallHeight, 1.0f}, room));
    if (!s.bg) {
        const std::span<const CostRect> rects = costPaneRects(s.cost);
        if (!rects.empty()) {
            const u32 pane = addLitMaterial(scene, "cost-pane", glm::vec3(CostPaneAlbedo), CostPaneAlpha, 0.0f, CostPaneRoughness, true);
            for (const CostRect& rect : rects) {
                const WorldRect r = costQuadRect(rect.x0, rect.y0, rect.x1, rect.y1, rect.distance);
                blended_.push_back(addStaticInstance(ecs, mesh_, r.centre, identity, {r.size.x, r.size.y, 1.0f}, pane));
            }
        }
        if (s.cost == CostGlassPane) {
            // A mesh of its own at world size (object scale 1, so thickness_w = thickness x 1).
            const WorldRect r = costQuadRect(kCostGlass.x0, kCostGlass.y0, kCostGlass.x1, kCostGlass.y1, kCostGlass.distance);
            MeshData glass = unitQuad();
            for (glm::vec3& p : glass.positions) p = glm::vec3(p.x * r.size.x, p.y * r.size.y, 0.0f);
            const u32 glassMesh = upload(scene, glass);
            lit_.push_back(addStaticInstance(ecs, glassMesh, r.centre, identity, glm::vec3(1.0f),
                                             addCostGlass(scene, s.costVolume)));
        }
        if (s.cost == CostParticles) {
            for (const ParticleRigEmitter& emitter : costEmitters(s.costBigPool)) lit_.push_back(addEmitter(ecs, emitter));
        }
    }
    sun_ = addLight(ecs, {.rotation = orientLight(glm::vec3(CostSunX, CostSunY, CostSunZ))},
                    {.type = LightType::Directional, .intensity = CostSunIrradiance});
}

void TransparencyValidation::setupActivation(ECS& ecs, GpuScene& scene) {
    const TransparencyScenarioSpec& s = spec_;
    // Opaque lit spheres row by row, the declared unused BLEND material, the pane (an entity material that update() flips) or the tiny
    // quad, then the sun (a light entity takes no SceneStore slot).
    const glm::vec3 paneColour(ActivationPaneR, ActivationPaneG, ActivationPaneB);
    const u32 sphere = upload(scene, ProceduralMeshes::generateSphere(ActivationSphereRadius, ActivationSphereSlices,
                                                                      ActivationSphereStacks));
    const u32 sphereMaterial = addLitMaterial(scene, "activation-sphere", glm::vec3(ActivationSphereBase), 1.0f, 0.0f,
                                              ActivationSphereRoughness, false);
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    for (u32 row = 0; row < ActivationRows; ++row)
        for (u32 column = 0; column < ActivationColumns; ++column) {
            const glm::vec3 position{ActivationGridX0 + float(column) * ActivationSpacing,
                                     ActivationGridY0 + float(row) * ActivationSpacing, ActivationSphereZ};
            spheres_.push_back(addStaticInstance(ecs, sphere, position, identity, glm::vec3(1.0f), sphereMaterial));
        }
    if (s.activationGrow) { // the small opaque spheres, each with its entity material
        growMesh_ = sphere;
        spawnGrowSpheres(ecs, false);
    }
    if (s.declared)
        addLitMaterial(scene, "activation-declared", paneColour, ActivationPaneAlpha, 0.0f, ActivationPaneRoughness, true); // never referenced
    if (s.activation == ActivationToggle && s.state != "absent") {
        pane_ = addStaticInstance(ecs, mesh_, {0.0f, ActivationCameraY, 0.0f}, identity,
                                  {ActivationPaneWidth, ActivationPaneHeight, 1.0f}, 0);
        MaterialComponent material;
        material.baseColorFactor = glm::vec4(paneColour, ActivationPaneAlpha);
        material.metallicFactor  = 0.0f;
        material.roughnessFactor = ActivationPaneRoughness;
        material.doubleSided     = false;
        material.blend           = s.state == "blend";
        material.extension       = nullptr;
        ecs.addComponent(pane_, std::move(material));
    }
    if (s.activation == TinyQuad && !s.bg) {
        const u32 quadMaterial = addLibraryMaterial(scene, "tiny-quad", paneColour, ActivationPaneAlpha, false, true);
        quad_ = addStaticInstance(ecs, mesh_, {0.0f, ActivationCameraY, 0.0f}, identity, {TinyQuadSize, TinyQuadSize, 1.0f},
                                  quadMaterial);
    }
    sun_ = addLight(ecs, {.rotation = orientLight(glm::vec3(ActivationSunX, ActivationSunY, ActivationSunZ))},
                    {.type = LightType::Directional, .intensity = ActivationSunIrradiance});
}

void TransparencyValidation::setupCull(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    const TransparencyScenarioSpec& s = spec_;
    // The floor and the wall, then (not with /bg=1) the primitives in creation order and, for cull-lit-*, the sun and the point light (a
    // light entity takes no SceneStore slot).
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
    const glm::quat up   = glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f)); // the unit quad's +Z normal to +Y
    const glm::quat away = glm::angleAxis(glm::pi<float>(), glm::vec3(0.0f, 1.0f, 0.0f));    // the unit quad facing -Z
    auto placeQuad = [&](const CullQuad& q, u32 material) {
        cullPrimitives_.push_back(addStaticInstance(ecs, mesh_, q.centre, q.facesCamera ? identity : away,
                                                    {q.mirrored ? -q.side : q.side, q.side, 1.0f}, material));
    };
    const bool lit = s.cull == TransparencyScenarioSpec::Cull::Lit;
    const u32 floorMaterial = lit ? addLitMaterial(scene, "cull-floor", glm::vec3(CullFloorColour), 1.0f, 0.0f, 1.0f, false)
                                  : addLibraryMaterial(scene, "cull-floor", glm::vec3(CullFloorColour), 1.0f, false, false);
    const u32 wallMaterial  = lit ? addLitMaterial(scene, "cull-wall", glm::vec3(CullWallColour), 1.0f, 0.0f, 1.0f, false)
                                  : addLibraryMaterial(scene, "cull-wall", glm::vec3(CullWallColour), 1.0f, false, false);
    cullScenery_.push_back(addStaticInstance(ecs, mesh_, {0.0f, 0.0f, 0.0f}, up, {CullFloorSide, CullFloorSide, 1.0f},
                                             floorMaterial));
    cullScenery_.push_back(addStaticInstance(ecs, mesh_, {0.0f, 0.5f * CullWallHeight, CullWallZ}, identity,
                                             {CullWallWidth, CullWallHeight, 1.0f}, wallMaterial));
    if (s.bg) return;
    if (s.cull == TransparencyScenarioSpec::Cull::Classes) {
        const std::array<CullQuad, 8> quads = cullClassQuads();
        q5Double_ = addPaneMaterial(scene, "cull-q5", quads[4].colour, CullAlpha, true);
        q5Single_ = addPaneMaterial(scene, "cull-q5-single", quads[4].colour, CullAlpha, false);
        const u32 cube = upload(scene, ProceduralMeshes::generateCube(0.5f));
        for (u32 k = 0; k < 8; ++k) {
            if (k == 6) { // the cube between Q6 and Q7
                const glm::quat tilt = glm::angleAxis(glm::radians(CullCubeYaw), glm::vec3(0.0f, 1.0f, 0.0f)) *
                                       glm::angleAxis(glm::radians(CullCubePitch), glm::vec3(1.0f, 0.0f, 0.0f));
                const u32 glass = addPaneMaterial(scene, "cull-cube", glm::vec3(CullCubeColour), CullAlpha, true);
                cullPrimitives_.push_back(addStaticInstance(ecs, cube, {0.0f, CullCubeY, 0.0f}, tilt, glm::vec3(1.0f), glass));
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
    cullPrimitives_.push_back(addStaticInstance(ecs, mesh_, {-2.0f, CullQuadY, 0.0f}, identity, {CullLitSide, CullLitSide, 1.0f}, single));
    cullPrimitives_.push_back(addStaticInstance(ecs, mesh_, {0.0f, CullQuadY, 0.0f}, identity, {-CullLitSide, CullLitSide, 1.0f}, single));
    cullPrimitives_.push_back(addStaticInstance(ecs, mesh_, {2.0f, CullQuadY, 0.0f}, away, {CullLitSide, CullLitSide, 1.0f}, twoSided));
    cullScenery_.push_back(addLight(ecs, {.rotation = orientLight(glm::vec3(CullLitSunX, CullLitSunY, CullLitSunZ))},
                                    {.type = LightType::Directional, .intensity = CullLitSunIrradiance}));
    cullScenery_.push_back(addLight(ecs, {.position = {CullLitPointX, CullLitPointY, CullLitPointZ}},
                                    {.type = LightType::Point, .intensity = CullLitPointIntensity, .range = CullLitPointRange}));
}

void TransparencyValidation::update(float, ECS& ecs) {
    // cull-classes/toggle=1 swaps Q5's library material (double-sided <-> its single-sided twin) every CullToggleEvery updates, without
    // --material-toggle-every.
    if (spec_.cullToggle) {
        if (++updates_ % CullToggleEvery != 0) return;
        MeshInstanceComponent& mi = ecs.getComponent<MeshInstanceComponent>(cullPrimitives_.at(4)); // mutable access marks the change
        mi.materialIndex          = mi.materialIndex == q5Double_ ? q5Single_ : q5Double_;
        toggleEvent_              = true;
        return;
    }
    if (toggleEvery_ == 0) return;
    // activation-toggle/grow=1: update N blends the pane, 2N destroys the small spheres, 2N + 1 spawns them blended (recycled ids, slots
    // and material records); nothing after.
    if (spec_.activationGrow) {
        ++updates_;
        if (updates_ == toggleEvery_) {
            ecs.getComponent<MaterialComponent>(pane_).blend = true; // mutable access marks the change
            toggleEvent_ = true;
        } else if (updates_ == 2u * toggleEvery_) {
            for (EntityID e : grow_) ecs.destroyEntity(e);
            grow_.clear();
            toggleEvent_ = true;
        } else if (updates_ == 2u * toggleEvery_ + 1u) {
            spawnGrowSpheres(ecs, true);
            toggleEvent_ = true;
        }
        return;
    }
    // The other toggles flip an entity material at the updates N, 2N, ...  activation-toggle: a flip due while a gated BLEND edit is still
    // held (observeBlendGate's count after the previous sync) waits for its apply (testbench/toggle_schedule.h).
    if (pane_ != INVALID_ENTITY) {
        if (!paneSchedule_.update(observedHeld_ > 0u)) return;
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(pane_); // mutable access marks the change
        m.blend              = !m.blend;
        toggleEvent_         = true;
        return;
    }
    if (toggleSlab_ != INVALID_ENTITY) { // ras-volume-toggle: slab 0
        if (++updates_ % toggleEvery_ != 0) return;
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(toggleSlab_); // mutable access marks the change
        m.blend              = !m.blend;
        toggleEvent_         = true;
        return;
    }
    if (route_.empty()) return; // route-toggle from here
    if (const std::string_view kind = spec_.routeHold; !kind.empty()) {
        // One routed delta at update N, then observed (the held count the engine reports after the previous frame's sync) until it is
        // applied; bounded like /late=1.
        ++updates_;
        if (updates_ == toggleEvery_) {
            holdRoutedAtEdit_ = observedRouted_; // the route and the union before the edit (the previous frame's sync)
            holdUnionAtEdit_  = observedUnion_;
            applyRouteHoldEdit(ecs, kind);
            toggleEvent_  = true;
            lateAddFrame_ = observedFrame_;
            lateAwaiting_ = true;
            return;
        }
        if (!lateAwaiting_) return;
        if (observedHeld_ > 0u) {
            ++lateHeldObserved_;
            // No part of a held delta moves the route (SceneStore::setMaterial's keepForm, the held placements).
            ++holdRouteChecks_;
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
        ++updates_;
        const auto unroute = [&] {
            ecs.destroyEntity(route_[1]); // the slab and the sphere: removing the routed instances is never held
            ecs.destroyEntity(route_[2]);
            route_.resize(1);
            toggleEvent_ = true;
        };
        if (spec_.routeLateDeclared) { // the reference: no add, the un-routing edit one update after the add's update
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
        // The un-routing edit only once the add has been APPLIED (the held count the engine reports after the previous frame's sync is 0
        // again), so the run proves the gate's hold: the add's sync is the frame before this one.  Bounded: an add still held
        // LateApplyBound updates later is a failure (a non-allowlisted line), and nothing is un-routed.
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
    if (spec_.routeStrip) std::swap(m.extension, routeStripped_); // the extension removed / restored
    else m.blend = !m.blend;
    toggleEvent_ = true;
}

void TransparencyValidation::applyRouteHoldEdit(ECS& ecs, std::string_view kind) {
    // Library edits go through GpuScene::setMaterialDescription (SceneStore re-derives the library on the next sync); entity edits through
    // mutable ECS access.
    const auto slabEdit = [&](bool doubleSided, float thickness, bool sceneDepth) {
        MaterialDescription d = routeDescription(doubleSided, true, 1.0f, true, thickness);
        if (sceneDepth && d.volume) d.volume->thicknessSource = ThicknessSource::SceneDepth;
        editHoldMaterial(holdSlabMaterial_, d);
    };
    const auto sphereEntity = [&](u32 material) {
        const EntityID e = addStaticInstance(ecs, holdSphereMesh_, {0.0f, RouteMixedPaneY, 0.0f}, glm::quat(1, 0, 0, 0),
                                             {1.0f, 1.0f, 1.0f}, material);
        route_.push_back(e); // destroyed by teardown
        return e;
    };
    if (kind == "trans" || kind == "trans-new") slabEdit(false, 0.0f, false);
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
        // shrink: first the unused carrier loses its SHEEN (an opaque library edit, never held: the union shrinks at this sync), then
        // sheen's pane edit, held, whose release brings SHEEN back.  The frames between serve the smaller union.
        if (kind == "shrink") editHoldMaterial(holdCarrierMaterial_, routeDescription(false, false, 1.0f, false, 0.0f));
        // The pane's entity material becomes blended with a lobe bit it lacks (SHEEN): a new BLEND record that adds a routed form, held
        // whole by whichever half is closed.
        MaterialComponent& m = ecs.getComponent<MaterialComponent>(route_[0]); // mutable access marks the change
        MaterialDescription d = routeDescription(true, true, 1.0f, true, 0.0f);
        routeHoldSheen(d);
        m.blend     = true;
        m.extension = std::make_shared<MaterialDescription>(std::move(d));
    } else if (kind == "tt" || kind == "tt-new") {
        // The slab's library material gains transmission (routed: it is blended) and per-slot texture transforms (the record's
        // MATERIAL_FLAG_TEXTURE_TRANSFORM).
        MaterialDescription d = routeDescription(false, true, 1.0f, true, 0.0f);
        routeHoldTextureTransforms(d, holdTexture_);
        editHoldMaterial(holdSlabMaterial_, d);
    } else if (kind == "nb-spawn") {
        sphereEntity(holdSlabMaterial_); // a sphere of the routed liquid already drawn
    } else if (kind == "nb-glass") {
        // The drawn liquid becomes blended glass -- Blend, the same transmission and volume, the thickness a hint (no scene thickness):
        // routed before and after with the same feature bits, so the edit adds no routed form; only BLEND is new.
        slabEdit(false, RouteSlabThickness, false);
    } else if (kind == "nb-rebuild") {
        flipHoldVolumeSides();
    } else if (kind == "nb-liquid-rebuild") {
        // The drawn liquid becomes a plain blended material (no transmission: unrouted once applied), held whole because its drawn record
        // is routed; update() then forces a rebuild while it is held.
        editHoldMaterial(holdSlabMaterial_, routeDescription(false, true, 1.0f, false, 0.0f));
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
    mi.meshHandle    = growMesh_;
    mi.materialIndex = 0;
    mi.setVisible(true);
    mi.setCastsShadows(true);
    MaterialComponent material;
    material.baseColorFactor = glm::vec4(ActivationPaneR, ActivationPaneG, ActivationPaneB, blend ? ActivationGrowAlpha : 1.0f);
    material.metallicFactor  = 0.0f;
    material.roughnessFactor = ActivationPaneRoughness;
    material.doubleSided     = false; // the grid spheres' cull class: the spawn reuses their bucket's slots
    material.blend           = blend;
    material.extension       = nullptr;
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
    for (EntityID e : blended_) ecs.destroyEntity(e);
    for (EntityID e : backdrop_) ecs.destroyEntity(e);
    for (EntityID e : route_) ecs.destroyEntity(e);
    route_.clear();
    for (EntityID e : lit_) ecs.destroyEntity(e);
    lit_.clear();
    toggleSlab_ = INVALID_ENTITY; // destroyed with lit_
    routeStripped_.reset();
    holdScene_ = nullptr;
    holdSlabMaterial_ = holdGlassMaterial_ = holdSphereMesh_ = holdVolumeMaterial_ = holdTexture_ = holdCarrierMaterial_ = ~0u;
    if (occluder_ != INVALID_ENTITY) ecs.destroyEntity(occluder_);
    if (light_ != INVALID_ENTITY) ecs.destroyEntity(light_);
    for (EntityID e : spheres_) ecs.destroyEntity(e);
    spheres_.clear();
    for (EntityID e : grow_) ecs.destroyEntity(e);
    grow_.clear();
    if (pane_ != INVALID_ENTITY) ecs.destroyEntity(pane_);
    if (quad_ != INVALID_ENTITY) ecs.destroyEntity(quad_);
    if (sun_ != INVALID_ENTITY) ecs.destroyEntity(sun_);
    pane_ = quad_ = sun_ = INVALID_ENTITY;
    blended_.clear();
    backdrop_.clear();
    listing_.clear();
    occluder_ = light_ = INVALID_ENTITY;
    for (EntityID e : cullPrimitives_) ecs.destroyEntity(e);
    for (EntityID e : cullScenery_) ecs.destroyEntity(e);
    cullPrimitives_.clear();
    cullScenery_.clear();
    q5Double_ = q5Single_ = ~0u;
    mesh_ = ~0u;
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
