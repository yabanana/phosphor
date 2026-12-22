#include "testbench/decal_validation.h"

#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <vector>
#include <utility>

namespace phosphor {

namespace {

// The names are mirrored by the runner module of brief 37b.
// F16 tickets 38b1 / 38b2 / 42 / 38c: 37's five names, the seventeen rigs of the decal stage, the four feature rigs, the clip rig, then the
// vertex-colour footprint and the toggle rig of ticket 38c, then the seven textured rigs of ticket 39 (the decal-textured family: four
// textured decals over a receiver box, its mirrored / away / unlit / clustered variants and the two 1 x 1 white-texture rigs; the mode
// suffix names the runner's mode only), then ticket 41's eight attached and ten order rigs, then ticket 40's eight normal rigs and four emission
// rigs (the mode suffix names the runner's mode only).
constexpr std::array<std::string_view, 66> kAll{"decal-mask-64",
                                                "decal-mask-near",
                                                "decal-mask-behind",
                                                "decal-mask-appear",
                                                "cost-decals",
                                                "decal-equals-material-unlit",
                                                "decal-equals-material-unlit-ref",
                                                "decal-equals-material-clustered",
                                                "decal-equals-material-clustered-ref",
                                                "decal-equals-material-restir",
                                                "decal-equals-material-restir-ref",
                                                "decal-equals-material-ddgi",
                                                "decal-equals-material-ddgi-ref",
                                                "decal-equals-material-rtrefl",
                                                "decal-equals-material-rtrefl-ref",
                                                "decal-footprint",
                                                "decal-footprint-half",
                                                "decal-footprint-mirrored",
                                                "decal-footprint-away",
                                                "decal-footprint-unlit",
                                                "decal-footprint-away-unlit",
                                                "decal-appear",
                                                "decal-features-unlit",
                                                "decal-features-unlit-ref",
                                                "decal-features-restir",
                                                "decal-features-restir-ref",
                                                "decal-clip",
                                                "decal-footprint-vc",
                                                "decal-toggle",
                                                "decal-textured",
                                                "decal-textured-mirrored",
                                                "decal-textured-away",
                                                "decal-textured-unlit",
                                                "decal-textured-clustered",
                                                "decal-textured-1x1-unlit",
                                                "decal-textured-1x1-restir",
                                                "decal-attached",
                                                "decal-attached-hier",
                                                "decal-attached-mirrored",
                                                "decal-attached-away",
                                                "decal-attached-unlit",
                                                "decal-attached-away-unlit",
                                                "decal-attached-orphan",
                                                "decal-attached-orphan-reuse",
                                                "decal-order",
                                                "decal-order-o0",
                                                "decal-order-o1",
                                                "decal-order-o2",
                                                "decal-order-o3",
                                                "decal-order-o4",
                                                "decal-order-o5",
                                                "decal-order-o6",
                                                "decal-order-swapped",
                                                "decal-order-away",
                                                "decal-normal-plane",
                                                "decal-normal-plane-half",
                                                "decal-normal-plane-mirrored",
                                                "decal-normal-plane-away",
                                                "decal-normal-plane-mirrored-away",
                                                "decal-normal-plane-rtrefl",
                                                "decal-normal-sphere",
                                                "decal-normal-sphere-away",
                                                "decal-emission",
                                                "decal-emission-away",
                                                "decal-emission-unlit",
                                                "decal-emission-away-unlit"};
constexpr std::string_view kCost = "cost-decals";

struct Parsed {
    bool             ok = false;
    std::string_view base;
    bool             bg = false;
    bool             tex = false; // F16 ticket 39
    bool             attached = false; // F16 ticket 41
    bool             normal = false; // F16 ticket 40
};

// `name`, or `cost-decals/bg=1`, `cost-decals/tex=1`, `cost-decals/attached=1` or `cost-decals/normal=1` (exactly one field, on the only rig that takes one).
Parsed parse(std::string_view scenario) {
    Parsed out;
    const size_t slash = scenario.find('/');
    const std::string_view base = scenario.substr(0, slash);
    const auto it = std::find(kAll.begin(), kAll.end(), base);
    if (it == kAll.end()) return out;
    out.base = *it; // the stable view
    if (slash != std::string_view::npos) {
        const std::string_view field = scenario.substr(slash + 1);
        if (out.base != kCost || (field != "bg=1" && field != "tex=1" && field != "attached=1" && field != "normal=1")) return out;
        out.bg = field == "bg=1";
        out.tex = field == "tex=1";
        out.attached = field == "attached=1";
        out.normal = field == "normal=1";
    }
    out.ok = true;
    return out;
}

DecalRigDecal maskDecal(u32 k, u32 i, u32 j) {
    DecalRigDecal d;
    d.centre = {(static_cast<float>(i) - 3.5f) * 0.9f, 0.0f, (static_cast<float>(j) - 3.5f) * 0.9f};
    d.size = {0.6f + 0.05f * static_cast<float>(k % 4u), 0.6f, 0.5f};
    d.rotation = glm::angleAxis(glm::radians(5.625f * static_cast<float>(k)), glm::vec3(0.0f, 1.0f, 0.0f)) *
                 glm::angleAxis(glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    d.component.sortOrder = static_cast<i32>(k);
    d.component.channels = DECAL_CHANNEL_BASE_COLOR;
    d.component.baseColorFactor = {1.0f, 0.0f, 0.0f, 1.0f};
    d.component.opacity = 1.0f;
    return d;
}

std::vector<DecalRigDecal> mask64Decals() {
    std::vector<DecalRigDecal> out;
    for (u32 j = 0; j < 8; ++j)
        for (u32 i = 0; i < 8; ++i) out.push_back(maskDecal(8u * j + i, i, j));
    return out;
}

DecalRigDecal singleDecal(glm::vec3 centre, glm::vec3 size) {
    DecalRigDecal d;
    d.centre = centre;
    d.size = size;
    d.component.channels = DECAL_CHANNEL_BASE_COLOR;
    d.component.baseColorFactor = {1.0f, 0.0f, 0.0f, 1.0f};
    d.component.opacity = 1.0f;
    return d;
}

std::vector<DecalRigDecal> costDecals() {
    std::vector<DecalRigDecal> out;
    for (u32 j = 0; j < 8; ++j) {
        for (u32 i = 0; i < 8; ++i) {
            const u32 k = 8u * j + i;
            DecalRigDecal d;
            d.centre = {(static_cast<float>(i) - 3.5f) * 1.2830f, 2.81f + (static_cast<float>(j) - 3.5f) * 0.6415f, -3.0f};
            d.size = {1.0264f, 0.57735f, 0.5f};
            d.component.channels = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC |
                                   DECAL_CHANNEL_OCCLUSION | DECAL_CHANNEL_EMISSION;
            d.component.baseColorFactor = {0.8f, 0.3f, 0.2f, 1.0f};
            d.component.roughness = 0.3f;
            d.component.metallic = 0.5f;
            d.component.occlusion = 0.7f;
            d.component.emissiveFactor = {0.1f, 0.1f, 0.1f};
            d.component.opacity = 1.0f;
            d.component.sortOrder = static_cast<i32>(k);
            out.push_back(d);
        }
    }
    return out;
}

// One lit, single-sided library material authored as a description (the route of ticket 06, as 04's addLibraryMaterial): the scene is
// given a placeholder record first and the description route fills it.
u32 addLitMaterial(GpuScene& scene, const std::string& name, float roughness, float metallic) {
    MaterialDescription d;
    d.base.baseColor = {0.5f, 0.5f, 0.5f, 1.0f};
    d.base.metallic = metallic;
    d.base.roughness = roughness;
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// ---- F16 ticket 38b1: the decal stage ------------------------------------------------------------------------------------------

bool startsWith(std::string_view text, std::string_view prefix) { return text.substr(0, prefix.size()) == prefix; }
bool endsWith(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}
bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

bool isEqualsRig(std::string_view base) { return startsWith(base, "decal-equals-material-"); }
bool isFootprintRig(std::string_view base) { return startsWith(base, "decal-footprint"); }
bool isFeaturesRig(std::string_view base) { return startsWith(base, "decal-features-"); }
bool isTexturedRig(std::string_view base) { return startsWith(base, "decal-textured"); } // F16 ticket 39
bool isAttachedRig(std::string_view base) { return startsWith(base, "decal-attached"); } // F16 ticket 41
bool isOrderRig(std::string_view base) { return startsWith(base, "decal-order"); }       // F16 ticket 41
bool isStageRig(std::string_view base) {
    return isEqualsRig(base) || isFootprintRig(base) || base == "decal-appear" || isFeaturesRig(base) || base == "decal-clip" || base == "decal-toggle" ||
           isTexturedRig(base) || isAttachedRig(base) || isOrderRig(base) || startsWith(base, "decal-normal-") || startsWith(base, "decal-emission");
}

glm::quat turn(float degrees, glm::vec3 axis) { return glm::angleAxis(glm::radians(degrees), axis); }

constexpr u32 kFourChannels = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC | DECAL_CHANNEL_OCCLUSION;

DecalRigDecal stageDecal(glm::vec3 centre, glm::vec3 size, glm::quat rotation, glm::vec4 colour, u32 channels, float opacity) {
    DecalRigDecal d;
    d.centre = centre;
    d.size = size;
    d.rotation = rotation;
    d.component.baseColorFactor = colour;
    d.component.channels = channels;
    d.component.opacity = opacity;
    d.component.sortOrder = 0;
    return d;
}

// The decal of the equals rigs (the -ref twin parks it at (0, -50, 0)): colour (0.8, 0.2, 0.1), roughness 0.35, metallic 0, occlusion 1.
std::vector<DecalRigDecal> equalsDecals(bool ref) {
    const glm::vec3 centre = ref ? glm::vec3(0.0f, -50.0f, 0.0f) : glm::vec3(0.0f, 1.2f, 0.0f);
    DecalRigDecal d = stageDecal(centre, {1.1f, 1.1f, 1.1f}, turn(30.0f, {0.0f, 1.0f, 0.0f}) * turn(20.0f, {1.0f, 0.0f, 0.0f}),
                                 {0.8f, 0.2f, 0.1f, 1.0f}, kFourChannels, 1.0f);
    d.component.roughness = 0.35f;
    d.component.metallic = 0.0f;
    d.component.occlusion = 1.0f;
    return {d};
}

// D1 on the floor, D2 on the wall, D3 across the floor-wall corner; `away` displaces every centre by (0, -50, 0).
std::vector<DecalRigDecal> footprintDecals(float opacity, bool away) {
    const glm::vec3 shift = away ? glm::vec3(0.0f, -50.0f, 0.0f) : glm::vec3(0.0f);
    DecalRigDecal d1 = stageDecal(glm::vec3(0.3f, 0.0f, 0.4f) + shift, {1.5f, 1.0f, 0.6f}, turn(25.0f, {0.0f, 1.0f, 0.0f}) * turn(-90.0f, {1.0f, 0.0f, 0.0f}),
                                  {0.1f, 0.6f, 0.9f, 1.0f}, kFourChannels, opacity);
    d1.component.roughness = 0.2f;
    d1.component.metallic = 1.0f;
    d1.component.occlusion = 0.5f;
    const DecalRigDecal d2 = stageDecal(glm::vec3(-1.5f, 1.5f, -2.0f) + shift, {1.0f, 1.0f, 0.4f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                                        {0.9f, 0.8f, 0.1f, 1.0f}, DECAL_CHANNEL_BASE_COLOR, opacity);
    const DecalRigDecal d3 = stageDecal(glm::vec3(2.0f, 0.2f, -1.9f) + shift, {1.0f, 1.0f, 1.0f}, turn(-45.0f, {1.0f, 0.0f, 0.0f}),
                                        {0.7f, 0.1f, 0.7f, 1.0f}, DECAL_CHANNEL_BASE_COLOR, opacity);
    return {d1, d2, d3};
}

// F16 ticket 39: the four decals of the decal-textured family, table order D0 .. D3 (sort orders 0 .. 3), colour factor (1, 1, 1, 1),
// roughness = metallic = occlusion = 1, opacity 1, channels colour | roughness | metallic | occlusion; `away` displaces every centre by
// (0, -50, 0).  D0 is the magnified decal (review R23), D3 sits over the receiver box.
std::vector<DecalRigDecal> texturedDecals(bool away) {
    const glm::vec3 shift = away ? glm::vec3(0.0f, -50.0f, 0.0f) : glm::vec3(0.0f);
    const glm::vec3 x(1.0f, 0.0f, 0.0f), y(0.0f, 1.0f, 0.0f);
    std::vector<DecalRigDecal> out;
    out.push_back(stageDecal(glm::vec3(1.8f, 0.0f, 3.2f) + shift, {3.2f, 3.2f, 0.6f}, turn(-90.0f, x), {1.0f, 1.0f, 1.0f, 1.0f}, kFourChannels, 1.0f));
    out.push_back(stageDecal(glm::vec3(0.0f, 0.0f, 0.5f) + shift, {2.0f, 2.0f, 0.6f}, turn(20.0f, y) * turn(-90.0f, x), {1.0f, 1.0f, 1.0f, 1.0f},
                             kFourChannels, 1.0f));
    out.push_back(stageDecal(glm::vec3(-1.5f, 0.0f, -1.2f) + shift, {3.0f, 3.0f, 0.6f}, turn(-90.0f, x), {1.0f, 1.0f, 1.0f, 1.0f}, kFourChannels, 1.0f));
    out.push_back(stageDecal(glm::vec3(2.2f, 0.3f, 0.5f) + shift, {1.6f, 1.6f, 1.4f}, turn(-90.0f, x), {1.0f, 1.0f, 1.0f, 1.0f}, kFourChannels, 1.0f));
    i32 order = 0;
    for (DecalRigDecal& d : out) {
        d.component.roughness = 1.0f;
        d.component.metallic = 1.0f;
        d.component.occlusion = 1.0f;
        d.component.sortOrder = order++;
    }
    return out;
}

// F16 ticket 39: the procedural textures, generated in double at the texel centres u = (x + 0.5) / 256, v = (y + 0.5) / 256, each channel
// quantised to 8 bits, row y = v (row 0 = v near 0, the engine's top-left UV origin).
constexpr u32 kTextureSize = 256;

u8 quantise(double c) { return static_cast<u8>(std::lround(std::clamp(c, 0.0, 1.0) * 255.0)); }

double smoothstep(double e0, double e1, double x) {
    const double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

double ripple(double t) { return std::clamp(4.0 * std::sin(8.0 * std::numbers::pi * t), -1.0, 1.0); }

// T1 (sRGB): c = 0.5 + 0.25 s(u) s(v): R = c, G = 1 - c, B = 0.5, A = 1 - smoothstep(0.42, 0.48, hypot(u - 0.5, v - 0.5)).
std::vector<u8> baseColourTexture() {
    std::vector<u8> bytes;
    bytes.reserve(static_cast<size_t>(kTextureSize) * kTextureSize * 4u);
    for (u32 y = 0; y < kTextureSize; ++y) {
        for (u32 x = 0; x < kTextureSize; ++x) {
            const double u = (static_cast<double>(x) + 0.5) / static_cast<double>(kTextureSize);
            const double v = (static_cast<double>(y) + 0.5) / static_cast<double>(kTextureSize);
            const double c = 0.5 + 0.25 * ripple(u) * ripple(v);
            bytes.push_back(quantise(c));
            bytes.push_back(quantise(1.0 - c));
            bytes.push_back(quantise(0.5));
            bytes.push_back(quantise(1.0 - smoothstep(0.42, 0.48, std::hypot(u - 0.5, v - 0.5))));
        }
    }
    return bytes;
}

// T2 (linear ORM): R = 0.5 + 0.5 u, G = 0.2 + 0.6 v, B = u >= 0.5 ? 1 : 0, A = 1.
std::vector<u8> ormTexture() {
    std::vector<u8> bytes;
    bytes.reserve(static_cast<size_t>(kTextureSize) * kTextureSize * 4u);
    for (u32 y = 0; y < kTextureSize; ++y) {
        for (u32 x = 0; x < kTextureSize; ++x) {
            const double u = (static_cast<double>(x) + 0.5) / static_cast<double>(kTextureSize);
            const double v = (static_cast<double>(y) + 0.5) / static_cast<double>(kTextureSize);
            bytes.push_back(quantise(0.5 + 0.5 * u));
            bytes.push_back(quantise(0.2 + 0.6 * v));
            bytes.push_back(quantise(u >= 0.5 ? 1.0 : 0.0));
            bytes.push_back(quantise(1.0));
        }
    }
    return bytes;
}

// F16 ticket 42: decal-clip's decal at its appearance (update 60): centre (-1.0, 0, 0.6), size (1.0, 1.0, 0.6),
// R_x(-90 deg), colour (0.9, 0.1, 0.1), roughness 0.2, metallic 0, channels colour | roughness, opacity 1.
std::vector<DecalRigDecal> clipDecals() {
    DecalRigDecal d = stageDecal({-1.0f, 0.0f, 0.6f}, {1.0f, 1.0f, 0.6f}, turn(-90.0f, {1.0f, 0.0f, 0.0f}),
                                 {0.9f, 0.1f, 0.1f, 1.0f}, DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS, 1.0f);
    d.component.roughness = 0.2f;
    d.component.metallic = 0.0f;
    return {d};
}

// F16 ticket 41: the decal of the attached family, LOCAL to the panel (identity rotation: it projects along the panel's local Z); `away`
// puts it 50 m behind the panel.
std::vector<DecalRigDecal> attachedDecals(bool away) {
    const glm::vec3 centre = away ? glm::vec3(0.0f, 0.0f, -50.0f) : glm::vec3(0.0f);
    return {stageDecal(centre, {0.8f, 0.8f, 0.5f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), {0.1f, 0.8f, 0.2f, 1.0f}, DECAL_CHANNEL_BASE_COLOR, 1.0f)};
}

// F16 ticket 41: the three overlapping decals A, B, C of the order family (world, R_x(-90 deg), 1.2 x 1.2 x 0.6, colour only); `swapped`
// exchanges the sort orders of A and B, `away` shifts every centre by (0, -50, 0).
std::vector<DecalRigDecal> orderDecals(bool swapped, bool away) {
    const glm::vec3 shift = away ? glm::vec3(0.0f, -50.0f, 0.0f) : glm::vec3(0.0f);
    const glm::quat flat = turn(-90.0f, {1.0f, 0.0f, 0.0f});
    DecalRigDecal a = stageDecal(glm::vec3(-0.2f, 0.0f, 0.4f) + shift, {1.2f, 1.2f, 0.6f}, flat, {0.9f, 0.1f, 0.1f, 1.0f}, DECAL_CHANNEL_BASE_COLOR, 1.0f);
    DecalRigDecal b = stageDecal(glm::vec3(0.3f, 0.0f, 0.6f) + shift, {1.2f, 1.2f, 0.6f}, flat, {0.1f, 0.1f, 0.9f, 1.0f}, DECAL_CHANNEL_BASE_COLOR, 1.0f);
    DecalRigDecal c = stageDecal(glm::vec3(0.0f, 0.0f, 0.9f) + shift, {1.2f, 1.2f, 0.6f}, flat, {0.1f, 0.9f, 0.1f, 1.0f}, DECAL_CHANNEL_BASE_COLOR, 0.5f);
    a.component.sortOrder = swapped ? 1 : 0;
    b.component.sortOrder = swapped ? 0 : 1;
    c.component.sortOrder = 1;
    return {a, b, c};
}

// F16 ticket 40: the decal of decal-normal-plane*: centre (0, 0, 0.5), size (4, 2, 0.6), R_y(30) R_x(-90), normal channel only, normalScale 1.
std::vector<DecalRigDecal> normalPlaneDecals(float opacity, bool away) {
    const glm::vec3 shift = away ? glm::vec3(0.0f, -50.0f, 0.0f) : glm::vec3(0.0f);
    DecalRigDecal d = stageDecal(glm::vec3(0.0f, 0.0f, 0.5f) + shift, {4.0f, 2.0f, 0.6f}, turn(30.0f, {0.0f, 1.0f, 0.0f}) * turn(-90.0f, {1.0f, 0.0f, 0.0f}),
                                 {1.0f, 1.0f, 1.0f, 1.0f}, DECAL_CHANNEL_NORMAL, opacity);
    d.component.normalScale = 1.0f;
    return {d};
}

// F16 ticket 40: the decal of decal-normal-sphere*: centre (0, 1.2, 0), size (2.2, 2.2, 2.2), identity rotation (it projects along world Z).
std::vector<DecalRigDecal> normalSphereDecals(bool away) {
    const glm::vec3 shift = away ? glm::vec3(0.0f, -50.0f, 0.0f) : glm::vec3(0.0f);
    DecalRigDecal d = stageDecal(glm::vec3(0.0f, 1.2f, 0.0f) + shift, {2.2f, 2.2f, 2.2f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), {1.0f, 1.0f, 1.0f, 1.0f},
                                 DECAL_CHANNEL_NORMAL, 1.0f);
    d.component.normalScale = 1.0f;
    return {d};
}

// F16 ticket 40: decal-footprint's D1 / D2 / D3 with D1 emission only (2, 1, 0.5), moved alone when away.
std::vector<DecalRigDecal> emissionDecals(bool away) {
    std::vector<DecalRigDecal> out = footprintDecals(1.0f, false);
    if (away) out[0].centre += glm::vec3(0.0f, -50.0f, 0.0f);
    out[0].component.channels = DECAL_CHANNEL_EMISSION;
    out[0].component.emissiveFactor = {2.0f, 1.0f, 0.5f};
    return out;
}

struct OrderEntry {
    std::string_view   suffix;
    std::array<u32, 3> order;
};
// The creation orders of the order rigs (R7: -o0 ... -o5 are the six permutations, -o6 repeats -o3); every other name is forward.
constexpr std::array<OrderEntry, 6> kOrders{{{"-o1", {2, 1, 0}}, {"-o2", {0, 2, 1}}, {"-o3", {1, 0, 2}}, {"-o4", {1, 2, 0}}, {"-o5", {2, 0, 1}}, {"-o6", {1, 0, 2}}}};

std::vector<u32> componentOrderOf(std::string_view base) {
    std::vector<u32> order = {0, 1, 2};
    for (const OrderEntry& e : kOrders)
        if (endsWith(base, e.suffix)) order.assign(e.order.begin(), e.order.end());
    return order;
}

// A stage rig's constants, derived once per flag from the name (no if / else chain with repeated bodies).
void fillStageSpec(DecalScenarioSpec& s, std::string_view base) {
    const bool oneByOne = startsWith(base, "decal-textured-1x1-"); // F16 ticket 39: the equals scene with 1 x 1 white textures
    const bool textured = isTexturedRig(base) && !oneByOne;
    const bool equals = isEqualsRig(base) || isFeaturesRig(base) || oneByOne; // F16 ticket 38b2: the feature rigs are the equals scene with a clearcoat
    const bool ref = equals && endsWith(base, "-ref");
    const bool away = (isFootprintRig(base) || textured) && contains(base, "-away");
    const bool half = base == "decal-footprint-half";
    const bool clip = base == "decal-clip"; // F16 ticket 42
    const bool attached = isAttachedRig(base); // F16 ticket 41
    const bool order = isOrderRig(base);
    const bool shifted = (attached || order) && contains(base, "-away");
    const bool orphan = attached && contains(base, "-orphan");
    const bool normalPlane = startsWith(base, "decal-normal-plane"); // F16 ticket 40
    const bool normalSphere = startsWith(base, "decal-normal-sphere");
    const bool emissionRig = startsWith(base, "decal-emission");
    const bool shadeAway = (normalPlane || normalSphere || emissionRig) && contains(base, "-away");
    s.stage = true;
    s.cameraPosition = {0.0f, 2.5f, 4.0f};
    s.cameraTarget = {0.0f, 0.5f, 0.0f};
    s.environment = 0.0f;
    s.mirroredFloor = base == "decal-footprint-mirrored" || base == "decal-textured-mirrored" || startsWith(base, "decal-normal-plane-mirrored");
    s.floorPatches = normalPlane; // F16 ticket 40
    s.decalNormalMap = normalPlane || normalSphere;
    s.receiverBox = textured;
    s.decalTextures = textured ? DecalTextureSet::Procedural : (oneByOne ? DecalTextureSet::White1x1 : DecalTextureSet::None);
    s.sphere = equals || clip || normalSphere;
    s.sphereRadius = normalSphere ? 1.0f : 0.5f; // F16 ticket 40
    s.sphereSlices = normalSphere ? 256u : 128u;
    s.sphereStacks = normalSphere ? 128u : 64u;
    s.sphereCentre = clip ? glm::vec3(-2.0f, 0.5f, -0.5f) : glm::vec3(0.0f, 1.2f, 0.0f);
    s.sphereDecalParameters = ref;
    s.sphereClearcoat = isFeaturesRig(base);
    s.pointLight = clip || (equals && (contains(base, "-ddgi") || contains(base, "-rtrefl")));
    s.appearAtUpdate = (base == "decal-appear" || clip) ? DecalValidation::AppearUpdate : -1;
    s.clipScript = clip;
    s.floorVertexColor = base == "decal-footprint-vc"; // F16 ticket 38c
    s.toggle = base == "decal-toggle";
    s.toggleTarget = s.toggle ? std::string_view("decal entities") : std::string_view{};
    s.attachedPanel = attached; // F16 ticket 41
    s.panelHierarchy = attached && endsWith(base, "-hier");
    s.panelMirrored = attached && endsWith(base, "-mirrored");
    s.destroyPanelAtUpdate = orphan ? DecalValidation::OrphanUpdate : -1;
    s.reuseAtUpdate = orphan && endsWith(base, "-orphan-reuse") ? DecalValidation::ReuseUpdate : -1;
    if (order) s.componentOrder = componentOrderOf(base);
    s.decals = attached ? attachedDecals(shifted)
                        : (order ? orderDecals(base == "decal-order-swapped", shifted)
                                 : (clip ? clipDecals()
                                         : (equals ? equalsDecals(ref)
                                                   : (textured ? texturedDecals(away)
                                                               : (normalPlane ? normalPlaneDecals(base == "decal-normal-plane-half" ? 0.5f : 1.0f, shadeAway)
                                                                              : (normalSphere ? normalSphereDecals(shadeAway)
                                                                                              : (emissionRig ? emissionDecals(shadeAway)
                                                                                                             : footprintDecals(half ? 0.5f : 1.0f, away))))))));
}

// A lit, single-sided library material with a base colour (the route of addLitMaterial).
u32 addStageMaterial(GpuScene& scene, const std::string& name, glm::vec4 baseColor, float roughness, float metallic, bool clearcoat = false,
                     bool doubleSided = false) {
    MaterialDescription d;
    if (clearcoat) { // F16 ticket 38b2: factor 1, roughness 0.1, no texture (the exact-module resolve then serves the scene)
        ClearcoatBlock coat;
        coat.factor = 1.0f;
        coat.roughness = 0.1f;
        d.clearcoat = coat;
    }
    d.base.baseColor = {baseColor.r, baseColor.g, baseColor.b, baseColor.a};
    d.base.metallic = metallic;
    d.base.roughness = roughness;
    d.base.doubleSided = doubleSided;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 40: the stage grey (0.5, roughness 0.8, metallic 0) with the normal map `normalTex` (KHR_texture_transform rotation pi / 2 on the
// normal slot when `rotated`) and the base-colour texture `baseTex` (INVALID_TEXTURE_INDEX: none; a plain texture beside the transformed normal
// slot makes the material PerSlot, analyzeTextureTransforms).
u32 addPatchMaterial(GpuScene& scene, const std::string& name, u32 normalTex, u32 baseTex, bool rotated) {
    MaterialDescription d;
    d.base.baseColor = {0.5f, 0.5f, 0.5f, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = 0.8f;
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    d.base.normalTexture.index = normalTex;
    d.base.baseColorTexture.index = baseTex;
    if (rotated) {
        UvTransform xf;
        xf.rotation = std::numbers::pi_v<float> / 2.0f;
        d.base.normalTexture.transform = xf;
    }
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
    scene.setMaterialDescription(index, d);
    return index;
}

// F16 ticket 40: a 4 x 4 RGBA texture of one colour (16 texels).
std::vector<u8> solidTexture(u8 r, u8 g, u8 b, u8 a) {
    std::vector<u8> bytes;
    bytes.reserve(64);
    for (u32 i = 0; i < 16u; ++i) {
        bytes.push_back(r);
        bytes.push_back(g);
        bytes.push_back(b);
        bytes.push_back(a);
    }
    return bytes;
}

// The instance lambda of setup with a scale.
EntityID addStageInstance(ECS& ecs, u32 mesh, glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
    const EntityID e = ecs.createEntity();
    TransformComponent transform;
    transform.position = position;
    transform.rotation = rotation;
    transform.scale = scale;
    transform.updateMatrix();
    ecs.addComponent(e, TransformComponent(transform));
    MeshInstanceComponent mi;
    mi.meshHandle = mesh;
    mi.materialIndex = material;
    mi.setVisible(true);
    mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
    mi.setStatic(true);
    ecs.addComponent(e, MeshInstanceComponent(mi));
    return e;
}

// A light entity: the position and the rotation (the light travels along its local -Z).
EntityID addStageLight(ECS& ecs, const LightComponent& light, glm::vec3 position, glm::quat rotation) {
    const EntityID e = ecs.createEntity();
    TransformComponent transform;
    transform.position = position;
    transform.rotation = rotation;
    transform.updateMatrix();
    ecs.addComponent(e, TransformComponent(transform));
    ecs.addComponent(e, LightComponent(light));
    return e;
}

} // namespace

// ---- spec ------------------------------------------------------------------------------------------------------------

bool DecalValidation::validScenario(std::string_view scenario) { return parse(scenario).ok; }
std::span<const std::string_view> DecalValidation::scenarios() { return kAll; }

float DecalValidation::environmentRadiance(std::string_view scenario) {
    const Parsed p = parse(scenario);
    return p.ok && p.base == kCost ? 0.5f : 0.0f;
}

DecalScenarioSpec DecalValidation::spec(std::string_view scenario) {
    const Parsed p = parse(scenario);
    if (!p.ok) throw std::invalid_argument("Unknown decal validation scenario: " + std::string(scenario));
    DecalScenarioSpec s;
    s.name = std::string(scenario);
    s.base = p.base;
    s.bg = p.bg;
    s.tex = p.tex;
    if (p.base == kCost) {
        s.normal = p.normal; // F16 ticket 40: normal=1 binds T1, T2 and TN on the costDecals()
        s.decalTextures = (p.tex || p.normal) ? DecalTextureSet::Procedural : DecalTextureSet::None; // F16 ticket 39: the decals of tex=1 are costDecals()
        s.decalNormalMap = p.normal;
        s.cameraPosition = {0.0f, 1.0f, 5.0f};
        s.cameraTarget = {0.0f, 1.0f, 0.0f};
        s.environment = 0.5f;
        s.room = true;
        if (!p.bg) s.decals = costDecals();
        if (p.attached) { // F16 ticket 41: the 64 decals made local to the back wall (position P, rotation R of setup), attached to it
            const glm::vec3 wallPosition(0.0f, 4.0f, -3.0f);
            const glm::quat wallRotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
            for (DecalRigDecal& d : s.decals) {
                d.centre = glm::inverse(wallRotation) * (d.centre - wallPosition);
                d.rotation = glm::inverse(wallRotation) * d.rotation;
            }
            s.attachToWall = true;
        }
        return s;
    }
    if (isStageRig(p.base)) { // F16 ticket 38b1
        fillStageSpec(s, p.base);
        return s;
    }
    s.cameraPosition = {0.0f, 2.5f, 4.0f};
    s.cameraTarget = {0.0f, 0.0f, 0.0f};
    s.floor = true;
    if (p.base == "decal-mask-64") {
        s.decals = mask64Decals();
    } else if (p.base == "decal-mask-near") {
        s.decals.push_back(singleDecal({0.0f, 2.5f, 4.0f}, {4.0f, 4.0f, 4.0f}));
    } else if (p.base == "decal-mask-behind") {
        s.decals.push_back(singleDecal({0.0f, 2.5f, 9.0f}, {1.0f, 1.0f, 1.0f}));
    } else { // decal-mask-appear: the first decal of decal-mask-64, created by the 61st call of update
        s.decals.push_back(maskDecal(0, 0, 0));
        s.appearAtUpdate = AppearUpdate;
    }
    return s;
}

// ---- bench -----------------------------------------------------------------------------------------------------------

DecalValidation::DecalValidation(std::string scenario, u32 toggleEvery)
    : scenario_(std::move(scenario)), spec_(spec(scenario_)), toggleEvery_(toggleEvery) { // throws for an unknown name
    name_ = "Decal validation: " + scenario_;
    if (toggleEvery_ > 0u && spec_.toggleTarget.empty())
        throw std::invalid_argument("decal toggling (--material-toggle-every) needs a decal rig with a toggle target: " + scenario_);
}

std::string_view DecalValidation::toggleTarget(std::string_view scenario) {
    return validScenario(scenario) ? spec(scenario).toggleTarget : std::string_view{};
}

bool DecalValidation::takeToggleEvent() {
    const bool event = toggleEvent_;
    toggleEvent_ = false;
    return event;
}

// F16 ticket 41: the entities first, in the order of `spec_.decals` (ids ascend A < B < C), then the components in the order of
// `spec_.componentOrder` (the order rigs bind no texture).
void DecalValidation::createOrderedDecals(ECS& ecs) {
    for (const DecalRigDecal& d : spec_.decals) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.position = d.centre;
        transform.rotation = d.rotation;
        transform.scale = d.size;
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform));
        decals_.push_back(e);
    }
    for (const u32 k : spec_.componentOrder) ecs.addComponent(decals_[k], DecalComponent(spec_.decals[k].component));
}

void DecalValidation::createDecals(ECS& ecs) {
    if (!spec_.componentOrder.empty()) {
        createOrderedDecals(ecs);
        return;
    }
    for (const DecalRigDecal& d : spec_.decals) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.position = d.centre;
        transform.rotation = d.rotation;
        transform.scale = d.size;
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform));
        DecalComponent component = d.component;
        if (spec_.decalTextures != DecalTextureSet::None) { // F16 ticket 39
            component.baseColorTexIndex = baseTexture_;
            component.ormTexIndex = ormTexture_;
        }
        if (spec_.decalNormalMap) component.normalTexIndex = normalTexture_; // F16 ticket 40
        if (attachTarget_ != INVALID_ENTITY) attachDecal(component, ecs, attachTarget_); // F16 ticket 41
        ecs.addComponent(e, DecalComponent(component));
        decals_.push_back(e);
    }
}

void DecalValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    if (setUp_) throw std::logic_error("Decal fixture already set up");
    setUp_ = true;
    updates_ = 0;
    textures.createDefaultTextures(); // idempotent; the materials reference none of them
    if (spec_.decalTextures == DecalTextureSet::Procedural) { // F16 ticket 39: T1 then T2 (consecutive bindless indices)
        const std::vector<u8> base = baseColourTexture();
        const std::vector<u8> orm = ormTexture();
        baseTexture_ = textures.loadTextureFromMemory(base.data(), kTextureSize, kTextureSize, 4, true);
        ormTexture_ = textures.loadTextureFromMemory(orm.data(), kTextureSize, kTextureSize, 4, false);
    } else if (spec_.decalTextures == DecalTextureSet::White1x1) {
        const std::array<u8, 4> white{255, 255, 255, 255};
        baseTexture_ = textures.loadTextureFromMemory(white.data(), 1, 1, 4, true);
        ormTexture_ = textures.loadTextureFromMemory(white.data(), 1, 1, 4, false);
    }
    if (spec_.decalNormalMap) { // F16 ticket 40: TN, 4 x 4 linear, every texel (164, 151, 247, 255)
        const std::vector<u8> tn = solidTexture(164, 151, 247, 255);
        normalTexture_ = textures.loadTextureFromMemory(tn.data(), 4, 4, 4, false);
    }
    if (spec_.floorPatches) { // F16 ticket 40: the patches' normal map (linear) and the rotated patch's plain base colour (sRGB)
        const std::vector<u8> map = solidTexture(140, 128, 250, 255);
        const std::vector<u8> white = solidTexture(255, 255, 255, 255);
        materialNormalTexture_ = textures.loadTextureFromMemory(map.data(), 4, 4, 4, false);
        whiteTexture_ = textures.loadTextureFromMemory(white.data(), 4, 4, 4, true);
    }

    // Local copy of the instance lambda of 04 / 31a.
    const auto instance = [&](u32 mesh, glm::vec3 position, glm::quat rotation, u32 material) {
        const EntityID e = ecs.createEntity();
        TransformComponent transform;
        transform.position = position;
        transform.rotation = rotation;
        transform.updateMatrix();
        ecs.addComponent(e, TransformComponent(transform));
        MeshInstanceComponent mi;
        mi.meshHandle = mesh;
        mi.materialIndex = material;
        mi.setVisible(true);
        mi.setCastsShadows(true); // the snapshot reader requires the visible and shadow roles to be equal
        mi.setStatic(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        return e;
    };
    const auto upload = [&](const MeshData& m) { return scene.uploadMesh(m.positions, m.normals, m.tangents, m.uvs, m.indices); };
    const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);

    if (spec_.floor) {
        const u32 material = addLitMaterial(scene, "decal-floor", 0.8f, 0.0f);
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(8.0f, 8.0f, 32, 32)), {0.0f, 0.0f, 0.0f}, identity, material));
    }
    if (spec_.room) {
        const u32 material = addLitMaterial(scene, "decal-room", 0.5f, 0.0f);
        const glm::vec3 xAxis(1.0f, 0.0f, 0.0f), zAxis(0.0f, 0.0f, 1.0f);
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(12.0f, 9.0f, 1, 1)), {0.0f, 0.0f, 1.5f}, identity, material));
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(12.0f, 8.0f, 1, 1)), {0.0f, 4.0f, -3.0f},
                                     glm::angleAxis(glm::radians(90.0f), xAxis), material));
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(8.0f, 9.0f, 1, 1)), {-6.0f, 4.0f, 1.5f},
                                     glm::angleAxis(glm::radians(-90.0f), zAxis), material));
        geometry_.push_back(instance(upload(ProceduralMeshes::generatePlane(8.0f, 9.0f, 1, 1)), {6.0f, 4.0f, 1.5f},
                                     glm::angleAxis(glm::radians(90.0f), zAxis), material));
        if (spec_.attachToWall) attachTarget_ = geometry_[1]; // F16 ticket 41: the back wall (the second room instance)
        // The sun, created after every instance (a light entity takes no SceneStore slot).
        sun_ = ecs.createEntity();
        const glm::vec3 towardSun = glm::normalize(glm::vec3(-0.45f, 0.55f, 0.70f));
        TransformComponent transform;
        transform.rotation = glm::quatLookAt(-towardSun, glm::vec3(0.0f, 1.0f, 0.0f));
        transform.updateMatrix();
        ecs.addComponent(sun_, TransformComponent(transform));
        LightComponent light;
        light.type = LightType::Directional;
        light.color = glm::vec3(1.0f);
        light.intensity = 3.0f;
        ecs.addComponent(sun_, LightComponent(light));
    }
    if (spec_.stage) { // F16 ticket 38b1: floor, wall, [sphere], sun, [point light] (the instances first: a light takes no store slot)
        const u32 stage = addStageMaterial(scene, "decal-stage", {0.5f, 0.5f, 0.5f, 1.0f}, 0.8f, 0.0f);
        const glm::vec3 one(1.0f);
        const glm::vec3 floorScale = spec_.mirroredFloor ? glm::vec3(-1.0f, 1.0f, 1.0f) : one;
        const MeshData floorMesh = ProceduralMeshes::generatePlane(8.0f, 8.0f, 32, 32);
        const std::vector<glm::vec4> floorColours =
            spec_.floorVertexColor ? std::vector<glm::vec4>(floorMesh.positions.size(), glm::vec4(1.0f)) : std::vector<glm::vec4>{};
        if (spec_.floorPatches) { // F16 ticket 40: three patches (plain, normal map, normal map with a per-slot transform), each scaled by floorScale
            const u32 mapped = addPatchMaterial(scene, "decal-normal-map", materialNormalTexture_, INVALID_TEXTURE_INDEX, false);
            const u32 rotated = addPatchMaterial(scene, "decal-normal-map-rotated", materialNormalTexture_, whiteTexture_, true);
            geometry_.push_back(addStageInstance(ecs, upload(ProceduralMeshes::generatePlane(2.7f, 8.0f, 11, 32)), {-2.65f, 0.0f, 0.0f}, identity, floorScale, stage));
            geometry_.push_back(addStageInstance(ecs, upload(ProceduralMeshes::generatePlane(2.6f, 8.0f, 10, 32)), {0.0f, 0.0f, 0.0f}, identity, floorScale, mapped));
            geometry_.push_back(addStageInstance(ecs, upload(ProceduralMeshes::generatePlane(2.7f, 8.0f, 11, 32)), {2.65f, 0.0f, 0.0f}, identity, floorScale, rotated));
        }
        if (!spec_.floorPatches) geometry_.push_back(addStageInstance(ecs, scene.uploadMesh(floorMesh.positions, floorMesh.normals, floorMesh.tangents, floorMesh.uvs,
                                                                   floorMesh.indices, floorColours), {0.0f, 0.0f, 0.0f}, identity, floorScale, stage));
        geometry_.push_back(addStageInstance(ecs, upload(ProceduralMeshes::generatePlane(8.0f, 4.0f, 32, 16)), {0.0f, 2.0f, -2.0f},
                                             glm::angleAxis(glm::radians(90.0f), glm::vec3(1.0f, 0.0f, 0.0f)), one, stage));
        if (spec_.receiverBox)
            geometry_.push_back(addStageInstance(ecs, upload(ProceduralMeshes::generateCube(0.5f)), {2.2f, 0.25f, 0.3f}, identity, {1.0f, 0.5f, 1.0f}, stage)); // F16 ticket 39: the step of D3 (stage grey)
        if (spec_.attachedPanel) { // F16 ticket 41: the post, then the moving panel the decal attaches to (mesh handles post 2, panel 3, quad 4)
            stageMaterial_ = stage;
            MeshData postMesh = ProceduralMeshes::generateCube(0.5f);
            for (glm::vec3& position : postMesh.positions) position *= glm::vec3(0.2f, 1.0f, 0.2f);
            post_ = addStageInstance(ecs, upload(postMesh), spec_.panelHierarchy ? glm::vec3(0.0f) : glm::vec3(0.0f, 0.5f, 0.0f), identity, one, stage);
            geometry_.push_back(post_);
            if (spec_.panelHierarchy) ecs.addComponent(post_, MotionComponent{glm::vec3(0.0f, 0.5f, 0.0f), 0.0f, 0.0f, 0.0f, 40u});
            MeshData panelMesh = ProceduralMeshes::generatePlane(1.0f, 1.0f, 8, 8); // turned so that its normal is local +Z
            for (glm::vec3& position : panelMesh.positions) position = glm::vec3(position.x, -position.z, 0.0f);
            for (glm::vec3& normal : panelMesh.normals) normal = glm::vec3(0.0f, 0.0f, 1.0f);
            const u32 panelMaterial = addStageMaterial(scene, "decal-panel", {0.5f, 0.5f, 0.5f, 1.0f}, 0.8f, 0.0f, false, true);
            const EntityID panel = addStageInstance(ecs, upload(panelMesh), spec_.panelHierarchy ? glm::vec3(0.2f, -0.2f, 0.0f) : glm::vec3(0.0f),
                                                    turn(-90.0f, {1.0f, 0.0f, 0.0f}), spec_.panelMirrored ? glm::vec3(-1.0f, 1.0f, 1.0f) : one,
                                                    panelMaterial);
            geometry_.push_back(panel);
            attachTarget_ = panel;
            if (spec_.panelHierarchy)
                ecs.addComponent(panel, HierarchyComponent{ecs.ref(post_)});
            else
                ecs.addComponent(panel, MotionComponent{glm::vec3(0.0f, 0.3f, 0.0f), 0.2f, 0.0f, 0.0f, 40u});
            if (spec_.reuseAtUpdate >= 0) reuseMesh_ = upload(ProceduralMeshes::generatePlane(0.5f, 0.5f, 1, 1));
        }
        if (spec_.sphere) {
            const u32 material = spec_.sphereDecalParameters
                                     ? addStageMaterial(scene, "decal-sphere-ref", {0.8f, 0.2f, 0.1f, 1.0f}, 0.35f, 0.0f, spec_.sphereClearcoat)
                                     : addStageMaterial(scene, "decal-sphere", {0.5f, 0.5f, 0.5f, 1.0f}, 0.8f, 0.0f, spec_.sphereClearcoat);
            geometry_.push_back(addStageInstance(ecs, upload(ProceduralMeshes::generateSphere(spec_.sphereRadius, spec_.sphereSlices, spec_.sphereStacks)), spec_.sphereCentre, identity, one, material));
        }
        LightComponent sun;
        sun.type = LightType::Directional;
        sun.color = glm::vec3(1.0f);
        sun.intensity = 3.0f;
        // The light travels along the sun's local -Z: the direction normalize(-0.4, -1.0, -0.3).
        sun_ = addStageLight(ecs, sun, {0.0f, 0.0f, 0.0f}, glm::quatLookAt(glm::normalize(glm::vec3(-0.4f, -1.0f, -0.3f)), glm::vec3(0.0f, 1.0f, 0.0f)));
        if (spec_.pointLight) {
            LightComponent point;
            point.type = LightType::Point;
            point.color = glm::vec3(1.0f, 0.9f, 0.8f);
            point.intensity = 20.0f;
            point.range = 10.0f;
            light_ = addStageLight(ecs, point, {1.5f, 2.0f, 1.0f}, identity);
        }
    }
    if (spec_.appearAtUpdate < 0 && !spec_.toggle) createDecals(ecs);
}

void DecalValidation::update(float, ECS& ecs) {
    if (updates_ == spec_.destroyPanelAtUpdate) { // F16 ticket 41: decal-attached-orphan*: the panel dies (attachTarget_ keeps its id)
        ecs.destroyEntity(attachTarget_);
        std::erase(geometry_, attachTarget_);
    }
    if (updates_ == spec_.reuseAtUpdate) { // F16 ticket 41: decal-attached-orphan-reuse: a quad takes the panel's recycled EntityID
        const EntityID quad = addStageInstance(ecs, reuseMesh_, {2.0f, 0.01f, 1.0f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(1.0f), stageMaterial_);
        if (quad != attachTarget_) throw std::logic_error("decal-attached-orphan-reuse: the quad did not reuse the panel's EntityID");
        geometry_.push_back(quad);
    }
    // decal-mask-appear / decal-appear / decal-clip: frame-keyed, the 61st call (index 60) creates the decals, once.
    if (spec_.appearAtUpdate >= 0 && updates_ == spec_.appearAtUpdate && decals_.empty()) createDecals(ecs);
    if (spec_.clipScript) clipStep(ecs); // F16 ticket 42
    if (spec_.toggle && toggleEvery_ > 0u && (static_cast<u32>(updates_) + 1u) % toggleEvery_ == 0u)
        toggleStep(ecs); // F16 ticket 38c: the Nth, 2Nth, ... call (MaterialValidation's schedule)
    ++updates_;
}

// F16 ticket 38c: decal-toggle: the decals are created when none exist and destroyed otherwise; every toggle raises the event.
void DecalValidation::toggleStep(ECS& ecs) {
    if (decals_.empty()) {
        createDecals(ecs);
    } else {
        for (const EntityID e : decals_) ecs.destroyEntity(e);
        decals_.clear();
    }
    toggleEvent_ = true;
}

float DecalValidation::clipCentreX(i32 update) { return -1.0f + static_cast<float>(update - AppearUpdate) / 60.0f; }

// F16 ticket 42: after its appearance decal-clip's centre moves +1/60 m along x per update (frame-keyed: about 3 pixels
// per frame at 1280x720); the update ClipDestroyUpdate destroys the entity (frames 180-239 have no decal).
void DecalValidation::clipStep(ECS& ecs) {
    if (decals_.empty() || updates_ <= AppearUpdate) return;
    if (updates_ >= ClipDestroyUpdate) {
        for (const EntityID e : decals_) ecs.destroyEntity(e);
        decals_.clear();
        return;
    }
    TransformComponent& t = ecs.getComponent<TransformComponent>(decals_.front());
    t.position.x = clipCentreX(updates_);
    t.updateMatrix();
}

void DecalValidation::teardown(ECS& ecs, GpuScene&) {
    for (EntityID e : decals_) ecs.destroyEntity(e);
    for (EntityID e : geometry_) ecs.destroyEntity(e);
    if (sun_ != INVALID_ENTITY) ecs.destroyEntity(sun_);
    if (light_ != INVALID_ENTITY) ecs.destroyEntity(light_);
    decals_.clear();
    geometry_.clear();
    sun_ = INVALID_ENTITY;
    light_ = INVALID_ENTITY;
    post_ = INVALID_ENTITY; // F16 ticket 41
    attachTarget_ = INVALID_ENTITY;
    updates_ = 0;
    setUp_ = false;
    baseTexture_ = INVALID_TEXTURE_INDEX; // F16 ticket 39: the textures stay in the manager, as every bench's
    ormTexture_ = INVALID_TEXTURE_INDEX;
    normalTexture_ = INVALID_TEXTURE_INDEX; // F16 ticket 40
    materialNormalTexture_ = INVALID_TEXTURE_INDEX;
    whiteTexture_ = INVALID_TEXTURE_INDEX;
}

CameraSetup DecalValidation::getDefaultCamera() const {
    return {spec_.cameraPosition, spec_.cameraTarget, glm::length(spec_.cameraTarget - spec_.cameraPosition), false};
}

} // namespace phosphor
