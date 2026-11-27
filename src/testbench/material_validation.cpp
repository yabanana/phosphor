#include "testbench/material_validation.h"
#include "testbench/transmission_validation.h"
#include "testbench/transparency_validation.h"
#include "testbench/decal_validation.h"
#include "testbench/particle_validation.h" // F16 ticket 35a
#include "testbench/chess_fixture.h"
#include "testbench/terrain_fixture.h"
#include "renderer/gpu_scene.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <tuple>
#include <stdexcept>
#include <utility>
#include <glm/gtc/quaternion.hpp>

namespace phosphor {
namespace {
// The names are mirrored by tools/f15_check.py SCENARIOS (tests/test_material_validation.cpp compares both).
constexpr std::array<std::string_view, 95> kScenarios{"base-grid-sun",  "base-grid-env",       "base-grid-env-resolve",
                                                      "furnace-base",   "furnace-resolve",     "roughness-extremes",
                                                      "roughness-extremes-sun", "specular-grid-sun",
                                                      "specular-grid-env-resolve", "specular-grid-point", "specular-grid-env", "furnace-specular",
                                                      "clearcoat-grid-sun", "clearcoat-grid-env-resolve", "clearcoat-grid-env",
                                                      "clearcoat-grid-point", "furnace-clearcoat",
                                                      "specular-grid-edit", "specular-grid-rough",
                                                      "sheen-grid-sun", "sheen-grid-env-resolve", "sheen-grid-env",
                                                      "sheen-grid-point", "furnace-sheen",
                                                      "aniso-grid-sun", "aniso-grid-env-resolve", "aniso-grid-env",
                                                      "aniso-grid-point", "furnace-aniso", "aniso-mirrored-sun",
                                                      "iridescence-grid-sun", "iridescence-grid-env-resolve", "iridescence-grid-env",
                                                      "iridescence-grid-point", "furnace-iridescence",
                                                      "subsurface-thin-sun", "subsurface-thin-env-resolve", "subsurface-thin-env",
                                                      "subsurface-thin-point", "furnace-thin-subsurface",
                                                      "subsurface-volumetric-sun", "subsurface-volumetric-radius",
                                                      "subsurface-volumetric-subpixel", "subsurface-volumetric-subpixel-off",
                                                      "subsurface-volumetric-backlit", "subsurface-volumetric-rough",
                                                      "subsurface-volumetric-env", "subsurface-volumetric-env-off", "subsurface-volumetric-hemi",
                                                      "subsurface-volumetric-hemi-off", "subsurface-volumetric-point",
                                                      "combo-coat-sheen-sun", "combo-coat-sheen-env", "combo-aniso-coat-sun",
                                                      "combo-aniso-coat-env", "combo-aniso-sheen-sun", "combo-aniso-sheen-env",
                                                      "combo-specular-sheen-sun", "combo-specular-sheen-env", "combo-irid-coat-sun",
                                                      "combo-irid-coat-env", "combo-irid-sheen-sun", "combo-irid-sheen-env",
                                                      "combo-irid-aniso-sun", "combo-irid-aniso-env", "combo-irid-specular-sun",
                                                      "combo-irid-specular-env", "combo-thin-coat-sun", "combo-thin-coat-env",
                                                      "combo-all-lobes-sun", "combo-all-lobes-env", "furnace-combinations",
                                                      "subsurface-thin-gi-back",
                                                      "iridescence-cost-nofilm", "iridescence-cost-lights8", "iridescence-cost-nofilm-lights8", "clearcoat-grid-coat-only-sun", "lobe-guide-coplanar",
                                                      "texture-coat-sun", "texture-coat-env-resolve", "texture-aniso-sun",
                                                      "texture-aniso-env-resolve", "texture-irid-sun", "texture-irid-env-resolve",
                                                      "texture-sheen-sun", "texture-sheen-env-resolve", "texture-thin-sun",
                                                      "texture-thin-env-resolve", "combo-aniso-panel-sun", "combo-aniso-panel-env", "aniso-narrow-sun", "sheen-probe-env", "combo-thin-lobes-sun", "combo-thin-lobes-env", "aniso-bent-env"};
constexpr float pi = 3.14159265358979323846f;

glm::quat orientLight(glm::vec3 towardLight) {
    // Same convention as the lighting fixtures: local -Z through the entity
    // matrix is the direction the light travels; the renderer negates it.
    const glm::vec3 direction = -glm::normalize(towardLight), forward(0, 0, -1);
    const float cosine = std::clamp(glm::dot(forward, direction), -1.0f, 1.0f);
    if (cosine > 0.999999f) return glm::quat(1, 0, 0, 0);
    if (cosine < -0.999999f) return glm::angleAxis(pi, glm::vec3(0, 1, 0));
    return glm::angleAxis(std::acos(cosine), glm::normalize(glm::cross(forward, direction)));
}

// F15.3 (ticket 19): the critical lobe combinations (tools/f15_reference.py composes them from the layering text of
// research/khr-materials.md section 12).  Every combination is a grid of texture-free spheres whose cells carry the lobes in play and
// their neutral neighbours (a cell with one lobe neutral reduces to the other, so the same grid also pins the single lobes).
using Cell = MaterialScenarioSpec::ComboCell;
// The scenario name as the string_view of its literal in kScenarios (the specs hold views; a name that is not declared there is a bug).
std::string_view declaredName(const std::string& wanted) {
    for (const std::string_view name : kScenarios)
        if (name == wanted) return name;
    throw std::logic_error("combination scenario not declared in kScenarios: " + wanted);
}
Cell withSpecular(Cell c, float ior, float factor, glm::vec3 color) {
    c.hasSpecular = true; c.ior = ior; c.specularFactor = factor; c.specularColor = color;
    return c;
}
Cell withCoat(Cell c, float factor, float roughness) { c.coatFactor = factor; c.coatRoughness = roughness; return c; }
Cell withSheen(Cell c, glm::vec3 color, float roughness) { c.sheenColor = color; c.sheenRoughness = roughness; return c; }
Cell withAniso(Cell c, float strength, float rotation) { c.anisoStrength = strength; c.anisoRotation = rotation; return c; }
Cell withIrid(Cell c, float factor, float ior, float thickness) {
    c.iridFactor = factor; c.iridIor = ior; c.iridThickness = thickness;
    return c;
}
Cell withThin(Cell c, float weight, glm::vec3 color) { c.thinWeight = weight; c.thinColor = color; return c; }

struct ComboLook {
    std::vector<float> roughness; // per column
    std::vector<float> metallic;  // per row
    glm::vec3          base;
    std::vector<Cell>  cells;     // rows x columns, row-major
    bool               combed = false;
    glm::vec3          towardSun{-0.8f, 0.35f, -0.3f};
    bool               quad = false;      // single-sided quad carriers instead of spheres (tangent +X of the mesh)
    float              yawDegrees = 0.0f; // quad carriers: rotation about the vertical after facing the camera
    float              rollDegrees = 0.0f; // quad carriers: rotation about the quad normal before the yaw
};

// One combination: `name`-sun (sun only: the direct gate) and `name`-env (environment 0.5 only: the exact quadrature through the
// transport, and, captured with --reflections off, the declared resolve model).  The grids share the base-grid rig.
void addCombination(std::vector<MaterialScenarioSpec>& out, const std::string& name, const ComboLook& look) {
    MaterialScenarioSpec sun;
    sun.name           = declaredName("combo-" + name + "-sun");
    sun.roughness      = look.roughness;
    sun.metallic       = look.metallic;
    sun.baseColor      = look.base;
    sun.sun            = true;
    sun.sunIrradiance  = 3.0f;
    sun.towardSun      = glm::normalize(look.towardSun);
    sun.combo          = look.cells;
    sun.combedCarriers = look.combed;
    sun.quadCarriers   = look.quad;
    sun.carrierYawDegrees  = look.yawDegrees;
    sun.carrierRollDegrees = look.rollDegrees;
    out.push_back(sun);
    MaterialScenarioSpec env = sun;
    env.name          = declaredName("combo-" + name + "-env");
    env.sun           = false;
    env.sunIrradiance = 0.0f;
    env.environment   = 0.5f;
    out.push_back(env);
}

// F15.3 (texture closure): the generated textures of the textured lobe fixtures (32 x 16 RGBA8, smooth functions of (u, v) at the
// texel centres; u runs around the sphere, the camera sees u in [0, 0.5], v runs from pole to pole).  Small on purpose: the sphere
// covers at least ~170 pixels, so the sampler magnifies (level 0, bilinear) everywhere the reference gates.
constexpr u32 kTextureW = 32, kTextureH = 16;
template <class F>
u32 uploadGenerated(TextureManager& textures, bool sRGB, F&& fn) {
    std::vector<u8> rgba(size_t(kTextureW) * kTextureH * 4);
    auto q = [](float x) { return u8(std::lround(std::clamp(x, 0.0f, 1.0f) * 255.0f)); };
    for (u32 y = 0; y < kTextureH; ++y)
        for (u32 x = 0; x < kTextureW; ++x) {
            const float u = (float(x) + 0.5f) / float(kTextureW), v = (float(y) + 0.5f) / float(kTextureH);
            const glm::vec4 c = fn(u, v);
            u8* texel = &rgba[(size_t(y) * kTextureW + x) * 4];
            texel[0] = q(c.x); texel[1] = q(c.y); texel[2] = q(c.z); texel[3] = q(c.w);
        }
    return textures.loadTextureFromMemory(rgba.data(), kTextureW, kTextureH, 4, sRGB);
}
struct FixtureTextures { u32 first = INVALID_TEXTURE_INDEX, second = INVALID_TEXTURE_INDEX; };
FixtureTextures makeFixtureTextures(TextureManager& textures, MaterialScenarioSpec::TextureFixture kind) {
    using TF = MaterialScenarioSpec::TextureFixture;
    constexpr float tau = 6.28318530718f;
    FixtureTextures t;
    switch (kind) {
    case TF::Coat:
        // first: the coat normal map (tangent space, linear): a smooth bump field of slopes up to 0.45; second: factor (R, ramp
        // over v) and roughness (G, varying over u) of the coat.
        t.first = uploadGenerated(textures, false, [](float u, float v) {
            const float nx = 0.45f * std::sin(tau * 2.0f * u), ny = 0.45f * std::sin(tau * 1.5f * v + 0.5f);
            const float nz = std::sqrt(1.0f - nx * nx - ny * ny);
            return glm::vec4(0.5f * (nx + 1.0f), 0.5f * (ny + 1.0f), 0.5f * (nz + 1.0f), 1.0f);
        });
        t.second = uploadGenerated(textures, false, [](float u, float v) {
            return glm::vec4(0.2f + 0.8f * v, 0.35f + 0.65f * (0.5f + 0.5f * std::cos(tau * u)), 1.0f, 1.0f);
        });
        break;
    case TF::Anisotropy:
        // direction rg = (cos a, sin a) with a = 2 pi (u - 0.25) (-90 .. +90 degrees over the visible half), strength b ramp over v
        t.first = uploadGenerated(textures, false, [](float u, float v) {
            const float a = tau * (u - 0.25f);
            return glm::vec4(0.5f * (std::cos(a) + 1.0f), 0.5f * (std::sin(a) + 1.0f), 0.3f + 0.7f * v, 1.0f);
        });
        break;
    case TF::Iridescence:
        // R = factor ramp over v, G = thickness weight (a slow wave over u and v: a metal film is steep in thickness, a faster wave gave
        // p99 0.011 on the first run, so the gradient is halved)
        t.first = uploadGenerated(textures, false, [](float u, float v) {
            return glm::vec4(0.3f + 0.7f * v, 0.5f + 0.5f * std::sin(tau * (0.5f * u + 0.25f * v + 0.1f)), 1.0f, 1.0f);
        });
        break;
    case TF::Sheen:
        // sRGB RGB = sheen colour, linear A = sheen roughness
        t.first = uploadGenerated(textures, true, [](float u, float v) {
            const float c = std::cos(0.5f * tau * u), s = std::sin(0.5f * tau * (u + v));
            return glm::vec4(0.3f + 0.7f * c * c, 0.3f + 0.7f * v, 0.3f + 0.7f * s * s,
                             0.2f + 0.8f * (0.5f + 0.5f * std::sin(tau * u + 0.5f * tau * v)));
        });
        break;
    case TF::Thin:
        // sRGB RGB = transmission colour, linear A = weight ramp over v
        t.first = uploadGenerated(textures, true, [](float u, float v) {
            return glm::vec4(1.0f, 0.4f + 0.6f * std::clamp(2.0f * u, 0.0f, 1.0f), 0.25f + 0.5f * v, 0.3f + 0.7f * v);
        });
        break;
    case TF::None: break;
    }
    return t;
}

// F15.3 (texture closure): the textured lobe fixtures.  Every lobe has a `-sun` scenario (the direct gate) and an `-env-resolve`
// scenario (the declared environment, --reflections off) on the same grid: 2 rows (a dielectric and a metal) x 3 columns, the cells
// binding different subsets of the texture slots so that each slot is also told apart from its factor-only twin.  Slots per lobe (the
// reference's "KHR texture fixtures" section lists the texture contents):
//   Coat        bit 0 coat normal, bit 1 coat factor (R) and roughness (G); a = coat roughness factor, b = coat normal scale
//   Anisotropy  one slot (direction rg + strength b); a = strength, b = rotation
//   Iridescence bit 0 thickness (G), bit 1 factor (R); a = factor, b = film ior, c = thickness minimum, d = maximum (nm)
//   Sheen       bit 0 colour (RGB, sRGB), bit 1 roughness (A); a = roughness factor, color = colour factor
//   Thin        bit 0 weight (A), bit 1 colour (RGB, sRGB); a = weight factor, color = colour factor
void addTextureScenarios(std::vector<MaterialScenarioSpec>& out) {
    using TF = MaterialScenarioSpec::TextureFixture;
    using TC = MaterialScenarioSpec::TextureCell;
    const glm::vec3 towardSun = glm::normalize(glm::vec3(-0.8f, 0.35f, -0.3f));
    const glm::vec3 thinSun   = glm::normalize(glm::vec3(-0.55f, 0.4f, -0.73f));
    const glm::vec3 copper(0.8f, 0.35f, 0.15f), dark(0.1f), thinBase(0.3f, 0.5f, 0.8f);
    const std::vector<float> metallic{0.0f, 1.0f}, dielectricRows{0.0f, 0.0f};
    auto add = [&](const char* sunName, const char* envName, TF fixture, float baseRoughness, glm::vec3 base, glm::vec3 sunDirection,
                   const std::vector<float>& rows, std::vector<TC> cells) {
        MaterialScenarioSpec sun;
        sun.name           = declaredName(sunName);
        sun.roughness      = std::vector<float>(3, baseRoughness);
        sun.metallic       = rows;
        sun.baseColor      = base;
        sun.sun            = true;
        sun.sunIrradiance  = 3.0f;
        sun.towardSun      = sunDirection;
        sun.cameraDistance = 2.8f;
        sun.combedCarriers = fixture == TF::Anisotropy;
        sun.textureFixture = fixture;
        sun.textureCells   = std::move(cells);
        out.push_back(sun);
        MaterialScenarioSpec env = sun;
        env.name          = declaredName(envName);
        env.sun           = false;
        env.sunIrradiance = 0.0f;
        env.environment   = 0.5f;
        out.push_back(env);
    };
    const auto both = [](auto make) { return std::vector<TC>{make(0), make(1), make(2), make(3), make(4), make(5)}; };
    // Cell index = row * 3 + column; the same column binds the same slots in both rows.
    add("texture-coat-sun", "texture-coat-env-resolve", TF::Coat, 0.5f, copper, towardSun, metallic, both([](int k) {
            TC c; const int column = k % 3;
            c.use = column == 0 ? 1u : (column == 1 ? 2u : 3u);
            c.a = column == 0 ? 0.3f : 1.0f; c.b = column == 2 ? 0.7f : 1.0f;
            return c;
        }));
    add("texture-aniso-sun", "texture-aniso-env-resolve", TF::Anisotropy, 0.3f, copper, towardSun, metallic, both([](int k) {
            TC c; const int column = k % 3;
            c.use = 1u;
            c.a = column == 2 ? 0.6f : 1.0f; c.b = column == 1 ? 0.78539816f : 0.0f;
            return c;
        }));
    add("texture-irid-sun", "texture-irid-env-resolve", TF::Iridescence, 0.3f, copper, towardSun, metallic, both([](int k) {
            TC c; const int column = k % 3;
            c.use = column == 0 ? 1u : 3u;
            c.a = 1.0f; c.b = column == 2 ? 1.8f : 1.3f; c.c = column == 2 ? 200.0f : 100.0f; c.d = column == 2 ? 600.0f : 500.0f;
            return c;
        }));
    add("texture-sheen-sun", "texture-sheen-env-resolve", TF::Sheen, 0.7f, dark, towardSun, metallic, both([](int k) {
            TC c; const int column = k % 3;
            c.use = column == 0 ? 1u : (column == 1 ? 2u : 3u);
            c.a = column == 0 ? 0.5f : 1.0f; c.color = column == 1 ? glm::vec3(0.8f) : glm::vec3(1.0f);
            return c;
        }));
    add("texture-thin-sun", "texture-thin-env-resolve", TF::Thin, 0.5f, thinBase, thinSun, dielectricRows, both([](int k) {
            TC c; const int column = k % 3, row = k / 3;
            c.use = column == 0 ? 1u : (column == 1 ? 2u : 3u);
            c.a = row == 0 ? 1.0f : 0.6f; c.color = column == 0 ? glm::vec3(1.0f, 0.55f, 0.25f) : glm::vec3(1.0f);
            return c;
        }));
}

void addCombinations(std::vector<MaterialScenarioSpec>& out) {
    constexpr float quarter = 0.78539816f, half = 1.57079633f;
    const glm::vec3 white(1.0f), orange(1.0f, 0.5f, 0.25f), blue(0.25f, 0.5f, 1.0f), warm(1.0f, 0.55f, 0.25f), teal(0.1f, 0.7f, 0.6f);
    const glm::vec3 copper(0.8f, 0.35f, 0.15f), darkCopper(0.3f, 0.15f, 0.08f), dark(0.1f);
    const Cell none{};
    auto grid = [](size_t rows, size_t cols, auto&& make) {
        std::vector<Cell> cells;
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c) cells.push_back(make(r, c));
        return cells;
    };
    // Clearcoat + sheen (no Khronos sample has it): rows = sheen (white 0.4, orange 0.75) over a dielectric, blue 0.5 over a metal;
    // columns = the coat (none, 0.5 / 0.3, 1 / 0.3, 1 / 0.6).  Dark rough base: the sheen is the visible feature, the coat over it.
    {
        const std::vector<std::pair<glm::vec3, float>> sheens{{white, 0.4f}, {orange, 0.75f}, {blue, 0.5f}};
        const std::vector<std::pair<float, float>>     coats{{0.0f, 0.0f}, {0.5f, 0.3f}, {1.0f, 0.3f}, {1.0f, 0.6f}};
        addCombination(out, "coat-sheen",
                       {std::vector<float>(4, 0.7f), {0.0f, 0.0f, 1.0f}, dark, grid(3, 4, [&](size_t r, size_t c) {
                            Cell cell = withSheen(none, sheens[r].first, sheens[r].second);
                            return coats[c].first > 0.0f ? withCoat(cell, coats[c].first, coats[c].second) : cell;
                        })});
    }
    // Anisotropy + clearcoat: rows = dielectric, metal (copper); columns = (strength 0.5 at pi/4, coat 1 / 0.3), (1 at 0, coat 1 / 0.3),
    // (1 at pi/2, coat 0.5 / 0.35), (no anisotropy, coat 1 / 0.3).
    addCombination(out, "aniso-coat",
                   {std::vector<float>(4, 0.3f), {0.0f, 1.0f}, copper, grid(2, 4, [&](size_t, size_t c) {
                        switch (c) {
                            case 0: return withCoat(withAniso(none, 0.5f, quarter), 1.0f, 0.3f);
                            case 1: return withCoat(withAniso(none, 1.0f, 0.0f), 1.0f, 0.3f);
                            case 2: return withCoat(withAniso(none, 1.0f, half), 0.5f, 0.35f);
                            default: return withCoat(none, 1.0f, 0.3f);
                        }
                    }), true});
    // Anisotropy + sheen (carried from ticket 11): rows = dielectric, metal; columns = the anisotropic lobe under a sheen.
    addCombination(out, "aniso-sheen",
                   {std::vector<float>(4, 0.3f), {0.0f, 1.0f}, darkCopper, grid(2, 4, [&](size_t, size_t c) {
                        switch (c) {
                            case 0: return withSheen(withAniso(none, 0.5f, quarter), white, 0.4f);
                            case 1: return withSheen(withAniso(none, 1.0f, 0.0f), orange, 0.4f);
                            case 2: return withSheen(withAniso(none, 1.0f, half), white, 0.75f);
                            default: return withSheen(none, white, 0.4f);
                        }
                    }), true});
    // Anisotropy on a YAWED, ROLLED panel (ticket 19, redesigned aniso-rotation-flipped control of the exact-environment keys): a panel yawed 50
    // degrees and rolled 20 degrees has a uniform tangent and an asymmetric view azimuth, so flipping the lobe rotation moves the sphere mean of the
    // constant environment (on a mirror-symmetric sphere it cannot: tools/test_f15_reference.py).  rows = dielectric, metal; columns = anisotropy 1
    // at pi/4 under a coat (1 / 0.3), under a white sheen (0.4), and alone.
    addCombination(out, "aniso-panel",
                   {std::vector<float>(3, 0.3f), {0.0f, 1.0f}, darkCopper, grid(2, 3, [&](size_t, size_t c) {
                        const Cell cell = withAniso(none, 1.0f, quarter);
                        switch (c) {
                            case 0: return withCoat(cell, 1.0f, 0.3f);
                            case 1: return withSheen(cell, white, 0.4f);
                            default: return cell;
                        }
                    }), false, glm::vec3(0.6f, 0.4f, 0.7f), true, 50.0f, 20.0f}); // the sun on the lit side of the yawed panels (the first run with the usual sun lit none)
    // Specular + sheen: rows = sheen (white 0.4, orange 0.75); columns = (sheen alone), (ior 2.4), (ior 1.33), (ior 1.5, weight 0.5, colour 2 1 .5).
    {
        const std::vector<std::pair<glm::vec3, float>> sheens{{white, 0.4f}, {orange, 0.75f}};
        addCombination(out, "specular-sheen",
                       {std::vector<float>(4, 0.35f), {0.0f, 0.0f}, glm::vec3(0.2f), grid(2, 4, [&](size_t r, size_t c) {
                            Cell cell = withSheen(none, sheens[r].first, sheens[r].second);
                            switch (c) {
                                case 0: return cell; // the sheen alone (the neutral extension)
                                case 1: return withSpecular(cell, 2.4f, 1.0f, white);
                                case 2: return withSpecular(cell, 1.33f, 1.0f, white);
                                default: return withSpecular(cell, 1.5f, 0.5f, glm::vec3(2.0f, 1.0f, 0.5f));
                            }
                        })});
    }
    // Iridescence + clearcoat (the interface between coat and film is ignored by the specification): rows = dielectric, metal;
    // columns = (film 400 nm, coat 1 / 0.3), (800 nm, coat 1 / 0.3), (film ior 1.8, 400 nm, coat 0.5 / 0.35), (film only).
    addCombination(out, "irid-coat",
                   {std::vector<float>(4, 0.3f), {0.0f, 1.0f}, copper, grid(2, 4, [&](size_t, size_t c) {
                        switch (c) {
                            case 0: return withCoat(withIrid(none, 1.0f, 1.3f, 400.0f), 1.0f, 0.3f);
                            case 1: return withCoat(withIrid(none, 1.0f, 1.3f, 800.0f), 1.0f, 0.3f);
                            case 2: return withCoat(withIrid(none, 1.0f, 1.8f, 400.0f), 0.5f, 0.35f);
                            default: return withIrid(none, 1.0f, 1.3f, 400.0f);
                        }
                    })});
    // Iridescence + sheen: rows = dielectric, metal; columns = film under a sheen, the last one the film alone.
    addCombination(out, "irid-sheen",
                   {std::vector<float>(4, 0.3f), {0.0f, 1.0f}, darkCopper, grid(2, 4, [&](size_t, size_t c) {
                        switch (c) {
                            case 0: return withSheen(withIrid(none, 1.0f, 1.3f, 400.0f), white, 0.4f);
                            case 1: return withSheen(withIrid(none, 1.0f, 1.3f, 800.0f), orange, 0.4f);
                            case 2: return withSheen(withIrid(none, 1.0f, 1.8f, 400.0f), white, 0.75f);
                            default: return withIrid(none, 1.0f, 1.3f, 600.0f); // the film alone
                        }
                    })});
    // Iridescence + anisotropy (carried from tickets 11/12): the exact environment integrates the film over V.H histograms of the
    // anisotropic half-vector quadrature (tools/f15_reference.py aniso_vh_histograms).
    addCombination(out, "irid-aniso",
                   {std::vector<float>(4, 0.3f), {0.0f, 1.0f, 0.0f}, copper, grid(3, 4, [&](size_t r, size_t c) {
                        if (r == 2) { // ticket 19 (redesigned control): a dielectric under a film of index 1.8 (400 nm), whose reflectance (1 - max F_irid
                                      // on the diffuse) is the larger term the additive-layering control removes (13.5 % of the exact environment against
                                      // 4.0 % without the row, reference model); anisotropy 0.5 only: strength 1 under an index 2.2 film measured 11.8 % in the engine
                            switch (c) {
                                case 0: return withAniso(withIrid(none, 1.0f, 1.8f, 400.0f), 0.5f, quarter);
                                case 2: return withAniso(withIrid(none, 1.0f, 1.8f, 400.0f), 0.5f, half);
                                default: return withIrid(none, 1.0f, 1.8f, 400.0f);
                            }
                        }
                        switch (c) {
                            case 0: return withAniso(withIrid(none, 1.0f, 1.3f, 400.0f), 0.5f, quarter);
                            case 1: return withAniso(withIrid(none, 1.0f, 1.3f, 800.0f), 1.0f, 0.0f);
                            case 2: return withAniso(withIrid(none, 1.0f, 1.3f, 400.0f), 1.0f, half);
                            default: return withIrid(none, 1.0f, 1.3f, 600.0f);
                        }
                    }), true});
    // Iridescence + ior/specular: rows = (400 nm, film ior 1.3), (800 nm, 1.3), (400 nm, film ior 1.8) over dielectrics, then a metal
    // (400 nm: the extension has no effect on a metal); columns = (film alone), (ior 1.8, weight 0.7, colour 1 .8 .6), (ior 2.4), (ior 1.5,
    // weight 0.5, colour 2 1 .5).  Strength 1 everywhere (for a fractional strength the specification's two forms of the diffuse weight
    // differ, see f15_reference.py irid_lobe_weights).
    {
        const std::vector<std::tuple<float, float, float>> films{{1.3f, 400.0f, 0.0f}, {1.3f, 800.0f, 0.0f}, {1.8f, 400.0f, 0.0f}, {1.3f, 400.0f, 1.0f}};
        addCombination(out, "irid-specular",
                       {std::vector<float>(4, 0.3f), {0.0f, 0.0f, 0.0f, 1.0f}, copper, grid(4, 4, [&](size_t r, size_t c) {
                            Cell cell = withIrid(none, 1.0f, std::get<0>(films[r]), std::get<1>(films[r]));
                            switch (c) {
                                case 0: return cell; // the film alone (the neutral extension)
                                case 1: return withSpecular(cell, 1.8f, 0.7f, glm::vec3(1.0f, 0.8f, 0.6f));
                                case 2: return withSpecular(cell, 2.4f, 1.0f, white);
                                default: return withSpecular(cell, 1.5f, 0.5f, glm::vec3(2.0f, 1.0f, 0.5f));
                            }
                        })});
    }
    // Thin subsurface + clearcoat: rows = thin weight 0.5 (warm), 1 (teal); columns = coat (none), (1 / 0.3), (0.5 / 0.35), (1 / 0.6);
    // sun behind the spheres (the thin-sun rig): the transmitted lobe under the coat.
    addCombination(out, "thin-coat",
                   {std::vector<float>(4, 0.5f), {0.0f, 0.0f, 0.0f}, glm::vec3(0.3f, 0.5f, 0.8f), grid(3, 4, [&](size_t r, size_t c) {
                        // row 2 (ticket 19, redesigned control): weight 1 with a white transmission colour, so that the transmitted lobe carries
                        // almost all the radiance and the control that lets it escape the coat moves the sphere mean of the exact environment
                        Cell cell = r == 2 ? withThin(none, 1.0f, white) : withThin(none, r == 0 ? 0.5f : 1.0f, r == 0 ? warm : teal);
                        switch (c) {
                            case 1: return withCoat(cell, 1.0f, 0.3f);
                            case 2: return withCoat(cell, 0.5f, 0.35f);
                            case 3: return withCoat(cell, 1.0f, 0.6f);
                            default: return cell;
                        }
                    }), false, glm::normalize(glm::vec3(-0.55f, 0.4f, -0.73f))});
    // Thin subsurface under every other lobe (ticket 16 closure): rows = (weight 1, white) and (0.6, warm); columns = + sheen (white 0.4), + anisotropy (1 at
    // pi/4), + iridescence (film 1.5 / 400 nm), + ior/specular (1.8, weight 0.7, colour 1 .8 .6).  Sun from the side: the left half of every sphere is lit
    // from the front (reflected lobes), the right half from behind (transmitted lobe under the layers).
    addCombination(out, "thin-lobes",
                   {std::vector<float>(5, 0.3f), {0.0f, 0.0f}, glm::vec3(0.3f, 0.5f, 0.8f), grid(2, 5, [&](size_t r, size_t c) {
                        Cell cell = withThin(none, r == 0 ? 1.0f : 0.6f, r == 0 ? white : warm);
                        switch (c) {
                            case 0: return withSheen(cell, white, 0.4f);
                            case 1: return withAniso(cell, 1.0f, quarter);
                            case 2: return withIrid(cell, 1.0f, 1.3f, 400.0f); // the film the first run measured at 5.04 % against the exact environment
                            case 3: return withIrid(cell, 1.0f, 1.5f, 400.0f);
                            default: return withSpecular(cell, 1.8f, 0.7f, glm::vec3(1.0f, 0.8f, 0.6f));
                        }
                    }), true, glm::vec3(-0.9f, 0.3f, -0.25f)});
    // Everything but the film at once (ior/specular + coat + sheen + anisotropy): rows = dielectric, metal.
    addCombination(out, "all-lobes",
                   {std::vector<float>(4, 0.3f), {0.0f, 1.0f}, copper, grid(2, 4, [&](size_t, size_t c) {
                        switch (c) {
                            case 0: return withAniso(withSheen(withCoat(withSpecular(none, 1.8f, 0.7f, glm::vec3(1.0f, 0.8f, 0.6f)), 0.5f, 0.35f), white, 0.4f), 0.5f, quarter);
                            case 1: return withAniso(withSheen(withCoat(withSpecular(none, 1.8f, 0.7f, glm::vec3(1.0f, 0.8f, 0.6f)), 0.5f, 0.35f), white, 0.4f), 1.0f, 0.0f);
                            case 2: return withAniso(withSheen(withCoat(withSpecular(none, 2.4f, 1.0f, white), 1.0f, 0.3f), orange, 0.75f), 1.0f, half);
                            default: return withSheen(withCoat(withSpecular(none, 1.5f, 0.5f, glm::vec3(2.0f, 1.0f, 0.5f)), 1.0f, 0.6f), blue, 0.4f);
                        }
                    }), true});
    // Furnace over every implemented combination: white base, environment 1, no sun.  Rows 0-1 dielectric, rows 2-3 metal; the ten
    // combinations run over (row % 2, column); the column roughness varies the base lobe.
    {
        const std::vector<Cell> combos{
            withSheen(withCoat(none, 1.0f, 0.3f), white, 0.4f),                                                           // coat + sheen
            withCoat(withAniso(none, 1.0f, quarter), 1.0f, 0.3f),                                                         // aniso + coat
            withSheen(withAniso(none, 1.0f, quarter), white, 0.4f),                                                       // aniso + sheen
            withSheen(withSpecular(none, 1.8f, 0.7f, glm::vec3(1.0f, 0.8f, 0.6f)), white, 0.4f),                          // specular + sheen
            withCoat(withIrid(none, 1.0f, 1.3f, 400.0f), 1.0f, 0.3f),                                                     // irid + coat
            withSheen(withIrid(none, 1.0f, 1.3f, 400.0f), white, 0.4f),                                                   // irid + sheen
            withAniso(withIrid(none, 1.0f, 1.3f, 400.0f), 1.0f, quarter),                                                 // irid + aniso
            withSpecular(withIrid(none, 1.0f, 1.3f, 400.0f), 1.8f, 0.7f, glm::vec3(1.0f, 0.8f, 0.6f)),                    // irid + specular
            withThin(withCoat(none, 1.0f, 0.3f), 1.0f, white),                                                            // thin + coat
            withAniso(withSheen(withCoat(withIrid(withSpecular(none, 1.8f, 0.7f, glm::vec3(1.0f, 0.8f, 0.6f)), 1.0f, 1.3f, 400.0f), 1.0f, 0.3f), white, 0.4f), 1.0f, quarter)};
        MaterialScenarioSpec furnace;
        furnace.name           = declaredName("furnace-combinations");
        furnace.roughness      = {0.2f, 0.35f, 0.5f, 0.7f, 0.9f};
        furnace.metallic       = {0.0f, 0.0f, 1.0f, 1.0f};
        furnace.baseColor      = glm::vec3(1.0f);
        furnace.environment    = 1.0f;
        furnace.combedCarriers = true;
        furnace.combo          = grid(4, 5, [&](size_t r, size_t c) { return combos[(r % 2) * 5 + c]; });
        out.push_back(furnace);
    }
}

const std::vector<MaterialScenarioSpec>& specs() {
    // roughness 0.1 and 0.2 have alpha < 0.05: the sun disk uses the declared
    // spiral quadrature there (the reference's quadrature mask).
    static const std::vector<float> roughness{0.1f, 0.2f, 0.35f, 0.5f, 0.7f, 0.85f, 1.0f};
    static const std::vector<float> metallic{0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
    static const glm::vec3 copper(0.8f, 0.35f, 0.15f);
    // Side-lit and slightly from behind (V.L about -0.33): the half vector sits
    // far from the view direction, so Schlick's (1 - V.H)^5 is non-negligible
    // and a missing or wrong Fresnel term is visible in the direct grid.
    static const glm::vec3 towardSun = glm::normalize(glm::vec3(-0.8f, 0.35f, -0.3f));
    // F15.1 (ticket 05): KHR_materials_ior x KHR_materials_specular on texture-free spheres.  Columns
    // are IORs (0 = the permanent Fresnel = 1 mode, 1.0 f0 = 0, 1.33 water, 1.5 the default, 2.4
    // diamond), rows are (specularFactor, specularColor): the neutral pair, a weight, a colour above 1
    // (f0 clamped before the weight), both; the last row is metallic 1, on which both extensions must
    // have no effect.  One roughness (0.35, alpha 0.12: wide lobe, no sun quadrature) keeps the grid small.
    static const std::vector<float> specIor{0.0f, 1.0f, 1.33f, 1.5f, 2.4f};
    static const std::vector<float> specRoughness(5, 0.35f);
    static const std::vector<float> specMetallic{0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    static const std::vector<float> specFactor{1.0f, 0.5f, 1.0f, 0.5f, 0.5f};
    static const std::vector<glm::vec3> specColor{glm::vec3(1.0f), glm::vec3(1.0f), glm::vec3(2.0f),
                                                  glm::vec3(2.0f, 1.0f, 0.5f), glm::vec3(2.0f)};
    // F15.1 (ticket 07): the same grid lit by one point light, side-lit from behind like the sun (V.L about
    // -0.5 at the grid centre, so Fresnel discriminates f90 and the specular weight).  Spheres may shadow
    // their neighbours: DI traces that visibility (the reference casts the same shadow rays), the legacy
    // resolve's local lights are unshadowed (reference without visibility).  9 m from the grid centre,
    // 250 W/sr gives about the sun's 3 W/m^2; range 100 m keeps the engine's window within 5e-4 of 1
    // (declared exactly by the reference).
    static const glm::vec3 gridCentre(0.0f, 2.0f, 0.0f);
    static const MaterialPointLight backLight{gridCentre + 9.0f * glm::normalize(glm::vec3(-0.65f, 0.55f, -0.52f)),
                                              250.0f, 100.0f};
    // F15.3 (ticket 09): KHR_materials_clearcoat on texture-free spheres.  Rows are the coat factor (0 = no coat, the
    // neutral material; 0.25, 0.5, 1), then coat 1 over a base of ior 2.4 (a different base F0 than the coat's fixed
    // 0.04: the Sample Renderer deviation "coat F0 from the material ior" is only visible there), then a metal under a
    // full coat.  Columns are the coat roughness: 0 and 0.05 (alpha 0.002 and 0.0025) and 0.15 (alpha 0.0225) exercise the
    // sun disk's narrow-lobe quadrature, 0.4 and 1.0 are wide.  The base is dielectric copper at roughness 0.6: a rough
    // base under a smooth coat, so the coat reflection is the sharp feature the denoiser must keep.
    static const std::vector<float> coatRoughness{0.0f, 0.05f, 0.15f, 0.4f, 1.0f};
    static const std::vector<float> coatFactor{0.0f, 0.25f, 0.5f, 1.0f, 1.0f, 1.0f};
    static const std::vector<float> coatBaseIor{0.0f, 0.0f, 0.0f, 0.0f, 2.4f, 0.0f}; // 0 = no ior block in that row
    static const std::vector<float> coatBaseRoughness(5, 0.6f);
    static const std::vector<float> coatMetallic{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    static const glm::vec3 coatGridCentre(0.0f, 2.5f, 0.0f);
    static const MaterialPointLight coatBackLight{coatGridCentre + 9.0f * glm::normalize(glm::vec3(-0.65f, 0.55f, -0.52f)),
                                                  250.0f, 100.0f};
    // F15.3 (ticket 10): KHR_materials_sheen on texture-free spheres.  Rows are the sheen colour (0 = no sheen, the neutral
    // material; white; an orange and a blue to see the colour of the fuzz and the max3 albedo scaling), columns are the
    // sheen roughness 0.1 ... 1 (alpha_g = r^2 from 0.01 to 1).  The base is a dark, rough dielectric (grey 0.1,
    // roughness 0.7) so the sheen is the visible feature; the grid is lit from the side and slightly from behind (the
    // base-grid rig), where the Charlie lobe (which peaks at grazing half vectors) is strongest.
    static const std::vector<glm::vec3> sheenColors{glm::vec3(0.0f), glm::vec3(1.0f), glm::vec3(1.0f, 0.5f, 0.25f),
                                                    glm::vec3(0.25f, 0.5f, 1.0f)};
    static const std::vector<float> sheenRoughnesses{0.1f, 0.3f, 0.5f, 0.75f, 1.0f};
    static const std::vector<float> sheenBaseRoughness(5, 0.7f);
    static const std::vector<float> sheenMetallic(4, 0.0f);
    static const glm::vec3 sheenBase(0.1f);
    static const glm::vec3 sheenGridCentre(0.0f, 1.5f, 0.0f);
    static const MaterialPointLight sheenBackLight{sheenGridCentre + 9.0f * glm::normalize(glm::vec3(-0.65f, 0.55f, -0.52f)),
                                                   250.0f, 100.0f};
    // F15.3 (ticket 11): KHR_materials_anisotropy on texture-free COMBED spheres (a uniform tangent field facing the
    // camera, handedness -1).  Rows are the strength {0 (no extension), 0.5, 1} over a dielectric (copper base) and then over
    // a metal; columns are the rotation {0, pi/4, pi/2, -pi/4}: 0 and pi/2 stretch the highlight along and across the comb,
    // +-pi/4 are the two diagonals (the pair that tells the rotation direction).  Base roughness 0.3 (alpha 0.09: a wide
    // lobe for the sun disk rule, no quadrature mask), base copper.
    static const std::vector<float> anisoStrength{0.0f, 0.5f, 1.0f, 0.0f, 0.5f, 1.0f};
    static const std::vector<float> anisoMetallic{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    static const std::vector<float> anisoRotation{0.0f, 0.78539816f, 1.57079633f, -0.78539816f};
    static const std::vector<float> anisoRoughness(4, 0.3f);
    // ticket 11 (F15.3 closure): narrow lobes, alpha_b = 0.0064 .. 0.04 (< 0.05: the sun disk uses the engine's spiral rule there)
    static const std::vector<float> anisoNarrowRoughness{0.08f, 0.12f, 0.16f, 0.2f};
    static const glm::vec3 anisoGridCentre(0.0f, 2.5f, 0.0f);
    static const MaterialPointLight anisoBackLight{anisoGridCentre + 9.0f * glm::normalize(glm::vec3(-0.65f, 0.55f, -0.52f)),
                                                   250.0f, 100.0f};
    // The mirrored carrier fixture: two rows (dielectric, metal) at strength 1, every column at rotation pi/4; columns
    // alternate plain and MIRRORED instances (scale x = -1) over meshes of handedness -1 then +1, so the rotation direction,
    // the tangent handedness w and the world-matrix determinant each flip the lobe on their own.
    static const std::vector<float> mirrorStrength{1.0f, 1.0f};
    static const std::vector<float> mirrorMetallic{0.0f, 1.0f};
    static const std::vector<float> mirrorRotation(4, 0.78539816f);
    static const std::vector<bool>  mirrorColumns{false, true, false, true};
    static const std::vector<float> mirrorHandedness{-1.0f, -1.0f, 1.0f, 1.0f};
    // F15.3 (ticket 12): KHR_materials_iridescence on texture-free spheres.  Rows are (factor, film ior) over a copper
    // dielectric (rows 0-2) and then a copper metal (rows 3-5): (0.5, 1.3), (1, 1.3), (1, 1.8); columns are the thickness
    // {0, 200, 400, 600, 800, 1200} nm (the MAXIMUM, the specification's thickness without a thickness texture; the minimum keeps
    // its default 100 nm so that a control reading the minimum differs in every column).  Thickness 0 disables the film (the
    // neutral column).  Base roughness 0.3 (alpha 0.09: a wide lobe for the sun disk rule, no quadrature mask).  Same rig as the
    // other grids (sun 3 W/m2, 250 W/sr point light 9 m from the grid centre, V.L about -0.5).
    static const std::vector<float> iridFactor{0.5f, 1.0f, 1.0f, 0.5f, 1.0f, 1.0f};
    static const std::vector<float> iridIor{1.3f, 1.3f, 1.8f, 1.3f, 1.3f, 1.8f};
    static const std::vector<float> iridThickness{0.0f, 200.0f, 400.0f, 600.0f, 800.0f, 1200.0f};
    static const std::vector<float> iridMetallic{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    static const std::vector<float> iridRoughness(6, 0.3f);
    static const glm::vec3 iridGridCentre(0.0f, 2.5f, 0.0f);
    static const MaterialPointLight iridBackLight{iridGridCentre + 9.0f * glm::normalize(glm::vec3(-0.65f, 0.55f, -0.52f)),
                                                  250.0f, 100.0f};
    // F15 closure (ticket 12): per-light cost fixtures of the iridescence lobe (tools/f15_costs.py t4-iridescence; they have no
    // reference and no gate, so the runner does not list them).  `iridescence-cost-nofilm` is the film-free twin of
    // `iridescence-grid-point`: identical spheres and rig (every sphere carries the block, so the same feature union and
    // pipelines) but thickness 0 in every column, which disables the film by the specification's rule.  `-lights8` replaces the one
    // point light by eight on the same 9 m arc around the grid centre (each 250/8 W/sr, so the brightness stays comparable): the
    // slope of the shading cost over the light count, with and without the film, is the cost of the film per light.
    static const std::vector<float> iridThicknessOff(6, 0.0f);
    static const std::vector<MaterialPointLight> iridEightLights = [] {
        std::vector<MaterialPointLight> lights;
        const glm::vec3 axis = glm::normalize(glm::vec3(-0.65f, 0.55f, -0.52f));
        for (u32 i = 0; i < 8; ++i) {
            const float angle = (static_cast<float>(i) - 3.5f) * 0.12f; // +-0.42 rad about the vertical
            const glm::quat turn = glm::angleAxis(angle, glm::vec3(0.0f, 1.0f, 0.0f));
            lights.push_back({glm::vec3(0.0f, 2.5f, 0.0f) + 9.0f * (turn * axis), 250.0f / 8.0f, 100.0f});
        }
        return lights;
    }();
    // F15.3 (ticket 16): the thin subsurface (diffuse transmission) lobe.  Rows are the weight {0 (no extension, the neutral
    // material), 0.25, 0.5, 1}, columns the transmission colour {white, warm, teal}, over a blue-grey base (so the reflected and the
    // transmitted colour are told apart) of roughness 0.5.  The sun sits BEHIND the spheres (V.L about -0.73 at the grid centre):
    // the visible face is lit through the transmitted lobe, a crescent on the upper left from the front (the reflected lobe,
    // reduced by 1 - w).  Spheres are used for the sun and environment scenarios (N.V from 0 to 1 for the environment tables); the
    // point-light scenario uses single-sided quads (no self-occlusion of the DI shadow rays) and has no weight-0 row (a row that
    // nothing reaches would have no lit pixels; the sun scenario carries the neutral row).
    static const std::vector<float> thinRoughness(3, 0.5f);
    static const std::vector<float> thinMetallic4(4, 0.0f);
    static const std::vector<float> thinMetallic3(3, 0.0f);
    static const std::vector<float> thinWeights4{0.0f, 0.25f, 0.5f, 1.0f};
    static const std::vector<float> thinWeights3{0.25f, 0.5f, 1.0f};
    static const std::vector<glm::vec3> thinColors{glm::vec3(1.0f), glm::vec3(1.0f, 0.55f, 0.25f), glm::vec3(0.1f, 0.7f, 0.6f)};
    static const std::vector<glm::vec3> thinWhite(3, glm::vec3(1.0f));
    static const std::vector<float> thinFurnaceRoughness{0.2f, 0.5f, 0.9f};
    static const glm::vec3 thinBase(0.3f, 0.5f, 0.8f);
    static const glm::vec3 thinSun = glm::normalize(glm::vec3(-0.55f, 0.4f, -0.73f));
    static const glm::vec3 thinPointCentre(0.0f, 1.0f, 0.0f);
    static const MaterialPointLight thinBackLight{thinPointCentre + 9.0f * glm::normalize(glm::vec3(-0.55f, 0.4f, -0.73f)), 250.0f,
                                                  100.0f};
    // F15.3 (ticket 17): the volumetric subsurface mode (screen-space diffusion).  Texture-free spheres of radius 0.4 m on a
    // light grey base (0.8) of roughness 0.35 (alpha_b 0.1225: the largest roughness at which the Mitsuba rough dielectric lets out more than the brightest fixture colour 0.85, A_max 0.887; at 0.7 it returns only 0.507 and the reference is declared invalid), lit
    // by a sun from the SIDE (toward the sun (-0.9, 0.25, 0.35): the terminator crosses the visible disc to the right of its
    // centre).  Rows are the material: skin-like (multiple-scattering colour (0.85, 0.55, 0.45), radiusScale (1, 0.5, 0.25),
    // isotropic) and jade-like (0.30, 0.70, 0.45), (0.5, 1, 0.7), g = 0.3; columns the (weight, radius): {0 (neutral), 0.5 @ 0.08 m,
    // 1 @ 0.04 m, 1 @ 0.08 m, 1 @ 0.16 m}, i.e. weight {0, 0.5, 1} at the nominal radius 0.08 m and the radius sweep x0.5 / x1 / x2
    // at weight 1.  The radius sweep scene shares columns 2-4 with it (identical pieces: the reference render is cached across both)
    // and adds x0.25 and x3.  The mean free path of the dominant (green) channel at the nominal radius is 0.04 m (4.5 px at the
    // 5.5 m camera).
    static const std::vector<float> volRoughness(5, 0.35f);
    static const std::vector<float> volMetallic2(2, 0.0f);
    static const std::vector<float> volWeights{0.0f, 0.5f, 1.0f, 1.0f, 1.0f};
    static const std::vector<float> volRadii{0.08f, 0.08f, 0.04f, 0.08f, 0.16f};
    static const std::vector<float> volSweepRadii{0.02f, 0.24f, 0.04f, 0.08f, 0.16f};
    static const std::vector<float> volSweepWeights(5, 1.0f);
    static const std::vector<glm::vec3> volColors{glm::vec3(0.85f, 0.55f, 0.45f), glm::vec3(0.30f, 0.70f, 0.45f)};
    static const std::vector<glm::vec3> volScales{glm::vec3(1.0f, 0.5f, 0.25f), glm::vec3(0.5f, 1.0f, 0.7f)};
    static const std::vector<float> volAnisotropy{0.0f, 0.3f};
    static const glm::vec3 volBase(0.8f);
    static const std::vector<float> pointRadii{0.04f, 0.08f, 0.16f, 0.04f, 0.08f};
    static const glm::vec3 volSun = glm::normalize(glm::vec3(-0.9f, 0.25f, 0.35f));
    static const MaterialPointLight volPoint{6.0f * volSun, 108.0f, 100.0f};
    // Sub-pixel fixture: weight {1, 1, 0.5, 0.5} x radius {0.0005, 0.002, 0.0005, 0.002} m (the mean free path is at most 0.002 m =
    // 0.23 px at the 5.5 m camera), subsurface colour = the base colour (so the "diffusion skipped" image IS the base model), g = 0.
    // `-off` is the identical scene without any block: the runner compares the two engine captures.
    static const std::vector<float> subRoughness(4, 0.35f);
    static const std::vector<float> subMetallic1(1, 0.0f);
    static const std::vector<float> subWeights{1.0f, 1.0f, 0.5f, 0.5f};
    static const std::vector<float> subRadii{0.0005f, 0.002f, 0.0005f, 0.002f};
    static const std::vector<glm::vec3> subColors{volBase};
    static const std::vector<glm::vec3> subScales{glm::vec3(1.0f, 0.5f, 0.25f)};
    static const std::vector<float> subAnisotropy{0.0f};
    static const std::vector<float> envWeights(4, 1.0f);
    static const std::vector<glm::vec3> envColors{glm::vec3(0.30f, 0.70f, 0.45f)};
    // Back-lit thick fixture: the sun BEHIND the spheres (V.L about -0.96), weight 1, radius {0.08, 0.16} m, both materials.  Measured
    // and reported, not gated: screen-space diffusion cannot carry light through a thick volume (a declared limit).
    // Boundary-roughness fixture (ticket 18, the rt-walk albedo table over the roughness): the side-lit scene at weight {1, 1, 1, 0.5, 0.5} and a
    // boundary roughness {0.25, 0.5, 0.7, 0.5, 0.7} (alpha_b 0.0625 / 0.25 / 0.49), radius 0.08 m, both materials.  The albedo table
    // saturates a colour above the largest albedo the boundary lets through (0.948 / 0.717 / 0.503): both sides use the saturated medium.
    static const std::vector<float> roughRoughness{0.25f, 0.5f, 0.7f, 0.5f, 0.7f};
    static const std::vector<float> roughWeights{1.0f, 1.0f, 1.0f, 0.5f, 0.5f};
    static const std::vector<float> roughRadii(5, 0.08f);
    static const std::vector<float> backRoughness(2, 0.35f);
    static const std::vector<float> backWeights(2, 1.0f);
    static const std::vector<float> backRadii{0.08f, 0.16f};
    static const glm::vec3 backSun = glm::normalize(glm::vec3(0.15f, 0.25f, -0.96f));
    static const std::vector<MaterialScenarioSpec> baseSpecs{
        {"base-grid-sun", roughness, metallic, copper, true, 3.0f, towardSun, 0.0f},
        {"base-grid-env", roughness, metallic, copper, false, 0.0f, towardSun, 0.5f},
        // The same scene as base-grid-env without the specular transport: the resolve
        // evaluates the declared environment itself (run with --reflections off
        // --lighting-denoise custom); gated against the declared-model reference.
        {"base-grid-env-resolve", roughness, metallic, copper, false, 0.0f, towardSun, 0.5f},
        {"furnace-base", roughness, metallic, glm::vec3(1.0f), false, 0.0f, towardSun, 1.0f},
        // Same scene without the specular transport: the resolve evaluates the
        // declared environment deterministically (run with --reflections off).
        {"furnace-resolve", roughness, metallic, glm::vec3(1.0f), false, 0.0f, towardSun, 1.0f},
        // Roughness 0 is the declared clamp (0.04); 1 is the upper bound.
        {"roughness-extremes", {0.0f, 1.0f}, {0.0f, 0.5f, 1.0f}, copper, true, 3.0f, towardSun, 0.3f},
        // The same spheres lit by the sun only (environment 0): the direct gate applies.
        {"roughness-extremes-sun", {0.0f, 1.0f}, {0.0f, 0.5f, 1.0f}, copper, true, 3.0f, towardSun, 0.0f},
        // Sun only: the direct gate applies (the extension lobes of the resolve and forward paths).
        {"specular-grid-sun", specRoughness, specMetallic, copper, true, 3.0f, towardSun, 0.0f, specIor, specFactor,
         specColor},
        // Environment only, deterministic resolve (--reflections off --lighting-denoise custom): the
        // declared split-sum model f0 * A + f90 * B per lobe.
        {"specular-grid-env-resolve", specRoughness, specMetallic, copper, false, 0.0f, towardSun, 0.5f, specIor,
         specFactor, specColor},
        // One point light only (no sun, environment 0): the resolve's local lights with --lighting legacy,
        // ReSTIR or clustered DI otherwise (the DI grid of ticket 07).
        {"specular-grid-point", specRoughness, specMetallic, copper, false, 0.0f, towardSun, 0.0f, specIor,
         specFactor, specColor, {backLight}},
        // F15.1 (ticket 08): the same grid and environment as specular-grid-env-resolve with the specular transport on
        // (SSR by default; the runner also captures it with RT reflections and with the probe path).
        {"specular-grid-env", specRoughness, specMetallic, copper, false, 0.0f, towardSun, 0.5f, specIor, specFactor,
         specColor},
        // Furnace over EXTENDED materials: the ior x specular grid at base colour 1 under a uniform environment of
        // radiance 1 (the runner also captures it without the transport, deterministic resolve terms).
        {"furnace-specular", specRoughness, specMetallic, glm::vec3(1.0f), false, 0.0f, towardSun, 1.0f, specIor,
         specFactor, specColor},
        // F15.3 (ticket 09) clearcoat grids.  Sun only: the direct gate (coat lobe in the sun-disk quadrature).
        {"clearcoat-grid-sun", coatBaseRoughness, coatMetallic, copper, true, 3.0f, towardSun, 0.0f, {}, {}, {}, {},
         coatFactor, coatRoughness, coatBaseIor},
        // F15 closure (ticket 09): clearcoat-grid-sun without the ior block of row 4: every sphere carries the clearcoat block only, so
        // the scene's feature union is the coat-only mask 2 (clearcoat-grid-sun is mask 3).  No reference, no gate: the pixels of the
        // other rows must equal clearcoat-grid-sun's (tools/f15_coat_only_check.py).
        {"clearcoat-grid-coat-only-sun", coatBaseRoughness, coatMetallic, copper, true, 3.0f, towardSun, 0.0f, {}, {}, {}, {},
         coatFactor, coatRoughness, {}},
        // F15 closure (ticket 06): ONE carrier mesh of 16 exactly coplanar, fully overlapping layers (same positions, one draw), the vertex
        // normals of layer i tilted by (i - 7.5) * 4 degrees about +X, under the sun, coat factor 0.6.  Run with the overflow receivers
        // forced (--debug-meshlets 1 --debug-meshlets-corrupt count): all 16 fragments of a pixel pass the equal-depth test, the colour
        // attachments keep the LAST (primitive order) and the guide must keep the record of the SAME fragment (raster order group); the
        // coat normal of the guide is the shading normal of the fragment, so --debug-lobe-guide FAILs on a mismatch.
        // tools/f15_lobe_guide_coplanar_check.py; --debug-lobe-guide-no-rog is the control.
        {.name = "lobe-guide-coplanar", .roughness = {0.3f}, .metallic = {0.0f}, .baseColor = glm::vec3(0.8f), .sun = true,
         .sunIrradiance = 3.0f, .towardSun = glm::normalize(glm::vec3(0.4f, 0.6f, 0.7f)), .environment = 0.0f,
         .clearcoatFactor = {0.6f}, .clearcoatRoughness = {0.3f}, .cameraDistance = 2.0f,
         .layerTiltDegrees = {-30.0f, -26.0f, -22.0f, -18.0f, -14.0f, -10.0f, -6.0f, -2.0f, 2.0f, 6.0f, 10.0f, 14.0f, 18.0f, 22.0f, 26.0f, 30.0f}},
        // Environment only, deterministic resolve (--reflections off --lighting-denoise custom): the declared coat term.
        {"clearcoat-grid-env-resolve", coatBaseRoughness, coatMetallic, copper, false, 0.0f, towardSun, 0.5f, {}, {}, {},
         {}, coatFactor, coatRoughness, coatBaseIor},
        // The same scene with the specular transport on: the coat term in the environment, the coat lobe in the transport.
        {"clearcoat-grid-env", coatBaseRoughness, coatMetallic, copper, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {},
         coatFactor, coatRoughness, coatBaseIor},
        // One point light only (no sun, environment 0), side-lit from behind like specular-grid-point.
        {"clearcoat-grid-point", coatBaseRoughness, coatMetallic, copper, false, 0.0f, towardSun, 0.0f, {}, {}, {},
         {coatBackLight}, coatFactor, coatRoughness, coatBaseIor},
        // Furnace over coated materials: albedo 1 under a uniform environment of radiance 1 (the runner also captures it
        // without the transport).
        {"furnace-clearcoat", coatBaseRoughness, coatMetallic, glm::vec3(1.0f), false, 0.0f, towardSun, 1.0f, {}, {}, {},
         {}, coatFactor, coatRoughness, coatBaseIor},
        // Clip fixture of ticket 08 (not gated against the reference): the grid and environment of specular-grid-env
        // with the strong runtime edit of --material-toggle-every (tools/f15_clip_check.py: recovery after an edit).
        {"specular-grid-edit", specRoughness, specMetallic, copper, false, 0.0f, towardSun, 0.5f, specIor, specFactor,
         specColor, {}, {}, {}, {}, true},
        // Adaptive-shading fixture of ticket 08 (tools/f15_clip_check.py): rough (>= 0.75) dielectric spheres, the
        // reuse domain of visibility_adaptive, with every extension of the grid, lit by the sun (plain resolve).
        {"specular-grid-rough", std::vector<float>(5, 0.85f), std::vector<float>(5, 0.0f), copper, true, 3.0f, towardSun,
         0.0f, specIor, specFactor, specColor},
        // F15.3 (ticket 10) sheen grids.  Sun only: the direct gate (Charlie lobe and albedo scaling, point-evaluated disk).
        {"sheen-grid-sun", sheenBaseRoughness, sheenMetallic, sheenBase, true, 3.0f, towardSun, 0.0f, {}, {}, {}, {}, {}, {}, {},
         false, sheenColors, sheenRoughnesses},
        // Environment only, deterministic resolve (--reflections off --lighting-denoise custom): the declared sheen term.
        {"sheen-grid-env-resolve", sheenBaseRoughness, sheenMetallic, sheenBase, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {},
         {}, {}, {}, false, sheenColors, sheenRoughnesses},
        // ticket 10 (F15.3 closure): the sheen grid on a BLACK base (no diffuse term, which keeps the declared environment), lit by a cooked probe of
        // constant radiance 0.2 (tools/f15_check.py writes it) while the declared environment is 0.5: the specular and sheen terms must carry the
        // probe radiance, not the declared one (decision 06: probe radiance at N x Charlie albedo).
        {"sheen-probe-env", sheenBaseRoughness, sheenMetallic, glm::vec3(0.0f), false, 0.0f, towardSun, 0.5f, {}, {}, {}, {},
         {}, {}, {}, false, sheenColors, sheenRoughnesses},
        // The same scene with the specular transport on: sheen is not sampled, the environment term comes from the composition.
        {"sheen-grid-env", sheenBaseRoughness, sheenMetallic, sheenBase, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {}, {}, {},
         {}, false, sheenColors, sheenRoughnesses},
        // One point light only (no sun, environment 0), side-lit from behind like the other grids.
        {"sheen-grid-point", sheenBaseRoughness, sheenMetallic, sheenBase, false, 0.0f, towardSun, 0.0f, {}, {}, {},
         {sheenBackLight}, {}, {}, {}, false, sheenColors, sheenRoughnesses},
        // Furnace over sheen materials: base albedo 1 under a uniform environment of radiance 1 (the runner also captures it
        // without the transport).
        {"furnace-sheen", sheenBaseRoughness, sheenMetallic, glm::vec3(1.0f), false, 0.0f, towardSun, 1.0f, {}, {}, {}, {}, {},
         {}, {}, false, sheenColors, sheenRoughnesses},
        // F15.3 (ticket 11) anisotropy grids.  Sun only: the direct gate (the anisotropic lobe at the disk centre).
        {"aniso-grid-sun", anisoRoughness, anisoMetallic, copper, true, 3.0f, towardSun, 0.0f, {}, {}, {}, {}, {}, {}, {}, false, {},
         {}, anisoStrength, anisoRotation},
        // ticket 11: the anisotropy grid for the legacy hemisphere environment (run with --legacy-environment: the bent-normal fetch of the README is visible there).
        {"aniso-bent-env", anisoRoughness, anisoMetallic, copper, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {}, {}, {}, {}, false, {},
         {}, anisoStrength, anisoRotation},
        {"aniso-narrow-sun", anisoNarrowRoughness, anisoMetallic, copper, true, 3.0f, towardSun, 0.0f, {}, {}, {}, {}, {}, {}, {}, false, {},
         {}, anisoStrength, anisoRotation},
        // Environment only, deterministic resolve (--reflections off --lighting-denoise custom): the declared anisotropy term.
        {"aniso-grid-env-resolve", anisoRoughness, anisoMetallic, copper, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {}, {}, {}, {},
         false, {}, {}, anisoStrength, anisoRotation},
        // The same scene with the specular transport on: the anisotropic lobe in the transport (VNDF sampling) and the environment.
        {"aniso-grid-env", anisoRoughness, anisoMetallic, copper, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {}, {}, {}, {}, false, {},
         {}, anisoStrength, anisoRotation},
        // One point light only (no sun, environment 0), side-lit from behind like the other grids.
        {"aniso-grid-point", anisoRoughness, anisoMetallic, copper, false, 0.0f, towardSun, 0.0f, {}, {}, {}, {anisoBackLight}, {},
         {}, {}, false, {}, {}, anisoStrength, anisoRotation},
        // Furnace over anisotropic materials: base albedo 1 under a uniform environment of radiance 1 (the runner also
        // captures it without the transport).
        {"furnace-aniso", anisoRoughness, anisoMetallic, glm::vec3(1.0f), false, 0.0f, towardSun, 1.0f, {}, {}, {}, {}, {}, {}, {},
         false, {}, {}, anisoStrength, anisoRotation},
        // Mirrored carriers under the sun: rotation direction, handedness w and mirrored instances (see above).
        {"aniso-mirrored-sun", std::vector<float>(4, 0.3f), mirrorMetallic, copper, true, 3.0f, towardSun, 0.0f, {}, {}, {}, {}, {},
         {}, {}, false, {}, {}, mirrorStrength, mirrorRotation, mirrorColumns, mirrorHandedness},
        // F15.3 (ticket 12) iridescence grids.  Sun only: the direct gate (the film at V.H of the disk centre).
        {"iridescence-grid-sun", iridRoughness, iridMetallic, copper, true, 3.0f, towardSun, 0.0f, {}, {}, {}, {}, {}, {}, {}, false,
         {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThickness},
        // Environment only, deterministic resolve (--reflections off --lighting-denoise custom): the declared film at N.V.
        {"iridescence-grid-env-resolve", iridRoughness, iridMetallic, copper, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {}, {}, {}, {},
         false, {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThickness},
        // The same scene with the specular transport on: the weight uses the film at the sampled V.H.
        {"iridescence-grid-env", iridRoughness, iridMetallic, copper, false, 0.0f, towardSun, 0.5f, {}, {}, {}, {}, {}, {}, {}, false,
         {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThickness},
        // One point light only (no sun, environment 0), side-lit from behind like the other grids.
        {"iridescence-grid-point", iridRoughness, iridMetallic, copper, false, 0.0f, towardSun, 0.0f, {}, {}, {}, {iridBackLight}, {},
         {}, {}, false, {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThickness},
        // F15 closure (ticket 12): cost twins of iridescence-grid-point, see the declarations above.
        {"iridescence-cost-nofilm", iridRoughness, iridMetallic, copper, false, 0.0f, towardSun, 0.0f, {}, {}, {}, {iridBackLight}, {},
         {}, {}, false, {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThicknessOff},
        {"iridescence-cost-lights8", iridRoughness, iridMetallic, copper, false, 0.0f, towardSun, 0.0f, {}, {}, {}, iridEightLights, {},
         {}, {}, false, {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThickness},
        {"iridescence-cost-nofilm-lights8", iridRoughness, iridMetallic, copper, false, 0.0f, towardSun, 0.0f, {}, {}, {}, iridEightLights, {},
         {}, {}, false, {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThicknessOff},
        // Furnace over iridescent materials: base albedo 1 under a uniform environment of radiance 1 (also without the transport).
        {"furnace-iridescence", iridRoughness, iridMetallic, glm::vec3(1.0f), false, 0.0f, towardSun, 1.0f, {}, {}, {}, {}, {}, {}, {},
         false, {}, {}, {}, {}, {}, {}, iridFactor, iridIor, iridThickness},
        // F15.3 (ticket 16) thin subsurface.  Sun behind the spheres only: the direct gate (reflected (1 - w) and transmitted lobe
        // at the disk centre).
        {.name = "subsurface-thin-sun", .roughness = thinRoughness, .metallic = thinMetallic4, .baseColor = thinBase, .sun = true,
         .sunIrradiance = 3.0f, .towardSun = thinSun, .environment = 0.0f, .subsurfaceWeight = thinWeights4,
         .subsurfaceColor = thinColors},
        // Environment only, deterministic resolve (--reflections off --lighting-denoise custom): the declared transmitted weight.
        {.name = "subsurface-thin-env-resolve", .roughness = thinRoughness, .metallic = thinMetallic4, .baseColor = thinBase,
         .towardSun = thinSun, .environment = 0.5f, .subsurfaceWeight = thinWeights4, .subsurfaceColor = thinColors},
        // The same scene with the specular transport on: the back-side environment of the composition (exact quadrature gate).
        {.name = "subsurface-thin-env", .roughness = thinRoughness, .metallic = thinMetallic4, .baseColor = thinBase,
         .towardSun = thinSun, .environment = 0.5f, .subsurfaceWeight = thinWeights4, .subsurfaceColor = thinColors},
        // One point light BEHIND single-sided quads only (no sun, environment 0): the resolve's local lights with --lighting legacy,
        // ReSTIR or clustered DI otherwise.  DI receivers skip lights with N.L <= 0 today (diBRDFWeighted).
        {.name = "subsurface-thin-point", .roughness = thinRoughness, .metallic = thinMetallic3, .baseColor = thinBase,
         .towardSun = thinSun, .environment = 0.0f, .pointLights = {thinBackLight}, .subsurfaceWeight = thinWeights3,
         .subsurfaceColor = thinColors, .quadCarriers = true},
        // Furnace over thin materials: white base, white transmission colour, albedo 1 under a uniform environment of radiance 1
        // (reflected + transmitted <= 1: energy moved, not added); columns vary the base roughness (the runner also captures it
        // without the transport).
        {.name = "furnace-thin-subsurface", .roughness = thinFurnaceRoughness, .metallic = thinMetallic4,
         .baseColor = glm::vec3(1.0f), .towardSun = thinSun, .environment = 1.0f, .subsurfaceWeight = thinWeights4,
         .subsurfaceColor = thinWhite},
        // F15.1 (ticket 19): GI at -N of the thin lobe (tools/f15_thin_gi_back_check.py, DDGI + DI): weight-1 quads of three transmission
        // colours in front of a sunlit diffuse wall; the sun comes from the camera side at 60 degrees from the wall normal's complement.
        {.name = "subsurface-thin-gi-back", .roughness = thinRoughness, .metallic = {0.0f}, .baseColor = glm::vec3(0.0f),
         .sun = true, .sunIrradiance = 3.0f, .towardSun = glm::normalize(glm::vec3(0.8f, 0.3f, 0.52f)), .environment = 0.0f,
         .subsurfaceWeight = {1.0f}, .subsurfaceColor = thinColors, .quadCarriers = true, .giBackWall = true, .giWallAlbedo = 0.8f},
        // F15.3 (ticket 17) volumetric subsurface.  Sun only (environment 0): the gate against the Mitsuba volumetric random walk.
        {.name = "subsurface-volumetric-sun", .roughness = volRoughness, .metallic = volMetallic2, .baseColor = volBase, .sun = true,
         .sunIrradiance = 3.0f, .towardSun = volSun, .environment = 0.0f, .volumetricWeight = volWeights, .volumetricRadius = volRadii,
         .volumetricColor = volColors, .volumetricRadiusScale = volScales, .volumetricAnisotropy = volAnisotropy},
        // The radius sweep (weight 1, radius x0.25 / x0.5 / x1 / x2 / x3 of the nominal 0.08 m; columns 2-4 equal the scene above).
        {.name = "subsurface-volumetric-radius", .roughness = volRoughness, .metallic = volMetallic2, .baseColor = volBase, .sun = true,
         .sunIrradiance = 3.0f, .towardSun = volSun, .environment = 0.0f, .volumetricWeight = volSweepWeights,
         .volumetricRadius = volSweepRadii, .volumetricColor = volColors, .volumetricRadiusScale = volScales,
         .volumetricAnisotropy = volAnisotropy},
        // Sub-pixel radius: must equal the scene without any block (the next one).
        {.name = "subsurface-volumetric-subpixel", .roughness = subRoughness, .metallic = subMetallic1, .baseColor = volBase,
         .sun = true, .sunIrradiance = 3.0f, .towardSun = volSun, .environment = 0.0f, .volumetricWeight = subWeights,
         .volumetricRadius = subRadii, .volumetricColor = subColors, .volumetricRadiusScale = subScales,
         .volumetricAnisotropy = subAnisotropy},
        {.name = "subsurface-volumetric-subpixel-off", .roughness = subRoughness, .metallic = subMetallic1, .baseColor = volBase,
         .sun = true, .sunIrradiance = 3.0f, .towardSun = volSun, .environment = 0.0f},
        // Boundary roughness 0.25 / 0.5 / 0.7 (the rt-walk albedo table over the roughness, ticket 18).
        {.name = "subsurface-volumetric-rough", .roughness = roughRoughness, .metallic = volMetallic2, .baseColor = volBase, .sun = true,
         .sunIrradiance = 3.0f, .towardSun = volSun, .environment = 0.0f, .volumetricWeight = roughWeights, .volumetricRadius = roughRadii,
         .volumetricColor = volColors, .volumetricRadiusScale = volScales, .volumetricAnisotropy = volAnisotropy},
        // Ambient (ticket 17, RT tier): no light at all, only the ambient dome; sub-pixel radius, weight 1 and a subsurface colour C different from the base
        // colour.  The observed albedo of a semi-infinite medium IS C, so the walk must give the base model's ambient diffuse of a surface whose base colour is C
        // (the `-off` scene: no block, base colour C).  An engine that ignores the walk shows the base colour 0.8 instead (negative control).
        {.name = "subsurface-volumetric-env", .roughness = subRoughness, .metallic = subMetallic1, .baseColor = volBase, .sun = false,
         .environment = 0.5f, .volumetricWeight = envWeights, .volumetricRadius = subRadii, .volumetricColor = envColors,
         .volumetricRadiusScale = subScales, .volumetricAnisotropy = subAnisotropy},
        {.name = "subsurface-volumetric-env-off", .roughness = subRoughness, .metallic = subMetallic1, .baseColor = envColors[0], .sun = false,
         .environment = 0.5f},
        // The same ambient furnace with the LEGACY hemisphere ambient (environment 0, no lighting stack: the resolve owns the ambient: the runner captures
        // without --debug-lighting).  Reachability of that path: engine.cpp creates the reflection composite only with reflections / AO / the denoiser on.
        {.name = "subsurface-volumetric-hemi", .roughness = subRoughness, .metallic = subMetallic1, .baseColor = volBase, .sun = false,
         .environment = 0.0f, .volumetricWeight = envWeights, .volumetricRadius = subRadii, .volumetricColor = envColors,
         .volumetricRadiusScale = subScales, .volumetricAnisotropy = subAnisotropy},
        {.name = "subsurface-volumetric-hemi-off", .roughness = subRoughness, .metallic = subMetallic1, .baseColor = envColors[0], .sun = false,
         .environment = 0.0f},
        // One point light from the side (the sun's direction, 6 m away, 3 W/m2 at the centre) instead of the sun: the analytic LOCAL light of the resolve
        // (--lighting legacy) and of DI (--lighting restir / clustered) with the walk (ticket 17, RT tier).  Weight 1 everywhere, radius {0.04, 0.08, 0.16, 0.04, 0.08}.
        {.name = "subsurface-volumetric-point", .roughness = volRoughness, .metallic = volMetallic2, .baseColor = volBase, .sun = false,
         .environment = 0.0f, .pointLights = {volPoint}, .volumetricWeight = volSweepWeights, .volumetricRadius = pointRadii,
         .volumetricColor = volColors, .volumetricRadiusScale = volScales, .volumetricAnisotropy = volAnisotropy},
        // Back-lit thick spheres: measured and reported, not gated.
        {.name = "subsurface-volumetric-backlit", .roughness = backRoughness, .metallic = volMetallic2, .baseColor = volBase,
         .sun = true, .sunIrradiance = 3.0f, .towardSun = backSun, .environment = 0.0f, .volumetricWeight = backWeights,
         .volumetricRadius = backRadii, .volumetricColor = volColors, .volumetricRadiusScale = volScales,
         .volumetricAnisotropy = volAnisotropy, .cameraDistance = 4.0f},
    };
    static const std::vector<MaterialScenarioSpec> all = [&] {
        std::vector<MaterialScenarioSpec> v = baseSpecs;
        addCombinations(v);
        addTextureScenarios(v);
        return v;
    }();
    return all;
}
}

MaterialValidation::MaterialValidation(std::string scenario, u32 toggleEvery)
    : scenario_(std::move(scenario)), toggleEvery_(toggleEvery) {
    if (!validScenario(scenario_)) throw std::invalid_argument("Unknown material validation scenario: " + scenario_);
    if (toggleEvery_ > 0 && !spec(scenario_).hasSpecularGrid())
        throw std::invalid_argument("material toggling needs a specular grid scenario");
    name_ = "Material validation: " + scenario_;
}
bool MaterialValidation::validScenario(std::string_view scenario) {
    return std::find(kScenarios.begin(), kScenarios.end(), scenario) != kScenarios.end();
}
std::span<const std::string_view> MaterialValidation::scenarios() { return kScenarios; }
const MaterialScenarioSpec& MaterialValidation::spec(std::string_view scenario) {
    for (const auto& s : specs())
        if (s.name == scenario) return s;
    throw std::invalid_argument("Unknown material validation scenario: " + std::string(scenario));
}
float MaterialValidation::environmentRadiance(std::string_view scenario) {
    // F15.3 (ticket 13): the transmission scenarios share the --material-scenario option; their environment is declared there.
    if (TransmissionValidation::validScenario(scenario)) return TransmissionValidation::environmentRadiance(scenario);
    // F16 ticket 04 (R11): a transparency-bench rig that declares an environment reports it like the transmission rigs.
    if (TransparencyValidation::validScenario(scenario)) return TransparencyValidation::environmentRadiance(scenario);
    if (DecalValidation::validScenario(scenario)) return DecalValidation::environmentRadiance(scenario); // F16 ticket 37: cost-decals declares 0.5
    if (ParticleValidation::validScenario(scenario)) return ParticleValidation::environmentRadiance(scenario); // F16 ticket 35a: particles-lit-gi declares 0.5
    if (ChessFixture::validScenario(scenario)) return ChessFixture::environmentRadiance(scenario);
    if (TerrainFixture::validScenario(scenario)) return TerrainFixture::environmentRadiance(scenario);
    return validScenario(scenario) ? spec(scenario).environment : 0.0f;
}
glm::vec3 MaterialValidation::sphereCenter(const MaterialScenarioSpec& s, u32 column, u32 row) {
    const float x0 = -0.5f * Spacing * float(s.roughness.size() - 1);
    return {x0 + Spacing * float(column), Spacing * float(row), 0.0f};
}

void MaterialValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    if (!spheres_.empty()) throw std::logic_error("Material fixture already set up");
    textures.createDefaultTextures(); // idempotent; materials reference none of them
    const auto& s = spec(scenario_);
    // The anisotropy grids use combed spheres (one mesh per tangent handedness: -1 the engine's UV sphere convention).
    auto upload = [&](float handedness) {
        // F15.3 (ticket 16): the thin point-light fixture uses single-sided quads (generatePlane lies in XZ with normal +Y; the
        // instance is rotated by +90 degrees about X so the normal faces the camera).
        if (!s.layerTiltDegrees.empty()) {
            // N coplanar layers in one mesh: quad corners in the z = 0 plane facing +Z, identical positions per layer, normals tilted about +X.
            std::vector<glm::vec3> positions, normals;
            std::vector<glm::vec4> tangents;
            std::vector<glm::vec2> uvs;
            std::vector<u32>       indices;
            for (size_t layer = 0; layer < s.layerTiltDegrees.size(); ++layer) {
                const float a = glm::radians(s.layerTiltDegrees[layer]);
                const glm::vec3 normal(0.0f, -std::sin(a), std::cos(a));
                const u32 base = static_cast<u32>(positions.size());
                const float r = SphereRadius;
                for (const glm::vec2 corner : {glm::vec2(-r, -r), glm::vec2(r, -r), glm::vec2(r, r), glm::vec2(-r, r)}) {
                    positions.emplace_back(corner.x, corner.y, 0.0f);
                    normals.push_back(normal);
                    tangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
                    uvs.emplace_back(corner.x / (2.0f * r) + 0.5f, 0.5f - corner.y / (2.0f * r));
                }
                for (const u32 i : {0u, 1u, 2u, 0u, 2u, 3u}) indices.push_back(base + i);
            }
            // The reflection probe is placed in the scene bounds, which need a positive extent on every axis (a flat stack has none:
            // "invalid probe capture"): one more quad 0.5 m behind, facing away (-Z, reversed winding: culled from the camera side).
            {
                const u32 base = static_cast<u32>(positions.size());
                const float r = SphereRadius;
                for (const glm::vec2 corner : {glm::vec2(-r, -r), glm::vec2(r, -r), glm::vec2(r, r), glm::vec2(-r, r)}) {
                    positions.emplace_back(corner.x, corner.y, -0.5f);
                    normals.emplace_back(0.0f, 0.0f, -1.0f);
                    tangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
                    uvs.emplace_back(corner.x / (2.0f * r) + 0.5f, 0.5f - corner.y / (2.0f * r));
                }
                for (const u32 i : {0u, 2u, 1u, 0u, 3u, 2u}) indices.push_back(base + i);
            }
            return scene.uploadMesh(positions, normals, tangents, uvs, indices);
        }
        const auto sphere = s.quadCarriers ? ProceduralMeshes::generatePlane(2.0f * SphereRadius, 2.0f * SphereRadius, 8, 8)
            : (s.hasAnisotropyGrid() || s.combedCarriers)
            ? ProceduralMeshes::generateCombedSphere(SphereRadius, SphereSlices, SphereStacks, glm::vec3(1.0f, 0.0f, 0.0f), handedness)
            : ProceduralMeshes::generateSphere(SphereRadius, SphereSlices, SphereStacks);
        return scene.uploadMesh(sphere.positions, sphere.normals, sphere.tangents, sphere.uvs, sphere.indices);
    };
    const u32 handle = upload(-1.0f);
    u32 handlePlus = handle;
    if (std::find(s.tangentHandedness.begin(), s.tangentHandedness.end(), 1.0f) != s.tangentHandedness.end()) handlePlus = upload(1.0f);
    const FixtureTextures fixtureTextures = makeFixtureTextures(textures, s.textureFixture);
    u32 materialIndex = 0;
    for (u32 row = 0; row < s.metallic.size(); ++row)
        for (u32 column = 0; column < s.roughness.size(); ++column) {
            const EntityID e = ecs.createEntity();
            spheres_.push_back(e);
            TransformComponent transform;
            transform.position = sphereCenter(s, column, row);
            if (s.quadCarriers) {
                transform.rotation = glm::angleAxis(0.5f * pi, glm::vec3(1.0f, 0.0f, 0.0f));
                if (s.carrierRollDegrees != 0.0f || s.carrierYawDegrees != 0.0f) // roll about the mesh normal (+Y), then yaw about the vertical
                    transform.rotation = glm::angleAxis(glm::radians(s.carrierYawDegrees), glm::vec3(0.0f, 1.0f, 0.0f)) * transform.rotation *
                                         glm::angleAxis(glm::radians(s.carrierRollDegrees), glm::vec3(0.0f, 1.0f, 0.0f));
            }
            if (!s.mirroredColumn.empty() && s.mirroredColumn[column]) transform.scale = glm::vec3(-1.0f, 1.0f, 1.0f);
            transform.updateMatrix();
            ecs.addComponent(e, std::move(transform));
            MeshInstanceComponent instance;
            instance.meshHandle = (!s.tangentHandedness.empty() && s.tangentHandedness[column] > 0.0f) ? handlePlus : handle;
            instance.materialIndex = materialIndex++;
            instance.setVisible(true);
            instance.setCastsShadows(true);
            instance.setStatic(true);
            ecs.addComponent(e, std::move(instance));
            MaterialComponent material;
            if (s.hasSpecularGrid()) {
                auto description = std::make_shared<MaterialDescription>();
                description->specular.emplace();
                description->specular->ior            = s.ior[column];
                description->specular->specularFactor = s.specularFactor[row];
                const glm::vec3 c = s.specularColor[row];
                description->specular->specularColor = {c.x, c.y, c.z};
                material.extension = std::move(description);
            }
            if (s.hasClearcoatGrid()) {
                const bool hasIor = !s.baseIor.empty() && s.baseIor[row] > 0.0f;
                if (s.clearcoatFactor[row] > 0.0f || hasIor) {
                    auto description = std::make_shared<MaterialDescription>();
                    description->clearcoat.emplace();
                    description->clearcoat->factor    = s.clearcoatFactor[row];
                    description->clearcoat->roughness = s.clearcoatRoughness[column];
                    if (hasIor) {
                        description->specular.emplace();
                        description->specular->ior = s.baseIor[row];
                    }
                    material.extension = std::move(description);
                }
            }
            if (s.hasSheenGrid() && s.sheenColor[row] != glm::vec3(0.0f)) {
                auto description = std::make_shared<MaterialDescription>();
                description->sheen.emplace();
                const glm::vec3 c = s.sheenColor[row];
                description->sheen->color     = {c.x, c.y, c.z};
                description->sheen->roughness = s.sheenRoughness[column];
                material.extension = std::move(description);
            }
            if (s.hasAnisotropyGrid() && s.anisotropyStrength[row] > 0.0f) {
                auto description = std::make_shared<MaterialDescription>();
                description->anisotropy.emplace();
                description->anisotropy->strength = s.anisotropyStrength[row];
                description->anisotropy->rotation = s.anisotropyRotation[column];
                material.extension = std::move(description);
            }
            if (s.hasSubsurfaceGrid() && s.subsurfaceWeight[row] > 0.0f) {
                auto description = std::make_shared<MaterialDescription>();
                description->subsurface.emplace();
                description->subsurface->mode   = SubsurfaceMode::Thin;
                description->subsurface->weight = s.subsurfaceWeight[row];
                const glm::vec3 c = s.subsurfaceColor[column];
                description->subsurface->color = {c.x, c.y, c.z};
                material.extension = std::move(description);
            }
            if (s.hasVolumetricGrid() && s.volumetricWeight[column] > 0.0f) {
                auto description = std::make_shared<MaterialDescription>();
                description->subsurface.emplace();
                auto& block = *description->subsurface;
                block.mode   = SubsurfaceMode::Volumetric;
                block.weight = s.volumetricWeight[column];
                const glm::vec3 c = s.volumetricColor[row], scale = s.volumetricRadiusScale[row];
                block.color       = {c.x, c.y, c.z};
                block.radius      = s.volumetricRadius[column];
                block.radiusScale = {scale.x, scale.y, scale.z};
                block.anisotropy  = s.volumetricAnisotropy[row];
                description->volume.emplace(); // a solid: thickness = the sphere diameter, neutral attenuation
                description->volume->thickness = 2.0f * SphereRadius;
                material.extension = std::move(description);
            }
            if (s.hasComboGrid()) {
                // F15.3 (ticket 19): one sphere, any subset of the lobes (the cell of this row and column).
                const auto& cell = s.combo[row * s.roughness.size() + column];
                auto description = std::make_shared<MaterialDescription>();
                const glm::vec3 sc = cell.specularColor, sh = cell.sheenColor, tc = cell.thinColor;
                if (cell.hasSpecular) {
                    description->specular.emplace();
                    description->specular->ior            = cell.ior;
                    description->specular->specularFactor = cell.specularFactor;
                    description->specular->specularColor  = {sc.x, sc.y, sc.z};
                }
                if (cell.coatFactor > 0.0f) {
                    description->clearcoat.emplace();
                    description->clearcoat->factor    = cell.coatFactor;
                    description->clearcoat->roughness = cell.coatRoughness;
                }
                if (sh != glm::vec3(0.0f)) {
                    description->sheen.emplace();
                    description->sheen->color     = {sh.x, sh.y, sh.z};
                    description->sheen->roughness = cell.sheenRoughness;
                }
                if (cell.anisoStrength > 0.0f) {
                    description->anisotropy.emplace();
                    description->anisotropy->strength = cell.anisoStrength;
                    description->anisotropy->rotation = cell.anisoRotation;
                }
                if (cell.iridFactor > 0.0f) {
                    description->iridescence.emplace();
                    description->iridescence->factor       = cell.iridFactor;
                    description->iridescence->ior          = cell.iridIor;
                    description->iridescence->thicknessMax = cell.iridThickness;
                }
                if (cell.thinWeight > 0.0f) {
                    description->subsurface.emplace();
                    description->subsurface->mode   = SubsurfaceMode::Thin;
                    description->subsurface->weight = cell.thinWeight;
                    description->subsurface->color  = {tc.x, tc.y, tc.z};
                }
                if (featureMask(*description) != 0) material.extension = std::move(description);
            }
            if (s.hasTextureFixture()) {
                // F15.3 (texture closure): one textured lobe per sphere; see addTextureScenarios for the slots of each lobe.
                using TF = MaterialScenarioSpec::TextureFixture;
                const auto& cell = s.textureCells[row * s.roughness.size() + column];
                const u32 t0 = fixtureTextures.first, t1 = fixtureTextures.second;
                auto description = std::make_shared<MaterialDescription>();
                switch (s.textureFixture) {
                case TF::Coat: {
                    auto& block = description->clearcoat.emplace();
                    block.factor = 1.0f; block.roughness = cell.a; block.normalScale = cell.b;
                    if (cell.use & 1u) block.normalTexture.index = t0;
                    if (cell.use & 2u) { block.factorTexture.index = t1; block.roughnessTexture.index = t1; }
                    break;
                }
                case TF::Anisotropy: {
                    auto& block = description->anisotropy.emplace();
                    block.strength = cell.a; block.rotation = cell.b;
                    if (cell.use & 1u) block.texture.index = t0;
                    break;
                }
                case TF::Iridescence: {
                    auto& block = description->iridescence.emplace();
                    block.factor = cell.a; block.ior = cell.b; block.thicknessMin = cell.c; block.thicknessMax = cell.d;
                    if (cell.use & 1u) block.thicknessTexture.index = t0;
                    if (cell.use & 2u) block.factorTexture.index = t0;
                    break;
                }
                case TF::Sheen: {
                    auto& block = description->sheen.emplace();
                    block.color = {cell.color.x, cell.color.y, cell.color.z}; block.roughness = cell.a;
                    if (cell.use & 1u) block.colorTexture.index = t0;
                    if (cell.use & 2u) block.roughnessTexture.index = t0;
                    break;
                }
                case TF::Thin: {
                    auto& block = description->subsurface.emplace();
                    block.mode = SubsurfaceMode::Thin; block.weight = cell.a;
                    block.color = {cell.color.x, cell.color.y, cell.color.z};
                    if (cell.use & 1u) block.weightTexture.index = t0;
                    if (cell.use & 2u) block.colorTexture.index = t0;
                    break;
                }
                case TF::None: break;
                }
                if (featureMask(*description) != 0) material.extension = std::move(description);
            }
            if (s.hasIridescenceGrid()) {
                auto description = std::make_shared<MaterialDescription>();
                description->iridescence.emplace();
                description->iridescence->factor       = s.iridescenceFactor[row];
                description->iridescence->ior          = s.iridescenceIor[row];
                description->iridescence->thicknessMax = s.iridescenceThickness[column]; // thicknessMin keeps its default (100 nm)
                material.extension = std::move(description);
            }
            material.baseColorFactor = glm::vec4(s.baseColor, 1.0f);
            material.metallicFactor = s.metallic[row];
            material.roughnessFactor = s.roughness[column];
            // INVALID texture indices intentionally use the exact shader
            // fallbacks: the default normal/MR textures would perturb factors.
            ecs.addComponent(e, std::move(material));
        }
    if (s.giBackWall) {
        // The wall faces the camera (generatePlane normal +Y rotated +90 degrees about X); the anchor is an unlit-black speck out of view.
        auto addPlane = [&](float side, glm::vec3 position, glm::vec3 albedo) {
            const auto plane = ProceduralMeshes::generatePlane(side, side, 8, 8);
            const u32 mesh = scene.uploadMesh(plane.positions, plane.normals, plane.tangents, plane.uvs, plane.indices);
            const EntityID e = ecs.createEntity();
            extras_.push_back(e);
            TransformComponent transform;
            transform.position = position;
            transform.rotation = glm::angleAxis(0.5f * pi, glm::vec3(1.0f, 0.0f, 0.0f));
            transform.updateMatrix();
            ecs.addComponent(e, std::move(transform));
            MeshInstanceComponent instance;
            instance.meshHandle = mesh;
            instance.materialIndex = materialIndex++;
            instance.setVisible(true);
            instance.setCastsShadows(true);
            instance.setStatic(true);
            ecs.addComponent(e, std::move(instance));
            MaterialComponent material;
            material.baseColorFactor = glm::vec4(albedo, 1.0f);
            material.metallicFactor  = 0.0f;
            material.roughnessFactor = 1.0f;
            ecs.addComponent(e, std::move(material));
        };
        addPlane(8.0f, glm::vec3(0.0f, 0.0f, -0.6f), glm::vec3(s.giWallAlbedo));
        addPlane(0.02f, glm::vec3(-6.5f, -4.0f, 1.2f), glm::vec3(0.0f));
    }
    if (s.sun) {
        sun_ = ecs.createEntity();
        TransformComponent transform;
        transform.rotation = orientLight(s.towardSun);
        transform.updateMatrix();
        ecs.addComponent(sun_, std::move(transform));
        LightComponent light;
        light.type = LightType::Directional;
        light.color = glm::vec3(1.0f);
        light.intensity = s.sunIrradiance;
        ecs.addComponent(sun_, std::move(light));
    }
    for (const MaterialPointLight& point : s.pointLights) {
        const EntityID e = ecs.createEntity();
        pointLights_.push_back(e);
        TransformComponent transform;
        transform.position = point.position;
        transform.updateMatrix();
        ecs.addComponent(e, std::move(transform));
        LightComponent light;
        light.type = LightType::Point;
        light.color = glm::vec3(1.0f);
        light.intensity = point.intensity;
        light.range = point.range;
        ecs.addComponent(e, std::move(light));
    }
}

void MaterialValidation::update(float, ECS& ecs) {
    if (toggleEvery_ == 0 || spheres_.empty()) return;
    if (++updates_ % toggleEvery_ != 0) return;
    toggleEvent_ = true; // the engine records this frame as a switch event (F16 ticket 04)
    const u32 event = updates_ / toggleEvery_; // 1, 2, 3 ...
    auto edited = [&](u32 index, auto&& change) {
        auto& m = ecs.getComponent<MaterialComponent>(spheres_[index]); // mutable access marks the change
        auto d = std::make_shared<MaterialDescription>(*m.extension);
        change(*d->specular);
        m.extension = std::move(d);
    };
    // Odd events: the feature sphere becomes active (ior 1.33), even events neutral again.
    const bool strong = spec(scenario_).strongEdit, odd = event % 2 == 1;
    edited(toggleFeatureSphere(), [&](SpecularBlock& b) { b.ior = strong ? (odd ? 2.4f : 1.5f) : (odd ? 1.33f : 1.5f); });
    // The parameter sphere alternates its weight 0.5 / 0.6 (a record rewrite without a bit change).
    edited(toggleParameterSphere(), [&](SpecularBlock& b) {
        if (strong) b.specularColor = odd ? std::array<float, 3>{25.0f, 25.0f, 25.0f} : std::array<float, 3>{1.0f, 1.0f, 1.0f};
        else b.specularFactor = odd ? 0.6f : 0.5f;
    });
}

void MaterialValidation::teardown(ECS& ecs, GpuScene&) {
    for (EntityID e : spheres_) ecs.destroyEntity(e);
    if (sun_ != INVALID_ENTITY) ecs.destroyEntity(sun_);
    for (EntityID e : pointLights_) ecs.destroyEntity(e);
    for (EntityID e : extras_) ecs.destroyEntity(e);
    pointLights_.clear();
    extras_.clear();
    spheres_.clear();
    sun_ = INVALID_ENTITY;
}

CameraSetup MaterialValidation::getDefaultCamera() const {
    // 16:9 frame, 60 degree vertical field of view (engine default): the
    // distance keeps the whole grid plus a margin in view.
    const auto& s = spec(scenario_);
    const float centreY = 0.5f * Spacing * float(s.metallic.size() - 1);
    const float distance = s.cameraDistance > 0.0f ? s.cameraDistance : (s.roughness.size() > 2 ? 5.5f : 4.0f);
    return {{0.0f, centreY, distance}, {0.0f, centreY, 0.0f}, distance, false};
}
} // namespace phosphor

namespace phosphor {
bool MaterialValidation::scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut) const {
    cut = false; // a continuous strafe: never a camera cut
    if (!motion_ || !std::isfinite(t) || t < 0.0) return false;
    const CameraSetup base = getDefaultCamera();
    target = base.target;
    // the camera slides +-1.5 m sideways while looking at the same target: every pixel moves (parallax and sweep), measured: about 1 pixel per frame at 1280x720 with the fixed timestep
    const glm::vec3 right = glm::normalize(glm::cross(base.target - base.position, glm::vec3(0.0f, 1.0f, 0.0f)));
    position = base.position + right * (1.5f * static_cast<float>(std::sin(20.0 * t)));
    return true;
}
} // namespace phosphor
