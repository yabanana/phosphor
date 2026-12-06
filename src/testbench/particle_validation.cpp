#include "testbench/particle_validation.h"

#include "renderer/emitter_table.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "scene/texture_manager.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace phosphor {

namespace {

// The names are mirrored by tools/f16_keys/31a.py (tests/test_transparency_validation.cpp compares both).
constexpr std::array<std::string_view, 3> kAll{"particles-pool", "particles-pool-late", "particles-budget"};
constexpr std::array<std::string_view, 4> kCollision{"particles-bounce", "particles-bounce-lit", "particles-bounce-offscreen", "particles-bounce-late"}; // ticket 34 (not in scenarios(): script keys only)
constexpr std::array<std::string_view, 2> kImage{"particles-image-sparse", "particles-image-dense"}; // ticket 33a (not in scenarios(): script keys only)
constexpr std::array<std::string_view, 2> kLit{"particles-lit-sun", "particles-lit-gi"}; // F16 ticket 35a (not in scenarios(): script keys only)
constexpr std::array<std::string_view, 2> kMedia{"particles-fog", "particles-soft"}; // F16 ticket 35b (not in scenarios(): script keys only)

constexpr u32 kPoolCapacity = 4096, kBudgetCapacity = 65536, kBigCapacity = 1048576;
constexpr u32 kClipCapacity = 30; // F16 ticket 35b: particles-lit-sun/clip=1 (24 lit + 6 additive births fill it at step 120)
// F16 closure attempt 7 (PAR-5 re-fixture): the sun sheet's rate (12 births at step 120, gate (b)'s region of interest keeps 0.938 of the
// covered pixels instead of 0.7229), the clip's unchanged lit rate, and the furnace sheet's depth half extent (one depth slice per particle).
constexpr float kLitSunRate = 6.0f, kClipLitRate = 12.0f, kLitGiDepthExtent = 0.3f;
constexpr float kBudgetRate = 32768.0f, kBigRate = 524288.0f;
constexpr float kSurfaceColour = 0.25f; // floor and backdrop (a brief choice of ticket 31a: the ticket gives the backdrop only)

struct Parsed {
    bool ok = false;
    std::string_view base;
    bool bg = false, big = false;
    bool collide = false, mirror = false, onscreen = false;
    bool pause = false;
    bool orbit = false;
    bool imageLate = false; // F16 ticket 33b: /late=1 on the image rigs
    bool litLate = false;   // F16 ticket 35a: /late=1 on particles-lit-sun
    bool budgetLit = false; // F16 ticket 35a: particles-budget/lit=1
    bool softLate = false;  // F16 ticket 35b: /late=1 on particles-soft
    bool litClip = false;   // F16 ticket 35b: particles-lit-sun/clip=1
};

// `name[/key=value...]`: `bg=1` and `n=1048576` on particles-budget only, each at most once, not both; `pause=1` on particles-pool only,
// at most once (ticket 31b).
// `orbit=1` on particles-pool only, at most once, combinable with `pause=1` (ticket 32).
// The two image rigs of ticket 33a take one field, `late=1` (ticket 33b: the emitters created at frame 60), at most once.
Parsed parse(std::string_view scenario) {
    Parsed out;
    const size_t slash = scenario.find('/');
    const std::string_view base = scenario.substr(0, slash);
    const auto it = std::find(kAll.begin(), kAll.end(), base);
    const auto jt = std::find(kCollision.begin(), kCollision.end(), base); // ticket 34
    const auto kt = std::find(kImage.begin(), kImage.end(), base); // ticket 33a
    const auto lt = std::find(kLit.begin(), kLit.end(), base); // F16 ticket 35a
    const auto mt = std::find(kMedia.begin(), kMedia.end(), base); // F16 ticket 35b
    if (it == kAll.end() && jt == kCollision.end() && kt == kImage.end() && lt == kLit.end() && mt == kMedia.end()) return out;
    out.base = it != kAll.end() ? *it : jt != kCollision.end() ? *jt : kt != kImage.end() ? *kt : lt != kLit.end() ? *lt : *mt; // the stable view
    bool seenBg = false, seenN = false, seenPause = false;
    bool seenOrbit = false;
    bool seenLate = false; // F16 ticket 33b
    bool seenLitLate = false, seenBudgetLit = false; // F16 ticket 35a
    bool seenSoftLate = false, seenClip = false;     // F16 ticket 35b
    std::string_view rest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
    bool seenCollide = false, seenMirror = false, seenOnscreen = false;
    while (slash != std::string_view::npos) {
        const size_t next = rest.find('/');
        const std::string_view field = rest.substr(0, next);
        const size_t eq = field.find('=');
        if (eq == std::string_view::npos || eq == 0) return out;
        const std::string_view key = field.substr(0, eq), value = field.substr(eq + 1);
        if (key == "pause" && out.base == "particles-pool") {
            if (seenPause || value != "1") return out;
            seenPause = out.pause = true;
        } else if (key == "orbit" && out.base == "particles-pool") {
            if (seenOrbit || value != "1") return out;
            seenOrbit = out.orbit = true;
        } else if (out.base == "particles-budget" && key == "bg") {
            if (seenBg || value != "1") return out;
            seenBg = out.bg = true;
        } else if (out.base == "particles-budget" && key == "n") {
            if (seenN || value != "1048576") return out;
            seenN = out.big = true;
        } else if (out.base == "particles-budget" && key == "collide") {
            if (seenCollide || value != "1") return out;
            seenCollide = out.collide = true;
        } else if (key == "mirror" && out.base == "particles-bounce") {
            if (seenMirror || value != "1") return out;
            seenMirror = out.mirror = true;
        } else if (key == "onscreen" && out.base == "particles-bounce-offscreen") {
            if (seenOnscreen || value != "1") return out;
            seenOnscreen = out.onscreen = true;
        } else if (key == "late" && kt != kImage.end()) { // F16 ticket 33b: particles-image-late
            if (seenLate || value != "1") return out;
            seenLate = out.imageLate = true;
        } else if (key == "late" && out.base == "particles-lit-sun") { // F16 ticket 35a: particles-lit-sun-late
            if (seenLitLate || value != "1") return out;
            seenLitLate = out.litLate = true;
        } else if (key == "lit" && out.base == "particles-budget") { // F16 ticket 35a: the lit cost arm
            if (seenBudgetLit || value != "1") return out;
            seenBudgetLit = out.budgetLit = true;
        } else if (key == "late" && out.base == "particles-soft") { // F16 ticket 35b: particles-soft-late
            if (seenSoftLate || value != "1") return out;
            seenSoftLate = out.softLate = true;
        } else if (key == "clip" && out.base == "particles-lit-sun") { // F16 ticket 35b: the particle clip
            if (seenClip || value != "1") return out;
            seenClip = out.litClip = true;
        } else {
            return out;
        }
        if (next == std::string_view::npos) break;
        rest = rest.substr(next + 1);
    }
    if (seenBg && seenN) return out;
    if (seenBg && seenCollide) return out; // ticket 34
    if (seenBg && seenBudgetLit) return out; // F16 ticket 35a: no emitter to light
    if (seenClip && seenLitLate) return out; // F16 ticket 35b: the clip builds its pool from frame 0
    out.ok = true;
    return out;
}

glm::quat minusNinetyAboutX() { return glm::angleAxis(glm::radians(-90.0f), glm::vec3{1.0f, 0.0f, 0.0f}); }

// Ticket 30's `pool` fixture (E0 / E1 / E2); every field neither ticket gives keeps ParticleEmitterComponent's default.
std::vector<ParticleRigEmitter> poolEmitters() {
    std::vector<ParticleRigEmitter> e(3);
    e[0].position = {-2.0f, 1.0f, 0.0f};
    e[1].position = {0.0f, 1.0f, 0.0f};
    e[2].position = {2.0f, 1.0f, 0.0f};
    for (ParticleRigEmitter& r : e) r.rotation = minusNinetyAboutX();
    ParticleEmitterComponent& a = e[0].component;
    a.shape = EMITTER_SHAPE_BOX;
    a.shapeExtent = {0.5f, 0.5f, 0.1f};
    a.rate = 600.0f;
    a.lifetimeMin = 1.0f;
    a.lifetimeMax = 2.0f;
    a.velocity = {0.0f, 0.0f, 3.0f};
    a.spreadAngle = 0.35f;
    a.speedJitter = 0.2f;
    a.sizeStart = 0.05f;
    a.sizeJitter = 0.5f;
    a.seed = 11;
    ParticleEmitterComponent& b = e[1].component;
    b.shape = EMITTER_SHAPE_SPHERE;
    b.shapeExtent = {0.3f, 0.3f, 0.3f};
    b.rate = 1200.0f;
    b.lifetimeMin = 0.5f;
    b.lifetimeMax = 3.0f;
    b.velocity = {1.0f, 0.0f, 2.0f};
    b.spreadAngle = 0.6f;
    b.drag = 0.5f;
    b.seed = 12;
    ParticleEmitterComponent& c = e[2].component;
    c.shape = EMITTER_SHAPE_DISC;
    c.shapeExtent = {0.5f, 0.5f, 0.5f};
    c.rate = 900.0f;
    c.lifetimeMin = 1.0f;
    c.lifetimeMax = 3.0f;
    c.velocity = {0.0f, 0.0f, 0.5f};
    c.spreadAngle = 1.2f;
    c.gravityScale = 0.2f;
    c.seed = 13;
    return e;
}

ParticleRigEmitter budgetEmitter(float rate) {
    ParticleRigEmitter r;
    r.position = {0.0f, 1.5f, -4.0f};
    ParticleEmitterComponent& c = r.component;
    c.shape = EMITTER_SHAPE_BOX;
    c.shapeExtent = {4.0f, 2.0f, 2.0f};
    c.velocity = {0.0f, 0.0f, 0.2f};
    c.spreadAngle = 1.0f;
    c.rate = rate;
    c.lifetimeMin = 2.0f;
    c.lifetimeMax = 2.0f;
    c.gravityScale = 0.0f;
    c.sizeStart = 0.0215f;
    c.sizeEnd = c.sizeStart;
    c.colorStart = {1.0f, 1.0f, 1.0f, 0.3f};
    c.colorEnd = c.colorStart;
    c.flags = 0; // not additive, not lit
    c.seed = 61;
    return r;
}

// Ticket 34: the emitter of the bounce rigs at (x, 4, 0): a falling POINT source with depth collision (restitution 0.5, thickness 0.25 m).
ParticleRigEmitter bounceEmitter(float x) {
    ParticleRigEmitter r;
    r.position = {x, 4.0f, 0.0f};
    ParticleEmitterComponent& c = r.component;
    c.shape = EMITTER_SHAPE_POINT;
    c.rate = 60.0f;
    c.lifetimeMin = 4.0f;
    c.lifetimeMax = 4.0f;
    c.velocity = {0.5f, 0.0f, 0.0f};
    c.spreadAngle = 0.0f;
    c.speedJitter = 0.0f;
    c.sizeJitter = 0.0f;
    c.gravityScale = 1.0f;
    c.drag = 0.0f;
    c.sizeStart = 0.025f;
    c.sizeEnd = 0.025f;
    c.restitution = 0.5f;
    c.collisionThickness = 0.25f;
    c.seed = 41;
    c.flags = EMITTER_FLAG_COLLIDE_DEPTH;
    return r;
}
// Ticket 33a: the static emitters of the image rigs (BOX centre (0, 1.5, 0), rate 2 /s, lifetime 60 s, no motion,
// colour and size constant over life); sparse: three emitters of radius 0.5 m (the third additive), dense: four of
// radius 1.6 m.
std::vector<ParticleRigEmitter> imageEmitters(bool dense) {
    constexpr std::array<std::array<float, 4>, 3> kSparse{
        {{4.0f, 0.5f, 0.5f, 0.6f}, {0.5f, 3.0f, 0.5f, 0.4f}, {0.4f, 0.6f, 5.0f, 0.8f}}};
    constexpr std::array<std::array<float, 4>, 4> kDense{
        {{3.0f, 1.0f, 0.5f, 0.35f}, {0.5f, 2.0f, 1.0f, 0.35f}, {1.0f, 0.5f, 4.0f, 0.35f}, {2.0f, 2.0f, 2.0f, 0.35f}}};
    const size_t count = dense ? kDense.size() : kSparse.size();
    std::vector<ParticleRigEmitter> e(count);
    for (size_t i = 0; i < count; ++i) {
        ParticleRigEmitter& r = e[i];
        r.position = {0.0f, 1.5f, 0.0f};
        ParticleEmitterComponent& c = r.component;
        c.shape = EMITTER_SHAPE_BOX;
        c.shapeExtent = dense ? glm::vec3(2.0f, 1.0f, 1.0f) : glm::vec3(2.5f, 1.2f, 1.0f);
        c.velocity = {0.0f, 0.0f, 0.0f};
        c.spreadAngle = 0.0f;
        c.rate = 2.0f;
        c.lifetimeMin = 60.0f;
        c.lifetimeMax = 60.0f;
        c.gravityScale = 0.0f;
        c.drag = 0.0f;
        c.sizeStart = dense ? 1.6f : 0.5f;
        c.sizeEnd = c.sizeStart;
        c.speedJitter = 0.0f;
        c.sizeJitter = 0.0f;
        const std::array<float, 4>& k = dense ? kDense[i] : kSparse[i];
        c.colorStart = {k[0], k[1], k[2], k[3]};
        c.colorEnd = c.colorStart;
        c.seed = static_cast<u32>((dense ? 31u : 21u) + i);
        c.flags = !dense && i == 2 ? EMITTER_FLAG_ADDITIVE : 0u;
    }
    return e;
}

// F16 ticket 35a: the static lit emitter of the PAR-5 rigs (33a's static rule: lifetime 60 s, no motion, colour and size constant over
// life): BOX centre `centre`, half extent `extent`, `rate` /s, radius `radius`, colour 0.9, opacity 0.8, EMITTER_FLAG_LIT, `seed`.
ParticleRigEmitter litEmitter(glm::vec3 centre, glm::vec3 extent, float rate, float radius, u32 seed) {
    ParticleRigEmitter r;
    r.position = centre;
    ParticleEmitterComponent& c = r.component;
    c.shape = EMITTER_SHAPE_BOX;
    c.shapeExtent = extent;
    c.velocity = {0.0f, 0.0f, 0.0f};
    c.spreadAngle = 0.0f;
    c.rate = rate;
    c.lifetimeMin = 60.0f;
    c.lifetimeMax = 60.0f;
    c.gravityScale = 0.0f;
    c.drag = 0.0f;
    c.sizeStart = radius;
    c.sizeEnd = radius;
    c.speedJitter = 0.0f;
    c.sizeJitter = 0.0f;
    c.colorStart = {0.9f, 0.9f, 0.9f, 0.8f};
    c.colorEnd = c.colorStart;
    c.seed = seed;
    c.flags = EMITTER_FLAG_LIT;
    return r;
}

// F16 ticket 35b: particles-soft's emitters -- 33a's sparse emitters (colours, opacities, radius 0.5 m, rate, seeds, the third additive) with
// the box centre (0, 0.3, 0), half extent (2.5, 0.3, 1) and softDistance 0.5 m.
std::vector<ParticleRigEmitter> softEmitters() {
    std::vector<ParticleRigEmitter> e = imageEmitters(false);
    for (ParticleRigEmitter& r : e) {
        r.position = {0.0f, 0.3f, 0.0f};
        r.component.shapeExtent = {2.5f, 0.3f, 1.0f};
        r.component.softDistance = 0.5f;
    }
    return e;
}

// F16 ticket 35b: the unlit additive emitter of particles-lit-sun/clip=1 (litEmitter's static rule): BOX centre (1.2, 1.6, 0.5), half extent
// (0.4, 0.2, 0), rate 3 /s, radius 0.25 m, colour (0.6, 0.8, 1), opacity 0.5, seed 53, EMITTER_FLAG_ADDITIVE.
ParticleRigEmitter clipAdditiveEmitter() {
    ParticleRigEmitter r = litEmitter({1.2f, 1.6f, 0.5f}, {0.4f, 0.2f, 0.0f}, 3.0f, 0.25f, 53u);
    r.component.colorStart = {0.6f, 0.8f, 1.0f, 0.5f};
    r.component.colorEnd = r.component.colorStart;
    r.component.flags = EMITTER_FLAG_ADDITIVE;
    return r;
}

// One library material: unlit and opaque, lowered onto the emission path (lowerUnlit, as the glTF loader does for
// KHR_materials_unlit); a local copy of the helper of transparency_validation.cpp.
u32 addUnlitMaterial(GpuScene& scene, const std::string& name, float colour) {
    MaterialDescription d;
    d.base.baseColor = {colour, colour, colour, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.doubleSided = true;
    d.base.unlit = true;
    lowerUnlit(d);
    GPUMaterial g{};
    for (size_t i = 0; i < 4; ++i) g.baseColor[i] = d.base.baseColor[i];
    g.metallic = d.base.metallic;
    g.roughness = d.base.roughness;
    g.normalScale = d.base.normalScale;
    g.occlusionStrength = d.base.occlusionStrength;
    g.baseColorTex = g.normalTex = g.metallicRoughnessTex = g.occlusionTex = g.emissiveTex = INVALID_TEXTURE_INDEX; // the exact shader fallbacks
    for (size_t i = 0; i < 3; ++i) g.emissive[i] = std::max(0.0f, d.base.emissive[i]);
    g.alphaCutoff = d.base.alphaCutoff;
    g.flags = MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_UNLIT;
    g.extensionIndex = MATERIAL_EXTENSION_INVALID;
    return scene.addMaterial(g, std::move(d), name, MaterialSupportReport{});
}

// Ticket 34: one lit, single-sided opaque library material (base colour 0.5), a local copy of decal_validation.cpp's addLitMaterial: the
// scene is given a placeholder record first and the description route fills it.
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

// F16 ticket 35a: one lit, single-sided opaque library material of base colour `colour` (metallic 0, roughness 1, no emission): addLitMaterial
// with the colour as a parameter (the description route fills the placeholder record).
u32 addLitMaterialColour(GpuScene& scene, const std::string& name, float colour) {
    MaterialDescription d;
    d.base.baseColor = {colour, colour, colour, 1.0f};
    d.base.metallic = 0.0f;
    d.base.roughness = 1.0f;
    d.base.doubleSided = false;
    d.base.unlit = false;
    d.base.alphaMode = MaterialAlphaMode::Opaque;
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 index = scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{});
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

EntityID addEmitterEntity(ECS& ecs, const ParticleRigEmitter& r) {
    const EntityID e = ecs.createEntity();
    TransformComponent t;
    t.position = r.position;
    t.rotation = r.rotation;
    t.updateMatrix();
    ecs.addComponent(e, TransformComponent(t));
    ecs.addComponent(e, ParticleEmitterComponent(r.component));
    return e;
}

} // namespace

// ---- spec ------------------------------------------------------------------------------------------------------------

bool ParticleValidation::validScenario(std::string_view scenario) { return parse(scenario).ok; }
std::span<const std::string_view> ParticleValidation::scenarios() { return kAll; }
std::span<const std::string_view> ParticleValidation::collisionScenarios() { return kCollision; }
std::span<const std::string_view> ParticleValidation::imageScenarios() { return kImage; }
std::span<const std::string_view> ParticleValidation::litScenarios() { return kLit; } // F16 ticket 35a
float ParticleValidation::environmentRadiance(std::string_view scenario) { // F16 ticket 35a
    return validScenario(scenario) ? spec(scenario).environment : 0.0f;
}
std::span<const std::string_view> ParticleValidation::mediaScenarios() { return kMedia; } // F16 ticket 35b
glm::vec3 ParticleValidation::clipLightDirection(u64 n) { // F16 ticket 35b
    const double phase = 2.0 * std::numbers::pi * (static_cast<double>(n) - static_cast<double>(ClipFirstStep)) / static_cast<double>(ClipPeriod);
    return glm::vec3(glm::normalize(glm::dvec3(0.2 + 0.6 * std::sin(phase), -1.0, 0.1)));
}

ParticleRigSpec ParticleValidation::spec(std::string_view scenario) {
    const Parsed p = parse(scenario);
    if (!p.ok) throw std::invalid_argument("Unknown particle validation scenario: " + std::string(scenario));
    ParticleRigSpec s;
    s.name = std::string(scenario);
    s.base = p.base;
    s.bg = p.bg;
    s.bigPool = p.big;
    s.pause = p.pause;
    s.orbit = p.orbit;
    if (p.base == "particles-budget") {
        s.capacity = p.big ? kBigCapacity : kBudgetCapacity;
        if (!p.bg) s.emitters.push_back(budgetEmitter(p.big ? kBigRate : kBudgetRate));
        if (p.collide) {
            // Ticket 34: the cost arm of the band rotation, the emitter collides (the bounce emitter's thickness and restitution).
            s.collide = true;
            ParticleEmitterComponent& c = s.emitters[0].component;
            c.flags |= EMITTER_FLAG_COLLIDE_DEPTH;
            c.collisionThickness = 0.25f;
            c.restitution = 0.5f;
        }
        if (p.budgetLit) s.emitters[0].component.flags |= EMITTER_FLAG_LIT; // F16 ticket 35a: the lit cost arm (no light: E_sun = 0)
        s.cameraPosition = {0.0f, 1.5f, 6.0f};
        s.cameraTarget = {0.0f, 1.5f, 0.0f};
        s.backdrop = true;
    } else if (std::find(kCollision.begin(), kCollision.end(), p.base) != kCollision.end()) {
        // Ticket 34: a floor, one emitter at (x, 4, 0), the camera (0, 6, 8) -> (0, 0.5, 0).
        s.capacity = kPoolCapacity;
        const float x = p.base == "particles-bounce-offscreen" && !p.onscreen ? 30.0f : 0.0f;
        s.emitters.push_back(bounceEmitter(x));
        s.cameraPosition = {0.0f, 6.0f, 8.0f};
        s.cameraTarget = {0.0f, 0.5f, 0.0f};
        s.bounceFloor = p.base == "particles-bounce-offscreen" ? 100.0f : 20.0f;
        s.bounceMirror = p.mirror;
        s.bounceLit = p.base == "particles-bounce-lit";
        if (p.base == "particles-bounce-late") s.createFrame = BounceLateFrame;
    } else if (std::find(kImage.begin(), kImage.end(), p.base) != kImage.end()) {
        // Ticket 33a: static particles in front of the backdrop of particles-budget, under its camera.
        s.capacity = kPoolCapacity;
        s.emitters = imageEmitters(p.base == "particles-image-dense");
        if (p.imageLate) s.createFrame = ImageLateFrame; // F16 ticket 33b: the emitters are created at frame 60 (ticket 34's mechanism)
        s.cameraPosition = {0.0f, 1.5f, 6.0f};
        s.cameraTarget = {0.0f, 1.5f, 0.0f};
        s.backdrop = true;
    } else if (std::find(kLit.begin(), kLit.end(), p.base) != kLit.end()) {
        // F16 ticket 35a "Fixtures", re-fixtured in the F16 closure (attempt 7, PAR-5 void ROI; particle_validation.h): particles-lit-sun
        // (12 particles at step 120: the first 12 births of seed 51) and the open DDGI furnace particles-lit-gi (12 at step 256, depth
        // extent 0.3 m).  The clip keeps the ticket's 12 /s sheet (35b's capacity 30 = 24 lit + 6 additive births at step 120).
        s.capacity = kPoolCapacity;
        s.litSun = p.base == "particles-lit-sun";
        s.litGi = !s.litSun;
        if (s.litSun) {
            s.emitters.push_back(litEmitter({0.0f, 1.0f, 0.0f}, {2.0f, 0.0f, 1.0f}, p.litClip ? kClipLitRate : kLitSunRate, 0.4f, 51u));
            if (p.litLate) s.createFrame = LitLateFrame;
            if (p.litClip) { // F16 ticket 35b: the particle clip (decision 04 item 5)
                s.capacity = kClipCapacity;
                s.clipLight = true;
                s.emitters.push_back(clipAdditiveEmitter());
            }
            s.cameraPosition = {0.0f, 3.5f, 5.0f};
            s.cameraTarget = {0.0f, 1.0f, 0.0f};
        } else {
            s.emitters.push_back(litEmitter({0.0f, 1.8f, 0.0f}, {0.9f, 0.45f, kLitGiDepthExtent}, 3.0f, 0.3f, 52u));
            s.environment = 0.5f;
            s.cameraPosition = {0.0f, 1.8f, 3.0f};
            s.cameraTarget = {0.0f, 1.8f, 0.0f};
        }
    } else if (std::find(kMedia.begin(), kMedia.end(), p.base) != kMedia.end()) {
        // F16 ticket 35b "Fixtures": particles-fog (33a's sparse emitters and camera, the backdrop 30 m behind 33a's) and particles-soft (the
        // sparse emitters just above a floor seen from above, softDistance 0.5 m).
        s.capacity = kPoolCapacity;
        if (p.base == "particles-fog") {
            s.emitters = imageEmitters(false);
            s.cameraPosition = {0.0f, 1.5f, 6.0f};
            s.cameraTarget = {0.0f, 1.5f, 0.0f};
            s.fogBackdrop = true;
        } else {
            s.emitters = softEmitters();
            if (p.softLate) s.createFrame = SoftLateFrame;
            s.cameraPosition = {0.0f, 6.0f, 2.0f};
            s.cameraTarget = {0.0f, 0.0f, 0.0f};
            s.softFloor = true;
        }
    } else {
        s.capacity = kPoolCapacity;
        s.emitters = poolEmitters();
        s.late = p.base == "particles-pool-late";
        s.script = true;
        s.cameraPosition = {0.0f, 2.0f, 8.0f};
        s.cameraTarget = {0.0f, 1.0f, 0.0f};
        s.floor = true;
    }
    return s;
}

// ---- script ----------------------------------------------------------------------------------------------------------

ParticleRigScript::ParticleRigScript(ParticleRigSpec spec, u32 seedOffset) : spec_(std::move(spec)) {
    if (!spec_.emitters.empty()) spec_.emitters[0].component.seed += seedOffset;
}

void ParticleRigScript::createEmitters(ECS& ecs) {
    if (created_) throw std::logic_error("Particle rig emitters already created");
    entities_.clear();
    for (const ParticleRigEmitter& r : spec_.emitters) entities_.push_back(addEmitterEntity(ecs, r));
    created_ = true;
}

void ParticleRigScript::beforeStep(ECS& ecs, u64 n) {
    if (!spec_.script || !created_ || entities_.size() < 2) return;
    if (n == 300 && !destroyedE1_) {
        ecs.destroyEntity(entities_[1]);
        entities_[1] = INVALID_ENTITY;
        destroyedE1_ = true;
    }
    if (n == 301 && destroyedE1_ && !recreatedE1_) {
        entities_[1] = addEmitterEntity(ecs, spec_.emitters[1]);
        recreatedE1_ = true;
    }
}

void ParticleRigScript::destroyEmitters(ECS& ecs) {
    for (EntityID& e : entities_) {
        if (e == INVALID_ENTITY) continue;
        ecs.destroyEntity(e);
        e = INVALID_ENTITY;
    }
    entities_.clear();
    created_ = false;
    destroyedE1_ = recreatedE1_ = false;
}

// ---- bench -----------------------------------------------------------------------------------------------------------

ParticleValidation::ParticleValidation(std::string scenario)
    : scenario_(std::move(scenario)), script_(spec(scenario_)) { // spec throws std::invalid_argument for an unknown name
    name_ = "Particle validation: " + scenario_;
}

void ParticleValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {
    if (!geometry_.empty() || script_.created()) throw std::logic_error("Particle fixture already set up");
    textures.createDefaultTextures(); // idempotent; the materials reference none of them
    const ParticleRigSpec& s = script_.spec();
    const MeshData quad = unitQuad();
    const u32 mesh = scene.uploadMesh(quad.positions, quad.normals, quad.tangents, quad.uvs, quad.indices);
    auto instance = [&](glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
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
    };
    if (s.floor)
        geometry_.push_back(instance({0.0f, 0.0f, 0.0f}, minusNinetyAboutX(), {10.0f, 10.0f, 1.0f},
                                     addUnlitMaterial(scene, "particles-floor", kSurfaceColour)));
    if (s.backdrop)
        geometry_.push_back(instance({0.0f, 1.5f, -3.0f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), {12.0f, 7.0f, 1.0f},
                                     addUnlitMaterial(scene, "particles-backdrop", kSurfaceColour)));
    if (s.fogBackdrop) // F16 ticket 35b: particles-fog's backdrop, 27 m behind 33a's, scaled to the same screen coverage
        geometry_.push_back(instance({0.0f, 1.5f, -30.0f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), {48.0f, 28.0f, 1.0f},
                                     addUnlitMaterial(scene, "particles-fog-backdrop", kSurfaceColour)));
    if (s.softFloor) // F16 ticket 35b: particles-soft's floor
        geometry_.push_back(instance({0.0f, 0.0f, 0.0f}, minusNinetyAboutX(), {30.0f, 30.0f, 1.0f},
                                     addUnlitMaterial(scene, "particles-soft-floor", kSurfaceColour)));
    if (s.bounceFloor > 0.0f) {
        // Ticket 34: the bounce floor at the origin, mirrored (scale x = -side) on request; lit with one sun, or unlit.
        const float side = s.bounceFloor;
        const u32 material = s.bounceLit ? addLitMaterial(scene, "particles-bounce-floor", 1.0f, 0.0f)
                                         : addUnlitMaterial(scene, "particles-bounce-floor", kSurfaceColour);
        geometry_.push_back(instance({0.0f, 0.0f, 0.0f}, minusNinetyAboutX(), {s.bounceMirror ? -side : side, side, 1.0f}, material));
        if (s.bounceLit) {
            // The sun, created after every instance (a light entity takes no SceneStore slot); teardown destroys it with the geometry.
            const EntityID sun = ecs.createEntity();
            TransformComponent transform;
            transform.rotation = glm::quatLookAt(glm::normalize(glm::vec3(0.3f, -1.0f, 0.2f)), glm::vec3(0.0f, 1.0f, 0.0f));
            transform.updateMatrix();
            ecs.addComponent(sun, TransformComponent(transform));
            LightComponent light;
            light.type = LightType::Directional;
            light.color = glm::vec3(1.0f);
            light.intensity = 3.0f;
            ecs.addComponent(sun, LightComponent(light));
            geometry_.push_back(sun);
        }
    }
    if (s.litSun || s.litGi) {
        // F16 ticket 35a: the lit rigs: single-sided lit opaque materials and one cube mesh (half extent 0.5, scaled per box).
        const MeshData cubeData = ProceduralMeshes::generateCube(0.5f);
        const u32 cube = scene.uploadMesh(cubeData.positions, cubeData.normals, cubeData.tangents, cubeData.uvs, cubeData.indices);
        auto placed = [&](u32 meshHandle, glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {
            const EntityID e = ecs.createEntity();
            TransformComponent transform;
            transform.position = position;
            transform.rotation = rotation;
            transform.scale = scale;
            transform.updateMatrix();
            ecs.addComponent(e, TransformComponent(transform));
            MeshInstanceComponent mi;
            mi.meshHandle = meshHandle;
            mi.materialIndex = material;
            mi.setVisible(true);
            mi.setCastsShadows(true);
            mi.setStatic(true);
            ecs.addComponent(e, MeshInstanceComponent(mi));
            return e;
        };
        const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
        if (s.litSun) {
            const u32 dark = addLitMaterialColour(scene, "particles-lit-dark", 0.02f);
            geometry_.push_back(placed(mesh, {0.0f, 0.0f, 0.0f}, minusNinetyAboutX(), {20.0f, 20.0f, 1.0f}, dark));
            geometry_.push_back(placed(cube, {-1.0f, 2.5f, 0.0f}, identity, {1.5f, 0.2f, 3.0f}, dark));
            // The sun after every instance (a light entity takes no SceneStore slot); teardown destroys it with the geometry.
            const EntityID sun = ecs.createEntity();
            TransformComponent transform;
            transform.rotation = glm::quatLookAt(s.clipLight ? clipLightDirection(0) : glm::normalize(glm::vec3(0.2f, -1.0f, 0.1f)),
                                                 glm::vec3(0.0f, 1.0f, 0.0f)); // F16 ticket 35b: the clip's sun at step 0
            transform.updateMatrix();
            ecs.addComponent(sun, TransformComponent(transform));
            LightComponent light;
            light.type = LightType::Directional;
            light.color = glm::vec3(1.0f);
            light.intensity = 10.0f;
            ecs.addComponent(sun, LightComponent(light));
            geometry_.push_back(sun);
            if (s.clipLight) clipSun_ = sun; // F16 ticket 35b: update() moves it
        } else {
            const u32 wall = addLitMaterialColour(scene, "particles-lit-wall", 1.0f);
            geometry_.push_back(placed(cube, {-1.8f, 1.8f, 0.0f}, identity, {0.1f, 1.2f, 2.4f}, wall));
            geometry_.push_back(placed(cube, {1.8f, 1.8f, 0.0f}, identity, {0.1f, 1.2f, 2.4f}, wall));
        }
    }
    if (!s.late && s.createFrame == 0) script_.createEmitters(ecs);
}

void ParticleValidation::update(float, ECS& ecs) {
    ++updates_;
    // The late rig creates its emitters at its 121st call (frame 120, frame-keyed: no step precedes it).
    if (script_.spec().late && !script_.created() && updates_ == LateCreationFrame + 1) script_.createEmitters(ecs);
    if (script_.spec().createFrame != 0 && !script_.created() && updates_ == script_.spec().createFrame + 1)
        script_.createEmitters(ecs); // ticket 34
    if (clipSun_ != INVALID_ENTITY) { // F16 ticket 35b: the clip's sun at this frame's step index (setSimulationStep ran before update)
        TransformComponent& t = ecs.getComponent<TransformComponent>(clipSun_);
        t.rotation = glm::quatLookAt(clipLightDirection(step_), glm::vec3(0.0f, 1.0f, 0.0f));
        t.updateMatrix();
    }
    script_.beforeStep(ecs, step_);
}

void ParticleValidation::teardown(ECS& ecs, GpuScene&) {
    for (EntityID e : geometry_) ecs.destroyEntity(e);
    geometry_.clear();
    clipSun_ = INVALID_ENTITY; // F16 ticket 35b: destroyed with the geometry
    script_.destroyEmitters(ecs);
}

CameraSetup ParticleValidation::getDefaultCamera() const {
    const ParticleRigSpec& s = script_.spec();
    return {s.cameraPosition, s.cameraTarget, glm::length(s.cameraPosition - s.cameraTarget), false};
}

u32 ParticleValidation::orbitFrame(u32 frame, bool pause) {
    if (!pause || frame <= PauseFirstFrame) return frame;
    if (frame <= PauseFirstFrame + PauseFrames) return PauseFirstFrame;
    return frame - PauseFrames;
}

void ParticleValidation::orbitCamera(u32 frame, bool pause, glm::vec3& position, glm::vec3& target) {
    const double angle = 2.0 * std::numbers::pi * static_cast<double>(orbitFrame(frame, pause)) / static_cast<double>(OrbitFrames);
    position = glm::vec3(static_cast<float>(static_cast<double>(OrbitRadius) * std::sin(angle)), 2.0f,
                         static_cast<float>(static_cast<double>(OrbitRadius) * std::cos(angle)));
    target = glm::vec3(0.0f, 1.0f, 0.0f);
}

bool ParticleValidation::scriptedCamera(double, glm::vec3& position, glm::vec3& target, bool& cut) const {
    if (!script_.spec().orbit) return false;
    orbitCamera(updates_, script_.spec().pause, position, target); // updates_ is the 0-based frame: the engine calls this before update
    cut = false;
    return true;
}

// ---- CPU run ---------------------------------------------------------------------------------------------------------

ParticleRigRun runParticleRig(std::string_view scenario, u64 steps, u32 seedOffset, const std::function<void(u64, const ParticleResim&)>& perStep) {
    ParticleRigScript script(ParticleValidation::spec(scenario), seedOffset);
    ECS ecs;
    EmitterTable table;
    ParticleResim sim(script.spec().capacity);
    script.createEmitters(ecs); // every rig, the late one included, before step 0
    ParticleResim::Params params;
    params.dt = ParticleValidation::Step;
    for (u64 n = 0; n < steps; ++n) {
        script.beforeStep(ecs, n);
        table.sync(ecs, ParticleValidation::Step);
        ecs.endFrame();
        sim.step(table, params);
        if (perStep) perStep(n, sim);
    }
    ParticleRigRun run;
    run.capacity = sim.capacity();
    run.steps = steps;
    run.alive = sim.alive();
    for (u32 slot = 0; slot < sim.counterSlots(); ++slot) {
        const ParticleResim::Counters c = sim.counters(slot);
        run.counters.push_back(c);
        run.spawned += c.spawned;
        run.dropped += c.dropped;
        run.died += c.died;
    }
    run.pool.assign(sim.pool().begin(), sim.pool().end());
    return run;
}

// Ticket 34: runParticleRig with the options (its body copied; the spec's emitters get `restitution` before the script is built).
ParticleRigRun runParticleRigWith(std::string_view scenario, u64 steps, const ParticleRigRunOptions& options,
                                  const std::function<void(u64, const ParticleResim&)>& perStep) {
    ParticleRigSpec spec = ParticleValidation::spec(scenario);
    if (options.restitution >= 0.0f)
        for (ParticleRigEmitter& r : spec.emitters) r.component.restitution = options.restitution;
    ParticleRigScript script(std::move(spec), options.seedOffset);
    ECS ecs;
    EmitterTable table;
    ParticleResim sim(script.spec().capacity);
    script.createEmitters(ecs); // every rig, the late one included, before step 0
    ParticleResim::Params params;
    params.dt = ParticleValidation::Step;
    params.collider = options.collider;
    for (u64 n = 0; n < steps; ++n) {
        script.beforeStep(ecs, n);
        table.sync(ecs, ParticleValidation::Step);
        ecs.endFrame();
        sim.step(table, params);
        if (perStep) perStep(n, sim);
    }
    ParticleRigRun run;
    run.capacity = sim.capacity();
    run.steps = steps;
    run.alive = sim.alive();
    for (u32 slot = 0; slot < sim.counterSlots(); ++slot) {
        const ParticleResim::Counters c = sim.counters(slot);
        run.counters.push_back(c);
        run.spawned += c.spawned;
        run.dropped += c.dropped;
        run.died += c.died;
    }
    run.pool.assign(sim.pool().begin(), sim.pool().end());
    return run;
}

} // namespace phosphor
