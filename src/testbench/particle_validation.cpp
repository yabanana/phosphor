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
#include <memory>
#include <stdexcept>
#include <utility>

namespace phosphor {

namespace {

// The names are mirrored by tools/f16_keys/31a.py (tests/test_transparency_validation.cpp compares both).
constexpr std::array<std::string_view, 3> kAll{"particles-pool", "particles-pool-late", "particles-budget"};

constexpr u32 kPoolCapacity = 4096, kBudgetCapacity = 65536, kBigCapacity = 1048576;
constexpr float kBudgetRate = 32768.0f, kBigRate = 524288.0f;
constexpr float kSurfaceColour = 0.25f; // floor and backdrop (a brief choice of ticket 31a: the ticket gives the backdrop only)

struct Parsed {
    bool ok = false;
    std::string_view base;
    bool bg = false, big = false;
    bool pause = false;
};

// `name[/key=value...]`: `bg=1` and `n=1048576` on particles-budget only, each at most once, not both; `pause=1` on particles-pool only,
// at most once (ticket 31b).
Parsed parse(std::string_view scenario) {
    Parsed out;
    const size_t slash = scenario.find('/');
    const std::string_view base = scenario.substr(0, slash);
    const auto it = std::find(kAll.begin(), kAll.end(), base);
    if (it == kAll.end()) return out;
    out.base = *it; // the stable view
    bool seenBg = false, seenN = false, seenPause = false;
    std::string_view rest = slash == std::string_view::npos ? std::string_view{} : scenario.substr(slash + 1);
    while (slash != std::string_view::npos) {
        const size_t next = rest.find('/');
        const std::string_view field = rest.substr(0, next);
        const size_t eq = field.find('=');
        if (eq == std::string_view::npos || eq == 0) return out;
        const std::string_view key = field.substr(0, eq), value = field.substr(eq + 1);
        if (key == "pause" && out.base == "particles-pool") {
            if (seenPause || value != "1") return out;
            seenPause = out.pause = true;
        } else if (out.base == "particles-budget" && key == "bg") {
            if (seenBg || value != "1") return out;
            seenBg = out.bg = true;
        } else if (out.base == "particles-budget" && key == "n") {
            if (seenN || value != "1048576") return out;
            seenN = out.big = true;
        } else {
            return out;
        }
        if (next == std::string_view::npos) break;
        rest = rest.substr(next + 1);
    }
    if (seenBg && seenN) return out;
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
std::span<const std::string_view> ParticleValidation::collisionScenarios() { return {}; } // RED STUB

ParticleRigSpec ParticleValidation::spec(std::string_view scenario) {
    const Parsed p = parse(scenario);
    if (!p.ok) throw std::invalid_argument("Unknown particle validation scenario: " + std::string(scenario));
    ParticleRigSpec s;
    s.name = std::string(scenario);
    s.base = p.base;
    s.bg = p.bg;
    s.bigPool = p.big;
    s.pause = p.pause;
    if (p.base == "particles-budget") {
        s.capacity = p.big ? kBigCapacity : kBudgetCapacity;
        if (!p.bg) s.emitters.push_back(budgetEmitter(p.big ? kBigRate : kBudgetRate));
        s.cameraPosition = {0.0f, 1.5f, 6.0f};
        s.cameraTarget = {0.0f, 1.5f, 0.0f};
        s.backdrop = true;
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
    if (!s.late) script_.createEmitters(ecs);
}

void ParticleValidation::update(float, ECS& ecs) {
    ++updates_;
    // The late rig creates its emitters at its 121st call (frame 120, frame-keyed: no step precedes it).
    if (script_.spec().late && !script_.created() && updates_ == LateCreationFrame + 1) script_.createEmitters(ecs);
    script_.beforeStep(ecs, step_);
}

void ParticleValidation::teardown(ECS& ecs, GpuScene&) {
    for (EntityID e : geometry_) ecs.destroyEntity(e);
    geometry_.clear();
    script_.destroyEmitters(ecs);
}

CameraSetup ParticleValidation::getDefaultCamera() const {
    const ParticleRigSpec& s = script_.spec();
    return {s.cameraPosition, s.cameraTarget, glm::length(s.cameraPosition - s.cameraTarget), false};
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
