// F16 ticket 30: the CPU particle re-simulator (renderer/particle_resim.h) against the closed-form ballistic trajectory
// (PAR-2), and the `pool`, `pause` and held-frame fixtures (byte-reproducible CPU runs).

#include <doctest/doctest.h>

#include "renderer/emitter_table.h"
#include "renderer/particle_math.h"
#include "renderer/particle_resim.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace phosphor;

namespace {

constexpr float kDt = 1.0f / 60.0f;

// F16 ticket 30 (brief 30b): decision 12's negative control of PAR-2, gravity-flipped.  tools/f16_check.py runs the ctest
// f16_par2_ballistic (tests/f16/30b.cmake) with PHOSPHOR_F16_CONTROL=gravity-flipped for the control run of the key par2-ballistic,
// and the ctest f16_par2_ballistic_control sets it too: the PAR-2 case then compares against the reference with +g (the ticket's
// gravity-sign-flipped, 157 m away at 4 s against the 0.331 m bound), which must fail.  Without the variable nothing changes.
bool par2GravityFlipped() {
    const char* control = std::getenv("PHOSPHOR_F16_CONTROL");
    return control != nullptr && std::strcmp(control, "gravity-flipped") == 0;
}

ParticleResim::Params stepParams(float dt) {
    ParticleResim::Params p;
    p.dt = dt;
    return p;
}

EntityID addEmitter(ECS& ecs, const ParticleEmitterComponent& c, glm::vec3 position, glm::quat rotation = glm::quat{1.0f, 0.0f, 0.0f, 0.0f},
                    glm::vec3 scale = glm::vec3{1.0f}) {
    const EntityID e = ecs.createEntity();
    TransformComponent t;
    t.position = position;
    t.rotation = rotation;
    t.scale    = scale;
    t.updateMatrix();
    ecs.addComponent(e, TransformComponent(t));
    ecs.addComponent(e, ParticleEmitterComponent(c));
    return e;
}

// One engine frame for the re-simulator: sync, endFrame, step (dt = 0: a paused step or a held frame).
struct Rig {
    ECS            ecs;
    EmitterTable   table;
    ParticleResim  sim;
    explicit Rig(u32 capacity) : sim(capacity) {}
    void advance(float dt) {
        table.sync(ecs, dt);
        ecs.endFrame();
        sim.step(table, stepParams(dt));
    }
    void held() { // a frame in which no step runs: sync with dt = 0, no step
        table.sync(ecs, 0.0f);
        ecs.endFrame();
    }
};

bool sameCounters(const ParticleResim::Counters& a, const ParticleResim::Counters& b) {
    return a.spawned == b.spawned && a.dropped == b.dropped && a.died == b.died;
}

bool sameBytes(std::span<const GPUParticle> a, std::span<const GPUParticle> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(GPUParticle)) == 0);
}

// ---- the `ballistic` fixture ------------------------------------------------------------------------------------------
ParticleEmitterComponent ballisticSpec() {
    ParticleEmitterComponent c;
    c.shape = EMITTER_SHAPE_POINT;
    c.rate = 60.0f;
    c.lifetimeMin = c.lifetimeMax = 4.0f;
    c.velocity = {2.0f, 6.0f, 0.0f};
    c.spreadAngle = 0.0f;
    c.gravityScale = 1.0f;
    c.drag = 0.0f;
    c.seed = 1;
    return c;
}

// ---- the `pool` fixture -----------------------------------------------------------------------------------------------
struct PoolRig : Rig {
    ParticleEmitterComponent specs[3];
    glm::vec3                positions[3] = {{-2.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {2.0f, 1.0f, 0.0f}};
    EntityID                 entity[3] = {};
    PoolRig() : Rig(4096) {
        specs[0].shape = EMITTER_SHAPE_BOX;
        specs[0].shapeExtent = {0.5f, 0.5f, 0.1f};
        specs[0].rate = 600.0f;
        specs[0].lifetimeMin = 1.0f;
        specs[0].lifetimeMax = 2.0f;
        specs[0].velocity = {0.0f, 0.0f, 3.0f};
        specs[0].spreadAngle = 0.35f;
        specs[0].speedJitter = 0.2f;
        specs[0].sizeStart = 0.05f;
        specs[0].sizeJitter = 0.5f;
        specs[0].seed = 11;
        specs[1].shape = EMITTER_SHAPE_SPHERE;
        specs[1].shapeExtent = {0.3f, 0.3f, 0.3f};
        specs[1].rate = 1200.0f;
        specs[1].lifetimeMin = 0.5f;
        specs[1].lifetimeMax = 3.0f;
        specs[1].velocity = {1.0f, 0.0f, 2.0f};
        specs[1].spreadAngle = 0.6f;
        specs[1].drag = 0.5f;
        specs[1].seed = 12;
        specs[2].shape = EMITTER_SHAPE_DISC;
        specs[2].shapeExtent = {0.5f, 0.5f, 0.5f};
        specs[2].rate = 900.0f;
        specs[2].lifetimeMin = 1.0f;
        specs[2].lifetimeMax = 3.0f;
        specs[2].velocity = {0.0f, 0.0f, 0.5f};
        specs[2].spreadAngle = 1.2f;
        specs[2].gravityScale = 0.2f;
        specs[2].seed = 13;
        for (int i = 0; i < 3; ++i) create(i);
    }
    void create(int i) {
        // Rotated -90 degrees about X: local +Z is world up.
        entity[i] = addEmitter(ecs, specs[i], positions[i], glm::angleAxis(glm::radians(-90.0f), glm::vec3{1.0f, 0.0f, 0.0f}));
    }
    // The script of the rig, keyed on the step index n of rule 6: E1 destroyed before n = 300, a new emitter with the
    // same parameters created before n = 301 (the id is reused).
    void script(u64 n) {
        if (n == 300) ecs.destroyEntity(entity[1]);
        if (n == 301) create(1);
    }
    void stepScripted() {
        script(sim.stepIndex());
        advance(kDt);
    }
};

// Per-emitter accounting from the pool bytes against the re-simulator's counters; birth order inside an emitter.
// Returns the number of violated invariants.
u32 poolViolations(const PoolRig& rig) {
    u32 bad = 0;
    if (rig.sim.alive() > 4096u) ++bad;
    u64 alive[3]     = {0, 0, 0};
    i64 lastBirth[3] = {-1, -1, -1};
    for (const GPUParticle& p : rig.sim.pool()) {
        const u32 slot = particleEmitterSlot(p.emitter);
        if (slot >= 3u) {
            ++bad;
            continue;
        }
        ++alive[slot];
        if (static_cast<i64>(p.birthIndex) <= lastBirth[slot]) ++bad;
        lastBirth[slot] = p.birthIndex;
    }
    for (u32 s = 0; s < 3; ++s) {
        const auto c = rig.sim.counters(s);
        if (c.spawned - c.dropped - c.died != alive[s]) ++bad;
    }
    return bad;
}

u32 particlesOfSlot(const ParticleResim& sim, u32 slot) {
    u32 n = 0;
    for (const GPUParticle& p : sim.pool()) n += particleEmitterSlot(p.emitter) == slot ? 1u : 0u;
    return n;
}

} // namespace

TEST_CASE("F16.3 PAR-2: the CPU re-simulation of a ballistic emitter stays within the O(dt) bound of the closed form") {
    Rig rig(256);
    addEmitter(rig.ecs, ballisticSpec(), glm::vec3{0.0f});
    const double dt  = static_cast<double>(1.0f / 60.0f); // the float step value: exact in double
    const double g   = par2GravityFlipped() ? 9.81 : -9.81; // F16 ticket 30 (brief 30b): +g only under the runner's control
    const double gf  = static_cast<double>(-9.81f);       // the value the scheme integrates
    const double v0[3] = {2.0, 6.0, 0.0};
    const double gv[3] = {0.0, g, 0.0};
    const double gfv[3] = {0.0, gf, 0.0};
    double maxExcess = -1e9;      // max of (error - bound): must be <= 0
    double maxError  = 0.0;
    double maxDiscrete = 0.0;
    double worstRatio = 0.0;
    u32 compared = 0;
    u32 maxN = 0;
    u32 flippedViolations = 0;
    double flippedAtMaxN = 0.0;
    for (u32 s = 0; s <= 240; ++s) {
        rig.advance(kDt);
        for (const GPUParticle& p : rig.sim.pool()) {
            const u32 n = s - p.birthIndex; // a newborn of step b is integrated first in step b + 1
            if (p.birthIndex > s || n > 240u) continue;
            const double t     = static_cast<double>(n) * dt;
            const double bound = 9.81 * dt * t / 2.0 + 4e-3;
            const double pos[3] = {p.position[0], p.position[1], p.position[2]};
            for (int c = 0; c < 3; ++c) {
                const double ref      = v0[c] * t + gv[c] * t * t / 2.0;
                const double err      = std::fabs(pos[c] - ref);
                const double discrete = v0[c] * n * dt + gfv[c] * dt * dt * (static_cast<double>(n) * (n + 1) / 2.0);
                const double derr     = std::fabs(pos[c] - discrete);
                const double flipped  = std::fabs(pos[c] - (v0[c] * t - gv[c] * t * t / 2.0));
                maxExcess   = std::max(maxExcess, err - bound);
                maxError    = std::max(maxError, err);
                maxDiscrete = std::max(maxDiscrete, derr);
                worstRatio  = std::max(worstRatio, err / bound);
                CHECK(err <= bound);
                CHECK(derr <= 4e-3);
                if (flipped > bound) ++flippedViolations;
                if (c == 1 && n >= maxN) {
                    maxN          = n;
                    flippedAtMaxN = flipped;
                }
            }
            ++compared;
        }
    }
    CHECK(compared > 10000u);
    CHECK(maxN >= 239u);
    MESSAGE("PAR-2: " << compared << " comparisons, oldest n = " << maxN << ", max |x_n - x(t_n)| = " << maxError << " m, max (error - bound) = "
                      << maxExcess << " m (bound |g| dt t / 2 + 4e-3, 0.331 m at 4 s), max error / bound = " << worstRatio);
    MESSAGE("discrete closed form: max |x_n - (x0 + v0 n dt + g dt^2 n (n + 1) / 2)| = " << maxDiscrete << " m (bound 4e-3 m)");
    // Negative control gravity-sign-flipped: the reference with +g is 157 m away at 4 s, far outside the bound.
    CHECK(flippedViolations > 0u);
    CHECK(flippedAtMaxN > 100.0);
    CHECK(flippedAtMaxN > 9.81 * dt * (static_cast<double>(maxN) * dt) / 2.0 + 4e-3);
}

TEST_CASE("F16.3 the re-simulator never integrates a newborn in its birth step") {
    Rig rig(256);
    addEmitter(rig.ecs, ballisticSpec(), glm::vec3{0.0f});
    rig.advance(kDt);
    REQUIRE(rig.sim.alive() == 1u);
    const GPUParticle& p = rig.sim.pool()[0];
    CHECK(p.age == 0.0f);
    CHECK(p.position[0] == 0.0f);
    CHECK(p.velocity[0] == 2.0f);
    CHECK(p.velocity[1] == 6.0f);
    rig.advance(kDt);
    CHECK(rig.sim.alive() == 2u);
    CHECK(rig.sim.pool()[0].age == kDt);
    CHECK(rig.sim.pool()[1].age == 0.0f);
    CHECK(rig.sim.stepIndex() == 2u);
}

TEST_CASE("F16.3 pool rig: 600 steps, two runs byte-identical, accounting and birth order hold at every step") {
    PoolRig a, b;
    u32 violations = 0;
    u32 byteDifferences = 0;
    u32 firstDrop = 0;
    u32 maxAlive = 0;
    for (u32 n = 0; n < 600; ++n) {
        a.stepScripted();
        b.stepScripted();
        violations += poolViolations(a);
        if (a.sim.alive() != b.sim.alive() || !sameBytes(a.sim.pool(), b.sim.pool())) ++byteDifferences;
        if (firstDrop == 0 && (a.sim.dropped(0) + a.sim.dropped(1) + a.sim.dropped(2)) > 0) firstDrop = n;
        maxAlive = std::max(maxAlive, a.sim.alive());
    }
    CHECK(violations == 0u);
    CHECK(byteDifferences == 0u);
    CHECK(a.sim.stepIndex() == 600u);
    CHECK(maxAlive == 4096u);
    CHECK(firstDrop > 0u);
    MESSAGE("pool rig: first drop at step " << firstDrop << ", max alive " << maxAlive << ", dropped per emitter " << a.sim.dropped(0) << " / "
                                            << a.sim.dropped(1) << " / " << a.sim.dropped(2));
    CHECK(a.sim.dropped(1) + a.sim.dropped(0) + a.sim.dropped(2) > 0u);
}

TEST_CASE("F16.3 emitter added at step 120, removed at 300, entity id reused at 301") {
    ParticleEmitterComponent c = ballisticSpec();
    c.lifetimeMin = c.lifetimeMax = 4.0f;
    // Variant 1: removed before step 300 is executed, created again before step 301.
    {
        Rig rig(1024);
        EntityID e = INVALID_ENTITY;
        u32 genBefore = 0;
        for (u32 n = 0; n < 310; ++n) {
            if (n == 120) e = addEmitter(rig.ecs, c, glm::vec3{0.0f});
            if (n == 300) {
                genBefore = rig.table.emitters()[0].generation;
                REQUIRE(rig.sim.alive() > 100u);
                rig.ecs.destroyEntity(e);
            }
            if (n == 301) {
                const EntityID again = addEmitter(rig.ecs, c, glm::vec3{0.0f});
                CHECK(again == e);
            }
            rig.advance(kDt);
            if (n == 300) {
                // The slot is invalid: every particle of the old emitter died in this step.
                CHECK(rig.sim.alive() == 0u);
                CHECK((rig.table.emitters()[0].flags & EMITTER_FLAG_VALID) == 0u);
                CHECK(rig.table.emitters()[0].generation == genBefore + 1u);
            }
            if (n == 301) {
                CHECK(rig.table.emitters()[0].generation == genBefore + 1u);
                CHECK(rig.table.emitters()[0].firstBirthIndex == 0u);
                REQUIRE(rig.sim.alive() == 1u);
                CHECK(rig.sim.pool()[0].birthIndex == 0u);
                CHECK(particleEmitterGeneration(rig.sim.pool()[0].emitter) == ((genBefore + 1u) & 0xffffu));
            }
        }
    }
    // Variant 2: destroyed and created again before the same sync: the generation mismatch kills the old particles.
    {
        Rig rig(1024);
        EntityID e = INVALID_ENTITY;
        for (u32 n = 0; n < 301; ++n) {
            if (n == 120) e = addEmitter(rig.ecs, c, glm::vec3{0.0f});
            if (n == 300) {
                REQUIRE(rig.sim.alive() > 100u);
                const u32 gen = rig.table.emitters()[0].generation;
                rig.ecs.destroyEntity(e);
                CHECK(addEmitter(rig.ecs, c, glm::vec3{0.0f}) == e);
                rig.advance(kDt);
                CHECK(rig.table.emitters()[0].generation == gen + 1u);
                CHECK(rig.table.emitters()[0].firstBirthIndex == 0u);
                REQUIRE(rig.sim.alive() == 1u); // only the newborn of this step
                CHECK(rig.sim.pool()[0].birthIndex == 0u);
                CHECK(rig.sim.counters(0).died > 100u);
                break;
            }
            rig.advance(kDt);
        }
    }
}

namespace {

// The 30 paused steps after step n = 400; returns the number of paused steps that changed anything.
u32 pausedStepsThatChange(PoolRig& rig) {
    u32 changed = 0;
    for (int k = 0; k < 30; ++k) {
        const std::vector<GPUParticle> poolBefore(rig.sim.pool().begin(), rig.sim.pool().end());
        const u32 aliveBefore = rig.sim.alive();
        double clocks[3];
        u64 emitted[3];
        ParticleResim::Counters counters[3];
        for (u32 s = 0; s < 3; ++s) {
            clocks[s]   = rig.table.emitTime(s);
            emitted[s]  = rig.table.emitted(s);
            counters[s] = rig.sim.counters(s);
        }
        rig.advance(0.0f);
        bool same = sameBytes(rig.sim.pool(), poolBefore) && rig.sim.alive() == aliveBefore && rig.sim.stepIndex() == 400u &&
                    rig.table.totalSpawn() == 0u;
        for (u32 s = 0; s < 3; ++s) {
            same = same && rig.table.emitTime(s) == clocks[s] && rig.table.emitted(s) == emitted[s] &&
                   sameCounters(counters[s], rig.sim.counters(s)) && rig.table.emitters()[s].spawnCount == 0u;
        }
        if (!same) ++changed;
    }
    return changed;
}

} // namespace

TEST_CASE("F16.3 pause: dt = 0 steps change nothing and the run continues to the pool of the run without the pause") {
    PoolRig reference, paused;
    u32 changedDuringPause = 0;
    u32 diffs = 0;
    u32 violations = 0;
    for (u32 n = 0; n < 600; ++n) {
        if (n == 400) changedDuringPause = pausedStepsThatChange(paused);
        reference.stepScripted();
        paused.stepScripted();
        if (paused.sim.alive() != reference.sim.alive() || !sameBytes(paused.sim.pool(), reference.sim.pool())) ++diffs;
        violations += poolViolations(paused);
    }
    CHECK(changedDuringPause == 0u);
    CHECK(diffs == 0u);
    CHECK(violations == 0u);
    CHECK(paused.sim.stepIndex() == 600u);
    CHECK(reference.sim.stepIndex() == 600u);
    CHECK(sameBytes(paused.sim.pool(), reference.sim.pool())); // byte-identical at n = 600
    CHECK(paused.sim.alive() == reference.sim.alive());
}

TEST_CASE("F16.3 pause: an emitter removed during the pause keeps its particles until the next dt > 0 step") {
    PoolRig rig;
    for (u32 n = 0; n < 400; ++n) rig.stepScripted();
    const u32 e2Before = particlesOfSlot(rig.sim, 2);
    REQUIRE(e2Before > 100u);
    const u64 diedBefore = rig.sim.counters(2).died;
    rig.ecs.destroyEntity(rig.entity[2]);
    const std::vector<GPUParticle> poolBefore(rig.sim.pool().begin(), rig.sim.pool().end());
    u32 changed = 0;
    u32 e2Missing = 0;
    for (int k = 0; k < 30; ++k) {
        rig.advance(0.0f);
        if (!sameBytes(rig.sim.pool(), poolBefore)) ++changed;
        if (particlesOfSlot(rig.sim, 2) != e2Before) ++e2Missing;
        CHECK((rig.table.emitters()[2].flags & EMITTER_FLAG_VALID) == 0u);
    }
    // Negative control pause-kills (a local patch, recorded in the report, never committed): orphan kills also at dt = 0
    // change the pool inside the pause, which makes `changed` and `e2Missing` non-zero.
    CHECK(changed == 0u);
    CHECK(e2Missing == 0u);
    CHECK(rig.sim.stepIndex() == 400u);
    rig.stepScripted(); // the first dt > 0 step after the pause
    CHECK(particlesOfSlot(rig.sim, 2) == 0u);
    CHECK(rig.sim.counters(2).died == diedBefore + e2Before);
    u32 violations = 0;
    for (u32 n = 401; n < 600; ++n) {
        rig.stepScripted();
        violations += poolViolations(rig);
    }
    CHECK(violations == 0u);
    CHECK(particlesOfSlot(rig.sim, 2) == 0u);
}

TEST_CASE("F16.3 negative zero: a -0.0 velocity component keeps its bit pattern across a dt = 0 step") {
    // drag * dt >= 1 gives k = 0, so one real step turns a negative velocity component into -0.0.
    ParticleEmitterComponent c;
    c.rate = 60.0f;
    c.lifetimeMin = c.lifetimeMax = 10.0f;
    c.velocity = {-2.0f, 0.0f, 0.0f}; // emitter space, identity transform: the world x component is -2
    c.drag = 120.0f;
    c.gravityScale = 0.0f;
    Rig rig(16);
    addEmitter(rig.ecs, c, glm::vec3{0.0f});
    rig.advance(kDt); // birth
    rig.advance(kDt); // the first particle is integrated: v = (-2 + 0) * 0 = -0.0
    REQUIRE(rig.sim.alive() >= 1u);
    u32 bits = 0;
    std::memcpy(&bits, &rig.sim.pool()[0].velocity[0], sizeof(bits));
    REQUIRE(bits == 0x80000000u);
    const std::vector<GPUParticle> before(rig.sim.pool().begin(), rig.sim.pool().end());
    for (int k = 0; k < 4; ++k) rig.advance(0.0f);
    REQUIRE(sameBytes(rig.sim.pool(), before));
    std::memcpy(&bits, &rig.sim.pool()[0].velocity[0], sizeof(bits));
    CHECK(bits == 0x80000000u);

    // Negative control: the integration applied at dt = 0 turns the -0.0 into +0.0 (so the check above can fail).
    GPUParticle p = before[0];
    const GPUEmitter& e = rig.table.emitters()[0];
    CHECK(particleIntegrate(p, e, 0.0f, -9.81f, 0.0f, 0.0f));
    std::memcpy(&bits, &p.velocity[0], sizeof(bits));
    CHECK(bits == 0u);
    CHECK(std::memcmp(&p, &before[0], sizeof(p)) != 0);
}

TEST_CASE("F16.3 step clock: held frames before the first step do not change the pool at any n") {
    ParticleEmitterComponent c;
    c.rate = 600.0f;
    c.lifetimeMin = c.lifetimeMax = 0.5f;
    c.velocity = {0.0f, 0.0f, 2.0f};
    c.spreadAngle = 0.3f;
    c.seed = 5;
    Rig plain(4096), held(4096), advancing(4096);
    addEmitter(plain.ecs, c, glm::vec3{0.0f});
    addEmitter(held.ecs, c, glm::vec3{0.0f});
    addEmitter(advancing.ecs, c, glm::vec3{0.0f});
    for (int k = 0; k < 7; ++k) {
        held.held();
        advancing.table.sync(advancing.ecs, kDt); // the control: the emit clock advances in a frame that runs no step
        advancing.ecs.endFrame();
    }
    CHECK(held.table.emitTime(0) == 0.0);
    CHECK(held.table.emitted(0) == 0u);
    CHECK(held.sim.stepIndex() == 0u);
    u32 diffs = 0;
    u32 advancingDiffsAtN1 = 0;
    for (u32 n = 0; n < 120; ++n) {
        plain.advance(kDt);
        held.advance(kDt);
        advancing.advance(kDt);
        if (plain.sim.alive() != held.sim.alive() || !sameBytes(plain.sim.pool(), held.sim.pool())) ++diffs;
        if (n == 1 && !sameBytes(plain.sim.pool(), advancing.sim.pool())) ++advancingDiffsAtN1;
    }
    CHECK(diffs == 0u);
    CHECK(plain.sim.stepIndex() == held.sim.stepIndex());
    // Control: with the clocks advanced during the held frames the births differ (the first real step starts at birth
    // index 70, not 0), so the pools differ at n = 1.
    CHECK(advancingDiffsAtN1 == 1u);
    // The spawn count itself: rate 600 /s, 7 held frames = 70 particles consumed when the clock advances in them.
    const double dtd = static_cast<double>(kDt);
    const u64 firstStepWithoutHeld = static_cast<u64>(std::floor(600.0 * dtd));
    const u64 firstStepClockAdvanced = static_cast<u64>(std::floor(600.0 * (8.0 * dtd)));
    CHECK(firstStepWithoutHeld == 10u);
    CHECK(firstStepClockAdvanced == 80u);
    CHECK(firstStepClockAdvanced != firstStepWithoutHeld);
}

TEST_CASE("F16.3 emitter with a negative-determinant transform: positions and velocities are the mirrored ones") {
    ParticleEmitterComponent c;
    c.shape = EMITTER_SHAPE_BOX;
    c.shapeExtent = {0.5f, 0.4f, 0.3f};
    c.rate = 600.0f;
    c.lifetimeMin = c.lifetimeMax = 2.0f;
    c.velocity = {1.0f, 0.5f, 2.0f};
    c.spreadAngle = 0.5f;
    c.seed = 21;
    Rig plain(256), mirrored(256);
    addEmitter(plain.ecs, c, glm::vec3{0.0f});
    addEmitter(mirrored.ecs, c, glm::vec3{0.0f}, glm::quat{1.0f, 0.0f, 0.0f, 0.0f}, glm::vec3{-1.0f, 1.0f, 1.0f});
    plain.advance(kDt);
    mirrored.advance(kDt);
    REQUIRE(plain.sim.alive() == 10u);
    REQUIRE(mirrored.sim.alive() == 10u);
    for (u32 i = 0; i < 10; ++i) {
        const GPUParticle& a = plain.sim.pool()[i];
        const GPUParticle& b = mirrored.sim.pool()[i];
        CHECK(b.position[0] == -a.position[0]);
        CHECK(b.position[1] == a.position[1]);
        CHECK(b.position[2] == a.position[2]);
        CHECK(b.velocity[0] == -a.velocity[0]);
        CHECK(b.velocity[1] == a.velocity[1]);
        CHECK(b.velocity[2] == a.velocity[2]);
    }
}

TEST_CASE("F16.3 dropped births still consume their birth index; a full pool never overflows") {
    ParticleEmitterComponent c;
    c.rate = 6000.0f; // 100 per step
    c.lifetimeMin = c.lifetimeMax = 10.0f;
    c.velocity = {0.0f, 0.0f, 1.0f};
    Rig rig(150);
    addEmitter(rig.ecs, c, glm::vec3{0.0f});
    rig.advance(kDt);
    CHECK(rig.sim.alive() == 100u);
    rig.advance(kDt);
    CHECK(rig.sim.alive() == 150u);
    CHECK(rig.sim.dropped(0) == 50u);
    CHECK(rig.sim.counters(0).spawned == 200u);
    rig.advance(kDt);
    CHECK(rig.sim.alive() == 150u);
    CHECK(rig.sim.dropped(0) == 150u);
    CHECK(rig.sim.pool()[149].birthIndex == 149u); // births 150..299 were dropped; the last alive is birth 149
}
