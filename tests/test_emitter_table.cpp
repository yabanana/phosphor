// F16 ticket 30: the emitter table (renderer/emitter_table.h): slots, generations, spawn counts, birth counters.

#include <doctest/doctest.h>

#include "renderer/emitter_table.h"
#include "renderer/particle_math.h"
#include "renderer/particle_resim.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

using namespace phosphor;

namespace {

constexpr float kDt = 1.0f / 60.0f;

ParticleEmitterComponent spec(float rate, u32 seed = 1) {
    ParticleEmitterComponent c;
    c.rate = rate;
    c.seed = seed;
    return c;
}

EntityID addEmitter(ECS& ecs, const ParticleEmitterComponent& c, glm::vec3 position = glm::vec3{0.0f}) {
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{.position = position}.matrix()});
    ecs.addComponent(e, ParticleEmitterComponent(c));
    return e;
}

// One engine frame: sync, then ECS::endFrame().
std::span<const GPUEmitter> frame(EmitterTable& table, ECS& ecs, float dt) {
    const auto emitters = table.sync(ecs, dt);
    ecs.endFrame();
    return emitters;
}

// Largest spawnCount of the first emitter over `steps` steps at `rate`.
u32 largestSpawn(EmitterTable& table, ECS& ecs, EntityID e, float rate, int steps) {
    ecs.getComponent<ParticleEmitterComponent>(e).rate = rate;
    u32 largest = 0;
    for (int i = 0; i < steps; ++i) largest = std::max(largest, frame(table, ecs, kDt)[0].spawnCount);
    return largest;
}

} // namespace

TEST_CASE("F16.3 empty ECS: sync returns an empty span and registers nothing") {
    const ECS ecs; // const: sync reads through the const array view, which registers no component array
    EmitterTable table;
    const auto emitters = table.sync(ecs, kDt);
    CHECK(emitters.empty());
    CHECK(table.totalSpawn() == 0u);
    CHECK(table.capacities().emitters == 0u);
    CHECK(table.slotOf(0) == ~0u);
}

TEST_CASE("F16.3 emitter fields reach the table, the transform comes from TransformComponent") {
    ECS ecs;
    ParticleEmitterComponent c = spec(30.0f, 42);
    c.shape = EMITTER_SHAPE_BOX;
    c.shapeExtent = {0.5f, 0.25f, 0.1f};
    c.velocity = {1.0f, 2.0f, 3.0f};
    c.spreadAngle = 0.35f;
    c.lifetimeMin = 1.0f;
    c.lifetimeMax = 2.0f;
    c.gravityScale = 0.5f;
    c.drag = 0.25f;
    c.sizeStart = 0.05f;
    c.sizeEnd = 0.01f;
    c.colorStart = {1.0f, 0.5f, 0.25f, 0.75f};
    c.speedJitter = 0.2f;
    c.sizeJitter = 0.5f;
    c.softDistance = 0.3f;
    c.flags = EMITTER_FLAG_ADDITIVE | EMITTER_FLAG_LIT;
    const EntityID e = addEmitter(ecs, c, {1.0f, 2.0f, 3.0f});
    EmitterTable table;
    const auto emitters = frame(table, ecs, kDt);
    REQUIRE(emitters.size() == 1);
    const GPUEmitter& g = emitters[0];
    CHECK(g.shape == EMITTER_SHAPE_BOX);
    CHECK(g.shapeExtent[1] == 0.25f);
    CHECK(g.velocity[2] == 3.0f);
    CHECK(g.spreadAngle == 0.35f);
    CHECK(g.sinSpread == std::sin(0.35f));
    CHECK(g.reserved0 == 0u);
    CHECK(g.seed == 42u);
    CHECK(g.colorStart[3] == 0.75f);
    CHECK(g.gravityScale == 0.5f);
    CHECK(g.flags == (EMITTER_FLAG_ADDITIVE | EMITTER_FLAG_LIT | EMITTER_FLAG_VALID));
    CHECK(g.localToWorld[12] == 1.0f);
    CHECK(g.localToWorld[13] == 2.0f);
    CHECK(g.localToWorld[14] == 3.0f);
    CHECK(g.localToWorld[0] == 1.0f);
    CHECK(table.slotOf(e) == 0u);
    // No TransformComponent: identity.
    const EntityID bare = ecs.createEntity();
    ecs.addComponent(bare, ParticleEmitterComponent(spec(1.0f)));
    const auto two = frame(table, ecs, kDt);
    REQUIRE(two.size() == 2);
    CHECK(two[1].localToWorld[0] == 1.0f);
    CHECK(two[1].localToWorld[12] == 0.0f);
    // A spread angle beyond the cone half-angle range is clamped to pi/2.
    ParticleEmitterComponent wide = spec(1.0f);
    wide.spreadAngle = 3.0f;
    addEmitter(ecs, wide);
    CHECK(frame(table, ecs, kDt)[2].sinSpread == 1.0f);
}

TEST_CASE("F16.3 spawn counts, birth counters and prefix sums") {
    ECS ecs;
    addEmitter(ecs, spec(600.0f, 1));
    addEmitter(ecs, spec(60.0f, 2));
    addEmitter(ecs, spec(1200.0f, 3));
    EmitterTable table;
    auto emitters = frame(table, ecs, kDt);
    REQUIRE(emitters.size() == 3);
    CHECK(emitters[0].spawnCount == 10u);
    CHECK(emitters[1].spawnCount == 1u);
    CHECK(emitters[2].spawnCount == 20u);
    CHECK(emitters[0].spawnFirst == 0u);
    CHECK(emitters[1].spawnFirst == 10u);
    CHECK(emitters[2].spawnFirst == 11u);
    CHECK(table.totalSpawn() == 31u);
    CHECK(emitters[0].firstBirthIndex == 0u);
    emitters = frame(table, ecs, kDt);
    CHECK(emitters[0].firstBirthIndex == 10u);
    CHECK(emitters[2].firstBirthIndex == 20u);
    CHECK(emitters[2].spawnCount == 20u);
    CHECK(table.emitted(0) == 20u);
    CHECK(table.emitPhase(0) >= 0.0);
    CHECK(table.emitPhase(0) < 1.0);
    // Over 60 steps the births equal rate * time, whatever the per-step rounding.
    for (int i = 0; i < 58; ++i) frame(table, ecs, kDt);
    CHECK(table.emitted(0) == 600u);
    CHECK(table.emitted(1) == 60u);
    CHECK(table.emitted(2) == 1200u);
}

TEST_CASE("rf.27.rate-change: a new rate applies from its step on, never to the elapsed time") {
    SUBCASE("constant rate") {
        ECS ecs;
        const EntityID e = addEmitter(ecs, spec(100.0f));
        EmitterTable table;
        CHECK(largestSpawn(table, ecs, e, 100.0f, 600) <= 2u);
        CHECK(table.emitted(0) == 1000u);
    }
    SUBCASE("resume after 10 s at rate 0") {
        ECS ecs;
        const EntityID e = addEmitter(ecs, spec(100.0f));
        EmitterTable table;
        largestSpawn(table, ecs, e, 100.0f, 600);
        CHECK(largestSpawn(table, ecs, e, 0.0f, 600) == 0u);
        CHECK(largestSpawn(table, ecs, e, 100.0f, 10) <= 2u);
    }
    SUBCASE("faster after 100 s") {
        ECS ecs;
        const EntityID e = addEmitter(ecs, spec(100.0f));
        EmitterTable table;
        largestSpawn(table, ecs, e, 100.0f, 6000);
        CHECK(largestSpawn(table, ecs, e, 1000.0f, 10) <= 17u);
    }
    SUBCASE("slower after 100 s") {
        ECS ecs;
        const EntityID e = addEmitter(ecs, spec(1000.0f));
        EmitterTable table;
        largestSpawn(table, ecs, e, 1000.0f, 6000);
        CHECK(largestSpawn(table, ecs, e, 100.0f, 2) >= 1u);
    }
}

TEST_CASE("rf.27.rewind: a step repeated after rewindStep spawns what it spawned the first time") {
    ECS ecs;
    addEmitter(ecs, spec(90.0f)); // 1.5 births per step: 1, 2, 1, 2, ...
    EmitterTable table, reference;
    for (u32 i = 0; i < 20; ++i) {
        const u32 expected = 1u + i % 2u;
        CHECK(reference.sync(ecs, kDt)[0].spawnCount == expected);
        table.sync(ecs, kDt);
        for (int twice = 0; twice < 2; ++twice) { // the second call has nothing left to undo
            table.rewindStep();
            CHECK(table.emitters()[0].spawnCount == 0u);
            CHECK(table.totalSpawn() == 0u);
            CHECK(table.emitted(0) == reference.emitted(0) - expected);
        }
        CHECK(frame(table, ecs, kDt)[0].spawnCount == expected);
        CHECK(table.emitted(0) == reference.emitted(0));
    }
}

TEST_CASE("rf.27.extreme-rate: an infinite, NaN or negative rate does not disturb the following steps") {
    ECS ecs;
    // The largest phase an infinite rate can meet: one float below one birth per step.
    const EntityID e = addEmitter(ecs, spec(std::nextafter(60.0f, 0.0f)));
    EmitterTable table;
    CHECK(frame(table, ecs, kDt)[0].spawnCount == 0u);
    CHECK(largestSpawn(table, ecs, e, std::numeric_limits<float>::infinity(), 1) == 4294967295u);
    CHECK(table.totalSpawn() == 4294967295u);
    largestSpawn(table, ecs, e, 90.0f, 1);
    const double phase = table.emitPhase(0);
    REQUIRE(phase > 0.0);
    for (const float rate : {0.0f, std::numeric_limits<float>::quiet_NaN(), -5.0f}) {
        CHECK(largestSpawn(table, ecs, e, rate, 1) == 0u);
        CHECK(table.emitPhase(0) == phase);
    }
    CHECK(largestSpawn(table, ecs, e, 100.0f, 2) >= 1u);
    CHECK(largestSpawn(table, ecs, e, 100.0f, 10) <= 2u);
    CHECK(table.emitPhase(0) >= 0.0);
    CHECK(table.emitPhase(0) < 1.0);
}

TEST_CASE("F16.3 dt = 0 spawns nothing and keeps every phase") {
    ECS ecs;
    addEmitter(ecs, spec(600.0f));
    EmitterTable table;
    frame(table, ecs, kDt);
    const double phase = table.emitPhase(0);
    const u64 emitted  = table.emitted(0);
    for (int i = 0; i < 5; ++i) {
        const auto emitters = frame(table, ecs, 0.0f);
        CHECK(emitters[0].spawnCount == 0u);
        CHECK(table.totalSpawn() == 0u);
        CHECK(table.emitPhase(0) == phase);
        CHECK(table.emitted(0) == emitted);
    }
    CHECK(frame(table, ecs, kDt)[0].spawnCount == 10u);
    CHECK(frame(table, ecs, kDt)[0].firstBirthIndex == 20u);
}

TEST_CASE("F16.3 slots are stable, freed slots go invalid and are reused with a bumped generation") {
    ECS ecs;
    const EntityID a = addEmitter(ecs, spec(60.0f, 1));
    const EntityID b = addEmitter(ecs, spec(60.0f, 2));
    const EntityID c = addEmitter(ecs, spec(60.0f, 3));
    EmitterTable table;
    auto emitters = frame(table, ecs, kDt);
    REQUIRE(emitters.size() == 3);
    CHECK(table.slotOf(a) == 0u);
    CHECK(table.slotOf(b) == 1u);
    CHECK(table.slotOf(c) == 2u);
    const u32 genA = emitters[0].generation;
    const u32 genB = emitters[1].generation;
    const u32 genC = emitters[2].generation;

    // The dense array order changes when b is removed (swap and pop); the slots do not.
    ecs.destroyEntity(b);
    emitters = frame(table, ecs, kDt);
    REQUIRE(emitters.size() == 3);
    CHECK(table.slotOf(a) == 0u);
    CHECK(table.slotOf(c) == 2u);
    CHECK(table.slotOf(b) == ~0u);
    CHECK((emitters[1].flags & EMITTER_FLAG_VALID) == 0u);
    CHECK(emitters[1].spawnCount == 0u);
    CHECK(emitters[1].generation == genB + 1u);
    CHECK(emitters[0].generation == genA);
    CHECK(emitters[2].generation == genC);
    CHECK(emitters[2].seed == 3u);
    CHECK(emitters[2].spawnFirst == emitters[0].spawnCount); // the invalid slot adds nothing

    // The recycled id takes the lowest free slot; the generation was bumped once, at the release.
    const EntityID d = addEmitter(ecs, spec(120.0f, 4));
    CHECK(d == b);
    emitters = frame(table, ecs, kDt);
    CHECK(table.slotOf(d) == 1u);
    CHECK(emitters[1].generation == genB + 1u);
    CHECK(emitters[1].firstBirthIndex == 0u);
    CHECK(emitters[1].seed == 4u);
    CHECK(emitters[0].generation == genA);
}

TEST_CASE("F16.3 an entity id recycled between two syncs rebinds its slot in place") {
    ECS ecs;
    const EntityID a = addEmitter(ecs, spec(60.0f, 1));
    EmitterTable table;
    auto emitters = frame(table, ecs, kDt);
    for (int i = 0; i < 5; ++i) frame(table, ecs, kDt);
    const u32 gen = table.emitters()[0].generation;
    CHECK(table.emitted(0) == 6u);
    ecs.destroyEntity(a);
    const EntityID again = addEmitter(ecs, spec(60.0f, 9));
    CHECK(again == a);
    emitters = frame(table, ecs, kDt);
    REQUIRE(emitters.size() == 1);
    CHECK(emitters[0].generation == gen + 1u);
    CHECK(emitters[0].firstBirthIndex == 0u);
    CHECK(emitters[0].seed == 9u);
    CHECK(table.slotOf(again) == 0u);
    CHECK(table.emitted(0) == emitters[0].spawnCount);
}

TEST_CASE("F16.3 a component removed and added again in one ECS frame is a new emitter") {
    ECS ecs;
    const EntityID a = addEmitter(ecs, spec(60.0f, 1));
    EmitterTable table;
    frame(table, ecs, kDt);
    frame(table, ecs, kDt);
    const u32 gen = table.emitters()[0].generation;
    for (const u32 seed : {4u, 5u}) { // twice in the frame: still one new emitter
        ecs.getArray<ParticleEmitterComponent>().remove(a);
        ecs.addComponent(a, ParticleEmitterComponent(spec(60.0f, seed)));
    }
    const auto emitters = frame(table, ecs, kDt);
    CHECK(emitters[0].generation == gen + 1u);
    CHECK(emitters[0].firstBirthIndex == 0u);
    CHECK(emitters[0].seed == 5u);
    // The next frame, without the ECS change lists, keeps it.
    CHECK(frame(table, ecs, kDt)[0].generation == gen + 1u);
}

TEST_CASE("F16.3 a warm sync on an unchanged ECS allocates nothing") {
    ECS ecs;
    for (u32 i = 0; i < 100; ++i) addEmitter(ecs, spec(60.0f + static_cast<float>(i), i + 1), {static_cast<float>(i), 0.0f, 0.0f});
    EmitterTable table;
    frame(table, ecs, kDt); // warm-up: the slots, the map and the scratch list grow here
    frame(table, ecs, kDt);
    const GPUEmitter* data = table.emitters().data();
    const auto caps        = table.capacities();
    for (int i = 0; i < 3; ++i) {
        const auto emitters = frame(table, ecs, kDt);
        CHECK(emitters.data() == data);
        CHECK(table.capacities() == caps);
    }
    // Same for held frames.
    for (int i = 0; i < 3; ++i) {
        const auto emitters = frame(table, ecs, 0.0f);
        CHECK(emitters.data() == data);
        CHECK(table.capacities() == caps);
    }
}

TEST_CASE("F16.3 unslotted() is the number of emitters without a slot in the last sync") {
    ECS ecs;
    for (u32 i = 0; i < PARTICLE_EMITTER_SLOTS + 1u; ++i) ecs.addComponent(ecs.createEntity(), ParticleEmitterComponent(spec(0.0f, i + 1)));
    EmitterTable table;
    const auto first = table.sync(ecs, kDt);
    CHECK(first.size() == PARTICLE_EMITTER_SLOTS);
    CHECK(table.unslotted() == 1u);
    // The same ECS again: the same emitter has no slot, the count must not accumulate.
    table.sync(ecs, kDt);
    CHECK(table.unslotted() == 1u);
    table.sync(ecs, 0.0f);
    CHECK(table.unslotted() == 1u);
}

TEST_CASE("F31a a hierarchy emitter gets no slot") {
    ECS ecs;
    const EntityID plain = addEmitter(ecs, spec(60.0f, 1));
    const EntityID child = addEmitter(ecs, spec(60.0f, 2));
    ecs.addComponent(child, HierarchyComponent{ecs.ref(plain)});
    EmitterTable table;
    frame(table, ecs, kDt);
    CHECK(table.slotOf(plain) == 0u); // in-test control: a plain emitter of the same sync gets a slot
    CHECK(table.slotOf(child) == ~0u);
}

TEST_CASE("F31a W4-R10: a hierarchy emitter and a motion emitter get no slot, are counted and spawn nothing") {
    ECS ecs;
    const EntityID parent = addEmitter(ecs, spec(60.0f, 1));
    const EntityID child  = addEmitter(ecs, spec(60.0f, 2));
    ecs.addComponent(child, HierarchyComponent{ecs.ref(parent)});
    const EntityID mover = addEmitter(ecs, spec(60.0f, 3));
    ecs.addComponent(mover, MotionComponent{});
    EmitterTable table;
    const auto emitters = frame(table, ecs, kDt);
    CHECK(table.slotOf(child) == ~0u);
    CHECK(table.slotOf(mover) == ~0u);
    CHECK(table.rejected() == 2u);
    CHECK(table.unslotted() == 0u);
    // In-test control: the plain emitter of the same sync (the parent, which has no hierarchy itself) gets a slot and spawns.
    REQUIRE(emitters.size() == 1);
    CHECK(table.slotOf(parent) == 0u);
    CHECK(emitters[0].seed == 1u);
    CHECK(table.totalSpawn() == 1u);

    // A table with only rejected emitters is empty and a re-simulator step spawns nothing.
    ECS only;
    const EntityID a = addEmitter(only, spec(600.0f, 4));
    only.addComponent(a, HierarchyComponent{});
    const EntityID b = addEmitter(only, spec(600.0f, 5));
    only.addComponent(b, MotionComponent{});
    EmitterTable rejectedOnly;
    ParticleResim sim(64);
    for (int i = 0; i < 3; ++i) {
        rejectedOnly.sync(only, kDt);
        only.endFrame();
        ParticleResim::Params p;
        p.dt = kDt;
        sim.step(rejectedOnly, p);
    }
    CHECK(rejectedOnly.emitters().empty());
    CHECK(rejectedOnly.rejected() == 2u);
    CHECK(rejectedOnly.totalSpawn() == 0u);
    CHECK(sim.alive() == 0u);
    CHECK(sim.counterSlots() == 0u);
}

TEST_CASE("F31a W4-R10: an emitter that gains a hierarchy is released, its particles die as orphans, removing it binds a new emitter") {
    ECS ecs;
    const EntityID parent = addEmitter(ecs, spec(60.0f, 1), {5.0f, 0.0f, 0.0f});
    const EntityID e      = addEmitter(ecs, spec(60.0f, 2));
    EmitterTable table;
    ParticleResim sim(256);
    ParticleResim::Params p;
    p.dt = kDt;
    for (int i = 0; i < 5; ++i) {
        table.sync(ecs, kDt);
        ecs.endFrame();
        sim.step(table, p);
    }
    REQUIRE(table.slotOf(e) == 1u);
    const u32 slot = table.slotOf(e);
    const u32 gen  = table.emitters()[slot].generation;
    u32 ofE = 0;
    for (const GPUParticle& q : sim.pool()) ofE += particleEmitterSlot(q.emitter) == slot ? 1u : 0u;
    CHECK(ofE == 5u);
    CHECK(table.rejected() == 0u);

    ecs.addComponent(e, HierarchyComponent{ecs.ref(parent)});
    table.sync(ecs, kDt);
    ecs.endFrame();
    CHECK(table.slotOf(e) == ~0u);
    CHECK(table.rejected() == 1u);
    CHECK((table.emitters()[slot].flags & EMITTER_FLAG_VALID) == 0u);
    CHECK(table.emitters()[slot].generation == gen + 1u);
    sim.step(table, p);
    u32 left = 0;
    for (const GPUParticle& q : sim.pool()) left += particleEmitterSlot(q.emitter) == slot ? 1u : 0u;
    CHECK(left == 0u); // gone after the next step
    // In-test control: the other emitter keeps its particles.
    u32 ofParent = 0;
    for (const GPUParticle& q : sim.pool()) ofParent += particleEmitterSlot(q.emitter) == 0u ? 1u : 0u;
    CHECK(ofParent > 0u);

    ecs.getArray<HierarchyComponent>().remove(e);
    table.sync(ecs, kDt);
    ecs.endFrame();
    CHECK(table.slotOf(e) != ~0u);
    CHECK(table.rejected() == 0u);
    const u32 again = table.slotOf(e);
    CHECK((table.emitters()[again].flags & EMITTER_FLAG_VALID) != 0u);
    CHECK(table.emitters()[again].generation != gen); // a new generation
    CHECK(table.emitters()[again].firstBirthIndex == 0u);
}
