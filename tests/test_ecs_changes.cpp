#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/scene_extract.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace phosphor;

namespace {

std::vector<EntityID> sorted(std::span<const EntityID> s) {
    std::vector<EntityID> v(s.begin(), s.end());
    std::sort(v.begin(), v.end());
    return v;
}

using V = std::vector<EntityID>;

struct Value {
    int v = 0;
};

ComponentArray<Value> makeArray(int n) {
    ComponentArray<Value> a;
    for (int i = 0; i < n; ++i) a.add(static_cast<EntityID>(i), Value{i});
    a.clearChanges();
    return a;
}

} // namespace

TEST_CASE("ecs changes: add is reported in `added`, not `changed`") {
    ComponentArray<Value> a;
    a.add(0, Value{1});
    a.add(1, Value{2});
    (void)a.get(1); // an added entity needs no second listing
    const auto ch = a.changes();
    CHECK(sorted(ch.added) == V{0, 1});
    CHECK(ch.changed.empty());
    CHECK(ch.removed.empty());
    a.clearChanges();
    CHECK(a.changes().empty());
}

TEST_CASE("ecs changes: non-const get marks once, const does not") {
    ComponentArray<Value> a = makeArray(4);
    const ComponentArray<Value>& c = a;

    (void)c.get(1);
    (void)c.tryGet(2);
    (void)c.data();
    CHECK(a.changes().empty());

    a.get(1).v = 10;
    a.get(1).v = 11;       // deduplicated
    a.get(1).v = 12;
    a.get(3).v = 13;
    (void)a.get(2);
    (void)a.get(2);
    CHECK(sorted(a.changes().changed) == V{1, 2, 3});
    CHECK(a.changes().added.empty());
    CHECK(a.changes().removed.empty());

    a.clearChanges();
    CHECK(a.changes().empty());
    a.get(1).v = 5; // marks again after the clear
    CHECK(sorted(a.changes().changed) == V{1});
}

TEST_CASE("ecs changes: reading an array marks nothing, also through a mutable ECS") {
    ECS ecs;
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{});
    ecs.endFrame();
    CHECK(ecs.getArray<TransformComponent>().data().size() == 1);
    CHECK(ecs.getArray<TransformComponent>().get(e).local == glm::mat4{1.0f});
    CHECK(ecs.getArray<TransformComponent>().changes().empty());
}

TEST_CASE("ecs changes: removal drops the entity from changed and reports it") {
    ComponentArray<Value> a = makeArray(4);
    (void)a.get(1);
    (void)a.get(2);
    a.remove(1);
    const auto ch = a.changes();
    CHECK(sorted(ch.changed) == V{2});
    CHECK(sorted(ch.removed) == V{1});
    a.remove(1); // already gone: no second record
    a.remove(77);
    CHECK(sorted(a.changes().removed) == V{1});
}

TEST_CASE("ecs changes: add then remove in one frame cancels") {
    ComponentArray<Value> a = makeArray(2);
    a.add(5, Value{5});
    a.add(6, Value{6});
    a.remove(5);
    const auto ch = a.changes();
    CHECK(sorted(ch.added) == V{6});
    CHECK(ch.removed.empty());
    CHECK_FALSE(a.has(5));
}

TEST_CASE("ecs changes: remove then add is reported in both lists") {
    ComponentArray<Value> a = makeArray(3);
    a.remove(1);
    a.add(1, Value{100});
    auto ch = a.changes();
    CHECK(sorted(ch.removed) == V{1});
    CHECK(sorted(ch.added) == V{1});
    CHECK(ch.changed.empty());
    CHECK(std::as_const(a).get(std::as_const(a).entities()[0]).v == 0);

    // remove, add, remove: only `removed`
    a.remove(1);
    ch = a.changes();
    CHECK(sorted(ch.removed) == V{1});
    CHECK(ch.added.empty());

    a.clearChanges();
    CHECK(a.changes().empty());
    CHECK(a.size() == 2);
}

TEST_CASE("ecs changes: a component that a removal moves keeps its place in the lists") {
    ComponentArray<Value> a = makeArray(5); // dense index == entity id
    (void)a.get(4);                            // last element, changed
    a.add(5, Value{5});                     // added (dense index 5)
    a.remove(0);                            // 5 moves to index 0
    a.remove(1);                            // 4 moves to index 1
    CHECK(sorted(a.changes().changed) == V{4});
    CHECK(sorted(a.changes().added) == V{5});
    CHECK(sorted(a.changes().removed) == V{0, 1});

    // Each is still listed once.
    (void)a.get(4);
    (void)a.get(5);
    CHECK(sorted(a.changes().changed) == V{4});
    CHECK(a.changes().added.size() == 1);

    // Removing a moved, changed entity unlists it correctly .
    a.remove(4);
    CHECK(a.changes().changed.empty());
    a.clearChanges();
    (void)a.get(2);
    (void)a.get(3);
    CHECK(sorted(a.changes().changed) == V{2, 3});
    a.remove(2);
    CHECK(sorted(a.changes().changed) == V{3});
    a.clearChanges();
    (void)a.get(3);
    CHECK(sorted(a.changes().changed) == V{3});
}

TEST_CASE("ecs: after a removal every entity left still has its own component") {
    ComponentArray<Value> a = makeArray(3);
    a.remove(0);        // the last component moves to the front
    a.add(3, Value{3}); // and its old place is taken again, so a stale index stays inside the array
    const ComponentArray<Value>& c = a;
    CHECK(c.size() == 3);
    for (u32 i = 0; i < c.size(); ++i) CHECK(c.data()[i].v == static_cast<int>(c.entities()[i]));
    for (const EntityID e : {EntityID{1}, EntityID{2}, EntityID{3}}) {
        CAPTURE(e);
        const Value* found = c.tryGet(e);
        CHECK(found != nullptr);
        if (found) CHECK(found->v == static_cast<int>(e));
    }
}

TEST_CASE("ecs changes: randomised bookkeeping matches a reference model") {
    ComponentArray<Value> a;
    std::vector<int> present(64, 0), value(64, 0), changed(64, 0), added(64, 0), removed(64, 0);
    u32 seed = 12345;
    auto rnd = [&](u32 n) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) % n; };
    for (int step = 0; step < 4000; ++step) {
        const u32 e = rnd(64);
        switch (rnd(4)) {
        case 0:
            if (!present[e]) {
                a.add(e, Value{step});
                value[e] = step;
                present[e] = 1;
                added[e] = 1;
                changed[e] = 0; // an added entity is not listed as changed
            }
            break;
        case 1:
            if (present[e]) {
                a.remove(e);
                present[e] = 0;
                changed[e] = 0;
                if (added[e]) added[e] = 0; // cancels
                else removed[e] = 1;
            }
            break;
        case 2:
            if (present[e]) {
                a.get(e).v = step;
                value[e] = step;
                if (!added[e]) changed[e] = 1;
            }
            break;
        default:
            if (rnd(50) == 0) {
                a.clearChanges();
                std::fill(changed.begin(), changed.end(), 0);
                std::fill(added.begin(), added.end(), 0);
                std::fill(removed.begin(), removed.end(), 0);
            }
            break;
        }
        const auto ch = a.changes();
        std::vector<int> c(64, 0), ad(64, 0), rm(64, 0);
        for (EntityID x : ch.changed) { REQUIRE(c[x] == 0); c[x] = 1; }
        for (EntityID x : ch.added)   { REQUIRE(ad[x] == 0); ad[x] = 1; }
        for (EntityID x : ch.removed) { REQUIRE(rm[x] == 0); rm[x] = 1; }
        REQUIRE(c == changed);
        REQUIRE(ad == added);
        REQUIRE(rm == removed);
        for (EntityID x = 0; x < 64; ++x) {
            const Value* found = std::as_const(a).tryGet(x);
            REQUIRE((found != nullptr) == (present[x] != 0));
            if (found) REQUIRE(found->v == value[x]);
        }
    }
}

TEST_CASE("ecs: const access marks nothing, non-const getComponent marks") {
    ECS ecs;
    const EntityID e = ecs.createEntity();
    ecs.addComponent(e, TransformComponent{});
    ecs.endFrame();
    const ECS& c = ecs;
    (void)c.getComponent<TransformComponent>(e);
    (void)c.getArray<TransformComponent>().get(e);
    (void)c.hasComponent<TransformComponent>(e);
    CHECK(c.getArray<TransformComponent>().changes().empty());

    ecs.getComponent<TransformComponent>(e).local[3].x = 3.0f;
    CHECK(c.getArray<TransformComponent>().changes().changed.size() == 1);
    ecs.endFrame();
    CHECK(c.getArray<TransformComponent>().changes().empty());
}

TEST_CASE("ecs: an id beyond every added one has no component, and asking stores nothing") {
    ComponentArray<Value> a = makeArray(3);
    const ComponentArray<Value>& c = a;
    for (const EntityID absent : {EntityID{3}, EntityID{1000000}, INVALID_ENTITY}) {
        CHECK_FALSE(c.has(absent));
        CHECK(c.tryGet(absent) == nullptr);
        CHECK_THROWS_AS((void)c.get(absent), std::runtime_error);
        CHECK_THROWS_AS((void)a.get(absent), std::runtime_error);
        a.remove(absent);
    }
    CHECK(a.size() == 3);
    CHECK(a.changes().empty());
}

TEST_CASE("ecs: a component type nobody used is an empty array") {
    ECS ecs;
    const ECS& c = ecs;
    const auto& arr = c.getArray<MotionComponent>();
    CHECK(arr.size() == 0);
    CHECK(arr.changes().empty());
    CHECK_FALSE(c.hasComponent<MotionComponent>(0));
    CHECK_THROWS_AS((void)c.getComponent<MotionComponent>(0), std::runtime_error);
}

namespace {
template <typename T>
void checkArrayLife() {
    ECS ecs;
    const ECS& c = ecs;
    const EntityID a = ecs.createEntity(), b = ecs.createEntity();
    for (EntityID e : {a, b}) ecs.addComponent(e, T{});
    ecs.endFrame();
    CHECK(c.getArray<T>().changes().empty());
    ecs.destroyEntity(a);
    CHECK_FALSE(c.hasComponent<T>(a));
    CHECK(c.hasComponent<T>(b));
    CHECK(sorted(c.getArray<T>().changes().removed) == V{a});
    ecs.endFrame();
    CHECK(c.getArray<T>().changes().empty());
}
} // namespace

TEST_CASE("ecs: destroyEntity and endFrame reach the array of every component type") {
    checkArrayLife<TransformComponent>();
    checkArrayLife<HierarchyComponent>();
    checkArrayLife<MotionComponent>();
    checkArrayLife<MeshInstanceComponent>();
    checkArrayLife<MaterialComponent>();
    checkArrayLife<LightComponent>();
    checkArrayLife<ParticleEmitterComponent>();
    checkArrayLife<DecalComponent>();
}

TEST_CASE("ecs: destroyEntity records removals in every array, endFrame clears them") {
    ECS ecs;
    const EntityID a = ecs.createEntity();
    const EntityID b = ecs.createEntity();
    for (EntityID e : {a, b}) {
        ecs.addComponent(e, TransformComponent{});
        ecs.addComponent(e, MeshInstanceComponent{});
    }
    ecs.addComponent(a, MaterialComponent{}); // only `a` has it
    ecs.endFrame();

    ecs.destroyEntity(a);
    const ECS& c = ecs;
    CHECK(c.getArray<TransformComponent>().changes().removed.size() == 1);
    CHECK(c.getArray<MeshInstanceComponent>().changes().removed.size() == 1);
    CHECK(c.getArray<MaterialComponent>().changes().removed.size() == 1);
    CHECK(c.getArray<TransformComponent>().changes().removed[0] == a);

    ecs.destroyEntity(b);
    CHECK(c.getArray<TransformComponent>().changes().removed.size() == 2);
    CHECK(c.getArray<MaterialComponent>().changes().removed.size() == 1); // b had none

    ecs.endFrame();
    CHECK(c.getArray<TransformComponent>().changes().empty());
    CHECK(c.getArray<MeshInstanceComponent>().changes().empty());
    CHECK(c.getArray<MaterialComponent>().changes().empty());
}

TEST_CASE("ecs: a full scene extraction pass marks nothing (static scene = zero changes)") {
    GpuScene scene;
    const MeshData cube = ProceduralMeshes::generateCube(1.0f);
    const MeshHandle mesh = scene.uploadMesh(cube);
    scene.addMaterial(GPUMaterial{});

    ECS ecs;
    for (int i = 0; i < 20; ++i) {
        const EntityID e = ecs.createEntity();
        ecs.addComponent(e, TransformComponent{
            .local = Trs{.position = glm::vec3(static_cast<float>(i), 0, 0)}.matrix()});
        MeshInstanceComponent mi{};
        mi.meshHandle = mesh;
        mi.materialIndex = 0;
        mi.setVisible(true);
        ecs.addComponent(e, std::move(mi));
        if (i % 2) ecs.addComponent(e, MaterialComponent{});
        if (i % 5 == 0) {
            LightComponent lc{};
            lc.type = LightType::Point;
            ecs.addComponent(e, std::move(lc));
        }
    }
    ecs.endFrame();

    FrameScene frame;
    extractFrameScene(ecs, scene, frame);
    std::vector<GPULight> lights;
    extractLights(ecs, lights);

    CHECK(frame.instances.size() == 20);
    CHECK(lights.size() == 4);
    const ECS& c = ecs;
    CHECK(c.getArray<TransformComponent>().changes().empty());
    CHECK(c.getArray<MeshInstanceComponent>().changes().empty());
    CHECK(c.getArray<MaterialComponent>().changes().empty());
    CHECK(c.getArray<LightComponent>().changes().empty());

    // Negative control: a mutable read of the same components does mark them.
    const auto& xf = c.getArray<TransformComponent>();
    for (const EntityID e : xf.entities()) (void)ecs.getComponent<TransformComponent>(e);
    CHECK(xf.changes().changed.size() == 20);
}

TEST_CASE("ecs: destroyed ids are reused and a double destroy hands nothing out twice") {
    ECS ecs;
    const EntityID a = ecs.createEntity();
    const EntityID b = ecs.createEntity();
    ecs.destroyEntity(a);
    ecs.destroyEntity(a); // ignored
    CHECK(ecs.entityCount() == 1);
    const EntityID c = ecs.createEntity();
    CHECK(c == a); // reused
    const EntityID d = ecs.createEntity();
    CHECK(d != a);
    CHECK(d != b);
    CHECK(ecs.entityCount() == 3);
    // Steady churn does not grow the id space.
    EntityID maxId = 0;
    for (int i = 0; i < 1000; ++i) {
        ecs.destroyEntity(c == a && i % 2 ? d : c);
        const EntityID e = ecs.createEntity();
        maxId = std::max(maxId, e);
    }
    CHECK(maxId <= d);
}

static_assert(!std::is_copy_constructible_v<ECS> && !std::is_move_constructible_v<ECS>,
              "a function that takes a world by value would edit a copy");
static_assert(std::is_void_v<decltype(std::declval<ECS&>().addComponent(0, LightComponent{}))> &&
                  std::is_same_v<decltype(std::declval<ECS&>().getArray<LightComponent>()), const ComponentArray<LightComponent>&>,
              "only getComponent() gives a component to write: it alone lists the change");

TEST_CASE("rf.30.double_add: a second component of one type is refused and stores nothing") {
    ECS ecs;
    const EntityID a = ecs.createEntity(), b = ecs.createEntity();
    ecs.addComponent(a, LightComponent{.intensity = 1.0f});
    ecs.addComponent(b, LightComponent{.intensity = 2.0f});
    CHECK_THROWS_AS(ecs.addComponent(a, LightComponent{.intensity = 3.0f}), std::runtime_error);
    CHECK(std::as_const(ecs).getArray<LightComponent>().size() == 2u);
    CHECK(std::as_const(ecs).getComponent<LightComponent>(a).intensity == 1.0f);
}

TEST_CASE("rf.30.dead_id: a destroyed or never created id takes no component and no reference") {
    ECS ecs;
    const EntityID a = ecs.createEntity();
    const EntityRef first = ecs.ref(a);
    CHECK(ecs.alive(first));
    ecs.destroyEntity(a);
    CHECK_FALSE(ecs.alive(first));
    CHECK_THROWS_AS(ecs.addComponent(a, LightComponent{}), std::runtime_error);
    CHECK_THROWS_AS(ecs.addComponent(a + 1u, LightComponent{}), std::runtime_error);
    CHECK_THROWS_AS(ecs.addComponent(INVALID_ENTITY, LightComponent{}), std::runtime_error);
    CHECK_THROWS_AS((void)ecs.ref(a), std::runtime_error);
    CHECK_THROWS_AS((void)ecs.ref(a + 1u), std::runtime_error);
    const EntityID recycled = ecs.createEntity();
    REQUIRE(recycled == a);
    CHECK_FALSE(ecs.hasComponent<LightComponent>(recycled));
    CHECK(ecs.alive(ecs.ref(recycled)));
    CHECK_FALSE(ecs.alive(first));
    CHECK_FALSE(ECS{}.alive(first)); // in a world that never had the id
}

TEST_CASE("ecs: every short life of three ids matches a table of live ids") {
    // Each step creates an entity or destroys one of the ids 0..2; all sequences of up to eight steps.
    struct Life {
        EntityRef ref;
        EntityID  id;
        bool      alive;
    };
    constexpr u32 kSteps = 8, kActions = 4;
    u32 total = 1;
    for (u32 s = 0; s < kSteps; ++s) total *= kActions;
    for (u32 sequence = 0; sequence < total; ++sequence) {
        ECS ecs;
        std::vector<Life> lives;
        std::vector<EntityID> freed; // the last one destroyed is handed out first
        EntityID neverUsed = 0;
        u32 newest = 0, live = 0;
        bool same = true;
        for (u32 s = 0, code = sequence; s < kSteps; ++s, code /= kActions) {
            if (code % kActions == kActions - 1) {
                const EntityID expected = freed.empty() ? neverUsed++ : freed.back();
                if (!freed.empty()) freed.pop_back();
                const EntityID id = ecs.createEntity();
                same = same && id == expected && ecs.incarnation(id) > newest;
                newest = ecs.incarnation(id);
                lives.push_back({ecs.ref(id), id, true});
                ++live;
            } else {
                const EntityID id = code % kActions;
                ecs.destroyEntity(id);
                for (Life& l : lives) {
                    if (l.id != id || !l.alive) continue;
                    l.alive = false;
                    freed.push_back(id);
                    --live;
                    same = same && ecs.incarnation(id) == 0;
                }
            }
            same = same && ecs.entityCount() == live;
            for (const Life& l : lives) same = same && ecs.alive(l.ref) == l.alive;
        }
        REQUIRE_MESSAGE(same, "sequence " << sequence);
    }
}
