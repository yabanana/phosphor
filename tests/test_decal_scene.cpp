#include <doctest/doctest.h>

#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace phosphor;

// F16 ticket 36: registration check.  The decal table source must be part of phosphor_core and the shared maths header must exist.
TEST_CASE("36 decal_scene.cpp is in the phosphor_core list and decal_math.h exists") {
    const std::string root = PHOSPHOR_SOURCE_DIR;
    std::ifstream cmake(root + "/CMakeLists.txt");
    REQUIRE(cmake.good());
    std::stringstream text;
    text << cmake.rdbuf();
    CHECK(text.str().find("src/renderer/decal_scene.cpp") != std::string::npos);
    std::ifstream header(root + "/src/renderer/decal_math.h");
    CHECK(header.good());
}

namespace {

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

// A decal with an integer translation and unit scale: its inverse is exact in float, so expected rows can be built by hand.
EntityID createTransformed(ECS& ecs, const glm::vec3& position, const glm::quat& rotation, const glm::vec3& scale) {
    const EntityID e = ecs.createEntity();
    TransformComponent t;
    t.position = position;
    t.rotation = rotation;
    t.scale = scale;
    t.updateMatrix();
    ecs.addComponent(e, TransformComponent(t));
    return e;
}

DecalComponent makeComponent(i32 sortOrder, u32 marker) {
    DecalComponent d;
    d.sortOrder = sortOrder;
    d.baseColorTexIndex = marker;
    d.normalTexIndex = marker + 1000;
    d.ormTexIndex = marker + 2000;
    d.emissiveTexIndex = marker + 3000;
    d.baseColorFactor = glm::vec4(0.1f * float(marker % 7), 0.2f, 0.3f, 0.4f);
    d.emissiveFactor = glm::vec3(0.5f, 0.25f, float(marker % 5));
    d.roughness = 0.125f * float(marker % 8);
    d.metallic = 0.5f;
    d.occlusion = 0.75f;
    d.normalScale = 1.5f;
    d.opacity = 0.875f;
    d.channels = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_NORMAL;
    return d;
}

// The row of a translation-only decal, built by hand (worldToDecal = identity rows with offset -position).
GPUDecal expectedRow(const glm::vec3& position, const DecalComponent& d) {
    GPUDecal g{};
    g.worldToDecal[0] = 1.0f;
    g.worldToDecal[3] = -position.x;
    g.worldToDecal[5] = 1.0f;
    g.worldToDecal[7] = -position.y;
    g.worldToDecal[10] = 1.0f;
    g.worldToDecal[11] = -position.z;
    g.baseColor[0] = d.baseColorFactor.r;
    g.baseColor[1] = d.baseColorFactor.g;
    g.baseColor[2] = d.baseColorFactor.b;
    g.baseColor[3] = d.baseColorFactor.a;
    g.emissive[0] = d.emissiveFactor.x;
    g.emissive[1] = d.emissiveFactor.y;
    g.emissive[2] = d.emissiveFactor.z;
    g.opacity = d.opacity;
    g.normalScale = d.normalScale;
    g.roughness = d.roughness;
    g.metallic = d.metallic;
    g.occlusion = d.occlusion;
    g.baseColorTex = d.baseColorTexIndex;
    g.normalTex = d.normalTexIndex;
    g.ormTex = d.ormTexIndex;
    g.emissiveTex = d.emissiveTexIndex;
    g.flags = d.channels;
    g.instanceSlot = 0xFFFFFFFFu;
    return g;
}

bool sameBytes(const std::vector<GPUDecal>& a, const std::vector<GPUDecal>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(GPUDecal)) == 0);
}

} // namespace

TEST_CASE("36 item 1: the rows do not depend on the order of the decal components") {
    const std::array<i32, 16> sortOrders = {3, 1, 1, 0, 2, 2, 0, 1, 3, 0, 1, 2, 3, 0, 1, 2};
    std::vector<std::vector<u32>> orders;
    std::vector<u32> forward(16);
    std::iota(forward.begin(), forward.end(), 0u);
    orders.push_back(forward);
    orders.emplace_back(forward.rbegin(), forward.rend());
    for (u32 seed = 1; seed <= 5; ++seed) {
        std::vector<u32> shuffled = forward;
        std::mt19937 rng(seed);
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        orders.push_back(shuffled);
    }
    REQUIRE(orders.size() == 7);

    // Entity ids are fixed (created first, in index order); only the order of the component insertion changes.
    std::vector<GPUDecal> reference;
    for (size_t o = 0; o < orders.size(); ++o) {
        ECS ecs;
        std::array<EntityID, 16> entity{};
        for (u32 i = 0; i < 16; ++i)
            entity[i] = createTransformed(ecs, glm::vec3(float(i), 0.0f, 0.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f));
        for (u32 i : orders[o]) ecs.addComponent(entity[i], makeComponent(sortOrders[i], i));
        SceneStore store;
        DecalTable table;
        extractDecals(ecs, store, table);
        REQUIRE(table.rows.size() == 16);
        CHECK(table.dropped == 0);
        CHECK(table.rejected == 0);
        // Ascending (sort order, entity id); the marker is the creation index, which equals the entity order.
        std::vector<u32> expected(16);
        std::iota(expected.begin(), expected.end(), 0u);
        std::stable_sort(expected.begin(), expected.end(), [&](u32 a, u32 b) { return sortOrders[a] < sortOrders[b]; });
        for (u32 r = 0; r < 16; ++r) CHECK(table.rows[r].baseColorTex == expected[r]);
        if (o == 0)
            reference = table.rows;
        else
            CHECK(sameBytes(reference, table.rows));
    }
}

TEST_CASE("36 item 2: capacity, the 64 smallest keys, no reallocation once warm") {
    SceneStore store;
    SUBCASE("70 decals keep 64 rows and drop 6") {
        ECS ecs;
        std::vector<i32> orders(70);
        std::mt19937 rng = seededRng(3);
        for (u32 i = 0; i < 70; ++i) orders[i] = i32(rng() % 20) - 10;
        std::vector<EntityID> entity;
        for (u32 i = 0; i < 70; ++i) {
            entity.push_back(createTransformed(ecs, glm::vec3(float(i), 1.0f, -2.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f)));
            ecs.addComponent(entity.back(), makeComponent(orders[i], i));
        }
        DecalTable table;
        extractDecals(ecs, store, table);
        CHECK(table.rows.size() == 64);
        CHECK(table.dropped == 6);
        CHECK(table.rejected == 0);
        std::vector<u32> idx(70);
        std::iota(idx.begin(), idx.end(), 0u);
        std::sort(idx.begin(), idx.end(), [&](u32 a, u32 b) { return orders[a] != orders[b] ? orders[a] < orders[b] : entity[a] < entity[b]; });
        for (u32 r = 0; r < 64; ++r) CHECK(table.rows[r].baseColorTex == idx[r]);
    }
    SUBCASE("no decal gives an empty table") {
        ECS ecs;
        DecalTable table;
        table.dropped = 5;
        table.rejected = 5;
        extractDecals(ecs, store, table);
        CHECK(table.rows.empty());
        CHECK(table.dropped == 0);
        CHECK(table.rejected == 0);
    }
    SUBCASE("1000 decals against a full sort") {
        ECS ecs;
        std::mt19937 rng = seededRng(2);
        struct Spec {
            EntityID entity;
            i32 order;
            glm::vec3 position;
            DecalComponent comp;
        };
        std::vector<Spec> specs;
        for (u32 i = 0; i < 1000; ++i) {
            const i32 order = i32(rng() % 17) - 8;
            const glm::vec3 position(float(i % 50), float(i) / 50.0f - float(i % 50) / 50.0f, -3.0f);
            const EntityID e = createTransformed(ecs, position, glm::quat(1, 0, 0, 0), glm::vec3(1.0f));
            DecalComponent comp = makeComponent(order, i);
            ecs.addComponent(e, DecalComponent(comp));
            specs.push_back({e, order, position, comp});
        }
        std::vector<Spec> sorted = specs;
        std::sort(sorted.begin(), sorted.end(), [](const Spec& a, const Spec& b) { return a.order != b.order ? a.order < b.order : a.entity < b.entity; });
        std::vector<GPUDecal> expected(64);
        for (u32 r = 0; r < 64; ++r) expected[r] = expectedRow(sorted[r].position, sorted[r].comp);

        DecalTable table;
        extractDecals(ecs, store, table); // warm-up
        CHECK(sameBytes(expected, table.rows));
        CHECK(table.dropped == 936);
        const GPUDecal* data = table.rows.data();
        const size_t capacity = table.rows.capacity();
        for (u32 k = 0; k < 3; ++k) {
            extractDecals(ecs, store, table);
            CHECK(table.rows.data() == data);
            CHECK(table.rows.capacity() == capacity);
            CHECK(sameBytes(expected, table.rows));
            CHECK(table.dropped == 936);
        }
    }
}

TEST_CASE("36 item 3: rejected decals are counted and never written") {
    ECS ecs;
    SceneStore store;
    // A valid one, so the table is not trivially empty.
    const EntityID good = createTransformed(ecs, glm::vec3(0.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f));
    ecs.addComponent(good, makeComponent(0, 100));
    // Hierarchy child.
    const EntityID parent = createTransformed(ecs, glm::vec3(0.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f));
    const EntityID child = createTransformed(ecs, glm::vec3(1.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f));
    ecs.addComponent(child, HierarchyComponent{ecs.ref(parent)});
    ecs.addComponent(child, makeComponent(0, 1));
    // Motion root.
    const EntityID moving = createTransformed(ecs, glm::vec3(2.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f));
    ecs.addComponent(moving, MotionComponent{});
    ecs.addComponent(moving, makeComponent(0, 2));
    // Zero scale on one axis.
    const EntityID flat = createTransformed(ecs, glm::vec3(3.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f, 0.0f, 1.0f));
    ecs.addComponent(flat, makeComponent(0, 3));
    // attachedTo set.
    const EntityID attached = createTransformed(ecs, glm::vec3(4.0f), glm::quat(1, 0, 0, 0), glm::vec3(1.0f));
    DecalComponent att = makeComponent(0, 4);
    att.attachedTo = ecs.ref(parent);
    ecs.addComponent(attached, DecalComponent(att));

    DecalTable table;
    extractDecals(ecs, store, table);
    CHECK(table.rejected == 4);
    CHECK(table.dropped == 0);
    REQUIRE(table.rows.size() == 1);
    CHECK(table.rows[0].baseColorTex == 100);
    // Counted every frame (the warning, not the count, is once per entity and reason).
    extractDecals(ecs, store, table);
    CHECK(table.rejected == 4);
    CHECK(table.rows.size() == 1);
}

TEST_CASE("36 item 8: determinism, written bytes and the frozen words") {
    ECS ecs;
    SceneStore store;
    std::mt19937 rng = seededRng(8);
    for (u32 i = 0; i < 20; ++i) {
        const glm::quat rot = glm::normalize(glm::quat(float(rng() % 100) / 50.0f - 1.0f, 0.3f, 0.2f * float(i), 0.1f));
        const EntityID e = createTransformed(ecs, glm::vec3(float(i) * 0.7f - 5.0f, 0.5f, 1.0f), rot, glm::vec3(0.5f + 0.1f * float(i), 1.0f, 2.0f));
        DecalComponent d = makeComponent(i32(i % 4), i);
        if (i == 3) d.channels = 0xFFFFu; // out-of-range bits must not reach DECAL_FLAG_ATTACHED
        ecs.addComponent(e, DecalComponent(d));
    }
    DecalTable a, b;
    extractDecals(ecs, store, a);
    extractDecals(ecs, store, b);
    REQUIRE(a.rows.size() == 20);
    CHECK(sameBytes(a.rows, b.rows));
    bool sawMasked = false;
    for (const GPUDecal& row : a.rows) {
        CHECK(row.reserved[0] == 0);
        CHECK(row.reserved[1] == 0);
        u8 raw[8];
        std::memcpy(raw, &row.reserved[0], 8);
        for (u8 byte : raw) CHECK(byte == 0); // bytes 96..103
        CHECK(row.instanceSlot == 0xFFFFFFFFu);
        CHECK((row.flags & DECAL_FLAG_ATTACHED) == 0);
        if (row.baseColorTex == 3) {
            sawMasked = true;
            CHECK(row.flags == (DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_NORMAL | DECAL_CHANNEL_ROUGHNESS | DECAL_CHANNEL_METALLIC |
                                DECAL_CHANNEL_OCCLUSION | DECAL_CHANNEL_EMISSION));
        }
    }
    CHECK(sawMasked);
    CHECK(sizeof(GPUDecal) == 128);
}

TEST_CASE("36: rows invert the entity matrix (rotation, scale, mirror) and keep the component content") {
    ECS ecs;
    SceneStore store;
    const glm::quat rot = glm::angleAxis(0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, 3.0f)));
    const EntityID e = createTransformed(ecs, glm::vec3(1.0f, -2.0f, 3.0f), rot, glm::vec3(2.0f, -0.5f, 3.0f));
    const DecalComponent comp = makeComponent(0, 42);
    ecs.addComponent(e, DecalComponent(comp));
    DecalTable table;
    extractDecals(ecs, store, table);
    REQUIRE(table.rows.size() == 1);
    const GPUDecal& row = table.rows[0];
    const glm::dmat4 world(ecs.getComponent<TransformComponent>(e).worldMatrix);
    const glm::dmat4 inverse = glm::inverse(world);
    for (u32 r = 0; r < 3; ++r)
        for (u32 c = 0; c < 4; ++c) CHECK(std::abs(double(row.worldToDecal[r * 4 + c]) - inverse[c][r]) < 1e-5);
    const GPUDecal ref = expectedRow(glm::vec3(0.0f), comp);
    CHECK(std::memcmp(&row.baseColor, &ref.baseColor, sizeof(row.baseColor)) == 0);
    CHECK(row.opacity == ref.opacity);
    CHECK(row.normalScale == ref.normalScale);
    CHECK(row.baseColorTex == 42);
    CHECK(row.ormTex == 2042);
    CHECK(row.flags == comp.channels);
    CHECK(DecalComponent{}.channels == DECAL_CHANNEL_BASE_COLOR);
}

// F16 ticket 37: the words of one frame slot's tile-mask buffer (the values of the ticket).
TEST_CASE("F16 37: decalMaskWords") {
    CHECK(decalMaskWords(1280, 720) == 7200);
    CHECK(decalMaskWords(1920, 1080) == 16320);
    CHECK(decalMaskWords(1, 1) == 2);
    CHECK(decalMaskWords(1281, 721) == 7452); // 81 x 46 x 2
    CHECK(decalMaskWords(960, 540) == 4080);
    static_assert(decalMaskWords(1280, 720) == 7200, "constexpr");
}
