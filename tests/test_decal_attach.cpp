// F16 ticket 41 (engine side): decals attached to instances ("Decal rows"), the slot filter of the hook and the overlap order.  Portable
// doctests, no GPU.  Every expected literal is typed from the ticket or the brief (.scratch/f16/briefs/41.md), never produced by the code
// under test.
#include "null_texture_manager.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/scene_store.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/decal_validation.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

// ---- helpers --------------------------------------------------------------------------------------------------------------------

DecalMat4 matrixOf(const glm::mat4& m) {
    DecalMat4 out{};
    std::memcpy(out.m, glm::value_ptr(m), sizeof(out.m));
    return out;
}

// T * R * S with a random unit quaternion, per-axis scale magnitudes in [scaleLo, scaleHi] (random sign when `signs`) and a translation in
// [-range, range]^3.
glm::mat4 randomTrs(std::mt19937& rng, float scaleLo, float scaleHi, float range, bool signs) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale(scaleLo, scaleHi);
    std::uniform_real_distribution<float> shift(-range, range);
    std::bernoulli_distribution flip(0.5);
    glm::quat q(normal(rng), normal(rng), normal(rng), normal(rng));
    q = glm::normalize(q);
    glm::vec3 s(scale(rng), scale(rng), scale(rng));
    if (signs)
        for (int axis = 0; axis < 3; ++axis)
            if (flip(rng)) s[axis] = -s[axis];
    const glm::vec3 t(shift(rng), shift(rng), shift(rng));
    return glm::translate(glm::mat4(1.0f), t) * glm::mat4_cast(q) * glm::scale(glm::mat4(1.0f), s);
}

DecalAffine affineOfRows(const DecalMat4& m) {
    const DecalRows rows = decalWorldToLocalRows(m);
    DecalAffine out{};
    for (u32 k = 0; k < 12u; ++k) out.r[k] = rows.rows[k];
    out.det = static_cast<float>(rows.det);
    return out;
}

glm::dvec3 applyRows(const float* r, const glm::dvec3& p) {
    return {static_cast<double>(r[0]) * p.x + static_cast<double>(r[1]) * p.y + static_cast<double>(r[2]) * p.z + static_cast<double>(r[3]),
            static_cast<double>(r[4]) * p.x + static_cast<double>(r[5]) * p.y + static_cast<double>(r[6]) * p.z + static_cast<double>(r[7]),
            static_cast<double>(r[8]) * p.x + static_cast<double>(r[9]) * p.y + static_cast<double>(r[10]) * p.z + static_cast<double>(r[11])};
}

bool within(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance * std::max(1.0, std::fabs(b)); }

bool sameMask(DecalMaskPair a, u32 lo, u32 hi) { return a.lo == lo && a.hi == hi; }

GPUDecal freeRow() {
    GPUDecal r{};
    r.worldToDecal[0] = 1.0f;
    r.worldToDecal[5] = 1.0f;
    r.worldToDecal[10] = 1.0f;
    r.baseColorTex = INVALID_TEXTURE_INDEX;
    r.normalTex = INVALID_TEXTURE_INDEX;
    r.ormTex = INVALID_TEXTURE_INDEX;
    r.emissiveTex = INVALID_TEXTURE_INDEX;
    r.opacity = 1.0f;
    r.baseColor[3] = 1.0f;
    r.flags = DECAL_CHANNEL_BASE_COLOR;
    r.instanceSlot = 0xFFFFFFFFu;
    return r;
}

// The test's own formulation of the slot filter (no shared code with decalSlotMask).
DecalMaskPair referenceSlotMask(const std::array<GPUDecal, DECAL_MAX>& rows, u32 count, DecalMaskPair mask, u32 slot, bool slotTest) {
    if (!slotTest) return mask;
    const u32 n = std::min<u32>(count, DECAL_MAX);
    for (u32 i = 0; i < n; ++i) {
        const bool foreign = (rows[i].flags & DECAL_FLAG_ATTACHED) != 0u && rows[i].instanceSlot != slot;
        if (!foreign) continue;
        if (i < 32u)
            mask.lo &= ~(1u << i);
        else
            mask.hi &= ~(1u << (i - 32u));
    }
    return mask;
}

// A bench set up on a CPU scene, its decal table extracted as the engine does (the helper of tests/test_decal_overflow.cpp).
struct Rig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    DecalValidation          bench;
    DecalTable               table;

    explicit Rig(const std::string& name) : bench(name) {
        bench.setup(ecs, scene, textures);
        resync();
    }
    void resync() {
        store.sync(ecs, scene);
        extractDecals(ecs, store, table);
    }
    void update(u32 calls) {
        for (u32 i = 0; i < calls; ++i) {
            bench.update(1.0f / 60.0f, ecs);
            resync();
        }
    }
};

} // namespace

// ---- T1 (red): maths --------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T1: decalInverseAffine agrees with the double inverse and decalComposeRows is the composition") {
    const u32 seed = 41;
    std::mt19937 rng(seed);
    u32 badRows = 0, badDet = 0, badCompose = 0;
    for (u32 n = 0; n < 2000u; ++n) {
        const DecalMat4 m = matrixOf(randomTrs(rng, 0.2f, 3.0f, 10.0f, true));
        const DecalAffine got = decalInverseAffine(m);
        const DecalRows ref = decalWorldToLocalRows(m);
        for (u32 k = 0; k < 12u; ++k)
            if (!within(static_cast<double>(got.r[k]), static_cast<double>(ref.rows[k]), 2e-5)) ++badRows;
        if (std::fabs(static_cast<double>(got.det) - ref.det) > 1e-5 * std::fabs(ref.det)) ++badDet;
    }
    CHECK(badRows == 0u);
    CHECK(badDet == 0u);

    // A zero scale on one axis: det == 0 and twelve 0.0f.
    for (int axis = 0; axis < 3; ++axis) {
        glm::vec3 s(1.5f, 0.7f, 2.0f);
        s[axis] = 0.0f;
        const glm::mat4 flat = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)) *
                               glm::mat4_cast(glm::angleAxis(0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, 0.5f)))) * glm::scale(glm::mat4(1.0f), s);
        const DecalAffine got = decalInverseAffine(matrixOf(flat));
        CHECK(got.det == 0.0f);
        u32 nonZero = 0;
        for (u32 k = 0; k < 12u; ++k) nonZero += got.r[k] == 0.0f ? 0u : 1u;
        CHECK(nonZero == 0u);
    }

    // decalComposeRows(L, I)(P) == L(I(P)); the control: the other order differs.
    double worstControl = 0.0;
    for (u32 n = 0; n < 500u; ++n) {
        const DecalAffine local = affineOfRows(matrixOf(randomTrs(rng, 0.5f, 2.0f, 3.0f, true)));
        const DecalAffine inverse = affineOfRows(matrixOf(randomTrs(rng, 0.5f, 2.0f, 3.0f, true)));
        const DecalAffine composed = decalComposeRows(local, inverse);
        const DecalAffine swapped = decalComposeRows(inverse, local);
        std::uniform_real_distribution<double> coordinate(-5.0, 5.0);
        for (u32 k = 0; k < 8u; ++k) {
            const glm::dvec3 p(coordinate(rng), coordinate(rng), coordinate(rng));
            const glm::dvec3 expected = applyRows(local.r, applyRows(inverse.r, p));
            const glm::dvec3 got = applyRows(composed.r, p);
            if (!within(got.x, expected.x, 1e-5) || !within(got.y, expected.y, 1e-5) || !within(got.z, expected.z, 1e-5)) ++badCompose;
        }
        for (u32 k = 0; k < 12u; ++k)
            worstControl = std::max(worstControl, static_cast<double>(std::fabs(composed.r[k] - swapped.r[k])));
    }
    CHECK(badCompose == 0u);
    CHECK(worstControl > 1e-3);
}

// ---- T2 (red): decalResolveRow ------------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T2: decalResolveRow composes the instance world matrix and rejects an invalid or singular instance") {
    const u32 seed = 42;
    std::mt19937 rng(seed);
    u32 bad = 0, badWords = 0, badRejected = 0;
    for (u32 n = 0; n < 200u; ++n) {
        const glm::mat4 world = randomTrs(rng, 0.6f, 1.8f, 2.0f, true);
        const glm::mat4 box = randomTrs(rng, 0.6f, 1.8f, 2.0f, true);
        GPUInstance instance{};
        std::memcpy(instance.modelMatrix, glm::value_ptr(world), sizeof(instance.modelMatrix));
        instance.flags = INSTANCE_FLAG_VALID;
        GPUDecal row = freeRow();
        const DecalRows local = decalWorldToLocalRows(matrixOf(box));
        std::memcpy(row.worldToDecal, local.rows, sizeof(row.worldToDecal));
        row.flags = DECAL_CHANNEL_BASE_COLOR | DECAL_FLAG_ATTACHED;
        row.instanceSlot = 3u;
        row.opacity = 0.75f;
        row.baseColor[0] = 0.25f;
        const DecalResolvedRow out = decalResolveRow(row, instance);
        if (out.rejected != 0u) ++badRejected;
        const std::array<glm::dvec3, 3> cs = {glm::dvec3(0.0), glm::dvec3(0.5, 0.5, 0.5), glm::dvec3(-0.5, 0.5, -0.5)};
        for (const glm::dvec3& c : cs) {
            const glm::dvec4 p = glm::dmat4(world) * glm::dmat4(box) * glm::dvec4(c, 1.0);
            const DecalVec3 q = decalLocal(out.row, DecalVec3{static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)});
            if (std::fabs(static_cast<double>(q.x) - c.x) > 1e-5 || std::fabs(static_cast<double>(q.y) - c.y) > 1e-5 ||
                std::fabs(static_cast<double>(q.z) - c.z) > 1e-5)
                ++bad;
        }
        if (std::memcmp(reinterpret_cast<const char*>(&out.row) + 48, reinterpret_cast<const char*>(&row) + 48, 80) != 0) ++badWords;
    }
    CHECK(badRejected == 0u);
    CHECK(bad == 0u);
    CHECK(badWords == 0u);

    // Rejections: the VALID flag cleared, a zero scale.
    GPUDecal row = freeRow();
    const DecalRows local = decalWorldToLocalRows(matrixOf(glm::scale(glm::mat4(1.0f), glm::vec3(2.0f))));
    std::memcpy(row.worldToDecal, local.rows, sizeof(row.worldToDecal));
    row.flags = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_FLAG_ATTACHED;
    row.instanceSlot = 1u;
    GPUInstance good{};
    const glm::mat4 identity(1.0f);
    std::memcpy(good.modelMatrix, glm::value_ptr(identity), sizeof(good.modelMatrix));
    good.flags = INSTANCE_FLAG_VALID;
    GPUInstance invalid = good;
    invalid.flags = 0u;
    GPUInstance singular = good;
    const glm::mat4 flat = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f, 0.0f, 1.0f));
    std::memcpy(singular.modelMatrix, glm::value_ptr(flat), sizeof(singular.modelMatrix));
    for (const GPUInstance* instance : {&invalid, &singular}) {
        const DecalResolvedRow out = decalResolveRow(row, *instance);
        CHECK(out.rejected == 1u);
        CHECK(row.flags == 261u);
        CHECK(out.row.flags == 256u);
        CHECK(std::memcmp(out.row.worldToDecal, row.worldToDecal, sizeof(row.worldToDecal)) == 0);
    }
    // Control: the valid identity instance keeps the channels.
    const DecalResolvedRow kept = decalResolveRow(row, good);
    CHECK(kept.rejected == 0u);
    CHECK(kept.row.flags == 261u);
}

// ---- T3 (red): decalSlotMask --------------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T3: decalSlotMask removes the attached rows of other slots and nothing else") {
    std::array<GPUDecal, DECAL_MAX> rows{};
    rows.fill(freeRow());
    rows[0].flags = DECAL_CHANNEL_BASE_COLOR | DECAL_FLAG_ATTACHED;
    rows[0].instanceSlot = 5u;
    rows[2].flags = DECAL_CHANNEL_BASE_COLOR | DECAL_FLAG_ATTACHED;
    rows[2].instanceSlot = 9u;
    const DecalMaskPair all{0b111u, 0u};
    CHECK(sameMask(decalSlotMask(rows.data(), 3, all, 5u, true), 0b011u, 0u));
    CHECK(sameMask(decalSlotMask(rows.data(), 3, all, 9u, true), 0b110u, 0u));
    CHECK(sameMask(decalSlotMask(rows.data(), 3, all, 7u, true), 0b010u, 0u));
    for (const u32 slot : {5u, 9u, 7u}) CHECK(sameMask(decalSlotMask(rows.data(), 3, all, slot, false), 0b111u, 0u));

    // A high-word row.
    std::array<GPUDecal, DECAL_MAX> high{};
    high.fill(freeRow());
    high[40].flags = DECAL_CHANNEL_BASE_COLOR | DECAL_FLAG_ATTACHED;
    high[40].instanceSlot = 5u;
    const DecalMaskPair bit40{0u, 1u << 8};
    CHECK(sameMask(decalSlotMask(high.data(), 64, bit40, 7u, true), 0u, 0u));
    CHECK(sameMask(decalSlotMask(high.data(), 64, bit40, 5u, true), 0u, 1u << 8));

    // A bit at the bound is never visited and stays.
    const DecalMaskPair atBound{0b100u, 0u};
    CHECK(sameMask(decalSlotMask(rows.data(), 2, atBound, 7u, true), 0b100u, 0u));

    // Random equivalence with the test's own filter, and with the application of a copy whose foreign rows lost their channels.
    const u32 seed = 41;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<u32> countOf(0u, DECAL_MAX), slotOf(0u, 3u), word(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> unit(0.05f, 1.0f), offset(-1.0f, 1.0f);
    std::bernoulli_distribution half(0.5);
    const DecalVec3 p{0.25f, -0.5f, 1.0f};
    u32 maskMismatch = 0, applyMismatch = 0, applied = 0;
    for (u32 n = 0; n < 10000u; ++n) {
        std::array<GPUDecal, DECAL_MAX> r{};
        for (u32 i = 0; i < DECAL_MAX; ++i) {
            r[i] = freeRow();
            r[i].worldToDecal[3] = -(p.x + offset(rng));
            r[i].worldToDecal[7] = -(p.y + offset(rng));
            r[i].worldToDecal[11] = -(p.z + offset(rng));
            r[i].opacity = unit(rng);
            r[i].baseColor[0] = unit(rng);
            r[i].baseColor[1] = unit(rng);
            r[i].baseColor[2] = unit(rng);
            if (half(rng)) {
                r[i].flags |= DECAL_FLAG_ATTACHED;
                r[i].instanceSlot = slotOf(rng);
            }
        }
        const u32 count = countOf(rng);
        const DecalMaskPair mask{word(rng), word(rng)};
        const u32 slot = slotOf(rng);
        const DecalMaskPair filtered = decalSlotMask(r.data(), count, mask, slot, true);
        const DecalMaskPair expected = referenceSlotMask(r, count, mask, slot, true);
        if (filtered.lo != expected.lo || filtered.hi != expected.hi) ++maskMismatch;

        std::array<GPUDecal, DECAL_MAX> copy = r;
        for (u32 i = 0; i < DECAL_MAX; ++i)
            if ((copy[i].flags & DECAL_FLAG_ATTACHED) != 0u && copy[i].instanceSlot != slot) copy[i].flags &= ~63u;
        const DecalSurface grey{0.5f, 0.5f, 0.5f, 0.8f, 0.0f, 1.0f};
        const DecalApplyResult a = decalApplyConstant(r.data(), count, filtered, p, grey, true);
        const DecalApplyResult b = decalApplyConstant(copy.data(), count, mask, p, grey, true);
        applied += a.applied;
        if (std::memcmp(&a.surface, &b.surface, sizeof(DecalSurface)) != 0 || a.applied != b.applied || a.key != b.key) ++applyMismatch;
    }
    CHECK(maskMismatch == 0u);
    CHECK(applyMismatch == 0u);
    CHECK(applied > 0u); // the equivalence is not vacuous
}

// ---- T4 (red): names ----------------------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T4: the decal bench lists 54 names, the eighteen of ticket 41 last") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 54);
    const std::array<std::string_view, 18> typed = {"decal-attached",       "decal-attached-hier",     "decal-attached-mirrored",
                                                    "decal-attached-away",  "decal-attached-unlit",    "decal-attached-away-unlit",
                                                    "decal-attached-orphan", "decal-attached-orphan-reuse", "decal-order",
                                                    "decal-order-o0",       "decal-order-o1",          "decal-order-o2",
                                                    "decal-order-o3",       "decal-order-o4",          "decal-order-o5",
                                                    "decal-order-o6",       "decal-order-swapped",     "decal-order-away"};
    for (size_t k = 0; k < typed.size(); ++k) {
        const std::string text(typed[k]);
        CAPTURE(text);
        CHECK(names[36 + k] == typed[k]);
        CHECK(DecalValidation::validScenario(text));
    }
    CHECK(DecalValidation::validScenario("cost-decals/attached=1"));
    for (const char* bad : {"cost-decals/attached=0", "cost-decals/attached=1/bg=1", "cost-decals/tex=1/attached=1", "decal-attached/bg=1",
                            "decal-attached/attached=1", "decal-order-o7", "decal-attached-x"}) {
        const std::string text(bad);
        CAPTURE(text);
        CHECK_FALSE(DecalValidation::validScenario(text));
    }
    CHECK(DecalValidation::environmentRadiance("cost-decals/attached=1") == 0.5f);
}

// ---- T5 (red): the attached row through the real store --------------------------------------------------------------------------

TEST_CASE("F16 41 T5: an attached decal becomes an attached row with the slot of its instance") {
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    const MeshData plane = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
    const u32 mesh = scene.uploadMesh(plane.positions, plane.normals, plane.tangents, plane.uvs, plane.indices);
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 material = scene.addMaterial(placeholder, MaterialDescription{}, "attach-test", MaterialSupportReport{});

    const EntityID instance = ecs.createEntity();
    TransformComponent instanceTransform;
    instanceTransform.updateMatrix();
    ecs.addComponent(instance, TransformComponent(instanceTransform));
    MeshInstanceComponent mi;
    mi.meshHandle = mesh;
    mi.materialIndex = material;
    mi.setVisible(true);
    mi.setCastsShadows(true);
    mi.setStatic(true);
    ecs.addComponent(instance, MeshInstanceComponent(mi));

    const EntityID decal = ecs.createEntity();
    TransformComponent decalTransform;
    decalTransform.position = glm::vec3(0.0f);
    decalTransform.scale = glm::vec3(0.8f, 0.8f, 0.5f);
    decalTransform.updateMatrix();
    ecs.addComponent(decal, TransformComponent(decalTransform));
    DecalComponent component;
    component.channels = DECAL_CHANNEL_BASE_COLOR;
    attachDecal(component, ecs, instance);
    ecs.addComponent(decal, DecalComponent(component));

    store.sync(ecs, scene);
    DecalTable table;
    extractDecals(ecs, store, table);
    REQUIRE(table.rows.size() == 1);
    CHECK(table.attached == 1u);
    CHECK(table.rejected == 0u);
    CHECK(table.rows[0].flags == 257u);
    CHECK(table.rows[0].instanceSlot == store.slotOf(instance));
    const std::array<float, 12> typed = {1.25f, 0.0f, 0.0f, 0.0f, 0.0f, 1.25f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f};
    for (size_t k = 0; k < typed.size(); ++k) {
        CAPTURE(k);
        CHECK(table.rows[0].worldToDecal[k] == typed[k]);
    }

    // Through the bench.
    const Rig rig("decal-attached");
    REQUIRE(rig.table.rows.size() == 1);
    CHECK(rig.table.attached == 1u);
    CHECK(rig.table.rows[0].flags == 257u);
    CHECK(rig.table.rows[0].instanceSlot == rig.store.slotOf(rig.bench.attachTarget()));
    const Rig away("decal-attached-away");
    REQUIRE(away.table.rows.size() == 1);
    const std::array<float, 4> row2 = {0.0f, 0.0f, 2.0f, 100.0f};
    for (size_t k = 0; k < row2.size(); ++k) {
        CAPTURE(k);
        CHECK(away.table.rows[0].worldToDecal[8 + k] == row2[k]);
    }
}
