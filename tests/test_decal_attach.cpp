// F16 ticket 41 (engine side): decals attached to instances ("Decal rows"), the slot filter of the hook and the overlap order.  Portable
// doctests, no GPU.  Every expected literal is typed from the ticket or the brief (.scratch/f16/briefs/41.md), never produced by the code
// under test.
#include "core/launch_options.h"
#include "core/launch_options_f16.h"
#include "null_texture_manager.h"
#include "renderer/decal_apply.h"
#include "renderer/decal_layout.h"
#include "renderer/decal_mask.h"
#include "renderer/decal_math.h"
#include "renderer/decal_scene.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/scene_store.h"
#include "renderer/transform_math.h"
#include "renderer/transform_reference.h"
#include "rendergraph/render_graph.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"
#include "testbench/decal_validation.h"
#include "testbench/scenario_catalogue.h"

#include <doctest/doctest.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace phosphor;

namespace {

// ---- helpers --------------------------------------------------------------------------------------------------------------------

// The fixtures name their seeds (mt19937 seed N); a function parameter keeps the fixed sequence reproducible.
std::mt19937 seededRng(u32 seed) { return std::mt19937(seed); }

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

size_t passesNamed(const rg::RenderGraph& g, const std::string& name) {
    size_t n = 0;
    for (const rg::PassNode& p : g.passes()) n += p.name == name ? 1 : 0;
    return n;
}

int passIndex(const rg::RenderGraph& g, const std::string& name) {
    for (size_t i = 0; i < g.passes().size(); ++i)
        if (g.passes()[i].name == name) return static_cast<int>(i);
    return -1;
}

bool sameRowsOf(const DecalTable& a, const DecalTable& b) {
    if (a.rows.size() != b.rows.size()) return false;
    for (size_t i = 0; i < a.rows.size(); ++i)
        if (std::memcmp(&a.rows[i], &b.rows[i], sizeof(GPUDecal)) != 0) return false;
    return true;
}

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
    std::mt19937 rng = seededRng(41);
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
    std::mt19937 rng = seededRng(42);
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
    std::mt19937 rng = seededRng(41);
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

TEST_CASE("F16 41 T4: the decal bench lists 66 names, the eighteen of ticket 41 at 36 .. 53") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 ticket 40: its twelve rigs follow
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

// ---- T10: DecalPassState with rows ------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T10: DecalPassState counts the rows presence in its version") {
    DecalPassState s;
    CHECK(s.version() == 0u);
    s.update(1, true); // present flips on
    CHECK(s.present());
    CHECK(s.version() == 1u);
    s.setRowsPresent(true);
    CHECK(s.rowsPresent());
    CHECK(s.version() == 2u);
    s.setRowsPresent(true); // no flip
    CHECK(s.version() == 2u);
    s.setRowsPresent(false);
    CHECK_FALSE(s.rowsPresent());
    CHECK(s.version() == 3u);
    s.setRowsPresent(true);
    CHECK(s.version() == 4u);
    s.update(0, true); // present flips off ...
    CHECK(s.version() == 5u);
    s.setRowsPresent(s.present() && true); // ... and the caller's rows flag with it
    CHECK(s.version() == 6u);
    CHECK_FALSE(s.rowsPresent());
    s.update(1, true);
    CHECK(s.version() == 7u);
    s.setRowsPresent(true);
    CHECK(s.version() == 8u);
    s.reset(); // one bump for present, none for the rows
    CHECK(s.version() == 9u);
    CHECK_FALSE(s.present());
    CHECK_FALSE(s.rowsPresent());
}

// ---- T11: the graph -----------------------------------------------------------------------------------------------------------------

namespace {

const rg::ResourceNode& resourceOf(const rg::RenderGraph& g, const rg::Access& a) { return g.resources()[a.resource]; }

} // namespace

TEST_CASE("F16 41 T11: Decal rows precedes the mask pass, reads the scene data and writes the resolved rows") {
    rg::RenderGraph g;
    rg::BufferRef scene = g.importBuffer("Scene data", {4096}, rg::ImportPerFrame);
    g.addPass("Scene transforms", rg::PassType::Compute, [&](rg::PassBuilder& b) { scene = b.write(scene, rg::Usage::ShaderWrite, rg::StageDispatch); }, {});
    DecalGraphShape shape;
    shape.present = true;
    shape.snapshot = true;
    shape.maskBytes = 28800;
    shape.rectBytes = 1024;
    shape.counterBytes = 16;
    shape.readbackBytes = 66320;
    shape.rows = true;
    shape.resolvedBytes = 8192;
    shape.rowsReadbackBytes = 8192;
    shape.sceneData = scene;
    const DecalGraphRefs refs = addDecalMaskPasses(g, shape, {}, {}, {});
    CHECK(refs.resolved.valid());
    CHECK(refs.rowsReadback.valid());
    REQUIRE(g.passes().size() == 4);
    const int transforms = passIndex(g, "Scene transforms");
    const int rowsIndex = passIndex(g, "Decal rows");
    const int maskIndex = passIndex(g, "Decal tile mask");
    const int snapshotIndex = passIndex(g, "Decal mask snapshot");
    REQUIRE(transforms >= 0);
    REQUIRE(rowsIndex >= 0);
    REQUIRE(maskIndex >= 0);
    REQUIRE(snapshotIndex >= 0);
    CHECK(rowsIndex == transforms + 1);
    CHECK(maskIndex == rowsIndex + 1);
    CHECK(snapshotIndex == maskIndex + 1);

    const rg::PassNode& rowsPass = g.passes()[static_cast<size_t>(rowsIndex)];
    CHECK(rowsPass.type == rg::PassType::Compute);
    REQUIRE(rowsPass.reads.size() == 1);
    CHECK(resourceOf(g, rowsPass.reads[0]).name == "Scene data");
    CHECK(rowsPass.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(rowsPass.reads[0].stages == rg::StageDispatch);
    REQUIRE(rowsPass.writes.size() == 2);
    CHECK(resourceOf(g, rowsPass.writes[0]).name == "Decal rows (resolved)");
    CHECK(resourceOf(g, rowsPass.writes[0]).importFlags == rg::ImportPerFrame);
    CHECK(resourceOf(g, rowsPass.writes[0]).buffer.size == 8192);
    CHECK(resourceOf(g, rowsPass.writes[1]).name == "Decal counters");
    for (const rg::Access& a : rowsPass.writes) {
        CHECK(a.usage == rg::Usage::ShaderWrite);
        CHECK(a.stages == rg::StageDispatch);
    }

    const rg::PassNode& maskPass = g.passes()[static_cast<size_t>(maskIndex)];
    REQUIRE(maskPass.reads.size() == 1);
    CHECK(resourceOf(g, maskPass.reads[0]).name == "Decal rows (resolved)");
    CHECK(maskPass.reads[0].usage == rg::Usage::ShaderRead);
    CHECK(maskPass.reads[0].stages == rg::StageDispatch);
    CHECK(maskPass.writes.size() == 3);

    const rg::PassNode& snapshot = g.passes()[static_cast<size_t>(snapshotIndex)];
    CHECK(snapshot.reads.size() == 4);
    for (const rg::Access& a : snapshot.reads) {
        CHECK(a.usage == rg::Usage::CopySrc);
        CHECK(a.stages == rg::StageBlit);
    }
    REQUIRE(snapshot.writes.size() == 2);
    u32 maskReadback = 0, rowsReadback = 0;
    for (const rg::Access& a : snapshot.writes) {
        const rg::ResourceNode& r = resourceOf(g, a);
        CHECK(r.importFlags == (rg::ImportPerFrame | rg::ImportOutput));
        if (r.name == "Decal mask readback") ++maskReadback;
        if (r.name == "Decal rows readback") {
            ++rowsReadback;
            CHECK(r.buffer.size == 8192);
        }
    }
    CHECK(maskReadback == 1u);
    CHECK(rowsReadback == 1u);

    const rg::CompiledGraph c = rg::compile(g);
    REQUIRE(c.ok);
    const u32 transformsPosition = c.position(static_cast<u32>(transforms));
    const u32 rowsPosition = c.position(static_cast<u32>(rowsIndex));
    const u32 maskPosition = c.position(static_cast<u32>(maskIndex));
    REQUIRE(transformsPosition != ~0u);
    REQUIRE(rowsPosition != ~0u);
    REQUIRE(maskPosition != ~0u);
    CHECK(transformsPosition < rowsPosition);
    CHECK(rowsPosition < maskPosition);
    const rg::PassBarriers* pb = nullptr;
    for (const rg::PassBarriers& candidate : c.barriers)
        if (candidate.position == maskPosition) pb = &candidate;
    REQUIRE(pb != nullptr);
    bool dispatchToDispatch = false;
    for (const rg::Barrier& b : pb->barriers)
        if ((b.afterStages & rg::StageDispatch) != 0 && (b.beforeStages & rg::StageDispatch) != 0) dispatchToDispatch = true;
    CHECK(dispatchToDispatch);

    // Control: without `rows` the shape is 37's single pass (no read, three writes) and nothing of ticket 41 is declared.
    rg::RenderGraph plain;
    DecalGraphShape none = shape;
    none.rows = false;
    none.snapshot = false;
    const DecalGraphRefs plainRefs = addDecalMaskPasses(plain, none, {}, {}, {});
    REQUIRE(plain.passes().size() == 1);
    CHECK(plain.passes()[0].reads.empty());
    CHECK(plain.passes()[0].writes.size() == 3);
    CHECK_FALSE(plainRefs.resolved.valid());
    CHECK_FALSE(plainRefs.rowsReadback.valid());
    CHECK(passesNamed(plain, "Decal rows") == 0);
}

// ---- T12: the frame block -----------------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T12: decalFrameBlock sets bit 2 for the slot test and keeps the rows address") {
    DecalFrameInputs in;
    in.rowsAddress = 0x1234000u;
    in.masksAddress = 0x5678000u;
    in.count = 3;
    in.width = 64;
    in.height = 64;
    in.viewProjection = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    in.slotTest = true;
    CHECK(decalFrameBlock(in).flags == 4u);
    in.corruptMask = true;
    CHECK(decalFrameBlock(in).flags == 5u);
    in.corruptMask = false;
    in.historyKey = true;
    CHECK(decalFrameBlock(in).flags == 6u);
    in.corruptMask = true;
    CHECK(decalFrameBlock(in).flags == 7u);
    CHECK(decalFrameBlock(in).decals == 0x1234000u);
    in.slotTest = false;
    CHECK(decalFrameBlock(in).flags == 3u);
    CHECK(decalFrameBlock(in).decals == 0x1234000u);
}

// ---- T13 (a): the twin and the check ------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T13a: decalResolveRowsOnCpu and checkDecalRows on synthetic rows") {
    std::mt19937 rng = seededRng(43);
    std::array<GPUInstance, 2> instances{};
    std::array<float, 32> worlds{};
    for (size_t k = 0; k < 2; ++k) {
        const glm::mat4 w = randomTrs(rng, 0.6f, 1.8f, 2.0f, true);
        instances[k].flags = INSTANCE_FLAG_VALID;
        std::memcpy(&worlds[16 * k], glm::value_ptr(w), 16 * sizeof(float));
    }
    std::array<GPUDecal, 3> rows{};
    for (GPUDecal& r : rows) r = freeRow();
    rows[0].flags = DECAL_CHANNEL_BASE_COLOR | DECAL_FLAG_ATTACHED;
    rows[0].instanceSlot = 0u;
    rows[0].worldToDecal[0] = 1.25f;
    rows[0].worldToDecal[3] = 0.5f;
    rows[1].flags = DECAL_CHANNEL_BASE_COLOR | DECAL_CHANNEL_ROUGHNESS | DECAL_FLAG_ATTACHED;
    rows[1].instanceSlot = 1u;
    rows[1].worldToDecal[5] = 2.0f;
    rows[1].opacity = 0.5f;
    std::array<GPUDecal, 3> twin{};
    CHECK(decalResolveRowsOnCpu(rows, instances, worlds, twin) == 0u);
    for (size_t k = 0; k < 2; ++k) {
        GPUInstance withWorld = instances[k];
        std::memcpy(withWorld.modelMatrix, &worlds[16 * k], 16 * sizeof(float));
        const DecalResolvedRow expected = decalResolveRow(rows[k], withWorld);
        CHECK(expected.rejected == 0u);
        CHECK(std::memcmp(&twin[k], &expected.row, sizeof(GPUDecal)) == 0);
    }
    CHECK(std::memcmp(&twin[2], &rows[2], sizeof(GPUDecal)) == 0);
    const DecalRowsCheck good = checkDecalRows(rows, twin, instances, worlds, 0);
    CHECK(good.pass());
    CHECK(good.attached == 2u);
    CHECK(good.mismatched == 0u);
    CHECK(good.rejected == 0u);

    // Canaries that must fail.
    std::array<GPUDecal, 3> bumped = twin;
    bumped[0].worldToDecal[0] += 1e-3f;
    CHECK_FALSE(checkDecalRows(rows, bumped, instances, worlds, 0).pass());
    std::array<GPUDecal, 3> otherByte = twin;
    otherByte[1].opacity = 0.75f;
    CHECK_FALSE(checkDecalRows(rows, otherByte, instances, worlds, 0).pass());
    std::array<GPUDecal, 3> freeChanged = twin;
    freeChanged[2].roughness = 0.9f;
    CHECK_FALSE(checkDecalRows(rows, freeChanged, instances, worlds, 0).pass());
    CHECK_FALSE(checkDecalRows(rows, twin, instances, worlds, 1).pass());
    CHECK_THROWS_AS((void)checkDecalRows(rows, std::span<const GPUDecal>(twin).first(2), instances, worlds, 0), std::invalid_argument);
    std::array<GPUDecal, 2> shortOut{};
    CHECK_THROWS_AS((void)decalResolveRowsOnCpu(rows, instances, worlds, shortOut), std::invalid_argument);
    std::array<GPUDecal, 3> outside = rows;
    outside[1].instanceSlot = 5u;
    CHECK_THROWS_AS((void)checkDecalRows(outside, twin, instances, worlds, 0), std::logic_error);
    CHECK_THROWS_AS((void)decalResolveRowsOnCpu(outside, instances, worlds, twin), std::logic_error);

    // Slot 1 invalid: the twin rejects one row and the check passes only with counter 1.
    std::array<GPUInstance, 2> broken = instances;
    broken[1].flags = 0u;
    std::array<GPUDecal, 3> twinBroken{};
    CHECK(decalResolveRowsOnCpu(rows, broken, worlds, twinBroken) == 1u);
    CHECK(twinBroken[1].flags == 256u);
    CHECK(checkDecalRows(rows, twinBroken, broken, worlds, 1).pass());
    CHECK_FALSE(checkDecalRows(rows, twinBroken, broken, worlds, 0).pass());
    CHECK(checkDecalRows(rows, twinBroken, broken, worlds, 1).rejected == 1u);

    // The formatter's typed text.
    DecalRowsCheck passing;
    passing.attached = 1;
    CHECK(formatDecalRowsCheck(3, passing) == "DECALS rows frame 3 | PASS attached 1 mismatched 0 rejected 0 counter 0");
    DecalRowsCheck failing;
    failing.attached = 2;
    failing.mismatched = 1;
    CHECK(formatDecalRowsCheck(12, failing) == "DECALS rows frame 12 | FAIL attached 2 mismatched 1 rejected 0 counter 0");
    DecalRowsCheck counted;
    counted.attached = 1;
    counted.rejected = 1;
    counted.counter = 2;
    CHECK(formatDecalRowsCheck(7, counted) == "DECALS rows frame 7 | FAIL attached 1 mismatched 0 rejected 1 counter 2");
}

// ---- T6: the order rule (DEC-9 on the CPU) ------------------------------------------------------------------------------------------

namespace {

struct Rgb {
    float r, g, b;
};

// The colour decalApplyConstant gives the grey surface at `p` over the three rows of `table`, all three mask bits set.
Rgb colourAt(const DecalTable& table, DecalVec3 p) {
    const DecalSurface grey{0.5f, 0.5f, 0.5f, 0.8f, 0.0f, 1.0f};
    const DecalApplyResult r = decalApplyConstant(table.rows.data(), 3, DecalMaskPair{0b111u, 0u}, p, grey, false);
    return {r.surface.r, r.surface.g, r.surface.b};
}

bool sameColour(Rgb a, Rgb b) {
    return std::fabs(a.r - b.r) <= 1e-6f && std::fabs(a.g - b.g) <= 1e-6f && std::fabs(a.b - b.b) <= 1e-6f;
}

constexpr DecalVec3 kPointAB{0.0f, 0.0f, 0.15f};   // A and B, not C
constexpr DecalVec3 kPointBC{0.5f, 0.0f, 0.7f};    // B and C, not A
constexpr DecalVec3 kPointABC{0.0f, 0.0f, 0.6f};   // all three

} // namespace

TEST_CASE("F16 41 T6: the overlap order is (sortOrder, entity id), independent of the component creation order") {
    struct Variant {
        const char*                name;
        std::array<size_t, 3>      permutation; // the component array holds decals()[permutation[i]] at index i (typed)
    };
    const std::array<Variant, 8> variants = {{{"decal-order", {0, 1, 2}},
                                              {"decal-order-o0", {0, 1, 2}},
                                              {"decal-order-o1", {2, 1, 0}},
                                              {"decal-order-o2", {0, 2, 1}},
                                              {"decal-order-o3", {1, 0, 2}},
                                              {"decal-order-o4", {1, 2, 0}},
                                              {"decal-order-o5", {2, 0, 1}},
                                              {"decal-order-o6", {1, 0, 2}}}};
    std::vector<std::unique_ptr<Rig>> rigs;
    rigs.reserve(variants.size());
    for (const Variant& v : variants) rigs.push_back(std::make_unique<Rig>(v.name));
    for (size_t k = 0; k < variants.size(); ++k) {
        const Rig& rig = *rigs[k];
        CAPTURE(variants[k].name);
        REQUIRE(rig.table.rows.size() == 3);
        CHECK(rig.table.rejected == 0u);
        const std::span<const EntityID> ids = rig.bench.decals();
        REQUIRE(ids.size() == 3);
        CHECK(ids[0] < ids[1]);
        CHECK(ids[1] < ids[2]);
        CHECK(std::memcmp(ids.data(), rigs[0]->bench.decals().data(), 3 * sizeof(EntityID)) == 0);
        CHECK(sameRowsOf(rig.table, rigs[0]->table));
        const std::span<const EntityID> componentOrder = rig.ecs.getArray<DecalComponent>().entities();
        REQUIRE(componentOrder.size() == 3);
        for (size_t i = 0; i < 3; ++i) CHECK(componentOrder[i] == ids[variants[k].permutation[i]]);
    }

    // The table colours of the forward rig (A red, B blue, C green in table order).
    const Rig& forward = *rigs[1];
    CHECK(sameColour({forward.table.rows[0].baseColor[0], forward.table.rows[0].baseColor[1], forward.table.rows[0].baseColor[2]}, {0.9f, 0.1f, 0.1f}));
    CHECK(sameColour({forward.table.rows[1].baseColor[0], forward.table.rows[1].baseColor[1], forward.table.rows[1].baseColor[2]}, {0.1f, 0.1f, 0.9f}));
    CHECK(sameColour({forward.table.rows[2].baseColor[0], forward.table.rows[2].baseColor[1], forward.table.rows[2].baseColor[2]}, {0.1f, 0.9f, 0.1f}));

    // DEC-9 on the CPU: the same colours for every creation order, B on top of A where both cover, B / C blended 50 % where C covers.
    for (const std::unique_ptr<Rig>& rig : rigs) {
        CHECK(sameColour(colourAt(rig->table, kPointAB), {0.1f, 0.1f, 0.9f}));
        CHECK(sameColour(colourAt(rig->table, kPointBC), {0.1f, 0.5f, 0.5f}));
        CHECK(sameColour(colourAt(rig->table, kPointABC), {0.1f, 0.5f, 0.5f}));
    }

    // -swapped: A sorts after B.
    const Rig swapped("decal-order-swapped");
    CHECK(sameColour(colourAt(swapped.table, kPointAB), {0.9f, 0.1f, 0.1f}));
    CHECK(sameColour(colourAt(swapped.table, kPointBC), {0.1f, 0.5f, 0.5f}));

    // Control (--debug-decals-corrupt order): the kept rows in component order.
    Rig forwardControl("decal-order-o0");
    forwardControl.table.creationOrderControl = true;
    extractDecals(forwardControl.ecs, forwardControl.store, forwardControl.table);
    REQUIRE(forwardControl.table.rows.size() == 3);
    CHECK(forwardControl.table.rows[0].baseColor[0] == 0.9f);
    CHECK(forwardControl.table.rows[1].baseColor[2] == 0.9f);
    CHECK(forwardControl.table.rows[2].baseColor[1] == 0.9f);
    Rig reversed("decal-order-o1");
    reversed.table.creationOrderControl = true;
    extractDecals(reversed.ecs, reversed.store, reversed.table);
    REQUIRE(reversed.table.rows.size() == 3);
    CHECK(reversed.table.rows[0].baseColor[1] == 0.9f); // C
    CHECK(reversed.table.rows[1].baseColor[2] == 0.9f); // B
    CHECK(reversed.table.rows[2].baseColor[0] == 0.9f); // A
    CHECK(sameColour(colourAt(reversed.table, kPointAB), {0.9f, 0.1f, 0.1f}));
    CHECK(sameColour(colourAt(reversed.table, kPointBC), {0.1f, 0.1f, 0.9f}));
}

// ---- T7: the incarnation rule -------------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T7: a dead, recycled or unslotted instance rejects its decal") {
    Rig orphan("decal-attached-orphan");
    orphan.update(60);
    CHECK(orphan.table.rows.size() == 1);
    CHECK(orphan.table.rejected == 0u);
    const EntityID panel = orphan.bench.attachTarget();
    orphan.update(1);
    CHECK(orphan.table.rows.empty());
    CHECK(orphan.table.rejected == 1u);
    CHECK(orphan.ecs.incarnation(panel) == 0u);
    orphan.update(10);
    CHECK(orphan.table.rows.empty());
    CHECK(orphan.table.rejected == 1u);
    CHECK(orphan.ecs.incarnation(panel) == 0u);

    Rig reuse("decal-attached-orphan-reuse");
    reuse.update(62);
    const EntityID reusedId = reuse.bench.attachTarget();
    CHECK(reuse.table.rows.empty());
    CHECK(reuse.table.rejected == 1u);
    CHECK(reuse.store.slotOf(reusedId) != ~0u);
    CHECK(reuse.ecs.incarnation(reusedId) != 0u);
    const TransformComponent& quad = reuse.ecs.getArray<TransformComponent>().get(reusedId);
    CHECK(quad.position == glm::vec3(2.0f, 0.01f, 1.0f));

    // Synthetic: attachedTo set by hand (incarnation 0), attached to an entity without a store slot, and the control with a mesh.
    GpuScene scene;
    ECS ecs;
    SceneStore store;
    const MeshData plane = ProceduralMeshes::generatePlane(1.0f, 1.0f, 1, 1);
    const u32 mesh = scene.uploadMesh(plane.positions, plane.normals, plane.tangents, plane.uvs, plane.indices);
    GPUMaterial placeholder{};
    placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;
    const u32 material = scene.addMaterial(placeholder, MaterialDescription{}, "t7", MaterialSupportReport{});
    const auto addTransform = [&ecs]() {
        const EntityID e = ecs.createEntity();
        TransformComponent t;
        t.updateMatrix();
        ecs.addComponent(e, TransformComponent(t));
        return e;
    };
    const EntityID withMesh = addTransform();
    MeshInstanceComponent mi;
    mi.meshHandle = mesh;
    mi.materialIndex = material;
    mi.setVisible(true);
    mi.setCastsShadows(true);
    mi.setStatic(true);
    ecs.addComponent(withMesh, MeshInstanceComponent(mi));
    const EntityID bare = addTransform();
    store.sync(ecs, scene);
    REQUIRE(store.slotOf(withMesh) != ~0u);
    REQUIRE(store.slotOf(bare) == ~0u);

    const auto addDecal = [&](const EntityID target, const bool viaAttach) {
        const EntityID d = addTransform();
        DecalComponent c;
        if (viaAttach) {
            attachDecal(c, ecs, target);
        } else {
            c.attachedTo = target;
        }
        ecs.addComponent(d, DecalComponent(c));
    };
    DecalTable table;
    addDecal(withMesh, false);
    extractDecals(ecs, store, table);
    CHECK(table.rows.empty());
    CHECK(table.rejected == 1u);
    addDecal(bare, true);
    extractDecals(ecs, store, table);
    CHECK(table.rows.empty());
    CHECK(table.rejected == 2u);
    addDecal(withMesh, true); // the control
    extractDecals(ecs, store, table);
    CHECK(table.rows.size() == 1);
    CHECK(table.attached == 1u);
    CHECK(table.rejected == 2u);
}

// ---- T8: the rigs through the store -------------------------------------------------------------------------------------------------

namespace {

bool contains(std::span<const u32> values, u32 v) { return std::find(values.begin(), values.end(), v) != values.end(); }

u32 validCount(const SceneStore& store) {
    u32 n = 0;
    for (const GPUInstance& i : store.instances()) n += (i.flags & INSTANCE_FLAG_VALID) != 0u ? 1u : 0u;
    return n;
}

std::vector<float> worldsAt(const SceneStore& store, double seconds) {
    std::array<float, size_t{SCENE_MOTION_CLASSES} * 2u> sinCos{};
    motionSinCosTable(seconds, sinCos.data());
    std::vector<float> worlds;
    referenceWorlds(store, sinCos.data(), worlds);
    return worlds;
}

} // namespace

TEST_CASE("F16 41 T8: the attached rigs build the post, the panel and their motion through the real store") {
    const Rig plain("decal-attached");
    CHECK(validCount(plain.store) == 4u);
    const u32 panelSlot = plain.store.slotOf(plain.bench.attachTarget());
    const u32 postSlot = plain.store.slotOf(plain.bench.post());
    REQUIRE(panelSlot != ~0u);
    REQUIRE(postSlot != ~0u);
    CHECK(contains(plain.store.motionSlots(), panelSlot));
    CHECK(plain.store.instances()[postSlot].meshIndex == 2u);
    CHECK(plain.store.instances()[panelSlot].meshIndex == 3u);
    const u32 panelMaterial = plain.store.instances()[panelSlot].materialIndex;
    CHECK((plain.scene.materials()[panelMaterial].flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    const u32 postMaterial = plain.store.instances()[postSlot].materialIndex;
    CHECK((plain.scene.materials()[postMaterial].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u);

    const Rig hier("decal-attached-hier");
    const u32 hierPanel = hier.store.slotOf(hier.bench.attachTarget());
    const u32 hierPost = hier.store.slotOf(hier.bench.post());
    CHECK(validCount(hier.store) == 4u);
    CHECK(contains(hier.store.motionSlots(), hierPost));
    CHECK(contains(hier.store.childSlots(), hierPanel));
    CHECK_FALSE(contains(hier.store.motionSlots(), hierPanel));

    const Rig mirrored("decal-attached-mirrored");
    const u32 mirroredPanel = mirrored.store.slotOf(mirrored.bench.attachTarget());
    CHECK((mirrored.store.instances()[mirroredPanel].flags & INSTANCE_FLAG_MIRRORED) != 0u);
    CHECK((plain.store.instances()[panelSlot].flags & INSTANCE_FLAG_MIRRORED) == 0u);

    for (const std::string_view name : {"decal-attached", "decal-attached-hier", "decal-attached-mirrored", "decal-attached-away", "decal-attached-unlit",
                                        "decal-attached-away-unlit", "decal-attached-orphan", "decal-attached-orphan-reuse", "decal-order", "decal-order-o3",
                                        "decal-order-swapped", "decal-order-away"}) {
        const std::string text(name);
        CAPTURE(text);
        const DecalScenarioSpec spec = DecalValidation::spec(text);
        CHECK(spec.stage);
        CHECK(spec.cameraPosition == glm::vec3(0.0f, 2.5f, 4.0f));
        CHECK(spec.cameraTarget == glm::vec3(0.0f, 0.5f, 0.0f));
        CHECK(spec.environment == 0.0f);
        CHECK_FALSE(spec.sphere);
        CHECK_FALSE(spec.pointLight);
        CHECK_FALSE(spec.mirroredFloor);
        CHECK_FALSE(spec.receiverBox);
        CHECK(spec.decalTextures == DecalTextureSet::None);
        CHECK(spec.appearAtUpdate < 0);
    }

    // The budget variant: 64 decals attached to the back wall, local transforms landing on the free decals.
    const Rig attachedCost("cost-decals/attached=1");
    const Rig freeCost("cost-decals");
    REQUIRE(attachedCost.table.rows.size() == 64);
    REQUIRE(freeCost.table.rows.size() == 64);
    CHECK(attachedCost.table.attached == 64u);
    CHECK(freeCost.table.attached == 0u);
    const u32 wallSlot = attachedCost.store.slotOf(attachedCost.bench.attachTarget());
    REQUIRE(wallSlot != ~0u);
    for (const GPUDecal& row : attachedCost.table.rows) {
        CHECK(row.instanceSlot == wallSlot);
        CHECK(row.flags == (freeCost.table.rows[0].flags | DECAL_FLAG_ATTACHED));
    }
    const DecalScenarioSpec costSpec = DecalValidation::spec("cost-decals/attached=1");
    REQUIRE(costSpec.decals.size() == 64);
    CHECK(std::fabs(costSpec.decals[0].centre.x - (-4.4905f)) <= 1e-4f);
    CHECK(std::fabs(costSpec.decals[0].centre.y - 0.0f) <= 1e-4f);
    CHECK(std::fabs(costSpec.decals[0].centre.z - 3.43525f) <= 1e-4f);
    const std::vector<float> worlds = worldsAt(attachedCost.store, 0.0);
    std::vector<GPUDecal> resolved(64);
    CHECK(decalResolveRowsOnCpu(attachedCost.table.rows, attachedCost.store.instances(), worlds, resolved) == 0u);
    u32 off = 0;
    for (size_t i = 0; i < 64; ++i)
        for (size_t k = 0; k < 12; ++k)
            if (!within(static_cast<double>(resolved[i].worldToDecal[k]), static_cast<double>(freeCost.table.rows[i].worldToDecal[k]), 1e-5)) ++off;
    CHECK(off == 0u);
}

// ---- T9: the moving receiver -------------------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T9: the resolved row follows the panel over 128 frames") {
    struct Expect {
        const char* name;
        float       z;
    };
    for (const Expect& e : {Expect{"decal-attached", 0.1686370f}, Expect{"decal-attached-mirrored", 0.1686370f}, Expect{"decal-attached-hier", -0.1686370f}}) {
        const Rig rig(e.name);
        CAPTURE(e.name);
        REQUIRE(rig.table.rows.size() == 1);
        const u32 panelSlot = rig.store.slotOf(rig.bench.attachTarget());
        const std::vector<float> at128 = worldsAt(rig.store, 128.0 / 60.0);
        const size_t panelBase = size_t{16} * panelSlot;
        CHECK(std::fabs(at128[panelBase + 12] - (-0.1075247f)) <= 2e-6f);
        CHECK(std::fabs(at128[panelBase + 13] - 0.3f) <= 2e-6f);
        CHECK(std::fabs(at128[panelBase + 14] - e.z) <= 2e-6f);

        u32 bad = 0;
        for (u32 f = 0; f < 128u; ++f) {
            const std::vector<float> worlds = worldsAt(rig.store, static_cast<double>(f + 1u) / 60.0);
            std::array<GPUDecal, 1> resolved{};
            if (decalResolveRowsOnCpu(rig.table.rows, rig.store.instances(), worlds, resolved) != 0u) ++bad;
            const auto inside = [&](const glm::vec3& p) { return decalInside(decalLocal(resolved[0], DecalVec3{p.x, p.y, p.z})); };
            for (const float x : {-0.1f, 0.1f})
                for (const float z : {-0.1f, 0.1f})
                    for (const float y : {0.3f, 0.54f})
                        if (!inside(glm::vec3(x, y, z))) ++bad;
            if (inside(glm::vec3(0.0f))) ++bad; // the floor origin
            const glm::mat4 panelWorld = glm::make_mat4(&worlds[panelBase]);
            if (!inside(glm::vec3(panelWorld * glm::vec4(0.35f, 0.0f, 0.0f, 1.0f)))) ++bad;
            if (inside(glm::vec3(panelWorld * glm::vec4(0.45f, 0.0f, 0.0f, 1.0f)))) ++bad;
        }
        CHECK(bad == 0u);
    }
}

// ---- T13 (b): the twin on decal-attached ---------------------------------------------------------------------------------------------

TEST_CASE("F16 41 T13b: the twin of decal-attached puts the panel centre at the decal origin") {
    const Rig rig("decal-attached");
    const u32 panelSlot = rig.store.slotOf(rig.bench.attachTarget());
    const std::vector<float> worlds = worldsAt(rig.store, 128.0 / 60.0);
    std::array<GPUDecal, 1> resolved{};
    REQUIRE(rig.table.rows.size() == 1);
    CHECK(decalResolveRowsOnCpu(rig.table.rows, rig.store.instances(), worlds, resolved) == 0u);
    const size_t panelBase = size_t{16} * panelSlot;
    const DecalVec3 centre = decalLocal(resolved[0], DecalVec3{worlds[panelBase + 12], worlds[panelBase + 13], worlds[panelBase + 14]});
    CHECK(std::fabs(centre.x) <= 1e-5f);
    CHECK(std::fabs(centre.y) <= 1e-5f);
    CHECK(std::fabs(centre.z) <= 1e-5f);
    const DecalRowsCheck check = checkDecalRows(rig.table.rows, resolved, rig.store.instances(), worlds, 0);
    CHECK(check.pass());
    CHECK(check.attached == 1u);
}

// ---- T14: the launcher --------------------------------------------------------------------------------------------------------------

namespace {

bool parseArgs(std::vector<std::string> args, LaunchOptions& out, std::string& error) {
    args.insert(args.begin(), "phosphor");
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (const std::string& a : args) argv.push_back(a.c_str());
    return parseLaunchOptions(static_cast<int>(argv.size()), argv.data(), 8, out, error);
}

std::vector<std::string> frozenBase(const std::string& scenario) {
    return {"--scene", "procedural", "--bench", "2", "--material-scenario", scenario, "--render-path", "visibility", "--geometry-path", "mesh",
            "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--offscreen"};
}

std::vector<std::string> modeArgs(char mode) {
    if (mode == 'U')
        return {"--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
    return {"--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off"};
}

// The frozen command of brief 41b: the base, the mode, the extras (appended; an option already present has its value replaced) and the capture tail.
std::vector<std::string> frozenCommand(const std::string& scenario, char mode, const std::string& signal, const std::vector<std::string>& extra) {
    std::vector<std::string> a = frozenBase(scenario);
    const std::vector<std::string> m = modeArgs(mode);
    a.insert(a.end(), m.begin(), m.end());
    for (size_t i = 0; i < extra.size();) {
        const bool hasValue = i + 1 < extra.size() && extra[i + 1].rfind("--", 0) != 0;
        const auto at = std::find(a.begin(), a.end(), extra[i]);
        if (at == a.end()) {
            a.push_back(extra[i]);
            if (hasValue) a.push_back(extra[i + 1]);
        } else if (hasValue) {
            *(at + 1) = extra[i + 1];
        }
        i += hasValue ? 2 : 1;
    }
    const std::vector<std::string> tail = {"--capture-linear", "out/capture.pfm", "--capture-linear-frame", "127", "--capture-linear-signal", signal, "--report", "out/report.json"};
    a.insert(a.end(), tail.begin(), tail.end());
    return a;
}

void expectAccepted(const std::vector<std::string>& command, const std::string& label) {
    LaunchOptions o;
    std::string error;
    const bool ok = parseArgs(command, o, error);
    CAPTURE(label);
    CAPTURE(error);
    CHECK(ok);
}

char modeOf(const std::string& name) { return name.size() >= 6 && name.compare(name.size() - 6, 6, "-unlit") == 0 ? 'U' : 'R'; }

} // namespace

TEST_CASE("F16 41 T14: the launcher accepts every command of the runner side") {
    const auto names = DecalValidation::scenarios();
    REQUIRE(names.size() == 66); // F16 ticket 40: its twelve rigs follow
    std::vector<std::string> scenarios;
    for (size_t i = 36; i < names.size(); ++i) scenarios.emplace_back(names[i]);
    scenarios.emplace_back("cost-decals/attached=1");
    for (const std::string& name : scenarios) {
        CAPTURE(name);
        CHECK(materialScenario(name).family == ScenarioFamily::Decal);
    }
    for (size_t i = 36; i < names.size(); ++i) {
        const std::string name(names[i]);
        const char mode = modeOf(name);
        expectAccepted(frozenCommand(name, mode, "hdr", {}), name);
        expectAccepted(frozenCommand(name, mode, "hdr", {"--export-reference", "out/ref", "--export-reference-frame", "127"}), name + " reference");
        const std::vector<std::vector<std::string>> extras = {{"--debug-decals-corrupt", "order"},
                                                              {"--debug-decals-corrupt", "attach"},
                                                              {"--debug-decals", "1"},
                                                              {"--debug-decals", "1", "--debug-decals-corrupt", "attach"},
                                                              {"--force-family", "apple9"},
                                                              {"--debug-async-compute"},
                                                              {"--debug-graph-transients"},
                                                              {"--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"}};
        for (const std::vector<std::string>& extra : extras) expectAccepted(frozenCommand(name, mode, "hdr", extra), name + " extra");
        if (mode == 'U') expectAccepted(frozenCommand(name, mode, "hdr", {"--post", "--upscaler", "temporal"}), name + " temporal");
    }
    for (const char* signal : {"hdr", "resolve-normal", "guide-albedo", "guide-material", "guide-normal", "guide-emission"})
        expectAccepted(frozenCommand("decal-attached", 'R', signal, {}), signal);
    // The cost command of the budget variant.
    expectAccepted({"--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt",
                    "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "off", "--ao", "off",
                    "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256",
                    "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync",
                    "--material-scenario", "cost-decals/attached=1", "--report", "out/report.json"},
                   "cost attached");
    // The readiness command (no --pipeline-sync, with --no-pipeline-archive).
    expectAccepted({"--scene", "procedural", "--bench", "2", "--material-scenario", "decal-attached", "--render-path", "visibility", "--geometry-path", "mesh",
                    "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off",
                    "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
                    "--no-pipeline-archive", "--debug-decals", "1", "--report", "out/attached-nosync.json"},
                   "readiness");
    // Control: a name outside the family is refused.
    LaunchOptions o;
    std::string error;
    CHECK_FALSE(parseArgs(frozenCommand("decal-order-o7", 'R', "hdr", {}), o, error));
}

// ---- T15: source scans ------------------------------------------------------------------------------------------------------------

namespace {

std::string readSource(const std::string& relative) {
    std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative);
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// Removes `//` and `/* */` comments, string and character literals and preprocessor lines (with their backslash continuations).
// Newlines are kept.  (The stripper of tests/test_decal_mask.cpp.)
std::string stripNonCode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool lineStart = true;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (lineStart && c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            lineStart = false;
            if (c == '#') {
                while (i < s.size() && s[i] != '\n') {
                    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') ++i;
                    ++i;
                }
                continue;
            }
        }
        if (c == '\n') {
            out += c;
            lineStart = true;
            ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') out += '\n';
                ++i;
            }
            i += 2;
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < s.size() && s[i] != c) {
                if (s[i] == '\\') ++i;
                ++i;
            }
            ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

bool isIdentChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

size_t wordCount(const std::string& code, const std::string& word) {
    size_t n = 0;
    for (size_t at = code.find(word); at != std::string::npos; at = code.find(word, at + 1)) {
        if (at > 0 && isIdentChar(code[at - 1])) continue;
        const size_t end = at + word.size();
        if (end < code.size() && isIdentChar(code[end])) continue;
        ++n;
    }
    return n;
}

size_t countOf(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

// 37's rule for decals.metal: no floating-point type or library call, no division, no unbounded loop, exactly one `for`.
std::vector<std::string> shaderViolations(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> found;
    if (code.find('/') != std::string::npos) found.push_back("operator /");
    for (const char* word : {"float", "half", "double", "fma", "sqrt", "precise", "fast", "exp", "exp2", "log", "pow", "sin", "cos", "floor",
                             "ceil", "round", "fract", "mix", "normalize", "length", "dot", "abs", "fabs", "while", "do"})
        if (wordCount(code, word) != 0) found.push_back(word);
    if (wordCount(code, "for") != 1) found.push_back("for count");
    return found;
}

// The text between the braces that follow `header` (balanced), empty when `header` is absent.
std::string bodyAfter(const std::string& code, const std::string& header) {
    const size_t at = code.find(header);
    if (at == std::string::npos) return {};
    const size_t open = code.find('{', at);
    if (open == std::string::npos) return {};
    int depth = 0;
    for (size_t i = open; i < code.size(); ++i) {
        if (code[i] == '{') ++depth;
        if (code[i] == '}' && --depth == 0) return code.substr(open + 1, i - open - 1);
    }
    return {};
}

// The line of `text` that holds `needle` (the first one), empty when there is none.
std::string lineHolding(const std::string& text, const std::string& needle) {
    const size_t at = text.find(needle);
    if (at == std::string::npos) return {};
    const size_t begin = text.rfind('\n', at);
    const size_t end = text.find('\n', at);
    return text.substr(begin == std::string::npos ? 0 : begin + 1, (end == std::string::npos ? text.size() : end) - (begin == std::string::npos ? 0 : begin + 1));
}

// T15 (a): the kernel file.
std::vector<std::string> rowsKernelProblems(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> problems;
    if (wordCount(code, "kernel") != 3) problems.emplace_back("kernel count");
    if (countOf(code, "kernel void decal_rows_resolve(") != 1) problems.emplace_back("kernel decal_rows_resolve");
    const std::string body = bodyAfter(code, "kernel void decal_rows_resolve(");
    if (countOf(body, "decalResolveRow(") != 1) problems.emplace_back("decalResolveRow");
    if (countOf(body, "DECAL_COUNTER_ROWS_REJECTED") != 1) problems.emplace_back("DECAL_COUNTER_ROWS_REJECTED");
    if (countOf(body, "DECAL_FLAG_ATTACHED") != 1) problems.emplace_back("DECAL_FLAG_ATTACHED");
    for (const std::string& v : shaderViolations(source)) problems.push_back("37: " + v);
    return problems;
}

// T15 (b): the hook.
std::vector<std::string> hookSlotProblems(const std::string& source) {
    const std::string code = stripNonCode(source);
    std::vector<std::string> problems;
    if (countOf(code, "decalSlotMask(") != 1) problems.emplace_back("decalSlotMask count");
    const std::string maskLine = lineHolding(code, "decalMaskAt(");
    if (maskLine.find("decalSlotMask(") == std::string::npos) problems.emplace_back("decalMaskAt line");
    if (countOf(code, "DECAL_FRAME_FLAG_SLOT_TEST") != 1) problems.emplace_back("DECAL_FRAME_FLAG_SLOT_TEST count");
    return problems;
}

std::string replacedOnce(std::string text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    REQUIRE(at != std::string::npos);
    text.replace(at, from.size(), to);
    return text;
}

} // namespace

TEST_CASE("F16 41 T15a: decals.metal holds three kernels and the rows kernel is the specified one") {
    const std::string source = readSource("shaders/decals.metal");
    CHECK(rowsKernelProblems(source).empty());
    // Canaries.
    CHECK_FALSE(rowsKernelProblems(replacedOnce(source, "    if (i >= count) return;\n    const GPUDecal row", "    for (;;) {}\n    if (i >= count) return;\n    const GPUDecal row")).empty());
    CHECK_FALSE(rowsKernelProblems(replacedOnce(source, "r.rejected != 0u) atomic_fetch_add_explicit(&counters[DECAL_COUNTER_ROWS_REJECTED]",
                                                "r.rejected != 0u) atomic_fetch_add_explicit(&counters[1]"))
                    .empty());
    CHECK_FALSE(rowsKernelProblems(replacedOnce(source, "kernel void decal_rows_resolve(", "kernel void decal_rows_other(")).empty());
}

TEST_CASE("F16 41 T15b: the hook filters the mask through decalSlotMask behind the frame flag") {
    const std::string source = readSource("shaders/decal_hook.h");
    CHECK(hookSlotProblems(source).empty());
    // Canary: the statement of the base (no slot mask).
    const std::string base = "static uint applyDecalParameters() {\n    const DecalMaskPair mask = decalMaskAt(f.tileMasks, f.tilesX, f.tilesY, in.pixel.x, in.pixel.y);\n}\n";
    CHECK_FALSE(hookSlotProblems(base).empty());
}

// ---- T15 (c)-(e): the host and lane scans --------------------------------------------------------------------------------------------

namespace {

// Removes `//` and `/* */` comments only (string literals stay: the scans below look for `lighting::kernel("decal_rows_resolve")`).
std::string stripComments(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) ++i;
            i += 2;
            out += ' ';
        } else {
            out += s[i++];
        }
    }
    return out;
}

size_t positionOf(const std::string& text, const std::string& needle) { return text.find(needle); }

// T15 (c): decal_passes.cpp.
std::vector<std::string> passesProblems(const std::string& source) {
    const std::string code = stripComments(source);
    std::vector<std::string> problems;
    const std::string activate = bodyAfter(code, "void DecalPasses::activateRows()");
    if (countOf(activate, "lighting::kernel(\"decal_rows_resolve\")") != 1) problems.emplace_back("activateRows: the kernel request");
    if (countOf(activate, "readiness_.push_back(rowsPipeline_)") != 1) problems.emplace_back("activateRows: the readiness push");
    const std::string prepare = bodyAfter(code, "void DecalPasses::prepareFrame(");
    const std::string presence = "state_.setRowsPresent(state_.present() && hasAttachedRow(uploadedRows()));";
    if (countOf(prepare, presence) != 1) problems.emplace_back("prepareFrame: the rows presence");
    const size_t update = positionOf(prepare, "state_.update(static_cast<u32>");
    if (update == std::string::npos || positionOf(prepare, presence) == std::string::npos || positionOf(prepare, presence) < update)
        problems.emplace_back("prepareFrame: the presence precedes the update");
    const std::string encode = bodyAfter(code, "void DecalPasses::encodeRows(");
    if (countOf(encode, "DR_INSTANCES") != 1) problems.emplace_back("encodeRows: DR_INSTANCES");
    if (countOf(encode, "scene_.buffers().instances()->gpuAddress()") != 1) problems.emplace_back("encodeRows: the instance buffer");
    return problems;
}

// T15 (d): engine_f16_decals.cpp.
std::vector<std::string> lanePassesProblems(const std::string& source) {
    const std::string code = stripComments(source);
    std::vector<std::string> problems;
    if (countOf(code, "checkRows(slot, *store_, motionSinCos_.data())") != 1) problems.emplace_back("checkRows");
    if (countOf(code, "setDecalRows(rows)") != 2) problems.emplace_back("setDecalRows");
    return problems;
}

std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

// T15 (e): visibility_renderer.cpp: each rows read once, on the line after its pass's masks read.
std::vector<std::string> visibilityProblems(const std::string& source) {
    std::vector<std::string> problems;
    const std::string dispatchRead = "if (decalRows_.valid()) b.read(decalRows_, Usage::ShaderRead, StageDispatch);";
    const std::string fragmentRead = "if (decalRows_.valid()) b.read(decalRows_, Usage::ShaderRead, StageFragment);";
    if (countOf(source, dispatchRead) != 1) problems.emplace_back("the Dispatch rows read");
    if (countOf(source, fragmentRead) != 1) problems.emplace_back("the Fragment rows read");
    const std::vector<std::string> lines = linesOf(source);
    bool dispatchOk = false, fragmentOk = false;
    for (size_t i = 0; i + 1 < lines.size(); ++i) {
        if (lines[i].find("b.read(decalMasks_, Usage::ShaderRead, StageDispatch);") != std::string::npos &&
            lines[i + 1].find(dispatchRead) != std::string::npos)
            dispatchOk = true;
        if (lines[i].find("b.read(decalMasks_, Usage::ShaderRead, StageFragment);") != std::string::npos &&
            lines[i + 1].find(fragmentRead) != std::string::npos)
            fragmentOk = true;
    }
    if (!dispatchOk) problems.emplace_back("the Dispatch read is not right after the masks read of Material resolve");
    if (!fragmentOk) problems.emplace_back("the Fragment read is not right after the masks read of the overflow fallback");
    return problems;
}

// T15 (e): direct_lighting_passes.cpp: the guides line holds the Dispatch read, the receivers line the Fragment read.
std::vector<std::string> directProblems(const std::string& source) {
    std::vector<std::string> problems;
    const std::string dispatchRead = "if(decalRows.valid())b.read(decalRows,Usage::ShaderRead,StageDispatch);";
    const std::string fragmentRead = "if(decalRows.valid())b.read(decalRows,Usage::ShaderRead,StageFragment);";
    if (countOf(source, dispatchRead) != 1) problems.emplace_back("the Dispatch rows read");
    if (countOf(source, fragmentRead) != 1) problems.emplace_back("the Fragment rows read");
    if (lineHolding(source, "\"Pre-resolve material lighting guides\"").find(dispatchRead) == std::string::npos) problems.emplace_back("guides line");
    if (lineHolding(source, "\"Indexed overflow material receivers\"").find(fragmentRead) == std::string::npos) problems.emplace_back("receivers line");
    return problems;
}

std::string swapped(std::string text, const std::string& a, const std::string& b) {
    const std::string marker = "\x01";
    size_t at = 0;
    while ((at = text.find(a, at)) != std::string::npos) text.replace(at, a.size(), marker);
    while ((at = text.find(b)) != std::string::npos) text.replace(at, b.size(), a);
    while ((at = text.find(marker)) != std::string::npos) text.replace(at, 1, b);
    return text;
}

} // namespace

TEST_CASE("F16 41 T15c: decal_passes.cpp activates the rows pass, joins readiness and binds the instance buffer") {
    const std::string source = readSource("src/platform/metal/decal_passes.cpp");
    CHECK(passesProblems(source).empty());
    // Canary: activateRows without the readiness push.
    CHECK_FALSE(passesProblems(replacedOnce(source, "    readiness_.push_back(rowsPipeline_);\n", "")).empty());
    // Canary: the presence decided before the update.
    CHECK_FALSE(passesProblems(replacedOnce(replacedOnce(source, "    state_.setRowsPresent(state_.present() && hasAttachedRow(uploadedRows()));", ""),
                                            "    state_.update(static_cast<u32>(table_.rows.size()), ready() && sitesReady_);",
                                            "    state_.setRowsPresent(state_.present() && hasAttachedRow(uploadedRows()));\n    state_.update(static_cast<u32>(table_.rows.size()), ready() && sitesReady_);"))
                    .empty());
}

TEST_CASE("F16 41 T15d: the lane calls the rows check and gives both readers the rows") {
    const std::string source = readSource("src/app/engine_f16_decals.cpp");
    CHECK(lanePassesProblems(source).empty());
    CHECK_FALSE(lanePassesProblems(replacedOnce(source, "    if (directLighting_) directLighting_->setDecalRows(rows);\n", "")).empty());
}

TEST_CASE("F16 41 T15e: the readers declare the resolved rows next to their mask reads") {
    const std::string visibility = readSource("src/platform/metal/visibility_renderer.cpp");
    CHECK(visibilityProblems(visibility).empty());
    CHECK_FALSE(visibilityProblems(swapped(visibility, "b.read(decalRows_, Usage::ShaderRead, StageDispatch);", "b.read(decalRows_, Usage::ShaderRead, StageFragment);")).empty());
    const std::string direct = readSource("src/platform/metal/direct_lighting_passes.cpp");
    CHECK(directProblems(direct).empty());
    CHECK_FALSE(directProblems(swapped(direct, "b.read(decalRows,Usage::ShaderRead,StageDispatch);", "b.read(decalRows,Usage::ShaderRead,StageFragment);")).empty());
}
