// F16 closure round (attempt 7, WP OIT5, review R1): the transparent order ICB is sized and executed on a PROVEN upper bound of the
// frame's ordered pairs (renderer/transparent_list.h transparentOrderBound) instead of every scene-store slot, and the GPU guard never
// truncates the list when the bound is broken.  Behavioural tests on the portable rules and on a real SceneStore (the mirror the GPU
// reads); every expected value is typed from the scene below or computed by hand, none is produced by the code under test.  No GPU.
#include <doctest/doctest.h>

#include "renderer/gpu_scene.h"
#include "renderer/gpu_types.h"
#include "renderer/material_description.h"
#include "renderer/material_support.h"
#include "renderer/scene_store.h"
#include "renderer/transmission_route.h"
#include "renderer/transparent_candidates.h"
#include "renderer/transparent_list.h"
#include "renderer/transparent_order_math.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include "scene/procedural.h"

#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 FEATURE = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;

// --- the store fixture (a copy of tests/test_transmission_route.cpp's World) ---------------------------------------------------
struct World {
    GpuScene   scene;
    ECS        ecs;
    SceneStore store;
    u32        mesh = 0;

    World() {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        mesh = scene.uploadMesh(cube.positions, cube.normals, cube.tangents, cube.uvs, cube.indices);
    }

    u32 library(const std::string& name, bool blend, bool transmission, bool thick) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        if (thick) g.flags |= MATERIAL_FLAG_SCENE_THICKNESS;
        MaterialDescription d;
        d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        if (transmission) d.transmission = TransmissionBlock{1.0f};
        const u32 index = scene.addMaterial(g, d, name, MaterialSupportReport{});
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    }

    EntityID instance(u32 materialIndex) {
        const EntityID e = ecs.createEntity();
        TransformComponent xf{};
        xf.position = glm::vec3(static_cast<float>(e), 0.0f, 0.0f);
        xf.updateMatrix();
        ecs.addComponent(e, TransformComponent(xf));
        MeshInstanceComponent mi{};
        mi.meshHandle    = mesh;
        mi.materialIndex = materialIndex;
        mi.setVisible(true);
        ecs.addComponent(e, MeshInstanceComponent(mi));
        return e;
    }

    void edit(u32 index, MaterialAlphaMode mode) {
        MaterialDescription d = scene.materialDescriptions()[index];
        d.base.alphaMode = mode;
        REQUIRE(scene.setMaterialDescription(index, d));
    }

    void sync() {
        store.sync(ecs, scene);
        const std::string v = store.verifyAgainstEcs(ecs, scene); // includes the brute-force transparent-candidate count
        REQUIRE_MESSAGE(v.empty(), v);
        ecs.endFrame();
    }
};

// The kernels' `pairs` on the store's mirror (what the GPU reads): valid slots whose applied material candidateTransparent admits
// under `bits` (every slot is kept and the cube writes meshlets, so the scene flags and the weight add no condition here).
u32 pairsOf(const SceneStore& store, u32 bits) {
    const auto materials = store.materials();
    u32 n = 0;
    for (const GPUInstance& gi : store.instances()) {
        if ((gi.flags & INSTANCE_FLAG_VALID) == 0u) continue;
        REQUIRE(gi.materialIndex < materials.size());
        if (candidateTransparent(materials[gi.materialIndex].flags, bits)) ++n;
    }
    return n;
}

// The largest `pairs` over every list-bits value (the four bits of constant 28), the frame's bits and the gate bits included.
u32 maxPairs(const SceneStore& store) {
    u32 m = 0;
    for (u32 bits = 0; bits < 16u; ++bits) m = std::max(m, pairsOf(store, bits));
    return m;
}

// A CPU stand-in of one overflow frame of the indexed draw: the slots the order ICB's `commands` commands draw (in command order) and
// the slots the guard's fallback (the F5 ICB through the fallback admission words) draws.
struct IndexedDraw {
    std::vector<u32> ordered;
    std::vector<u32> fallback;
};
IndexedDraw drawOverflowFrame(u32 commands, const std::vector<u32>& orderedSlots, const std::vector<u32>& admittedBySlot) {
    IndexedDraw d;
    const u32 pairs = static_cast<u32>(orderedSlots.size());
    for (u32 tid = 0; tid < commands; ++tid) {
        const u32 slot = tid < pairs ? orderedSlots[tid] : 0u;
        if (transparentOrderCommandDraws(1u, tid, pairs, tid < pairs ? admittedBySlot[slot] : 0u, commands)) d.ordered.push_back(slot);
    }
    for (u32 slot = 0; slot < admittedBySlot.size(); ++slot)
        if (transparentOrderFallbackAdmission(pairs, commands, admittedBySlot[slot]) != 0u) d.fallback.push_back(slot);
    return d;
}

} // namespace

TEST_CASE("F16 closure OIT5 R1: candidateTransparent implies candidateTransparentAnyBits for every flag combination and list bits") {
    const std::vector<u32> parts = {MATERIAL_FLAG_BLEND, MATERIAL_FLAG_SCENE_THICKNESS, FEATURE, MATERIAL_FLAG_DOUBLE_SIDED,
                                    MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT};
    u32 admitted = 0;
    for (u32 mask = 0; mask < (1u << parts.size()); ++mask) {
        u32 flags = 0;
        for (size_t i = 0; i < parts.size(); ++i)
            if (mask & (1u << i)) flags |= parts[i];
        const bool anyBits = (flags & MATERIAL_FLAG_BLEND) != 0u || (flags & FEATURE) != 0u; // the hand rule
        CHECK(candidateTransparentAnyBits(flags) == anyBits);
        for (u32 bits = 0; bits < 16u; ++bits) {
            CAPTURE(flags);
            CAPTURE(bits);
            if (candidateTransparent(flags, bits)) {
                CHECK(candidateTransparentAnyBits(flags));
                ++admitted;
            }
        }
    }
    CHECK(admitted > 0u);
    // Controls: a thick or double-sided non-transmissive opaque material is never a candidate under any bits; the predicate is not
    // the blended route alone (a transmissive opaque material is admitted by bits 7).
    CHECK_FALSE(candidateTransparentAnyBits(MATERIAL_FLAG_SCENE_THICKNESS | MATERIAL_FLAG_DOUBLE_SIDED));
    CHECK(candidateTransparent(FEATURE, 7u));
    CHECK((FEATURE & MATERIAL_FLAG_BLEND) == 0u);
}

TEST_CASE("F16 closure OIT5 R1: the store's bound holds the ordered pairs on every route, and its capacity covers the gate's opening") {
    World w;
    const u32 opaque     = w.library("opaque", false, false, false);
    const u32 blend      = w.library("blend", true, false, false);
    const u32 glass      = w.library("glass", false, true, false);
    const u32 blendGlass = w.library("blend-glass", true, true, false);
    const u32 liquid     = w.library("liquid", false, true, true);
    const u32 toBlend    = w.library("to-blend", false, false, false);
    (void)w.instance(opaque);
    const EntityID e1 = w.instance(blend);
    (void)w.instance(glass);
    (void)w.instance(blendGlass);
    (void)w.instance(liquid);
    (void)w.instance(toBlend);
    (void)w.instance(toBlend);

    // Routing with routeAll is a load-time configuration (set before the first sync, as the engine does): every route of the list
    // bits admits its instances in the steps below.
    w.store.setTransmissionRouting(true, true);
    // A: gate open.  Blended or transmissive: blend, glass, blend-glass, liquid = 4 (typed).
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 4u);
    TransparentOrderBound b = transparentOrderBound(w.store);
    CHECK(b.frame == 4u);
    CHECK(b.capacity == 4u);
    CHECK(pairsOf(w.store, TRANSPARENCY_BLEND) == 2u); // blend, blend-glass
    CHECK(maxPairs(w.store) == 4u);
    CHECK(maxPairs(w.store) <= b.frame);

    // B: the gate closes and to-blend becomes blended: the edit is held (stored without the bit), its two instances join the capacity.
    w.store.setBlendGate(false);
    w.edit(toBlend, MaterialAlphaMode::Blend);
    w.sync();
    CHECK(w.store.heldBlendInstanceCount() == 2u);
    b = transparentOrderBound(w.store);
    CHECK(b.frame == 4u);
    CHECK(b.capacity == 6u);
    CHECK(maxPairs(w.store) <= b.frame);
    const u32 capacityBeforeOpening = b.capacity;

    // C: the gate opens: the held edit is applied in this sync; the new frame bound fits the capacity allocated before (no growth).
    w.store.setBlendGate(true);
    w.sync();
    b = transparentOrderBound(w.store);
    CHECK(b.frame == 6u);
    CHECK(b.frame <= capacityBeforeOpening);
    CHECK(pairsOf(w.store, TRANSPARENCY_BLEND) == 4u); // blend, blend-glass, to-blend x2
    CHECK(maxPairs(w.store) <= b.frame);

    // D: the frame's bits with routing and routeAll: every route admits its instances; the bound is tight on them.
    const TransparentListFacts facts = transparentListFacts(true, true, w.store);
    const u32 bits = transparentListBits(facts);
    CHECK(bits == 7u);
    CHECK(transparentOrderBound(w.store).frame == 6u);
    CHECK(pairsOf(w.store, bits) == 6u);
    CHECK(pairsOf(w.store, transparentGateBits(facts)) <= 6u);
    // Control: a bound on the blended route alone (the applied BLEND count) truncates the routed frame.
    CHECK(w.store.blendedInstanceCount() == 4u);
    CHECK(pairsOf(w.store, bits) > w.store.blendedInstanceCount());

    // E: an instance leaves; the count follows (verifyAgainstEcs re-counts it by brute force at every sync).
    w.ecs.destroyEntity(e1);
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 5u);
    CHECK(maxPairs(w.store) <= transparentOrderBound(w.store).frame);

    // F: blend-glass loses BLEND but stays transmissive (no change); to-blend loses BLEND and is not transmissive (-2).
    w.edit(blendGlass, MaterialAlphaMode::Opaque);
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 5u);
    CHECK(maxPairs(w.store) <= transparentOrderBound(w.store).frame);
    w.edit(toBlend, MaterialAlphaMode::Opaque);
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 3u);
    CHECK(maxPairs(w.store) <= transparentOrderBound(w.store).frame);
}

TEST_CASE("F16 closure OIT5 R1: the order ICB's sizing and the frame's commands") {
    CHECK(TRANSPARENT_ORDER_MIN_COMMANDS == 64u);
    CHECK(transparentOrderIcbCommands(0u, 0u) == 64u);
    CHECK(transparentOrderIcbCommands(0u, 10u) == 64u);
    CHECK(transparentOrderIcbCommands(0u, 346u) == 519u);  // 346 + 173
    CHECK(transparentOrderIcbCommands(519u, 400u) == 519u); // grow only
    CHECK(transparentOrderIcbCommands(519u, 519u) == 519u);
    CHECK(transparentOrderIcbCommands(519u, 520u) == 780u); // 520 + 260
    CHECK(transparentOrderFrameCommands(346u, 22144u, false) == 346u);
    CHECK(transparentOrderFrameCommands(346u, 100u, false) == 100u); // the pairs never exceed the slots
    CHECK(transparentOrderFrameCommands(346u, 22144u, true) == 1u);   // the ocount control
    CHECK(transparentOrderFrameCommands(0u, 10u, true) == 0u);
}

TEST_CASE("F16 closure OIT5 R1: the guard never truncates the indexed overflow draw") {
    // Exhaustive over the commands and the pairs of a six-slot scene, two cap patterns.  The admission words are the cap's (renderer/
    // transparent_cap_math.h): 1 for a listed slot it admits, 0 for a skipped one and for every unlisted slot (the frame fills them
    // with 0 before transparent_order_prefix writes the listed ones).  On an overflow frame the order ICB and the fallback together
    // draw every admitted ordered slot exactly once, in the list's order whenever the commands hold the pairs.
    const std::vector<u32> list = {4, 0, 3, 1, 5, 2}; // back to front
    for (const std::set<u32>& capSkipped : {std::set<u32>{}, std::set<u32>{3, 5}}) {
        for (u32 pairs = 0; pairs <= list.size(); ++pairs) {
            const std::vector<u32> ordered(list.begin(), list.begin() + pairs);
            std::vector<u32> admitted(6, 0u), expected;
            for (u32 s : ordered) {
                admitted[s] = capSkipped.count(s) != 0u ? 0u : 1u;
                if (admitted[s] != 0u) expected.push_back(s);
            }
            for (u32 commands = 0; commands <= 7u; ++commands) {
                CAPTURE(pairs);
                CAPTURE(commands);
                const IndexedDraw d = drawOverflowFrame(commands, ordered, admitted);
                std::multiset<u32> drawn(d.ordered.begin(), d.ordered.end());
                drawn.insert(d.fallback.begin(), d.fallback.end());
                CHECK(drawn == std::multiset<u32>(expected.begin(), expected.end())); // never truncated, never twice
                if (pairs > commands) {
                    CHECK(d.ordered.empty()); // the guard: every command reset, the F5 ICB draws them (13b's order)
                    CHECK(transparentOrderShort(pairs, commands));
                    CHECK(transparentOrderShortfall(pairs, commands) == pairs - commands);
                } else {
                    CHECK(d.fallback.empty());
                    CHECK(d.ordered == expected); // the list's order
                    CHECK_FALSE(transparentOrderShort(pairs, commands));
                    CHECK(transparentOrderShortfall(pairs, commands) == 0u);
                }
            }
        }
    }
    // Control: the rule without the guard term (attempt 7's first form) on a short frame draws only the first `commands` pairs -- the
    // truncation the guard removes.
    const auto unguarded = [](u32 gate, u32 entry, u32 pairs, u32 admitted) { return gate != 0u && entry < pairs && admitted != 0u; };
    u32 drawnUnguarded = 0;
    for (u32 tid = 0; tid < 2u; ++tid) drawnUnguarded += unguarded(1u, tid, 6u, 1u) ? 1u : 0u;
    CHECK(drawnUnguarded == 2u);
    CHECK_FALSE(transparentOrderCommandDraws(1u, 0u, 6u, 1u, 2u));
    CHECK(transparentOrderCommandDraws(1u, 0u, 6u, 1u, 6u));
    CHECK_FALSE(transparentOrderCommandDraws(0u, 0u, 6u, 1u, 6u)); // a normal frame: every command reset
    CHECK(transparentOrderFallbackAdmission(6u, 2u, 1u) == 1u);
    CHECK(transparentOrderFallbackAdmission(6u, 6u, 1u) == 0u);
    CHECK(transparentOrderFallbackAdmission(6u, 2u, 0u) == 0u);
}
