// F16 closure round (attempt 7, WP OIT5, review R1 and the second review): the transparent order ICB is sized and executed on a PROVEN
// upper bound of the frame's ordered pairs (renderer/transparent_list.h transparentOrderBound) instead of every scene-store slot.  The
// owner's decision after the second review: guard = detection, bound proven -- the no-truncation argument is pairs <= min(B, slots) on
// every route and gate state (B counts only the instances that can be candidates under the CURRENT routing), and a short frame draws no
// partial list and is counted.  Behavioural tests on the portable rules and on a real SceneStore (the mirror the GPU reads); every
// expected value is typed from the scene below or computed by hand, none is produced by the code under test.  No GPU.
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
#include "core/oit_order.h"
#include "testbench/transparency_validation.h"

#include "null_texture_manager.h"
#include "support/bench_clock.h"

#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>

using namespace phosphor;

namespace {

constexpr u32 FEATURE = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;

// The list bits a frame's kernels can run with under the routing settings (store.setTransmissionRouting(enabled, routeAll)), by the
// engine's own rule: transparencyListBits(wanted, rasterTransportInstances, transmissionRouteAll()) -- rasterTransportInstances is 0
// unless routing is enabled, transmissionRouteAll() is enabled && routeAll.  The gate bits (pending routed instances, also 0 without
// routing) produce the same set.
std::vector<u32> reachableBits(bool enabled, bool routeAll) {
    std::set<u32> bits;
    for (bool wanted : {false, true})
        for (u32 rt : enabled ? std::vector<u32>{0u, 1u} : std::vector<u32>{0u}) bits.insert(transparencyListBits(wanted, rt, enabled && routeAll));
    return {bits.begin(), bits.end()};
}

// --- the store fixture (a copy of tests/test_transmission_route.cpp's World) ---------------------------------------------------
struct World {
    GpuScene   scene;
    ECS        ecs;
    SceneStore store;
    u32        mesh = 0;

    World() {
        const MeshData cube = ProceduralMeshes::generateCube(1.0f);
        mesh = scene.uploadMesh(cube);
    }

    u32 library(const std::string& name, bool blend, bool transmission, bool thick) {
        GPUMaterial g{};
        g.roughness = 0.5f;
        MaterialDescription d;
        d.base.alphaMode = blend ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;
        if (transmission) d.transmission = TransmissionBlock{1.0f};
        if (thick) d.volume = VolumeBlock{.thicknessSource = ThicknessSource::SceneDepth};
        const u32 index = scene.addMaterial(g, d, name, MaterialSupportReport{});
        REQUIRE(scene.setMaterialDescription(index, d));
        return index;
    }

    EntityID instance(u32 materialIndex) {
        const EntityID e = ecs.createEntity();
        ecs.addComponent(e, TransformComponent{
            .local = Trs{.position = glm::vec3(static_cast<float>(e), 0.0f, 0.0f)}.matrix()});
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

// The largest `pairs` over the list bits the routing settings can produce (the frame's bits and the gate bits included).
u32 maxPairs(const SceneStore& store, bool enabled, bool routeAll) {
    u32 m = 0;
    for (u32 bits : reachableBits(enabled, routeAll)) m = std::max(m, pairsOf(store, bits));
    return m;
}

// A CPU stand-in of one overflow frame of the indexed draw: the slots the order ICB's `commands` commands draw (in command order).
std::vector<u32> drawOverflowFrame(u32 commands, const std::vector<u32>& orderedSlots, const std::vector<u32>& admittedBySlot) {
    std::vector<u32> drawn;
    const u32 pairs = static_cast<u32>(orderedSlots.size());
    for (u32 tid = 0; tid < commands; ++tid) {
        const u32 slot = tid < pairs ? orderedSlots[tid] : 0u;
        if (transparentOrderCommandDraws(1u, tid, pairs, tid < pairs ? admittedBySlot[slot] : 0u, commands)) drawn.push_back(slot);
    }
    return drawn;
}

} // namespace

TEST_CASE("F16 closure OIT5 second review: candidateTransparent implies candidateTransparentRouted for every reachable list bits") {
    CHECK(reachableBits(false, false) == std::vector<u32>{0u, 1u});
    CHECK(reachableBits(false, true) == std::vector<u32>{0u, 1u}); // routeAll without routing: no route bit
    CHECK(reachableBits(true, false) == std::vector<u32>{0u, 1u, 3u});
    CHECK(reachableBits(true, true) == std::vector<u32>{0u, 1u, 7u});
    const std::vector<u32> parts = {MATERIAL_FLAG_BLEND, MATERIAL_FLAG_SCENE_THICKNESS, FEATURE, MATERIAL_FLAG_DOUBLE_SIDED,
                                    MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT};
    u32 admitted = 0;
    for (u32 mask = 0; mask < (1u << parts.size()); ++mask) {
        u32 flags = 0;
        for (size_t i = 0; i < parts.size(); ++i)
            if (mask & (1u << i)) flags |= parts[i];
        for (bool enabled : {false, true}) {
            for (bool routeAll : {false, true}) {
                CAPTURE(flags);
                CAPTURE(enabled);
                CAPTURE(routeAll);
                // The hand rule: blended, or transmissive with routing enabled and (scene thickness or route-all).
                const bool hand = (flags & MATERIAL_FLAG_BLEND) != 0u ||
                                  (enabled && (flags & FEATURE) != 0u && ((flags & MATERIAL_FLAG_SCENE_THICKNESS) != 0u || routeAll));
                CHECK(candidateTransparentRouted(flags, enabled, routeAll) == hand);
                for (u32 bits : reachableBits(enabled, routeAll)) {
                    CAPTURE(bits);
                    if (candidateTransparent(flags, bits)) {
                        CHECK(candidateTransparentRouted(flags, enabled, routeAll));
                        ++admitted;
                    }
                }
            }
        }
    }
    CHECK(admitted > 0u);
    // Controls: (1) the implication needs the reachability rule -- under bits 7, which routing-off settings never produce, a transmissive
    // opaque material is a candidate that the narrowed predicate does not count; (2) an unrouted transmissive material (routing on, no
    // route-all, neither blended nor thick) is never a candidate under the reachable bits and is not counted (no useless growth);
    // (3) a thick or double-sided non-transmissive opaque material is never counted.
    CHECK(candidateTransparent(FEATURE, 7u));
    CHECK_FALSE(candidateTransparentRouted(FEATURE, false, false));
    for (u32 bits : reachableBits(true, false)) CHECK_FALSE(candidateTransparent(FEATURE, bits));
    CHECK_FALSE(candidateTransparentRouted(FEATURE, true, false));
    CHECK(candidateTransparentRouted(FEATURE | MATERIAL_FLAG_SCENE_THICKNESS, true, false));
    CHECK_FALSE(candidateTransparentRouted(MATERIAL_FLAG_SCENE_THICKNESS | MATERIAL_FLAG_DOUBLE_SIDED, true, true));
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
    // A: gate open.  Blended, or transmissive and routed by route-all: blend, glass, blend-glass, liquid = 4 (typed).
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 4u);
    TransparentOrderBound b = transparentOrderBound(w.store);
    CHECK(b.slots == w.store.slotCapacity());
    CHECK(b.frame == 4u);
    CHECK(b.capacity == 4u);
    CHECK(pairsOf(w.store, TRANSPARENCY_BLEND) == 2u); // blend, blend-glass
    CHECK(maxPairs(w.store, true, true) == 4u);
    CHECK(maxPairs(w.store, true, true) <= b.frame);

    // B: the gate closes and to-blend becomes blended: the edit is held (stored without the bit), its two instances join the capacity.
    w.store.setBlendGate(false);
    w.edit(toBlend, MaterialAlphaMode::Blend);
    w.sync();
    CHECK(w.store.heldBlendInstanceCount() == 2u);
    b = transparentOrderBound(w.store);
    CHECK(b.frame == 4u);
    CHECK(b.capacity == 6u);
    CHECK(b.capacity <= b.slots);
    CHECK(maxPairs(w.store, true, true) <= b.frame);
    const u32 capacityBeforeOpening = b.capacity;

    // C: the gate opens: the held edit is applied in this sync; the new frame bound fits the capacity allocated before (no growth).
    w.store.setBlendGate(true);
    w.sync();
    b = transparentOrderBound(w.store);
    CHECK(b.frame == 6u);
    CHECK(b.frame <= capacityBeforeOpening);
    CHECK(pairsOf(w.store, TRANSPARENCY_BLEND) == 4u); // blend, blend-glass, to-blend x2
    CHECK(maxPairs(w.store, true, true) <= b.frame);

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
    CHECK(maxPairs(w.store, true, true) <= transparentOrderBound(w.store).frame);

    // F: blend-glass loses BLEND but stays transmissive and routed by route-all (no change); to-blend loses BLEND and is not
    // transmissive (-2).
    w.edit(blendGlass, MaterialAlphaMode::Opaque);
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 5u);
    CHECK(maxPairs(w.store, true, true) <= transparentOrderBound(w.store).frame);
    w.edit(toBlend, MaterialAlphaMode::Opaque);
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 3u);
    CHECK(maxPairs(w.store, true, true) <= transparentOrderBound(w.store).frame);
}

TEST_CASE("F16 closure OIT5 second review: unrouted transmissive instances never raise the bound, and it still holds the pairs") {
    // The same seven instances under the two narrower routing settings; verifyAgainstEcs (the brute force of the narrowed count) runs
    // at every sync.  Typed counts: blended = blend, blend-glass (2); thick transmissive = liquid (1); plain transmissive = glass (1).
    struct Case {
        bool enabled, routeAll;
        u32  expected;
    };
    for (const Case c : {Case{false, false, 2u}, Case{false, true, 2u}, Case{true, false, 3u}, Case{true, true, 4u}}) {
        CAPTURE(c.enabled);
        CAPTURE(c.routeAll);
        World w;
        const u32 opaque     = w.library("opaque", false, false, false);
        const u32 blend      = w.library("blend", true, false, false);
        const u32 glass      = w.library("glass", false, true, false);
        const u32 blendGlass = w.library("blend-glass", true, true, false);
        const u32 liquid     = w.library("liquid", false, true, true);
        (void)w.instance(opaque);
        (void)w.instance(blend);
        const EntityID g1 = w.instance(glass);
        (void)w.instance(blendGlass);
        (void)w.instance(liquid);
        w.store.setTransmissionRouting(c.enabled, c.routeAll);
        w.sync();
        CHECK(w.store.transparentCandidateInstances() == c.expected);
        CHECK(maxPairs(w.store, c.enabled, c.routeAll) == c.expected); // tight on the reachable bits
        // Spawning more plain transmissive instances into recycled slots (a destroyed one first) raises the bound only where they are routed.
        w.ecs.destroyEntity(g1);
        w.sync();
        for (int i = 0; i < 3; ++i) (void)w.instance(glass);
        w.sync();
        const u32 routedGlass = c.enabled && c.routeAll ? 3u : 0u;
        const u32 before      = c.expected - (c.enabled && c.routeAll ? 1u : 0u);
        CHECK(w.store.transparentCandidateInstances() == before + routedGlass);
        CHECK(maxPairs(w.store, c.enabled, c.routeAll) <= transparentOrderBound(w.store).frame);
        const TransparentListFacts facts = transparentListFacts(true, true, w.store);
        CHECK(pairsOf(w.store, transparentListBits(facts)) <= transparentOrderBound(w.store).frame);
        CHECK(pairsOf(w.store, transparentGateBits(facts)) <= transparentOrderBound(w.store).frame);
    }
}

TEST_CASE("F16 closure OIT5 third review item 2: a routing change after a build recounts B and every routed count") {
    // The seven-instance scene of the case above, built with routing off, then toggled through every setting with no other edit:
    // each setting's counts must equal a store built with that setting from the start (and verifyAgainstEcs' brute force).
    struct Case {
        bool enabled, routeAll;
        u32  expected;
    };
    World w;
    const u32 opaque     = w.library("opaque", false, false, false);
    const u32 blend      = w.library("blend", true, false, false);
    const u32 glass      = w.library("glass", false, true, false);
    const u32 blendGlass = w.library("blend-glass", true, true, false);
    const u32 liquid     = w.library("liquid", false, true, true);
    for (u32 m : {opaque, blend, glass, blendGlass, liquid}) (void)w.instance(m);
    (void)w.instance(glass);
    (void)w.instance(blend);
    w.store.setTransmissionRouting(false, false);
    w.sync();
    CHECK(w.store.transparentCandidateInstances() == 3u); // blend x2, blend-glass
    for (const Case c : {Case{true, true, 6u}, Case{true, false, 4u}, Case{false, true, 3u}, Case{true, true, 6u}, Case{false, false, 3u}}) {
        CAPTURE(c.enabled);
        CAPTURE(c.routeAll);
        w.store.setTransmissionRouting(c.enabled, c.routeAll); // after the build: no instance or material write follows
        CHECK(w.store.transparentCandidateInstances() == c.expected);
        CHECK(transparentOrderBound(w.store).frame == std::min(c.expected, w.store.slotCapacity()));
        CHECK(maxPairs(w.store, c.enabled, c.routeAll) == c.expected);
        // The reference: a store built with this setting from the start.
        World fresh;
        const u32 o2 = fresh.library("opaque", false, false, false), b2 = fresh.library("blend", true, false, false);
        const u32 g2 = fresh.library("glass", false, true, false), bg2 = fresh.library("blend-glass", true, true, false);
        const u32 l2 = fresh.library("liquid", false, true, true);
        for (u32 m : {o2, b2, g2, bg2, l2}) (void)fresh.instance(m);
        (void)fresh.instance(g2);
        (void)fresh.instance(b2);
        fresh.store.setTransmissionRouting(c.enabled, c.routeAll);
        fresh.sync();
        CHECK(w.store.transparentCandidateInstances() == fresh.store.transparentCandidateInstances());
        CHECK(w.store.rasterTransportInstances() == fresh.store.rasterTransportInstances());
        CHECK(w.store.rasterTransportMaterials() == fresh.store.rasterTransportMaterials());
        CHECK(w.store.rasterVolumeInstances() == fresh.store.rasterVolumeInstances());
        CHECK(w.store.liquidInstances() == fresh.store.liquidInstances());
        w.sync(); // a sync with no change: verifyAgainstEcs' brute-force count agrees
    }
}

TEST_CASE("F16 closure OIT5 R1 / second review 1(c): the order ICB's sizing, clamped to the slot capacity, and the frame's commands") {
    CHECK(TRANSPARENT_ORDER_MIN_COMMANDS == 64u);
    CHECK(transparentOrderIcbCommands(0u, 0u, 22144u) == 64u);
    CHECK(transparentOrderIcbCommands(0u, 10u, 22144u) == 64u);
    CHECK(transparentOrderIcbCommands(0u, 346u, 22144u) == 519u);  // 346 + 173
    CHECK(transparentOrderIcbCommands(519u, 400u, 22144u) == 519u); // grow only
    CHECK(transparentOrderIcbCommands(519u, 519u, 22144u) == 519u);
    CHECK(transparentOrderIcbCommands(519u, 520u, 22144u) == 780u); // 520 + 260
    // The slot-capacity clamp: neither the x1.5 growth nor the 64 minimum exceeds the slots, the need itself is clamped too.
    CHECK(transparentOrderIcbCommands(0u, 346u, 400u) == 400u);    // 519 clamped
    CHECK(transparentOrderIcbCommands(0u, 10u, 40u) == 40u);       // 64 clamped
    CHECK(transparentOrderIcbCommands(64u, 100u, 80u) == 80u);     // need 80 (clamped) > 64: 120 clamped to 80
    CHECK(transparentOrderIcbCommands(80u, 100u, 80u) == 80u);     // the clamped need is held: no growth
    CHECK(transparentOrderIcbCommands(0u, 5000u, 3000u) == 3000u);
    CHECK(transparentOrderIcbCommands(0u, 0u, 0u) == 1u);          // at least one command
    CHECK(transparentOrderFrameCommands(346u, 22144u, false) == 346u);
    CHECK(transparentOrderFrameCommands(346u, 100u, false) == 100u); // the pairs never exceed the slots
    CHECK(transparentOrderFrameCommands(346u, 22144u, true) == 1u);   // the ocount control
    CHECK(transparentOrderFrameCommands(0u, 10u, true) == 0u);
    // Every frame's commands fit an allocation made for its bound (the logic_error of MeshRenderer::prepareFrame never fires).
    for (u32 slots : {1u, 7u, 40u, 64u, 100u, 22144u})
        for (u32 frame = 0; frame <= slots && frame <= 200u; ++frame) {
            CAPTURE(slots);
            CAPTURE(frame);
            CHECK(transparentOrderFrameCommands(frame, slots, false) <= transparentOrderIcbCommands(0u, frame, slots));
            CHECK(transparentOrderIcbCommands(0u, frame, slots) <= slots);
        }
}

TEST_CASE("F16 closure OIT5 second review: the bound holds the pairs exhaustively; a short frame draws no partial list and is counted") {
    // (1) Exhaustive bound: every assignment of six material patterns to a six-slot scene, every routing setting, every reachable list
    // bits value: the frame's commands transparentOrderFrameCommands(B, slots) hold the pairs (B = the candidateTransparentRouted count,
    // what SceneStore::transparentCandidateInstances keeps), so transparentOrderShortfall is 0 -- the no-truncation argument.
    const std::array<u32, 6> patterns = {0u, MATERIAL_FLAG_BLEND, FEATURE, FEATURE | MATERIAL_FLAG_SCENE_THICKNESS, FEATURE | MATERIAL_FLAG_BLEND,
                                         MATERIAL_FLAG_SCENE_THICKNESS};
    constexpr u32 SLOTS = 6;
    u32 scenes = 0, blendOnlyShort = 0, unreachableShort = 0;
    std::array<u32, SLOTS> pick{};
    for (u32 code = 0; code < 46656u; ++code) { // 6^6
        u32 c = code;
        for (u32 s = 0; s < SLOTS; ++s) {
            pick[s] = patterns[c % 6u];
            c /= 6u;
        }
        for (bool enabled : {false, true})
            for (bool routeAll : {false, true}) {
                u32 bound = 0, blended = 0;
                for (u32 f : pick) {
                    bound += candidateTransparentRouted(f, enabled, routeAll) ? 1u : 0u;
                    blended += (f & MATERIAL_FLAG_BLEND) != 0u ? 1u : 0u;
                }
                const u32 commands = transparentOrderFrameCommands(bound, SLOTS, false);
                for (u32 bits : reachableBits(enabled, routeAll)) {
                    u32 pairs = 0;
                    for (u32 f : pick) pairs += candidateTransparent(f, bits) ? 1u : 0u;
                    if (transparentOrderShortfall(pairs, commands) != 0u) {
                        CAPTURE(code);
                        CAPTURE(bits);
                        FAIL("the bound is below the pairs");
                    }
                    if (transparentOrderShort(pairs, transparentOrderFrameCommands(blended, SLOTS, false))) ++blendOnlyShort;
                    ++scenes;
                }
                // Control: an unreachable bits value (7 with routing off) is not covered by the narrowed bound.
                u32 pairs7 = 0;
                for (u32 f : pick) pairs7 += candidateTransparent(f, 7u) ? 1u : 0u;
                if (!enabled && transparentOrderShort(pairs7, commands)) ++unreachableShort;
            }
    }
    CHECK(scenes > 0u);
    // Controls of (1): a bound on the blended route alone and the bits that the routing never produces both come out short somewhere,
    // so the exhaustive check can fail.
    CHECK(blendOnlyShort > 0u);
    CHECK(unreachableShort > 0u);

    // (2) Detection: exhaustive over the commands and the pairs of a six-slot overflow frame, two cap patterns (renderer/
    // transparent_cap_math.h: 1 for a listed slot it admits, 0 for a skipped one and for every unlisted slot).  Commands holding the
    // pairs draw every admitted ordered slot once, in the list's order; a short frame draws nothing (never a partial list) and its
    // shortfall is the excess.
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
                const std::vector<u32> drawn = drawOverflowFrame(commands, ordered, admitted);
                if (pairs > commands) {
                    CHECK(drawn.empty()); // no partial list
                    CHECK(transparentOrderShort(pairs, commands));
                    CHECK(transparentOrderShortfall(pairs, commands) == pairs - commands);
                } else {
                    CHECK(drawn == expected); // the list's order, nothing truncated
                    CHECK_FALSE(transparentOrderShort(pairs, commands));
                    CHECK(transparentOrderShortfall(pairs, commands) == 0u);
                }
            }
        }
    }
    // Control: the rule without the short term (attempt 7's first form) on a short frame draws the first `commands` pairs -- the partial
    // list the short term removes.
    const auto unguarded = [](u32 gate, u32 entry, u32 pairs, u32 admitted) { return gate != 0u && entry < pairs && admitted != 0u; };
    u32 drawnUnguarded = 0;
    for (u32 tid = 0; tid < 2u; ++tid) drawnUnguarded += unguarded(1u, tid, 6u, 1u) ? 1u : 0u;
    CHECK(drawnUnguarded == 2u);
    CHECK_FALSE(transparentOrderCommandDraws(1u, 0u, 6u, 1u, 2u));
    CHECK(transparentOrderCommandDraws(1u, 0u, 6u, 1u, 6u));
    CHECK_FALSE(transparentOrderCommandDraws(0u, 0u, 6u, 1u, 6u)); // a normal frame: every command reset
}

namespace {
// F16 closure (OIT5, second review 1(e)): an activation rig built into its own world (the world first, then the bench), synced and
// verified like tests/test_blend_gate.cpp's RigWorld.
struct ActivationRig {
    GpuScene                 scene;
    ECS                      ecs;
    SceneStore               store;
    test::NullTextureManager textures;
    TransparencyValidation   bench;
    BenchClock               clock;
    ActivationRig(const std::string& name, u32 every, bool gateOpen) : bench(name, OitOrder{}, every) {
        store.setBlendGate(gateOpen);
        bench.setup(ecs, scene, textures);
    }
    void sync() {
        store.sync(ecs, scene);
        const std::string v = store.verifyAgainstEcs(ecs, scene);
        REQUIRE_MESSAGE(v.empty(), v);
        ecs.endFrame();
    }
    [[nodiscard]] u32 need() const {
        const TransparentOrderBound b = transparentOrderBound(store);
        return std::max(b.capacity, b.frame);
    }
};

std::set<u32> slotsOf(const SceneStore& store, std::span<const EntityID> entities) {
    std::set<u32> slots;
    for (EntityID e : entities) slots.insert(store.slotOf(e));
    return slots;
}
} // namespace

TEST_CASE("F16 closure OIT5 second review 1(e): activation-toggle/grow=1 -- a run-time BLEND edit, then blended instances in recycled slots "
          "outgrow the order ICB") {
    constexpr u32 every = 5u;
    constexpr u32 small = TransparencyValidation::ActivationGrowColumns * TransparencyValidation::ActivationGrowRows;
    static_assert(small + 1u > TRANSPARENT_ORDER_MIN_COMMANDS, "the spawn must outgrow the order ICB of the first activation");
    for (bool gateOpen : {true, false}) {
        CAPTURE(gateOpen);
        ActivationRig r("activation-toggle/grow=1", every, gateOpen);
        r.sync();
        const u32 slots        = r.store.slotCapacity();
        const size_t materials = r.store.materials().size();
        const size_t buckets   = r.store.buckets().size();
        REQUIRE(r.bench.activationGrowSpheres().size() == small);
        const std::vector<EntityID> firstIds(r.bench.activationGrowSpheres().begin(), r.bench.activationGrowSpheres().end());
        const std::set<u32> firstSlots = slotsOf(r.store, firstIds);
        CHECK(r.need() == 0u); // no transparent instance at the load: no order ICB yet
        u32 icb = 0, grownAt = 0, firstAt = 0;
        for (u32 update = 1; update <= 2u * every + 3u; ++update) {
            CAPTURE(update);
            r.bench.update(r.clock.advance(1.0f / 60.0f), r.ecs);
            r.sync();
            // Recycled: no slot, material record or bucket is added by the edits (no store growth, no GPU buffer growth).
            CHECK(r.store.slotCapacity() == slots);
            CHECK(r.store.materials().size() == materials);
            CHECK(r.store.buckets().size() == buckets);
            const u32 want = update < every ? 0u : update <= 2u * every ? 1u : small + 1u;
            CHECK(r.need() == want);
            if (r.need() == 0u) continue;
            // The engine's sizing in the frame's listed request (MeshRenderer::ensureTransparentOrderIcbs).
            const u32 next = transparentOrderIcbCommands(icb, r.need(), transparentOrderBound(r.store).slots);
            if (icb == 0u) firstAt = update;
            else if (next != icb) grownAt = update;
            icb = next;
            CHECK(transparentOrderBound(r.store).frame <= icb); // the frame's pairs never exceed the commands
        }
        CHECK(firstAt == every);
        CHECK(grownAt == 2u * every + 1u);
        CHECK(icb == std::min<u32>((small + 1u) + (small + 1u) / 2u, slots));
        CHECK(icb > TRANSPARENT_ORDER_MIN_COMMANDS);
        // The spawned spheres took the destroyed ones' slots (the same bucket, its holes) and ids.
        const std::vector<EntityID> spawned(r.bench.activationGrowSpheres().begin(), r.bench.activationGrowSpheres().end());
        CHECK(spawned.size() == small);
        CHECK(slotsOf(r.store, spawned) == firstSlots);
        CHECK(std::set<EntityID>(spawned.begin(), spawned.end()) == std::set<EntityID>(firstIds.begin(), firstIds.end()));
        if (!gateOpen) { // held: the bound's capacity covered them; opening the gate applies every held edit within the commands
            CHECK(r.store.heldBlendInstanceCount() == small + 1u);
            CHECK(transparentOrderBound(r.store).frame == 0u);
            r.store.setBlendGate(true);
            r.sync();
            CHECK(transparentOrderBound(r.store).frame == small + 1u);
            CHECK(transparentOrderBound(r.store).frame <= icb);
        }
    }
    // Control (code under test): the plain activation-toggle rig never outgrows the first activation's order ICB.
    ActivationRig plain("activation-toggle", every, true);
    plain.sync();
    u32 icb = 0;
    for (u32 update = 1; update <= 2u * every + 3u; ++update) {
        plain.bench.update(plain.clock.advance(1.0f / 60.0f), plain.ecs);
        plain.sync();
        if (plain.need() != 0u) icb = transparentOrderIcbCommands(icb, plain.need(), transparentOrderBound(plain.store).slots);
    }
    CHECK(plain.bench.activationGrowSpheres().empty());
    CHECK(icb == std::min(TRANSPARENT_ORDER_MIN_COMMANDS, plain.store.slotCapacity()));
}
