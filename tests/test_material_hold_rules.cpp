#include <doctest/doctest.h>

#include "renderer/material_hold_rules.h"

#include <initializer_list>

using namespace phosphor;
using namespace phosphor::hold;

namespace {

constexpr u32 BLEND  = MATERIAL_FLAG_BLEND;
constexpr u32 THICK  = MATERIAL_FLAG_SCENE_THICKNESS;
constexpr u32 SIDED  = MATERIAL_FLAG_DOUBLE_SIDED;
constexpr u32 COAT   = MATERIAL_FEATURE_CLEARCOAT << MATERIAL_FEATURE_SHIFT;
constexpr u32 TRANS  = MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT;
constexpr u32 VOLUME = MATERIAL_FEATURE_VOLUME << MATERIAL_FEATURE_SHIFT;
constexpr u32 LIQUID = TRANS | VOLUME | THICK; // routed, and a volume boundary

GPUMaterial record(u32 flags) {
    GPUMaterial m{};
    m.flags          = flags;
    m.extensionIndex = 0;
    return m;
}

// The union of these records, none of them on a routed instance.
Drawn library(std::initializer_list<u32> flags) {
    Drawn d;
    for (const u32 f : flags) d.features.count(record(f), +1);
    return d;
}

const Gates OPEN{.routing = true};
const Gates CLOSED{.blendOpen = false, .routedOpen = false, .routing = true};

// Rebuilds of a scene that drew routed instances, volumes among them or not, under the union of a liquid.
constexpr u32 LIQUID_UNION = MATERIAL_FEATURE_TRANSMISSION | MATERIAL_FEATURE_VOLUME;
const Rebuild DREW_VOLUME{.active = true, .hasDrawn = true, .routed = true, .volume = true, .unionBits = LIQUID_UNION};
const Rebuild DREW_NO_VOLUME{.active = true, .hasDrawn = true, .routed = true, .unionBits = LIQUID_UNION};

} // namespace

TEST_CASE("rf.79.material_rule") {
    struct Row {
        const char* name;
        Gates gates;
        Drawn drawn;
        u32  applied, desired;
        bool used;
        bool hold, routeHold, keepForm;
        Rebuild rebuild{};
        u32 drawnBefore = 0; // during a rebuild, the own record of an entity
    };
    Drawn drawsLiquid           = library({LIQUID});
    drawsLiquid.routedInstances = drawsLiquid.volumeInstances = 1;
    Gates never                 = CLOSED;
    never.blendNever            = true;
    Gates otherUnion            = OPEN;
    otherUnion.blendUnion       = TRANS >> MATERIAL_FEATURE_SHIFT;
    Gates exactUnion            = OPEN;
    exactUnion.blendUnion       = COAT >> MATERIAL_FEATURE_SHIFT;

    const Row rows[] = {
        {"an edit with no new form applies", CLOSED, library({0}), 0, SIDED, true, false, false, false},
        {"a removed BLEND bit applies", CLOSED, library({BLEND}), BLEND, 0, true, false, false, false},
        {"a new BLEND bit waits, the rest applies", CLOSED, library({0}), 0, BLEND | SIDED, true, true, false, false},
        {"a new BLEND bit with a new lobe waits whole", CLOSED, library({0}), 0, BLEND | COAT, true, true, false, true},
        {"BLEND that never arrives holds nothing", never, library({0}), 0, BLEND, true, false, false, false},
        {"the gate covers another union", otherUnion, library({COAT, COAT}), COAT, COAT | BLEND, true, true, false, false},
        {"the gate covers this union", exactUnion, library({COAT, COAT}), COAT, COAT | BLEND, true, false, false, false},
        {"a routed form added waits whole", CLOSED, library({0}), 0, LIQUID, true, false, true, true},
        {"a routed form already drawn applies", CLOSED, drawsLiquid, 0, LIQUID, true, false, false, false},
        {"a routed form the open half covers applies", OPEN, library({0}), 0, LIQUID, true, false, false, false},
        {"unused material, routed form added", CLOSED, library({LIQUID, 0}), 0, LIQUID, false, false, false, false},
        {"unused material that would move the union", CLOSED, library({0}), 0, LIQUID, false, false, true, true},
        {"a rebuild: a volume waits when none was drawn", CLOSED, {}, 0, LIQUID, false, false, true, true, DREW_NO_VOLUME, TRANS | THICK},
        {"a rebuild: a volume applies when one was drawn", CLOSED, {}, 0, LIQUID, false, false, false, false, DREW_VOLUME, TRANS | THICK},
        {"a rebuild: a drawn BLEND bit is not new", CLOSED, {}, 0, BLEND, false, false, false, false, DREW_VOLUME, BLEND},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.name));
        const GPUMaterial  applied = record(r.applied), desired = record(r.desired), before = record(r.drawnBefore);
        const bool         rebuilt = r.rebuild.active;
        const MaterialHold h = materialEdit(r.gates, r.drawn, r.rebuild,
                                            {.applied = applied, .desired = desired, .used = r.used, .ownSlot = rebuilt,
                                             .freshSlot = rebuilt, .drawnBlended = rebuilt && (r.drawnBefore & BLEND) != 0u,
                                             .drawnBefore = rebuilt ? &before : nullptr});
        CHECK(h.hold == r.hold);
        CHECK(h.routeHold == r.routeHold);
        CHECK(h.keepForm == r.keepForm);
    }
}

TEST_CASE("rf.79.placement_rule") {
    struct Row {
        const char* name;
        Gates gates;
        Drawn drawn;
        u32  flags;
        bool own, unchanged;
        bool hold;
        Rebuild rebuild{};
    };
    Drawn drawsLiquid           = library({LIQUID});
    drawsLiquid.routedInstances = drawsLiquid.volumeInstances = 1;

    const Row rows[] = {
        {"an opaque library material is placed", CLOSED, library({0}), 0, false, false, false},
        {"a routed material waits for the routed half", CLOSED, library({LIQUID}), LIQUID, false, false, true},
        {"a routed material already drawn is placed", CLOSED, drawsLiquid, LIQUID, false, false, false},
        {"a routed material the open half covers is placed", OPEN, library({LIQUID}), LIQUID, false, false, false},
        {"an entity keeps what it draws", CLOSED, library({LIQUID}), LIQUID, false, true, false},
        {"an own blended record that moves the union waits", CLOSED, library({0}), BLEND | COAT, true, false, true},
        {"an own blended record under open gates is placed", OPEN, library({0}), BLEND | COAT, true, false, false},
        {"a rebuild: a volume waits when none was drawn", CLOSED, {}, LIQUID, false, false, true, DREW_NO_VOLUME},
        {"a rebuild: a volume is placed when one was drawn", CLOSED, {}, LIQUID, false, false, false, DREW_VOLUME},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.name));
        const GPUMaterial   m = record(r.flags);
        const PlacementHold h =
            placement(r.gates, r.drawn, r.rebuild, {.record = m, .ownRecord = r.own, .freshSlot = r.own, .unchanged = r.unchanged});
        CHECK(h.hold == r.hold);
        CHECK_FALSE(h.kept);
    }
}

TEST_CASE("rf.79.release_rule") {
    struct Row {
        const char* name;
        Gates gates;
        Drawn drawn;
        u32  applied, desired;
        bool used;
        bool released;
    };
    Gates noDepth            = OPEN;
    noDepth.depthCopy        = false;
    Gates blendOnly          = CLOSED;
    blendOnly.blendOpen      = true;
    Drawn drawsGlass         = library({TRANS | BLEND, 0});
    drawsGlass.blendMaterials = drawsGlass.routedInstances = 1;

    const Row rows[] = {
        {"BLEND held, gate closed", CLOSED, library({0}), 0, BLEND, true, false},
        {"BLEND held, gate open", OPEN, library({0}), 0, BLEND, true, true},
        {"routed held, routed half closed", blendOnly, library({LIQUID, 0}), 0, LIQUID, true, false},
        {"routed held, both open", OPEN, library({0}), 0, LIQUID, true, true},
        {"volume held, depth copy closed", noDepth, library({0}), 0, LIQUID, true, false},
        {"an unused record does not ask the routed half", blendOnly, library({LIQUID, 0}), 0, LIQUID, false, true},
        {"the union moves and no half covers it", CLOSED, library({0}), 0, COAT, false, false},
        {"the union moves under drawn routed forms", blendOnly, drawsGlass, 0, COAT, false, false},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.name));
        HeldSet held{.after = r.drawn.features};
        held.addRecord(r.gates, record(r.applied), record(r.desired), r.used, true);
        CHECK(releaseAllowed(r.gates, r.drawn, held) == r.released);
    }
}
