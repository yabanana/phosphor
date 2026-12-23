#include <doctest/doctest.h>

#include "renderer/material_hold_rules.h"

#include <initializer_list>
#include <optional>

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
        {"the gate covers another union", otherUnion, library({COAT, COAT}), COAT, COAT | BLEND, true, true, false,
         false},
        {"the gate covers this union", exactUnion, library({COAT, COAT}), COAT, COAT | BLEND, true, false, false,
         false},
        {"a routed form added waits whole", CLOSED, library({0}), 0, LIQUID, true, false, true, true},
        {"a routed form already drawn applies", CLOSED, drawsLiquid, 0, LIQUID, true, false, false, false},
        {"a routed form the open half covers applies", OPEN, library({0}), 0, LIQUID, true, false, false, false},
        {"unused material, routed form added", CLOSED, library({LIQUID, 0}), 0, LIQUID, false, false, false, false},
        {"unused material that would move the union", CLOSED, library({0}), 0, LIQUID, false, false, true, true},
        {"a rebuild: a volume waits when none was drawn", CLOSED, {}, 0, LIQUID, false, false, true, true,
         DREW_NO_VOLUME, TRANS | THICK},
        {"a rebuild: a volume applies when one was drawn", CLOSED, {}, 0, LIQUID, false, false, false, false,
         DREW_VOLUME, TRANS | THICK},
        {"a rebuild: a drawn BLEND bit is not new", CLOSED, {}, 0, BLEND, false, false, false, false, DREW_VOLUME,
         BLEND},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.name));
        const GPUMaterial  applied = record(r.applied), desired = record(r.desired), before = record(r.drawnBefore);
        const bool         rebuilt = r.rebuild.active;
        const MaterialHold h =
            materialEdit(r.gates, r.drawn, r.rebuild,
                         {.applied = applied, .desired = desired, .used = r.used, .ownSlot = rebuilt,
                          .drawnBefore = rebuilt ? &before : nullptr});
        CHECK(h.hold == r.hold);
        CHECK(h.routeHold == r.routeHold);
        CHECK(h.keepForm == r.keepForm);
    }
}

TEST_CASE("rf.79.placement_rule") {
    using enum PlacementHold;
    struct Row {
        const char* name = "";
        Gates gates;
        Drawn drawn{};
        Rebuild rebuild{};
        u32  flags = 0;
        bool own = false, unchanged = false, held = false;
        std::optional<u32> freed{}, drawnOwn{};
        bool keptBefore = false;
        PlacementHold expected = Place;
    };
    Drawn drawsLiquid           = library({LIQUID});
    drawsLiquid.routedInstances = drawsLiquid.volumeInstances = 1;

    const Row rows[] = {
        {.name = "an opaque library material", .gates = CLOSED, .drawn = library({0}), .expected = Place},
        {.name = "a routed material waits for the routed half", .gates = CLOSED, .drawn = library({LIQUID}),
         .flags = LIQUID, .expected = Hold},
        {.name = "a routed material already drawn", .gates = CLOSED, .drawn = drawsLiquid, .flags = LIQUID,
         .expected = Place},
        {.name = "a routed material the open half covers", .gates = OPEN, .drawn = library({LIQUID}), .flags = LIQUID,
         .expected = Place},
        {.name = "an entity keeps what it draws", .gates = CLOSED, .drawn = library({LIQUID}), .flags = LIQUID,
         .unchanged = true, .expected = Place},
        {.name = "an own blended record that moves the union waits", .gates = CLOSED, .drawn = library({0}),
         .flags = BLEND | COAT, .own = true, .expected = Hold},
        {.name = "an own blended record that leaves the union as it is", .gates = CLOSED, .drawn = library({COAT}),
         .flags = BLEND | COAT, .own = true, .expected = Place},
        {.name = "once held it stays held", .gates = CLOSED, .drawn = library({COAT}), .flags = BLEND | COAT,
         .own = true, .held = true, .expected = Hold},
        {.name = "an own blended record under open gates", .gates = OPEN, .drawn = library({0}), .flags = BLEND | COAT,
         .own = true, .expected = Place},
        {.name = "a move that frees the last carrier of a bit", .gates = CLOSED, .drawn = library({COAT}),
         .freed = COAT, .expected = Place},
        {.name = "the same move, once held, waits", .gates = CLOSED, .drawn = library({COAT}), .held = true,
         .freed = COAT, .expected = Hold},
        {.name = "a held move that frees one of two carriers", .gates = CLOSED, .drawn = library({COAT, COAT}),
         .held = true, .freed = COAT, .expected = Place},
        {.name = "a rebuild: a volume waits when none was drawn", .gates = CLOSED, .rebuild = DREW_NO_VOLUME,
         .flags = LIQUID, .expected = Hold},
        {.name = "a rebuild: a volume when one was drawn", .gates = CLOSED, .rebuild = DREW_VOLUME, .flags = LIQUID,
         .expected = Place},
        {.name = "a rebuild: an own record drawn before is placed, its edit waits", .gates = CLOSED,
         .rebuild = DREW_NO_VOLUME, .flags = LIQUID, .own = true, .drawnOwn = TRANS | THICK, .expected = Place},
        {.name = "a rebuild: a kept own record stays", .gates = CLOSED, .rebuild = DREW_VOLUME, .drawnOwn = TRANS,
         .keptBefore = true, .expected = HoldOnKeptRecord},
        {.name = "a rebuild: a kept own record is left once every union is final", .gates = OPEN,
         .rebuild = DREW_VOLUME, .drawnOwn = TRANS, .keptBefore = true, .expected = Place},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.name));
        const GPUMaterial m = record(r.flags), freed = record(r.freed.value_or(0)), own = record(r.drawnOwn.value_or(0));
        CHECK(placement(r.gates, r.drawn, r.rebuild,
                        {.record = m, .ownRecord = r.own, .freed = r.freed ? &freed : nullptr, .unchanged = r.unchanged,
                         .held = r.held, .drawnOwn = r.drawnOwn ? &own : nullptr, .keptBefore = r.keptBefore}) ==
              r.expected);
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
    Gates noDepth              = OPEN;
    noDepth.depthCopy          = false;
    Gates blendOnly            = CLOSED;
    blendOnly.blendOpen        = true;
    Drawn drawsGlass           = library({TRANS | BLEND, 0});
    drawsGlass.routedInstances = 1;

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
        held.addRecord(r.gates, record(r.applied), record(r.desired), r.used);
        CHECK(releaseAllowed(r.gates, r.drawn, held) == r.released);
    }
}
