#pragma once

// What SceneStore holds back while its gate is closed, and when it lets it go: pure decisions over values.  A delta is held while
// the forms it would draw with are not final.  What is already drawn stays drawn, and the pipeline union (the key of the
// union-keyed pipelines) moves only under a half of the gate that found that exact union final.

#include "core/types.h"
#include "renderer/gpu_types.h"
#include "renderer/material_extension_pack.h"
#include "renderer/material_record.h"
#include "renderer/raster_transport_math.h"
#include "renderer/transmission_route.h"

namespace phosphor::hold {

/// The bits a held edit keeps at their drawn value: every bit that changes the route of a record or the pipeline union.
inline constexpr u32 ROUTE_FORM_BITS = MATERIAL_FLAG_BLEND | MATERIAL_FLAG_SCENE_THICKNESS | DESCRIPTION_FLAGS;

/// The pipeline-union bits one record brings.
[[nodiscard]] inline u32 pipelineFeatures(const GPUMaterial& m) {
    constexpr u32 transforms = MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM;
    return materialFeatureBits(m) | ((m.flags & transforms) != 0u ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u);
}

/// Live records per pipeline-union bit, so that the exact union after a delta can be computed before applying it.
struct FeatureCounts {
    u32  feature[MATERIAL_FEATURE_COUNT] = {};
    u32  transforms = 0;
    bool vertexColors = false;

    void count(const GPUMaterial& m, int delta) {
        const u32 bits = pipelineFeatures(m);
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (bits & (1u << f)) feature[f] += static_cast<u32>(delta);
        if (bits & FEATURE_UNION_TEXTURE_TRANSFORM) transforms += static_cast<u32>(delta);
    }
    [[nodiscard]] u32 featureBits() const {
        u32 u = 0;
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (feature[f] > 0u) u |= 1u << f;
        return u;
    }
    [[nodiscard]] u32 unionBits() const {
        return featureBits() | (transforms > 0u ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u) | (vertexColors ? FEATURE_UNION_VERTEX_COLOR : 0u);
    }
};

/// The settings the decisions read.  A half of the gate is open or closed, and covers one final pipeline union (~0u: every union).
struct Gates {
    bool blendOpen = true;
    u32  blendUnion = ~0u;
    bool routedOpen = true;
    u32  routedUnion = ~0u;
    bool depthCopy = true;      // the opaque depth copy of routed volumes is final
    bool blendNever = false;    // no BLEND form is ever drawn: the bit is stripped, not held
    bool routing = false;       // transmission routing
    bool routeAll = false;
    bool ignoreDrawn = false;   // debug controls: each disables one guarantee so that its check fails
    bool unrouteHeld = false;
    bool rebuildUnroute = false;

    [[nodiscard]] GPUMaterial arriving(GPUMaterial m) const {
        if (blendNever) m.flags &= ~MATERIAL_FLAG_BLEND;
        return m;
    }
    [[nodiscard]] bool routed(const GPUMaterial& m) const {
        return routing && rasterTransportMaterial(m.flags, m.extensionIndex, routeAll);
    }
    [[nodiscard]] bool routedVolume(const GPUMaterial& m) const { return routed(m) && rasterTransportVolumeBoundary(m.flags); }
    /// `in` is routed and `cur` was not, or not as a volume, or without some of its pipeline bits.
    [[nodiscard]] bool routeFormAdded(const GPUMaterial& cur, const GPUMaterial& in) const {
        if (!routed(in)) return false;
        return !routed(cur) || (routedVolume(in) && !routedVolume(cur)) || (pipelineFeatures(in) & ~pipelineFeatures(cur)) != 0u;
    }
    [[nodiscard]] bool blendCovers(u32 u) const { return blendOpen && (blendUnion == ~0u || blendUnion == u); }
    [[nodiscard]] bool routedCovers(u32 u) const { return routedOpen && (routedUnion == ~0u || routedUnion == u); }
    [[nodiscard]] bool blendCoversEvery() const { return blendOpen && blendUnion == ~0u; }
    [[nodiscard]] bool routedCoversEvery() const { return routedOpen && routedUnion == ~0u; }
    /// The union-keyed owners draw every frame: a union moves only if some half found the new one final.
    [[nodiscard]] bool someHalfCovers(u32 u) const { return blendCovers(u) || routedCovers(u); }
};

/// What is drawn now.
struct Drawn {
    FeatureCounts features;
    u32 blendMaterials = 0;
    u32 routedInstances = 0;
    u32 volumeInstances = 0;
};

/// A run-time rebuild places everything again, so while it runs `Drawn` is partial: deltas are compared with what was drawn before.
struct Rebuild {
    bool active = false;
    bool hasDrawn = false; // false in the first build
    bool routed = false;
    bool volume = false;
    u32  unionBits = 0;
};

namespace detail {

struct Context {
    const Gates&   gates;
    const Drawn&   drawn;
    const Rebuild& rebuild;

    [[nodiscard]] bool growsDrawnUnion(const GPUMaterial& in) const {
        return rebuild.active && rebuild.hasDrawn && (pipelineFeatures(in) & ~rebuild.unionBits) != 0u;
    }
    [[nodiscard]] bool growthCovered() const { return gates.blendCoversEvery() && gates.routedCoversEvery(); }

    // A delta that moves the union on its own is covered only by halves that cover every union: another delta of the same sync
    // could move the union again, away from an exact cover.
    [[nodiscard]] bool blendCovered(u32 unionAfter, const GPUMaterial& in) const {
        if (!gates.blendOpen) return false;
        if (rebuild.active) return gates.blendUnion == ~0u || !growsDrawnUnion(in) || growthCovered();
        if (unionAfter == drawn.features.unionBits()) return gates.blendCovers(unionAfter);
        return gates.blendUnion == ~0u && (drawn.routedInstances == 0u || gates.routedCoversEvery());
    }
    [[nodiscard]] bool routeCovered(const GPUMaterial& in, u32 unionAfter) const {
        if (!gates.routedOpen || (gates.routedVolume(in) && !gates.depthCopy)) return false;
        if (rebuild.active)
            return gates.routedUnion == ~0u ||
                   ((pipelineFeatures(in) & ~gates.routedUnion) == 0u && (!growsDrawnUnion(in) || growthCovered()));
        if (unionAfter == drawn.features.unionBits()) return gates.routedCovers(unionAfter);
        return gates.routedUnion == ~0u && (drawn.blendMaterials == 0u || gates.blendCoversEvery());
    }
    // `in` adds no form to what is drawn, whatever the state of the routed half.
    [[nodiscard]] bool drawnCovered(const GPUMaterial& in, u32 unionAfter) const {
        if (gates.ignoreDrawn) return false;
        if (rebuild.active)
            return rebuild.hasDrawn && rebuild.routed && (!gates.routedVolume(in) || rebuild.volume) &&
                   (pipelineFeatures(in) & ~rebuild.unionBits) == 0u;
        return drawn.routedInstances > 0u && (!gates.routedVolume(in) || drawn.volumeInstances > 0u) &&
               unionAfter == drawn.features.unionBits();
    }
    [[nodiscard]] static bool removesBits(const GPUMaterial& from, const GPUMaterial& to) {
        return (pipelineFeatures(from) & ~pipelineFeatures(to)) != 0u;
    }
    // During a rebuild a delta of a held kind that may move the union (a new bit, or a removed one that no other record may keep)
    // is held whole: only the release at the end of the sync knows the union it leaves.  An entity's own drawn record also stays
    // when its placement would wait: holding the placement would free that record and its bits.
    [[nodiscard]] bool holdsWhole(const GPUMaterial& before, const GPUMaterial& in, bool blendAdd, bool ownSlot) const {
        if (!rebuild.active || growthCovered() || !(blendAdd || gates.routeFormAdded(before, in))) return false;
        if (gates.rebuildUnroute) return growsDrawnUnion(in);
        if (growsDrawnUnion(in) || removesBits(before, in)) return true;
        // (during a rebuild the covers decide on the record's own bits: the union argument is not read)
        return ownSlot && gates.routed(in) &&
               (!(routeCovered(in, 0u) || drawnCovered(in, 0u)) || (blendAdd && !blendCovered(0u, in)));
    }
};

} // namespace detail

// --- A material edit ---------------------------------------------------------------------------------------------------------------

struct MaterialEdit {
    const GPUMaterial& applied;
    const GPUMaterial& desired;
    bool used = false;          // by a valid instance slot
    bool ownSlot = false;       // an entity's own record, not a library one
    bool freshSlot = false;     // `applied` is the placeholder of a slot just allocated: it can never be kept
    bool drawnBlended = false;  // BLEND was applied before the rebuild: not a new bit
    const GPUMaterial* drawnBefore = nullptr; // the record drawn before the rebuild
};

/// hold: the BLEND bit waits.  routeHold: the edit waits for the routed half.  keepForm: the whole record and its content stay as
/// drawn (otherwise a held BLEND edit applies everything but the bit).
struct MaterialHold {
    bool hold = false;
    bool routeHold = false;
    bool keepForm = false;
};

[[nodiscard]] inline MaterialHold materialEdit(const Gates& gates, const Drawn& drawn, const Rebuild& rebuild, const MaterialEdit& e) {
    const detail::Context c{gates, drawn, rebuild};
    const GPUMaterial     in = gates.arriving(e.desired);
    const GPUMaterial&    cur = e.applied;

    FeatureCounts counts = drawn.features;
    counts.count(cur, -1);
    counts.count(in, +1);
    const u32  after = counts.unionBits();
    // Removing a bit counts even if the union holds it now: another record carrying it may leave later in the sync.
    const bool mayMove = after != drawn.features.unionBits() || c.removesBits(cur, in);

    const bool newlyBlend = (in.flags & MATERIAL_FLAG_BLEND) != 0u && (cur.flags & MATERIAL_FLAG_BLEND) == 0u && !e.drawnBlended;
    const bool added      = gates.routeFormAdded(cur, in);
    MaterialHold h;
    h.routeHold = e.used && added && !c.routeCovered(in, after) && !c.drawnCovered(in, after);
    h.hold      = newlyBlend && (!c.blendCovered(after, in) || h.routeHold);
    // Stripping only BLEND from a routed record can un-route it, and can move the union through the edit's other bits.
    h.keepForm = h.routeHold || (h.hold && (added || (gates.routed(cur) && !gates.unrouteHeld)));
    if (h.hold && !rebuild.active && !e.freshSlot && mayMove) h.keepForm = true;

    if (!h.keepForm && e.drawnBefore != nullptr && c.holdsWhole(*e.drawnBefore, in, newlyBlend, e.ownSlot)) {
        h.keepForm = true;
        (newlyBlend ? h.hold : h.routeHold) = true;
    }
    // An unused record does not wait for the routed half, but the union-keyed owners count every record: it waits when applying it
    // would move the union under forms that no half covers.
    const bool drawnFormsCovered = (drawn.blendMaterials == 0u || gates.blendCoversEvery()) &&
                                   (drawn.routedInstances == 0u || gates.routedCoversEvery()) && gates.someHalfCovers(after);
    if (added && !e.used && !h.hold && !rebuild.active && !e.freshSlot && mayMove && !drawnFormsCovered) {
        h.routeHold = true;
        h.keepForm  = true;
    }
    return h;
}

// --- A placement -------------------------------------------------------------------------------------------------------------------

/// An entity about to be drawn with `record`.
struct Placement {
    const GPUMaterial& record;
    bool ownRecord = false;     // from its MaterialComponent
    bool freshSlot = false;     // its own record takes a new slot: the union gains it
    const GPUMaterial* freed = nullptr; // the own record the move to a library material frees
    bool unchanged = false;     // already drawn with this material
    bool held = false;          // held by an earlier decision
    bool drawnBlended = false;  // its own record had BLEND applied before the rebuild
    const GPUMaterial* drawnOwn = nullptr; // its own record drawn before the rebuild
    bool keptBefore = false;    // held on its kept own record before the rebuild
};

/// hold: do not draw it with `record` yet.  kept: during a rebuild, stay on the own record kept from before.
struct PlacementHold {
    bool hold = false;
    bool kept = false;
};

[[nodiscard]] inline PlacementHold placement(const Gates& gates, const Drawn& drawn, const Rebuild& rebuild, const Placement& p) {
    const detail::Context c{gates, drawn, rebuild};
    // A kept record is left only under halves that cover every union: freeing it could move the union under closed ones.
    if (rebuild.active && !p.ownRecord && p.keptBefore && !c.growthCovered()) return {true, true};
    if (p.unchanged) return {};

    FeatureCounts counts = drawn.features;
    if (p.freshSlot) counts.count(p.record, +1);
    if (p.freed != nullptr) counts.count(*p.freed, -1);
    const u32 after = counts.unionBits();
    const u32 now   = drawn.features.unionBits();

    // An own blended record is a new BLEND record: it is placed only once both halves allow its whole form.
    const bool blendAdd = p.ownRecord && (p.record.flags & MATERIAL_FLAG_BLEND) != 0u && !p.drawnBlended;
    const bool newBlend = blendAdd && !c.blendCovered(after, p.record);
    if (gates.routed(p.record)) {
        const bool covered     = c.routeCovered(p.record, after) || c.drawnCovered(p.record, after);
        const bool restoresOwn = p.ownRecord && p.drawnOwn != nullptr && c.holdsWhole(*p.drawnOwn, p.record, blendAdd, true);
        if ((!covered || newBlend) && !restoresOwn) return {true, false};
    }
    // Not routed, but BLEND cannot be stripped from it without moving the union: the placement waits.  Once held it stays held, or
    // another delta bringing its bits would turn it into a stripped record drawn in place of the material it was held on.
    const bool unionMoves = rebuild.active ? c.growsDrawnUnion(p.record) && p.drawnOwn == nullptr : p.held || after != now;
    if (newBlend && !gates.routed(p.record) && unionMoves) return {true, false};
    // A held move off an own record frees it when it applies: it stays held while that moves the union.
    return {!rebuild.active && p.held && p.freed != nullptr && after != now, false};
}

// --- The release of the whole held set -------------------------------------------------------------------------------------------

struct HeldPlacement {
    u32  flags = 0;             // of the record it was held for
    bool ownRecord = false;
    bool routed = false;        // that record is routed
    const GPUMaterial* freed = nullptr;  // the kept own record the apply frees
    const GPUMaterial* target = nullptr; // the library record it lands on once everything applies
    bool targetHeld = false;             // `target` is that material's held edit
};

/// Everything held, as the release of the whole set would leave it.
struct HeldSet {
    FeatureCounts after;        // starts as the drawn counts
    bool blend = false;         // what the release asks of the gate
    bool route = false;
    bool depth = false;

    /// A held edit: `whole` when the applied record stayed as drawn.
    void addRecord(const Gates& gates, const GPUMaterial& applied, const GPUMaterial& desired, bool used, bool whole) {
        after.count(applied, -1);
        after.count(desired, +1);
        blend |= (desired.flags & MATERIAL_FLAG_BLEND) != 0u && (applied.flags & MATERIAL_FLAG_BLEND) == 0u;
        // An unused record never waits for the routed half: nothing requests a routed form for it.
        if (!whole || !used || (!gates.routed(desired) && !gates.routed(applied))) return;
        route = true;
        depth |= gates.routedVolume(desired);
    }
    void addPlacement(const Gates& gates, const HeldPlacement& p) {
        if (p.ownRecord) {
            GPUMaterial own{};
            own.flags = p.flags;
            after.count(own, +1);
        }
        if (p.freed != nullptr) after.count(*p.freed, -1);
        blend |= p.ownRecord && (p.flags & MATERIAL_FLAG_BLEND) != 0u;
        // The record it lands on decides the routed half, not only the one it was held for.
        const bool landsRouted = p.routed || (p.target != nullptr && gates.routed(*p.target));
        route |= landsRouted;
        depth |= landsRouted && rasterTransportVolumeBoundary(p.targetHeld ? p.target->flags : p.flags);
    }
};

/// The held set applies all at once or not at all.
[[nodiscard]] inline bool releaseAllowed(const Gates& gates, const Drawn& drawn, const HeldSet& held) {
    const u32 after = held.after.unionBits();
    bool      blend = held.blend, route = held.route;
    if (after != drawn.features.unionBits()) {
        // A moving union moves under every drawn form, whatever the held deltas ask.
        if (!gates.someHalfCovers(after)) return false;
        blend |= drawn.blendMaterials > 0u;
        route |= drawn.routedInstances > 0u;
    }
    if (blend && !gates.blendCovers(after)) return false;
    return !route || (gates.routedCovers(after) && (!held.depth || gates.depthCopy));
}

} // namespace phosphor::hold
