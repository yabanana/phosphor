#pragma once

// What SceneStore holds back while its gate is closed, and when it lets it go: pure decisions over values.  A delta is
// held while the forms it would draw with are not final.  What is already drawn stays drawn, and the pipeline union
// (the key of the union-keyed pipelines) moves only under a half of the gate that found that exact union final.

#include "core/types.h"
#include "renderer/gpu_types.h"
#include "renderer/material_extension_pack.h"
#include "renderer/raster_transport_math.h"
#include "renderer/transmission_route.h"

namespace phosphor::hold {

[[nodiscard]] inline bool isBlended(const GPUMaterial& m) { return (m.flags & MATERIAL_FLAG_BLEND) != 0u; }

/// The pipeline-union bits one record brings.
[[nodiscard]] inline u32 pipelineFeatures(const GPUMaterial& m) {
    constexpr u32 transforms = MATERIAL_FLAG_TEXTURE_TRANSFORM | MATERIAL_FLAG_LAYER_TRANSFORM;
    return materialFeatureBits(m) | ((m.flags & transforms) != 0u ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u);
}

/// Live records per pipeline-union bit, so that the exact union after a delta can be computed before applying it, and
/// live blended records.
struct FeatureCounts {
    u32  feature[MATERIAL_FEATURE_COUNT] = {};
    u32  transforms = 0;
    u32  blended = 0;
    bool vertexColors = false;

    void count(const GPUMaterial& m, int delta) {
        const u32 bits = pipelineFeatures(m), n = static_cast<u32>(delta);
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (bits & (1u << f)) feature[f] += n;
        if (bits & FEATURE_UNION_TEXTURE_TRANSFORM) transforms += n;
        if (isBlended(m)) blended += n;
    }
    [[nodiscard]] u32 featureBits() const {
        u32 u = 0;
        for (u32 f = 0; f < MATERIAL_FEATURE_COUNT; ++f)
            if (feature[f] > 0u) u |= 1u << f;
        return u;
    }
    [[nodiscard]] u32 unionBits() const {
        return featureBits() | (transforms > 0u ? FEATURE_UNION_TEXTURE_TRANSFORM : 0u) |
               (vertexColors ? FEATURE_UNION_VERTEX_COLOR : 0u);
    }
};

/// The settings the decisions read.  A half of the gate is open or closed, and covers one final pipeline union (~0u:
/// every union).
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
    [[nodiscard]] bool routedVolume(const GPUMaterial& m) const {
        return routed(m) && rasterTransportVolumeBoundary(m.flags);
    }
    /// `in` is routed and `cur` was not, or not with all its pipeline bits (a new volume brings the VOLUME bit).
    [[nodiscard]] bool routeFormAdded(const GPUMaterial& cur, const GPUMaterial& in) const {
        return routed(in) && (!routed(cur) || (pipelineFeatures(in) & ~pipelineFeatures(cur)) != 0u);
    }
    [[nodiscard]] bool blendCovers(u32 u) const { return blendOpen && (blendUnion == ~0u || blendUnion == u); }
    [[nodiscard]] bool routedCovers(u32 u) const { return routedOpen && (routedUnion == ~0u || routedUnion == u); }
    [[nodiscard]] bool blendCoversEvery() const { return blendOpen && blendUnion == ~0u; }
    [[nodiscard]] bool routedCoversEvery() const { return routedOpen && routedUnion == ~0u; }
    [[nodiscard]] bool coversEvery() const { return blendCoversEvery() && routedCoversEvery(); }
    /// The union-keyed owners draw every frame: a union moves only if some half found the new one final.
    [[nodiscard]] bool someHalfCovers(u32 u) const { return blendCovers(u) || routedCovers(u); }
};

/// What is drawn now.
struct Drawn {
    FeatureCounts features;
    u32 routedInstances = 0;
    u32 volumeInstances = 0;
};

/// A build places everything again, so while it runs `Drawn` is partial: deltas are compared with what was drawn before.
struct Rebuild {
    bool active = false;
    bool routed = false; // a routed instance was drawn, and a routed volume
    bool volume = false;
    u32  unionBits = ~0u; // the union drawn before (~0u in a first build: no bit is new)
};

namespace detail {

struct Context {
    const Gates&   gates;
    const Drawn&   drawn;
    const Rebuild& rebuild;

    [[nodiscard]] bool growsDrawnUnion(const GPUMaterial& in) const {
        return (pipelineFeatures(in) & ~rebuild.unionBits) != 0u;
    }

    // A delta that moves the union on its own is covered only by halves that cover every union: another delta of the
    // same sync could move the union again, away from an exact cover.
    [[nodiscard]] bool blendCovered(u32 unionAfter, const GPUMaterial& in) const {
        if (!gates.blendOpen) return false;
        if (rebuild.active) return gates.blendUnion == ~0u || !growsDrawnUnion(in);
        if (unionAfter == drawn.features.unionBits()) return gates.blendCovers(unionAfter);
        return gates.blendUnion == ~0u && (drawn.routedInstances == 0u || gates.routedCoversEvery());
    }
    [[nodiscard]] bool routeCovered(const GPUMaterial& in, u32 unionAfter) const {
        if (!gates.routedOpen || (gates.routedVolume(in) && !gates.depthCopy)) return false;
        if (rebuild.active)
            return gates.routedUnion == ~0u ||
                   ((pipelineFeatures(in) & ~gates.routedUnion) == 0u && !growsDrawnUnion(in));
        if (unionAfter == drawn.features.unionBits()) return gates.routedCovers(unionAfter);
        return gates.routedUnion == ~0u && (drawn.features.blended == 0u || gates.blendCoversEvery());
    }
    // `in` adds no form to what is drawn, whatever the state of the routed half.
    [[nodiscard]] bool drawnCovered(const GPUMaterial& in, u32 unionAfter) const {
        if (gates.ignoreDrawn) return false;
        if (rebuild.active)
            return rebuild.routed && (!gates.routedVolume(in) || rebuild.volume) && !growsDrawnUnion(in);
        return drawn.routedInstances > 0u && (!gates.routedVolume(in) || drawn.volumeInstances > 0u) &&
               unionAfter == drawn.features.unionBits();
    }
    // The BLEND bit of a record drawn before the rebuild is not a new one.
    [[nodiscard]] bool drawnBlended(const GPUMaterial* before) const {
        return before != nullptr && isBlended(*before) && !gates.ignoreDrawn;
    }
    [[nodiscard]] static bool removesBits(const GPUMaterial& from, const GPUMaterial& to) {
        return (pipelineFeatures(from) & ~pipelineFeatures(to)) != 0u;
    }
    // Against the record drawn before the rebuild, a delta of a held kind that may move the union (a new bit, or a
    // removed one that no other record may keep) is held whole: only the release at the end of the sync knows the union
    // it leaves.  So is one whose placement `waits`: holding the placement would free the entity's own drawn record and
    // its bits.
    [[nodiscard]] bool holdsWhole(const GPUMaterial& before, const GPUMaterial& in, bool blendAdd, bool waits) const {
        if (gates.coversEvery() || !(blendAdd || gates.routeFormAdded(before, in))) return false;
        return growsDrawnUnion(in) || (!gates.rebuildUnroute && (removesBits(before, in) || waits));
    }
};

} // namespace detail

// --- A material edit -------------------------------------------------------------------------------------------------

struct MaterialEdit {
    const GPUMaterial& applied;
    const GPUMaterial& desired;
    bool used = false;    // by a valid instance slot
    bool ownSlot = false; // an entity's own record, not a library one
    const GPUMaterial* drawnBefore = nullptr; // during a rebuild: the record drawn before it
};

struct MaterialHold {
    bool blend = false; // the BLEND bit waits for its half
    bool route = false; // the edit waits for the routed half
    bool whole = false; // the record and its content stay as drawn (else everything but the BLEND bit applies)
};

[[nodiscard]] inline MaterialHold materialEdit(const Gates& gates, const Drawn& drawn, const Rebuild& rebuild,
                                               const MaterialEdit& e) {
    const detail::Context c{gates, drawn, rebuild};
    const GPUMaterial     in = gates.arriving(e.desired);
    const GPUMaterial&    cur = e.applied;

    FeatureCounts counts = drawn.features;
    counts.count(cur, -1);
    counts.count(in, +1);
    const u32  after = counts.unionBits();
    // The applied record can stay and the edit may move the union.  Removing a bit counts even if the union holds it
    // now: another record carrying it may leave later in the sync.  The first edit of a new own slot never moves it
    // uncovered: placement() would have held the entity.
    const bool mayMove = !rebuild.active && (after != drawn.features.unionBits() || c.removesBits(cur, in));

    const bool newlyBlend = isBlended(in) && !isBlended(cur) && !c.drawnBlended(e.drawnBefore);
    const bool blendWaits = newlyBlend && !c.blendCovered(after, in);
    const bool added      = gates.routeFormAdded(cur, in);
    const bool routeWaits = !c.routeCovered(in, after) && !c.drawnCovered(in, after);
    MaterialHold h;
    h.route = e.used && added && routeWaits;
    h.blend = blendWaits || (newlyBlend && h.route);
    // Stripping only BLEND from a routed record can un-route it, and can move the union through the edit's other bits.
    h.whole = h.route || (h.blend && (added || mayMove || (gates.routed(cur) && !gates.unrouteHeld)));

    const bool placementWaits = e.ownSlot && gates.routed(in) && (routeWaits || blendWaits);
    if (e.drawnBefore != nullptr && c.holdsWhole(*e.drawnBefore, in, newlyBlend, placementWaits)) {
        h.whole = true;
        (newlyBlend ? h.blend : h.route) = true;
    }
    // An unused record does not wait for the routed half, but the union-keyed owners count every record: it waits when
    // applying it would move the union under forms that no half covers.
    const bool drawnFormsCovered = (drawn.features.blended == 0u || gates.blendCoversEvery()) &&
                                   (drawn.routedInstances == 0u || gates.routedCoversEvery()) &&
                                   gates.someHalfCovers(after);
    if (added && !e.used && !h.blend && mayMove && !drawnFormsCovered) h.route = h.whole = true;
    return h;
}

// --- A placement -----------------------------------------------------------------------------------------------------

/// An entity about to be drawn with `record`.
struct Placement {
    const GPUMaterial& record;
    bool ownRecord = false;                // from its MaterialComponent
    const GPUMaterial* freed = nullptr;    // the own record the move to a library material frees
    bool unchanged = false;                // already drawn with this material
    bool held = false;                     // held by an earlier decision
    const GPUMaterial* drawnOwn = nullptr; // during a rebuild: its own record drawn before it
    bool keptBefore = false;               // during a rebuild: held on that record before it
};

enum class PlacementHold {
    Place,
    Hold,             // do not draw it with `record` yet
    HoldOnKeptRecord, // during a rebuild: nor leave the own record it was held on
};

[[nodiscard]] inline PlacementHold placement(const Gates& gates, const Drawn& drawn, const Rebuild& rebuild,
                                             const Placement& p) {
    const detail::Context c{gates, drawn, rebuild};
    // A kept record is left only under halves that cover every union: freeing it could move the union.
    if (!p.ownRecord && p.keptBefore && !gates.coversEvery()) return PlacementHold::HoldOnKeptRecord;
    if (p.unchanged) return PlacementHold::Place;

    FeatureCounts counts = drawn.features;
    if (p.ownRecord) counts.count(p.record, +1); // it takes a new slot: an entity that has one is drawn with it
    if (p.freed != nullptr) counts.count(*p.freed, -1);
    const u32  after = counts.unionBits();
    const bool moves = after != drawn.features.unionBits();

    // An own blended record is a new BLEND record: it is placed only once both halves allow its whole form.
    const bool newlyBlend = p.ownRecord && isBlended(p.record) && !c.drawnBlended(p.drawnOwn);
    const bool blendWaits = newlyBlend && !c.blendCovered(after, p.record);
    if (gates.routed(p.record)) {
        const bool routeWaits = !c.routeCovered(p.record, after) && !c.drawnCovered(p.record, after);
        // Its own record drawn before the rebuild is placed again: the edit is held whole on it instead.
        const bool restoresOwn =
            p.ownRecord && p.drawnOwn != nullptr && c.holdsWhole(*p.drawnOwn, p.record, newlyBlend, true);
        if ((routeWaits || blendWaits) && !restoresOwn) return PlacementHold::Hold;
    } else if (blendWaits) {
        // Stripping BLEND from it would still move the union: the placement waits.  Once held it stays held, or another
        // delta bringing its bits would turn it into a stripped record drawn in place of the material it was held on.
        if (rebuild.active ? c.growsDrawnUnion(p.record) && p.drawnOwn == nullptr : p.held || moves)
            return PlacementHold::Hold;
    }
    // A held move off an own record frees that record when it applies: it stays held while that moves the union.
    return p.held && p.freed != nullptr && moves ? PlacementHold::Hold : PlacementHold::Place;
}

// --- The release of the whole held set -------------------------------------------------------------------------------

struct HeldPlacement {
    const GPUMaterial& heldFor;         // the record it was held for
    const GPUMaterial& lands;           // what it draws once everything applies: its own record or a library one
    bool ownRecord = false;
    const GPUMaterial* freed = nullptr; // the kept own record the apply frees
};

/// Everything held, as the release of the whole set would leave it.
struct HeldSet {
    explicit HeldSet(const Drawn& d) : drawn(d), after(d.features) {}

    Drawn         drawn;
    FeatureCounts after;
    bool blend = false; // what the release asks of the gate
    bool route = false;
    bool depth = false;

    /// A held edit.  drawnWhole: a used record that stayed as drawn; any other never waits for the routed half.
    void addRecord(const Gates& gates, const GPUMaterial& applied, const GPUMaterial& desired, bool drawnWhole) {
        after.count(applied, -1);
        after.count(desired, +1);
        blend |= isBlended(desired) && !isBlended(applied);
        if (!drawnWhole || (!gates.routed(desired) && !gates.routed(applied))) return;
        route = true;
        depth |= gates.routedVolume(desired);
    }
    void addPlacement(const Gates& gates, const HeldPlacement& p) {
        if (p.ownRecord) after.count(p.lands, +1);
        if (p.freed != nullptr) after.count(*p.freed, -1);
        blend |= p.ownRecord && isBlended(p.lands);
        // The record it lands on decides the routed half, not only the one it was held for.
        const bool routed = gates.routed(p.heldFor) || gates.routed(p.lands);
        route |= routed;
        depth |= routed && rasterTransportVolumeBoundary(p.lands.flags);
    }
};

/// The held set applies all at once or not at all.
[[nodiscard]] inline bool releaseAllowed(const Gates& gates, const HeldSet& held) {
    const u32 after = held.after.unionBits();
    bool      blend = held.blend, route = held.route;
    if (after != held.drawn.features.unionBits()) {
        // A moving union moves under every drawn form, whatever the held deltas ask.
        if (!gates.someHalfCovers(after)) return false;
        blend |= held.drawn.features.blended > 0u;
        route |= held.drawn.routedInstances > 0u;
    }
    if (blend && !gates.blendCovers(after)) return false;
    return !route || (gates.routedCovers(after) && (!held.depth || gates.depthCopy));
}

} // namespace phosphor::hold
