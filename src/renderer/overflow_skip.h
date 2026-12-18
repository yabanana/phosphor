#pragma once

// ---------------------------------------------------------------------------
// F16 ticket 13a -- portable side of the transparent-instance skip of the three opaque indexed-overflow passes
// ("Visibility overflow fallback", "Indexed overflow receiver prepass", "Indexed overflow material receivers").
//
// The skip lives in two vertex functions of shaders/forward_overflow_skip.metal (forward_surface_tskip_vs and its
// vertex-colour twin), a copy of forward_surface_vs with one parameter and one statement added.  A pass serves the "skip
// twin" of the pipeline it chose (the descriptor with the vertex stage renamed and constant 28 = TRANSPARENT_LIST_BITS)
// ONLY on a frame whose skip runs and only when the twin is final (directive R20).  Every other frame encodes exactly
// the pipeline it encodes without this ticket.  The classification rule is candidateTransparent
// (renderer/transparent_candidates.h) and is never restated here.
// ---------------------------------------------------------------------------

#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "pipeline/pipeline_registry.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_check.h"

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace phosphor {

/// Vertex function of the skip twin of `forward_surface_vs`.
inline constexpr const char* OVERFLOW_SKIP_VS = "forward_surface_tskip_vs";
/// Vertex function of the skip twin of `forward_surface_vs_vc`.
inline constexpr const char* OVERFLOW_SKIP_VS_VC = "forward_surface_tskip_vs_vc";
/// F16 ticket 38c: vertex function of the skip twin of the decal-module stage phx_decal::forward_surface_vs (the decal module's copy
/// of forward_overflow_skip.inc).
inline constexpr const char* OVERFLOW_SKIP_DECAL_VS = "phx_decal::forward_surface_tskip_vs";
/// F16 ticket 38c: vertex function of the skip twin of phx_decal::forward_surface_vs_vc.
inline constexpr const char* OVERFLOW_SKIP_DECAL_VS_VC = "phx_decal::forward_surface_tskip_vs_vc";
/// Graph pass name of the visibility overflow fallback (the owner's pass; the engine's meshlet check names it).
inline constexpr const char* OVERFLOW_PASS_FALLBACK = "Visibility overflow fallback";
/// Graph pass name of the indexed overflow receiver prepass (shadows).
inline constexpr const char* OVERFLOW_PASS_RECEIVER_PREPASS = "Indexed overflow receiver prepass";
/// Graph pass name of the indexed overflow material receivers (direct lighting).
inline constexpr const char* OVERFLOW_PASS_MATERIAL_RECEIVERS = "Indexed overflow material receivers";

/// The skip twin of a served descriptor: std::nullopt unless `base` is a Render pipeline whose vertex stage is
/// `forward_surface_vs` (-> OVERFLOW_SKIP_VS) or `forward_surface_vs_vc` (-> OVERFLOW_SKIP_VS_VC), or (F16 ticket 38c) the decal
/// module's `phx_decal::forward_surface_vs` (-> OVERFLOW_SKIP_DECAL_VS) or `phx_decal::forward_surface_vs_vc`
/// (-> OVERFLOW_SKIP_DECAL_VS_VC: both stages of a decorated twin come from the decal module); otherwise a copy with that
/// vertex stage, the label + " (overflow skip)" and the transparency constant (index 28) = TRANSPARENT_LIST_BITS, set in
/// place when present and appended otherwise (PipelineDesc::constant throws std::logic_error at the 12-constant limit:
/// propagated, never dropped).  Every other field is the base's.  The constant is `listBits` (TRANSPARENT_LIST_BITS by default;
/// F16 ticket 24: the frame's transparentListBits).
[[nodiscard]] std::optional<pipe::PipelineDesc> overflowSkipDesc(const pipe::PipelineDesc& base, u32 listBits = TRANSPARENCY_BLEND);

/// What a pass encodes this frame: the base pipeline, its skip twin, or the base after a miss (the skip runs but the twin
/// is not final or does not exist).
enum class OverflowSkipServe : u8 { Base, Twin, Miss };
/// `!skip` -> Base; `skip && twinValid && twinFinal` -> Twin; otherwise Miss.
[[nodiscard]] OverflowSkipServe overflowSkipServe(bool skip, bool twinValid, bool twinFinal);
/// Readiness of a pass for ticket 22's gate: `control || (twinValid && twinFinal)` (the overflow-opaque control serves the
/// base by design, so it is ready; otherwise only a final twin is ready, directive R20).
[[nodiscard]] bool overflowSkipReady(bool control, bool twinValid, bool twinFinal);
/// The one-per-episode log line of a miss.  It never contains the words FAIL or ERROR (the overflow runner rejects them
/// outside MESHLETS lines).
[[nodiscard]] std::string overflowSkipWarning(const char* pass, bool control, bool twinValid);

/// CPU reference of the instance slots the three passes RASTERISE: per ICB command c in index order, count = drawArgs[2c],
/// first = drawArgs[2c + 1], id = first + i (the vertex stage's instance_id), slot = visible[id]; a slot is dropped when its
/// material is transparent for `transparencyBits` (transparencyBits == 0: every drawn slot is kept).
[[nodiscard]] std::vector<u32> overflowDrawnSlots(std::span<const u32> drawArgs, std::span<const u32> visible,
                                                  std::span<const GPUInstance> instances,
                                                  std::span<const GPUMaterial> materials, u32 transparencyBits);

/// The skip state of one frame as the engine's meshlet check sees it.
struct OverflowSkipFrame {
    bool skip = false;
    u32 passes = 0, served = 0;
    std::string missing;
};
/// Adds the failure reason "overflow skip: not served by K of N passes (...)" when the skip ran and a pass did not serve its
/// twin; otherwise returns `r` unchanged.  The reason starts with "overflow" on purpose (the overflow runner accepts it).
[[nodiscard]] MeshletCheckResult withOverflowSkipCheck(MeshletCheckResult r, const OverflowSkipFrame& frame);

/// The pipeline-cache operations the state below needs (PipelineCache on the device).
class OverflowSkipCache {
public:
    virtual ~OverflowSkipCache() = default;
    [[nodiscard]] virtual pipe::PipelineDesc descriptor(pipe::PipelineHandle h) const = 0;
    virtual pipe::PipelineHandle request(const pipe::PipelineDesc& desc) = 0; // never a flexible fallback object
    virtual void waitReady(pipe::PipelineHandle h) = 0;
    [[nodiscard]] virtual bool isFinal(pipe::PipelineHandle h) const = 0;
    /// F16 R7 (third closing review, item 5): the entry's final compile failed: it never becomes final (PipelineCache::failed).
    [[nodiscard]] virtual bool failed(pipe::PipelineHandle h) const {
        (void)h;
        return false;
    }
};

/// F16 R7 (third closing review, item 5): the owner name of an overflow pass (visibility, shadows, direct; the pass name otherwise).
[[nodiscard]] const char* overflowSkipOwnerName(const char* pass);
/// F16 R7 (third closing review, item 5): "OVERFLOW-SKIP HOLD-ABANDONED owner=<owner> form=<label>:bits=<listBits> reason=<reason>"
/// (spaces of the label replaced by '_').  Printed once per twin when the gate stops waiting for a twin that can never become final
/// (reason failed: its compile failed; reason no-twin: the base has no skip twin); not allowlisted by the log collectors.
[[nodiscard]] std::string overflowSkipAbandonedLine(const char* pass, const std::string& label, u32 listBits, const char* reason);

/// The skip twins of ONE pass.  Directive R7 (readiness under the control is true, otherwise false until the twin of the
/// last served pipeline is final) and R20 (a non-final pipeline with constant 28 is never bound).  Identity: an owner that
/// is not armed (no declared or held blended material, or the control) looks up and requests nothing and returns the base
/// handle it was given; so does every frame whose skip does not run.
class OverflowSkipPipelines {
public:
    explicit OverflowSkipPipelines(const char* pass) : pass_(pass) {}
    /// Arms the owner; with `loading` also requests the twin of `base` now and waits for it (the prewarm of a scene load).  F16 R7 (third
    /// review, finding 1): with RASTER_TRANSPORT in the list bits it also waits for the TRANSPARENCY_BLEND twin of `base` (never held):
    /// un-routing the last routed instance is an edit the BLEND gate never holds and takes the frame's bits there at once.
    void request(OverflowSkipCache& cache, pipe::PipelineHandle base, bool loading);
    /// Before the owner's prepare: whether the skip runs, whether the control is active and whether the scene still wants
    /// twins (false disarms).
    void setFrame(bool skip, bool control, bool wanted);
    /// The handle to encode: `base` or its twin (see overflowSkipServe).  A miss holds the last final twin instead when its base
    /// differs from `base` only in specialisation constants and it carries the frame's list bits (the feature pipeline of
    /// FeaturePipelines::serve becoming final the frame before its twin, F16 battery attempt 5, 18.09a.d1): same functions and
    /// attachments, transparent instances still skipped; served() is true and holds() counts it.
    /// F16 R7 (second closing review, item 3): `baseIntended` false when `base` is not the pipeline the owner wants this frame (the
    /// union-0 base FeaturePipelines::serve falls back to, a shadow receiver variant that is not final): a frame whose skip runs on it
    /// serves that base's twin, also not the intended pipeline, so fallbacks() counts it (and the verdict fails on it).
    /// Third closing review, item 3: every serve() also refreshes the hold of each OTHER list-bit value from the served base's twin with
    /// those bits when that twin is cached and final, whatever the load reached (a load whose TRANSPARENCY_BLEND was unreachable had no
    /// such hold).  So an edit the BLEND gate never holds (an un-routing removal, which SceneStore cannot keep: the entity is gone) that
    /// moves the bits on a frame whose new base's twin with them is not final yet -- a base change after the activation, whose new twins
    /// the lane only requests -- holds the previous base's final twin until the new one is final (counted, attributed drawn or neutral)
    /// instead of missing.
    [[nodiscard]] pipe::PipelineHandle serve(OverflowSkipCache& cache, pipe::PipelineHandle base, bool baseIntended = true);
    /// F16.46 (WP UNION): whether serve(base) on this frame would encode a final twin or need none: true when the skip does not run on an
    /// armed owner (not armed, the control, no skip this frame) or the twin of `base` for the frame's list bits is final.  Requests that
    /// twin as serve would.  The owners' accept test of FeaturePipelines::serve: after a union that changed unheld, a final new base whose
    /// twin still compiles does not replace the last final base (whose twin serves) -- no hold of a twin with other constants.
    [[nodiscard]] bool twinReadyFor(OverflowSkipCache& cache, pipe::PipelineHandle base);
    [[nodiscard]] bool ready(const OverflowSkipCache& cache) const;
    [[nodiscard]] bool served() const { return served_; }
    [[nodiscard]] u64 misses() const { return misses_; }
    [[nodiscard]] bool control() const { return control_; } // F16 R7: the negative control encodes the base by design
    [[nodiscard]] u64 warnings() const { return warnings_; }
    [[nodiscard]] u64 lookups() const { return twins_.size(); }
    /// Frames that served the held twin of an earlier base (see serve(); battery attempt 5, 18.09a.d1).  F16 R7 (closing review, item 1):
    /// that twin carries other specialisation constants (the union-0 base has no extension lobes).  Second closing review, item 4: such a
    /// frame is a fallback use only when its overflow pass draws, which the engine learns from the frame's meshlet counters
    /// (OverflowSkipHoldLedger, through takeHeld()); a hold of a frame without overflow draws nothing (image-neutral).
    [[nodiscard]] u64 holds() const { return holds_; }
    /// F16 R7 (second closing review, item 4): whether a serve() since the last call served a hold; clears it.
    bool takeHeld() {
        const bool held = heldSinceTake_;
        heldSinceTake_  = false;
        return held;
    }
    /// F16 R7 (second closing review, item 3): frames whose skip ran on a base that is not the intended one (serve's `baseIntended`).
    [[nodiscard]] u64 fallbacks() const { return fallbacks_; }
    /// F16 R7 (closing review, item 3; second closing review, item 1): a scene load, before its prewarm.  `blendReachable`: whether
    /// TRANSPARENCY_BLEND is reachable without a held edit at the load (transparentBlendReachable: a declared blended material).  Without
    /// it, a routed load does not wait for its TRANSPARENCY_BLEND twin and prewarmTwin skips that value; the bits reach it only once a
    /// blended material exists, and the lane then requests those twins at run time (prewarm(TRANSPARENCY_BLEND), dynamic reachability)
    /// while the BLEND gate holds the newly blended material until they are final (transparentGateNeedsBlendForms).  Also forgets the
    /// later bases of the previous scene (prewarmTwin).  Reachable until the first call (every value prewarmed).
    void beginLoad(bool blendReachable) {
        blendReachable_ = blendReachable;
        laterBases_.clear();
        armedAtLoad_ = false;
    }
    [[nodiscard]] bool blendReachable() const { return blendReachable_; }
    /// F16 R7 (second closing review, item 1): whether a loading request() armed the owner since the last beginLoad (the scene load
    /// prewarmed its twins); a module's own load then prewarms the bases its first frames serve (DirectLightingPasses::load).
    [[nodiscard]] bool armedAtLoad() const { return armedAtLoad_; }
    /// F16 R7 (second closing review, item 1): the bases prewarmTwin was given since the last beginLoad (the full-union bases a later
    /// frame may serve), once each.
    [[nodiscard]] const std::vector<pipe::PipelineHandle>& laterBases() const { return laterBases_; }
    /// F16 ticket 24: the list bits of the twins requested from now on (the frame's transparentListBits); a change requests the twins of
    /// the new value once, earlier ones stay cached.  0 is ignored (no list machinery this frame: the lane disarms the owners through
    /// wanted), as TransparencyPasses::setListBits.
    void setListBits(u32 listBits) {
        if (listBits != 0u) listBits_ = listBits;
    }
    [[nodiscard]] u32 listBits() const { return listBits_; }
    /// F16 R7 (review finding 1b): an owner-defined key of the frame that a hold never crosses.  The key is stored WITH the hold (second
    /// review, finding 2): a twin held by serve() records the key of its frame, and a key different from it drops the hold (serve() then
    /// misses until the twin of its base is final), also when it is the first key after resetHoldKey() (the first frame of the next scene:
    /// the last guide-release point).  Only the hold of the load prewarm (request with loading), made before any key of the scene is known,
    /// adopts the next key.  The DI receivers key it on the lobe guide's existence, so a twin that writes the guide is never encoded after
    /// the guide is released, nor one that writes none after it is allocated.
    /// Third review: every hold (one per list-bit value) follows these rules on its own; each dropped hold counts in keyDrops().
    void setHoldKey(u32 key) {
        for (Hold& hold : held_) {
            if (hold.twin == pipe::INVALID_PIPELINE) continue;
            if (hold.keyed && hold.key != key) {
                hold = Hold{};
                ++keyDrops_;
            } else if (!hold.keyed) { // a load prewarm's hold
                hold.key   = key;
                hold.keyed = true;
            }
        }
        holdKey_ = key;
        keyed_   = true;
    }
    /// F16 R7 (review finding 2): requests the twin of `base` with `listBits` and waits for it, without serving or holding it: a base a
    /// later frame may serve (the full-union DI receiver of a scene whose featured materials are all routed at the load), with list bits
    /// that frame may carry (third review, finding 1: the activation can also change the list bits; the DI load prewarms every value of
    /// transparentGateBitSets).  Nothing when the owner is not armed, under the control, for an invalid base or for listBits 0.
    /// Second closing review, item 1: `base` joins laterBases() (also when the value is skipped as unreachable), so prewarm() requests
    /// and readyFor() requires its twins of the gate's values too (a value the load did not reach is requested at run time).
    void prewarmTwin(OverflowSkipCache& cache, pipe::PipelineHandle base, u32 listBits);
    /// F16.46 (WP UNION): `base` joins laterBases() without any request or wait: the owner's base for the target union of a held delta
    /// that moves the pipeline union (the union-keyed owners' prewarm, Engine::f16UnionOwnersReady).  prewarm() then requests its twins
    /// of the gate's values and readyFor() requires them, so the half that releases the delta waits for them.  Nothing when the owner is
    /// not armed, under the control or for an invalid base (the frame's skip never runs or encodes the base by design).
    void addLaterBase(pipe::PipelineHandle base) {
        if (!armed_ || control_ || base == pipe::INVALID_PIPELINE) return;
        if (std::find(laterBases_.begin(), laterBases_.end(), base) == laterBases_.end()) laterBases_.push_back(base);
    }
    /// F16 R7: a scene load.  The next setHoldKey() is adopted by the load prewarm's hold only; a hold an earlier frame recorded under
    /// another key is dropped by it (second review, finding 2).
    void resetHoldKey() { keyed_ = false; }
    /// F16 R7: the holds dropped by a change of the hold key.
    [[nodiscard]] u64 keyDrops() const { return keyDrops_; }
    /// F16 ticket 22: requests (never serves) the twin of the last base this pass was given to serve, with `listBits` (the gate bits
    /// of a held BLEND edit); the twin is cached, so serve() finds it once the bits are applied.  Nothing when the owner is not armed,
    /// under the control, before the first serve or load prewarm (ticket 22c), or for 0.  F16 R7 (second closing review, item 1): also
    /// the twins of every later base (laterBases(), never waited for here), so the frame that applies the edit finds them whichever base
    /// FeaturePipelines::serve takes (the full union while a new union's pipeline compiles).
    void prewarm(OverflowSkipCache& cache, u32 listBits);
    /// F16 ticket 22: the gate's readiness for `listBits`: the control, or the cached twin of the last served base with those bits
    /// is valid and final.  Unlike ready() it does not depend on the armed state (a disarmed owner keeps its cached twins).
    /// Ticket 22c: before the first serve() the base is the one of the load prewarm (request with loading).  F16 R7 (second closing
    /// review, item 1): and the twin of every later base with those bits is valid and final.  Third closing review, item 5: a twin that
    /// can never become final (its compile failed, or the base has no skip twin) does not keep the gate's hold: it counts as ready, and
    /// the first such answer prints overflowSkipAbandonedLine (once per twin; abandoned() counts them).  The frames that would encode it
    /// then miss or hold, counted as before.
    [[nodiscard]] bool readyFor(const OverflowSkipCache& cache, u32 listBits) const;
    /// F16 R7 (third closing review, item 5): the twins readyFor() stopped waiting for (each once).
    [[nodiscard]] u64 abandoned() const { return abandoned_.size(); }

private:
    [[nodiscard]] pipe::PipelineHandle twinOf(OverflowSkipCache& cache, pipe::PipelineHandle base);
    pipe::PipelineHandle twinFor(OverflowSkipCache& cache, pipe::PipelineHandle base, u32 listBits);
    const char* pass_;
    std::unordered_map<u64, pipe::PipelineHandle> twins_; // key (listBits << 32) | base handle (F16 ticket 24)
    u32 listBits_ = TRANSPARENCY_BLEND; // F16 ticket 24: TRANSPARENT_LIST_BITS until the lane sets the frame's bits
    pipe::PipelineHandle lastTwin_ = pipe::INVALID_PIPELINE;
    pipe::PipelineHandle lastBase_ = pipe::INVALID_PIPELINE; // F16 ticket 22: the base of the last serve() (ticket 22c: or of the load prewarm before it)
    // The holds of serve(): per list-bit value, the last final twin this owner encoded or waited for at the load, with its base and the
    // key stored with it (F16 R7 second review, finding 2).  F16 R7 third review, finding 1: one per value, so the TRANSPARENCY_BLEND twin
    // a routed load waits for still holds the frame an un-routing edit (never held by the gate) takes the bits to BLEND, after the
    // routed bits served a newer base.  A load prewarm replaces every hold (the single hold it overwrote before).
    // Closing review (nit): a fixed array indexed by holdSlot() (the three non-zero list-bit values), no heap allocation in a frame.
    struct Hold {
        pipe::PipelineHandle twin = pipe::INVALID_PIPELINE, base = pipe::INVALID_PIPELINE;
        u32 key = 0;
        bool keyed = false;
    };
    std::array<Hold, 3> held_{};
    /// The hold of a list-bit value: TRANSPARENCY_BLEND, the routed form and the routed form under routeAll; nullptr for any other
    /// value (no hold is kept for it).
    [[nodiscard]] Hold* holdFor(u32 listBits);
    bool blendReachable_ = true; // closing review, item 3: beginLoad()
    std::vector<pipe::PipelineHandle> laterBases_; // second closing review, item 1: prewarmTwin()'s bases since beginLoad()
    u32 holdKey_ = 0; bool keyed_ = false; u64 keyDrops_ = 0; // F16 R7: setHoldKey()
    u64 misses_ = 0, warnings_ = 0, holds_ = 0, fallbacks_ = 0;
    bool armed_ = false, skip_ = false, control_ = false, served_ = false, warned_ = false, unknownWarned_ = false;
    bool heldSinceTake_ = false; // second closing review, item 4: takeHeld()
    bool armedAtLoad_ = false;   // second closing review, item 1: armedAtLoad()
    mutable std::vector<u64> abandoned_; // third closing review, item 5: the keys (listBits << 32 | base) readyFor() abandoned
    /// Third closing review, item 3: the holds of the list-bit values other than the frame's, refreshed from the final twins of the
    /// served base (serve()).
    void refreshHolds(OverflowSkipCache& cache, pipe::PipelineHandle base);
};

/// F16 R7 (second closing review, item 4): the attribution of the owners' holds to the frames whose overflow pass draws.  The engine
/// records, per frame slot, the owners whose serve held (encoded) and, once that frame's meshlet counters are read (completed), counts
/// each hold as drawn (the frame overflowed: the indexed overflow passes drew with the held twin, a fallback use the caller notes) or
/// neutral (no overflow: the passes drew nothing, the image is the same).
struct OverflowSkipHoldLedger {
    static constexpr u32 kSlots = 3; // the engine's frame slots (Engine::slotFrame_)
    std::array<u32, kSlots> heldOwners{}; // per slot: bit i = owner i (OverflowSkipReport::kOwners) held in the frame encoded there
    std::array<u64, 3> drawn{}, neutral{};
    void encoded(u32 slot, u32 owners) {
        if (slot < kSlots) heldOwners[slot] = owners;
    }
    /// The frame of `slot` completed; `overflowDrew`: its meshlet counters report an overflow.  Returns the drawn holds of that frame.
    u32 completed(u32 slot, bool overflowDrew) {
        if (slot >= kSlots) return 0u;
        const u32 owners = heldOwners[slot];
        heldOwners[slot] = 0u;
        u32 count = 0;
        for (u32 i = 0; i < 3u; ++i) {
            if ((owners & (1u << i)) == 0u) continue;
            if (overflowDrew) {
                ++drawn[i];
                ++count;
            } else {
                ++neutral[i];
            }
        }
        return count;
    }
};

/// F16 R7 (closing review, items 1-2): the counters of the three owners (visibility overflow fallback, shadow receiver prepass, DI
/// material receivers) for the PIPELINES line's overflow-skip suffix and the report's "overflow_skip" object.
struct OverflowSkipCounters {
    u64 misses = 0, holds = 0;
    u64 fallbacks = 0;    // second closing review, item 3: OverflowSkipPipelines::fallbacks()
    u64 neutralHolds = 0; // second closing review, item 4: holds of frames without overflow (holds: of frames whose overflow pass drew)
    u64 abandoned = 0;    // R7 residual review (INFO): OverflowSkipPipelines::abandoned(), the PIPELINE-DELAY exit line
};
struct OverflowSkipReport {
    static constexpr std::array<const char*, 3> kOwners{"visibility", "shadows", "direct"};
    std::array<OverflowSkipCounters, 3> total{}, measured{}; // measured: since the measured frames started
    bool forcedOverflow = false; // --debug-meshlets-corrupt count: every frame overflows, the line carries a verdict
    bool control = false;        // --debug-transparency-corrupt overflow-opaque: the base is encoded by design, no verdict
};
/// measured = now - atStart, per owner (counters never decrease within a run).
[[nodiscard]] OverflowSkipReport overflowSkipReport(const std::array<OverflowSkipCounters, 3>& now,
                                                    const std::array<OverflowSkipCounters, 3>& atStart, bool forcedOverflow, bool control);
/// The verdict of a forced-overflow run, independent of the MESHLETS count control: PASS when no owner missed, held (on a frame whose
/// overflow pass drew) or fell back in the measured frames (a hold encodes a twin with other specialisation constants; a fallback, the
/// twin of a base that is not the intended one: second closing review, item 3), FAIL otherwise; image-neutral holds never fail it.
/// Not applicable (empty) without forced overflow or under the control.
[[nodiscard]] std::string overflowSkipVerdict(const OverflowSkipReport& r);
/// F16 R7 (second closing review, item 5): on a FAIL verdict, one stdout line per failing owner, "OVERFLOW-SKIP FAIL owner=<name>
/// misses=<m> holds=<h> fallbacks=<f>" (measured counts).  The PIPELINES line carrying the verdict is allowlisted by the log
/// collectors (^PIPELINES); this line is not, so a collector flags the failure.  Empty otherwise (PASS, no verdict).
[[nodiscard]] std::vector<std::string> overflowSkipFailLines(const OverflowSkipReport& r);
/// The suffix of the PIPELINES line: " | overflow-skip visibility misses M holds H neutral N fallbacks F (measured m h n f), shadows ...,
/// direct ..., measured misses X holds Y neutral W fallbacks Z[ | overflow-skip PASS|FAIL]" (the existing parsers of that line read its
/// leading fields only).  It never contains the word
/// ERROR; FAIL appears only as the verdict of a forced-overflow run (the overflow runners reject a FAIL outside the MESHLETS lines).
[[nodiscard]] std::string formatOverflowSkipSuffix(const OverflowSkipReport& r);
/// {"visibility":{"misses":M,"holds":H,"neutral_holds":N,"fallbacks":F,"measured_misses":m,"measured_holds":h,"measured_neutral_holds":n,
/// "measured_fallbacks":f},...,"misses":X,"holds":Y,"neutral_holds":W,"fallbacks":Z,"verdict":"PASS"|"FAIL"|null} -- X..Z: the measured
/// sums over the owners (second closing review, item 4: neutral_holds, the image-neutral holds, never in pipelines fallbackDraws).
[[nodiscard]] std::string overflowSkipJson(const OverflowSkipReport& r);

} // namespace phosphor
