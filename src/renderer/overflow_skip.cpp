#include "renderer/overflow_skip.h"

#include "core/log.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/pipeline_key.h"
#include "renderer/transparent_candidates.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

namespace phosphor {

const char* overflowSkipOwnerName(const char* pass) {
    if (pass == nullptr) return "unknown";
    if (std::strcmp(pass, OVERFLOW_PASS_FALLBACK) == 0) return OverflowSkipReport::kOwners[0];
    if (std::strcmp(pass, OVERFLOW_PASS_RECEIVER_PREPASS) == 0) return OverflowSkipReport::kOwners[1];
    if (std::strcmp(pass, OVERFLOW_PASS_MATERIAL_RECEIVERS) == 0) return OverflowSkipReport::kOwners[2];
    return pass;
}

std::string overflowSkipAbandonedLine(const char* pass, const std::string& label, u32 listBits, const char* reason) {
    std::string form = label;
    std::replace(form.begin(), form.end(), ' ', '_');
    return "OVERFLOW-SKIP HOLD-ABANDONED owner=" + std::string(overflowSkipOwnerName(pass)) + " form=" + form + ":bits=" +
           std::to_string(listBits) + " reason=" + reason;
}

std::optional<pipe::PipelineDesc> overflowSkipDesc(const pipe::PipelineDesc& base, u32 listBits) {
    if (base.kind != pipe::PipelineKind::Render) return std::nullopt;
    const std::string& vertex = base.functions[0];
    const char* twinVertex    = nullptr;
    if (vertex == "forward_surface_vs") twinVertex = OVERFLOW_SKIP_VS;
    else if (vertex == "forward_surface_vs_vc") twinVertex = OVERFLOW_SKIP_VS_VC;
    else if (vertex == "phx_decal::forward_surface_vs") twinVertex = OVERFLOW_SKIP_DECAL_VS; // F16 ticket 38c: the decal module's skip stage
    else if (vertex == "phx_decal::forward_surface_vs_vc") twinVertex = OVERFLOW_SKIP_DECAL_VS_VC;
    if (twinVertex == nullptr) return std::nullopt;
    pipe::PipelineDesc twin = base;
    twin.functions[0]       = twinVertex;
    twin.label              = base.label + " (overflow skip)";
    bool found              = false;
    for (u32 i = 0; i < twin.constantCount; ++i) {
        if (twin.constants[i].index == pipe::forward::gen::kTransparencyConstantIndex) {
            twin.constants[i].type = pipe::ConstantType::UInt;
            twin.constants[i].bits = listBits;
            found                  = true;
        }
    }
    if (!found) twin.constant(pipe::forward::gen::kTransparencyConstantIndex, pipe::ConstantType::UInt, listBits);
    return twin;
}

OverflowSkipServe overflowSkipServe(bool skip, bool twinValid, bool twinFinal) {
    if (!skip) return OverflowSkipServe::Base;
    return twinValid && twinFinal ? OverflowSkipServe::Twin : OverflowSkipServe::Miss;
}

bool overflowSkipReady(bool control, bool twinValid, bool twinFinal) { return control || (twinValid && twinFinal); }

std::string overflowSkipWarning(const char* pass, bool control, bool twinValid) {
    const char* reason = "no skip pipeline";
    if (control) reason = "--debug-transparency-corrupt overflow-opaque";
    else if (twinValid) reason = "skip pipeline not final";
    return std::string(pass) + ": overflow skip not served (" + reason +
           "); transparent instances are drawn opaque by this pass if the frame overflows";
}

std::vector<u32> overflowDrawnSlots(std::span<const u32> drawArgs, std::span<const u32> visible,
                                    std::span<const GPUInstance> instances, std::span<const GPUMaterial> materials,
                                    u32 transparencyBits) {
    std::vector<u32> drawn;
    for (size_t c = 0; c + 1 < drawArgs.size(); c += 2) {
        const u32 count = drawArgs[c];
        const u32 first = drawArgs[c + 1];
        for (u32 i = 0; i < count; ++i) {
            const u64 id = u64{first} + i;
            if (id >= visible.size()) break;
            const u32 slot = visible[static_cast<size_t>(id)];
            if (slot >= instances.size()) continue;
            const u32 materialIndex = instances[slot].materialIndex;
            if (materialIndex < materials.size() && candidateTransparent(materials[materialIndex].flags, transparencyBits)) continue;
            drawn.push_back(slot);
        }
    }
    return drawn;
}

MeshletCheckResult withOverflowSkipCheck(MeshletCheckResult r, const OverflowSkipFrame& frame) {
    if (!frame.skip || frame.served >= frame.passes) return r;
    r.pass = false;
    r.failures += "overflow skip: not served by " + std::to_string(frame.passes - frame.served) + " of " +
                  std::to_string(frame.passes) + " passes (" + frame.missing + "); ";
    return r;
}

pipe::PipelineHandle OverflowSkipPipelines::twinOf(OverflowSkipCache& cache, pipe::PipelineHandle base) {
    return twinFor(cache, base, listBits_);
}

pipe::PipelineHandle OverflowSkipPipelines::twinFor(OverflowSkipCache& cache, pipe::PipelineHandle base, u32 listBits) {
    const u64 key = (u64{listBits} << 32) | u64{base};
    const auto known = twins_.find(key);
    if (known != twins_.end()) return known->second;
    const pipe::PipelineDesc desc = cache.descriptor(base);
    const std::optional<pipe::PipelineDesc> twin = overflowSkipDesc(desc, listBits);
    if (!twin && !unknownWarned_) {
        LOG_WARN("%s: no overflow-skip twin for the vertex stage %s", pass_, desc.functions[0].c_str());
        unknownWarned_ = true;
    }
    const pipe::PipelineHandle handle = twin ? cache.request(*twin) : pipe::INVALID_PIPELINE;
    twins_.emplace(key, handle);
    return handle;
}

void OverflowSkipPipelines::setFrame(bool skip, bool control, bool wanted) {
    skip_    = skip;
    control_ = control;
    if (!wanted) armed_ = false; // the scene no longer declares or holds a blended material: no further twin request
}

void OverflowSkipPipelines::request(OverflowSkipCache& cache, pipe::PipelineHandle base, bool loading) {
    armed_ = true;
    if (!loading || base == pipe::INVALID_PIPELINE) return;
    lastBase_ = base; // F16 ticket 22c: until the first serve(), the gate's readiness (readyFor / prewarm) reads the twin prewarmed here
    lastTwin_ = twinOf(cache, base); // prewarm: the twin of the pass's base pipeline, waited for at the scene load
    armedAtLoad_ = true; // second closing review, item 1: armedAtLoad()
    if (lastTwin_ != pipe::INVALID_PIPELINE) {
        cache.waitReady(lastTwin_);
        held_.fill(Hold{}); // the load's holds replace every earlier one
        // F16 R7 (second review, finding 2): made before the scene's first key; the first setHoldKey() adopts it
        if (Hold* hold = holdFor(listBits_)) *hold = Hold{lastTwin_, base, 0u, false};
    }
    // F16 R7 (third review, finding 1): a routed load (RASTER_TRANSPORT in its bits) can lose its last routed instance through an edit the
    // BLEND gate never holds (removing BLEND, SceneStore::setMaterial): when another blended material keeps the list, the same frame
    // carries TRANSPARENCY_BLEND, so that twin is waited for at the load too, and held (a hold is counted as a fallback use).  Closing
    // review, item 3: only when TRANSPARENCY_BLEND is reachable without a held edit (beginLoad); otherwise the lane requests it at run time
    // once a blended material exists (prewarm) and the gate waits for it (second closing review, item 1).
    if ((listBits_ & TRANSPARENCY_RASTER_TRANSPORT) != 0u && blendReachable_) {
        const pipe::PipelineHandle blendTwin = twinFor(cache, base, TRANSPARENCY_BLEND);
        if (blendTwin != pipe::INVALID_PIPELINE) {
            cache.waitReady(blendTwin);
            if (lastTwin_ != pipe::INVALID_PIPELINE) *holdFor(TRANSPARENCY_BLEND) = Hold{blendTwin, base, 0u, false};
        }
    }
}

OverflowSkipPipelines::Hold* OverflowSkipPipelines::holdFor(u32 listBits) {
    switch (listBits) {
    case TRANSPARENCY_BLEND: return &held_[0];
    case TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT: return &held_[1];
    case TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT | TRANSPARENCY_ROUTE_TRANSMISSIVE: return &held_[2];
    default: return nullptr;
    }
}

namespace {
// Two bases one pass may encode in turn: equal but for their specialisation constants (the label is not part of the key).
bool sameButConstants(const pipe::PipelineDesc& a, const pipe::PipelineDesc& b) {
    return pipe::pipelineKey(a.generic()) == pipe::pipelineKey(b.generic());
}
} // namespace

bool OverflowSkipPipelines::twinReadyFor(OverflowSkipCache& cache, pipe::PipelineHandle base) {
    if (!skip_ || !armed_ || control_ || base == pipe::INVALID_PIPELINE) return true;
    const pipe::PipelineHandle twin = twinOf(cache, base);
    return twin != pipe::INVALID_PIPELINE && cache.isFinal(twin);
}

pipe::PipelineHandle OverflowSkipPipelines::serve(OverflowSkipCache& cache, pipe::PipelineHandle base, bool baseIntended) {
    lastBase_ = base; // F16 ticket 22: readyFor / prewarm
    served_   = false;
    // F16 R7 (second closing review, item 3): the skip runs on a base the owner did not want (its twin is not the intended pipeline).
    if (skip_ && armed_ && !control_ && !baseIntended && base != pipe::INVALID_PIPELINE) ++fallbacks_;
    lastTwin_ = armed_ && !control_ && base != pipe::INVALID_PIPELINE ? twinOf(cache, base) : pipe::INVALID_PIPELINE;
    if (armed_ && !control_ && base != pipe::INVALID_PIPELINE) refreshHolds(cache, base); // third closing review, item 3
    const bool valid = lastTwin_ != pipe::INVALID_PIPELINE;
    switch (overflowSkipServe(skip_, valid, valid && cache.isFinal(lastTwin_))) {
    case OverflowSkipServe::Twin:
        served_ = true;
        warned_ = false;
        if (Hold* hold = holdFor(listBits_))
            *hold = Hold{lastTwin_, base, holdKey_, keyed_}; // F16 R7 (second review, finding 2): the key of the frame that encoded it
        return lastTwin_;
    case OverflowSkipServe::Miss: {
        // F16 battery attempt 5 (18.09a.d1): the feature-specialised base became final one frame before its twin; the last final
        // twin of a base that differs only in constants skips the same instances with the same attachments, so it serves instead.
        // Never under the control or for an owner that is not armed: those encode the base by design.  F16 R7 third review: the hold
        // of the frame's list bits (equal bits, as before).  Closing review, item 1: its constants differ (a union-0 twin has no
        // extension lobes), so holds() counts it and the adapter notes a fallback use.
        const Hold* hold = holdFor(listBits_);
        if (armed_ && !control_ && hold != nullptr && hold->twin != pipe::INVALID_PIPELINE && hold->base != base && cache.isFinal(hold->twin) &&
            sameButConstants(cache.descriptor(hold->base), cache.descriptor(base))) {
            heldSinceTake_ = true; // second closing review, item 4: the engine attributes it (OverflowSkipHoldLedger)
            if (holds_++ == 0)
                LOG_INFO("%s: the twin of the served base is not final yet; the final twin of an earlier base (same functions and attachments) serves",
                         pass_);
            served_ = true;
            return hold->twin;
        }
        ++misses_;
        if (!warned_) {
            LOG_WARN("%s", overflowSkipWarning(pass_, control_, valid).c_str());
            warned_ = true;
            ++warnings_;
        }
        return base;
    }
    case OverflowSkipServe::Base: break;
    }
    warned_ = false;
    return base;
}

void OverflowSkipPipelines::refreshHolds(OverflowSkipCache& cache, pipe::PipelineHandle base) {
    // F16 R7 (third closing review, item 3): the holds of the other list-bit values follow the served base as soon as its twins with
    // those bits are final (the lane requests them: the gate bits of a held edit, TRANSPARENCY_BLEND while a blended material exists
    // under routed bits); a lookup only, never a request (no allocation).  The frame's own value is refreshed by the Twin case.
    static constexpr std::array<u32, 3> kValues{TRANSPARENCY_BLEND, TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT,
                                                TRANSPARENCY_BLEND | TRANSPARENCY_RASTER_TRANSPORT | TRANSPARENCY_ROUTE_TRANSMISSIVE};
    for (const u32 value : kValues) {
        if (value == listBits_) continue;
        const auto known = twins_.find((u64{value} << 32) | u64{base});
        if (known == twins_.end() || known->second == pipe::INVALID_PIPELINE || !cache.isFinal(known->second)) continue;
        if (Hold* hold = holdFor(value)) *hold = Hold{known->second, base, holdKey_, keyed_};
    }
}

bool OverflowSkipPipelines::ready(const OverflowSkipCache& cache) const {
    const bool valid = lastTwin_ != pipe::INVALID_PIPELINE;
    return overflowSkipReady(control_, valid, valid && cache.isFinal(lastTwin_));
}

void OverflowSkipPipelines::prewarmTwin(OverflowSkipCache& cache, pipe::PipelineHandle base, u32 listBits) {
    if (!armed_ || control_ || base == pipe::INVALID_PIPELINE || listBits == 0u) return;
    // F16 R7 (second closing review, item 1): a base a later frame may serve, for prewarm() / readyFor() of every gate value (scene load
    // only: no frame allocates here).
    if (std::find(laterBases_.begin(), laterBases_.end(), base) == laterBases_.end()) laterBases_.push_back(base);
    // Closing review, item 3: not reachable at the load; once a blended material exists the lane requests it (prewarm), the gate waits.
    if (listBits == TRANSPARENCY_BLEND && !blendReachable_) return;
    const pipe::PipelineHandle twin = twinFor(cache, base, listBits);
    if (twin != pipe::INVALID_PIPELINE) cache.waitReady(twin);
}

void OverflowSkipPipelines::prewarm(OverflowSkipCache& cache, u32 listBits) {
    if (!armed_ || control_ || listBits == 0u || lastBase_ == pipe::INVALID_PIPELINE) return;
    twinFor(cache, lastBase_, listBits); // requested and cached in twins_, never served here
    for (const pipe::PipelineHandle base : laterBases_) twinFor(cache, base, listBits); // second closing review, item 1: never waited for
}

bool OverflowSkipPipelines::readyFor(const OverflowSkipCache& cache, u32 listBits) const {
    if (control_) return true;
    if (lastBase_ == pipe::INVALID_PIPELINE) return false;
    // Third closing review, item 5: a twin that can never become final is abandoned (counted ready, reported once), never waited for.
    // R7 residual review (LOW): the dedupe first; the descriptor (a PipelineDesc copy with heap strings) only for the line it prints.
    const auto abandon = [&](u64 key, pipe::PipelineHandle labelled, const char* reason) {
        if (std::find(abandoned_.begin(), abandoned_.end(), key) != abandoned_.end()) return;
        abandoned_.push_back(key);
        std::printf("%s\n", overflowSkipAbandonedLine(pass_, cache.descriptor(labelled).label, listBits, reason).c_str());
        std::fflush(stdout);
    };
    const auto finalTwin = [&](pipe::PipelineHandle base) {
        const u64 key    = (u64{listBits} << 32) | u64{base};
        const auto known = twins_.find(key);
        if (known == twins_.end()) return false; // not requested yet: the lane requests every value the gate waits for (prewarm)
        if (known->second == pipe::INVALID_PIPELINE) {
            abandon(key, base, "no-twin");
            return true;
        }
        if (cache.isFinal(known->second)) return true;
        if (cache.failed(known->second)) {
            abandon(key, known->second, "failed");
            return true;
        }
        return false;
    };
    if (!finalTwin(lastBase_)) return false;
    for (const pipe::PipelineHandle base : laterBases_) // second closing review, item 1: every base a later frame may serve
        if (!finalTwin(base)) return false;
    return true;
}

OverflowSkipReport overflowSkipReport(const std::array<OverflowSkipCounters, 3>& now, const std::array<OverflowSkipCounters, 3>& atStart,
                                      bool forcedOverflow, bool control) {
    OverflowSkipReport r;
    r.total          = now;
    r.forcedOverflow = forcedOverflow;
    r.control        = control;
    for (size_t i = 0; i < now.size(); ++i) {
        r.measured[i].misses = now[i].misses >= atStart[i].misses ? now[i].misses - atStart[i].misses : now[i].misses;
        r.measured[i].holds  = now[i].holds >= atStart[i].holds ? now[i].holds - atStart[i].holds : now[i].holds;
        r.measured[i].fallbacks = now[i].fallbacks >= atStart[i].fallbacks ? now[i].fallbacks - atStart[i].fallbacks : now[i].fallbacks;
        r.measured[i].neutralHolds =
            now[i].neutralHolds >= atStart[i].neutralHolds ? now[i].neutralHolds - atStart[i].neutralHolds : now[i].neutralHolds;
    }
    return r;
}

std::string overflowSkipVerdict(const OverflowSkipReport& r) {
    if (!r.forcedOverflow || r.control) return {};
    for (const OverflowSkipCounters& c : r.measured)
        if (c.misses != 0u || c.holds != 0u || c.fallbacks != 0u) return "FAIL";
    return "PASS";
}

std::vector<std::string> overflowSkipFailLines(const OverflowSkipReport& r) {
    std::vector<std::string> lines;
    if (overflowSkipVerdict(r) != "FAIL") return lines;
    for (size_t i = 0; i < r.measured.size(); ++i) {
        const OverflowSkipCounters& c = r.measured[i];
        if (c.misses == 0u && c.holds == 0u && c.fallbacks == 0u) continue;
        lines.push_back("OVERFLOW-SKIP FAIL owner=" + std::string(OverflowSkipReport::kOwners[i]) + " misses=" + std::to_string(c.misses) +
                        " holds=" + std::to_string(c.holds) + " fallbacks=" + std::to_string(c.fallbacks));
    }
    return lines;
}

std::string formatOverflowSkipSuffix(const OverflowSkipReport& r) {
    std::string line = " | overflow-skip";
    u64 misses = 0, holds = 0, neutral = 0, fallbacks = 0;
    for (size_t i = 0; i < r.total.size(); ++i) {
        line += (i == 0 ? " " : ", ") + std::string(OverflowSkipReport::kOwners[i]) + " misses " + std::to_string(r.total[i].misses) +
                " holds " + std::to_string(r.total[i].holds) + " neutral " + std::to_string(r.total[i].neutralHolds) + " fallbacks " +
                std::to_string(r.total[i].fallbacks) + " (measured " + std::to_string(r.measured[i].misses) + " " +
                std::to_string(r.measured[i].holds) + " " + std::to_string(r.measured[i].neutralHolds) + " " +
                std::to_string(r.measured[i].fallbacks) + ")";
        misses += r.measured[i].misses;
        holds += r.measured[i].holds;
        neutral += r.measured[i].neutralHolds;
        fallbacks += r.measured[i].fallbacks;
    }
    line += ", measured misses " + std::to_string(misses) + " holds " + std::to_string(holds) + " neutral " + std::to_string(neutral) +
            " fallbacks " + std::to_string(fallbacks);
    if (const std::string verdict = overflowSkipVerdict(r); !verdict.empty()) line += " | overflow-skip " + verdict;
    return line;
}

std::string overflowSkipJson(const OverflowSkipReport& r) {
    std::string json = "{";
    OverflowSkipCounters sum;
    for (size_t i = 0; i < r.total.size(); ++i) {
        json += "\"" + std::string(OverflowSkipReport::kOwners[i]) + "\":{\"misses\":" + std::to_string(r.total[i].misses) +
                ",\"holds\":" + std::to_string(r.total[i].holds) + ",\"neutral_holds\":" + std::to_string(r.total[i].neutralHolds) +
                ",\"fallbacks\":" + std::to_string(r.total[i].fallbacks) + ",\"measured_misses\":" + std::to_string(r.measured[i].misses) +
                ",\"measured_holds\":" + std::to_string(r.measured[i].holds) +
                ",\"measured_neutral_holds\":" + std::to_string(r.measured[i].neutralHolds) +
                ",\"measured_fallbacks\":" + std::to_string(r.measured[i].fallbacks) + "},";
        sum.misses += r.measured[i].misses;
        sum.holds += r.measured[i].holds;
        sum.neutralHolds += r.measured[i].neutralHolds;
        sum.fallbacks += r.measured[i].fallbacks;
    }
    json += "\"misses\":" + std::to_string(sum.misses) + ",\"holds\":" + std::to_string(sum.holds) +
            ",\"neutral_holds\":" + std::to_string(sum.neutralHolds) + ",\"fallbacks\":" + std::to_string(sum.fallbacks) + ",";
    const std::string verdict = overflowSkipVerdict(r);
    json += "\"verdict\":" + (verdict.empty() ? std::string("null") : "\"" + verdict + "\"") + "}";
    return json;
}

} // namespace phosphor
