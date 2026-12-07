#include "renderer/overflow_skip.h"

#include "core/log.h"
#include "pipeline/forward_variants.generated.h"
#include "pipeline/pipeline_key.h"
#include "renderer/transparent_candidates.h"

#include <utility>

namespace phosphor {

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
    if (lastTwin_ != pipe::INVALID_PIPELINE) {
        cache.waitReady(lastTwin_);
        held_.clear(); // the load's holds replace every earlier one
        // F16 R7 (second review, finding 2): made before the scene's first key; the first setHoldKey() adopts it
        held_[listBits_] = Hold{lastTwin_, base, 0u, false};
    }
    // F16 R7 (third review, finding 1): a routed load (RASTER_TRANSPORT in its bits) can lose its last routed instance through an edit the
    // BLEND gate never holds (removing BLEND, SceneStore::setMaterial): when another blended material keeps the list, the same frame
    // carries TRANSPARENCY_BLEND, so that twin is waited for at the load too, and held: an owner whose frames serve a base other than
    // the load's (the visibility fallback's full-union base, R7) finds it when that frame asks for a twin not requested before.
    if ((listBits_ & TRANSPARENCY_RASTER_TRANSPORT) != 0u) {
        const pipe::PipelineHandle blendTwin = twinFor(cache, base, TRANSPARENCY_BLEND);
        if (blendTwin != pipe::INVALID_PIPELINE) {
            cache.waitReady(blendTwin);
            if (lastTwin_ != pipe::INVALID_PIPELINE) held_[TRANSPARENCY_BLEND] = Hold{blendTwin, base, 0u, false};
        }
    }
}

namespace {
// Two bases one pass may encode in turn: equal but for their specialisation constants (the label is not part of the key).
bool sameButConstants(const pipe::PipelineDesc& a, const pipe::PipelineDesc& b) {
    return pipe::pipelineKey(a.generic()) == pipe::pipelineKey(b.generic());
}
} // namespace

pipe::PipelineHandle OverflowSkipPipelines::serve(OverflowSkipCache& cache, pipe::PipelineHandle base) {
    lastBase_ = base; // F16 ticket 22: readyFor / prewarm
    served_   = false;
    lastTwin_ = armed_ && !control_ && base != pipe::INVALID_PIPELINE ? twinOf(cache, base) : pipe::INVALID_PIPELINE;
    const bool valid = lastTwin_ != pipe::INVALID_PIPELINE;
    switch (overflowSkipServe(skip_, valid, valid && cache.isFinal(lastTwin_))) {
    case OverflowSkipServe::Twin:
        served_ = true;
        warned_ = false;
        held_[listBits_] = Hold{lastTwin_, base, holdKey_, keyed_}; // F16 R7 (second review, finding 2): the key of the frame that encoded it
        return lastTwin_;
    case OverflowSkipServe::Miss: {
        // F16 battery attempt 5 (18.09a.d1): the feature-specialised base became final one frame before its twin; the last final
        // twin of a base that differs only in constants skips the same instances with the same attachments, so it serves instead.
        // Never under the control or for an owner that is not armed: those encode the base by design.  F16 R7 third review: the hold
        // of the frame's list bits (equal bits, as before).
        const auto hold = held_.find(listBits_);
        if (armed_ && !control_ && hold != held_.end() && hold->second.twin != pipe::INVALID_PIPELINE && hold->second.base != base &&
            cache.isFinal(hold->second.twin) &&
            sameButConstants(cache.descriptor(hold->second.base), cache.descriptor(base))) {
            if (holds_++ == 0)
                LOG_INFO("%s: the twin of the served base is not final yet; the final twin of an earlier base (same functions and attachments) serves",
                         pass_);
            served_ = true;
            return hold->second.twin;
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

bool OverflowSkipPipelines::ready(const OverflowSkipCache& cache) const {
    const bool valid = lastTwin_ != pipe::INVALID_PIPELINE;
    return overflowSkipReady(control_, valid, valid && cache.isFinal(lastTwin_));
}

void OverflowSkipPipelines::prewarmTwin(OverflowSkipCache& cache, pipe::PipelineHandle base, u32 listBits) {
    if (!armed_ || control_ || base == pipe::INVALID_PIPELINE || listBits == 0u) return;
    const pipe::PipelineHandle twin = twinFor(cache, base, listBits);
    if (twin != pipe::INVALID_PIPELINE) cache.waitReady(twin);
}

void OverflowSkipPipelines::prewarm(OverflowSkipCache& cache, u32 listBits) {
    if (!armed_ || control_ || listBits == 0u || lastBase_ == pipe::INVALID_PIPELINE) return;
    twinFor(cache, lastBase_, listBits); // requested and cached in twins_, never served here
}

bool OverflowSkipPipelines::readyFor(const OverflowSkipCache& cache, u32 listBits) const {
    if (control_) return true;
    if (lastBase_ == pipe::INVALID_PIPELINE) return false;
    const auto known = twins_.find((u64{listBits} << 32) | u64{lastBase_});
    return known != twins_.end() && known->second != pipe::INVALID_PIPELINE && cache.isFinal(known->second);
}

} // namespace phosphor
