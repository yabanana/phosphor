#include "renderer/overflow_skip.h"

#include "core/log.h"
#include "pipeline/forward_variants.generated.h"
#include "renderer/transparent_candidates.h"

#include <utility>

namespace phosphor {

std::optional<pipe::PipelineDesc> overflowSkipDesc(const pipe::PipelineDesc& /*base*/) { return std::nullopt; }

OverflowSkipServe overflowSkipServe(bool /*skip*/, bool /*twinValid*/, bool /*twinFinal*/) { return OverflowSkipServe::Base; }

bool overflowSkipReady(bool /*control*/, bool /*twinValid*/, bool /*twinFinal*/) { return false; }

std::string overflowSkipWarning(const char* /*pass*/, bool /*control*/, bool /*twinValid*/) { return {}; }

std::vector<u32> overflowDrawnSlots(std::span<const u32> /*drawArgs*/, std::span<const u32> /*visible*/,
                                    std::span<const GPUInstance> /*instances*/, std::span<const GPUMaterial> /*materials*/,
                                    u32 /*transparencyBits*/) {
    return {};
}

MeshletCheckResult withOverflowSkipCheck(MeshletCheckResult r, const OverflowSkipFrame& /*frame*/) { return r; }

void OverflowSkipPipelines::request(OverflowSkipCache& /*cache*/, pipe::PipelineHandle /*base*/, bool /*loading*/) {}
void OverflowSkipPipelines::setFrame(bool /*skip*/, bool /*control*/, bool /*wanted*/) {}
pipe::PipelineHandle OverflowSkipPipelines::serve(OverflowSkipCache& /*cache*/, pipe::PipelineHandle base) { return base; }
bool OverflowSkipPipelines::ready(const OverflowSkipCache& /*cache*/) const { return false; }
pipe::PipelineHandle OverflowSkipPipelines::twinOf(OverflowSkipCache& /*cache*/, pipe::PipelineHandle /*base*/) {
    return pipe::INVALID_PIPELINE;
}

} // namespace phosphor
