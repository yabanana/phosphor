// F16 ticket 17: --export-fog DIR (platform/metal/fog_export.h).
#include "platform/metal/fog_export.h"
#include "core/log.h"
#include "platform/metal/gpu_memory.h"
#include "platform/metal/metal_graph_executor.h"
#include "renderer/f16_names.h"
#include "renderer/fog_export_files.h"
#include "rendergraph/pass_context.h"

#include <span>
#include <stdexcept>
#include <utility>

namespace phosphor {

FogExport::FogExport(MetalContext& context, std::string directory, u64 frame, u64 cells)
    : context_(context), directory_(std::move(directory)), frame_(frame), cells_(cells) {
    if (cells_ == 0u) throw std::invalid_argument("--export-fog without a froxel grid (F16 ticket 17)");
    integrated_ = context_.memory().newBuffer(cells_ * sizeof(GPUFogIntegrated), MTL::ResourceStorageModeShared, MemoryCategory::Other,
                                              "Fog export integrated");
    cellsCopy_  = context_.memory().newBuffer(cells_ * sizeof(GPUFogCell), MTL::ResourceStorageModeShared, MemoryCategory::Other,
                                              "Fog export cells");
    if (!integrated_ || !cellsCopy_) throw std::runtime_error("Fog export buffer allocation failed (F16 ticket 17)");
}

FogExport::~FogExport() {
    context_.waitIdle();
    context_.memory().release(integrated_, MemoryCategory::Other);
    context_.memory().release(cellsCopy_, MemoryCategory::Other);
}

bool FogExport::prepare(u32 slot, u64 frameIndex, const GPUFogParams& params) {
    const bool was = requested_;
    requested_     = !done_ && frameIndex == frame_;
    if (requested_) {
        slot_     = slot;
        params_   = params;
        recorded_ = false;
    }
    return was != requested_;
}

void FogExport::addToGraph(rg::RenderGraph& graph, rg::BufferRef integrated, rg::BufferRef cells) {
    integratedRef_ = {};
    cellsRef_      = {};
    if (!requested_) return;
    if (!integrated.valid() || !cells.valid()) throw std::logic_error("Fog export without this graph's froxel buffers (F16 ticket 17)");
    integratedRef_ = graph.importBuffer("Fog export integrated", rg::BufferDesc{integrated_->length()}, rg::ImportPerFrame | rg::ImportOutput);
    cellsRef_      = graph.importBuffer("Fog export cells", rg::BufferDesc{cellsCopy_->length()}, rg::ImportPerFrame | rg::ImportOutput);
    graph.addPass(
        std::string(f16::pass::kFogExportSnapshot), rg::PassType::Blit,
        [&](rg::PassBuilder& b) {
            b.read(integrated, rg::Usage::CopySrc, rg::StageBlit);
            b.read(cells, rg::Usage::CopySrc, rg::StageBlit);
            integratedRef_ = b.write(integratedRef_, rg::Usage::CopyDst, rg::StageBlit);
            cellsRef_      = b.write(cellsRef_, rg::Usage::CopyDst, rg::StageBlit);
        },
        [this, integrated, cells](rg::PassContext& ctx) {
            auto* encoder          = static_cast<MTL4::ComputeCommandEncoder*>(ctx.encoder());
            auto* sourceIntegrated = static_cast<MTL::Buffer*>(ctx.buffer(integrated));
            auto* sourceCells      = static_cast<MTL::Buffer*>(ctx.buffer(cells));
            if (!encoder || !sourceIntegrated || !sourceCells)
                throw std::logic_error("Fog export snapshot encoded without its encoder or froxel buffers (F16 ticket 17)");
            encoder->copyFromBuffer(sourceIntegrated, 0, integrated_, 0, integrated_->length());
            encoder->copyFromBuffer(sourceCells, 0, cellsCopy_, 0, cellsCopy_->length());
            recorded_ = true;
        });
}

void FogExport::bindFrame(MetalGraphExecutor& executor) {
    if (!requested_) return;
    executor.bindBuffer(integratedRef_, integrated_);
    executor.bindBuffer(cellsRef_, cellsCopy_);
}

void FogExport::consume(u32 slot) {
    if (!recorded_ || done_ || slot != slot_) return;
    if (context_.frameEvent()->signaledValue() <= frame_)
        throw std::logic_error("Fog export read before its frame completed (F16 ticket 17)");
    const size_t count = static_cast<size_t>(cells_);
    const std::string error =
        writeFogExport(directory_, params_, frame_, std::span(static_cast<const GPUFogIntegrated*>(integrated_->contents()), count),
                       std::span(static_cast<const GPUFogCell*>(cellsCopy_->contents()), count));
    if (!error.empty()) throw std::runtime_error(error + " (F16 ticket 17)");
    done_     = true;
    recorded_ = false;
    LOG_INFO("F16 fog export: frame %llu written to %s", static_cast<unsigned long long>(frame_), directory_.c_str());
}

} // namespace phosphor
