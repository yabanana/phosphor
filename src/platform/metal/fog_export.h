#pragma once

#include "core/types.h"
#include "platform/metal/metal_context.h"
#include "renderer/gpu_types.h"
#include "rendergraph/render_graph.h"

#include <string>

namespace phosphor {

class MetalGraphExecutor;

// ---------------------------------------------------------------------------
// FogExport -- --export-fog DIR (F16 ticket 17), owned by AtmospherePasses and created only with the option.  On the exported frame
// (fogExportFrame, renderer/fog_export_files.h) the blit pass "Fog export snapshot" copies this frame's integrated froxel prefix and
// filtered injection into two shared buffers created here at construction (no allocation in measured frames, rule O7); once that frame's
// shared-event value is reached, consume() writes the three files of renderer/fog_export_files.h.  The pattern of
// platform/metal/reference_snapshot.cpp (requested frame, graph version, CPU read after completion).
// ---------------------------------------------------------------------------

class FogExport {
public:
    /// `cells` = gridX * gridY * gridZ of the fog settings; creates the two shared buffers.
    FogExport(MetalContext& context, std::string directory, u64 frame, u64 cells);
    ~FogExport();

    FogExport(const FogExport&) = delete;
    FogExport& operator=(const FogExport&) = delete;

    /// Every frame once the fog parameters are uploaded: true when the snapshot pass enters or leaves the graph (the owner then bumps
    /// its graph version, which is in the engine's graph key).
    [[nodiscard]] bool prepare(u32 slot, u64 frameIndex, const GPUFogParams& params);
    /// After the fog passes: on the exported frame, the snapshot pass that reads `integrated` and `cells` (this graph's refs).
    void addToGraph(rg::RenderGraph& graph, rg::BufferRef integrated, rg::BufferRef cells);
    /// On the exported frame: the two shared buffers bound to the snapshot's imports.
    void bindFrame(MetalGraphExecutor& executor);
    /// A frame slot completed: on the exported frame's slot, writes the files (once).
    void consume(u32 slot);

private:
    MetalContext& context_;
    std::string   directory_;
    u64           frame_ = 0;
    u64           cells_ = 0;
    MTL::Buffer*  integrated_ = nullptr; // shared copy of "Integrated froxel volume"
    MTL::Buffer*  cellsCopy_  = nullptr; // shared copy of "Filtered froxel injection"
    GPUFogParams  params_{};             // the exported frame's parameters (CPU copy)
    rg::BufferRef integratedRef_, cellsRef_;
    u32           slot_      = 0;
    bool          requested_ = false;
    bool          recorded_  = false;
    bool          done_      = false;
};

} // namespace phosphor
