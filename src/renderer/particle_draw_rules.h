#pragma once
// F16 ticket 33b: the portable rules of the particle raster (phosphor_core: no Metal or Apple header), so that the doctests run the code the
// engine runs: the offset of "Particle draw arguments" in "Particle order lists", the draw pipeline's descriptor, the view words of the near
// cull in every order mode and the drawn counter's graph import.  The Metal side: platform/metal/particle_passes.cpp (the argument kernel,
// the region) and platform/metal/transparency_passes_particles.cpp (the draw, the counters); the shaders: shaders/particles_raster.metal.
#include "core/types.h"
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_types.h"
#include "renderer/oit_layout.h"
#include "renderer/particle_draw_layout.h"
#include "renderer/particle_order_reference.h"
#include "rendergraph/render_graph.h"

namespace phosphor {

/// Byte offset of "Particle draw arguments" in "Particle order lists": 256-aligned after particleOrderLayout(capacity).bytes (`sorted`,
/// --particle-sort on) or after the identity list u32[capacity] (--particle-sort off).  The buffer is this offset +
/// PARTICLE_DRAW_REGION_BYTES long.
[[nodiscard]] inline u64 particleDrawRegionOffset(u32 capacity, bool sorted) {
    const u64 end = sorted ? particleOrderLayout(capacity).bytes : static_cast<u64>(capacity) * sizeof(u32);
    return (end + 255u) / 256u * 256u;
}

/// The particle draw (shaders/particles_raster.metal): no object stage, PARTICLE_GROUP mesh threads, no payload, the accumulation output
/// and the explicit imageblock of the Transparency pipelines (final-only, directive R20), no function constant (the module declares none).
[[nodiscard]] inline pipe::PipelineDesc particleDrawMeshDesc() {
    pipe::PipelineDesc d;
    d.kind      = pipe::PipelineKind::Mesh;
    d.label     = "Particle draw";
    d.functions = {"", "particle_mesh", "particle_fs"};
    d.mesh      = {0, PARTICLE_GROUP, 0, 0};
    d.output(0, rg::Format::RGBA16Float);
    d.imageblockSampleLength = OIT_SAMPLE_BYTES;
    return d;
}

/// The view words of the near cull in every order mode (ticket 33a R4): viewRow = minus row 2 of the column-major view, nearPlane.  Every
/// other word is unchanged: no PARTICLE_PARAM_SORT and no sortSlices (fillParticleOrderParams adds both with --particle-sort on).
inline void fillParticleViewParams(GPUParticleParams& params, const float view[16], float nearPlane) {
    params.viewRow[0] = -view[2];
    params.viewRow[1] = -view[6];
    params.viewRow[2] = -view[10];
    params.viewRow[3] = -view[14];
    params.nearPlane  = nearPlane;
}

/// The drawn counter of one frame slot as a graph import: another buffer every frame (ImportPerFrame), read by the CPU after the frame
/// (ImportOutput).  TransparencyPasses binds the slot's buffer to it.
[[nodiscard]] inline rg::BufferRef importParticleDrawn(rg::RenderGraph& graph) {
    return graph.importBuffer("Particle drawn counter", rg::BufferDesc{static_cast<u64>(PARTICLE_DRAWN_WORDS) * 4u},
                              rg::ImportPerFrame | rg::ImportOutput);
}

} // namespace phosphor
