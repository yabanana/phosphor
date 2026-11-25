#pragma once

// F16.3 (ticket 32): the portable side of the particle depth ordering -- the reference sort, the comparison with the GPU's list, the
// check field and the dump, the layout of the order buffer, the launch rule and the render-graph declaration of the "Particle order"
// pass.  No Metal header: all of it is tested through the real code (tests/test_particle_order.cpp); the kernels are
// shaders/particle_order.metal, their maths renderer/particle_order_math.h, the module platform/metal/particle_passes.
//
// The reference is std::stable_sort on the slice (a different algorithm from the GPU's counting sort), written from the order
// contract of the ticket: larger slice = farther = drawn first, pool order inside a slice.

#include "core/launch_options.h"
#include "core/types.h"
#include "renderer/gpu_types.h"
#include "renderer/particle_check.h"
#include "rendergraph/render_graph.h"

#include <span>
#include <string>
#include <vector>

namespace phosphor {

enum class ParticleOrderMode : u8 { None, Sorted, Identity };
enum class ParticleOrderDirection : u8 { BackToFront, FrontToBack };

/// R2 STAGING: Sorted only with an explicit `--particle-sort on`, Identity with `--particle-sort off`, None when not given.
/// Body, exactly two statements (33b deletes the first):
///   if (!o.particleSortGiven) return ParticleOrderMode::None; // F16 ticket 32 staging (R2)
///   return o.particleSort ? ParticleOrderMode::Sorted : ParticleOrderMode::Identity;
[[nodiscard]] ParticleOrderMode particleOrderMode(const LaunchOptions& o);

/// Item 1 of the ticket: viewRow = minus row 2 of the column-major view (view[2], view[6], view[10], view[14]), nearPlane,
/// sortSlices = PARTICLE_SORT_SLICES, flags |= PARTICLE_PARAM_SORT; every other word unchanged (sortNear / sortFar stay 0).
void fillParticleOrderParams(GPUParticleParams& params, const float view[16], float nearPlane);

struct ParticleOrderReference {
    std::vector<u32> order;               // pool indices, draw order
    u32 keyMin = 0xffffffffu, keyMax = 0; // the clear values for an empty pool
    u32 shift = 0, slices = 0;            // slices = occupied slices
};

/// std::stable_sort of [0, n) on the slice, descending (BackToFront) or ascending (FrontToBack): not the GPU's counting sort.
/// Keys from particleOrderKey(pool[i], params), shift from params.sortSlices.
[[nodiscard]] ParticleOrderReference particleOrderReference(std::span<const GPUParticle> pool, const GPUParticleParams& params,
                                                            ParticleOrderDirection direction = ParticleOrderDirection::BackToFront);

struct ParticleOrderLayout {
    u64 order = 0, keys = 0, rank = 0, hist = 0, header = 0, bytes = 0;
};

/// Byte offsets of the regions of "Particle order lists" (each 256-aligned): order u32[capacity], keys u32[capacity],
/// rank u32[capacity], hist u32[groupCount * PARTICLE_SORT_SLICES], header u32[PARTICLE_ORDER_HEADER_WORDS]; bytes = the end.
[[nodiscard]] ParticleOrderLayout particleOrderLayout(u32 capacity);

struct ParticleOrderCheck {
    bool checked = false;  // a sort field is printed (mode Sorted or Identity on a check frame)
    bool identity = false; // Identity: compared with order[i] = i, no bounds, no control
    u64  compared = 0, mismatches = 0, firstMismatch = 0;
    bool boundsOk = true;
    u32  gpuKeyMin = 0, gpuKeyMax = 0, cpuKeyMin = 0, cpuKeyMax = 0;
    u32  slices = 0;            // occupied slices of the reference
    u64  controlMismatches = 0; // R7: positions where the GPU list differs from the FrontToBack reference
    [[nodiscard]] bool pass() const { return !checked || (mismatches == 0 && boundsOk); }
};

/// Sorted: the GPU list against particleOrderReference(pool, params), its bounds against the reference's, and the control count
/// against the FrontToBack reference.  Identity: against order[i] = i.  None: `{}` (not checked).
[[nodiscard]] ParticleOrderCheck compareParticleOrder(std::span<const u32> gpuOrder, u32 gpuKeyMin, u32 gpuKeyMax,
                                                      std::span<const GPUParticle> pool, const GPUParticleParams& params,
                                                      ParticleOrderMode mode);

/// `sort ok (slices K, control M)`, `sort FAIL (X of N, first P; bounds gpu A B cpu C D; slices K, control M)`,
/// `sort ok (identity)`, `sort FAIL (X of N, first P; identity)`; empty when not checked.
[[nodiscard]] std::string formatParticleSortField(const ParticleOrderCheck& o);

/// 31b's line with the sort field before the verdict; `!o.checked`: formatParticleCheck(r) unchanged.
[[nodiscard]] std::string formatParticleCheckLine(const ParticleCheckResult& r, const ParticleOrderCheck& o);

/// `<directory>/<stem>.bin` = the u32 words little-endian (0 bytes when empty); on failure `error` names the path and the result is false.
[[nodiscard]] bool writeParticleOrderDump(const std::string& directory, const std::string& stem, std::span<const u32> order,
                                          std::string& error);

/// The "Particle order" pass (ticket 32): reads `pool` and `state`, writes `orderLists`; returns the written version.
[[nodiscard]] rg::BufferRef declareParticleOrderPass(rg::RenderGraph& graph, rg::BufferRef pool, rg::BufferRef state,
                                                     rg::BufferRef orderLists, rg::ExecuteFn encode);

} // namespace phosphor
