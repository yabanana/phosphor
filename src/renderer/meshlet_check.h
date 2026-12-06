#pragma once

#include "core/types.h"
#include "renderer/gpu_types.h"
#include "renderer/meshlet_cull_reference.h"
#include "renderer/transparent_candidates.h"

#include <span>
#include <string>

namespace phosphor {

// ---------------------------------------------------------------------------
// F6.7 --debug-meshlets: compare what the GPU did in one completed frame with
// the CPU references (renderer/meshlet_cull_reference.h).  Portable: the
// caller (platform/metal/meshlet_check.cpp) reads the buffers back.
//
// Checks, each named in the result:
//   overflow    the overflow word and gate are 0 (a capacity that is an
//               upper bound can never overflow)
//   candidates  the candidate list, class ranges and phase-A indirect
//               arguments equal buildCandidatesReference exactly
//   decisionsA  every candidate's recorded phase-A decision equals
//               meshletDecisionPhaseA against the history snapshot, except
//               where the decision flips inside the rounding band (bounds
//               radius and cone cutoff +-1e-4, occlusion margin < 1e-4)
//   bflags      (two-phase) B flag == (decision A == HISTORY)
//   blist       the B list, ranges and arguments equal buildBListReference
//               of the GPU flags
//   decisionsB  every B entry's recorded decision equals meshletDecisionPhaseB
//               against the CURRENT pyramid read back (band as above)
//   lost        no surface lost: every candidate the GPU rejected as occluded
//               in phase B is also occluded against the CPU pyramid of the
//               FINAL depth (current <= final pointwise in reverse-Z, so a
//               correct rejection always passes; a too-near pyramid fails)
//   pyramids    the new history equals buildHiZReference(final depth) bit for
//               bit; current <= new history texel by texel; every level of
//               the current pyramid and of the history snapshot is the min of
//               its children
//   transparent (F16 ticket 08) with the list: the transparent list, its range, the arguments of its one draw and its
//               counter equal buildSplitCandidatesReference; without the list: no meshlet of the frame is transparent (a
//               blended meshlet left in the opaque list fails, decision 11)
//               F16 ticket 12: the reference is the admitted tail of the counted cap (transparentAdmission, the frame's budget)
//   joint gate  (F16 ticket 08) an overflow frame with the list has gate 1, both counts 0 and empty ranges
//   order icb   (F16 closure, OIT5 review R1) every frame with the list, overflow included: the reference ordered pairs (kept
//               transparent slots that write meshlets) <= params.transparentOrderCommands and GPUTransparentCounters::
//               orderShortfall == 0 (the order ICB held them all; --debug-meshlets-corrupt ocount must FAIL here)
//   counters    candidates, drawnA + frustum + cone + history (+ size) ==
//               candidates, testedB == history rejects == B total, drawnB +
//               occludedB == testedB, and the counts equal the decisions
// ---------------------------------------------------------------------------

struct MeshletCheckInput {
    GPUMeshletCullParams params{}; // the frame's (copy written by the host)
    bool twoPhase = false;
    u64  capacity = 0;
    u32  slotCount = 0;
    std::span<const GPUInstance>      instances;   // slot space (GPU readback)
    std::span<const GPUMaterial>      materials;   // GPU readback
    std::span<const u32>              sceneFlags;  // F5 cull flags (GPU readback)
    std::span<const GPUMeshInfo>      meshes;      // CPU (GpuScene)
    std::span<const GPUMeshletBounds> bounds;      // CPU (GpuScene)
    std::span<const GPUMeshlet>       meshlets;    // CPU (GpuScene)
    std::span<const GPUMeshletCandidate> candidates; // capacity
    std::span<const GPUMeshletCandidate> bList;      // capacity
    std::span<const u32> bFlags;                     // capacity
    std::span<const u32> decisions;                  // 2 * capacity
    const GPUMeshletDrawRange* ranges = nullptr;     // MESHLET_DRAWS
    const u32* args = nullptr;                       // MESHLET_DRAWS * 3
    GPUMeshletCounters counters{};
    u32 gate = 0;
    // F16 ticket 08: the frame ran the transparent kernels; the readback of their lists.
    bool transparentList = false;
    u32 transparencyBits = TRANSPARENT_LIST_BITS; // F16 ticket 24: the list bits the frame ran with
    std::span<const GPUMeshletCandidate> transparentCandidates; // capacity
    const GPUMeshletDrawRange* transparentRange = nullptr;
    const u32* transparentArgs = nullptr; // TRANSPARENT_ARGS_WORDS
    GPUTransparentCounters transparentCounters{};
    // F16 ticket 12: the frame's GPUMeshletCullParams::transparentTriangleBudget (the platform readback copies it from `params` on a
    // frame that ran the list); the default keeps a synthetic input at the whole cap.
    u32 transparentTriangleBudget = TRANSPARENT_TRIANGLE_CAP;
    // Pyramids read back level after level (tight rows) and the final depth.
    std::span<const float> history;  // phase A's
    std::span<const float> current;  // phase B's (two-phase)
    std::span<const float> next;     // Hi-Z final's (two-phase)
    std::span<const float> depth;    // final depth, width x height
    u32 width = 0, height = 0;
};

struct MeshletCheckResult {
    bool        pass = true;
    std::string failures; // "name: detail; " per failed check
    u32 candidates = 0, ambiguousA = 0, ambiguousB = 0, occludedB = 0;
    bool transparentList = false;   // F16 ticket 08: the frame had the transparent list
    u32 transparentCandidates = 0;  // its entries (the reference total)
};

[[nodiscard]] MeshletCheckResult checkMeshletFrame(const MeshletCheckInput& in);
[[nodiscard]] std::string formatMeshletCheck(const MeshletCheckResult& r);

/// F16 closure (ticket 11, OIT-2 still varies the submission): the self-check dump of a frame's GPU transparent list (the
/// readback that checkMeshletFrame compares with the CPU reference):
///   "MESHLET transparent list | instances N | materials fnv1a XXXXXXXX | s0:m0,s1:m1,..."
/// with the instances of the list's entries [0, range count) in list order, consecutive entries of one slot once (N of them):
/// the FNV-1a hash (32 bits over the little-endian u32 material indices in list order: order-dependent, and independent of the slot
/// its creation order gave each instance) and the first `limit` "slot:material" pairs ("..." after them).  "" when the frame ran no
/// transparent list or overflowed (no list was written).
[[nodiscard]] std::string formatTransparentListDump(const MeshletCheckInput& in, u32 limit = 64);

/// A pyramid of the given level-0 size from a tight level-after-level dump.
[[nodiscard]] HiZPyramid pyramidFromReadback(std::span<const float> data, u32 width0, u32 height0, u32 levels);

} // namespace phosphor
