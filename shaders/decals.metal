// decals.metal -- F16.4 ticket 37: the two kernels of the "Decal tile mask" pass.
//
// One compute encoder, two dispatches chained by a Dispatch -> Dispatch barrier (renderer/decal_layout.h is the contract: slots,
// group sizes, counter words, the frame-block flag):
//   decal_rects      dispatchThreadgroups((1, 1, 1), (DECAL_RECTS_GROUP, 1, 1)): thread i turns row i of the frame's decal rows into
//                    the conservative tile rectangle of its box under the frame's view-projection (empty for i >= count)
//   decal_tile_mask  dispatchThreadgroups((ceil(tilesX / 8), ceil(tilesY / 8), 1), (8, 8, 1)): one thread per tile of the render
//                    area tests the (at most DECAL_MAX) rectangles with integer comparisons, writes the two mask words (low word =
//                    rows 0-31) and adds the number of non-zero masks of its SIMD-group to the counter word
//   decal_rows_resolve (ticket 41, its own pass "Decal rows"): dispatchThreadgroups((1, 1, 1), (DECAL_ROWS_GROUP, 1, 1)): thread i < count
//                    copies row i of the uploaded table to the resolved buffer, composing an attached row with its instance's world matrix
// Every floating-point operation of the pass is a call of renderer/decal_math.h, the header the CPU twin of `--debug-decals` runs
// (renderer/decal_mask.cpp): this file names no floating-point type, divides nothing and calls no math library function (a unit test
// reads this file and enforces it).  Every loop has a hard bound and no thread waits on another.

#include <metal_stdlib>

#include "renderer/decal_layout.h"
#include "renderer/decal_math.h"
#include "renderer/gpu_types.h"

using namespace metal;
using namespace phosphor;

static_assert(sizeof(GPUDecal) == 128, "GPUDecal layout");
static_assert(sizeof(GPUDecalFrame) == 80, "GPUDecalFrame layout");
static_assert(sizeof(DecalTileRect) == 16, "DecalTileRect layout");
// The attribute slots below are literals (an attribute needs a constant expression); keep them equal to the layout header.
static_assert(DK_FRAME == 0 && DK_FRAME_CONSTANTS == 1 && DK_RECTS == 2 && DK_MASKS == 3 && DK_COUNTERS == 4, "decal kernel slots");
static_assert(DECAL_RECTS_GROUP == 64 && DECAL_MASK_GROUP_X == 8 && DECAL_MASK_GROUP_Y == 8, "decal kernel groups");

kernel void decal_rects(constant GPUDecalFrame& frame [[buffer(0)]], constant FrameConstants& constants [[buffer(1)]],
                        device DecalTileRect* rects [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= DECAL_MAX) return;
    const uint count = frame.count < DECAL_MAX ? frame.count : DECAL_MAX;
    DecalTileRect rect = decalTileRectEmpty();
    if (i < count) {
        DecalMat4 viewProj;
        for (uint k = 0u; k < 16u; ++k) viewProj.m[k] = constants.viewProjection[k];
        rect = decalTileRect(decalBoxToWorld(frame.decals[i]), viewProj, frame.width, frame.height);
    }
    rects[i] = rect;
}

kernel void decal_tile_mask(constant GPUDecalFrame& frame [[buffer(0)]], const device DecalTileRect* rects [[buffer(2)]],
                            device uint* masks [[buffer(3)]], device atomic_uint* counters [[buffer(4)]],
                            uint2 tile [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // No early return: every lane reaches simd_sum.
    const uint count = frame.count < DECAL_MAX ? frame.count : DECAL_MAX;
    uint nonZero = 0u;
    if (tile.x < frame.tilesX && tile.y < frame.tilesY) {
        const uint index = tile.y * frame.tilesX + tile.x;
        DecalMaskPair m = decalTileMaskOf(rects, count, tile.x, tile.y);
        if ((frame.flags & DECAL_FRAME_FLAG_CORRUPT_MASK) != 0u) m = decalCorruptMask(index, m);
        masks[DECAL_MASK_WORDS * index] = m.lo;
        masks[DECAL_MASK_WORDS * index + 1u] = m.hi;
        nonZero = (m.lo | m.hi) != 0u ? 1u : 0u;
    }
    const uint n = simd_sum(nonZero);
    if (lane == 0u && n != 0u) atomic_fetch_add_explicit(&counters[DECAL_COUNTER_TILES], n, memory_order_relaxed);
}

static_assert(DR_FRAME == 0 && DR_UPLOAD == 1 && DR_INSTANCES == 2 && DR_RESOLVED == 3 && DR_COUNTERS == 4, "decal rows kernel slots");
static_assert(DECAL_ROWS_GROUP == 64 && sizeof(GPUInstance) == 80, "decal rows kernel group and instance layout");

// F16 ticket 41: the "Decal rows" pass.
kernel void decal_rows_resolve(constant GPUDecalFrame& frame [[buffer(0)]], const device GPUDecal* upload [[buffer(1)]],
                               const device GPUInstance* instances [[buffer(2)]], device GPUDecal* resolved [[buffer(3)]],
                               device atomic_uint* counters [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint count = frame.count < DECAL_MAX ? frame.count : DECAL_MAX;
    if (i >= count) return;
    const GPUDecal row = upload[i];
    if ((row.flags & DECAL_FLAG_ATTACHED) == 0u) {
        resolved[i] = row;
        return;
    }
    const DecalResolvedRow r = decalResolveRow(row, instances[row.instanceSlot]);
    resolved[i] = r.row;
    if (r.rejected != 0u) atomic_fetch_add_explicit(&counters[DECAL_COUNTER_ROWS_REJECTED], 1u, memory_order_relaxed);
}
