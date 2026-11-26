#pragma once

// ---------------------------------------------------------------------------
// F16.4 (ticket 37) -- contract between the decal tile-mask kernels (shaders/decals.metal) and the host
// (platform/metal/decal_passes, renderer/decal_mask).  Shared by C++ and MSL like gpu_scene_layout.h: argument-table slots,
// threadgroup sizes, counter words and the frame-block flag.  No struct: GPUDecal / GPUDecalFrame live in gpu_types.h.
//
// The pass "Decal tile mask" is one compute encoder with two dispatches, chained by a Dispatch -> Dispatch encoder barrier:
//   decal_rects       dispatchThreadgroups((1, 1, 1), (DECAL_RECTS_GROUP, 1, 1)): thread i < DECAL_MAX turns row i into one tile
//                     rectangle (16 B) of the 1 KiB rectangle scratch; unused rows get the empty rectangle
//   decal_tile_mask   dispatchThreadgroups((ceil(tilesX / 8), ceil(tilesY / 8), 1), (DECAL_MASK_GROUP_X, DECAL_MASK_GROUP_Y, 1)):
//                     one thread per tile writes the two mask words (low word = rows 0-31) and adds the number of non-zero
//                     masks of its SIMD-group to the counter word DECAL_COUNTER_TILES
// Both kernels use one argument table per frame slot (slots below; a kernel reads only the slots it names).  Every dispatch is
// encoded whenever the pass is present, so the encoder is never empty.  The pass reads no graph resource: the rows, the frame block
// and FrameConstants are upload-ring memory written before the commit.
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"

namespace phosphor {

// --- Argument-table slots (= [[buffer(n)]]) --------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 DK_FRAME           = 0; // GPUDecalFrame (upload ring)
PHOSPHOR_GPU_CONSTANT u32 DK_FRAME_CONSTANTS = 1; // FrameConstants of the frame (decal_rects: its viewProjection)
PHOSPHOR_GPU_CONSTANT u32 DK_RECTS           = 2; // DecalTileRect[DECAL_MAX] of the frame slot
PHOSPHOR_GPU_CONSTANT u32 DK_MASKS           = 3; // u32 mask words of the frame slot (DECAL_MASK_WORDS per tile)
PHOSPHOR_GPU_CONSTANT u32 DK_COUNTERS        = 4; // u32 counter words of the frame slot
PHOSPHOR_GPU_CONSTANT u32 DK_BUFFER_BIND_COUNT = 5;

// --- Threadgroup sizes -----------------------------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 DECAL_RECTS_GROUP  = DECAL_MAX;
PHOSPHOR_GPU_CONSTANT u32 DECAL_MASK_GROUP_X = 8;
PHOSPHOR_GPU_CONSTANT u32 DECAL_MASK_GROUP_Y = 8;

// --- Counter words (the slot's counter buffer, zeroed by the CPU before the frame) -------------------------------
PHOSPHOR_GPU_CONSTANT u32 DECAL_COUNTER_TILES = 0; // tiles whose stored mask is non-zero
PHOSPHOR_GPU_CONSTANT u32 DECAL_COUNTER_WORDS = 4;

// --- GPUDecalFrame::flags ----------------------------------------------------------------------------------------
PHOSPHOR_GPU_CONSTANT u32 DECAL_FRAME_FLAG_CORRUPT_MASK = 1; // bit 0: --debug-decals-corrupt mask
PHOSPHOR_GPU_CONSTANT u32 DECAL_FRAME_FLAG_HISTORY_KEY = 2;  // bit 1: PHOSPHOR_DIAGNOSTIC_DECAL_HISTORY_KEY=1 (ticket 42)

PHOSPHOR_STATIC_ASSERT(DECAL_MASK_WORDS == 2, "the mask kernels write a low and a high word per tile");

} // namespace phosphor
