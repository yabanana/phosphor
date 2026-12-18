#pragma once

// ---------------------------------------------------------------------------
// F16 (ticket 02): argument-table slots of the Transparency passes, frozen before 09b and 14a-17.
// Shared C++/MSL.  The slots of the meshlet draws that already exist keep their MR_* names
// (renderer/meshlet_layout.h); this header adds the TF_* names.  Every slot not listed is unbound
// and never read.  Later tickets bind and read these slots, they never re-declare them.
//
// "Transparency arguments" (meshlet draws: Object, Mesh, Fragment; the resolve fragment) and
// "Transparency indexed arguments" (13b's ICB execution: Vertex, Fragment) agree on every slot a
// transparent-surface fragment reads: buffers 0, 3, 4, 5, 15, 17-27 (textures 1-9 through the
// TF_TEXTURES handle table since battery fix F3).  Buffer 16
// (TF_COUNTERS) is read by the resolve fragment only and is unbound in the indexed table;
// buffers 13 and 14 belong to the particle draw.
//
//   buffer 0..5    MR_FRAME, MR_VERTICES, MR_INSTANCES, MR_MATERIALS, MR_LIGHTS, MR_TEXTURES
//   buffer 6..12   MR_MESHLETS, MR_MESHLET_VERTICES, MR_MESHLET_TRIANGLES, MR_BOUNDS, MR_PARAMS,
//                  MR_RANGE, MR_LIST (meshlet table; the particle draw rebinds 6-10).  Indexed table:
//                  6 = u32 visible[], 7 = previous GPUInstance[], 8 = TF_INDEXED_ADMITTED, 9-12 unbound
//   buffer 13, 14  TF_PARTICLE_DRAW_RANGE, TF_PARTICLE_DRAWN (particle draw only)
//   buffer 15      TF_TEXTURES (surface draws: the handle table of textures 0..9, see below)
//   buffer 16      TF_COUNTERS (resolve fragment only)
//   buffer 17..27  TF_PARAMS, TF_TLAS, TF_IFT, TF_SHADOW, TF_PROBE_GRID, TF_PROBE_STATES,
//                  TF_FOG_PARAMS, TF_FOG_INTEGRATED, TF_FOG_CELLS, TF_RASTER_0, TF_RASTER_1
//   texture 0..9   MR_TEX_HIZ (meshlet table only), TF_TEX_IRRADIANCE, TF_TEX_MOMENTS,
//                  TF_TEX_CASCADE0..3, TF_TEX_PYRAMID, TF_TEX_OPAQUE_DEPTH, TF_TEX_RESERVED
//
// F16 battery fix F3 (2026-12-02): a render pipeline with supportIndirectCommandBuffers is refused ("Fragment shader cannot be
// used with indirect command buffers") when its fragment reads an argument-table texture; the same texture read through a
// resource handle in a buffer compiles (device probe, .scratch/f16/battery/icb-texture-probe.swift).  The transparent-surface
// fragments therefore read textures 1..8 from TF_TEXTURES: one MTLResourceID per texture slot above (TF_TEXTURE_BIND_COUNT
// entries, indexed by the TF_TEX_* names), written into a frame-upload slice right before each surface draw.  The particle
// draw (a mesh pipeline, never in an ICB) still reads TF_TEX_OPAQUE_DEPTH from the argument table.
// ---------------------------------------------------------------------------

#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"

namespace phosphor {

// --- Transparency arguments / Transparency indexed arguments: buffers -------------
/// Indexed table only (bound by ticket 12, unbound before): u32 tAdmitted[] by scene-store slot, 0 = skipped by the 4 M cap.
PHOSPHOR_GPU_CONSTANT u32 TF_INDEXED_ADMITTED    = 8;
/// Particle draw only: GPUParticleDrawRange.
PHOSPHOR_GPU_CONSTANT u32 TF_PARTICLE_DRAW_RANGE = 13;
/// Particle draw only: device atomic_uint[4] (word 0 = particles emitted by the mesh stage, words 1-3 reserved).
PHOSPHOR_GPU_CONSTANT u32 TF_PARTICLE_DRAWN      = 14;
/// Blending-array counters (device atomic_uint[4]: covered, overflow, 2 reserved); resolve fragment only, unbound in the indexed table.
/// Surface draws only (F16 battery fix F3): MTLResourceID[TF_TEXTURE_BIND_COUNT], the handle table of textures 0..9.
PHOSPHOR_GPU_CONSTANT u32 TF_TEXTURES            = 15;
PHOSPHOR_GPU_CONSTANT u32 TF_COUNTERS            = 16;
PHOSPHOR_GPU_CONSTANT u32 TF_PARAMS              = 17; // GPUTransparencyParams
PHOSPHOR_GPU_CONSTANT u32 TF_TLAS                = 18;
PHOSPHOR_GPU_CONSTANT u32 TF_IFT                 = 19; // intersection function table of the render pipeline (setResource)
PHOSPHOR_GPU_CONSTANT u32 TF_SHADOW              = 20; // GPUShadowParams
PHOSPHOR_GPU_CONSTANT u32 TF_PROBE_GRID          = 21; // GPUProbeGridParams
PHOSPHOR_GPU_CONSTANT u32 TF_PROBE_STATES        = 22; // GPUProbeState[]
PHOSPHOR_GPU_CONSTANT u32 TF_FOG_PARAMS          = 23; // GPUFogParams
PHOSPHOR_GPU_CONSTANT u32 TF_FOG_INTEGRATED      = 24; // integrated fog buffer
PHOSPHOR_GPU_CONSTANT u32 TF_FOG_CELLS           = 25; // filtered injection buffer
PHOSPHOR_GPU_CONSTANT u32 TF_RASTER_0            = 26; // reserved for the raster transport
PHOSPHOR_GPU_CONSTANT u32 TF_RASTER_1            = 27;
PHOSPHOR_GPU_CONSTANT u32 TF_BUFFER_BIND_COUNT   = 28;

// --- textures (MR_TEX_HIZ = 0 is the meshlet table's Hi-Z history, object stage) -----
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_IRRADIANCE      = 1; // DDGI irradiance
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_MOMENTS         = 2; // DDGI moments
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_CASCADE0        = 3; // CSM cascades 0-3
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_CASCADE1        = 4;
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_CASCADE2        = 5;
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_CASCADE3        = 6;
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_PYRAMID         = 7; // opaque colour pyramid
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_OPAQUE_DEPTH    = 8; // opaque depth copy (R32F)
PHOSPHOR_GPU_CONSTANT u32 TF_TEX_RESERVED        = 9;
PHOSPHOR_GPU_CONSTANT u32 TF_TEXTURE_BIND_COUNT  = 10;

// --- Transparency composite arguments (compute table of the composite kernel, StageDispatch) ---
// Buffers 16 (TF_COUNTERS), 17 (TF_PARAMS) and 23-25 (TF_FOG_*) are the slots above; every other slot is unbound.
// Buffers are created with TF_BUFFER_BIND_COUNT.
PHOSPHOR_GPU_CONSTANT u32 TF_COUNTERS_READBACK            = 15; // the frame slot's 16-byte shared readback, thread (0, 0) fills it
PHOSPHOR_GPU_CONSTANT u32 TF_COMPOSITE_HDR                = 0;  // texture: the HDR, read_write
PHOSPHOR_GPU_CONSTANT u32 TF_COMPOSITE_ACC                = 1;  // texture: the transparent accumulation, read
PHOSPHOR_GPU_CONSTANT u32 TF_COMPOSITE_DEPTH              = 2;  // texture: scene depth, read
PHOSPHOR_GPU_CONSTANT u32 TF_COMPOSITE_REACTIVE_IN        = 3;  // texture: incoming reactive mask, read
PHOSPHOR_GPU_CONSTANT u32 TF_COMPOSITE_REACTIVE_OUT       = 4;  // texture: reactive mask with transparents, write
PHOSPHOR_GPU_CONSTANT u32 TF_COMPOSITE_TEXTURE_BIND_COUNT = 5;

} // namespace phosphor
