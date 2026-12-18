#include "renderer/transparency_bindings.h"

using namespace phosphor;

// F16 (ticket 02): the MSL side of the argument-table doctest (tests/test_f16_layouts.cpp).  shaders/transparency.metal does not
// exist before 09a, which includes the header; this file holds only the include and the asserts.

// Transparency arguments / Transparency indexed arguments: buffers.
static_assert(MR_FRAME == 0 && MR_VERTICES == 1 && MR_INSTANCES == 2 && MR_MATERIALS == 3 && MR_LIGHTS == 4 && MR_TEXTURES == 5 &&
                  MR_MESHLETS == 6 && MR_MESHLET_VERTICES == 7 && MR_MESHLET_TRIANGLES == 8 && MR_BOUNDS == 9 && MR_PARAMS == 10 &&
                  MR_RANGE == 11 && MR_LIST == 12,
              "transparency buffers 0-12");
static_assert(TF_INDEXED_ADMITTED == 8 && TF_PARTICLE_DRAW_RANGE == 13 && TF_PARTICLE_DRAWN == 14 && TF_TEXTURES == 15 && TF_COUNTERS == 16 &&
                  TF_PARAMS == 17 && TF_TLAS == 18 && TF_IFT == 19 && TF_SHADOW == 20 && TF_PROBE_GRID == 21 &&
                  TF_PROBE_STATES == 22 && TF_FOG_PARAMS == 23 && TF_FOG_INTEGRATED == 24 && TF_FOG_CELLS == 25 &&
                  TF_RASTER_0 == 26 && TF_RASTER_1 == 27 && TF_BUFFER_BIND_COUNT == 28,
              "transparency buffers 13-27");

// Textures.
static_assert(MR_TEX_HIZ == 0 && TF_TEX_IRRADIANCE == 1 && TF_TEX_MOMENTS == 2 && TF_TEX_CASCADE0 == 3 && TF_TEX_CASCADE1 == 4 &&
                  TF_TEX_CASCADE2 == 5 && TF_TEX_CASCADE3 == 6 && TF_TEX_PYRAMID == 7 && TF_TEX_OPAQUE_DEPTH == 8 &&
                  TF_TEX_RESERVED == 9 && TF_TEXTURE_BIND_COUNT == 10,
              "transparency textures");

// Transparency composite arguments.
static_assert(TF_COUNTERS_READBACK == 15 && TF_COUNTERS == 16 && TF_PARAMS == 17 && TF_FOG_PARAMS == 23 && TF_FOG_INTEGRATED == 24 &&
                  TF_FOG_CELLS == 25,
              "composite buffers");
static_assert(TF_COMPOSITE_HDR == 0 && TF_COMPOSITE_ACC == 1 && TF_COMPOSITE_DEPTH == 2 && TF_COMPOSITE_REACTIVE_IN == 3 &&
                  TF_COMPOSITE_REACTIVE_OUT == 4 && TF_COMPOSITE_TEXTURE_BIND_COUNT == 5,
              "composite textures");
