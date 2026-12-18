// F16 ticket 13a: the vertex stages of the three opaque indexed-overflow pipelines with the transparent-instance skip.  This module
// holds exactly two entry points, forward_surface_tskip_vs and forward_surface_tskip_vs_vc: copies of forward_surface_vs and its
// vertex-colour twin with one parameter (materials) and one statement added.  They replace forward_surface_vs only in the "skip twins"
// of the three overflow pipelines (renderer/overflow_skip.h); forward.metal and forward_surface.inc are unchanged.  The pipelines carry
// function constant 28 = TRANSPARENT_LIST_BITS, so with constant 28 undefined the statement is dead.  The stage interface structs keep
// the names of forward.metal's: the interface is matched by member (the precedent is meshlet.metal's mesh stage with forward_fs).
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/transparent_candidates.h"
#include "pipeline/forward_variants.generated.metal.h" // kTransparency (function constant 28)
using namespace metal;
using namespace phosphor;
#include "surface_geometry.h"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function" // temporalMotion and the device temporalMatrix are unused here
#include "temporal_motion.h"
#pragma clang diagnostic pop

static float4x4 loadMatrix(const device float* m) {
    return float4x4(float4(m[0],  m[1],  m[2],  m[3]),
                    float4(m[4],  m[5],  m[6],  m[7]),
                    float4(m[8],  m[9],  m[10], m[11]),
                    float4(m[12], m[13], m[14], m[15]));
}

static float4x4 loadMatrix(constant float* m) {
    return float4x4(float4(m[0],  m[1],  m[2],  m[3]),
                    float4(m[4],  m[5],  m[6],  m[7]),
                    float4(m[8],  m[9],  m[10], m[11]),
                    float4(m[12], m[13], m[14], m[15]));
}

#define SFV_VC 0
#define SFV_OUT SurfaceVertexOut
#define SFV_NAME(x) x
#include "forward_overflow_skip.inc"
#undef SFV_VC
#undef SFV_OUT
#undef SFV_NAME
#define SFV_VC 1
#define SFV_OUT SurfaceVertexOutVC
#define SFV_NAME(x) x##_vc
#include "forward_overflow_skip.inc"
#undef SFV_VC
#undef SFV_OUT
#undef SFV_NAME
