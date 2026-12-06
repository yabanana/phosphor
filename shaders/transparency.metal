// F16 ticket 09a: the Transparency pass core.  The pass "Transparency" is a standalone raster pass (tile 32 x 16) with an explicit
// imageblock of four blending rows (OitBlendingArray, 48 B) plus the RGBA16Float accumulation attachment: sample 56 of 64 B.  Encoding
// order: clear rows (tile kernel), [09b: the transparent draws], resolve (full-screen triangle, the fragment folds the four rows front to
// back into the accumulation as (sum of premultiplied colour, product of transmittance)).  The compute pass "Transparency composite"
// then writes the next HDR version, and ONLY at pixels a row was written to (the accumulation is not the identity (0, 0, 0, 1)), so a
// frame with the pass and no transparent draw keeps every bit of the incoming HDR.  The arithmetic is shared with the C++ doctests
// (renderer/oit_composite_math.h).  No loop anywhere.  Bindings: the resolve reads GPUTransparencyParams at buffer(17) (TF_PARAMS); the
// composite table has the HDR at texture(0) and the accumulation at texture(1) (TF_COMPOSITE_HDR, TF_COMPOSITE_ACC); since ticket 20a also
// buffer(17) and texture(3) / texture(4) (below).  The pipelines carry function constant 28 = TRANSPARENCY_FRAGMENT, which no
// function here reads.
// F16 ticket 10: the resolve also counts the covered and the overflow-marked pixels of the frame into the frame slot's
// counters at buffer(16) (TF_COUNTERS: one SIMD-group sum and at most two relaxed atomics per SIMD-group, helper lanes
// excluded) and draws the overflow mask with --oit-debug overflow (renderer/oit_composite_math.h).
// F16 ticket 20a: the composite table also binds GPUTransparencyParams at buffer(17) and the reactive mask in / out at texture(3) /
// texture(4).  With TRANSPARENCY_PARAM_REACTIVE the composite writes "Reactive mask with transparents" at every pixel of the dispatch;
// without it the kernel touches neither texture.
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/oit_layout.h"
#include "renderer/transparency_bindings.h"
#include "renderer/oit_composite_math.h"
#include "fog_lookup.h"

using namespace metal;
using namespace phosphor;

static_assert(sizeof(OitBlendingArray) == 48, "OitBlendingArray layout (OIT_EXPLICIT_BYTES)");
static_assert(sizeof(GPUTransparencyParams) == 144, "GPUTransparencyParams layout (PHOSPHOR_STATIC_ASSERT is empty in MSL)");
static_assert(TF_PARAMS == 17 && TF_COMPOSITE_HDR == 0 && TF_COMPOSITE_ACC == 1 && OIT_DEBUG_ROWS == 1u &&
                  OIT_DEBUG_OVERFLOW == 2u && TF_COUNTERS == 16 && OIT_COUNTER_COVERED == 0u && OIT_COUNTER_OVERFLOW == 1u &&
                  TF_COMPOSITE_REACTIVE_IN == 3 && TF_COMPOSITE_REACTIVE_OUT == 4 && TF_COMPOSITE_DEPTH == 2 && TF_FOG_PARAMS == 23 &&
                  TF_FOG_INTEGRATED == 24 && TF_FOG_CELLS == 25,
              "slots, debug modes and counter words (attribute slots are literals)");

struct TransparencyFullscreenOut {
    float4 position [[position]];
};

kernel void transparency_clear_rows(imageblock<OitBlendingArray, imageblock_layout_explicit> ib,
                                    ushort2 tid [[thread_position_in_threadgroup]]) {
    threadgroup_imageblock OitBlendingArray* row = ib.data(tid);
    row->c0 = half4(0.0h, 0.0h, 0.0h, 1.0h);
    row->c1 = half4(0.0h, 0.0h, 0.0h, 1.0h);
    row->c2 = half4(0.0h, 0.0h, 0.0h, 1.0h);
    row->c3 = half4(0.0h, 0.0h, 0.0h, 1.0h);
    row->z0 = 0.0f;
    row->z1 = 0.0f;
    row->z2 = 0.0f;
    row->z3 = 0.0f;
}

// z = 1, the reverse-Z near plane: the triangle passes Metal's default depth state (Always) and 09b's GreaterEqual alike.
vertex TransparencyFullscreenOut transparency_fullscreen_vs(uint vid [[vertex_id]]) {
    const float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    TransparencyFullscreenOut o;
    o.position = float4(p * 2.0f - 1.0f, 1.0f, 1.0f);
    return o;
}

fragment half4 transparency_resolve_fs(OitBlendingArray ib [[imageblock_data]],
                                       constant GPUTransparencyParams& p [[buffer(17)]],
                                       device atomic_uint* counters [[buffer(16)]]) {
    // F16 ticket 10: the frame's counters, in every debug mode.  A helper lane counts nothing and never writes; the first
    // live lane of the SIMD-group adds the group's two sums.
    const bool live       = !simd_is_helper_thread();
    const uint covered    = live ? oitPixelCovered(ib.z0) : 0u;
    const uint marked     = live ? oitPixelMarked(ib.z3) : 0u;
    const uint coveredSum = simd_sum(covered);
    const uint markedSum  = simd_sum(marked);
    const uint liveBefore = simd_prefix_exclusive_sum(live ? 1u : 0u);
    if (live && liveBefore == 0u) {
        if (coveredSum != 0u) atomic_fetch_add_explicit(&counters[OIT_COUNTER_COVERED], coveredSum, memory_order_relaxed);
        if (markedSum != 0u) atomic_fetch_add_explicit(&counters[OIT_COUNTER_OVERFLOW], markedSum, memory_order_relaxed);
    }
    if (p.debugMode == OIT_DEBUG_ROWS) {
        const float n = oitDebugRows(ib.z0, ib.z1, ib.z2, ib.z3);
        return half4(half(n), half(n), half(n), 0.0h);
    }
    if (p.debugMode == OIT_DEBUG_OVERFLOW) {
        const float m = oitDebugOverflow(ib.z3);
        return half4(half(m), 0.0h, half(m), 0.0h);
    }
    OitAccum a = oitResolveBegin();
    a = oitResolveStep(a, float(ib.c0.r), float(ib.c0.g), float(ib.c0.b), float(ib.c0.a));
    a = oitResolveStep(a, float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a));
    a = oitResolveStep(a, float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a));
    a = oitResolveStep(a, float(ib.c3.r), float(ib.c3.g), float(ib.c3.b), float(ib.c3.a));
    return half4(half(oitResolveHalfRange(a.r)), half(oitResolveHalfRange(a.g)), half(oitResolveHalfRange(a.b)), half(a.t));
}

kernel void transparency_composite(texture2d<float, access::read_write> hdr [[texture(0)]],
                                   texture2d<half, access::read> acc [[texture(1)]],
                                   texture2d<float, access::read> reactiveIn [[texture(3)]],
                                   texture2d<float, access::write> reactiveOut [[texture(4)]],
                                   constant GPUTransparencyParams& params [[buffer(17)]],
                                   texture2d<float, access::read> depth [[texture(2)]], constant GPUFogParams& fog [[buffer(23)]],
                                   const device GPUFogIntegrated* fogIntegrated [[buffer(24)]],
                                   const device GPUFogCell* fogCells [[buffer(25)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= hdr.get_width() || gid.y >= hdr.get_height() || gid.x >= acc.get_width() || gid.y >= acc.get_height())
        return;
    // F16 ticket 17 (FOG-1's negative control, --debug-transparency-corrupt fog-opaque-depth: decision 12's wrong order): the rows carry
    // no fog (TRANSPARENCY_PARAM_FOG clear) and the transparent colour is fogged here at the OPAQUE depth (fogOpaqueRow,
    // shaders/fog_lookup.h).  Without the switch the depth and fog slots are bound (R10) and not read.
    // F16 closure (ticket 20b): in a reset frame of the lag switch the target holds an accumulation of another history (a presence gap, another scene
    // epoch, another render region): the composite reads the identity instead (0, 0, 0, 1: no row), and the frame's copy overwrites the target.
    const half4 accumulated = (params.flags & TRANSPARENCY_PARAM_LAG_RESET) != 0u ? half4(0.0h, 0.0h, 0.0h, 1.0h) : acc.read(gid);
    const half4 c = params.corrupt == TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH
                        ? fogOpaqueRow(accumulated, gid, depth, fog, fogIntegrated, fogCells)
                        : accumulated;
    const float r = float(c.r);
    const float g = float(c.g);
    const float b = float(c.b);
    const float t = float(c.a);
    // F16 ticket 20a: the reactive mask with transparents, at every pixel while the flag is set (uncovered: t == 1 copies `existing`).
    if ((params.flags & TRANSPARENCY_PARAM_REACTIVE) != 0u && gid.x < reactiveOut.get_width() && gid.y < reactiveOut.get_height()) {
        const bool coverage = (params.flags & TRANSPARENCY_PARAM_REACTIVE_COVERAGE) != 0u;
        reactiveOut.write(float4(oitReactiveValue(reactiveIn.read(gid).r, t, params.reactiveLimit, coverage), 0.0f, 0.0f, 0.0f), gid);
    }
    if (oitCompositeIdentity(r, g, b, t)) return; // uncovered: no write, every bit of the incoming HDR kept
    const float4 v = hdr.read(gid);
    hdr.write(float4(oitCompositeChannel(v.r, t, r), oitCompositeChannel(v.g, t, g), oitCompositeChannel(v.b, t, b),
                     v.a), gid);
}
