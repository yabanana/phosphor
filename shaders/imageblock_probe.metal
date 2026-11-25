// imageblock_probe.metal -- the GPU probe of --debug-imageblock N (F16 ticket 07).
//
// One standalone 32x16 render pass with an explicit imageblock of OitBlendingArray (48 B) and one RGBA16Float colour attachment
// (8 B): 48 + 8 = 56 B per sample, 28 672 B per tile.  The tile kernel writes a pattern that depends on the position inside the tile
// only; the full-screen fragment reads it back from the imageblock and folds it into the colour attachment.  Every value is a small
// integer, exact in half and float, so the CPU recomputes the image bit for bit.
//
// Pattern for the pixel (lx, ly) = (x % 32, y % 16), rows i = 0..3 (unrolled, there is no loop at all):
//   c_i = half4(lx + i, ly + i, lx + ly + i, i)       z_i = float(lx + 32 * ly + i)
// Fold: r = sum c_i.r = 4 lx + 6, g = 4 ly + 6, b = 4 (lx + ly) + 6, a = sum c_i.a + number of rows whose z is intact = 6 + 4 = 10.
// A pixel whose imageblock did not survive (kernel not run, wrong layout, truncated sample) differs in at least one channel.
//
// Bindings: none (no argument table slot is read by any of the three functions).

#include <metal_stdlib>
#include "renderer/oit_layout.h"

using namespace metal;
using namespace phosphor;

static_assert(sizeof(OitBlendingArray) == 48, "the probe declares OIT_EXPLICIT_BYTES = 48 explicit bytes per sample");

struct ProbeVertexOut {
    float4 position [[position]];
};

vertex ProbeVertexOut imageblock_probe_vs(uint vid [[vertex_id]]) {
    const float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    ProbeVertexOut o;
    o.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
    return o;
}

kernel void imageblock_probe_fill(imageblock<OitBlendingArray, imageblock_layout_explicit> ib,
                                  ushort2 tid [[thread_position_in_threadgroup]]) {
    threadgroup_imageblock OitBlendingArray* mine = ib.data(tid);
    const float lx = float(tid.x);
    const float ly = float(tid.y);
    const float zb = float(uint(tid.x) + uint(OIT_TILE_WIDTH) * uint(tid.y));
    mine->c0 = half4(half(lx),        half(ly),        half(lx + ly),        half(0.0f));
    mine->c1 = half4(half(lx + 1.0f), half(ly + 1.0f), half(lx + ly + 1.0f), half(1.0f));
    mine->c2 = half4(half(lx + 2.0f), half(ly + 2.0f), half(lx + ly + 2.0f), half(2.0f));
    mine->c3 = half4(half(lx + 3.0f), half(ly + 3.0f), half(lx + ly + 3.0f), half(3.0f));
    mine->z0 = zb;
    mine->z1 = zb + 1.0f;
    mine->z2 = zb + 2.0f;
    mine->z3 = zb + 3.0f;
}

fragment float4 imageblock_probe_fold(OitBlendingArray in [[imageblock_data]], float4 position [[position]]) {
    const uint lx = uint(position.x) % uint(OIT_TILE_WIDTH);
    const uint ly = uint(position.y) % uint(OIT_TILE_HEIGHT);
    const float zb = float(lx + uint(OIT_TILE_WIDTH) * ly);
    const float intact = float(in.z0 == zb) + float(in.z1 == zb + 1.0f) + float(in.z2 == zb + 2.0f) + float(in.z3 == zb + 3.0f);
    float4 o;
    o.x = float(in.c0.x) + float(in.c1.x) + float(in.c2.x) + float(in.c3.x);
    o.y = float(in.c0.y) + float(in.c1.y) + float(in.c2.y) + float(in.c3.y);
    o.z = float(in.c0.z) + float(in.c1.z) + float(in.c2.z) + float(in.c3.z);
    o.w = float(in.c0.w) + float(in.c1.w) + float(in.c2.w) + float(in.c3.w) + intact;
    return o;
}
