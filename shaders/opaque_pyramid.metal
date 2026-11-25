// F16 ticket 23: the opaque colour pyramid.  Two kernels build an RGBA16Float mip chain from the lit and fogged opaque image of the
// frame (src/platform/metal/opaque_pyramid.cpp, 16x16 threadgroups, every loop bounded by 4 taps):
//   opaque_pyramid_level0   the incoming HDR at integer coordinates (never normalised against the backing size) -> level 0:
//                           min(max(rgb, 0), 65504), non-finite -> 0, alpha 1.  The non-finite test is an integer test on the bit
//                           pattern (the library is built in fast math, where isfinite / isnan may be folded away).
//   opaque_pyramid_reduce   level l - 1 -> l with the {1, 3, 3, 1} / 8 filter, rows summed first, float32 arithmetic, one write per
//                           texel (the hardware rounds to half).  With corrupt == OPAQUE_PYRAMID_CORRUPT_BOX the weights are the
//                           2x2 box (a run-time branch on the parameter word, the negative control of PYR-1; one descriptor).
// Slots (both kernels): buffer(0) constant GPUOpaquePyramidParams (one 256-byte entry per level, a per-frame upload),
// texture(0) read, texture(1) write.  level0: texture(0) = the HDR source, texture(1) = the pyramid.  reduce: BOTH slots hold the
// pyramid (read level dstLevel - 1, write level dstLevel; the Dispatch -> Dispatch barrier between the dispatches is encoded by the
// host, the precedent of shaders/hiz.metal).  The grid is rounded up to whole threadgroups; the guard keeps surplus threads off the
// texture.  The maths is src/renderer/opaque_pyramid_math.h (shared with the doctests and the CPU twin).

#include <metal_stdlib>

#include "renderer/gpu_types.h"
#include "renderer/opaque_pyramid_math.h"

using namespace metal;
using namespace phosphor;

static_assert(sizeof(GPUOpaquePyramidParams) == 32, "GPUOpaquePyramidParams layout");

kernel void opaque_pyramid_level0(constant GPUOpaquePyramidParams& p [[buffer(0)]], texture2d<float, access::read> hdr [[texture(0)]],
                                  texture2d<float, access::write> pyramid [[texture(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.dstSize[0] || gid.y >= p.dstSize[1]) return;
    const float4 c = hdr.read(gid);
    const float r = opaquePyramidLevel0(c.x, as_type<uint>(c.x));
    const float g = opaquePyramidLevel0(c.y, as_type<uint>(c.y));
    const float b = opaquePyramidLevel0(c.z, as_type<uint>(c.z));
    pyramid.write(float4(r, g, b, 1.0f), gid, 0);
}

kernel void opaque_pyramid_reduce(constant GPUOpaquePyramidParams& p [[buffer(0)]], texture2d<float, access::read> src [[texture(0)]],
                                  texture2d<float, access::write> dst [[texture(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.dstSize[0] || gid.y >= p.dstSize[1]) return;
    const uint srcLevel = p.dstLevel - 1u;
    float3 acc = float3(0.0f);
    for (uint c = 0u; c < 4u; ++c) {
        const uint x = opaquePyramidTap(gid.x, c, p.srcSize[0]);
        float3 column = float3(0.0f);
        for (uint r = 0u; r < 4u; ++r) {
            const uint y = opaquePyramidTap(gid.y, r, p.srcSize[1]);
            column += opaquePyramidWeight(r, p.corrupt) * src.read(uint2(x, y), srcLevel).xyz;
        }
        acc += opaquePyramidWeight(c, p.corrupt) * column;
    }
    dst.write(float4(acc, 1.0f), gid, p.dstLevel);
}
