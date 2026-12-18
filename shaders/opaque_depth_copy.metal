// F16 ticket 23b: the opaque depth copy.  One thread per texel of the depth allocation copies the final scene depth (reverse-Z,
// Depth32Float) bit for bit into an R32Float texture that the transparency, liquid and particle passes read (directive A8: this
// kernel and its texture have one owner).
//
// Slots (the host is src/platform/metal/opaque_depth_copy.cpp, 16x16 threadgroups, no loop):
//   buffer(0)   constant uint2   the extent of the allocation {width, height}, a per-frame upload of the host
//   texture(0)  depth2d<float, access::read>      the depth, read with integer coordinates (as shaders/hiz.metal)
//   texture(1)  texture2d<float, access::write>   the copy, R32Float: one write stores the float unchanged
// The grid is rounded up to whole threadgroups; the guard keeps the surplus threads off the texture.

#include <metal_stdlib>

using namespace metal;

kernel void opaque_depth_copy(constant uint2& size [[buffer(0)]], depth2d<float, access::read> depth [[texture(0)]],
                              texture2d<float, access::write> copy [[texture(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (any(gid >= size)) return;
    copy.write(float4(depth.read(gid)), gid);
}
