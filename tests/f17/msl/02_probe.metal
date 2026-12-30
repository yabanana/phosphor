#include <metal_stdlib>
using namespace metal;

kernel void f17_02_probe(texture2d<float, access::write> target, uint2 id [[thread_position_in_grid]]) {
    target.write(float4(0.0f), id);
}
