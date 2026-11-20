// F16-D3: a trivial kernel; the spike only ENCODES a dispatch (never commits it).
#include <metal_stdlib>
using namespace metal;

kernel void d3_nop(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = tid;
}
