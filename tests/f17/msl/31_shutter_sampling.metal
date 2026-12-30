#include <metal_stdlib>
#include "renderer/post/post_prelude.h"
#include "renderer/post/shutter_sampling.h"
using namespace metal;
using namespace phosphor;

kernel void shutter_sampling_probe(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = shutterSampleOffset(tid, 64u, 0.5f) + shutterStratumWidth(64u, 0.5f);
}
