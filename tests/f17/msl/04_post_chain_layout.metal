#include <metal_stdlib>
#include "renderer/post/post_chain_layout.h"
using namespace metal;
using namespace phosphor;

kernel void test_post_chain_layout(constant GPUPostChainParams &chain [[buffer(0)]], constant GPULensParams &lens [[buffer(1)]],
                                   constant GPUBloomParams &bloom [[buffer(2)]], constant GPUMotionBlurParams &blur [[buffer(3)]],
                                   constant GPUDisplayOpsParams &ops [[buffer(4)]], device float *out [[buffer(5)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid == 0)
        out[0] = chain.jitterX + float(chain.flags) + lens.cocScalePx + bloom.strength + float(blur.tileSize) + ops.aspect;
}
