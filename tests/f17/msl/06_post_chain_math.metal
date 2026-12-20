#include <metal_stdlib>
#include "renderer/post/post_chain_layout.h"
#include "renderer/post/post_chain_math.h"
using namespace metal;
using namespace phosphor;

kernel void test_post_chain_math(constant GPUPostChainParams &chain [[buffer(0)]], device float *out [[buffer(1)]],
                                 uint tid [[thread_position_in_grid]]) {
    const post_f3 v = postChainPreExposed(float3(1.0f), chain.exposure, chain.flags | POST_CHAIN_FLAG_PRE_EXPOSED);
    if (tid == 0)
        out[0] = v.x + v.y + v.z + POST_HALF_MAX + POST_IDENTITY_OFFSET + float(POST_CHAIN_FLAG_IDENTITY_OFFSET);
}
