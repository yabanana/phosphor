#include <metal_stdlib>
#include "renderer/post/post_prelude.h"
#include "renderer/post/post_common_math.h"
#include "renderer/post/post_chain_layout.h"
#include "renderer/post/post_chain_math.h"
using namespace metal;
using namespace phosphor;

// F17 ticket 07a: the pre-exposure pass of the post chain (decision D18 as amended).  The arithmetic lives in postChainPreExposed.
kernel void post_pre_exposure(constant GPUPostChainParams &params [[buffer(0)]],
                              texture2d<float, access::read> source [[texture(0)]],
                              texture2d<float, access::read> exposure [[texture(1)]],
                              texture2d<float, access::write> target [[texture(2)]],
                              texture2d<float, access::write> unitExposure [[texture(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.outputWidth || gid.y >= params.outputHeight) return;
    const float e = exposure.read(uint2(0, 0)).x;
    target.write(float4(postChainPreExposed(source.read(gid).rgb, e, params.flags), 1.0f), gid);
    if (gid.x == 0 && gid.y == 0) unitExposure.write(float4(1.0f), uint2(0, 0));
}
