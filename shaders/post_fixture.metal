#include <metal_stdlib>
#include "renderer/post/post_prelude.h"
#include "renderer/post/post_common_math.h"
#include "renderer/post/post_chain_layout.h"
#include "renderer/post/post_fixtures.h"
using namespace metal;
using namespace phosphor;

kernel void post_fixture(constant GPUPostChainParams &chain [[buffer(0)]],
                         constant GPUPostFixtureParams &params [[buffer(1)]],
                         texture2d<float, access::write> color [[texture(0)]],          // RGBA16Float, output size
                         texture2d<float, access::write> depth [[texture(1)]],          // R32Float, render size
                         texture2d<float, access::write> motion [[texture(2)]],         // RG16Float, render size
                         texture2d<float, access::write> unitExposure [[texture(3)]],   // R16Float, 1 x 1
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < chain.outputWidth && gid.y < chain.outputHeight)
        color.write(float4(postFixtureColor(params.fixture, gid.x, gid.y, chain.outputWidth, chain.outputHeight, params.flags), 1.0f), gid);
    if (gid.x < chain.renderWidth && gid.y < chain.renderHeight) {
        depth.write(float4(postFixtureDepth(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight, chain.nearPlane)), gid);
        motion.write(float4(postFixtureMotion(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight), 0.0f, 0.0f), gid);
    }
    if (gid.x == 0 && gid.y == 0) unitExposure.write(float4(1.0f), uint2(0, 0));
}
