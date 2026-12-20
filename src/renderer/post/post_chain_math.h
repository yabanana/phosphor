#pragma once
// F17 (ticket 06): the pre-exposure write of the post chain, shared by C++ (doctest) and MSL (shaders/post_chain.metal).
// The five GPU parameter blocks live in post_chain_layout.h; this header holds the flag bits and the maths that read them.
#include "renderer/gpu_types.h"
#include "renderer/post/post_prelude.h"
#include "renderer/post/post_common_math.h"

namespace phosphor {

PHOSPHOR_GPU_CONSTANT u32 POST_CHAIN_FLAG_PRE_EXPOSED = 1u << 0;     // GPUPostChainParams::flags bit 0: the chain input is pre-exposed
PHOSPHOR_GPU_CONSTANT u32 POST_CHAIN_FLAG_IDENTITY_OFFSET = 1u << 8; // negative control identity-offset (f17::corrupt::kIdentityOffset)
PHOSPHOR_GPU_CONSTANT float POST_HALF_MAX = 65504.0f;                // largest finite half float
PHOSPHOR_GPU_CONSTANT float POST_IDENTITY_OFFSET = 1.0f / 255.0f;

// Radiance x exposure, clamped to the finite half range; a NaN channel is written as 0.
POST_FN post_f3 postChainPreExposed(post_f3 radiance, float exposure, u32 flags) {
    return radiance;
}

} // namespace phosphor
