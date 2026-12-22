#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <metal_stdlib>

#include "renderer/gpu_types.h"

using namespace metal;
using namespace phosphor;

// What rt_common.h declares for the header under test, with textures that record the uv they are sampled at.
struct RtTexel {
    float r = 1, b = 0;
    float3 rgb = float3(1.0f);
};
struct RtTexture {
    mutable float2 sampled;
    RtTexel sample(int, float2 uv, level) const {
        sampled = uv;
        return {};
    }
};
struct RtTextureHandle {
    RtTexture tex;
};
constexpr int kRtAlphaSampler = 0;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function" // the headers define more functions than the tests call
#include "shadow_receiver_own.h"
#pragma clang diagnostic pop

namespace {

// Texture i is the only one of its slot; the slots' transforms shift u by different amounts.
constexpr u32 kSlots[3] = {TT_SLOT_BASE_COLOR, TT_SLOT_METAL_ROUGH, TT_SLOT_TRANSMISSION};
constexpr float kShift[3] = {0.1f, 0.2f, 0.3f};

// The u at which the receiver samples each of the three textures for a surface at uv (0.25, 0.5).
void checkSampledAt(u32 extraFlags, const float (&expectedU)[3]) {
    GPUMaterial m{};
    m.flags = extraFlags | (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT);
    m.baseColorTex = 0;
    m.metallicRoughnessTex = 1;
    m.extensionIndex = 0;
    m.textureTransformIndex = 8;

    GPUMaterialExtRecord extensions[16]{};
    auto& e1 = *reinterpret_cast<GPUMaterialExt1*>(&extensions[1]);
    e1.transmissionFactor = 1;
    e1.transmissionTex = 2;
    auto* records = reinterpret_cast<GPUTextureTransformRecord*>(&extensions[m.textureTransformIndex]);
    for (int i = 0; i < 3; ++i) {
        GPUTextureTransform& t = records[kSlots[i] / 3].t[kSlots[i] % 3];
        t.m[0] = t.m[3] = 1;
        t.o[0] = kShift[i];
        records[0].slotMask |= 1u << kSlots[i];
    }

    RtTextureHandle textures[3];
    shadowReceiverOwnLn(&m, 0, 1, textures, extensions, float2(0.25f, 0.5f), float3(0, 1, 0), float3(0, 1, 0));

    for (int i = 0; i < 3; ++i) {
        CAPTURE(i);
        CHECK(textures[i].tex.sampled.x == doctest::Approx(expectedU[i]));
        CHECK(textures[i].tex.sampled.y == doctest::Approx(0.5f));
    }
}

} // namespace

TEST_CASE("rf.22.receiver_uses_the_caster_uv") {
    checkSampledAt(MATERIAL_FLAG_TEXTURE_TRANSFORM, {0.35f, 0.45f, 0.55f});
}

TEST_CASE("rf.22.identity_without_transform") {
    checkSampledAt(0, {0.25f, 0.25f, 0.25f});
}
