// F16 ticket 40: the normal gradient maths and the normal / emission sums of renderer/decal_math.h and renderer/decal_apply.h as MSL in a
// translation unit of its own, with a local copy of the texture fetch of shaders/decal_texture.h over a local handle type.  Syntax check
// (ctest f16_40_msl_decal_normal, -Werror) and IR check of the strict maths (ctests f16_40_ir_fp_strict and f16_40_ir_fp_strict_control);
// never part of the metallib.  The kernel does NO floating-point arithmetic of its own: every input is loaded from a buffer (or converted),
// every result stored.
#include <metal_stdlib>

#include "renderer/decal_apply.h"

using namespace metal;
using namespace phosphor;

struct ProbeHandle {
    texture2d<float> tex;
};
constexpr sampler kProbeSampler(filter::linear, mip_filter::linear, address::clamp_to_edge);
typedef const device ProbeHandle* ProbeTable;
struct ProbeFetch {
    ProbeTable table;
    DecalTexel sample(uint index, DecalUv uv, DecalUv dx, DecalUv dy) const {
        const float4 t = table[index].tex.sample(kProbeSampler, float2(uv.u, uv.v), gradient2d(float2(dx.u, dx.v), float2(dy.u, dy.v)));
        DecalTexel o;
        o.r = t.r;
        o.g = t.g;
        o.b = t.b;
        o.a = t.a;
        return o;
    }
};

kernel void decal_normal_syntax(const device GPUDecal* rows [[buffer(0)]], const device uint* masks [[buffer(1)]],
                                const device ProbeHandle* table [[buffer(2)]], const device float* in [[buffer(3)]],
                                device float* out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const DecalVec3 tn = {in[0], in[1], in[2]};
    const DecalVec3 n = {in[3], in[4], in[5]};
    const DecalVec3 n0 = {in[6], in[7], in[8]};
    const DecalVec3 c = {in[9], in[10], in[11]};
    const DecalTexel base = {in[12], in[13], in[14], in[15]};
    const DecalTexel normal = {in[16], in[17], in[18], in[19]};
    const DecalTexel emission = {in[20], in[21], in[22], in[23]};
    DecalSurface s;
    s.r = in[24];
    s.g = in[25];
    s.b = in[26];
    s.roughness = in[27];
    s.metallic = in[28];
    s.occlusion = in[29];
    const DecalVec3 p = {in[30], in[31], in[32]};

    for (uint r = 0u; r < 3u; ++r) {
        const DecalVec3 axis = decalAxis(rows[0], r);
        out[3u * r] = axis.x;
        out[3u * r + 1u] = axis.y;
        out[3u * r + 2u] = axis.z;
    }
    const DecalVec3 gradient = decalNormalGradient(tn, rows[0]);
    out[9] = gradient.x;
    out[10] = gradient.y;
    out[11] = gradient.z;
    const DecalVec3 projected = decalProjectGradient(gradient, n0);
    out[12] = projected.x;
    out[13] = projected.y;
    out[14] = projected.z;

    const DecalShade shade = decalShadeRow(rows[0], decalNoShade(), base, normal, emission);
    out[15] = shade.gradient.x;
    out[16] = shade.gradient.y;
    out[17] = shade.gradient.z;
    out[18] = shade.emission.x;
    out[19] = shade.emission.y;
    out[20] = shade.emission.z;
    out[21] = shade.axis.x;
    out[22] = shade.axis.y;
    out[23] = shade.axis.z;

    const DecalVec3 bent = decalBendNormal(n, n0, shade.gradient);
    out[24] = bent.x;
    out[25] = bent.y;
    out[26] = bent.z;
    const DecalVec3 lerped = decalLerpNormal(n, shade);
    out[27] = lerped.x;
    out[28] = lerped.y;
    out[29] = lerped.z;
    const DecalVec3 lit = decalAddEmission(c, shade.emission);
    out[30] = lit.x;
    out[31] = lit.y;
    out[32] = lit.z;

    ProbeFetch fetch;
    fetch.table = table;
    const DecalMaskPair mask = decalMaskAt(masks, 4u, 4u, gid.x, gid.y);
    const DecalApplyResult textured = decalApply(rows, 8u, mask, p, s, true, decalNoGradients(), 1.0f, fetch);
    out[33] = float(textured.applied);
    out[34] = textured.shade.gradient.x;
    out[35] = textured.shade.emission.x;
#ifdef PHOSPHOR_40_IR_CONTROL
    out[36] = in[0] * in[1] + in[2]; // F16 ticket 40: the IR control (T10): fast-math arithmetic outside PHOSPHOR_FP_STRICT
#endif
}
