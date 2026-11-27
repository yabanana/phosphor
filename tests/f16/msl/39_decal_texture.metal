// F16 ticket 39: the gradient maths and the textured row loop of renderer/decal_apply.h as MSL in a translation unit of its own, with a
// local copy of the texture fetch of shaders/decal_texture.h over a local handle type.  Syntax check (ctest f16_39_msl_decal_texture,
// -Werror) and IR check of the strict maths (ctests f16_39_ir_fp_strict and f16_39_ir_fp_strict_control); never part of the metallib.
// The kernel does NO floating-point arithmetic of its own: every input is loaded from a buffer (or converted), every result stored.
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

kernel void decal_texture_syntax(const device GPUDecal* rows [[buffer(0)]], const device uint* masks [[buffer(1)]],
                                 const device GPUDecalFrame* frame [[buffer(2)]], const device ProbeHandle* table [[buffer(3)]],
                                 const device GPUMaterial* materials [[buffer(4)]], const device float* in [[buffer(5)]],
                                 device float* out [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const DecalVec3 p = {in[0], in[1], in[2]};
    const DecalVec3 eye = {in[3], in[4], in[5]};
    const DecalVec3 ng = {in[6], in[7], in[8]};
    const DecalTexel base = {in[9], in[10], in[11], in[12]};
    const DecalTexel orm = {in[13], in[14], in[15], in[16]};
    const DecalVec3 neighbourX = {in[17], in[18], in[19]};
    const DecalVec3 neighbourY = {in[20], in[21], in[22]};
    DecalSurface s;
    s.r = in[23];
    s.g = in[24];
    s.b = in[25];
    s.roughness = in[26];
    s.metallic = in[27];
    s.occlusion = in[28];

    const DecalPositionGradients g = decalFrameGradients(frame[0], p, ng, eye, gid.x, gid.y);
    out[0] = g.dPdx.x;
    out[1] = g.dPdx.y;
    out[2] = g.dPdx.z;
    out[3] = g.dPdy.x;
    out[4] = g.dPdy.y;
    out[5] = g.dPdy.z;
    out[6] = g.normal.x;
    out[7] = g.normal.y;
    out[8] = g.normal.z;
    out[9] = float(g.grazing);

    const DecalUvGradients dg = decalUvGradients(rows[0], g, frame[0].mipScale);
    out[10] = dg.dx.u;
    out[11] = dg.dx.v;
    out[12] = dg.dy.u;
    out[13] = dg.dy.v;

    const DecalSurface blended = decalBlendRowTexel(rows[0], s, base, orm);
    out[14] = blended.r;
    out[15] = blended.g;
    out[16] = blended.b;
    out[17] = blended.roughness;
    out[18] = blended.metallic;
    out[19] = blended.occlusion;
    out[20] = decalRowWeight(rows[0], base);

    const DecalPositionGradients quad = decalQuadGradients(p, neighbourX, masks[0], neighbourY, masks[1]);
    out[21] = quad.dPdx.x;
    out[22] = quad.dPdx.y;
    out[23] = quad.dPdx.z;
    out[24] = quad.dPdy.x;
    out[25] = quad.dPdy.y;
    out[26] = quad.dPdy.z;

    const DecalSurface factor = decalFactorSurface(materials[0]);
    out[27] = factor.r;
    out[28] = factor.g;
    out[29] = factor.b;
    out[30] = factor.roughness;
    out[31] = factor.metallic;
    out[32] = factor.occlusion;

    ProbeFetch fetch;
    fetch.table = table;
    const DecalMaskPair mask = decalMaskAt(masks, 4u, 4u, gid.x, gid.y);
    const DecalApplyResult textured = decalApply(rows, 8u, mask, p, s, true, g, frame[0].mipScale, fetch);
    out[33] = textured.surface.r;
    out[34] = textured.surface.g;
    out[35] = textured.surface.b;
    out[36] = textured.surface.roughness;
    out[37] = textured.surface.metallic;
    out[38] = textured.surface.occlusion;
    out[39] = float(textured.applied);
    out[40] = float(textured.key);

    const DecalApplyResult constantPath = decalApplyConstant(rows, 8u, mask, p, s);
    out[41] = constantPath.surface.r;
    out[42] = constantPath.surface.g;
    out[43] = constantPath.surface.b;
    out[44] = constantPath.surface.roughness;
    out[45] = constantPath.surface.metallic;
    out[46] = constantPath.surface.occlusion;
    out[47] = float(constantPath.applied);
    out[48] = float(constantPath.key);
#ifdef PHOSPHOR_39_IR_CONTROL
    out[49] = in[0] * in[1] + in[2]; // F16 ticket 39: the IR control (T12): fast-math arithmetic outside PHOSPHOR_FP_STRICT
#endif
}
