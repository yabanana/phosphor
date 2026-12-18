// F16 ticket 12: the debug burst pipeline of the partial-render fixture (--debug-oit-burst; decision 03's "4 M triangles of
// 16-varying geometry").  transparency_mesh_burst is 09b's transparency_mesh (shaders/transparency_draw.metal) with twelve more
// float4 outputs extra0..extra11 = world * (k + 1); transparency_burst_fs is 09b's transparency_unlit_fs that adds the sum of
// the twelve to the colour when p.corrupt == 0xFFFFFFFF, a run-time value the engine never writes (the parameter word's
// corrupt field carries --debug-transparency-corrupt, a small TRANSPARENCY_CORRUPT_* value), which keeps every output live.  The object stage is 09b's
// transparency_object: the payload below is its struct member for member.  Requested only with --debug-oit-burst, never
// archived.  Pinned against its bases by tests/test_partial_render.cpp.  No barrier, no wait; the only loop is 09b's skew
// loop (bounded by OIT_SKEW_MAX).
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"
#include "pipeline/forward_variants.generated.metal.h" // the function constants (the burst pipeline sets constant 28, as 09b's)

using namespace metal;
using namespace phosphor;
#include "surface_geometry.h"
#include "transparency_footprint.h" // F16.43 decision C: the footprint and coverage of the opaque alpha test

static_assert(MESHLET_OBJECT_GROUP == 32 && MESHLET_MESH_GROUP == 128 && MESHLET_PAYLOAD_BYTES == 384,
              "written for these sizes");
static_assert(sizeof(OitBlendingArray) == 48 && sizeof(GPUTransparencyParams) == 144 && sizeof(GPUMaterial) == 80,
              "layouts (PHOSPHOR_STATIC_ASSERT is empty in MSL)");

constant uint OIT_SKEW_MAX = 100000u; // --debug-oit-skew range of ticket 03 (the loop's hard bound), as transparency_draw.metal
constant uint OIT_BURST_NEVER = 0xFFFFFFFFu; // a GPUTransparencyParams::corrupt value the engine never writes

struct MeshletPayload {
    uint slot[MESHLET_OBJECT_GROUP];
    uint meshlet[MESHLET_OBJECT_GROUP];
    uint decision[MESHLET_OBJECT_GROUP];
};

struct TransparencyBurstVertexOut {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint   materialIndex [[flat]];
    uint   mirrored [[flat]];
    float volumeScale [[flat]];
    float4 extra0;
    float4 extra1;
    float4 extra2;
    float4 extra3;
    float4 extra4;
    float4 extra5;
    float4 extra6;
    float4 extra7;
    float4 extra8;
    float4 extra9;
    float4 extra10;
    float4 extra11;
};

// Brief 12 timebox D2 (pre-fixed amendment, F16 battery attempt 3, 2026-12-03): the device refused the 128 / 128 declaration
// ("Total mesh size (36864) exceeds the maximum mesh size allowed (32768)": 128 x 276 B vertices + 128 x 12 B indices), so
// the output is capped at MESHLET_MAX_VERTICES / MESHLET_MAX_TRIANGLES of core/types.h (64 / 124, the default cook; the C++
// constants do not exist in MSL, tests/test_partial_render.cpp pins both values): 64 x 276 + 124 x 12 = 19 152 B.  The
// burst pipeline therefore serves meshlets of the default cook only (the fixture's commands pass no --meshlet-max-* option).
using TransparencyBurstMesh =
    metal::mesh<TransparencyBurstVertexOut, void, 64, 124, topology::triangle>;

static float4x4 loadMatrix(const device float* m) {
    return float4x4(float4(m[0],  m[1],  m[2],  m[3]),
                    float4(m[4],  m[5],  m[6],  m[7]),
                    float4(m[8],  m[9],  m[10], m[11]),
                    float4(m[12], m[13], m[14], m[15]));
}

static float4x4 loadMatrix(constant float* m) {
    return float4x4(float4(m[0],  m[1],  m[2],  m[3]),
                    float4(m[4],  m[5],  m[6],  m[7]),
                    float4(m[8],  m[9],  m[10], m[11]),
                    float4(m[12], m[13], m[14], m[15]));
}

[[mesh]] void transparency_mesh_burst(TransparencyBurstMesh out, const object_data MeshletPayload& payload [[payload]],
                           uint tid [[thread_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]],
                           constant FrameConstants& frame [[buffer(0)]], const device GPUVertex* vertices [[buffer(1)]],
                           const device GPUInstance* instances [[buffer(2)]],
                           const device GPUMeshlet* meshlets [[buffer(6)]],
                           const device uint* meshletVertices [[buffer(7)]],
                           const device uchar* meshletTriangles [[buffer(8)]]) {
    const GPUMeshlet m           = meshlets[payload.meshlet[gid]];
    const device GPUInstance& gi = instances[payload.slot[gid]];
    if (tid == 0u) out.set_primitive_count(m.triangleCount);
    if (tid < m.vertexCount) {
        const device GPUVertex& v = vertices[meshletVertices[m.vertexOffset + tid]];
        const float4x4 model       = loadMatrix(gi.modelMatrix);
        const float3x3 normalMatrix = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);
        const float4 world         = model * float4(v.px, v.py, v.pz, 1.0);
        TransparencyBurstVertexOut o;
        o.position      = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);
        o.worldPos      = world.xyz;
        o.normal = surfaceNormal(model, float3(v.nx, v.ny, v.nz));
        o.tangent = float4(normalMatrix * float3(v.tx, v.ty, v.tz),
                           v.tw * ((gi.flags & INSTANCE_FLAG_MIRRORED) ? -1.0f : 1.0f));
        o.uv            = float2(v.u, v.v);
        o.materialIndex = gi.materialIndex;
        o.mirrored      = (gi.flags & INSTANCE_FLAG_MIRRORED) != 0 ? 1u : 0u;
        o.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz)));
        o.extra0  = world * 1.0f;
        o.extra1  = world * 2.0f;
        o.extra2  = world * 3.0f;
        o.extra3  = world * 4.0f;
        o.extra4  = world * 5.0f;
        o.extra5  = world * 6.0f;
        o.extra6  = world * 7.0f;
        o.extra7  = world * 8.0f;
        o.extra8  = world * 9.0f;
        o.extra9  = world * 10.0f;
        o.extra10 = world * 11.0f;
        o.extra11 = world * 12.0f;
        out.set_vertex(tid, o);
    }
    if (tid < m.triangleCount) {
        const uint base = m.triangleOffset + tid * 3u;
        out.set_index(tid * 3u + 0u, meshletTriangles[base + 0u]);
        out.set_index(tid * 3u + 1u, meshletTriangles[base + 1u]);
        out.set_index(tid * 3u + 2u, meshletTriangles[base + 2u]);
    }
}

struct TransparencyTextureHandle {
    texture2d<float> tex;
};

struct OitOut {
    OitBlendingArray ib [[imageblock_data]];
};

constexpr sampler kTransparencySampler(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));

fragment OitOut transparency_burst_fs(TransparencyBurstVertexOut in [[stage_in]], bool frontFacing [[front_facing]],
                                      OitBlendingArray ib [[imageblock_data]],
                                      const device GPUMaterial* materials [[buffer(3)]],
                                      const device TransparencyTextureHandle* textures [[buffer(5)]],
                                      constant GPUTransparencyParams& p [[buffer(17)]]) {
    // Raster derivatives first, in uniform control flow: both samples below use them.  F16.43 decision C: the footprint and coverage
    // of this frame's opaque alpha test (shaders/transparency_footprint.h), before any discard.
    const TransparencyFootprint footprint = transparencyFootprint(p, in.uv, in.uv, materials[in.materialIndex], textures);
    const float2 uvDx = footprint.uvDx;
    const float2 uvDy = footprint.uvDy;
    // Facing (A2; ticket 19 verifies): the F5 mirrored rule decides the back face of a single-sided material.
    const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);
    const device GPUMaterial& m = materials[in.materialIndex];
    if ((m.flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u && !front) discard_fragment();
    const half4 baseTex =
        m.baseColorTex == INVALID_TEXTURE_INDEX
            ? half4(1.0h)
            : half4(textures[m.baseColorTex].tex.sample(kTransparencySampler, in.uv, gradient2d(uvDx, uvDy)));
    const float a = saturate(transparencyCoverage(footprint, m.baseColor[3] * float(baseTex.a))); // F16.43 decision C
    if (a == 0.0f) discard_fragment();
    const half4 emTex =
        m.emissiveTex == INVALID_TEXTURE_INDEX
            ? half4(1.0h)
            : half4(textures[m.emissiveTex].tex.sample(kTransparencySampler, in.uv, gradient2d(uvDx, uvDy)));
    float3 colour = float3(m.emissive[0], m.emissive[1], m.emissive[2]) * float3(emTex.rgb);
    if (p.corrupt == OIT_BURST_NEVER)
        colour += (in.extra0 + in.extra1 + in.extra2 + in.extra3 + in.extra4 + in.extra5 + in.extra6 + in.extra7 + in.extra8 +
                   in.extra9 + in.extra10 + in.extra11).xyz;
    // --debug-oit-skew N (decision 02 answer 2): N dummy iterations before the imageblock access, on materials of even
    // index.
    float skew = in.position.x;
    if ((in.materialIndex & 1u) == 0u) {
        const uint n = min(p.skewIterations, OIT_SKEW_MAX);
        for (uint i = 0u; i < n; ++i) skew = skew * 1.0001f + 0.25f;
    }
    if (skew < 0.0f) discard_fragment(); // never true (skew >= position.x >= 0): keeps the dummy loop alive
    // The fragment's row in the row format: colour and transmittance rounded to half, depth float.
    const float3 premul = a * colour;
    const OitRow f =
        OitRow{float(half(oitHalfRange(premul.r))), float(half(oitHalfRange(premul.g))), float(half(oitHalfRange(premul.b))),
               float(half(1.0f - a)), in.position.z};
    OitRows rows;
    rows.r0 = OitRow{float(ib.c0.r), float(ib.c0.g), float(ib.c0.b), float(ib.c0.a), ib.z0};
    rows.r1 = OitRow{float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a), ib.z1};
    rows.r2 = OitRow{float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a), ib.z2};
    rows.r3 = OitRow{float(ib.c3.r), float(ib.c3.g), float(ib.c3.b), float(ib.c3.a), ib.z3};
    rows = oitInsert(rows, f);
    OitOut out;
    out.ib.c0 = half4(half(oitHalfRange(rows.r0.r)), half(oitHalfRange(rows.r0.g)), half(oitHalfRange(rows.r0.b)), half(rows.r0.t));
    out.ib.c1 = half4(half(oitHalfRange(rows.r1.r)), half(oitHalfRange(rows.r1.g)), half(oitHalfRange(rows.r1.b)), half(rows.r1.t));
    out.ib.c2 = half4(half(oitHalfRange(rows.r2.r)), half(oitHalfRange(rows.r2.g)), half(oitHalfRange(rows.r2.b)), half(rows.r2.t));
    out.ib.c3 = half4(half(oitHalfRange(rows.r3.r)), half(oitHalfRange(rows.r3.g)), half(oitHalfRange(rows.r3.b)), half(rows.r3.t));
    out.ib.z0 = rows.r0.z;
    out.ib.z1 = rows.r1.z;
    out.ib.z2 = rows.r2.z;
    out.ib.z3 = rows.r3.z;
    return out;
}
