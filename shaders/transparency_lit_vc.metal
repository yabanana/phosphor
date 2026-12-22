// F16 ticket 14b: the COLOR_0 (vertex-colour) twins of the lit Transparency pipelines.  A scene whose assets carry COLOR_0
// (SceneStore::vertexColorInUse) specialises the lit pair with the reserved constant VERTEX_COLOR (withVertexColor), which renames
// both stages of each pipeline to the twins below (pipeline/forward_variants.cpp, applyVertexColorTwins):
//   transparency_mesh_vc    09b's transparency_mesh (shaders/transparency_draw.metal) that also emits the vertex colour
//                           (FrameConstants::vertexColors, the pattern of meshlet_mesh_vc in shaders/meshlet.metal);
//   transparency_vs_vc      09b's transparency_vs that also emits it (the pattern of forward_vs_vc, shaders/forward_plain.inc);
//   transparency_lit_fs_vc  the lit body (shaders/transparency_lit_body.inc) on the _vc stage-in, which hands the colour to
//                           shadeSurface (SurfaceInput::vertexColor, multiplied only under kVertexColor).
// The copied stages are pinned to their bases by tests/test_transparency_lit_vc.cpp (the base plus the stated changes only).  Its own
// module: every existing module keeps its AIR byte for byte.  The mesh pipeline takes transparency_object from
// transparency_draw.metal (the payload below is that module's struct, member for member); the indexed pipeline takes both stages
// from this module.  No barrier, no wait; the only loop is the lit body's skew loop.
// The pragma below silences only the static helpers of material_shading.h this module does not call (the precedent of
// forward_overflow_skip.metal and transparency_lit.metal).
// F16 ticket 26: shadeSurface hands the transmitted weight of a Transparency-pass fragment to the row (material_shading.h).
#define PHOSPHOR_TRANSPARENCY_FRAGMENT_MODULE 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "material_shading.h"
#pragma clang diagnostic pop
#include "transparency_shading.h"
#include "renderer/transparent_candidates.h"

struct MeshletPayload {
    uint slot[MESHLET_OBJECT_GROUP];
    uint meshlet[MESHLET_OBJECT_GROUP];
    uint decision[MESHLET_OBJECT_GROUP];
};

using TransparencyMeshVC =
    metal::mesh<TransparencyVertexOutVC, void, MESHLET_MESH_GROUP, MESHLET_MESH_GROUP, topology::triangle>;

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

[[mesh]] void transparency_mesh_vc(TransparencyMeshVC out, const object_data MeshletPayload& payload [[payload]],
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
        TransparencyVertexOutVC o;
        o.position      = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);
        o.worldPos      = world.xyz;
        o.normal = surfaceNormal(model, float3(v.nx, v.ny, v.nz));
        o.tangent = float4(normalMatrix * float3(v.tx, v.ty, v.tz),
                           v.tw * ((gi.flags & INSTANCE_FLAG_MIRRORED) ? -1.0f : 1.0f));
        o.uv            = float2(v.u, v.v);
        o.materialIndex = gi.materialIndex;
        o.mirrored      = (gi.flags & INSTANCE_FLAG_MIRRORED) != 0 ? 1u : 0u;
        o.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz)));
        o.color = frame.vertexColors[meshletVertices[m.vertexOffset + tid]]; // F16 ticket 14b (COLOR_0)
        out.set_vertex(tid, o);
    }
    if (tid < m.triangleCount) {
        const uint base = m.triangleOffset + tid * 3u;
        out.set_index(tid * 3u + 0u, meshletTriangles[base + 0u]);
        out.set_index(tid * 3u + 1u, meshletTriangles[base + 1u]);
        out.set_index(tid * 3u + 2u, meshletTriangles[base + 2u]);
    }
}

vertex TransparencyVertexOutVC transparency_vs_vc(uint vertexId                          [[vertex_id]],
                            uint instanceId                        [[instance_id]],
                            constant FrameConstants& frame         [[buffer(0)]],
                            const device GPUVertex* vertices       [[buffer(1)]],
                            const device GPUInstance* instances    [[buffer(2)]],
                            const device GPUMaterial* materials    [[buffer(3)]],
                            const device uint* admitted            [[buffer(8)]], // F16 ticket 12: TF_INDEXED_ADMITTED
                            const device uint* visible             [[buffer(6)]])
{
    // vertex_id includes the draw's base vertex and instance_id includes the
    // base instance: instance_id indexes the visible list, which names the slot.
    const device GPUVertex& v    = vertices[vertexId];
    const device GPUInstance& gi = instances[visible[instanceId]];

    const float4x4 model = loadMatrix(gi.modelMatrix);
    const float3x3 normalMatrix = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);

    const float4 world = model * float4(v.px, v.py, v.pz, 1.0);

    TransparencyVertexOutVC out;
    // F16 battery triage 2026-12-03 (OVF-1, 18.16.b3: 21 px differed by one half-float step between this path and the meshlet path
    // on gi-room-alpha1@gi): the clip position is the meshlet twin's expression, (viewProjection * model) * vertex, not
    // viewProjection * world; both round differently, so the rasteriser's interpolants differed.  worldPos stays model * vertex.
    out.position      = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);
    out.worldPos      = world.xyz;
    // Inverse-transpose direction, normalized after interpolation in the FS.
    out.normal = surfaceNormal(model, float3(v.nx, v.ny, v.nz));
    out.tangent =
        float4(normalMatrix * float3(v.tx, v.ty, v.tz), v.tw * ((gi.flags & INSTANCE_FLAG_MIRRORED) ? -1.0f : 1.0f));
    out.uv            = float2(v.u, v.v);
    out.materialIndex = gi.materialIndex;
    out.mirrored      = (gi.flags & INSTANCE_FLAG_MIRRORED) != 0 ? 1u : 0u;
    out.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz)));
    out.color         = frame.vertexColors[vertexId]; // F16 ticket 14b (COLOR_0)
    // Every vertex of an instance that is NOT transparent lands on one point outside the clip volume (x > w): its triangles
    // are rejected before rasterisation (the inverse of 13a's opaque skip).
    if (!candidateTransparent(materials[gi.materialIndex].flags, kTransparency))
        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    // F16 ticket 12: so does every vertex of a transparent instance the counted cap skipped this frame (its admission word, by
    // scene-store slot, is 0), so the cap also holds when the transparent instances are drawn indexed.
    else if (admitted[visible[instanceId]] == 0u)
        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    return out;
}

#define TL_VERTEX_COLOR
#define TL_ENTRY transparency_lit_fs_vc
#include "transparency_lit_body.inc"
