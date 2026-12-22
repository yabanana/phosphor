// F16 ticket 09b: the transparent stream of the "Transparency" pass (shaders/transparency.metal holds 09a's clear, resolve
// and composite).  One indirect mesh draw over ticket 08's transparent candidate list, culling off: transparency_object
// tests every listed meshlet once against the frame's view (frustum; cone for single-sided materials, the class derived per
// candidate; size; with two-phase culling the FINAL Hi-Z pyramid under the current view) and writes no B flag, no decision
// and no counter; transparency_mesh emits it (meshlet_mesh of shaders/meshlet.metal plus volumeScale).
// transparency_vs is the indexed twin (forward_vs of shaders/forward_plain.inc plus materials and volumeScale, keeping only
// transparent instances); ticket 13b draws it.  Every copied text is pinned to its base by
// tests/test_transparency_draw.cpp. The pipelines carry function constant 28 = 9 (blended surfaces, Transparency-pass
// fragment: renderer/transparency_pass_rules.h); only transparency_vs reads it.  No barrier, no wait; the only loop is
// hizMin's (bounded by HIZ_TEST_SPAN).
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/meshlet_layout.h"
#include "renderer/meshlet_cull_math.h"
#include "renderer/transparency_bindings.h"
#include "renderer/transparent_candidates.h"
#include "pipeline/forward_variants.generated.metal.h" // kTransparency (function constant 28)

using namespace metal;
using namespace phosphor;
#include "surface_geometry.h"

static_assert(MR_FRAME == 0 && MR_VERTICES == 1 && MR_INSTANCES == 2 && MR_MATERIALS == 3 && MR_TEXTURES == 5 &&
                  MR_MESHLETS == 6 && MR_MESHLET_VERTICES == 7 && MR_MESHLET_TRIANGLES == 8 && MR_BOUNDS == 9 &&
                  MR_PARAMS == 10 && MR_RANGE == 11 && MR_LIST == 12 && MR_TEX_HIZ == 0 && TF_PARAMS == 17,
              "transparent draw slots (attribute slots are literals)");
static_assert(MESHLET_OBJECT_GROUP == 32 && MESHLET_MESH_GROUP == 128 && MESHLET_PAYLOAD_BYTES == 384,
              "written for these sizes");
static_assert(sizeof(GPUMaterial) == 80, "layouts (PHOSPHOR_STATIC_ASSERT is empty in MSL)");

struct MeshletPayload {
    uint slot[MESHLET_OBJECT_GROUP];
    uint meshlet[MESHLET_OBJECT_GROUP];
    uint decision[MESHLET_OBJECT_GROUP];
};

struct TransparencyVertexOut {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint   materialIndex [[flat]];
    uint   mirrored [[flat]];
    float volumeScale [[flat]];
};

using TransparencyMesh =
    metal::mesh<TransparencyVertexOut, void, MESHLET_MESH_GROUP, MESHLET_MESH_GROUP, topology::triangle>;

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

// Minimum of the pyramid texels of a footprint (at most HIZ_TEST_SPAN^2 reads).
static float hizMin(texture2d<float, access::read> hiz, HiZFootprint f) {
    float m = 1.0f;
    for (uint y = f.y0; y <= f.y1 && y < f.y0 + HIZ_TEST_SPAN; ++y) {
        for (uint x = f.x0; x <= f.x1 && x < f.x0 + HIZ_TEST_SPAN; ++x) m = min(m, hiz.read(uint2(x, y), f.level).x);
    }
    return m;
}

[[object]] void transparency_object(object_data MeshletPayload &payload [[payload]], mesh_grid_properties grid,
                                    constant GPUMeshletCullParams &p [[buffer(10)]],
                                    const device GPUMeshletDrawRange &range [[buffer(11)]],
                                    const device GPUMeshletCandidate *list [[buffer(12)]],
                                    const device GPUInstance *instances [[buffer(2)]],
                                    const device GPUMaterial *materials [[buffer(3)]],
                                    const device GPUMeshletBounds *bounds [[buffer(9)]],
                                    texture2d<float, access::read> hiz [[texture(0)]],
                                    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint idx   = group * MESHLET_OBJECT_GROUP + lane;
    const bool valid = idx < range.count;
    uint decision    = MESHLET_DECISION_DRAWN_A;
    GPUMeshletCandidate cand{0u, 0u};
    if (valid) {
        cand                             = list[range.first + idx];
        const device GPUInstance& in     = instances[cand.slot];
        const device GPUMeshletBounds& b = bounds[cand.meshlet];
        const GPUWorldSphere w           = meshletWorldSphere(in.modelMatrix, b);
        const uint cls                   = candidateCullClass(in.flags, materials[in.materialIndex].flags);
        if ((p.flags & MESHLET_CULL_FRUSTUM) != 0u && meshletFrustumCulled(p, w)) {
            decision = MESHLET_DECISION_FRUSTUM;
        } else if ((p.flags & MESHLET_CULL_CONE) != 0u && cls != 2u &&
                   meshletConeCulled(in.modelMatrix, b, p.cameraPosition)) {
            decision = MESHLET_DECISION_CONE;
        } else {
            const HiZFootprint cur = hizFootprint(p.viewProj, w, p);
            if ((p.flags & MESHLET_CULL_SIZE) != 0u && cur.usable != 0u && cur.area < p.minPixels * p.minPixels) {
                decision = MESHLET_DECISION_SIZE;
            } else if ((p.flags & MESHLET_CULL_OCCLUSION) != 0u && cur.usable != 0u &&
                       hizOccluded(cur.nearestDepth, hizMin(hiz, cur))) {
                decision = MESHLET_DECISION_OCCLUDED;
            }
        }
    }
    const bool emit = valid && decision == MESHLET_DECISION_DRAWN_A;
    const uint pos  = simd_prefix_exclusive_sum(emit ? 1u : 0u);
    if (emit) {
        payload.slot[pos]     = cand.slot;
        payload.meshlet[pos]  = cand.meshlet;
        payload.decision[pos] = decision;
    }
    const uint total = simd_sum(emit ? 1u : 0u);
    if (lane == 0u) grid.set_threadgroups_per_grid(uint3(total, 1u, 1u));
}

[[mesh]] void transparency_mesh(TransparencyMesh out, const object_data MeshletPayload& payload [[payload]],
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
        TransparencyVertexOut o;
        o.position      = loadMatrix(frame.viewProjection) * model * float4(v.px, v.py, v.pz, 1.0);
        o.worldPos      = world.xyz;
        o.normal = surfaceNormal(model, float3(v.nx, v.ny, v.nz));
        o.tangent = float4(normalMatrix * float3(v.tx, v.ty, v.tz),
                           v.tw * ((gi.flags & INSTANCE_FLAG_MIRRORED) ? -1.0f : 1.0f));
        o.uv            = float2(v.u, v.v);
        o.materialIndex = gi.materialIndex;
        o.mirrored      = (gi.flags & INSTANCE_FLAG_MIRRORED) != 0 ? 1u : 0u;
        o.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz)));
        out.set_vertex(tid, o);
    }
    if (tid < m.triangleCount) {
        const uint base = m.triangleOffset + tid * 3u;
        out.set_index(tid * 3u + 0u, meshletTriangles[base + 0u]);
        out.set_index(tid * 3u + 1u, meshletTriangles[base + 1u]);
        out.set_index(tid * 3u + 2u, meshletTriangles[base + 2u]);
    }
}

vertex TransparencyVertexOut transparency_vs(uint vertexId                          [[vertex_id]],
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

    TransparencyVertexOut out;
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
