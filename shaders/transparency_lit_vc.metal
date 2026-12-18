// F16 ticket 14b: the COLOR_0 (vertex-colour) twins of the lit Transparency pipelines.  A scene whose assets carry COLOR_0
// (SceneStore::vertexColorInUse) specialises the lit pair with the reserved constant VERTEX_COLOR (withVertexColor), which renames
// both stages of each pipeline to the twins below (pipeline/forward_variants.cpp, applyVertexColorTwins):
//   transparency_mesh_vc    09b's transparency_mesh (shaders/transparency_draw.metal) that also emits the vertex colour
//                           (FrameConstants::vertexColors, the pattern of meshlet_mesh_vc in shaders/meshlet.metal);
//   transparency_vs_vc      09b's transparency_vs that also emits it (the pattern of forward_vs_vc, shaders/forward_plain.inc);
//   transparency_lit_fs_vc  14a's transparency_lit_fs (shaders/transparency_lit.metal) on the _vc stage-in, which hands the colour to
//                           shadeSurface (SurfaceInput::vertexColor, multiplied only under kVertexColor).
// Every copied text is pinned to its base by tests/test_transparency_lit_vc.cpp (the base plus the stated changes only).  Its own
// module: every existing module keeps its AIR byte for byte.  The mesh pipeline takes transparency_object from
// transparency_draw.metal (the payload below is that module's struct, member for member); the indexed pipeline takes both stages
// from this module.  No barrier, no wait; the only loops are 09b's skew loop (bounded by OIT_SKEW_MAX).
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

constant uint OIT_SKEW_MAX = 100000u; // --debug-oit-skew range of ticket 03 (the loop's hard bound), as transparency_draw.metal

struct MeshletPayload {
    uint slot[MESHLET_OBJECT_GROUP];
    uint meshlet[MESHLET_OBJECT_GROUP];
    uint decision[MESHLET_OBJECT_GROUP];
};

struct TransparencyVertexOutVC {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint   materialIndex [[flat]];
    uint   mirrored [[flat]];
    float volumeScale [[flat]];
    float4 color; // F16 ticket 14b (COLOR_0): the vertex colour, the _vc entry points only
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

fragment OitOut transparency_lit_fs_vc(TRANSPARENCY_FRAGMENT_ARGS(TransparencyVertexOutVC)) {
    TRANSPARENCY_FRAGMENT_TEXTURES; // F16 battery fix F3: the TF_TEXTURES handles under the frozen signature's names
    // Raster derivatives first, in uniform control flow (09b's order): shadeSurface samples with them.  F16.43 decision C: the
    // footprint and coverage of this frame's opaque alpha test (shaders/transparency_footprint.h), before any discard.
    const TransparencyFootprint footprint = transparencyFootprint(p, in.uv, materials, in.materialIndex, textures, frame);
    const float2 uvDx = footprint.uvDx;
    const float2 uvDy = footprint.uvDy;
    // F16 ticket 16: the geometric normal of the DDGI lookup, from the world-position derivatives (uniform control flow too).
    const float3 giGeometric = cross(dfdx(in.worldPos), dfdy(in.worldPos));
    // Facing (A2; ticket 19 verifies): the F5 mirrored rule decides the back face of a single-sided material.
    const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);
    if (((materials[in.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u || transparencyVolumeBoundary(materials[in.materialIndex].flags)) && !front)
        discard_fragment();
    // F16 ticket 16 (LIT-3): with a GI mode on (TRANSPARENCY_PARAM_GI) the diffuse indirect term is giIrradiance of this frame's
    // probe atlas (current atlas) at the world position and the geometric normal turned towards the camera: ddgi_resolve's
    // arguments (shaders/ddgi.metal) and the receiver prepass's orientation (shaders/forward_surface.inc).  The lookup normalises
    // and returns 0 for a degenerate normal.  --debug-transparency-corrupt gi-normal looks up at -N (LIT-3's control).
    const bool gi = (p.flags & TRANSPARENCY_PARAM_GI) != 0u;
    float3 giE = float3(0.0f);
    if (gi) {
        const float3 eye(frame.cameraPosition[0], frame.cameraPosition[1], frame.cameraPosition[2]);
        float3 giNormal = giGeometric;
        if (dot(giNormal, eye - in.worldPos) < 0.0f) giNormal = -giNormal;
        if (p.corrupt == TRANSPARENCY_CORRUPT_GI_NORMAL) giNormal = -giNormal;
        giE = giIrradiance(in.worldPos, giNormal, probeGrid, probeStates, irradiance, moments, true);
    }
    SurfaceInput surface{in.worldPos, in.normal, in.tangent, in.uv, uvDx, uvDy,
                         in.materialIndex, in.mirrored, frontFacing, in.volumeScale};
    surface.vertexColor = in.color; // F16 ticket 14b (COLOR_0): read by shadeSurface only under kVertexColor
    ShadingResult value =
        shadeSurface(surface, frame, materials, lights, textures, false, float3(1.0f), p.sunIndex, false, float3(0.0f), gi, giE,
                     false, (p.flags & TRANSPARENCY_PARAM_PHYSICAL_GI) != 0u, false,
                     float3(p.environment[0], p.environment[1], p.environment[2]), p.sunAngularRadius);
    value.alpha = transparencyCoverage(footprint, value.alpha, in.color.a); // F16.43 decision C: the opaque alpha test's coverage
    // F16 ticket 26c: the alpha cut-out (transparency_shading.h): 14a's a == 0, or the glTF alpha mode under raster transport
    if (transparencyCutOut(value.alpha, materials[in.materialIndex].alphaCutoff, materials[in.materialIndex].flags)) discard_fragment();
    // F16 ticket 17 (FOG-1, decision 05): with --fog on (TRANSPARENCY_PARAM_FOG) the row carries the froxel fog in front of the
    // fragment: (I, T) = fogLookup at its pixel and view depth (clip w of the reverse-Z infinite projection, clamped to the far
    // distance as fog_apply clamps the opaque one); transparencyRowAt inserts a (C T + I) and keeps the transmittance.
    const bool fogOn = (p.flags & TRANSPARENCY_PARAM_FOG) != 0u;
    const float4 fogLT =
        fogOn ? fogLookup(uint2(in.position.xy), min(fog.farDistance, 1.0f / in.position.w), fog, fogIntegrated, fogCells)
              : float4(0.0f, 0.0f, 0.0f, 1.0f);
    const TransparencyRow row = transparencyRowAt(value, pyramid, uint2(in.position.xy), p.regionWidth, p.regionHeight, p.pyramidLevels,
                                                  materials[in.materialIndex].flags, fogOn, fogLT,
                                                  rasterTransportDispersion(frame, materials[in.materialIndex]),
                                                  in.normal, opaqueDepth, in.position.z,
                                                  rasterTransportFallback(p), in.worldPos, rasterTransportView(frame));
    // --debug-oit-skew N (decision 02 answer 2; 09b's mesh-path raster-order gate): N dummy iterations before the imageblock
    // access, on materials of even index.
    float skew = in.position.x;
    if ((in.materialIndex & 1u) == 0u) {
        const uint n = min(p.skewIterations, OIT_SKEW_MAX);
        for (uint i = 0u; i < n; ++i) skew = skew * 1.0001f + 0.25f;
    }
    if (skew < 0.0f) discard_fragment(); // never true (skew >= position.x >= 0): keeps the dummy loop alive
    const OitRow f =
        OitRow{float(row.premul.r), float(row.premul.g), float(row.premul.b), float(row.transmittance), in.position.z};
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
