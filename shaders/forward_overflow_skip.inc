// F16 ticket 13a: the vertex stage of the three opaque indexed-overflow pipelines with the transparent-instance skip; a copy of
// shaders/forward_surface.inc:5-66 with one parameter and one statement added, pinned by tests/test_overflow_skip.cpp; instantiated
// twice by shaders/forward_overflow_skip.metal

struct SFV_OUT {
    float4 position [[position, invariant]];
    float3 worldPos;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint materialIndex [[flat]];
    uint mirrored [[flat]]; // 1 if INSTANCE_FLAG_MIRRORED
    float4 unjitteredClip;
    float4 previousClip;
    uint historyValid [[flat]];
    uint instanceSlot [[flat]];
    float volumeScale [[flat]]; // F15.1 (ticket 13): min column norm of the model matrix (KHR_materials_volume thickness in world units)
#if SFV_VC
    float4 color; // F15 closure (COLOR_0): the vertex colour (the _vc entry points only)
#endif
};

vertex SFV_OUT SFV_NAME(forward_surface_tskip_vs)(uint vertexId [[vertex_id]], uint instanceId [[instance_id]],
                                           constant FrameConstants &frame [[buffer(0)]],
                                           const device GPUVertex *vertices [[buffer(1)]],
                                           const device GPUInstance *instances [[buffer(2)]],
                                           const device GPUMaterial *materials [[buffer(3)]],
                                           const device uint *visible [[buffer(6)]],
                                           const device GPUInstance *previous [[buffer(7)]],
                                           constant GPUTemporalParams &temporal [[buffer(8)]]) {
    // vertex_id includes the draw's base vertex and instance_id includes the
    // base instance: instance_id indexes the visible list, which names the slot.
    const device GPUVertex &v = vertices[vertexId];
    const device GPUInstance &gi = instances[visible[instanceId]];

    const float4x4 model = loadMatrix(gi.modelMatrix);
    const float3x3 normalMatrix = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);

    const float4 world = model * float4(v.px, v.py, v.pz, 1.0);

    SFV_OUT out;
    out.position = loadMatrix(frame.viewProjection) * world;
    out.worldPos = world.xyz;
    // Inverse-transpose direction, normalized after interpolation in the FS.
    out.normal = surfaceNormal(model, float3(v.nx, v.ny, v.nz));
    out.tangent =
        float4(normalMatrix * float3(v.tx, v.ty, v.tz), v.tw * ((gi.flags & INSTANCE_FLAG_MIRRORED) ? -1.0f : 1.0f));
    out.uv = float2(v.u, v.v);
    out.materialIndex = gi.materialIndex;
    out.mirrored = (gi.flags & INSTANCE_FLAG_MIRRORED) != 0 ? 1u : 0u;
    out.unjitteredClip = temporalMatrix(temporal.currentViewProjection) * world;
    out.previousClip = out.unjitteredClip;
    out.historyValid = 0;
    out.instanceSlot = visible[instanceId];
    out.volumeScale = min(length(model[0].xyz), min(length(model[1].xyz), length(model[2].xyz)));
#if SFV_VC
    out.color = frame.vertexColors[vertexId];
#endif
    if (temporal.historyValid) {
        const device GPUInstance &old = previous[visible[instanceId]];
        out.historyValid = old.generation == gi.generation && (old.flags & INSTANCE_FLAG_VALID);
        if (out.historyValid)
            out.previousClip = temporalMatrix(temporal.previousViewProjection) * loadMatrix(old.modelMatrix) *
                               float4(v.px, v.py, v.pz, 1);
    }
    // F16 ticket 13a: every vertex of a transparent instance lands on one point outside the clip volume (x > w): its
    // triangles are rejected before rasterisation, so they write no colour, no receiver record and no depth.
    if (candidateTransparent(materials[gi.materialIndex].flags, kTransparency))
        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    return out;
}
