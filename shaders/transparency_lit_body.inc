// The lit fragment of the "Transparency" pass: the opaque path's shadeSurface (every directional light, the listed local lights
// unshadowed, the ambient terms and the emission), then one row (a * C, 1 - a, z) inserted into the blending rows.  Included once
// per entry point, after transparency_shading.h, with these switches (all undefined again at the end):
//   TL_ENTRY                the function name
//   TL_SUN_RT, TL_SUN_CSM   at most one: the sun term's visibility, from a function of the including module (neither: 1)
//   TL_VERTEX_COLOR         the COLOR_0 stage-in
#if defined(TL_SUN_RT) && defined(TL_SUN_CSM)
#error "one sun source per entry point"
#endif
fragment OitOut TL_ENTRY(
#ifdef TL_VERTEX_COLOR
    TransparencyVertexOutVC in [[stage_in]],
#else
    TransparencyVertexOut in [[stage_in]],
#endif
    bool frontFacing [[front_facing]], OitBlendingArray ib [[imageblock_data]],
    constant FrameConstants& frame [[buffer(MR_FRAME)]],
    const device GPUMaterial* materials [[buffer(MR_MATERIALS)]],
    const device GPULight* lights [[buffer(MR_LIGHTS)]],
    const device TextureHandle* textures [[buffer(MR_TEXTURES)]],
    constant GPUTransparencyParams& p [[buffer(TF_PARAMS)]],
    constant GPUShadowParams& shadow [[buffer(TF_SHADOW)]],
    constant GPUProbeGridParams& probeGrid [[buffer(TF_PROBE_GRID)]],
    const device GPUProbeState* probeStates [[buffer(TF_PROBE_STATES)]],
    constant GPUFogParams& fog [[buffer(TF_FOG_PARAMS)]],
    const device GPUFogIntegrated* fogIntegrated [[buffer(TF_FOG_INTEGRATED)]],
    const device GPUFogCell* fogCells [[buffer(TF_FOG_CELLS)]],
    const device TransparencySurfaceTextures& surfaceTextures [[buffer(TF_TEXTURES)]]
#ifdef TL_SUN_RT
    , const device GPUInstance* instances [[buffer(MR_INSTANCES)]],
    instance_acceleration_structure tlas [[buffer(TF_TLAS)]],
    intersection_function_table<triangle_data, instancing> ift [[buffer(TF_IFT)]]
#endif
) {
    // Every derivative is taken here, in uniform control flow, before any discard.
    const TransparencyFootprint footprint = transparencyFootprint(p, in.uv, materials, in.materialIndex, textures, frame);
    const float3 dpdx = dfdx(in.worldPos);
    const float3 dpdy = dfdy(in.worldPos);
    // The mirrored rule decides which face of a single-sided material is the back one.
    const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);
    if (((materials[in.materialIndex].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u ||
         transparencyVolumeBoundary(materials[in.materialIndex].flags)) &&
        !front)
        discard_fragment();
#if defined(TL_SUN_RT)
    const float sunVisibility = (p.flags & TRANSPARENCY_PARAM_SUN_RT) != 0u
                                    ? transparencySunVisibility(in.worldPos, dpdx, dpdy, in.normal, shadow, tlas, ift, instances)
                                    : 1.0f;
#elif defined(TL_SUN_CSM)
    const float sunVisibility = (p.flags & TRANSPARENCY_PARAM_SUN_CSM) != 0u
                                    ? transparencyCsmVisibility(in.worldPos, dpdx, dpdy, in.normal, 1.0f / in.position.w, shadow,
                                                                surfaceTextures.cascade0, surfaceTextures.cascade1,
                                                                surfaceTextures.cascade2, surfaceTextures.cascade3)
                                    : 1.0f;
#else
    const float sunVisibility = 1.0f;
#endif
    // DDGI is looked up at the geometric normal turned towards the camera, the orientation of the opaque receivers.
    const bool gi = (p.flags & TRANSPARENCY_PARAM_GI) != 0u;
    float3 giE = float3(0.0f);
    if (gi) {
        const float3 eye(frame.cameraPosition[0], frame.cameraPosition[1], frame.cameraPosition[2]);
        float3 giNormal = cross(dpdx, dpdy);
        if (dot(giNormal, eye - in.worldPos) < 0.0f) giNormal = -giNormal;
        if (p.corrupt == TRANSPARENCY_CORRUPT_GI_NORMAL) giNormal = -giNormal;
        giE = giIrradiance(in.worldPos, giNormal, probeGrid, probeStates, surfaceTextures.irradiance, surfaceTextures.moments, true);
    }
    SurfaceInput surface{in.worldPos, in.normal, in.tangent, in.uv, footprint.uvDx, footprint.uvDy,
                         in.materialIndex, in.mirrored, frontFacing, in.volumeScale};
#ifdef TL_VERTEX_COLOR
    surface.vertexColor = in.color;
#endif
    ShadingResult value =
        shadeSurface(surface, frame, materials, lights, textures, false, float3(sunVisibility), p.sunIndex, false, float3(0.0f), gi, giE,
                     false, (p.flags & TRANSPARENCY_PARAM_PHYSICAL_GI) != 0u, false,
                     float3(p.environment[0], p.environment[1], p.environment[2]), p.sunAngularRadius);
    value.alpha = transparencyCoverage(footprint, value.alpha, surface.vertexColor.a);
    if (transparencyCutOut(value.alpha, materials[in.materialIndex].alphaCutoff, materials[in.materialIndex].flags)) discard_fragment();
    // The fog in front of the fragment, at its view depth (clip w of the reverse-Z infinite projection), clamped to the far
    // distance as fog_apply clamps the opaque one.
    const bool fogOn = (p.flags & TRANSPARENCY_PARAM_FOG) != 0u;
    const float4 fogLT =
        fogOn ? fogLookup(uint2(in.position.xy), min(fog.farDistance, 1.0f / in.position.w), fog, fogIntegrated, fogCells)
              : float4(0.0f, 0.0f, 0.0f, 1.0f);
    const TransparencyRow row = transparencyRowAt(value, surfaceTextures.pyramid, uint2(in.position.xy), p.regionWidth, p.regionHeight,
                                                  p.pyramidLevels, materials[in.materialIndex].flags, fogOn, fogLT,
                                                  rasterTransportDispersion(frame, materials[in.materialIndex]),
                                                  in.normal, surfaceTextures.opaqueDepth, in.position.z,
                                                  rasterTransportFallback(p), in.worldPos, rasterTransportView(frame));
    oitSkewDelay(in.position.x, in.materialIndex, p.skewIterations);
    const OitRow f =
        OitRow{float(row.premul.r), float(row.premul.g), float(row.premul.b), float(row.transmittance), in.position.z};
    return oitStoreRows(oitInsert(oitLoadRows(ib), f));
}

#undef TL_ENTRY
#undef TL_SUN_RT
#undef TL_SUN_CSM
#undef TL_VERTEX_COLOR
