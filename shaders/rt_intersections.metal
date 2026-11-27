// One exported alpha entry shared by all statically linked RT consumers.
#include "rt_common.h"
#include "texture_transform_core.h" // F15.1 (ticket 22): per-slot texture transforms at the secondary sites
#include "renderer/layer_blend.h"   // F15.4 (ticket 23): the stack coverage of the any-hit alpha test
#include "layer_resolve.h"

// F15.1 (ticket 14): the transmittance of ONE transmissive triangle crossed by a RT_PROBE_SHADOW_TRANSMITTED ray, accumulated in log space
// into the payload (order independent: no sorting of the hits).  Hardware invokes the intersection function for every non-opaque triangle the
// ray meets; the transmissive instances are non-opaque (rt_write_instances) so that it sees them.  The caller returns false, which rejects the
// triangle and lets the traversal continue to the light; an opaque or alpha-masked caster that is accepted ends the ray (any-hit).  The facing
// of the hit (entry = the ray goes against the outward normal, exit = along it) comes from the world-space winding.
inline void rtAccumulateTransmittance(uint primitive, uint slot, float2 bary, float distance, ray_data RtPayload& payload,
                                      const device GPUMaterial& m, const device GPUInstance& instance, const device GPURtMesh& mesh,
                                      const device RtTextureHandle* textures, const device GPUVertex* vertices, const device uint* indices,
                                      const device GPUMaterialExtRecord* extensions, uint transmittanceFlags) {
    // The duplicate filter: Metal may invoke the function more than once for the same primitive (measured by the F15 ticket 14 spike).
    bool seen = false;
    for (uint i = 0; i < payload.listCount; ++i) seen |= all(payload.listed[i] == uint2(slot, primitive));
    if (!seen && payload.listCount < kRtTransmitList) payload.listed[payload.listCount++] = uint2(slot, primitive);
    if (seen && (transmittanceFlags & RT_TRANSMITTANCE_NO_DEDUP) == 0u) return;
    const uint base = mesh.indexOffset + 3u * primitive;
    const device GPUVertex& v0 = vertices[mesh.vertexOffset + indices[base]];
    const device GPUVertex& v1 = vertices[mesh.vertexOffset + indices[base + 1u]];
    const device GPUVertex& v2 = vertices[mesh.vertexOffset + indices[base + 2u]];
    const float3 a = rtWorldPoint(instance, rtPosition(v0)), b = rtWorldPoint(instance, rtPosition(v1)), c = rtWorldPoint(instance, rtPosition(v2));
    float3 n = cross(b - a, c - a);
    const float len2 = dot(n, n);
    if (!(len2 > 1e-30f)) return;
    n *= rsqrt(len2);
    if ((instance.flags & INSTANCE_FLAG_MIRRORED) != 0u) n = -n; // the world winding of a mirrored instance is reversed
    const float3 direction = normalize(float3(payload.direction[0], payload.direction[1], payload.direction[2]));
    const float cosine = dot(n, direction);
    const bool entry = cosine < 0.0f;
    const float2 uv0(v0.u, v0.v), uv1(v1.u, v1.v), uv2(v2.u, v2.v);
    const float2 uv = uv0 * (1.0f - bary.x - bary.y) + uv1 * bary.x + uv2 * bary.y;
    const uint features = (m.flags >> MATERIAL_FEATURE_SHIFT) & MATERIAL_FEATURES_ALL;
    const device GPUMaterialExt1& e1 = *reinterpret_cast<const device GPUMaterialExt1*>(extensions + m.extensionIndex + 1u);
    const bool solid = (features & MATERIAL_FEATURE_VOLUME) != 0u && e1.volumeThickness > 0.0f; // thin-walled: one surface, no medium
    float ior = kShadowDefaultIor;
    if ((features & MATERIAL_FEATURE_SPECULAR_IOR) != 0u)
        ior = reinterpret_cast<const device GPUMaterialExt0*>(extensions + m.extensionIndex)->ior;
    float factor = 1.0f;
    float3 tint(1.0f);
    if (entry || !solid) {
        factor = e1.transmissionFactor;
        // F15.1 (ticket 22): each slot samples its own KHR_texture_transform (the uv itself for a material without one).
        if (e1.transmissionTex != INVALID_TEXTURE_INDEX) factor *= float(half(textures[e1.transmissionTex].tex.sample(kRtAlphaSampler, texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_TRANSMISSION, uv), level(0)).r));
        float metallic = m.metallic;
        if (m.metallicRoughnessTex != INVALID_TEXTURE_INDEX) metallic *= float(half(textures[m.metallicRoughnessTex].tex.sample(kRtAlphaSampler, texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_METAL_ROUGH, uv), level(0)).b));
        tint = float3(m.baseColor[0], m.baseColor[1], m.baseColor[2]);
        if (m.baseColorTex != INVALID_TEXTURE_INDEX) tint *= float3(half3(textures[m.baseColorTex].tex.sample(kRtAlphaSampler, texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, uv), level(0)).rgb));
        factor = saturate(factor) * (1.0f - saturate(metallic));
    }
    // Shared with the CSM transmittance pass (F15.1 ticket 15): the entry factor, the Fresnel pass and the signed medium term.
    const TransmissionShadowLn ln = transmissionShadowSurfaceLn(cosine, entry, solid, ior, factor, tint.x, tint.y, tint.z,
        e1.attenuationColor[0], e1.attenuationColor[1], e1.attenuationColor[2], e1.attenuationDistance, distance);
    const float ln0 = ln.r, ln1 = ln.g, ln2 = ln.b;
    payload.lnTransmittance[0] += ln0; payload.lnTransmittance[1] += ln1; payload.lnTransmittance[2] += ln2;
    const TransmissionShadowOpen open = transmissionShadowSurfaceOpen(entry, solid, e1.attenuationColor[0], e1.attenuationColor[1], e1.attenuationColor[2],
                                                                      e1.attenuationDistance);
    payload.openSigma[0] += open.r; payload.openSigma[1] += open.g; payload.openSigma[2] += open.b;
}

// The alpha-masked (alphaCutoff > 0) test shared by both linked entries.
template<typename Payload>
inline bool rtAlphaMaskedTest(uint primitive, float2 bary, float distance, ray_data Payload& payload, const device GPUMaterial& m,
                              const device GPUInstance& instance, const device GPURtMesh* meshes, const device RtTextureHandle* textures,
                              const device GPUVertex* vertices, const device uint* indices,
                              const device GPUMaterialExtRecord* extensions, const device GPUMaterial* materials,
                              GPUVertexColorPtr vertexColors) { // F15 closure (COLOR_0): the cut-out alpha multiplies the vertex colour's alpha
    const device GPURtMesh& mesh = meshes[instance.meshIndex];
    if (primitive >= mesh.indexCount / 3u) return false;
    float colorAlpha = 1.0f;
    if (vertexColors != nullptr) {
        const uint cbase = mesh.indexOffset + 3u * primitive;
        colorAlpha = (vertexColors[mesh.vertexOffset + indices[cbase]] * (1.0f - bary.x - bary.y) + vertexColors[mesh.vertexOffset + indices[cbase + 1u]] * bary.x +
                      vertexColors[mesh.vertexOffset + indices[cbase + 2u]] * bary.y).a;
    }
    // F15.4 (ticket 23): a layer stack's coverage is its own alpha x the blended layer alpha (level 0), tested against the stack's cutoff.
    if ((m.flags & (MATERIAL_FEATURE_LAYERS << MATERIAL_FEATURE_SHIFT)) != 0u && extensions != nullptr && m.extensionIndex != MATERIAL_EXTENSION_INVALID) {
        const uint sbase = mesh.indexOffset + 3u * primitive;
        const device GPUVertex& sv0 = vertices[mesh.vertexOffset + indices[sbase]];
        const device GPUVertex& sv1 = vertices[mesh.vertexOffset + indices[sbase + 1u]];
        const device GPUVertex& sv2 = vertices[mesh.vertexOffset + indices[sbase + 2u]];
        const float2 suv = float2(sv0.u, sv0.v) * (1.0f - bary.x - bary.y) + float2(sv1.u, sv1.v) * bary.x + float2(sv2.u, sv2.v) * bary.y;
        float own = m.baseColor[3];
        if (m.baseColorTex != INVALID_TEXTURE_INDEX)
            own *= float(half(textures[m.baseColorTex].tex.sample(kRtAlphaSampler, texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, suv), level(0)).a));
        own *= layerCoverage<RtTextureHandle, LayerAlphaLevel0>(m, materials, textures, suv, float2(0.0f), float2(0.0f), extensions);
        return own * colorAlpha >= m.alphaCutoff;
    }
    if (m.baseColorTex == INVALID_TEXTURE_INDEX) return m.baseColor[3] * colorAlpha >= m.alphaCutoff;
    const uint base = mesh.indexOffset + 3u * primitive;
    const device GPUVertex& v0 = vertices[mesh.vertexOffset + indices[base]];
    const device GPUVertex& v1 = vertices[mesh.vertexOffset + indices[base + 1u]];
    const device GPUVertex& v2 = vertices[mesh.vertexOffset + indices[base + 2u]];
    // F15.1 (ticket 22): the base colour slot's KHR_texture_transform moves the vertex uvs (affine: the interpolation and the cone LOD
    // follow); a material without one keeps every value as it was.
    const float2 uv0 = texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, float2(v0.u, v0.v)),
                 uv1 = texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, float2(v1.u, v1.v)),
                 uv2 = texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, float2(v2.u, v2.v));
    const float2 uv = uv0 * (1.0f - bary.x - bary.y) + uv1 * bary.x + uv2 * bary.y;
    const auto texture = textures[m.baseColorTex].tex;
    float lod = 0.0f;
    if (payload.type == RT_PROBE_PRIMARY && payload.coneWidth > 0.0f) {
        lod = rtConeLod(payload.coneWidth, distance,
                        rtWorldPoint(instance, rtPosition(v0)), rtWorldPoint(instance, rtPosition(v1)),
                        rtWorldPoint(instance, rtPosition(v2)), uv0, uv1, uv2,
                        uint2(texture.get_width(), texture.get_height()));
    }
    const float alpha = m.baseColor[3] * float(half(texture.sample(kRtAlphaSampler, uv, level(lod)).a)) * colorAlpha;
    return alpha >= m.alphaCutoff;
}

// F16 ticket 18a: the duplicate filter of a blended hit on a RT_PROBE_SHADOW_TRANSMITTED ray, a copy of rtAccumulateTransmittance's
// four filter lines (that function stays byte-identical to F15, so a scene without blended materials keeps the base AIR, gate 18A-BASE-AIR).
// Records (slot, primitive) in the payload's bounded glass list and returns true when the pair was already accounted on this ray and the
// filter is on (the caller then adds nothing).  Used only by rtBlendHit.
inline bool rtBlendSeen(uint primitive, uint slot, ray_data RtPayload& payload, uint transmittanceFlags) {
    bool seen = false;
    for (uint i = 0; i < payload.listCount; ++i) seen |= all(payload.listed[i] == uint2(slot, primitive));
    if (!seen && payload.listCount < kRtTransmitList) payload.listed[payload.listCount++] = uint2(slot, primitive);
    return seen && (transmittanceFlags & RT_TRANSMITTANCE_NO_DEDUP) == 0u;
}

// F16 ticket 18a: the coverage alpha of one hit = base alpha x base-colour texture alpha (the slot's transform; the cone LOD only for a
// primary ray with a cone, level 0 otherwise) x COLOR_0 alpha x layer coverage.  A copy of rtAlphaMaskedTest's arithmetic after its
// primitive test, each comparison with the cutoff removed (the test_rt_blend.cpp scan keeps the two bodies in step); rtAlphaMaskedTest stays
// byte-identical to F15 (gate 18A-BASE-AIR).  Used only by rtBlendHit; the caller has checked primitive < mesh.indexCount / 3.
template<typename Payload>
inline float rtCoverageAlpha(uint primitive, float2 bary, float distance, ray_data Payload& payload, const device GPUMaterial& m,
                             const device GPUInstance& instance, const device GPURtMesh& mesh, const device RtTextureHandle* textures,
                             const device GPUVertex* vertices, const device uint* indices,
                             const device GPUMaterialExtRecord* extensions, const device GPUMaterial* materials,
                             GPUVertexColorPtr vertexColors) {
    float colorAlpha = 1.0f;
    if (vertexColors != nullptr) {
        const uint cbase = mesh.indexOffset + 3u * primitive;
        colorAlpha = (vertexColors[mesh.vertexOffset + indices[cbase]] * (1.0f - bary.x - bary.y) + vertexColors[mesh.vertexOffset + indices[cbase + 1u]] * bary.x +
                      vertexColors[mesh.vertexOffset + indices[cbase + 2u]] * bary.y).a;
    }
    // F15.4 (ticket 23): a layer stack's coverage is its own alpha x the blended layer alpha (level 0), tested against the stack's cutoff.
    if ((m.flags & (MATERIAL_FEATURE_LAYERS << MATERIAL_FEATURE_SHIFT)) != 0u && extensions != nullptr && m.extensionIndex != MATERIAL_EXTENSION_INVALID) {
        const uint sbase = mesh.indexOffset + 3u * primitive;
        const device GPUVertex& sv0 = vertices[mesh.vertexOffset + indices[sbase]];
        const device GPUVertex& sv1 = vertices[mesh.vertexOffset + indices[sbase + 1u]];
        const device GPUVertex& sv2 = vertices[mesh.vertexOffset + indices[sbase + 2u]];
        const float2 suv = float2(sv0.u, sv0.v) * (1.0f - bary.x - bary.y) + float2(sv1.u, sv1.v) * bary.x + float2(sv2.u, sv2.v) * bary.y;
        float own = m.baseColor[3];
        if (m.baseColorTex != INVALID_TEXTURE_INDEX)
            own *= float(half(textures[m.baseColorTex].tex.sample(kRtAlphaSampler, texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, suv), level(0)).a));
        own *= layerCoverage<RtTextureHandle, LayerAlphaLevel0>(m, materials, textures, suv, float2(0.0f), float2(0.0f), extensions);
        return own * colorAlpha;
    }
    if (m.baseColorTex == INVALID_TEXTURE_INDEX) return m.baseColor[3] * colorAlpha;
    const uint base = mesh.indexOffset + 3u * primitive;
    const device GPUVertex& v0 = vertices[mesh.vertexOffset + indices[base]];
    const device GPUVertex& v1 = vertices[mesh.vertexOffset + indices[base + 1u]];
    const device GPUVertex& v2 = vertices[mesh.vertexOffset + indices[base + 2u]];
    // F15.1 (ticket 22): the base colour slot's KHR_texture_transform moves the vertex uvs (affine: the interpolation and the cone LOD
    // follow); a material without one keeps every value as it was.
    const float2 uv0 = texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, float2(v0.u, v0.v)),
                 uv1 = texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, float2(v1.u, v1.v)),
                 uv2 = texXfSlotUv(extensions, m.flags, m.textureTransformIndex, TT_SLOT_BASE_COLOR, float2(v2.u, v2.v));
    const float2 uv = uv0 * (1.0f - bary.x - bary.y) + uv1 * bary.x + uv2 * bary.y;
    const auto texture = textures[m.baseColorTex].tex;
    float lod = 0.0f;
    if (payload.type == RT_PROBE_PRIMARY && payload.coneWidth > 0.0f) {
        lod = rtConeLod(payload.coneWidth, distance,
                        rtWorldPoint(instance, rtPosition(v0)), rtWorldPoint(instance, rtPosition(v1)),
                        rtWorldPoint(instance, rtPosition(v2)), uv0, uv1, uv2,
                        uint2(texture.get_width(), texture.get_height()));
    }
    const float alpha = m.baseColor[3] * float(half(texture.sample(kRtAlphaSampler, uv, level(lod)).a)) * colorAlpha;
    return alpha;
}

// F16 ticket 18a (decision 10): a hit on an instance whose material has MATERIAL_FLAG_BLEND, decided before every other rule (a blended AND
// transmissive material is blended only: coverage, never the glass transmittance).  A RT_PROBE_SHADOW_TRANSMITTED ray accumulates the
// coverage ln(1 - a) into the three channels (the duplicate filter of glass included) and continues; a <= 0 adds nothing (exactly), a >= 1 is
// a blocker.  Every other ray type rejects the hit: the surface does not exist for it.  The SHD-1 control RT_TRANSMITTANCE_BLEND_OPAQUE
// (--debug-transparency-corrupt caster-opaque) accepts the hit for every ray type.  Never counts an opaque alpha test.
inline bool rtBlendHit(uint primitive, uint slot, float2 bary, float distance, ray_data RtPayload& payload, const device GPUMaterial& m,
                       const device GPUInstance& instance, const device GPURtMesh* meshes, const device RtTextureHandle* textures,
                       const device GPUVertex* vertices, const device uint* indices, const device GPUMaterialExtRecord* extensions,
                       const device GPUMaterial* materials, constant GPURtParams& params) {
    if ((params.transmittanceFlags & RT_TRANSMITTANCE_BLEND_OPAQUE) != 0u) return true;
    if (payload.type != RT_PROBE_SHADOW_TRANSMITTED) return false;
    const device GPURtMesh& mesh = meshes[instance.meshIndex];
    if (primitive >= mesh.indexCount / 3u) return false;
    const float a = rtCoverageAlpha(primitive, bary, distance, payload, m, instance, mesh, textures, vertices, indices, extensions, materials,
                                    params.vertexColors);
    if (a >= 1.0f) return true;
    if (!(a > 0.0f)) return false;
    if (rtBlendSeen(primitive, slot, payload, params.transmittanceFlags)) return false;
    const float ln = log(max(1.0f - a, 1e-6f));
    payload.lnTransmittance[0] += ln; payload.lnTransmittance[1] += ln; payload.lnTransmittance[2] += ln;
    return false;
}

[[intersection(triangle, triangle_data, instancing)]]
bool rt_alpha_generic(uint primitive [[primitive_id]], uint slot [[user_instance_id]],
                       float2 bary [[barycentric_coord]], float distance [[distance]],
                       ray_data RtPayload& payload [[payload]],
                       const device GPUMaterial* materials [[buffer(0)]],
                       const device RtTextureHandle* textures [[buffer(1)]],
                       const device GPUVertex* vertices [[buffer(2)]],
                       const device uint* indices [[buffer(3)]],
                       const device GPUInstance* instances [[buffer(4)]],
                       const device GPURtMesh* meshes [[buffer(5)]],
                       constant GPURtParams& params [[buffer(6)]],
                       const device GPUMaterialExtRecord* extensions [[buffer(7)]]) {
    ++payload.alphaTests;
    if (slot >= params.slotCount) return false;
    const device GPUInstance& instance = instances[slot];
    if (instance.meshIndex >= params.meshCount || instance.materialIndex >= params.materialCount) return false;
    const device GPUMaterial& m = materials[instance.materialIndex];
    // F16 ticket 18a (decision 10): the blended rule comes first (rtBlendHit).  The marked line is the only statement of the branch.
    if ((m.flags & MATERIAL_FLAG_BLEND) != 0u) return rtBlendHit(primitive, slot, bary, distance, payload, m, instance, meshes, textures, vertices, indices, extensions, materials, params); // 18A-BRANCH
    // F15.1 (ticket 14): a transmissive instance is non-opaque only so that transmittance rays see it.
    const bool transmissive = (m.flags & (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT)) != 0u &&
                              m.extensionIndex != MATERIAL_EXTENSION_INVALID;
    if (m.alphaCutoff <= 0.0f) {
        if (transmissive && payload.type == RT_PROBE_SHADOW_TRANSMITTED) {
            const device GPURtMesh& mesh = meshes[instance.meshIndex];
            if (primitive < mesh.indexCount / 3u) {
                rtAccumulateTransmittance(primitive, slot, bary, distance, payload, m, instance, mesh, textures, vertices, indices, extensions,
                                          params.transmittanceFlags);
                // The spike's control: a duplicated invocation of the same triangle (hardware does not produce one on the M5 Max, see the opt log).
                if ((params.transmittanceFlags & RT_TRANSMITTANCE_INJECT_DUPLICATE) != 0u)
                    rtAccumulateTransmittance(primitive, slot, bary, distance, payload, m, instance, mesh, textures, vertices, indices, extensions,
                                              params.transmittanceFlags);
            }
            return false;
        }
        // Must stay zero: opaque instances have the hardware Opaque option (a transmissive instance is the declared exception).
        if (!transmissive) ++payload.opaqueAlphaTests;
        return true;
    }
    // F15.1 (ticket 14 closure): a transmissive AND alpha-masked material.  A texel below the cutoff does not exist for the transmittance ray
    // (rejected, the ray continues untouched); a texel at or above it is a glass surface like any other (its transmittance accumulates and the
    // ray continues): it is NOT an opaque blocker.  Every other ray type keeps the accepted-hit rule.
    if (transmissive && payload.type == RT_PROBE_SHADOW_TRANSMITTED) {
        if (rtAlphaMaskedTest(primitive, bary, distance, payload, m, instance, meshes, textures, vertices, indices, extensions, materials, params.vertexColors)) {
            rtAccumulateTransmittance(primitive, slot, bary, distance, payload, m, instance, meshes[instance.meshIndex], textures, vertices, indices,
                                      extensions, params.transmittanceFlags);
        }
        return false;
    }
    return rtAlphaMaskedTest(primitive, bary, distance, payload, m, instance, meshes, textures, vertices, indices, extensions, materials, params.vertexColors);
}

// F15 ticket 24: the entry of every pipeline that never traces a RT_PROBE_SHADOW_TRANSMITTED ray.  The payload is the 16-byte
// RtPayloadLite and a transmissive instance behaves as for any non-transmittance ray of rt_alpha_generic (an accepted hit).
[[intersection(triangle, triangle_data, instancing)]]
bool rt_alpha_lite(uint primitive [[primitive_id]], uint slot [[user_instance_id]],
                    float2 bary [[barycentric_coord]], float distance [[distance]],
                    ray_data RtPayloadLite& payload [[payload]],
                    const device GPUMaterial* materials [[buffer(0)]],
                    const device RtTextureHandle* textures [[buffer(1)]],
                    const device GPUVertex* vertices [[buffer(2)]],
                    const device uint* indices [[buffer(3)]],
                    const device GPUInstance* instances [[buffer(4)]],
                    const device GPURtMesh* meshes [[buffer(5)]],
                    constant GPURtParams& params [[buffer(6)]],
                    const device GPUMaterialExtRecord* extensions [[buffer(7)]]) { // F15.1 (ticket 22): the IFT binds it for every table
    ++payload.alphaTests;
    if (slot >= params.slotCount) return false;
    const device GPUInstance& instance = instances[slot];
    if (instance.meshIndex >= params.meshCount || instance.materialIndex >= params.materialCount) return false;
    const device GPUMaterial& m = materials[instance.materialIndex];
    // F16 ticket 18a (decision 10): a blended hit does not exist for the lite rays (AO, froxel fog, the lite sun kernel and walk, base RT
    // reflections); the SHD-1 control RT_TRANSMITTANCE_BLEND_OPAQUE makes it a blocker.  The marked line is the only statement of the branch.
    if ((m.flags & MATERIAL_FLAG_BLEND) != 0u) return (params.transmittanceFlags & RT_TRANSMITTANCE_BLEND_OPAQUE) != 0u; // 18A-BRANCH
    if (m.alphaCutoff <= 0.0f) {
        const bool transmissive = (m.flags & (MATERIAL_FEATURE_TRANSMISSION << MATERIAL_FEATURE_SHIFT)) != 0u &&
                                  m.extensionIndex != MATERIAL_EXTENSION_INVALID;
        if (!transmissive) ++payload.opaqueAlphaTests;
        return true;
    }
    return rtAlphaMaskedTest(primitive, bary, distance, payload, m, instance, meshes, textures, vertices, indices, extensions, materials, params.vertexColors);
}
