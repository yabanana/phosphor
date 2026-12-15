// F16 ticket 02: frozen GPU layouts, flags, argument tables and the function-constant budget.
// Red step: checks on symbols that exist before the ticket and fail on the base.
#include "pipeline/pipeline_desc.h"
#include "renderer/gpu_types.h"

#include <doctest/doctest.h>

#include <stdexcept>

using namespace phosphor;
using namespace phosphor::pipe;

TEST_CASE("f16 02: the function-constant budget is 12") {
    CHECK(MAX_FUNCTION_CONSTANTS == 12);
}

TEST_CASE("f16 02: twelve constants are accepted, the thirteenth throws") {
    PipelineDesc desc;
    for (u16 i = 0; i < 12; ++i) desc.constant(i, ConstantType::UInt, i);
    CHECK(desc.constantCount == 12);
    CHECK_THROWS_AS(desc.constant(12, ConstantType::UInt, 12), std::logic_error);
    CHECK(desc.constantCount == 12);
}

TEST_CASE("f16 02: the grown structs have their frozen sizes") {
    CHECK(sizeof(FrameConstants) == 200);
    CHECK(sizeof(GPUMeshletCullParams) == 288);
}

// ---------------------------------------------------------------------------------------------------------------------
// Green step: every size and every offset of the frozen layouts, the flags and constants, the argument tables.
// ---------------------------------------------------------------------------------------------------------------------
#include "pipeline/forward_variants.generated.h"
#include "renderer/f16_names.h"
#include "renderer/meshlet_layout.h"
#include "renderer/oit_layout.h"
#include "renderer/transparency_bindings.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool allDistinct(std::vector<u32> v) {
    std::sort(v.begin(), v.end());
    return std::adjacent_find(v.begin(), v.end()) == v.end();
}

bool isSingleBit(u32 v) { return v != 0 && (v & (v - 1)) == 0; }

} // namespace

TEST_CASE("f16 02: sizes of the F16 layouts") {
    CHECK(sizeof(GPUParticle) == 48);
    CHECK(sizeof(GPUParticleLit) == 16);
    CHECK(sizeof(GPUEmitter) == 208);
    CHECK(sizeof(GPUParticleParams) == 256);
    CHECK(sizeof(GPUParticleDrawRange) == 16);
    CHECK(sizeof(GPUDecal) == 128);
    CHECK(sizeof(GPUDecalFrame) == 80);
    CHECK(sizeof(GPUOpaquePyramidParams) == 32);
    CHECK(sizeof(GPUTransparencyParams) == 144);
    CHECK(sizeof(GPUTransparentCounters) == 32);
    CHECK(sizeof(OitBlendingArray) == 48);
    // Unchanged records (decision 13).
    CHECK(sizeof(GPUMaterial) == 80);
    CHECK(sizeof(GPUMaterialExt1) == 80);
    CHECK(sizeof(GPUDISurface) == 96);
}

TEST_CASE("f16 02: GPUParticle offsets") {
    CHECK(offsetof(GPUParticle, position) == 0);
    CHECK(offsetof(GPUParticle, age) == 12);
    CHECK(offsetof(GPUParticle, velocity) == 16);
    CHECK(offsetof(GPUParticle, lifetime) == 28);
    CHECK(offsetof(GPUParticle, birthIndex) == 32);
    CHECK(offsetof(GPUParticle, emitter) == 36);
    CHECK(offsetof(GPUParticle, size) == 40);
    CHECK(offsetof(GPUParticle, flags) == 44);
    CHECK(offsetof(GPUParticleLit, light) == 0);
    CHECK(offsetof(GPUParticleLit, sunVisibility) == 12);
}

TEST_CASE("f16 02: GPUEmitter offsets") {
    CHECK(offsetof(GPUEmitter, localToWorld) == 0);
    CHECK(offsetof(GPUEmitter, shapeExtent) == 64);
    CHECK(offsetof(GPUEmitter, shape) == 76);
    CHECK(offsetof(GPUEmitter, velocity) == 80);
    CHECK(offsetof(GPUEmitter, spreadAngle) == 92);
    CHECK(offsetof(GPUEmitter, lifetimeMin) == 96);
    CHECK(offsetof(GPUEmitter, lifetimeMax) == 100);
    CHECK(offsetof(GPUEmitter, gravityScale) == 104);
    CHECK(offsetof(GPUEmitter, drag) == 108);
    CHECK(offsetof(GPUEmitter, sizeStart) == 112);
    CHECK(offsetof(GPUEmitter, sizeEnd) == 116);
    CHECK(offsetof(GPUEmitter, restitution) == 120);
    CHECK(offsetof(GPUEmitter, collisionThickness) == 124);
    CHECK(offsetof(GPUEmitter, colorStart) == 128);
    CHECK(offsetof(GPUEmitter, colorEnd) == 144);
    CHECK(offsetof(GPUEmitter, emissiveStrength) == 160);
    CHECK(offsetof(GPUEmitter, speedJitter) == 164);
    CHECK(offsetof(GPUEmitter, sizeJitter) == 168);
    CHECK(offsetof(GPUEmitter, softDistance) == 172);
    CHECK(offsetof(GPUEmitter, seed) == 176);
    CHECK(offsetof(GPUEmitter, generation) == 180);
    CHECK(offsetof(GPUEmitter, flags) == 184);
    CHECK(offsetof(GPUEmitter, spawnCount) == 188);
    CHECK(offsetof(GPUEmitter, firstBirthIndex) == 192);
    CHECK(offsetof(GPUEmitter, reserved0) == 196);
    CHECK(offsetof(GPUEmitter, spawnFirst) == 200);
    CHECK(offsetof(GPUEmitter, sinSpread) == 204);
}

TEST_CASE("f16 02: GPUParticleParams and GPUParticleDrawRange offsets") {
    CHECK(offsetof(GPUParticleParams, viewProjection) == 0);
    CHECK(offsetof(GPUParticleParams, viewRow) == 64);
    CHECK(offsetof(GPUParticleParams, gravity) == 80);
    CHECK(offsetof(GPUParticleParams, dt) == 92);
    CHECK(offsetof(GPUParticleParams, sunDirection) == 96);
    CHECK(offsetof(GPUParticleParams, nearPlane) == 108);
    CHECK(offsetof(GPUParticleParams, sunIrradiance) == 112);
    CHECK(offsetof(GPUParticleParams, time) == 124);
    CHECK(offsetof(GPUParticleParams, environment) == 128);
    CHECK(offsetof(GPUParticleParams, capacity) == 140);
    CHECK(offsetof(GPUParticleParams, emitterCount) == 144);
    CHECK(offsetof(GPUParticleParams, totalSpawn) == 148);
    CHECK(offsetof(GPUParticleParams, aliveSource) == 152);
    CHECK(offsetof(GPUParticleParams, flags) == 156);
    CHECK(offsetof(GPUParticleParams, depthWidth) == 160);
    CHECK(offsetof(GPUParticleParams, depthHeight) == 164);
    CHECK(offsetof(GPUParticleParams, sortSlices) == 168);
    CHECK(offsetof(GPUParticleParams, corrupt) == 172);
    CHECK(offsetof(GPUParticleParams, sortNear) == 176);
    CHECK(offsetof(GPUParticleParams, sortFar) == 180);
    CHECK(offsetof(GPUParticleParams, frameIndex) == 184);
    CHECK(offsetof(GPUParticleParams, reserved) == 188);
    CHECK(offsetof(GPUParticleParams, inverseViewProjection) == 192);

    CHECK(offsetof(GPUParticleDrawRange, base) == 0);
    CHECK(offsetof(GPUParticleDrawRange, count) == 4);
    CHECK(offsetof(GPUParticleDrawRange, alive) == 8);
    CHECK(offsetof(GPUParticleDrawRange, reserved) == 12);
}

TEST_CASE("f16 02: GPUDecal and GPUDecalFrame offsets") {
    CHECK(offsetof(GPUDecal, worldToDecal) == 0);
    CHECK(offsetof(GPUDecal, baseColor) == 48);
    CHECK(offsetof(GPUDecal, emissive) == 64);
    CHECK(offsetof(GPUDecal, opacity) == 76);
    CHECK(offsetof(GPUDecal, normalScale) == 80);
    CHECK(offsetof(GPUDecal, roughness) == 84);
    CHECK(offsetof(GPUDecal, metallic) == 88);
    CHECK(offsetof(GPUDecal, occlusion) == 92);
    CHECK(offsetof(GPUDecal, reserved) == 96);
    CHECK(offsetof(GPUDecal, baseColorTex) == 104);
    CHECK(offsetof(GPUDecal, normalTex) == 108);
    CHECK(offsetof(GPUDecal, ormTex) == 112);
    CHECK(offsetof(GPUDecal, emissiveTex) == 116);
    CHECK(offsetof(GPUDecal, flags) == 120);
    CHECK(offsetof(GPUDecal, instanceSlot) == 124);

    CHECK(offsetof(GPUDecalFrame, decals) == 0);
    CHECK(offsetof(GPUDecalFrame, tileMasks) == 8);
    CHECK(offsetof(GPUDecalFrame, count) == 16);
    CHECK(offsetof(GPUDecalFrame, tilesX) == 20);
    CHECK(offsetof(GPUDecalFrame, tilesY) == 24);
    CHECK(offsetof(GPUDecalFrame, flags) == 28);
    CHECK(offsetof(GPUDecalFrame, rayDx) == 32);
    CHECK(offsetof(GPUDecalFrame, mipScale) == 44);
    CHECK(offsetof(GPUDecalFrame, rayDy) == 48);
    CHECK(offsetof(GPUDecalFrame, width) == 60);
    CHECK(offsetof(GPUDecalFrame, ray00) == 64);
    CHECK(offsetof(GPUDecalFrame, height) == 76);
}

TEST_CASE("f16 02: GPUOpaquePyramidParams, GPUTransparencyParams, GPUTransparentCounters offsets") {
    CHECK(offsetof(GPUOpaquePyramidParams, srcSize) == 0);
    CHECK(offsetof(GPUOpaquePyramidParams, dstSize) == 8);
    CHECK(offsetof(GPUOpaquePyramidParams, dstLevel) == 16);
    CHECK(offsetof(GPUOpaquePyramidParams, levels) == 20);
    CHECK(offsetof(GPUOpaquePyramidParams, corrupt) == 24);
    CHECK(offsetof(GPUOpaquePyramidParams, pad) == 28);

    CHECK(offsetof(GPUTransparencyParams, inverseViewProjection) == 0);
    CHECK(offsetof(GPUTransparencyParams, width) == 64);
    CHECK(offsetof(GPUTransparencyParams, height) == 68);
    CHECK(offsetof(GPUTransparencyParams, regionWidth) == 72);
    CHECK(offsetof(GPUTransparencyParams, regionHeight) == 76);
    CHECK(offsetof(GPUTransparencyParams, flags) == 80);
    CHECK(offsetof(GPUTransparencyParams, lightLimit) == 84);
    CHECK(offsetof(GPUTransparencyParams, sunIndex) == 88);
    CHECK(offsetof(GPUTransparencyParams, debugMode) == 92);
    CHECK(offsetof(GPUTransparencyParams, environment) == 96);
    CHECK(offsetof(GPUTransparencyParams, reactiveLimit) == 108);
    CHECK(offsetof(GPUTransparencyParams, pyramidLevels) == 112);
    CHECK(offsetof(GPUTransparencyParams, candidateCapacity) == 116);
    CHECK(offsetof(GPUTransparencyParams, particleCapacity) == 120);
    CHECK(offsetof(GPUTransparencyParams, rows) == 124);
    CHECK(offsetof(GPUTransparencyParams, sunAngularRadius) == 128);
    CHECK(offsetof(GPUTransparencyParams, corrupt) == 132);
    CHECK(offsetof(GPUTransparencyParams, skewIterations) == 136);
    CHECK(offsetof(GPUTransparencyParams, mipBias) == 140); // F16.43: the former reserved word

    CHECK(offsetof(GPUTransparentCounters, candidates) == 0);
    CHECK(offsetof(GPUTransparentCounters, overflow) == 4);
    CHECK(offsetof(GPUTransparentCounters, trianglesDrawn) == 8);
    CHECK(offsetof(GPUTransparentCounters, trianglesCapped) == 12);
    CHECK(offsetof(GPUTransparentCounters, instancesCapped) == 16);
    CHECK(offsetof(GPUTransparentCounters, unsortedRegions) == 20);
    CHECK(offsetof(GPUTransparentCounters, orderShortfall) == 24); // F16 closure (OIT5, review R1)
    CHECK(offsetof(GPUTransparentCounters, reserved) == 28);
}

TEST_CASE("f16 02: OitBlendingArray members") {
    CHECK(offsetof(OitBlendingArray, c0) == 0);
    CHECK(offsetof(OitBlendingArray, c1) == 8);
    CHECK(offsetof(OitBlendingArray, c2) == 16);
    CHECK(offsetof(OitBlendingArray, c3) == 24);
    CHECK(offsetof(OitBlendingArray, z0) == 32);
    CHECK(offsetof(OitBlendingArray, z1) == 36);
    CHECK(offsetof(OitBlendingArray, z2) == 40);
    CHECK(offsetof(OitBlendingArray, z3) == 44);
    CHECK(OIT_ROWS == 4);
    CHECK(OIT_TILE_WIDTH == 32);
    CHECK(OIT_TILE_HEIGHT == 16);
    CHECK(OIT_EXPLICIT_BYTES == sizeof(OitBlendingArray));
    CHECK(OIT_ACCUMULATION_BYTES == 8);
    CHECK(OIT_SAMPLE_BYTES == 56);
    CHECK(IMAGEBLOCK_SAMPLE_LIMIT == 64);
    CHECK(IMAGEBLOCK_TILE_MEMORY_LIMIT == 32768);
}

TEST_CASE("f16 02: grown structs keep every earlier offset") {
    CHECK(offsetof(FrameConstants, viewProjection) == 0);
    CHECK(offsetof(FrameConstants, view) == 64);
    CHECK(offsetof(FrameConstants, cameraPosition) == 128);
    CHECK(offsetof(FrameConstants, lightCount) == 144);
    CHECK(offsetof(FrameConstants, debugMode) == 148);
    CHECK(offsetof(FrameConstants, exposure) == 152);
    CHECK(offsetof(FrameConstants, frameIndex) == 156);
    CHECK(offsetof(FrameConstants, dfgTable) == 160);
    CHECK(offsetof(FrameConstants, materialExtensions) == 168);
    CHECK(offsetof(FrameConstants, sheenTable) == 176);
    CHECK(offsetof(FrameConstants, vertexColors) == 184);
    CHECK(offsetof(FrameConstants, decalFrame) == 192);

    CHECK(offsetof(GPUMeshletCullParams, viewProj) == 0);
    CHECK(offsetof(GPUMeshletCullParams, prevViewProj) == 64);
    CHECK(offsetof(GPUMeshletCullParams, planes) == 128);
    CHECK(offsetof(GPUMeshletCullParams, cameraPosition) == 208);
    CHECK(offsetof(GPUMeshletCullParams, nearPlane) == 220);
    CHECK(offsetof(GPUMeshletCullParams, viewport) == 224);
    CHECK(offsetof(GPUMeshletCullParams, hizSize) == 232);
    CHECK(offsetof(GPUMeshletCullParams, hizLevels) == 240);
    CHECK(offsetof(GPUMeshletCullParams, flags) == 244);
    CHECK(offsetof(GPUMeshletCullParams, slotCount) == 248);
    CHECK(offsetof(GPUMeshletCullParams, groupCount) == 252);
    CHECK(offsetof(GPUMeshletCullParams, candidateCapacity) == 256);
    CHECK(offsetof(GPUMeshletCullParams, candidateGroups) == 260);
    CHECK(offsetof(GPUMeshletCullParams, minPixels) == 264);
    CHECK(offsetof(GPUMeshletCullParams, corruptId) == 268);
    CHECK(offsetof(GPUMeshletCullParams, transparentTriangleBudget) == 272);
    CHECK(offsetof(GPUMeshletCullParams, transparentOrderCommands) == 276); // F16 closure (OIT5, review R1)
    CHECK(offsetof(GPUMeshletCullParams, reserved) == 280);
}

TEST_CASE("f16 02: GPUMaterialExt1 keeps 80 bytes and gains dispersion at 68") {
    CHECK(sizeof(GPUMaterialExt1) == 80);
    CHECK(offsetof(GPUMaterialExt1, anisotropyStrength) == 0);
    CHECK(offsetof(GPUMaterialExt1, anisotropyRotation) == 4);
    CHECK(offsetof(GPUMaterialExt1, anisotropyTex) == 8);
    CHECK(offsetof(GPUMaterialExt1, iridescenceFactor) == 12);
    CHECK(offsetof(GPUMaterialExt1, iridescenceIor) == 16);
    CHECK(offsetof(GPUMaterialExt1, iridescenceThicknessMin) == 20);
    CHECK(offsetof(GPUMaterialExt1, iridescenceThicknessMax) == 24);
    CHECK(offsetof(GPUMaterialExt1, iridescenceFactorTex) == 28);
    CHECK(offsetof(GPUMaterialExt1, iridescenceThicknessTex) == 32);
    CHECK(offsetof(GPUMaterialExt1, transmissionFactor) == 36);
    CHECK(offsetof(GPUMaterialExt1, transmissionTex) == 40);
    CHECK(offsetof(GPUMaterialExt1, volumeThickness) == 44);
    CHECK(offsetof(GPUMaterialExt1, volumeThicknessTex) == 48);
    CHECK(offsetof(GPUMaterialExt1, attenuationColor) == 52);
    CHECK(offsetof(GPUMaterialExt1, attenuationDistance) == 64);
    CHECK(offsetof(GPUMaterialExt1, dispersion) == 68);
    CHECK(offsetof(GPUMaterialExt1, pad) == 72);
}

TEST_CASE("f16 02: material flags, feature markers") {
    const u32 flags[] = {MATERIAL_FLAG_DOUBLE_SIDED, MATERIAL_FLAG_TEXTURE_TRANSFORM, MATERIAL_FLAG_UNLIT,
                         MATERIAL_FLAG_LAYER_TRANSFORM, MATERIAL_FLAG_BLEND, MATERIAL_FLAG_SCENE_THICKNESS};
    CHECK(MATERIAL_FLAG_BLEND == (1u << 4));
    CHECK(MATERIAL_FLAG_SCENE_THICKNESS == (1u << 5));
    u32 all = 0;
    for (const u32 f : flags) {
        CHECK(isSingleBit(f));
        CHECK(f < (1u << MATERIAL_FEATURE_SHIFT));
        CHECK((all & f) == 0);
        all |= f;
    }
    CHECK(all == 0x3Fu);
    CHECK(FEATURE_UNION_DECALS == (1u << 29));
    CHECK((FEATURE_UNION_DECALS & MATERIAL_FEATURES_ALL) == 0);
    CHECK(FEATURE_UNION_DECALS != FEATURE_UNION_TEXTURE_TRANSFORM);
    CHECK(FEATURE_UNION_DECALS != FEATURE_UNION_VERTEX_COLOR);
}

TEST_CASE("f16 02: TRANSPARENCY and DECALS constant bits") {
    const u32 t[] = {TRANSPARENCY_BLEND, TRANSPARENCY_RASTER_TRANSPORT, TRANSPARENCY_ROUTE_TRANSMISSIVE, TRANSPARENCY_FRAGMENT};
    CHECK(TRANSPARENCY_BLEND == 1);
    CHECK(TRANSPARENCY_RASTER_TRANSPORT == 2);
    CHECK(TRANSPARENCY_ROUTE_TRANSMISSIVE == 4);
    CHECK(TRANSPARENCY_FRAGMENT == 8);
    u32 all = 0;
    for (const u32 b : t) {
        CHECK(isSingleBit(b));
        CHECK(b < 16u);
        CHECK((all & b) == 0);
        all |= b;
    }
    const u32 d[] = {DECALS_APPLY, DECALS_DEBUG_NORMAL_LERP, DECALS_DEBUG_QUAD_DERIVATIVES, DECALS_DEBUG_EMISSION_GUIDE};
    CHECK(DECALS_APPLY == 1);
    CHECK(DECALS_DEBUG_NORMAL_LERP == (1u << 8));
    CHECK(DECALS_DEBUG_QUAD_DERIVATIVES == (1u << 9));
    CHECK(DECALS_DEBUG_EMISSION_GUIDE == (1u << 10));
    CHECK(allDistinct({d[0], d[1], d[2], d[3]}));
    CHECK((DECALS_DEBUG_NORMAL_LERP & 1u) == 0);
    CHECK((DECALS_DEBUG_QUAD_DERIVATIVES & 1u) == 0);
    CHECK((DECALS_DEBUG_EMISSION_GUIDE & 1u) == 0);
}

TEST_CASE("f16 02: reserved function constant indices") {
    CHECK(pipe::forward::gen::kTransparencyConstantIndex == 28);
    CHECK(pipe::forward::gen::kDecalsConstantIndex == 29);
    CHECK(pipe::forward::gen::kSaltConstantIndex == 31);
}

TEST_CASE("f16 02: corruption constants are distinct and equal ticket 03's table") {
    const std::vector<u32> rt = {RT_CORRUPT_NONE, RT_CORRUPT_TRANSFORM, RT_CORRUPT_MASK, RT_CORRUPT_BLAS, RT_CORRUPT_BLEND_OPAQUE};
    CHECK(allDistinct(rt));
    CHECK(RT_CORRUPT_BLEND_OPAQUE == 4u);
    CHECK(*std::max_element(rt.begin(), rt.end()) == 4u);

    const std::vector<u32> shadow = {SHADOW_CORRUPT_NONE,   SHADOW_CORRUPT_BIAS,  SHADOW_CORRUPT_CASTER,
                                     SHADOW_CORRUPT_HISTORY, SHADOW_CORRUPT_CACHE, SHADOW_CORRUPT_BLEND_DEPTH};
    CHECK(allDistinct(shadow));
    CHECK(SHADOW_CORRUPT_BLEND_DEPTH == 5u);
    // Negative control: 18b's original proposal (3) collides with SHADOW_CORRUPT_HISTORY.
    CHECK_FALSE(allDistinct({SHADOW_CORRUPT_NONE, SHADOW_CORRUPT_BIAS, SHADOW_CORRUPT_CASTER, SHADOW_CORRUPT_HISTORY,
                             SHADOW_CORRUPT_CACHE, 3u}));

    const u32 trans[] = {RT_TRANSMITTANCE_NO_DEDUP, RT_TRANSMITTANCE_INJECT_DUPLICATE, RT_TRANSMITTANCE_BLEND_OPAQUE};
    CHECK(RT_TRANSMITTANCE_BLEND_OPAQUE == (1u << 2));
    CHECK(allDistinct({trans[0], trans[1], trans[2]}));
    for (const u32 b : trans) CHECK(isSingleBit(b));

    const std::vector<u32> tc = {TRANSPARENCY_CORRUPT_NONE,           TRANSPARENCY_CORRUPT_UNSORTED,        TRANSPARENCY_CORRUPT_OVERFLOW_OPAQUE,
                                 TRANSPARENCY_CORRUPT_SUN,            TRANSPARENCY_CORRUPT_VISIBILITY,      TRANSPARENCY_CORRUPT_GI_NORMAL,
                                 TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH, TRANSPARENCY_CORRUPT_CASTER_OPAQUE, TRANSPARENCY_CORRUPT_TLAS_OPAQUE,
                                 TRANSPARENCY_CORRUPT_CULL_MIRRORED,  TRANSPARENCY_CORRUPT_LAG,             TRANSPARENCY_CORRUPT_REACTIVE_OFF,
                                 TRANSPARENCY_CORRUPT_REACTIVE_LIMIT_1, TRANSPARENCY_CORRUPT_ALWAYS_PRESENT, TRANSPARENCY_CORRUPT_BLEND_GATE_OFF,
                                 TRANSPARENCY_CORRUPT_TT_GRADIENT,    TRANSPARENCY_CORRUPT_LAG_NO_RESET,
                                 TRANSPARENCY_CORRUPT_FOOTPRINT_LIT,  // F16.43 decision C
                                 TRANSPARENCY_CORRUPT_STACK_RASTER,   // F16.43 (G43b review item 1)
                                 TRANSPARENCY_CORRUPT_NO_FULL_TWINS}; // F16 R7 closing review (host only)
    CHECK(allDistinct(tc));
    for (u32 i = 0; i < tc.size(); ++i) CHECK(tc[i] == i); // 0..19 in the order of ticket 03's parser table

    const std::vector<u32> pc = {PARTICLE_CORRUPT_NONE, PARTICLE_CORRUPT_ORDER, PARTICLE_CORRUPT_SEED,
                                 PARTICLE_CORRUPT_DROP, PARTICLE_CORRUPT_SKIP_GROUP, PARTICLE_CORRUPT_RESEED};
    CHECK(allDistinct(pc));
    for (u32 i = 0; i < pc.size(); ++i) CHECK(pc[i] == i);

    CHECK(OPAQUE_PYRAMID_CORRUPT_NONE == 0);
    CHECK(OPAQUE_PYRAMID_CORRUPT_BOX == 1);
}

TEST_CASE("f16 02: flag and shared constants of the F16 section") {
    CHECK(MESHLET_CULL_TRANSPARENT_UNSORTED == (1u << 7));
    CHECK(allDistinct({MESHLET_CULL_FRUSTUM, MESHLET_CULL_CONE, MESHLET_CULL_OCCLUSION, MESHLET_CULL_HISTORY_VALID, MESHLET_CULL_DEBUG_ALL,
                       MESHLET_CULL_SIZE, MESHLET_CULL_RECORD, MESHLET_CULL_TRANSPARENT_UNSORTED}));

    CHECK(PARTICLE_FLAG_DEAD == 1);
    CHECK(PARTICLE_FLAG_BOUNCED == 2);
    CHECK(EMITTER_SHAPE_POINT == 0);
    CHECK(EMITTER_SHAPE_SPHERE == 1);
    CHECK(EMITTER_SHAPE_BOX == 2);
    CHECK(EMITTER_SHAPE_DISC == 3);
    CHECK(EMITTER_FLAG_ADDITIVE == 1);
    CHECK(EMITTER_FLAG_COLLIDE_DEPTH == 2);
    CHECK(EMITTER_FLAG_LIT == 4);
    CHECK(EMITTER_FLAG_VALID == 8);
    CHECK(PARTICLE_PARAM_SORT == 1);
    CHECK(PARTICLE_PARAM_COLLIDE == 2);
    CHECK(PARTICLE_PARAM_SUN_RT == 4);
    CHECK(PARTICLE_PARAM_GI == 8);
    CHECK(DECAL_CHANNEL_BASE_COLOR == 1);
    CHECK(DECAL_CHANNEL_NORMAL == 2);
    CHECK(DECAL_CHANNEL_ROUGHNESS == 4);
    CHECK(DECAL_CHANNEL_METALLIC == 8);
    CHECK(DECAL_CHANNEL_OCCLUSION == 16);
    CHECK(DECAL_CHANNEL_EMISSION == 32);
    CHECK(DECAL_FLAG_ATTACHED == 256);
    CHECK(TRANSPARENCY_PARAM_SUN_RT == 1);
    CHECK(TRANSPARENCY_PARAM_SUN_CSM == 2);
    CHECK(TRANSPARENCY_PARAM_GI == 4);
    CHECK(TRANSPARENCY_PARAM_FOG == 8);
    CHECK(TRANSPARENCY_PARAM_REACTIVE == 16);
    CHECK(TRANSPARENCY_PARAM_INDEXED == 32);
    CHECK(TRANSPARENCY_PARAM_PARTICLE_SORT == 64);
    CHECK(TRANSPARENCY_PARAM_PHYSICAL_GI == 128);

    CHECK(DECAL_TILE == 16);
    CHECK(DECAL_MASK_WORDS == 2);
    CHECK(PARTICLE_GROUP == 32);
    CHECK(PARTICLE_SORT_SLICES == 1024u);
    CHECK(TRANSPARENT_TRIANGLE_CAP == 4194304u);
    CHECK(PARTICLE_TRIANGLES_PER_PARTICLE == 2);
    CHECK(DECAL_MAX == 64);
    CHECK(PARTICLE_CAPACITY_DEFAULT == 65536);
    CHECK(PARTICLE_CAPACITY_MAX == 1048576);
    CHECK(PARTICLE_EMITTER_SLOTS == 65536);
    CHECK(TRANSPARENT_LIGHT_LIMIT == 8);
    CHECK(TRANSPARENCY_REACTIVE_LIMIT == 0.9f);
    CHECK(PARTICLE_REST_TOLERANCE == 0.001f);
}

TEST_CASE("f16 02: candidate-kernel slots") {
    const std::vector<u32> base = {MB_PARAMS,     MB_INSTANCES, MB_MESHES,     MB_MATERIALS, MB_SCENE_FLAGS, MB_GROUP_SUMS, MB_RANGES,
                                   MB_ARGS,       MB_COUNTERS,  MB_GATE,       MB_CANDIDATES, MB_B_FLAGS,    MB_B_SUMS,     MB_B_LIST};
    const std::vector<u32> trans = {MB_T_RANGE, MB_T_ARGS, MB_T_CANDIDATES, MB_T_COUNTERS, MB_T_ORDER, MB_T_PREFIX, MB_T_ADMITTED};
    CHECK(MB_BIND_COUNT == 14);
    CHECK(MB_T_BIND_COUNT == 21);
    CHECK(TRANSPARENT_SORT_MAX == 2048);
    for (u32 i = 0; i < base.size(); ++i) CHECK(base[i] == i);
    for (u32 i = 0; i < trans.size(); ++i) CHECK(trans[i] == 14 + i);

    // The doctest-side predicate: the two ranges together are distinct, the base slots are below MB_BIND_COUNT, the T slots lie in
    // [MB_BIND_COUNT, MB_T_BIND_COUNT).
    auto valid = [](const std::vector<u32>& b, const std::vector<u32>& t) {
        std::vector<u32> all = b;
        all.insert(all.end(), t.begin(), t.end());
        if (!allDistinct(all)) return false;
        for (const u32 s : b) if (s >= MB_BIND_COUNT) return false;
        for (const u32 s : t) if (s < MB_BIND_COUNT || s >= MB_T_BIND_COUNT) return false;
        return true;
    };
    CHECK(valid(base, trans));
    // Negative control: MB_T_RANGE = 13 collides with MB_B_LIST.
    std::vector<u32> broken = trans;
    broken[0] = 13;
    CHECK_FALSE(valid(base, broken));
}

namespace {

struct FitsRow {
    u32 tileWidth, tileHeight, explicitBytes;
    std::vector<u32> colours;
    bool fits;
};

const std::vector<FitsRow>& fitsRows() {
    static const std::vector<FitsRow> rows = {
        {32, 32, 24, {4}, true},       {32, 32, 28, {4}, false},      {32, 16, 56, {4}, true},       {32, 16, 60, {4}, false},
        {16, 16, 56, {4}, true},       {16, 16, 60, {4}, false},      {32, 16, 48, {8}, true},       {32, 16, 48, {16}, true},
        {32, 32, 24, {8}, true},       {32, 32, 24, {16}, false},     {16, 16, 56, {8}, true},       {16, 16, 56, {16}, false},
        {16, 16, 50, {8}, true},       {16, 16, 50, {16}, false},     {32, 32, 24, {1, 1}, true},    {32, 32, 28, {1, 1}, false},
    };
    return rows;
}

// Negative-control predicates (the three ways the predicate can be wrong).
bool fitsNoRound(const FitsRow& r) {
    u32 sum = 0;
    for (const u32 c : r.colours) sum += c;
    const u32 sample = r.explicitBytes + sum;
    return sample <= 64u && r.tileWidth * r.tileHeight * sample <= 32768u;
}
bool fitsNoTileMemory(const FitsRow& r) {
    u32 sum = 0;
    for (const u32 c : r.colours) sum += c;
    const u32 sample = r.explicitBytes + ((sum + 7u) & ~7u);
    return sample <= 64u;
}
bool fitsAlways(const FitsRow&) { return true; }

} // namespace

TEST_CASE("f16 02: imageblockFits returns the 16 rows of the ticket") {
    REQUIRE(fitsRows().size() == 16);
    u32 no = 0;
    for (const FitsRow& r : fitsRows()) {
        const std::span<const u32> c(r.colours);
        CAPTURE(r.tileWidth);
        CAPTURE(r.tileHeight);
        CAPTURE(r.explicitBytes);
        CHECK(imageblockFits(r.tileWidth, r.tileHeight, r.explicitBytes, c) == r.fits);
        if (!r.fits) ++no;
    }
    CHECK(no == 7);
}

TEST_CASE("f16 02: imageblockSampleBytes rounds the colour sum up to 8") {
    const u32 r8r8[] = {1, 1};
    const u32 rgba8[] = {4};
    const u32 rgba32[] = {16};
    const u32 none[] = {0};
    CHECK(imageblockSampleBytes(24, std::span<const u32>(r8r8)) == 32);
    CHECK(imageblockSampleBytes(56, std::span<const u32>(rgba8)) == 64);
    CHECK(imageblockSampleBytes(48, std::span<const u32>(rgba32)) == 64);
    CHECK(imageblockSampleBytes(OIT_EXPLICIT_BYTES, std::span<const u32>(none)) == OIT_EXPLICIT_BYTES);
    CHECK(imageblockSampleBytes(OIT_EXPLICIT_BYTES, std::span<const u32>()) == OIT_EXPLICIT_BYTES);
    const u32 accumulation[] = {OIT_ACCUMULATION_BYTES};
    CHECK(imageblockSampleBytes(OIT_EXPLICIT_BYTES, std::span<const u32>(accumulation)) == OIT_SAMPLE_BYTES);
    CHECK(imageblockFits(OIT_TILE_WIDTH, OIT_TILE_HEIGHT, OIT_EXPLICIT_BYTES, std::span<const u32>(accumulation)));
}

TEST_CASE("f16 02: imageblockFits accepts only the measured tiles") {
    const u32 rgba8[] = {4};
    CHECK_FALSE(imageblockFits(8, 8, 24, std::span<const u32>(rgba8)));
    CHECK_FALSE(imageblockFits(16, 32, 24, std::span<const u32>(rgba8)));
    CHECK_FALSE(imageblockFits(64, 16, 24, std::span<const u32>(rgba8)));
    CHECK(imageblockFits(16, 16, 24, std::span<const u32>(rgba8)));
}

TEST_CASE("f16 02: imageblockFits negative controls disagree with the ticket's rows") {
    const std::vector<FitsRow>& rows = fitsRows();
    // Without roundUp8: (32x16, 60, [RGBA8]) and (32x32, 28, [R8, R8]) come out wrong.
    CHECK(fitsNoRound(rows[3]) != rows[3].fits);
    CHECK(fitsNoRound(rows[15]) != rows[15].fits);
    // Ignoring the tile memory: (32x32, 24, [RGBA32F]) comes out wrong.
    CHECK(fitsNoTileMemory(rows[9]) != rows[9].fits);
    // Always true: every "no" row disagrees.
    u32 disagree = 0;
    for (const FitsRow& r : rows) disagree += fitsAlways(r) != r.fits ? 1u : 0u;
    CHECK(disagree == 7);
}

namespace {

struct BindSlot {
    const char* name;
    u32 slot;
};
using BindTable = std::vector<BindSlot>;

bool slotsDistinct(const BindTable& t) {
    std::vector<u32> s;
    for (const BindSlot& b : t) s.push_back(b.slot);
    return allDistinct(s);
}

const BindSlot* findSlot(const BindTable& t, u32 slot) {
    for (const BindSlot& b : t)
        if (b.slot == slot) return &b;
    return nullptr;
}

u32 maxSlot(const BindTable& t) {
    u32 m = 0;
    for (const BindSlot& b : t) m = std::max(m, b.slot);
    return m;
}

#define SLOT(name) BindSlot{#name, name}

BindTable meshletBuffers() {
    return {SLOT(MR_FRAME),     SLOT(MR_VERTICES),         SLOT(MR_INSTANCES),   SLOT(MR_MATERIALS),    SLOT(MR_LIGHTS),
            SLOT(MR_TEXTURES),  SLOT(MR_MESHLETS),         SLOT(MR_MESHLET_VERTICES), SLOT(MR_MESHLET_TRIANGLES), SLOT(MR_BOUNDS),
            SLOT(MR_PARAMS),    SLOT(MR_RANGE),            SLOT(MR_LIST),        SLOT(TF_PARTICLE_DRAW_RANGE), SLOT(TF_PARTICLE_DRAWN),
            SLOT(TF_TEXTURES),  SLOT(TF_COUNTERS),  SLOT(TF_PARAMS),           SLOT(TF_TLAS),        SLOT(TF_IFT),           SLOT(TF_SHADOW),
            SLOT(TF_PROBE_GRID), SLOT(TF_PROBE_STATES),    SLOT(TF_FOG_PARAMS),  SLOT(TF_FOG_INTEGRATED), SLOT(TF_FOG_CELLS),
            SLOT(TF_RASTER_0),  SLOT(TF_RASTER_1)};
}

// Indexed table: slots 6 (visible[]) and 7 (previous instances) keep the meshlet numbers; 8 is TF_INDEXED_ADMITTED; 9-14 and 16
// unbound; 15 is TF_TEXTURES (battery fix F3).
BindTable indexedBuffers() {
    return {SLOT(MR_FRAME),     SLOT(MR_VERTICES),    SLOT(MR_INSTANCES),   SLOT(MR_MATERIALS),    SLOT(MR_LIGHTS),
            SLOT(MR_TEXTURES),  SLOT(MR_MESHLETS),    SLOT(MR_MESHLET_VERTICES), SLOT(TF_INDEXED_ADMITTED), SLOT(TF_TEXTURES),
            SLOT(TF_PARAMS),
            SLOT(TF_TLAS),      SLOT(TF_IFT),         SLOT(TF_SHADOW),      SLOT(TF_PROBE_GRID),    SLOT(TF_PROBE_STATES),
            SLOT(TF_FOG_PARAMS), SLOT(TF_FOG_INTEGRATED), SLOT(TF_FOG_CELLS), SLOT(TF_RASTER_0),    SLOT(TF_RASTER_1)};
}

BindTable meshletTextures() {
    return {SLOT(MR_TEX_HIZ),        SLOT(TF_TEX_IRRADIANCE), SLOT(TF_TEX_MOMENTS),  SLOT(TF_TEX_CASCADE0), SLOT(TF_TEX_CASCADE1),
            SLOT(TF_TEX_CASCADE2),   SLOT(TF_TEX_CASCADE3),   SLOT(TF_TEX_PYRAMID),  SLOT(TF_TEX_OPAQUE_DEPTH), SLOT(TF_TEX_RESERVED)};
}

BindTable indexedTextures() {
    BindTable t = meshletTextures();
    t.erase(t.begin()); // MR_TEX_HIZ is unbound in the indexed table
    return t;
}

BindTable compositeBuffers() {
    return {SLOT(TF_COUNTERS_READBACK), SLOT(TF_COUNTERS), SLOT(TF_PARAMS), SLOT(TF_FOG_PARAMS), SLOT(TF_FOG_INTEGRATED), SLOT(TF_FOG_CELLS)};
}

BindTable compositeTextures() {
    return {SLOT(TF_COMPOSITE_HDR), SLOT(TF_COMPOSITE_ACC), SLOT(TF_COMPOSITE_DEPTH), SLOT(TF_COMPOSITE_REACTIVE_IN), SLOT(TF_COMPOSITE_REACTIVE_OUT)};
}

#undef SLOT

// Every slot a transparent-surface fragment reads: buffers 0, 3, 4, 5, 15, 17-27 (not 16) and the texture handles 1-9 of TF_TEXTURES,
// same content in both tables.
bool fragmentSlotsAgree(const BindTable& meshlet, const BindTable& indexed, const std::vector<u32>& slots) {
    for (const u32 s : slots) {
        const BindSlot* a = findSlot(meshlet, s);
        const BindSlot* b = findSlot(indexed, s);
        if (!a || !b || std::string(a->name) != b->name) return false;
    }
    return true;
}

} // namespace

TEST_CASE("f16 02: Transparency argument tables") {
    // The values of the ticket's tables, as literals.
    CHECK(TF_PARTICLE_DRAW_RANGE == 13);
    CHECK(TF_PARTICLE_DRAWN == 14);
    CHECK(TF_TEXTURES == 15); // battery fix F3: the surface fragments' texture handle table
    CHECK(TF_COUNTERS == 16);
    CHECK(TF_PARAMS == 17);
    CHECK(TF_TLAS == 18);
    CHECK(TF_IFT == 19);
    CHECK(TF_SHADOW == 20);
    CHECK(TF_PROBE_GRID == 21);
    CHECK(TF_PROBE_STATES == 22);
    CHECK(TF_FOG_PARAMS == 23);
    CHECK(TF_FOG_INTEGRATED == 24);
    CHECK(TF_FOG_CELLS == 25);
    CHECK(TF_RASTER_0 == 26);
    CHECK(TF_RASTER_1 == 27);
    CHECK(TF_INDEXED_ADMITTED == 8);
    CHECK(TF_BUFFER_BIND_COUNT == 28);
    CHECK(TF_TEXTURE_BIND_COUNT == 10);
    CHECK(MR_TEX_HIZ == 0);
    CHECK(TF_TEX_IRRADIANCE == 1);
    CHECK(TF_TEX_MOMENTS == 2);
    CHECK(TF_TEX_CASCADE0 == 3);
    CHECK(TF_TEX_CASCADE1 == 4);
    CHECK(TF_TEX_CASCADE2 == 5);
    CHECK(TF_TEX_CASCADE3 == 6);
    CHECK(TF_TEX_PYRAMID == 7);
    CHECK(TF_TEX_OPAQUE_DEPTH == 8);
    CHECK(TF_TEX_RESERVED == 9);
    // The meshlet slots the table reuses (renderer/meshlet_layout.h).
    CHECK(MR_FRAME == 0);
    CHECK(MR_VERTICES == 1);
    CHECK(MR_INSTANCES == 2);
    CHECK(MR_MATERIALS == 3);
    CHECK(MR_LIGHTS == 4);
    CHECK(MR_TEXTURES == 5);
    CHECK(MR_MESHLETS == 6);
    CHECK(MR_MESHLET_VERTICES == 7);
    CHECK(MR_MESHLET_TRIANGLES == 8);
    CHECK(MR_BOUNDS == 9);
    CHECK(MR_PARAMS == 10);
    CHECK(MR_RANGE == 11);
    CHECK(MR_LIST == 12);

    const BindTable mb = meshletBuffers(), ib = indexedBuffers(), mt = meshletTextures(), it = indexedTextures();
    CHECK(slotsDistinct(mb));
    CHECK(slotsDistinct(ib));
    CHECK(slotsDistinct(mt));
    CHECK(slotsDistinct(it));
    CHECK(maxSlot(mb) < TF_BUFFER_BIND_COUNT);
    CHECK(maxSlot(ib) < TF_BUFFER_BIND_COUNT);
    CHECK(maxSlot(mt) < TF_TEXTURE_BIND_COUNT);
    CHECK(maxSlot(it) < TF_TEXTURE_BIND_COUNT);
    CHECK(TF_BUFFER_BIND_COUNT <= 31); // Metal per-stage buffer limit

    std::vector<u32> bufferSlots = {0, 3, 4, 5, TF_TEXTURES};
    for (u32 s = 17; s <= 27; ++s) bufferSlots.push_back(s);
    CHECK(fragmentSlotsAgree(mb, ib, bufferSlots));
    std::vector<u32> textureSlots;
    for (u32 s = 1; s <= 9; ++s) textureSlots.push_back(s);
    CHECK(fragmentSlotsAgree(mt, it, textureSlots));

    // Buffer 16 is read by the resolve fragment only: bound in the meshlet table, unbound in the indexed one.
    CHECK(findSlot(mb, 16) != nullptr);
    CHECK(findSlot(ib, 16) == nullptr);
    // Buffers 13 and 14 belong to the particle draw; 15 is TF_TEXTURES in both (battery fix F3), unbound before.
    CHECK(findSlot(ib, 13) == nullptr);
    REQUIRE(findSlot(mb, 15) != nullptr);
    REQUIRE(findSlot(ib, 15) != nullptr);
    CHECK(std::string(findSlot(mb, 15)->name) == "TF_TEXTURES");
    CHECK(std::string(findSlot(ib, 15)->name) == "TF_TEXTURES");

    // Negative control: TF_PARAMS also assigned to slot 23 (TF_FOG_PARAMS) must fail the distinctness check.
    BindTable broken = mb;
    for (BindSlot& b : broken)
        if (std::string(b.name) == "TF_PARAMS") b.slot = 23;
    CHECK_FALSE(slotsDistinct(broken));
}

TEST_CASE("f16 02: Transparency composite arguments") {
    CHECK(TF_COUNTERS_READBACK == 15);
    CHECK(TF_COMPOSITE_HDR == 0);
    CHECK(TF_COMPOSITE_ACC == 1);
    CHECK(TF_COMPOSITE_DEPTH == 2);
    CHECK(TF_COMPOSITE_REACTIVE_IN == 3);
    CHECK(TF_COMPOSITE_REACTIVE_OUT == 4);
    CHECK(TF_COMPOSITE_TEXTURE_BIND_COUNT == 5);
    const BindTable cb = compositeBuffers(), ct = compositeTextures();
    CHECK(slotsDistinct(cb));
    CHECK(slotsDistinct(ct));
    CHECK(maxSlot(cb) < TF_BUFFER_BIND_COUNT);
    CHECK(maxSlot(ct) < TF_COMPOSITE_TEXTURE_BIND_COUNT);
    // The slots shared with the Transparency table keep their numbers.
    CHECK(findSlot(cb, 16)->slot == TF_COUNTERS);
    CHECK(findSlot(cb, 17)->slot == TF_PARAMS);
    CHECK(findSlot(cb, 23)->slot == TF_FOG_PARAMS);
}

TEST_CASE("f16 02: the names header re-exports ticket 02's headers") {
    CHECK(phosphor::TF_PARAMS == 17);
    CHECK(phosphor::OIT_SAMPLE_BYTES == 56);
}

// ---------------------------------------------------------------------------------------------------------------------
// F16.43 (G43b rebase onto phase/f16): the TRANSPARENCY_PARAM_* flags and TRANSPARENCY_CORRUPT_* indices are read from gpu_types.h's
// source, so a constant added on another branch is covered without being added to any list.  The rebase met two collisions that the
// list-based checks above could not see (flag 512: LAG_RESET and EXPLICIT_FOOTPRINT; index 15: TT_GRADIENT and FOOTPRINT_LIT).
// ---------------------------------------------------------------------------------------------------------------------

namespace {

struct SourceConstant {
    std::string name;
    std::string expression;
    u64         value; // UINT64_MAX when the expression is neither a decimal literal nor `1u << n`
};

std::vector<SourceConstant> sourceConstants(const std::string& text, const std::string& prefix) {
    std::vector<SourceConstant> out;
    const std::regex definition("PHOSPHOR_GPU_CONSTANT\\s+u32\\s+(" + prefix + "[A-Z0-9_]+)\\s*=\\s*([^;]+);");
    const std::regex decimal("\\s*([0-9]+)u?\\s*");
    const std::regex shift("\\s*1u?\\s*<<\\s*([0-9]+)\\s*");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), definition); it != std::sregex_iterator(); ++it) {
        const std::string expression = (*it)[2].str();
        std::smatch       m;
        u64               value = UINT64_MAX;
        if (std::regex_match(expression, m, decimal)) value = std::stoull(m[1].str());
        else if (std::regex_match(expression, m, shift) && std::stoul(m[1].str()) < 32u) value = 1ull << std::stoul(m[1].str());
        out.push_back({(*it)[1].str(), expression, value});
    }
    return out;
}

/// Every problem of the two families in `text`: a flag that is not a single bit of a u32 or repeats another flag's bit, a corruption
/// index that is not a literal or repeats another, or an index set with a gap (ticket 03's parser table lists them 0..N-1 in order).
std::vector<std::string> transparencyConstantProblems(const std::string& text) {
    std::vector<std::string>   problems;
    std::map<u64, std::string> seen;
    for (const SourceConstant& c : sourceConstants(text, "TRANSPARENCY_PARAM_")) {
        if (c.value > 0xFFFFFFFFull || !isSingleBit(static_cast<u32>(c.value))) {
            problems.push_back(c.name + " = " + c.expression + " is not a single bit");
        } else if (const auto [it, inserted] = seen.emplace(c.value, c.name); !inserted) {
            problems.push_back(c.name + " repeats bit " + std::to_string(c.value) + " of " + it->second);
        }
    }
    seen.clear();
    for (const SourceConstant& c : sourceConstants(text, "TRANSPARENCY_CORRUPT_")) {
        if (c.value == UINT64_MAX) {
            problems.push_back(c.name + " = " + c.expression + " is not a literal index");
        } else if (const auto [it, inserted] = seen.emplace(c.value, c.name); !inserted) {
            problems.push_back(c.name + " repeats index " + std::to_string(c.value) + " of " + it->second);
        }
    }
    for (u64 i = 0; i < seen.size(); ++i) {
        if (seen.count(i) == 0) {
            problems.push_back("TRANSPARENCY_CORRUPT_* has no index " + std::to_string(i));
            break;
        }
    }
    return problems;
}

std::string gpuTypesSource() {
    std::ifstream      in(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / "src/renderer/gpu_types.h", std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

u64 valueOf(const std::vector<SourceConstant>& constants, const std::string& name) {
    for (const SourceConstant& c : constants)
        if (c.name == name) return c.value;
    return UINT64_MAX;
}

std::string joined(const std::vector<std::string>& lines) {
    std::string out;
    for (const std::string& line : lines) out += line + "\n";
    return out;
}

} // namespace

TEST_CASE("F16.43: every TRANSPARENCY_PARAM_* flag is a distinct single bit and every TRANSPARENCY_CORRUPT_* index is unique") {
    const std::string                 text    = gpuTypesSource();
    const std::vector<SourceConstant> flags   = sourceConstants(text, "TRANSPARENCY_PARAM_");
    const std::vector<SourceConstant> corrupt = sourceConstants(text, "TRANSPARENCY_CORRUPT_");
    // The scan reads the compiled definitions (a broken pattern must not pass on an empty list).
    REQUIRE(flags.size() >= 11u);
    REQUIRE(corrupt.size() >= 20u);
    CHECK(valueOf(flags, "TRANSPARENCY_PARAM_SUN_RT") == TRANSPARENCY_PARAM_SUN_RT);
    CHECK(valueOf(flags, "TRANSPARENCY_PARAM_LAG_RESET") == TRANSPARENCY_PARAM_LAG_RESET);
    CHECK(valueOf(flags, "TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT") == TRANSPARENCY_PARAM_EXPLICIT_FOOTPRINT);
    CHECK(valueOf(corrupt, "TRANSPARENCY_CORRUPT_TT_GRADIENT") == TRANSPARENCY_CORRUPT_TT_GRADIENT);
    CHECK(valueOf(corrupt, "TRANSPARENCY_CORRUPT_FOOTPRINT_LIT") == TRANSPARENCY_CORRUPT_FOOTPRINT_LIT);
    CHECK(valueOf(corrupt, "TRANSPARENCY_CORRUPT_NO_FULL_TWINS") == 19u); // F16 R7, after G43b's 17 and 18
    CHECK(valueOf(corrupt, "TRANSPARENCY_CORRUPT_DRAWN_HELD") == 20u);   // F16 R7 residual review 2
    CHECK(valueOf(corrupt, "TRANSPARENCY_CORRUPT_HELD_UNROUTE") == 21u); // F16 R7 residual review N1
    CHECK(valueOf(corrupt, "TRANSPARENCY_CORRUPT_REBUILD_UNROUTE") == 22u); // F16 R7 final review 2
    CHECK(valueOf(corrupt, "TRANSPARENCY_CORRUPT_UNION_UNWAITED") == 23u);  // F16.46 (WP UNION)
    const std::vector<std::string> problems = transparencyConstantProblems(text);
    CHECK_MESSAGE(problems.empty(), joined(problems));
}

TEST_CASE("F16.43: the flag and index scan fails on the collisions of the phase/f16 rebase (negative controls)") {
    const std::string text    = gpuTypesSource();
    const auto        withOne = [&](const std::string& definition) { return transparencyConstantProblems(text + "\n" + definition + "\n"); };
    // The "keep both sides" merge: 20b's LAG_RESET and decision C's flag both at 512, D10's TT_GRADIENT and footprint-lit both at 15.
    const std::vector<std::string> bit = withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_PARAM_NAIVE_MERGE = 512;");
    REQUIRE(bit.size() == 1u);
    CHECK(bit[0] == "TRANSPARENCY_PARAM_NAIVE_MERGE repeats bit 512 of TRANSPARENCY_PARAM_LAG_RESET");
    const std::vector<std::string> index = withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 15;");
    REQUIRE(index.size() == 1u);
    CHECK(index[0] == "TRANSPARENCY_CORRUPT_NAIVE_MERGE repeats index 15 of TRANSPARENCY_CORRUPT_TT_GRADIENT");
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_PARAM_NAIVE_MERGE = 768;").size() == 1u);  // two bits
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_PARAM_NAIVE_MERGE = (1u << 11);").size() == 1u); // not a parsed form
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 25;").size() == 1u); // a gap at 24 (23: WP UNION)
    // The accepted forms: the next free bit (decimal or shift) and the next index.
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_PARAM_NAIVE_MERGE = 1u << 11;").empty());
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_PARAM_NAIVE_MERGE = 2048;").empty());
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 24;").empty());
    // F16.46 (WP UNION) took 23 (union-unwaited): a branch that also adds 23 fails.
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 23;").size() == 1u);
    // R7 final review 2 took 22 (rebuild-unroute): a branch that also adds 22 fails.
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 22;").size() == 1u);
    // R7 residual review N1 took 21 (held-unroute): a branch that also adds 21 fails.
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 21;").size() == 1u);
    // R7 residual review 2 took 20 (drawn-held): a branch that also adds 20 fails.
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 20;").size() == 1u);
    // G43b review item 1 took 18 (stack-raster): an R7-style branch that also adds 18 now fails.
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 18;").size() == 1u);
    // R7 took 19 (no-full-twins) after the G43b merge: a third branch adding 19 fails too.
    CHECK(withOne("PHOSPHOR_GPU_CONSTANT u32 TRANSPARENCY_CORRUPT_NAIVE_MERGE = 19;").size() == 1u);
}
