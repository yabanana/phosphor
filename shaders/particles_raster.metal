// F16 ticket 33b: the particle raster of the "Transparency" pass (tickets 09a / 09b) and the argument kernel of its indirect draw.
//   particle_draw_args  one thread: the indirect mesh arguments (renderer/particle_draw_layout.h particleGridArgs) and the range record of
//                       the pool's alive particles (base 0, count = alive clamped to the capacity: directive R12, no per-frame cap).
//   particle_mesh       no object stage; mesh threadgroup g = tg.y * grid.x + tg.x (the 2D grid of meshlet_mesh_direct) holds PARTICLE_GROUP
//                       threads; thread t emits the 4 vertices and 2 triangles of the particle order[range.base + 32 g + t]: the
//                       view-plane-aligned quad of the appearance contract (renderer/particle_appearance.h, ticket 33a).  A thread outside
//                       [0, range.count) or whose particle is in front of the near plane emits a degenerate quad outside the clip volume;
//                       the threadgroup adds simd_sum(valid) to word 0 of TF_PARTICLE_DRAWN once.  --debug-particles-corrupt skip-group
//                       (GPUParticleParams::corrupt): threadgroup 0 emits nothing and counts nothing.
//   particle_fs         the analytic soft disc: a fragment outside the disc or of opacity 0 is discarded (the rows stay unchanged); else
//                       particleRow rounded to half (oitHalfRange on every colour channel, the transmittance not clamped) is inserted into
//                       the blending rows with 09b's oitInsert (renderer/oit_rows.h) at the fragment's reverse-Z depth.
// No function constant, no barrier, no wait; the only loop is the four corners of a quad.
// F16 ticket 35a: particle_mesh shades the colour of its particle (renderer/particle_light_math.h particleShadedColour): colour x light
// (the particle's GPUParticleLit at TF_PARTICLE_LIT, written by "Particle lighting") for an EMITTER_FLAG_LIT emitter, colour x 1 for
// any other, plus colour x emissiveStrength; the opacity is unchanged.  The record is read only for a lit emitter.
// F16 ticket 35b (renderer/particle_fog_math.h): with TRANSPARENCY_PARAM_FOG (the Transparency parameter word at TF_PARAMS, ticket 17)
// particle_mesh fogs the shaded colour at the particle centre (fogLookup of shaders/fog_lookup.h: C T + I, additive C T); an emitter
// with a soft-fade distance hands it and the near plane to particle_fs, which fades the coverage against the opaque depth copy at
// TF_TEX_OPAQUE_DEPTH (ticket 23b); --debug-particles-corrupt reseed draws every centre at the spawn position of the seed
// e.seed ^ frameIndex (renderer/particle_math.h particleSpawnPosition).  Without the bit, the distance and the switch the arithmetic
// is the base's (selects, no T = 1 / I = 0 arithmetic).
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include "renderer/oit_layout.h"
#include "renderer/oit_rows.h"
#include "renderer/particle_appearance.h"
#include "renderer/particle_draw_layout.h"
#include "renderer/particle_layout.h"
#include "renderer/particle_light_math.h"
#include "renderer/particle_fog_math.h"
#include "renderer/particle_math.h"
#include "fog_lookup.h"

using namespace metal;
using namespace phosphor;

static_assert(MR_FRAME == 0 && TF_PARTICLE_POOL == 6 && TF_PARTICLE_ORDER == 8 && TF_PARTICLE_PARAMS == 9 && TF_PARTICLE_EMITTERS == 10 &&
                  TF_PARTICLE_DRAW_RANGE == 13 && TF_PARTICLE_DRAWN == 14,
              "particle draw slots (attribute slots are literals)");
static_assert(TF_PARTICLE_LIT == 7 && sizeof(GPUParticleLit) == 16, "the lit record slot and layout (F16 ticket 35a)");
static_assert(TF_PARAMS == 17 && TF_FOG_PARAMS == 23 && TF_FOG_INTEGRATED == 24 && TF_FOG_CELLS == 25 && TF_TEX_OPAQUE_DEPTH == 8 &&
                  sizeof(GPUTransparencyParams) == 144 && sizeof(GPUFogParams) == 464,
              "the fog, parameter and opaque depth slots and layouts (F16 ticket 35b)");
static_assert(PD_STATE == 0 && PD_ARGS == 1 && PD_RANGE == 2 && PD_PARAMS == 3, "particle_draw_args slots (attribute slots are literals)");
static_assert(PARTICLE_GROUP == 32 && PARTICLE_QUAD_CORNERS == 4 && PARTICLE_MESH_VERTICES == PARTICLE_GROUP * PARTICLE_QUAD_CORNERS &&
                  PARTICLE_MESH_TRIANGLES == PARTICLE_GROUP * PARTICLE_TRIANGLES_PER_PARTICLE,
              "written for these sizes");
static_assert(sizeof(OitBlendingArray) == 48 && sizeof(GPUParticle) == 48 && sizeof(GPUEmitter) == 208 &&
                  sizeof(GPUParticleParams) == 256 && sizeof(GPUParticleDrawRange) == 16,
              "layouts (PHOSPHOR_STATIC_ASSERT is empty in MSL)");

kernel void particle_draw_args(const device uint* state [[buffer(0)]], device uint* args [[buffer(1)]],
                               device GPUParticleDrawRange* range [[buffer(2)]], constant GPUParticleParams& p [[buffer(3)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    const uint alive = state[PARTICLE_STATE_ALIVE];
    const uint count = min(alive, p.capacity);
    const ParticleGridArgs grid = particleGridArgs(count);
    args[0]  = grid.x;
    args[1]  = grid.y;
    args[2]  = grid.z;
    args[3]  = 0u;
    range[0] = GPUParticleDrawRange{0u, count, alive, 0u};
}

struct ParticleVertexOut {
    float4 position [[position, invariant]];
    float2 uv;
    float4 tint [[flat]];
    uint   flags [[flat]];
    float2 soft [[flat]]; // F16 ticket 35b: (GPUEmitter::softDistance, GPUParticleParams::nearPlane); x = 0: no soft fade
};

using ParticleMesh = metal::mesh<ParticleVertexOut, void, PARTICLE_MESH_VERTICES, PARTICLE_MESH_TRIANGLES, topology::triangle>;

static float4x4 loadFrameMatrix(constant float* m) {
    return float4x4(float4(m[0],  m[1],  m[2],  m[3]),
                    float4(m[4],  m[5],  m[6],  m[7]),
                    float4(m[8],  m[9],  m[10], m[11]),
                    float4(m[12], m[13], m[14], m[15]));
}

[[mesh]] void particle_mesh(ParticleMesh out, uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]], constant FrameConstants& frame [[buffer(0)]],
                            const device GPUParticle* pool [[buffer(6)]], const device GPUParticleLit* lit [[buffer(7)]],
                            const device uint* order [[buffer(8)]], constant GPUParticleParams& p [[buffer(9)]],
                            const device GPUEmitter* emitters [[buffer(10)]], const device GPUParticleDrawRange& range [[buffer(13)]],
                            device atomic_uint* drawn [[buffer(14)]], constant GPUTransparencyParams& tp [[buffer(17)]],
                            constant GPUFogParams& fog [[buffer(23)]], const device GPUFogIntegrated* fogIntegrated [[buffer(24)]],
                            const device GPUFogCell* fogCells [[buffer(25)]]) {
    const uint group   = tg.y * grid.x + tg.x;
    const bool skipped = p.corrupt == PARTICLE_CORRUPT_SKIP_GROUP && group == 0u;
    const uint entry   = (group << PARTICLE_GROUP_SHIFT) + tid;
    const bool inRange = !skipped && entry < range.count && p.emitterCount != 0u;
    const GPUParticle q = inRange ? pool[order[range.base + entry]] : GPUParticle{};
    const bool valid = inRange && particleDrawn(p.viewRow[0], p.viewRow[1], p.viewRow[2], p.viewRow[3], q.position[0], q.position[1],
                                                q.position[2], p.nearPlane);
    ParticleTint tint{0.0f, 0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
    uint flags   = 0u;
    float3 centre = float3(q.position[0], q.position[1], q.position[2]); // F16 ticket 35b: the centre drawn (reseed replaces it)
    float2 soft   = float2(0.0f, 0.0f);                                  // F16 ticket 35b: (softDistance, nearPlane) of the particle
    if (valid) {
        const device GPUEmitter& e = emitters[min(q.emitter & (PARTICLE_EMITTER_SLOTS - 1u), p.emitterCount - 1u)];
        const float f = particleLifeFraction(q.age, q.lifetime);
        tint   = particleTint(e, f);
        radius = particleRadius(q.size, e.sizeStart, e.sizeEnd, f);
        flags  = e.flags;
        // F16 ticket 35a: the lit record of the particle (pool index order[range.base + entry]) is read only for a lit emitter.
        const bool lighted = (e.flags & EMITTER_FLAG_LIT) != 0u;
        const GPUParticleLit l = lighted ? lit[order[range.base + entry]] : GPUParticleLit{{1.0f, 1.0f, 1.0f}, 1.0f};
        tint.r = particleShadedColour(tint.r, l.light[0], lighted, e.emissiveStrength);
        tint.g = particleShadedColour(tint.g, l.light[1], lighted, e.emissiveStrength);
        tint.b = particleShadedColour(tint.b, l.light[2], lighted, e.emissiveStrength);
        // F16 ticket 35b (--debug-particles-corrupt reseed, decision 04 item 5's negative control): the centre drawn is step rule 4's spawn
        // position of the seed e.seed ^ frameIndex (re-randomised every frame); the pool, the age, the colour, the size and the lit record
        // are untouched.
        if (p.corrupt == PARTICLE_CORRUPT_RESEED) {
            float spawned[3] = {0.0f, 0.0f, 0.0f};
            particleSpawnPosition(e, e.seed ^ p.frameIndex, q.birthIndex, spawned);
            centre = float3(spawned[0], spawned[1], spawned[2]);
        }
        soft = float2(e.softDistance, p.nearPlane); // F16 ticket 35b: particle_fs fades only while softDistance > 0
    }
    const float4x4 viewProjection = loadFrameMatrix(frame.viewProjection);
    // F16 ticket 35b (PAR-6, decision 05): with TRANSPARENCY_PARAM_FOG the particle carries the froxel fog of its centre, once per
    // particle: (I, T) = fogLookup at the pixel of the centre's projection and its view depth (clip w of the reverse-Z infinite
    // projection, clamped to the far distance as fog_apply clamps the opaque one); the colour becomes C T + I, an additive one C T.
    if (valid && (tp.flags & TRANSPARENCY_PARAM_FOG) != 0u) {
        const float4 clip  = viewProjection * float4(centre, 1.0f);
        const uint2  pixel = uint2(particleFogPixel(clip.x, clip.w, 1.0f, fog.outputWidth),
                                   particleFogPixel(clip.y, clip.w, -1.0f, fog.outputHeight));
        const float4 fogLT = fogLookup(pixel, min(fog.farDistance, clip.w), fog, fogIntegrated, fogCells);
        const bool additive = (flags & EMITTER_FLAG_ADDITIVE) != 0u;
        tint.r = particleFogColour(tint.r, fogLT.w, fogLT.x, additive);
        tint.g = particleFogColour(tint.g, fogLT.w, fogLT.y, additive);
        tint.b = particleFogColour(tint.b, fogLT.w, fogLT.z, additive);
    }
    for (uint c = 0u; c < PARTICLE_QUAD_CORNERS; ++c) {
        const float su = particleCornerU(c);
        const float sv = particleCornerV(c);
        ParticleVertexOut o;
        o.position = float4(2.0f, 2.0f, 2.0f, 1.0f); // outside the clip volume: the quad of an invalid thread is degenerate and clipped
        if (valid) {
            const float3 corner = float3(particleCornerAxis(centre.x, radius, frame.view[0], frame.view[1], su, sv),
                                         particleCornerAxis(centre.y, radius, frame.view[4], frame.view[5], su, sv),
                                         particleCornerAxis(centre.z, radius, frame.view[8], frame.view[9], su, sv));
            o.position = viewProjection * float4(corner, 1.0f);
        }
        o.uv    = float2(su, sv);
        o.tint  = float4(tint.r, tint.g, tint.b, tint.a);
        o.flags = flags;
        o.soft  = soft;
        out.set_vertex(tid * PARTICLE_QUAD_CORNERS + c, o);
    }
    const uint v = tid * PARTICLE_QUAD_CORNERS;
    const uint i = tid * 6u;
    out.set_index(i + 0u, v + 0u);
    out.set_index(i + 1u, v + 1u);
    out.set_index(i + 2u, v + 2u);
    out.set_index(i + 3u, v + 0u);
    out.set_index(i + 4u, v + 2u);
    out.set_index(i + 5u, v + 3u);
    const uint groups = (range.count >> PARTICLE_GROUP_SHIFT) + ((range.count & (PARTICLE_GROUP - 1u)) != 0u ? 1u : 0u);
    if (tid == 0u) out.set_primitive_count(skipped || group >= groups ? 0u : PARTICLE_MESH_TRIANGLES);
    // One atomic per threadgroup (one SIMD-group of PARTICLE_GROUP threads): only the quads actually emitted are counted.
    const uint emitted = simd_sum(valid ? 1u : 0u);
    if (tid == 0u && emitted != 0u) atomic_fetch_add_explicit(&drawn[0], emitted, memory_order_relaxed);
}

struct ParticleOitOut {
    OitBlendingArray ib [[imageblock_data]];
};

fragment ParticleOitOut particle_fs(ParticleVertexOut in [[stage_in]], OitBlendingArray ib [[imageblock_data]],
                                    texture2d<float, access::read> depthCopy [[texture(8)]]) {
    if (!particleCovered(in.uv.x, in.uv.y)) discard_fragment();
    const ParticleTint tint{in.tint.x, in.tint.y, in.tint.z, in.tint.w};
    // F16 ticket 35b (PAR-7, decision 08): an emitter with a soft-fade distance fades the coverage against the opaque depth copy (ticket
    // 23b, read at the fragment's integer pixel of the active region): a = opacity w fade; without one w is the coverage itself.
    const float coverage = particleCoverage(in.uv.x, in.uv.y);
    const float w        = in.soft.x > 0.0f
                               ? coverage * particleSoftFade(depthCopy.read(uint2(in.position.xy)).x, in.soft.y, in.position.w, in.soft.x)
                               : coverage;
    if (tint.a * w == 0.0f) discard_fragment(); // 09b's a == 0 rule (ticket 33a item 11 d): an identity row is never inserted
    const ParticleRow row = particleRow(tint, w, in.flags);
    // The fragment's row in the row format: colour and transmittance rounded to half, depth float (as the lit transparency fragment).
    const OitRow f = OitRow{float(half(oitHalfRange(row.r))), float(half(oitHalfRange(row.g))), float(half(oitHalfRange(row.b))),
                            float(half(row.t)), in.position.z};
    OitRows rows;
    rows.r0 = OitRow{float(ib.c0.r), float(ib.c0.g), float(ib.c0.b), float(ib.c0.a), ib.z0};
    rows.r1 = OitRow{float(ib.c1.r), float(ib.c1.g), float(ib.c1.b), float(ib.c1.a), ib.z1};
    rows.r2 = OitRow{float(ib.c2.r), float(ib.c2.g), float(ib.c2.b), float(ib.c2.a), ib.z2};
    rows.r3 = OitRow{float(ib.c3.r), float(ib.c3.g), float(ib.c3.b), float(ib.c3.a), ib.z3};
    rows = oitInsert(rows, f);
    ParticleOitOut out;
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
