# 02: Frozen GPU layouts, flags, argument tables and function-constant budget
Roadmap: F16.1–F16.4   Blocked by: 01a — the D2 band through `tools/f16_band.py`, `tools/gpu_lock.py` and `tools/f16_exact.sh`; 01b — the identity proof compares against `build/reference-f16-base`, `build/f16-baseline/exact` and `exact-apple9`   Blocks: 03, 04, 06, 07, 08, 09a, 09b, 10, 11, 12, 13a, 13b, 14a, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b, 23, 24, 26, 27b, 28, 29, 30, 31a, 32, 33b, 34, 35a, 35b, 36, 37, 38b1, 39, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: partial (wave 3, merged at 4688a2ae: correctness gates green with failing controls, archive and hitch green; D2 band pending,
residue W3-R10; gate boxes below not yet reconciled). Original status: ready (round 3 corrected). **About 1.5 agent-days, argued exception (directive S14):** one reviewed
change by directive R1 (every layout, slot and constant has one owner, so the declarations cannot be spread over the readers); the code
is declarations, `static_assert`s and doctests on a fixed pattern. **Split point if it overruns:** 02a = `gpu_types.h` structs, flags,
constants, `oit_layout.h`, `variants.def`, the 12-constant limit and their tests; 02b = `transparency_bindings.h`, the `MB_T_*` slots,
`transparency_bindings_check.metal` and the argument-table doctest (first readers 08, 09a, 09b; 02b would then block only them).
Single owner (directive R1, no exceptions) of every F16 GPU layout, material
flag, shared constant, debug-kind index constant, reserved function constant and its bits, argument-table slot (the Transparency tables
in `src/renderer/transparency_bindings.h`, the candidate-kernel slots `MB_T_*`) and of `GPUMaterialExt1::pad[0]` = dispersion; later
tickets only READ them (a ticket that needs another field stops and comes back here). Option values, report fields, support ids and
capture-signal names are ticket 03's. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): ctest 182/182 on a2eb6287 (row 2.1: layout, flag, constant, slot and argument-table doctests with their own failing copies; the metallib of the final binary compiles the MSL `static_assert`s); the compile-requiring controls (layout canaries, 13th constant, `RtPayloadLite` word, flag overlap, `SurfaceInput` shader diff) were run at the merge 4688a2ae; row 4 0 px x4, 6.2 hitch_check n=15 hitches 0, row 7 5 / 5 PFMs byte-identical (attempt 5, carried), row 24 D2 band of the final tip met (+0.008 ms against 0.100 ms, final vs base; the per-tip `t02` band of W3-R10 has no step and is replaced by it); verified on M5 for its gates

Objective: one reviewed change in which every F16 GPU layout, flag, shared constant, argument-table slot and reserved function constant
exists with its `static_assert` and an `offsetof` doctest per field, a pipeline descriptor accepts 12 function constants and a 13th is a
hard error, and no existing image, pipeline key or archive script changes.

Contracts touched:
- `src/renderer/gpu_types.h:60-75` (material flags and their disjointness assert): add `MATERIAL_FLAG_BLEND = 1u << 4` (glTF alphaMode
  BLEND, set by 06) and `MATERIAL_FLAG_SCENE_THICKNESS = 1u << 5` (liquid: volume thickness from the opaque depth copy, set by 28); extend
  the assert at `:73-75` to the six flags and add `static_assert(every flag < (1u << MATERIAL_FEATURE_SHIFT))` (`:83`). Free bits before:
  4–7 and 17–31. `GPUMaterial` stays 80 B (`:107-124`).
- `src/renderer/gpu_types.h:94-101` (host-only feature-union markers next to `FEATURE_UNION_TEXTURE_TRANSFORM` `:98` and
  `FEATURE_UNION_VERTEX_COLOR` `:100`): `FEATURE_UNION_DECALS = 1u << 29` (outside `MATERIAL_FEATURES_ALL`, `:94`; `rg "1u << 29" src
  shaders` finds no other use), first user 38b1.
- `src/renderer/gpu_types.h:159-177` `GPUMaterialExt1` (80 B, unchanged size): `u32 pad[3]` at offset 68 becomes `float dispersion` (68)
  + `u32 pad[2]` (72) (glTF `KHR_materials_dispersion` / `EXT_dispersion` value, 0 = none, written by the loader of 29; directive R1,
  glass review M2). Every writer of the record zero-initialises it today (`MaterialExtension` packing), so 0 is the existing value.
- `src/renderer/gpu_types.h:388-391` (`RT_CORRUPT_*`): `RT_CORRUPT_BLEND_OPAQUE = 4u` (18a: BLEND instances keep the opaque TLAS flag,
  SHD-3 control); `:401-402` (`RT_TRANSMITTANCE_*`, `GPURtParams::transmittanceFlags` `:421`): `RT_TRANSMITTANCE_BLEND_OPAQUE = 1u << 2`
  (18a: transmitted shadow rays treat blended hits as opaque, SHD-1 control); `:832-836` (`SHADOW_CORRUPT_*`, values 0–4 in use):
  `SHADOW_CORRUPT_BLEND_DEPTH = 5u` (18b: blended casters left in the CSM depth maps, SHD-2 control). **Rename for 18b**: it proposed
  `= 3`, which is `SHADOW_CORRUPT_HISTORY` (`:835`).
- `src/renderer/gpu_types.h:676-682` (`MESHLET_CULL_*`): add `MESHLET_CULL_TRANSPARENT_UNSORTED = 1u << 7` (the `unsorted` negative
  control of ticket 11: the transparent list keeps slot order).
- `src/renderer/gpu_types.h:700-717` `GPUMeshletCullParams` 272 → 288 B (STRUCT GROWTH, flagged under Cost): appended `u32
  transparentTriangleBudget` (272) and `u32 reserved[3]` (276). Written by the engine only while the transparent list is enabled (08),
  read only behind `kTransparency` (12). CPU copies that follow by `sizeof`: `src/platform/metal/mesh_renderer.h:85,135,234`,
  `src/renderer/meshlet_check.h:45`; portable readers `src/renderer/meshlet_cull_math.h:117,197`, `meshlet_cull_reference.h:63,66` read
  named fields only.
- ◆ `src/renderer/gpu_types.h:475-515` (`FrameConstants`, assert `:515`): one GPU address `decalFrame` appended, 192 → 200 B (STRUCT
  GROWTH, flagged; MSL type `const device GPUDecalFrame*` through the forward declaration below, C++ `u64`). CPU copies that follow by `sizeof` or by value (OIT review m15: `scene_renderer.cpp:232` added):
  `src/app/engine.cpp:1648-1660`, `src/platform/metal/scene_renderer.cpp:232`, `src/platform/metal/shadow_passes.h:20`,
  `visibility_renderer.h:150`, `acceleration_structures.h:33`, `rt_visibility_check.h:83`; ticket 14a's second `FrameConstants` (200 B).
- `src/renderer/gpu_types.h` end of file (before the namespace closes): section "F16" with the structs of the layout table below, each
  with `PHOSPHOR_STATIC_ASSERT(sizeof…)` (`:18-24`; empty in MSL, so the C++ side is the check and scalars keep both sides equal), and the
  constants below as `PHOSPHOR_GPU_CONSTANT`. **Forward declaration (decals review m4, directive S13):** `FrameConstants::decalFrame` is a
  typed `const device GPUDecalFrame*` in MSL (the pattern of `materialExtensions`, `gpu_types.h:495-499`, whose pointee `GPUMaterialExtRecord` is declared earlier, at
  `:260`), but `GPUDecalFrame` is defined in the end-of-file section, after `FrameConstants` (`:475-515`): the line `struct
  GPUDecalFrame;` is added immediately before `struct FrameConstants` under `#if defined(__METAL_VERSION__)` (the C++ member is a `u64`
  and needs none), so the MSL member `const device GPUDecalFrame* decalFrame;` compiles; it is checked only on macOS (`metal_syntax_check` emulates the headers, the metallib build is the proof).
- ◆ `shaders/material_shading.h:36-52` (`SurfaceInput`, MSL only): three members with defaults, as `volumeScale` and `vertexColor` have
  (`:47,50`), so the **6** construction sites compile unchanged (decals review m4: `shaders/forward_plain.inc:63`,
  `shaders/forward_surface.inc:134,173,212`, `shaders/visibility_resolve.metal:158,482`): `uint2 pixel = uint2(0)`, `uint instanceSlot = ~0u`, `float3 geometricNormal =
  float3(0.0f)`. Read only behind `kDecals` (38b1). This ticket is their single owner: 38b1 fills them, it never re-declares them.
- `src/renderer/meshlet_layout.h:87-102` (candidate / phase-B kernel slots; directive R1 moves the `MB_T_*` slots here, OIT review m5):
  `MB_T_RANGE = 14` (one `GPUMeshletDrawRange`), `MB_T_ARGS = 15` (`u32[6]`: object grid, then direct 2D mesh grid), `MB_T_CANDIDATES =
  16` (`GPUMeshletCandidate[candidateCapacity]`), `MB_T_COUNTERS = 17` (`GPUTransparentCounters`), `MB_T_ORDER = 18` (`u32[2 ×
  slotCapacity]`: `(key, slot)` pairs, ticket 11), `MB_T_PREFIX = 19` (`u32[slotCapacity]`: exclusive meshlet prefix in sorted order,
  11), `MB_T_ADMITTED = 20` (`u32[slotCapacity]` by scene-store slot, 0 = skipped by the 4 M cap, ticket 12), `MB_T_BIND_COUNT = 21`
  (the candidate tables are created with it by 08; `MB_BIND_COUNT = 14` and the base kernels are unchanged), `TRANSPARENT_SORT_MAX =
  2048` (11). `MB_GROUP_SUMS` (`:93`) layout while the transparent list is enabled: `u32[groupCount × 5]` = `[0, 3g)` opaque class
  triples (unchanged), `[3g, 4g)` transparent meshlet sums (08), `[4g, 5g)` visible transparent slot counts (11); 12 adds no channel
  (`transparent_order_prefix` reads `GPUMeshInfo::indexCount` of each listed slot directly). MSL `static_assert` at
  `shaders/meshlet.metal:32-35` extended to the seven names.
- New `src/renderer/oit_layout.h` (shared C++/MSL, includes `gpu_types.h` only): the blending-array struct, its constants and
  `imageblockFits` (C++ only, under `#ifndef __METAL_VERSION__`).
- New `src/renderer/transparency_bindings.h` (shared C++/MSL): the slot constants of the two Transparency argument tables below.
- `shaders/rt_common.h:54-59`: `static_assert(sizeof(RtPayloadLite) == 16, …)` after the struct, as `:47` does for `RtPayload`. The stale
  "124-byte" comments of D03 stay in ticket 44b.
- `shaders/variants.def:69` (end of the reserved block; rule `:22-26`): `reserved TRANSPARENCY uint 28`, `reserved DECALS uint 29`, each
  with the comment block of the bits below; `tools/variant_gen/variant_gen.cpp:214-217` then emits `gen::kTransparencyConstantIndex` /
  `kDecalsConstantIndex` and `:274-280` the MSL `FC_TRANSPARENCY`, `kTransparency`, `FC_DECALS`, `kDecals` (undefined ⇒ 0). Index bound
  `:139` (0..30) holds; `rg "function_constant\((28|29|30)\)" shaders src bench` finds nothing; 30 stays free.
- `src/pipeline/pipeline_desc.h:38` `MAX_FUNCTION_CONSTANTS` 8 → 12 (array `:75`); `src/pipeline/pipeline_desc.cpp:12-17`
  `PipelineDesc::constant`: the `assert` + silent `return *this` becomes `throw std::logic_error` naming the function, the index and the
  limit (precedent: `src/rendergraph/pass_context.h:35`). `src/pipeline/forward_variants.cpp:196-201` writes the array directly (3 axes +
  salt): add `static_assert(gen::kAxisCount + 1 <= MAX_FUNCTION_CONSTANTS)`.
- Consumers of the constant array (behaviour unchanged, re-read): `src/pipeline/pipeline_key.cpp:64-87` (the key lists the
  `constantCount` constants only), `src/platform/metal/pipeline_cache.cpp:86,442-446,511`, `src/pipeline/forward_variants.cpp:106-114,
  120-127,166-173`, `tests/test_pipeline_script.cpp:125,152`.
- Tests: new `tests/test_f16_layouts.cpp` (pattern `tests/test_material_extension_pack.cpp:22-63`: every size and every offset of the
  tables below, every constant value); `tests/test_pipeline_key.cpp:126-135` gains the 12 / 13 constant cases;
  `tests/test_forward_variants.cpp:151-152` pattern for the two indices.

Frozen layouts (scalars only; offsets in bytes; reserved words are written 0; every struct a multiple of 16 B **except `FrameConstants`**,
which holds `u64` addresses and is a multiple of 8 B, 200 B — review m20):

| struct | size | fields (offset) | first user |
|---|---|---|---|
| `GPUParticle` | 48 | `float position[3]` (0) world m; `float age` (12) s; `float velocity[3]` (16) world m/s; `float lifetime` (28) s, dead when age >= lifetime; `u32 birthIndex` (32) per-emitter birth counter, the random key with the emitter seed; `u32 emitter` (36) bits 0–15 emitter slot (at most `PARTICLE_EMITTER_SLOTS` = 65 536 slots, ticket 30), bits 16–31 emitter generation (low 16 bits); `float size` (40) radius at birth, m; `u32 flags` (44) `PARTICLE_FLAG_DEAD = 1` (set by update, consumed by compaction), `PARTICLE_FLAG_BOUNCED = 2` | 30 |
| `GPUParticleLit` | 16 | `float light[3]` (0) incident light of the particle per unit albedo, the isotropic model of owner E5 / decision 06: sun irradiance × `sunVisibility` / 4π + the mean of the six axis DDGI irradiances / π, or the declared environment without GI (written by 35a); `float sunVisibility` (12) in [0, 1] (1 without RT, declared) | 35a |
| `GPUEmitter` | 208 | `float localToWorld[16]` (0) column-major, as `GPUInstance::modelMatrix`; `float shapeExtent[3]` (64); `u32 shape` (76) `EMITTER_SHAPE_POINT = 0`, `EMITTER_SHAPE_SPHERE = 1`, `EMITTER_SHAPE_BOX = 2`, `EMITTER_SHAPE_DISC = 3`; `float velocity[3]` (80) emitter space m/s; `float spreadAngle` (92) rad; `float lifetimeMin` (96); `float lifetimeMax` (100); `float gravityScale` (104); `float drag` (108) 1/s; `float sizeStart` (112); `float sizeEnd` (116); `float restitution` (120); `float collisionThickness` (124) m; `float colorStart[4]` (128) linear colour, opacity; `float colorEnd[4]` (144); `float emissiveStrength` (160); `float speedJitter` (164); `float sizeJitter` (168); `float softDistance` (172) m, 0 = no soft fade; `u32 seed` (176); `u32 generation` (180); `u32 flags` (184) `EMITTER_FLAG_ADDITIVE = 1`, `EMITTER_FLAG_COLLIDE_DEPTH = 2`, `EMITTER_FLAG_LIT = 4`, `EMITTER_FLAG_VALID = 8`; `u32 spawnCount` (188) particles appended this step (CPU); `u32 firstBirthIndex` (192); `u32 reserved0` (196) written 0; `u32 spawnFirst` (200) sum of `spawnCount` over the lower emitter slots; `float sinSpread` (204) sine of `spreadAngle`, computed on the CPU (no trigonometry on the GPU) | 30 |
| `GPUParticleParams` | 256 | per simulation step: `float viewProjection[16]` (0); `float viewRow[4]` (64) view depth = dot(viewRow.xyz, P) + viewRow.w; `float gravity[3]` (80); `float dt` (92) 0 = paused; `float sunDirection[3]` (96); `float nearPlane` (108); `float sunIrradiance[3]` (112); `float time` (124); `float environment[3]` (128); `u32 capacity` (140); `u32 emitterCount` (144); `u32 totalSpawn` (148); `u32 aliveSource` (152) ping-pong buffer read this step; `u32 flags` (156) `PARTICLE_PARAM_SORT = 1`, `PARTICLE_PARAM_COLLIDE = 2`, `PARTICLE_PARAM_SUN_RT = 4`, `PARTICLE_PARAM_GI = 8`; `u32 depthWidth` (160); `u32 depthHeight` (164); `u32 sortSlices` (168) <= `PARTICLE_SORT_SLICES`; `u32 corrupt` (172) `PARTICLE_CORRUPT_*` below, 0 = none; `float sortNear` (176); `float sortFar` (180); `u32 frameIndex` (184); `u32 reserved` (188); **N13** `float inverseViewProjection[16]` (192) column-major inverse of `viewProjection` (the depth-collision reconstruction of ticket 34; computed on the CPU, no division on the GPU) | 31a |
| `GPUParticleDrawRange` | 16 | glass review M3: written by `particle_draw_args` (33b), read by `particle_mesh` (33b) at `TF_PARTICLE_DRAW_RANGE`: `u32 base` (0) first draw-order entry drawn; `u32 count` (4) entries drawn; `u32 alive` (8) alive particles this step; `u32 reserved` (12). Under the one cap contract of directive R12 (ticket 12's static reservation of 2 × particle capacity) `base = 0` and `count = alive`: particles are never capped in the draw | 33b |
| `GPUDecal` | 128 | `float worldToDecal[12]` (0) three rows of the affine matrix, row r at words 4r..4r+3: `decal_r = dot(row_r.xyz, P) + row_r.w`, box = [−0.5, 0.5]³, uv = decal.xy + 0.5, projector axis = decal z; `float baseColor[4]` (48); `float emissive[3]` (64); `float opacity` (76); `float normalScale` (80); `float roughness` (84); `float metallic` (88); `float occlusion` (92); `u32 reserved[2]` (96) **A10: angle fade is out of F16, both words written 0** (doctest); `u32 baseColorTex` (104); `u32 normalTex` (108); `u32 ormTex` (112) occlusion R, roughness G, metallic B; `u32 emissiveTex` (116); `u32 flags` (120) `DECAL_CHANNEL_BASE_COLOR = 1`, `DECAL_CHANNEL_NORMAL = 2`, `DECAL_CHANNEL_ROUGHNESS = 4`, `DECAL_CHANNEL_METALLIC = 8`, `DECAL_CHANNEL_OCCLUSION = 16`, `DECAL_CHANNEL_EMISSION = 32`, `DECAL_FLAG_ATTACHED = 256`; `u32 instanceSlot` (124) scene-store slot when attached, else `0xFFFFFFFF` | 36 |
| `GPUDecalFrame` | 80 | `decals` (0) and `tileMasks` (8): GPU addresses (`u64` on the CPU, typed `const device` pointers in MSL, pattern `gpu_types.h:1371-1382`); `u32 count` (16); `u32 tilesX` (20); `u32 tilesY` (24); `u32 flags` (28); `float rayDx[3]` (32); `float mipScale` (44); `float rayDy[3]` (48); `u32 width` (60); `float ray00[3]` (64); `u32 height` (76). **Ray convention:** world space, unnormalised, origin the camera position; for the integer pixel (x, y) of the render target (y down) the ray through its CENTRE is `r(x, y) = ray00 + x·rayDx + y·rayDy` (so `ray00` is the ray through the centre (0.5, 0.5) of pixel (0, 0); no further half-pixel term is added) | 37 |
| `GPUOpaquePyramidParams` | 32 | `u32 srcSize[2]` (0); `u32 dstSize[2]` (8); `u32 dstLevel` (16); `u32 levels` (20); `u32 corrupt` (24) `OPAQUE_PYRAMID_CORRUPT_NONE = 0`, `OPAQUE_PYRAMID_CORRUPT_BOX = 1`; `u32 pad` (28) | 23 |
| `GPUTransparencyParams` | 144 | `float inverseViewProjection[16]` (0); `u32 width` (64), `u32 height` (68) accumulation target = scene depth size; `u32 regionWidth` (72), `u32 regionHeight` (76) active region; `u32 flags` (80) `TRANSPARENCY_PARAM_SUN_RT = 1`, `TRANSPARENCY_PARAM_SUN_CSM = 2`, `TRANSPARENCY_PARAM_GI = 4`, `TRANSPARENCY_PARAM_FOG = 8`, `TRANSPARENCY_PARAM_REACTIVE = 16`, `TRANSPARENCY_PARAM_INDEXED = 32`, `TRANSPARENCY_PARAM_PARTICLE_SORT = 64`, `TRANSPARENCY_PARAM_PHYSICAL_GI = 128` (copy of the resolve's bit 16: physical GI owns the diffuse ambient; 14a, directive N25); `u32 lightLimit` (84); `u32 sunIndex` (88) `0xFFFFFFFF` = none; `u32 debugMode` (92) 0 off, 1 rows (09a), 2 overflow (10); `float environment[3]` (96); `float reactiveLimit` (108); `u32 pyramidLevels` (112) 0 = absent; `u32 candidateCapacity` (116); `u32 particleCapacity` (120); `u32 rows` (124); `float sunAngularRadius` (128) rad, the value the resolve passes (`shaders/visibility_resolve.metal:285`) (14a, 15a); `u32 corrupt` (132) `TRANSPARENCY_CORRUPT_*` below, 0 = none; `u32 skewIterations` (136) `--debug-oit-skew N` (09b), 0 otherwise; `u32 reserved` (140) | 09a |
| `GPUTransparentCounters` | 32 | written by "Meshlet candidates" behind `kTransparency`, read back like `GPUMeshletCounters` (`MeshRenderer::counters`, `mesh_renderer.h:139`): `u32 candidates` (0) transparent meshlets this frame; `u32 overflow` (4) 1 = the transparent list overflowed (joint gate); `u32 trianglesDrawn` (8) triangles of the admitted transparent instances (whole meshes); `u32 trianglesCapped` (12) triangles of the instances skipped by the cap (12); `u32 instancesCapped` (16); `u32 unsortedRegions` (20) 1 = the transparent region exceeded the sort limit this frame (11); `u32 reserved[2]` (24) | 08 |
| `FrameConstants` | 192 → 200 | existing fields unchanged; appended `decalFrame` (192): GPU address of the frame's `GPUDecalFrame`, 0 without decals | 37 |
| `GPUMeshletCullParams` | 272 → 288 | existing fields unchanged; appended `u32 transparentTriangleBudget` (272) = `TRANSPARENT_TRIANGLE_CAP − PARTICLE_TRIANGLES_PER_PARTICLE × particle capacity` (directive R12: the one cap contract; 0 pool ⇒ the whole cap; written by 08 / 12; the particle term is 0 until ticket 33b passes the scene's pool capacity through `MeshRenderer::setParticleCapacity`); `u32 reserved[3]` (276) | 12 |
| `GPUMaterialExt1` | 80 (unchanged) | existing fields unchanged; `float dispersion` (68) replaces `pad[0]`; `u32 pad[2]` (72) | 29 |
| `OitBlendingArray` (`oit_layout.h`) | 48 | **A4 / decision 01: eight named members**, each `[[raster_order_group(0)]]`, no arrays, no nested struct: `half4 c0` (0), `half4 c1` (8), `half4 c2` (16), `half4 c3` (24) premultiplied signed colour (rgb) and transmittance (a), row 0 nearest; `float z0` (32), `float z1` (36), `float z2` (40), `float z3` (44) reverse-Z depth, +0 = empty row, sign bit of `z3` = overflow mark (10). MSL `static_assert(sizeof(OitBlendingArray) == 48)`; C++ mirror for size and offsets only: `u16 c0[4], c1[4], c2[4], c3[4]; float z0, z1, z2, z3;` | 09a |

Transparency pass argument tables (frozen here before 14a–17 start; declared as `PHOSPHOR_GPU_CONSTANT` in the new portable header
`src/renderer/transparency_bindings.h` created by THIS ticket; OIT review m3: the MSL-side `static_assert` of every value, the pattern of
`shaders/meshlet.metal:36-40`, lives in a new `shaders/transparency_bindings_check.metal` created by THIS ticket (globbed into the
metallib, `cmake/App.cmake:53`; it holds only the include and the asserts), because `shaders/transparency.metal` does not exist before
09a, which includes the header; later tickets bind and read these slots, they never re-declare them (OIT review
M1: 14a references this header and these tables and keeps only its `TRANSPARENCY_FRAGMENT_ARGS` macro); every slot not listed is unbound
and never read):

| slot | name | "Transparency arguments" (meshlet draws: Object, Mesh, Fragment; resolve fragment) | "Transparency indexed arguments" (13b's ICB execution: Vertex, Fragment; the ICB inherits buffers, `gpu_scene_buffers.cpp:123`) | filled by |
|---|---|---|---|---|
| buffer 0 | `MR_FRAME` | `FrameConstants` (the frame's, or 14a's copy with the selected `lightCount`) | same | 09b / 14a |
| buffer 1, 2, 3 | `MR_VERTICES`, `MR_INSTANCES`, `MR_MATERIALS` | `GPUVertex[]`, `GPUInstance[]`, `GPUMaterial[]` | same (the `forward_vs` slots, `forward_plain.inc:18-49`) | 09b |
| buffer 4, 5 | `MR_LIGHTS`, `MR_TEXTURES` | `GPULight[]` (frame list or 14a's selected list), `TextureHandle[]` | same | 09b / 14a |
| buffer 6 | `MR_MESHLETS` | `GPUMeshlet[]`; the particle draw rebinds `GPUParticle[]` (current state) | `u32 visible[]` (the `forward_vs` slot) | 09b / 33b |
| buffer 7, 8, 9 | `MR_MESHLET_VERTICES`, `MR_MESHLET_TRIANGLES`, `MR_BOUNDS` | meshlet vertices, meshlet triangles, `GPUMeshletBounds[]`; the particle draw rebinds `GPUParticleLit[]`, `u32` draw-order list, `GPUParticleParams` | 7: previous `GPUInstance[]` as the forward pass binds it; 8 `TF_INDEXED_ADMITTED`: `u32 tAdmitted[]` (per scene-store slot, 0 = skipped by the 4 M cap, read by `transparency_vs`; bound by 12, unbound before); 9 unbound | 09b / 33b; 12 (slot 8) |
| buffer 10 | `MR_PARAMS` | `GPUMeshletCullParams`; the particle draw rebinds `GPUEmitter[]` | unbound | 09b / 33b |
| buffer 11, 12 | `MR_RANGE`, `MR_LIST` | transparent `GPUMeshletDrawRange`, transparent candidate list (08 / 11) | unbound | 09b |
| buffer 13 | `TF_PARTICLE_DRAW_RANGE` | unbound in surface draws; the particle draw binds `GPUParticleDrawRange` (glass review M3) | unbound | 33b |
| buffer 14 | `TF_PARTICLE_DRAWN` | unbound in surface draws; the particle draw binds `device atomic_uint[4]` (word 0 = particles emitted by the mesh stage, words 1–3 reserved; `particles.drawn_last`, 03) | unbound | 33b |
| buffer 15 | — | unbound (the transparent object stage writes no B flags, counters or decisions) | unbound | — |
| buffer 16 | `TF_COUNTERS` | blending-array counters (`device atomic_uint[4]`, resolve fragment only: covered, overflow, 2 reserved) | unbound | 10 |
| buffer 17 | `TF_PARAMS` | `GPUTransparencyParams` (Mesh, Fragment, resolve, composite) | same | 09a |
| buffer 18, 19 | `TF_TLAS`, `TF_IFT` | TLAS, intersection function table of the render pipeline (`setResource`) | same | 15a |
| buffer 20 | `TF_SHADOW` | `GPUShadowParams` | same | 15a / 15b |
| buffer 21, 22 | `TF_PROBE_GRID`, `TF_PROBE_STATES` | `GPUProbeGridParams`, `GPUProbeState[]` | same | 16 |
| buffer 23, 24, 25 | `TF_FOG_PARAMS`, `TF_FOG_INTEGRATED`, `TF_FOG_CELLS` | `GPUFogParams`, integrated fog buffer, filtered injection buffer (the two `fog_apply` reads) | same | 17 |
| buffer 26, 27 | `TF_RASTER_0`, `TF_RASTER_1` | reserved for the raster transport (a ticket of 24–29 that needs one names its content here first) | same | — |
| texture 0 | `MR_TEX_HIZ` | Hi-Z history after "Hi-Z final" (object stage) | unbound | 09b |
| texture 1, 2 | `TF_TEX_IRRADIANCE`, `TF_TEX_MOMENTS` | DDGI irradiance, DDGI moments | same | 16 |
| texture 3–6 | `TF_TEX_CASCADE0..3` | CSM cascades 0–3 | same | 15b |
| texture 7 | `TF_TEX_PYRAMID` | opaque colour pyramid | same | 26 |
| texture 8 | `TF_TEX_OPAQUE_DEPTH` | opaque depth copy (R32F; single owner 23b, directive A8) | same | 27b, 28, 35b |
| texture 9 | `TF_TEX_RESERVED` | reserved | same | — |

Both tables: `TF_BUFFER_BIND_COUNT = 28`, `TF_TEXTURE_BIND_COUNT = 10` (within the Metal per-stage limit of 31 buffers). Every
Transparency fragment entry (`transparency_unlit_fs` 09b, `transparency_lit_fs` / `transparency_lit_rt_fs` 14a / 15a, the raster-transport
entries of 26 / 27) takes the one stage-out struct of `transparency_mesh` / `transparency_vs` (owned by 09b, directive N7), `bool
frontFacing [[front_facing]]`, `OitBlendingArray ib [[imageblock_data]]` and only the slots above; the meshlet and indexed tables agree
on every slot a transparent-surface fragment reads (0, 3, 4, 5, 17–27, textures 1–9; OIT review m4: buffer 16 `TF_COUNTERS` is read by
the resolve fragment only and is unbound in the indexed table, and 13 / 14 belong to the particle draw).

"Transparency composite arguments" (the compute table of the composite kernel of 09a, `StageDispatch`; same header, same
`static_assert` pattern; planner decision 4, round 2): buffers — 15 `TF_COUNTERS_READBACK` (the frame slot's 16-byte shared readback
that thread (0, 0) fills, ticket 10), 16 `TF_COUNTERS` (the persistent blending-array counters, copied and zeroed, 10), 17 `TF_PARAMS`,
23–25 `TF_FOG_PARAMS`, `TF_FOG_INTEGRATED`, `TF_FOG_CELLS` (17); textures — 0 `TF_COMPOSITE_HDR` (the HDR, `read_write`, 09a), 1
`TF_COMPOSITE_ACC` (the transparent accumulation, read, 09a), 2 `TF_COMPOSITE_DEPTH` (scene depth, read, 17), 3
`TF_COMPOSITE_REACTIVE_IN` (incoming reactive mask, read, 20a), 4 `TF_COMPOSITE_REACTIVE_OUT` (reactive mask with transparents, write,
20a); `TF_COMPOSITE_TEXTURE_BIND_COUNT = 5`, buffers created with `TF_BUFFER_BIND_COUNT`; every other slot unbound.

Constants:
- `oit_layout.h`: `OIT_ROWS = 4`, `OIT_TILE_WIDTH = 32`, `OIT_TILE_HEIGHT = 16`, `OIT_EXPLICIT_BYTES = 48`, `OIT_ACCUMULATION_BYTES = 8`
  (RGBA16F), `OIT_SAMPLE_BYTES = 56`, `IMAGEBLOCK_SAMPLE_LIMIT = 64`, `IMAGEBLOCK_TILE_MEMORY_LIMIT = 32768`.
  **`imageblockFits(u32 tileWidth, u32 tileHeight, u32 explicitBytes, std::span<const u32> colourBytes)`** (the spec's form,
  `spec.md:260-262`; the rounding is inside the predicate): `sample = explicitBytes + roundUp8(Σ colourBytes)`; fits iff (tileWidth,
  tileHeight) ∈ {(32, 32), (32, 16), (16, 16)} (the measured tiles, decision 01) AND `sample <= 64` AND `tileWidth · tileHeight · sample
  <= 32768`. Companion `imageblockSampleBytes(explicitBytes, colourBytes)` returns `sample`. `colourBytes` are bytes per pixel of each
  colour attachment (RGBA8Unorm 4, RGBA16Float 8, RGBA32Float 16, R8Unorm 1); the depth attachment is never passed (it costs nothing, S1
  set D). The table of formats accepted for an explicit-imageblock pass (decision 01 answer 3) is ticket 07's.
- `gpu_types.h`, bits of the reserved constant `TRANSPARENCY` (28; undefined ⇒ 0 ⇒ code absent): `TRANSPARENCY_BLEND = 1` (blended
  surfaces: candidate split, opaque overflow skip), `TRANSPARENCY_RASTER_TRANSPORT = 2` (raster-transport surfaces),
  `TRANSPARENCY_ROUTE_TRANSMISSIVE = 4` (set with bit 1 when `--transmission raster` routes every transmissive material, ticket 24; glass
  review m8: bit 2 implies bit 1, bit 1 may be set without bit 2 — raster-transport instances without the routing of every transmissive
  material, e.g. liquids under `auto`, values 2, 3, 10, 11 — and the rule that sets bit 1, "while `rasterTransportInstances() > 0`", is
  24's),
  **N6: `TRANSPARENCY_FRAGMENT = 8`** — set ONLY on Transparency-pass pipelines (meshlet, indexed, particles); the opaque overflow pipelines
  (visibility fallback, receiver prepass, DI receivers) and the candidate kernels carry bits 0–2 only. `shadeSurface`'s raster-transport
  edit (omit the environment-along-refraction term, return `transmittedWeight`, ticket 26) is keyed on bit 3, never on bit 1.
- `gpu_types.h`, bits of the reserved constant `DECALS` (29; undefined ⇒ 0 ⇒ no decal code; decals review, directive R1): `DECALS_APPLY =
  1` (the product value, 38b1); debug-only bits, compiled only for their negative controls, never archived or served in product runs:
  `DECALS_DEBUG_NORMAL_LERP = 1u << 8` (40, `--debug-decals-corrupt normal-lerp`), `DECALS_DEBUG_QUAD_DERIVATIVES = 1u << 9` (39,
  `quad-derivatives`), `DECALS_DEBUG_EMISSION_GUIDE = 1u << 10` (40, `emission-guide`).
- `gpu_types.h`, debug-kind index constants (the numeric encoding of ticket 03's option values; 03 owns the names, this ticket the
  values; the parser writes them, shaders and hosts compare against them): `TRANSPARENCY_CORRUPT_NONE = 0`, `_UNSORTED = 1`,
  `_OVERFLOW_OPAQUE = 2`, `_SUN = 3`, `_VISIBILITY = 4`, `_GI_NORMAL = 5`, `_FOG_OPAQUE_DEPTH = 6`, `_CASTER_OPAQUE = 7`, `_TLAS_OPAQUE =
  8`, `_CULL_MIRRORED = 9`, `_LAG = 10`, `_REACTIVE_OFF = 11`, `_REACTIVE_LIMIT_1 = 12`, `_ALWAYS_PRESENT = 13`, `_BLEND_GATE_OFF = 14`
  (written to `GPUTransparencyParams::corrupt` and read by the host switches); `PARTICLE_CORRUPT_NONE = 0`, `_ORDER = 1`, `_SEED = 2`,
  `_DROP = 3`, `_SKIP_GROUP = 4`, `_RESEED = 5` (`GPUParticleParams::corrupt`).
- `gpu_types.h`, others: `DECAL_TILE = 16`, `DECAL_MASK_WORDS = 2`, `PARTICLE_GROUP = 32` (decisions 08, 09); `PARTICLE_SORT_SLICES =
  1024u` (the ONE slice-count constant, glass review m1 / directive S13: the slice bound of ticket 32's counting sort, `(b_max − b_min) >>
  shift < PARTICLE_SORT_SLICES`, first user 32; the round-2 name `PARTICLE_DEPTH_SLICES` is withdrawn); `TRANSPARENT_TRIANGLE_CAP =
  4194304` (decision 03, owner K3), `PARTICLE_TRIANGLES_PER_PARTICLE = 2`. Owner-batch values, constants only, never part of a layout:
  `DECAL_MAX = 64` (F1), `PARTICLE_CAPACITY_DEFAULT = 65536`, `PARTICLE_CAPACITY_MAX = 1048576` (E1), `PARTICLE_EMITTER_SLOTS = 65536`
  (16-bit slot index of `GPUParticle::emitter`, ticket 30), `TRANSPARENT_LIGHT_LIMIT = 8` (decision 06), `TRANSPARENCY_REACTIVE_LIMIT =
  0.9f` (B2; one name, used by 20a).

F16 path matrix: meshlet, indexed overflow, forced Apple9, `--rt on/off`, reconstruction (native, MetalFX temporal; MetalFX temporal
denoised is excluded by owner B3), fog/atmosphere/clouds, mirrored instances, runtime activation, partial render — N/A: no code path reads
the new symbols in this ticket (proof: `rg` of each new name finds only declarations and tests; the grown `FrameConstants` /
`GPUMeshletCullParams` words are written 0 and read by no shader; `dispersion` is the former zero pad). Async-compute and
graph-transients — `visual_check` with each flag, 0 px. Forced Apple9 identity — the 01b forced-Apple9 baseline (directive N2):
`tools/f16_exact.sh` with `EXTRA="--force-family apple9 --pipeline-sync"` byte-identical to `build/f16-baseline/exact-apple9`. Scenes
without the feature — all scenes: identity below.

Reference: the measured capacity tables. B-15 (RGBA8Unorm attachment, reported = explicit + 8: `docs/APPLE_SOC_PLAYBOOK.md:153-157`,
`bench/results/m5max-macos27.2.json:33008,32933,34887,34812,36766,36691`), F16-S3 (`bench/results/f16-spike/f16-s3-cost.json`,
`sample_length.*` with `sentinel_err.*`) and F16-S1 (`bench/results/f16-spike/m5max-macos27.2-f16-s1.json`, 315 cases, 0 mismatches,
decision 01). Doctest rows as (tile, explicit, colour attachments → fits): (32×32, 24, [RGBA8]) fits, (32×32, 28, [RGBA8]) no; (32×16,
56, [RGBA8]) fits, (32×16, 60, [RGBA8]) no; (16×16, 56, [RGBA8]) fits, (16×16, 60, [RGBA8]) no; (32×16, 48, [RGBA16F]) fits; (32×16, 48,
[RGBA32F]) fits (64); (32×32, 24, [RGBA16F]) fits; (32×32, 24, [RGBA32F]) no (40 B × 1024 > 32 KiB: silent failure measured); (16×16, 56,
[RGBA16F]) fits (64); (16×16, 56, [RGBA32F]) no (72); (16×16, 50, [RGBA16F]) fits (58); (16×16, 50, [RGBA32F]) no (66); plus the S1
hold-outs (32×32, 24, [R8, R8]) fits, (32×32, 28, [R8, R8]) no (rounded 8). Independent validation of the layouts: ticket 07 compares
`OIT_SAMPLE_BYTES` with `imageblockSampleLength()` of the real pipeline.

Gates (no decision-12 id applies; these are contract checks):
- [x] Every size and offset of the two tables is asserted (`static_assert` for sizes, doctest `offsetof` for every field, including the
      eight blending-array members, `GPUParticleParams::inverseViewProjection` at 192, `GPUParticleDrawRange` and
      `GPUMaterialExt1::dispersion` at 68) — negative control `layout-canary` (run once, recorded, not committed): a `u32` inserted before
      `GPUParticle::lifetime` must fail the build at the size assert; `GPUDecal::roughness` and `metallic` swapped must fail the doctest
      (the size assert alone passes).
- [x] `sizeof(FrameConstants) == 200`, `offsetof(decalFrame) == 192`, `sizeof(GPUMeshletCullParams) == 288`,
      `offsetof(transparentTriangleBudget) == 272`, every earlier offset of both unchanged (doctest lists them all); the three
      `SurfaceInput` members are read by nothing in this ticket (OIT review m2: the names `pixel`, `instanceSlot`, `geometricNormal` occur
      throughout `shaders/`, e.g. `forward_surface.inc:51`, so a bare `rg` cannot decide it): `git diff 06750122 -- shaders/` adds the
      three members in the `SurfaceInput` declaration (`material_shading.h:36-52`) and no other added line contains `.pixel`,
      `.instanceSlot` or `.geometricNormal` on a `SurfaceInput` value (the six construction sites are untouched) — negative control: a
      local patch adding `surface.instanceSlot` to `forward_surface.inc:134`'s initialiser is reported by the diff check. The rule "read
      only behind `kDecals`" is enforced by 38b1, whose added reads are each inside an `if (kDecals …)` block (its review rule).
- [x] `GPUMaterial` 80 B, `GPUDISurface` 96 B, `RtPayload` 128 B, `RtPayloadLite` 16 B, `GPUMaterialExt1` 80 B unchanged (decision 13) —
      negative control: a word added to `RtPayloadLite` must fail the shader build at the new assert (macOS only: MSL is compiled only there).
- [x] The six material flags are distinct single bits below bit 8; the four `TRANSPARENCY_*` bits are distinct single bits below 16; the
      four `DECALS_*` values are distinct and the debug bits do not include bit 0; `FEATURE_UNION_DECALS` is outside `MATERIAL_FEATURES_ALL`
      and differs from the two existing markers — negative control: `MATERIAL_FLAG_BLEND` set to `1u << 3` must fail the assert at
      `gpu_types.h:73-75`.
- [x] Corruption constants: `RT_CORRUPT_*` values distinct (0–4), `SHADOW_CORRUPT_*` distinct (0–5), `RT_TRANSMITTANCE_*` distinct single
      bits, `TRANSPARENCY_CORRUPT_*` 0–14 and `PARTICLE_CORRUPT_*` 0–5 distinct and equal to ticket 03's parser table (doctest shared with
      03) — negative control: the doctest's copy with `SHADOW_CORRUPT_BLEND_DEPTH = 3` (18b's original proposal) must fail on
      `SHADOW_CORRUPT_HISTORY`.
- [x] Candidate-kernel slots: `MB_*` (0–13) and `MB_T_*` (14–20) distinct and below `MB_T_BIND_COUNT`; `MB_BIND_COUNT` still 14 —
      negative control: the doctest's copy with `MB_T_RANGE = 13` must fail.
- [x] `imageblockFits` returns the 16 rows above — negative control: a predicate without `roundUp8` must disagree with (32×16, 60,
      [RGBA8]) and (32×32, 28, [R8, R8]); one that ignores the tile memory fails on (32×32, 24, [RGBA32F]); one that always returns true
      fails the 7 "no" rows.
- [x] 12 constants are accepted, the 13th throws; the test is written first and fails on the unchanged tree (a 9th constant is dropped
      silently, `pipeline_desc.cpp:14`) — negative control `thirteenth-constant`: `CHECK_THROWS_AS(desc.constant(…), std::logic_error)`.
- [x] `gen::kTransparencyConstantIndex == 28`, `gen::kDecalsConstantIndex == 29`; a descriptor that sets neither keeps its canonical
      string (literals of `tests/test_pipeline_key.cpp:141,149,163` unchanged) — negative control: a descriptor with `c28:u=1` has another key.
- [x] Argument-table doctest: the constants of `transparency_bindings.h` equal the two tables and the composite table above, no two
      names of one table share a slot, every slot a transparent-surface fragment reads (0, 3, 4, 5, 17–27, textures 1–9; not 16, which
      the indexed table leaves unbound) has the same content in both tables, the bind counts cover every slot; the same values are
      asserted on the MSL side by `shaders/transparency_bindings_check.metal` (metallib build, macOS) — negative control: the doctest's copy with
      `TF_PARAMS` also assigned to slot 23 (`TF_FOG_PARAMS`) must fail.

Feasibility: sizes are sums of 4-byte scalars and multiples of 16 (8 for `FrameConstants`); the constant budget after F16 is at most 3
axes + salt + 22, 23, 25, 26, 27, 28, 29 = 11 on an indexed-overflow fragment and 21, 22, 23, 24, 25, 26, 27, 29 = 8 on a resolve kernel,
so 12 leaves one free slot. 28 buffer slots and 10 texture slots fit the Metal per-stage limits (31 buffers); the candidate table grows to
21 slots of the 31 allowed.
Identity: 0 px and 0 ULP, both resolve modules (no shading code reads a new symbol; the three `SurfaceInput` members, the renamed
`GPUMaterialExt1` word and the two grown structs change the compiled MSL). Proof: (1) `git diff --exit-code 06750122 --
shaders/pipelines.mtl4-json`; (2) the "pipelines script" tests (`tests/test_pipeline_script.cpp:131-320`) and the key literals pass
unchanged; (3) `tools/visual_check.sh build/release build/reference-f16-base` 0 px on 8 benches, again with
`EXTRA_ARGS=--debug-async-compute`, `--debug-graph-transients` and `--debug-split-encoding`; (4) `tools/f16_exact.sh` 5 PFM
byte-identical (`cmp`) to `build/f16-baseline/exact`, and the forced-Apple9 run identical to `build/f16-baseline/exact-apple9` (N2); (5)
`tools/archive_check.sh` passes and `tools/hitch_check.sh` reports 21 / 21 archive hits, 0 misses; (6) the D2 `PIPELINES` line has the
base's request and hit counts, 0 misses. If any exactness PFM differs by one byte, the cause is localised (struct member or grown struct)
and reported; the `SurfaceInput` members then land with 38b1 using this ticket's text verbatim (the declaration stays this ticket's), and
no other change is absorbed. The metallib bytes change, so the archive is rebuilt from the unchanged script.
Determinism: bit-reproducible (compile-time layouts and pure functions).
Cost: `PipelineDesc` grows by 4 × 8 B on the CPU (`FunctionConstant`, `pipeline_desc.h:31-36`). STRUCT GROWTH FLAGGED: `FrameConstants`
192 → 200 B (8 bytes more in each per-pass upload) and `GPUMeshletCullParams` 272 → 288 B (16 bytes more per frame); no shader reads the
new words without `DECALS` / `TRANSPARENCY`. No growth of `GPUMaterial`, `GPUDISurface`, `GPUMaterialExt1` or an RT payload. D2 band with
`tools/f16_band.py` defaults (5-replica paired rotation, order reversed every replica, median of the per-replica GPU p95 deltas <= 0.10
ms, absolute GPU p95 <= 16.67 ms, quiet gate; directive A1): metallib rebuilt, so the band is run once; 0 GPU allocations.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (2 min, no GPU);
`cmake --build build/linux --target metal_syntax_check` on a non-Apple host (CI) or `zsh tools/syntax_check_macos.sh build/release`
(01a); the identity steps above, each through `python3 tools/gpu_lock.py` (visual_check 4 × 3 min, exactness 2 × 2 min, archive_check and
hitch_check 10 min); `python3 -I tools/f16_band.py run --out build/f16-band/t02 --arm base=build/f16-base/phosphor --arm
new=build/release/phosphor` (≈ 25 min of GPU at full load for 10 runs + rests, quiet window, AC power). Battery: `python3
tools/battery_pause.py --status` before each block, `--rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: one day. If the Apple GPU compiler rejects eight scalar members with `[[raster_order_group(0)]]` inside a header
compiled into the engine metallib (F16-S4 compiled twelve scalar members in its own library), the ticket stops and reports to the
planner: decision 01 fixes this form and the nested-struct form is the measured negative control, so no substitute is chosen here.
Out of this ticket: who sets the flags and writes the words (06, 28, 29, 33b); the graph / executor / pipeline-cache refusal that calls
`imageblockFits` and the accepted-format table (07); the stage-out struct `TransparencyVertexOut` (09b); material description version 2
(06); options, option values, report fields, support ids, capture-signal names (03); the "124-byte" comments (44b); the
`TRANSPARENCY_FRAGMENT_ARGS` macro (14a).

## Findings recorded while writing

1. Decision 09 once said "80-byte `GPUDecal` records"; the spec and decision 09 now say 128 B: followed.
2. Decision 11 and audit R35 said forward pipelines "already carry 8" constants: the largest set in the committed archive script is 6
   (`0,1,2,22,25,26`); 8 is reachable only with a non-zero salt plus 22, 25, 26, 27. The raise to 12 is still needed (11 after F16).
3. The `GPUMeshletCullParams` growth is new in round 1: the 4 M cap of decision 03 is counted per frame in "Meshlet candidates" (spec
   pass table), and the budget left for surfaces depends on the scene's particle capacity, a per-scene value that no existing word of the
   candidate kernels' table carries.
4. Round 2: 18b's proposed `SHADOW_CORRUPT_BLEND_DEPTH = 3` collides with `SHADOW_CORRUPT_HISTORY` (`gpu_types.h:835`); frozen as 5.

## Round 1 changes

- OIT lane: M1 (eight named members `c0..c3`, `z0..z3`, decision 01), M8 (Transparency argument tables per stage, fragment inputs,
  `physicalGI` and `sunAngularRadius` fields), m4, m7 (`imageblockFits` takes the colour attachment bytes and rounds inside); B2 / A3
  support (`TRANSPARENT_TRIANGLE_CAP`, `transparentTriangleBudget`, `GPUTransparentCounters`); M4 / C-M9 support
  (`MESHLET_CULL_TRANSPARENT_UNSORTED`); B3 / A1 (band text: 5 replicas).
- Glass and particles lane: M1 / N6 (`TRANSPARENCY_FRAGMENT` bit 3), M7 / N13 (`GPUParticleParams` 256 B with `inverseViewProjection`),
  B1 / A8 (texture 8 = the single opaque depth copy of 23b), B2 / N7 (one fragment input layout, stage-out struct owned by 09b).
- Decals and closure lane: M16 / A10 (angle fade out, `reserved[2]` written 0), m2 (ray convention of `GPUDecalFrame`), m18 (`SurfaceInput`
  members owned here).
- Writer findings P-F7, P-F8, D-B2, D-m2, D-m11, G-B2, F-M6, F-M7 kept; dependencies (N17).

## Round 2 changes

- Directive R1 (single owner): added every layout word and constant other lanes cite — `GPUMaterialExt1::dispersion` at 68 (glass review
  M2, ticket 29); `RT_CORRUPT_BLEND_OPAQUE`, `RT_TRANSMITTANCE_BLEND_OPAQUE` (18a) and `SHADOW_CORRUPT_BLEND_DEPTH` = 5, renamed from 18b's
  colliding 3 (OIT review M2); the `DECALS` bits `DECALS_APPLY`, `DECALS_DEBUG_NORMAL_LERP`, `DECALS_DEBUG_QUAD_DERIVATIVES`,
  `DECALS_DEBUG_EMISSION_GUIDE` (38b1, 39, 40) and `FEATURE_UNION_DECALS` (38b1); `PARTICLE_SORT_SLICES` (32); the candidate-kernel slots
  `MB_T_*`, `MB_T_BIND_COUNT`, `TRANSPARENT_SORT_MAX` and the `MB_GROUP_SUMS` layout (OIT review m5: 12's `tAdmitted` gets
  `MB_T_ADMITTED`, 11's slot channel is stated); the particle draw slots `TF_PARTICLE_DRAW_RANGE`, `TF_PARTICLE_DRAWN` and the struct
  `GPUParticleDrawRange` (glass review M3); the composite compute table (`TF_COUNTERS_READBACK`, `TF_COMPOSITE_HDR`,
  `TF_COMPOSITE_ACC`, `TF_COMPOSITE_DEPTH` for 17, `TF_COMPOSITE_REACTIVE_IN` / `_OUT` for 20a; planner decision 4); the debug-kind index constants `TRANSPARENCY_CORRUPT_*`, `PARTICLE_CORRUPT_*` matching 03; every
  flag written with its full name.
- Directive R12 / glass review B2: `transparentTriangleBudget` is the one particle cap contract; the capacity is passed by 33b (not 33a);
  `GPUParticleDrawRange` draws every alive particle.
- OIT review M1: the Transparency tables and `GPUTransparencyParams` stay this ticket's; 14a keeps only its macro.
- OIT review m15: `scene_renderer.cpp:232` added to the `FrameConstants` copies. Decals review m20: the 16-byte heading exempts
  `FrameConstants` (200 B, 8-byte aligned).
- Blocked by split into 01a / 01b (R6); Blocks line lists 03 and the split tickets.


## Round 2 late additions (planner, from the 23–35 lane)

- `OPAQUE_PYRAMID_CORRUPT_NONE = 0`, `OPAQUE_PYRAMID_CORRUPT_BOX = 1` (ticket 23), in `GPUOpaquePyramidParams::corrupt` at offset 24.
- `PARTICLE_SORT_SLICES = 1024u` (first user 32; round 3: the only slice-count name, listed in Constants), `PARTICLE_REST_TOLERANCE =
  0.001f` (34), shared C++/MSL constants.
- `GPUParticleParams::sortNear` / `sortFar` are written 0 by F16 (reserved for a later range-adaptive slicing; the slices come from the
  float bit pattern of the view depth, ticket 32).

## Round 3 changes

- Directive S13 / glass review m1: one slice-count name, `PARTICLE_SORT_SLICES = 1024u` (32's), in Constants and in the
  `GPUParticleParams::sortSlices` row; `PARTICLE_DEPTH_SLICES` withdrawn.
- Directive S13 / decals review m4: `struct GPUDecalFrame;` forward-declared before `FrameConstants` for the MSL typed pointer;
  `SurfaceInput` has 6 construction sites (listed), not 8.
- OIT review m2: the `SurfaceInput` read rule is checked by the shader diff of this ticket (no added access), with a negative control;
  "read only behind `kDecals`" is 38b1's review rule.
- OIT review m3: the MSL `static_assert`s of `transparency_bindings.h` live in a new `shaders/transparency_bindings_check.metal` created
  here (09a's `transparency.metal` does not exist yet).
- OIT review m4: the slot-equality list and its doctest exclude buffer 16 (resolve only, unbound in the indexed table): 0, 3, 4, 5,
  17–27, textures 1–9.
- Glass review m8 (asked of 24; the bit meaning is 02's): bit 2 implies bit 1, bit 1 may be set alone; the setting rule is 24's.
- Directive S14: exception argued in Status (about 1.5 days) with the split point 02a / 02b named.
- Directive S13: Blocks regenerated as the reverse of the Blocked-by lines (04, 19, 20a, 20b, 46 added; 26 and 27b name 02 since this round's
  glass corrections; 14b, 23b, 27, 31b, 33a, 38a–38c, 40, 41 removed: their lines do not name 02).
