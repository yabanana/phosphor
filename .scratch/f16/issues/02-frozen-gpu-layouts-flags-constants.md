# 02: Frozen GPU layouts, flags and function-constant budget
Roadmap: F16.1–F16.4   Blocked by: —   Blocks: 06, 07, 23, 30, 36 (each reads a layout or a constant frozen here) and through them every later ticket
Status: ready — nothing written yet. One contract owner; later tickets only READ these layouts (a ticket that needs another field stops and
comes back here: the reserved words below exist for that). Amended once already, before any code, with the requests of the consumer
tickets 20, 23, 24, 30, 31, 37 and the planner's dispositions P-F7, P-F8, D-B2, D-m2, D-m11 of `reviews/writer-findings.md` (marked ◆).

Objective: one reviewed change in which every F16 GPU layout, material flag, shared constant and reserved function constant exists with its
`static_assert` and doctest, a pipeline descriptor accepts 12 function constants and a 13th is a hard error, and no existing image, pipeline
key or archive script changes.

Contracts touched:
- `src/renderer/gpu_types.h:60-75` (material flags and their disjointness assert): add `MATERIAL_FLAG_BLEND = 1u << 4` and
  `MATERIAL_FLAG_SCENE_THICKNESS = 1u << 5`; extend the assert at `:73-75` to the six flags and add "every flag < 1u << MATERIAL_FEATURE_SHIFT"
  (`:83`). Free bits before: 4–7 and 17–31 (code map 1, section 2). `GPUMaterial` stays 80 B (`:107-124`).
- `src/renderer/gpu_types.h` end of file (before the namespace closes): section "F16" with the five structs below, each with
  `PHOSPHOR_STATIC_ASSERT(sizeof…)` (`:18-24`; the macro is empty in MSL, so the C++ side is the check and scalars keep both sides equal),
  and the constants below as `PHOSPHOR_GPU_CONSTANT`.
- ◆ `src/renderer/gpu_types.h:475-515` (`FrameConstants`, assert at `:515`): one GPU address `decalFrame` appended, 192 → 200 B (struct
  growth, flagged under Cost). CPU copies that follow by `sizeof`: `src/app/engine.cpp:1648-1660`,
  `src/platform/metal/shadow_passes.h:20`, `visibility_renderer.h:150`, `acceleration_structures.h:33`, `rt_visibility_check.h:83`.
- ◆ `shaders/material_shading.h:36-52` (`SurfaceInput`, MSL only): three members with defaults, as `volumeScale` and `vertexColor` have
  (`:47,50`), so that the 8 construction sites compile unchanged: `uint2 pixel = uint2(0)`, `uint instanceSlot = ~0u`,
  `float3 geometricNormal = float3(0.0f)`. Read only behind `kDecals`.
- New `src/renderer/oit_layout.h` (shared C++/MSL, includes `gpu_types.h` only): blending-array struct, constants, `imageblockFits`.
- `shaders/rt_common.h:54-59`: `static_assert(sizeof(RtPayloadLite) == 16, …)` after the struct, as `:47` does for `RtPayload` (MSL
  `static_assert` works there). The spec puts this assert in this ticket; the stale "124-byte" comments of D03 stay in ticket 44.
- `shaders/variants.def:69` (end of the reserved block; rule at `:22-26`): `reserved TRANSPARENCY uint 28`, `reserved DECALS uint 29`, with
  their meaning; `tools/variant_gen/variant_gen.cpp:214-217` then emits `gen::kTransparencyConstantIndex` / `kDecalsConstantIndex` and
  `:274-280` the MSL `FC_TRANSPARENCY`, `kTransparency`, `FC_DECALS`, `kDecals` (undefined ⇒ 0). Index bound `:139` (0..30) holds; 28 and
  29 are used nowhere (`rg "function_constant\((28|29|30)\)" shaders src bench`: no hit); 30 stays free.
- `src/pipeline/pipeline_desc.h:38` `MAX_FUNCTION_CONSTANTS` 8 → 12 (array at `:75`); `src/pipeline/pipeline_desc.cpp:12-17`
  `PipelineDesc::constant`: the `assert` + silent `return *this` becomes `throw std::logic_error` naming the function, the index and the
  limit (the project already throws from portable code: `src/rendergraph/pass_context.h:35`). `src/pipeline/forward_variants.cpp:196-201`
  writes the array directly (3 axes + salt): add `static_assert(gen::kAxisCount + 1 <= MAX_FUNCTION_CONSTANTS)`.
- Consumers of the constant array (unchanged behaviour, re-read): `src/pipeline/pipeline_key.cpp:64-87` (the key string lists only the
  `constantCount` constants in declaration order: the array size is not in the key), `src/platform/metal/pipeline_cache.cpp:86`, `:442-446`
  (`SPECULAR_MS` appended through `constant()`), `:511`, `src/pipeline/forward_variants.cpp:106-114,120-127,166-173`,
  `tests/test_pipeline_script.cpp:125,152`.
- Tests: new `tests/test_f16_layouts.cpp` (pattern of `tests/test_material_extension_pack.cpp:22-63`: sizes and every offset below);
  `tests/test_pipeline_key.cpp:126-135` gains the 12 / 13 constant cases; `tests/test_forward_variants.cpp:151-152` pattern for the two indices.
- Future consumers: 06 (`MATERIAL_FLAG_BLEND`), 28 (`MATERIAL_FLAG_SCENE_THICKNESS`), 07 and 09 (`oit_layout.h`, `GPUTransparencyParams`),
  08 / 09 / 24 (`TRANSPARENCY`), 30 / 31 / 33 (`GPUEmitter`, `GPUParticle`, `GPUParticleParams`), 35 (`GPUParticleLit`), 36–41 (`GPUDecal`),
  37 / 38 / 39 (`GPUDecalFrame`, `FrameConstants::decalFrame`, the `SurfaceInput` members), 23 (`GPUOpaquePyramidParams`), 38 (`DECALS`).

Frozen layouts (scalars only; offsets in bytes; reserved words are written 0):

| struct | size | fields (offset) |
|---|---|---|
| `GPUParticle` | 48 | `float position[3]` (0) world m; `float age` (12) s; `float velocity[3]` (16) world m/s; `float lifetime` (28) s, dead when age >= lifetime; `u32 birthIndex` (32) per-emitter birth counter, the random key with the emitter seed; `u32 emitter` (36) bits 0–15 emitter table index, bits 16–31 emitter generation (low 16 bits); `float size` (40) radius at birth, m; `u32 flags` (44) `PARTICLE_FLAG_DEAD = 1` (set by update, consumed by compaction), `PARTICLE_FLAG_BOUNCED = 2` |
| `GPUParticleLit` | 16 | `float light[3]` (0) incident light of the particle as radiance per unit albedo (written by the lighting kernel of ticket 35); `float sunVisibility` (12) in [0, 1] |
| `GPUEmitter` | 208 | `float localToWorld[16]` (0) column-major, as `GPUInstance::modelMatrix`; `float shapeExtent[3]` (64); `u32 shape` (76) `EMITTER_SHAPE_POINT 0 / SPHERE 1 / BOX 2 / DISC 3`; `float velocity[3]` (80) emitter space m/s; `float spreadAngle` (92) rad; `float lifetimeMin` (96); `float lifetimeMax` (100); `float gravityScale` (104); `float drag` (108) 1/s; `float sizeStart` (112); `float sizeEnd` (116); `float restitution` (120); `float collisionThickness` (124) m; `float colorStart[4]` (128) linear colour, opacity; `float colorEnd[4]` (144); `float emissiveStrength` (160); `float speedJitter` (164); `float sizeJitter` (168); `float softDistance` (172) m, 0 = no soft fade; `u32 seed` (176); `u32 generation` (180); `u32 flags` (184) `EMITTER_FLAG_ADDITIVE 1 / COLLIDE_DEPTH 2 / LIT 4 / VALID 8`; `u32 spawnCount` (188) particles appended this step (CPU); `u32 firstBirthIndex` (192); `u32 reserved0` (196) (◆ the "capacity share" of decision 08 is removed); ◆ `u32 spawnFirst` (200) sum of `spawnCount` over the lower emitter slots; ◆ `float sinSpread` (204) sine of `spreadAngle`, computed on the CPU (no trigonometry on the GPU) |
| `GPUDecal` | 128 | `float worldToDecal[12]` (0) three rows of the affine matrix, row r at words 4r..4r+3: `decal_r = dot(row_r.xyz, P) + row_r.w`, box = [−0.5, 0.5]³, uv = decal.xy + 0.5, projector axis = decal z; `float baseColor[4]` (48); `float emissive[3]` (64); `float opacity` (76); `float normalScale` (80); `float roughness` (84); `float metallic` (88); `float occlusion` (92); ◆ `u32 reserved[2]` (96) (angle fade removed from F16); `u32 baseColorTex` (104); `u32 normalTex` (108); `u32 ormTex` (112) occlusion R, roughness G, metallic B; `u32 emissiveTex` (116); `u32 flags` (120) `DECAL_CHANNEL_BASE_COLOR 1 / NORMAL 2 / ROUGHNESS 4 / METALLIC 8 / OCCLUSION 16 / EMISSION 32`, `DECAL_FLAG_ATTACHED 256`; `u32 instanceSlot` (124) scene-store slot when attached, else `0xFFFFFFFF` |
| `GPUTransparencyParams` | 144 | `float inverseViewProjection[16]` (0); `u32 width` (64), `u32 height` (68) accumulation target = scene depth size; `u32 regionWidth` (72), `u32 regionHeight` (76) active region; `u32 flags` (80) `TRANSPARENCY_PARAM_SUN_RT 1 / SUN_CSM 2 / GI 4 / FOG 8 / REACTIVE 16 / INDEXED 32 / PARTICLE_SORT 64`; `u32 lightLimit` (84); `u32 sunIndex` (88) `0xFFFFFFFF` = none; `u32 debugMode` (92) 0 off, 1 rows, 2 overflow; `float environment[3]` (96); `float reactiveLimit` (108); `u32 pyramidLevels` (112) 0 = absent; `u32 candidateCapacity` (116); `u32 particleCapacity` (120); `u32 rows` (124); `u32 reserved[4]` (128) |
| ◆ `GPUParticleParams` | 192 | per simulation step: `float viewProjection[16]` (0) for the depth collision; `float viewRow[4]` (64) view depth = dot(viewRow.xyz, P) + viewRow.w; `float gravity[3]` (80); `float dt` (92) 0 = paused; `float sunDirection[3]` (96); `float nearPlane` (108); `float sunIrradiance[3]` (112); `float time` (124); `float environment[3]` (128); `u32 capacity` (140); `u32 emitterCount` (144); `u32 totalSpawn` (148); `u32 aliveSource` (152) index of the ping-pong buffer read this step; `u32 flags` (156) `PARTICLE_PARAM_SORT 1 / COLLIDE 2 / SUN_RT 4 / GI 8`; `u32 depthWidth` (160); `u32 depthHeight` (164); `u32 sortSlices` (168); `u32 corrupt` (172) 0 = none, else the `--debug-particles-corrupt` kind; `float sortNear` (176); `float sortFar` (180); `u32 frameIndex` (184); `u32 reserved` (188) |
| ◆ `GPUDecalFrame` | 80 | `decals` (0) and `tileMasks` (8): GPU addresses (`u64` on the CPU, typed `const device` pointers in MSL, the pattern of `gpu_types.h:1373-1382`); `u32 count` (16); `u32 tilesX` (20); `u32 tilesY` (24); `u32 flags` (28); `float rayDx[3]` (32) change of the unnormalised camera ray per pixel in x; `float mipScale` (44); `float rayDy[3]` (48) the same in y; `u32 width` (60); `float ray00[3]` (64) ray of pixel centre (0, 0); `u32 height` (76) |
| ◆ `GPUOpaquePyramidParams` | 32 | `u32 srcSize[2]` (0); `u32 dstSize[2]` (8); `u32 dstLevel` (16); `u32 levels` (20); `u32 pad[2]` (24) (ticket 23) |
| ◆ `FrameConstants` | 192 → 200 | existing fields unchanged; appended `decalFrame` (192): GPU address of the frame's `GPUDecalFrame`, 0 without decals |
| `OitBlendingArray` (`oit_layout.h`) | 48 | MSL: `half4 c [[raster_order_group(0)]] [OIT_ROWS]` (0), `float z [[raster_order_group(0)]] [OIT_ROWS]` (32), attribute placement as the spike compiles it (`bench/f16_spike/shaders/s23_mlab.h:24,46-49`), `static_assert(sizeof == 48)` on the MSL side too; C++ mirror for size and offsets only: `u16 c[OIT_ROWS][4]`, `float z[OIT_ROWS]` |

Constants. `oit_layout.h`: `OIT_ROWS = 4`, `OIT_TILE_WIDTH = 32`, `OIT_TILE_HEIGHT = 16`, `OIT_EXPLICIT_BYTES = 48`, `OIT_ACCUMULATION_BYTES = 8`
(RGBA16F), `OIT_SAMPLE_BYTES = 56`, `IMAGEBLOCK_SAMPLE_LIMIT = 64`, `IMAGEBLOCK_TILE_MEMORY_LIMIT = 32768`;
`imageblockFits(tileWidth, tileHeight, explicitBytes, colourBytes)` = tile is 32×32, 32×16 or 16×16 AND `explicit + colour <= 64` AND
`(explicit + colour) × tileWidth × tileHeight <= 32768`, `explicitBytes` being the `sizeof` of the struct (alignment included).
`gpu_types.h`: `TRANSPARENCY_BLEND = 1`, `TRANSPARENCY_RASTER_TRANSPORT = 2`, ◆ `TRANSPARENCY_ROUTE_TRANSMISSIVE = 4` (bits of the
constant `TRANSPARENCY`; the third is ticket 24's request: set with bit 1 when `--transmission raster` routes every transmissive material); `DECAL_TILE = 16`,
`DECAL_MASK_WORDS = 2`, `PARTICLE_GROUP = 32` (decisions 08, 09). Owner-batch values, constants only, never part of a layout:
`DECAL_MAX = 64` (F1), `PARTICLE_CAPACITY_DEFAULT = 65536`, `PARTICLE_CAPACITY_MAX = 1048576` (E1), `TRANSPARENT_LIGHT_LIMIT = 8`
(decision 06), `TRANSPARENCY_REACTIVE_LIMIT = 0.9f` (B2; ticket 20 calls it `kTransparencyReactiveLimit`: one name, this one).

F16 path matrix: meshlet, indexed overflow, forced Apple9, `--rt on/off`, reconstruction, fog/atmosphere/clouds, mirrored instances, runtime
activation, partial render — N/A: no code path reads the new symbols in this ticket (proof: `rg` of each new name finds only declarations
and tests). Async-compute and graph-transients — `visual_check` with each flag, 0 px. Scenes without the feature — all scenes: identity below.

Reference: the measured capacity tables. B-15 (RGBA8Unorm attachment, reported = explicit + 8: `docs/APPLE_SOC_PLAYBOOK.md:153-157`,
`bench/results/m5max-macos27.2.json:33008,32933,34887,34812,36766,36691`) and F16-S3 (`bench/results/f16-spike/f16-s3-cost.json`,
`sample_length.*` with `sentinel_err.*`: 0 = the tile kernel ran). The predicate reproduces all 14 rows:
(32,32,24,8) fits, (32,32,28,8) no; (32,16,56,8) fits, (32,16,60,8) no; (16,16,56,8) fits, (16,16,60,8) no; F16-S3: (32,16,48,8) fits,
(32,16,48,16) fits (64), (32,32,24,8) fits, (32,32,24,16) no (40 B × 1024 > 32 KiB: silent failure measured), (16,16,56,8) fits (64),
(16,16,56,16) no (72), (16,16,50,8) fits (58), (16,16,50,16) no (66). Independent validation of the layouts: ticket 07 compares
`OIT_SAMPLE_BYTES` with `imageblockSampleLength()` of the real pipeline.

Gates (no decision-12 id applies; these are contract checks):
- [ ] Every size and offset of the table is asserted (`static_assert` for sizes, doctest `offsetof` for every field) — negative control
      `layout-canary` (run once, recorded, not committed): a `u32` inserted before `GPUParticle::lifetime` must fail the build at the size
      assert; `GPUDecal::roughness` and `metallic` swapped must fail the doctest (the size assert alone passes).
- [ ] ◆ `sizeof(FrameConstants) == 200`, `offsetof(decalFrame) == 192`, every earlier offset unchanged (doctest lists them all); the
      default-constructed `SurfaceInput` members are never read without `kDecals` (`rg` of the three names in `shaders/`).
- [ ] `GPUMaterial` 80 B, `GPUDISurface` 96 B, `RtPayload` 128 B, `RtPayloadLite` 16 B unchanged (decision 13) — negative control: a word
      added to `RtPayloadLite` must fail the shader build at the new assert (macOS only: MSL is not compiled elsewhere).
- [ ] The six material flags are distinct single bits below bit 8 — negative control: `MATERIAL_FLAG_BLEND` set to `1u << 3` must fail
      the assert at `gpu_types.h:73-75`.
- [ ] `imageblockFits` returns the 14 measured rows (12 distinct) — negative control: the 6 "no" rows are part of the table (a
      predicate that always returns true fails; one that ignores the tile size fails on (32,32,24,16)).
- [ ] 12 constants are accepted, the 13th throws; the test is written first and fails on the unchanged tree (a 9th constant is dropped
      silently, `pipeline_desc.cpp:14`) — negative control `thirteenth-constant`: `CHECK_THROWS_AS(desc.constant(…), std::logic_error)`.
- [ ] `gen::kTransparencyConstantIndex == 28`, `gen::kDecalsConstantIndex == 29`; a descriptor that sets neither keeps its canonical
      string (literals of `tests/test_pipeline_key.cpp:141,149,163` unchanged) — negative control: a descriptor with `c28:u=1` has another key.

Feasibility: sizes are sums of 4-byte scalars and multiples of 16; the constant budget after F16 is at most 3 axes + salt + 22, 23, 25,
26, 27, 28, 29 = 11 on an indexed-overflow fragment and 21, 22, 23, 24, 25, 26, 27, 29 = 8 on a resolve kernel, so 12 leaves one free slot.
Identity: 0 px and 0 ULP, both resolve modules (no shading code reads a new symbol; ◆ the three `SurfaceInput` members and the grown
`FrameConstants` change the compiled MSL: if any exactness PFM differs by one byte, the `SurfaceInput` members move to ticket 38b behind
`kDecals` and this ticket lands without them). Proof: (1) `git diff --exit-code 06750122 --
shaders/pipelines.mtl4-json`; (2) the "pipelines script" tests (`tests/test_pipeline_script.cpp:131-320`) and the key literals pass
unchanged; (3) `tools/visual_check.sh build/release build/reference-f16-base` 0 px on 8 benches, again with
`EXTRA_ARGS=--debug-async-compute` and `--debug-graph-transients`; (4) `tools/f16_exact.sh` 5 PFM byte-identical (`cmp`) to
`build/f16-baseline/exact`; (5) `tools/archive_check.sh` passes and `tools/hitch_check.sh` reports 21 / 21 archive hits, 0 misses; (6) the
D2 `PIPELINES` line has the same request and hit counts as the base, 0 misses. The metallib bytes change (the generated MSL header gains two
unused constants), so the archive is rebuilt from the unchanged script.
Determinism: bit-reproducible (compile-time layouts and pure functions).
Cost: `PipelineDesc` grows by 4 × 8 B on the CPU (`FunctionConstant`, `pipeline_desc.h:31-36`). ◆ STRUCT GROWTH FLAGGED: `FrameConstants`
192 → 200 B (8 bytes more in each per-pass upload; no shader reads them without `DECALS`). No growth of `GPUMaterial`, `GPUDISurface` or
an RT payload. D2 band A/B/A with `tools/f16_band.py` (metallib rebuilt): median of three GPU p95 deltas <= 0.10 ms, 0 allocations.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (2 min);
`cmake --build build/linux --target metal_syntax_check` on a non-Apple host (CI); the six identity steps above, each through
`python3 tools/gpu_lock.py` (visual_check 3 × 3 min, exactness 2 min, archive_check and hitch_check 10 min); `python3 -I tools/f16_band.py
run --out build/f16-band/t02 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` (5 min, quiet window). Battery:
`tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: one day. If the Apple GPU compiler rejects `half4 c [[raster_order_group(0)]] [4]` inside a header compiled into
the engine metallib (the spike compiled it in its own library), the struct moves to four `half4` + four `float` members with the same
offsets and the ticket records it; no other fallback.
Out of this ticket: who sets the flags (06, 28); the graph / executor / pipeline-cache refusal that calls `imageblockFits` and the
attachment-format table (07); material description version 2 (06); options and report (03); the "124-byte" comments (44).

## Findings recorded while writing

1. Decision 09 says "80-byte `GPUDecal` records"; the spec says 128 B. The field list of decision 09 (matrix, four texture slots, factors,
   channel enables, opacity, angle fade, attachment) does not fit 80 B: this ticket follows the spec.
2. Decision 11 and audit R35 say forward pipelines "already carry 8" constants: the largest set in the committed archive script is 6
   (`0,1,2,22,25,26`, 6 descriptors; `jq` on `shaders/pipelines.mtl4-json`); 8 is reachable only with a non-zero salt plus 22, 25, 26, 27.
   The raise to 12 is still needed (11 after F16).
3. The spec gives `imageblockFits` "colour attachment bytes" without a rule: B-15 measured 8 B for an RGBA8Unorm attachment (not 4), F16-S3
   8 B for RGBA16F and 16 B for RGBA32F. Only these three formats are measured; ticket 07 must refuse any other.
4. The spec cites "decision 01" for the capacity limits and the tile size, and "[D03]" for partial render: neither file exists in
   `decisions/`, F16-S1 and F16-S4 have no source or result, and `docs/opt-log.md` has no "F16 — Spike" record. The numbers used here come
   from B-15 and F16-S3.
5. The spec lists the `RtPayloadLite` assert here while owner item J2 makes D03 conditional: the assert is taken here unconditionally.

## Proposed additions (for the planner)

- Maximum number of emitters (the per-emitter drop counter needs a size): the layout allows 65 536; a constant such as
  `PARTICLE_EMITTER_MAX = 256` is not in any decision.
- Meaning of `GPUParticleLit::light` for a particle without a normal (which direction the DDGI lookup uses): decision 08 does not say.
- Argument-table slots of the Transparency pass (ticket 14 proposes buffers 17–25 and textures 1–6): frozen here or in ticket 09?
- `GPUDecalFrame` and `GPUParticleParams` are designed here from the field lists of tickets 30, 31, 37 and 39; their writers should
  confirm the fields before round 1 closes.
