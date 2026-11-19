# 14a: Lit blended surfaces (part a): `shadeSurface` in the Transparency fragment, transparent light list, fragment argument table (LIT-1)
Roadmap: F16.1   Blocked by: 09b — the transparent meshlet draw, the stage `transparency_mesh` and its stage-in struct (N7), `shaders/oit_rows.h` and the unlit fragment this ticket replaces; 13b — the indexed draw with its own argument table (N9) that the OVF-1 gate exercises (only the OVF-1 gate waits for it); 02 — `GPUTransparencyParams`, `TRANSPARENCY_FRAGMENT` (bit 3, N6) and the fields of "Proposed additions" 1; 03 — `--debug-transparency-corrupt sun` and the report keys; 04 — the bench class, the `/key=value` rig parameters and `tools/f16_check.py`; 01 — GPU lock, `build/reference-f16-base`, `tools/f16_band.py`   Blocks: 14b, 15a, 15b, 16, 17, 19, 20b, 26, 43
Status: ready (round 1 corrected). First of two files (14a, 14b) split from ticket 14 (each about one agent-day); 14b starts when
14a is green.

Objective: every blended surface is shaded in the Transparency pass by one fragment function, `transparency_lit_fs`, that calls
`shadeSurface` with every directional light, at most `TRANSPARENT_LIGHT_LIMIT` = 8 local lights (unshadowed), the resolve-owned
ambient terms and its emission, and inserts the row `(a·C, 1 − a)`; with alpha 1 it equals the same surface authored OPAQUE within
LIT-1 on a featureless untextured fixture. This ticket also freezes the fragment argument table and the fragment signature of the
pass: tickets 15a, 15b, 16 and 17 only fill the slots reserved here. Sun visibility is 1 and GI is off (15a/15b, 16); fog is 17.

Contracts touched:
- Fragment argument table (owned by this ticket). New portable header `src/renderer/transparency_bindings.h` (shared C++/MSL,
  `PHOSPHOR_GPU_CONSTANT`, included by `shaders/transparency.metal` with a `static_assert` of every value, the pattern of
  `shaders/meshlet.metal:36-40`). The fragment slots are identical in the meshlet draw table of 09b and in the indexed draw table of
  13 (N9); vertex, object and mesh slots stay 09b's / 13's (`MR_*`, `src/renderer/meshlet_layout.h:106-128`). Buffers:

  | slot | name | content | filled by |
  |---|---|---|---|
  | 0 | `MR_FRAME` | `FrameConstants` (the module's copy when the light list is selected, below) | 14a |
  | 3 | `MR_MATERIALS` | `GPUMaterial[]` | 09b |
  | 4 | `MR_LIGHTS` | `GPULight[]` (engine list, or the selected list) | 14a |
  | 5 | `MR_TEXTURES` | texture table | 09b |
  | 16 | `TF_COUNTERS` | blending-array counters of the resolve | 10 (reserved) |
  | 17 | `TF_PARAMS` | `GPUTransparencyParams` | 14a |
  | 18 | `TF_TLAS` | instance acceleration structure (`setResource`) | 15a (reserved) |
  | 19 | `TF_IFT` | intersection function table (`setResource`) | 15a (reserved) |
  | 20 | `TF_SHADOW` | `GPUShadowParams` | 15a / 15b (reserved) |
  | 21 | `TF_PROBE_GRID` | `GPUProbeGridParams` | 16 (reserved) |
  | 22 | `TF_PROBE_STATES` | `GPUProbeState[]` | 16 (reserved) |
  | 23 | `TF_FOG_PARAMS` | `GPUFogParams` | 17 (reserved) |
  | 24 | `TF_FOG_INTEGRATED` | `GPUFogIntegrated[]` | 17 (reserved) |
  | 25 | `TF_FOG_CELLS` | `GPUFogCell[]` (filtered injection) | 17 (reserved) |
  | 26, 27 | — | reserved for the raster transport (tickets 24–28 name them) | — |

  Textures: 0 `MR_TEX_HIZ` (object stage, 09b); 1 `TF_TEX_IRRADIANCE`, 2 `TF_TEX_MOMENTS` (16); 3–6 `TF_TEX_CASCADE0..3` (15b);
  7–9 reserved for the raster transport. `TF_BUFFER_BIND_COUNT = 28`, `TF_TEXTURE_BIND_COUNT = 10` (Metal 4 allows 31 buffers per
  table). 09b's tables (created with `MR_BIND_COUNT` = 17 and 1 texture, the pattern of `src/platform/metal/mesh_renderer.cpp:133-134`)
  are recreated with these counts by this ticket; 13's indexed table uses the same counts.
- Fragment signature (frozen here): macro `TRANSPARENCY_FRAGMENT_ARGS` in `shaders/transparency.metal` declares every fragment
  parameter of the table above (stage-in of 09b, `bool frontFacing [[front_facing]]`, the imageblock, slots 0, 3, 4, 5, 17, 20–25 and
  textures 1–6 as `texture2d<float>` / `depth2d<float>`). Reserved slots are bound to dummies by this ticket in
  `TransparencyPasses` (one 1 KiB zero buffer for 20–25 — `sizeof(GPUShadowParams)`, `GPUProbeGridParams` (184 B,
  `src/renderer/gpu_types.h:1083`) and `GPUFogParams` fit — one 1×1 RGBA16F and one 1×1 Depth32Float texture, all through
  `context.memory()`, allocated with the module), so that 15b, 16 and 17 change only bodies and host bindings, never the signature.
  The RT twin `transparency_lit_rt_fs` (15a) is `TRANSPARENCY_FRAGMENT_ARGS` plus slots 18 and 19 (the payload type is part of the
  signature, as `shaders/shadows.metal:549-564`).
- Facing (A2, decided by 09b's single stream with culling off): the first statement of `transparency_lit_fs` is the back-face discard
  of 09b's unlit fragment — a material without `MATERIAL_FLAG_DOUBLE_SIDED` discards when `!(frontFacing != (in.mirrored != 0))`
  (`shaders/material_shading.h:938`); `discard_fragment()` leaves the rows unchanged (F16-S2). Ticket 19 verifies it.
- `shaders/material_shading.h:713-720` `shadeSurface`, `:36-52` `SurfaceInput`, `:53-72` `ShadingResult`: **called, not changed**.
  Call: `shadeSurface(surface, frame, materials, lights, textures, /*alphaTest*/ false, float3(1), p.sunIndex, false, float3(0),
  /*useGI*/ false, float3(0), /*omitSpecularAmbient*/ false, physicalGI, /*externalDiffuse*/ false, environment, sunAngularRadius)`
  with `physicalGI`, `environment`, `sunAngularRadius` copied from what the resolve receives (`VisibilityRenderer::prepareLighting`,
  `src/app/engine.cpp:1830-1835`; the resolve passes them at `shaders/visibility_resolve.metal:284-286`); without a lighting module
  (no F10+ flag) they are false / 0 / 0, as in the plain kernel. Never copy the call of `forward_surface_lit_fs`, which passes
  `float3(0), 0.0f` (`shaders/forward_surface.inc:190`, defect D07, ticket 44).
- New shared header `shaders/transparency_shading.h`: `transparencyRow(ShadingResult) -> (half3 premul, half transmittance)` with
  `a = saturate(value.alpha)` (base alpha × base texture alpha × COLOR_0 alpha, `material_shading.h:742-752`) and colour
  `a·value.color` (emission included, `:1297-1299`); then `oitInsert` (09b). `SurfaceInput` built as `forward_surface.inc:134-146`:
  `uvDx/uvDy = dfdx/dfdy(in.uv) · exp2(mipBias)` with the resolve's bias (`GPUVisibilityParams::mipBias`,
  `src/renderer/visibility_layout.h:26`, set at `src/platform/metal/visibility_renderer.cpp:288`), `frontFacing` from
  `[[front_facing]]`, `mirrored` from the stage-in, `volumeScale` from the stage-in (N7; used only by 26/27).
- `transparency_lit_fs` replaces 09b's `transparency_unlit_fs` in every transparent pipeline: a KHR_materials_unlit material is
  lowered by `lowerUnlit` (`src/renderer/material_description.cpp:51-79`) to emission + a SpecularBlock of factor 0, which
  `shadeSurface` evaluates exactly only in a pipeline with the scene's feature union (constant 22, the SpecularIor bit; a base
  pipeline would add a specular lobe). The OIT rigs of 09b must stay inside OIT-1 / OIT-2 through this fragment (acceptance).
- Pipelines (requested through `PipelineCache::request` only, served **final-only**: a draw whose pipeline is not final is skipped
  and counted by 22, never `FeaturePipelines`' base fallback, `src/platform/metal/feature_pipelines.h:54-57`): Mesh kind
  `{<09b object stage>, transparency_mesh, transparency_lit_fs}` and Render kind `{transparency_vs, transparency_lit_fs}`
  (13's indexed draw, `indirectCommandBuffers = true`), colour 0 RGBA16F, imageblock sample length 56 (ticket 07), constants
  `TRANSPARENCY` (28) = `TRANSPARENCY_BLEND | TRANSPARENCY_FRAGMENT` = 9 (N6), `MATERIAL_FEATURES` (22) = the scene's union through
  `pipe::forward::withMaterialFeatures` (`src/pipeline/forward_variants.cpp:102-112`; it also moves `functions[0]` into the exact
  module, which maps only the two resolve kernels, `:86-95`: the transparent fragment stays in the fast module — spec, decision 06
  "Module"), `SPECULAR_MS` (25) appended by the cache when `--specular-ms on`.
- `src/platform/metal/pipeline_cache.cpp:422-425` `runsShadeSurface`: add `transparency_lit_fs` (the `_vc` and `phx_exact::` forms
  are stripped at `:428-430`), or `SPECULAR_MS` is undefined in the fragment and the Kulla-Conty lobe is missing (LIT-1 fails on rough
  metals by construction).
- Light list: new `selectTransparentLights(std::span<const GPULight> lights, glm::vec3 camera, u32 limit, u32 sunIn,
  std::vector<GPULight>& out, u32& sunOut)` in `src/renderer/scene_extract.{h,cpp}` (next to `extractLights`,
  `scene_extract.cpp:40-76`, which keeps ECS order and has no camera): directional lights first, in list order, not counted; then the
  `limit` local lights nearest to the camera position, ties by list index (stable); `sunOut` = the index of `sunIn` in `out`
  (`0xFFFFFFFF` if none). When the scene has at most `limit` local lights the engine's list and `FrameConstants` are bound unchanged
  (`SceneRenderer::lightsAddress()` / `frameConstantsAddress()`, `src/platform/metal/scene_renderer.h:134-135`). Otherwise
  `TransparencyPasses::prepareFrame` uploads the selected list and a copy of the scene renderer's `FrameConstants` (the bytes
  uploaded at `scene_renderer.cpp:232-236`, including `materialExtensions`, `vertexColors` and, after 02, `decalFrame`: a new getter
  `SceneRenderer::frameConstantsData()`) with `lightCount` replaced (`src/app/engine.cpp:1655`), 200 B after ticket 02, through
  `context.frameUploads()`. The sun index comes from `ShadowPasses::sunIndex()` (`src/platform/metal/shadow_passes.cpp:675`) when a
  shadow module exists, else `0xFFFFFFFF`. doctest: `tests/test_scene_extract.cpp`.
- `GPUTransparencyParams` (ticket 02, 144 B): this ticket writes `lightLimit` (84), `sunIndex` (88, remapped), `environment[3]` (96),
  the physical-GI bit and `sunAngularRadius` (fields named under "Proposed additions" 1: 02 lacks them).
- Negative-control switch `--debug-transparency-corrupt sun` (option owned by 03, N15): `selectTransparentLights` drops the sun
  record from the transparent list (host side; the opaque path is unchanged).
- Graph: no new pass. "Transparency" additionally reads at StageFragment the materials, texture table, lights and frame constants
  (`scene.dataRef()`), all written before the pass by compute or uploads; consumer-side Fragment of a queue barrier is legal (F2.3).
  Graph key: unchanged (presence is 22's).
- Targeted archive update: `tools/filter_pipeline_harvest.py RAW --constant 28 --skip-present shaders/pipelines.mtl4-json --output
  KEPT`, `tools/merge_pipeline_harvests.py`, `jq -S`; expected 2 descriptors per feature union of the fixtures (mesh + render), at
  most 6 here; decision-13 budget <= +8 % (2663 -> <= 2876).

F16 path matrix:
- meshlet: LIT-1 below. indexed overflow: OVF-1 lit form on `lit-grid-half` (below), through 13's indexed draw (same fragment).
- forced Apple9: `lit-grid` pair with `--force-family apple9 --pipeline-sync`, same LIT-1 gate on the pair (both sides forced, N2: no
  preset-dependent pass in this configuration), `fallbackDraws == 0`.
- `--rt on/off`: gate at `--rt off`; rerun with `--rt on` (no RT consumer active): same gate.
- reconstruction: native = gate. MetalFX temporal: not tested — lit blended surfaces are not tested under MetalFX temporal (N10,
  declared). MetalFX denoised: excluded (owner B3, A6): the composite writes reactive 1 under coverage there (20a); not a LIT-1
  configuration (`--lighting-denoise metalfx` creates `ReflectionPasses`, `src/app/engine.cpp:368-369`).
- fog / atmosphere / clouds: N/A — LIT-1 runs with the three off; the fog term is 17.
- mirrored instances: 19 (`cull-lit`). runtime activation: 22; every capture here uses `--pipeline-sync`.
- partial render: N/A — the imageblock contract does not change; 12's fixture is rerun with this fragment (acceptance).
- async-compute and graph-transients: `lit-grid-alpha1` with each flag == the plain capture, 0 ULP.
- scenes without the feature: pass absent, `ctest -R pipelines` (descriptors byte-identical), `visual_check` 0 px, D2 band.

Fixtures (bench of ticket 04, every material featureless and untextured, environment 0, opaque materials lit by the plain resolve;
1280×720, 128 frames, capture frame 127, `--fixed-timestep`, `--lighting-seed 1`, static, `--upscaler native`):
- `lit-grid-opaque` / `lit-grid-alpha1`: the grid of `base-grid-sun` (`src/testbench/material_validation.cpp:462-468`, `:637`): 7×5
  spheres, radius 0.4, spacing 1.0, x = −3..3, y = 0..4, z = 0, single-sided; roughness {0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0} per
  column, metallic {0, 0.25, 0.5, 0.75, 1} per row, base colour (0.8, 0.35, 0.15); opaque back plane z = −2, 18×10 m, base 0.2,
  roughness 1. Lights, created in this order: sun irradiance 3.0, towards the sun normalize(−0.8, 0.35, −0.3) (side-lit, V·L ≈ −0.33,
  `:466-467`); point (−2, 2, 3) colour (1, 0.8, 0.6) intensity 20 range 12; point (2.5, 3.5, 2.5) colour (0.6, 0.8, 1) intensity 20
  range 12; spot at (0, 5, 3) aimed at (0, 2, 0), cones 20° / 30°, intensity 40, range 15. Camera (0, 2, 5.5) -> (0, 2, 0), fovY 60°
  (`:1213-1219`). `-alpha1`: every sphere BLEND, alpha 1; `-opaque`: OPAQUE. One fragment per pixel reaches the rows (back faces are
  discarded, A2).
- `lit-grid-half`: `lit-grid-alpha1` with alpha 0.5 (one blended row per sphere pixel, back faces discarded, composited over the
  opaque back plane). Used by OVF-1 only.
- `lit-limit-12` / `lit-limit-8ref` / `lit-limit-7ref`: one pane 3×3 m at (0, 1.5, 0) facing +z, single-sided, base 0.8, roughness
  0.5, BLEND alpha 1; camera (0, 1.5, 4) -> (0, 1.5, 0), fovY 60°; point lights k = 0..11 at ((−1)^k · 0.3(k+1), 1.5, 1), intensity
  5, range 10, colour = hue k/12 (camera distances strictly increasing with k), created in order k; `-8ref` has k = 0..7, `-7ref`
  k = 0..6.

Reference: the engine's own opaque path (`lit-*-opaque`, same binary, same flags: `--render-path visibility --geometry-path mesh
--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere off --fog off
--clouds off --post --upscaler native --specular-ms on`). With these flags no `ShadowPasses`, `DirectLightingPasses` or
`ReflectionPasses` exists (`src/app/engine.cpp:363-369`): the resolve is `visibility_resolve` and owns every term the fragment
evaluates (analytic lights unshadowed `material_shading.h:1021-1048`, hemisphere ambient diffuse and specular `:1240-1241`,
`:1278`, emission). Both sides run the fast module (featureless scene, decision 12). Reference noise: none (deterministic).
Excluded band: 1-pixel silhouette band of the analytic sphere projections; kept fraction reported, gate void below 90 %.

Gates (decision 12, frozen, copied verbatim):
- [ ] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3 %, on
      `lit-grid` — negative control: sun term dropped from the blended path (`--debug-transparency-corrupt sun`); expected: the
      sun-lit half of every sphere loses most of its radiance, max ≈ 100 %, p99 > 30 %; must exceed max 3 %.
- [ ] OVF-1 forced overflow = meshlet, lit rigs: `lit-grid-half` captured with `--debug-meshlets 1 --debug-meshlets-corrupt count`
      (A11; decision 12 names `--debug-meshlet-capacity`, which does not exist) against the meshlet capture: mean abs <= 2e-3 (the F15
      overflow rule: over the frame and over each sphere ROI, `tools/f15_transport_overflow_check.sh:7`) — negative control: blended
      instances left in the opaque overflow passes (`--debug-transparency-corrupt overflow-opaque`, ticket 13's switch); expected:
      the half-transparent spheres become opaque discs, the back plane behind them disappears, mean abs over the sphere ROIs ≫ 2e-3.
Ticket acceptance:
- [ ] `lit-limit-12` == `lit-limit-8ref` over the pane mask, 0 ULP (the same eight `GPULight` records in the same order) — control:
      `lit-limit-12` != `lit-limit-7ref` over the pane mask.
- [ ] doctest of `selectTransparentLights`: directional first in list order, nearest locals, ties by index, `sunOut` remapped, `sunIn`
      dropped with the `sun` switch — control: a list with an equal-distance pair whose index order is reversed must change the output.
- [ ] 09b's OIT rigs through `transparency_lit_fs`: OIT-1 thresholds and OIT-2 0 ULP, unchanged keys of `tools/f16_check.py`.
- [ ] 12's partial-render fixture rerun with this fragment: its own acceptance unchanged.
- [ ] Pre-measurement, before any F16 shading code: LIT-1's metric between the normal and the forced-overflow capture of F15
      `base-grid-sun` (fragment `shadeSurface` vs the compute resolve, existing code) recorded in `docs/opt-log.md`.
- [ ] API + shader validation on `lit-grid-alpha1`: 0 messages; `fallbackDraws == 0`; 0 GPU allocations in measured frames.

Feasibility:
1. Same function, constants and tables (`frame.dfgTable`, `frame.sheenTable` through the same `FrameConstants`); inputs differ only
   by interpolation: hardware perspective-correct varyings at the pixel centre vs `visibilityBarycentrics` at the pixel centre
   (`src/renderer/visibility_math.h:37-71`): float rounding, about 1e-6.
2. Facing: `[[front_facing]]` with counter-clockwise winding vs the world-space cross product of the resolve
   (`visibility_resolve.metal:182`), both corrected by the mirrored flag; they differ only on edge-on triangles, inside the band.
3. Derivatives: raster `dfdx/dfdy` vs analytic; untextured materials do not depend on them (decision 12 uses this).
4. Maths mode: both sides fast; half-float rows add 2^-11 = 0.049 %. The pre-measurement records the actual fragment-vs-resolve
   spread before anything is built (the F15 overflow precedent bounds only the mean, 2e-3).
5. What breaks it by construction: `SPECULAR_MS` missing; an ambient owner other than the resolve (a reflection composite present);
   `physicalGI` / environment not copied; more local lights than the limit; a base pipeline (no feature bits) serving.
OVF-1: the transparent fragment is the same function in both paths, `transparency_vs` and `transparency_mesh` share the vertex maths
(N7); the opaque part differs between `visibility_resolve` and the plain overflow fragment by the F15-measured amount (mean <= 2e-3 on
the F15 grids); no lighting module exists here, so defect D07 (lit overflow fragment) is not involved.

Identity: scenes without blended materials 0 px 8 bit (`visual_check`, F13/F14 corpus, `f15_check` states unchanged). The four corpus
models with blended materials change and are baselined by ticket 43 after every image-changing ticket (owner G1, N5). Resolve module:
fast on both sides of LIT-1 (featureless). `--transparency off`: every existing image 0 px.
Determinism: bit-reproducible (no stochastic term; the light selection is a stable sort by (distance, index)).
Cost: estimate 0.15–0.55 ms per full-screen-equivalent of lit blended coverage at 1080p (compute resolve 0.095–0.49 ms per 1080p
frame, `docs/F15_HANDOFF.md:150`, plus row insertion 0.022 ms, F16-S3); inside "lit blended coverage <= 1.2 ms" of decision 13,
measured on "four panes" by ticket 45. Memory: dummies 1 KiB + two 1×1 textures persistent, per-frame uploads 200 B + 64 B per
selected light. No struct or payload growth beyond the two proposed `GPUTransparencyParams` fields (inside its 144 B).
D2: Sponza has no blended material (pass absent); band required once because `pipeline_cache.cpp` changes: 5-replica paired rotation,
median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate (A1).
Commands (one GPU process at a time; the runner takes the lock `/tmp/phosphor-gpu-verification.lock` itself, other GPU commands go
through `python3 tools/gpu_lock.py`; every capture with `--pipeline-sync`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only lit-grid --only lit-limit --out build/f16-check/t14a` (5 captures + 1
  control, about 2 min GPU); `python3 -I tools/f16_check.py --run --expect green --variant overflow --only lit-grid-half --out
  build/f16-check/t14a` (2 captures + 1 control, 1 min); the OIT keys of 09b (`--only oit-planes-1 … --only oit-planes-4@orders`,
  2 min); `--family apple9 --only lit-grid` (1 min); `--validate --only lit-grid` (1 min)
- one capture, for reference: `build/release/phosphor --scene procedural --bench 2 --material-scenario lit-grid-alpha1
  --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off
  --lighting-denoise off --atmosphere off --fog off --clouds off --post --upscaler native --specular-ms on --transparency on
  --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --lighting-seed 1
  --pipeline-sync --capture-linear build/f16-check/t14a/lit-grid-alpha1/engine.pfm --capture-linear-frame 127
  --capture-linear-signal hdr --report build/f16-check/t14a/lit-grid-alpha1/report.json`
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base`, again with
  `EXTRA_ARGS=--debug-async-compute` and `EXTRA_ARGS=--debug-graph-transients` (9 min); `tools/archive_check.sh build/release
  build/reference-release`, `tools/hitch_check.sh build/release`, `tools/variant_check.sh build/release` (15 min);
  `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  base-grid-sun --only specular-grid-sun --expect green` (4 min)
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t14a --arm base=build/f16-base/phosphor --arm
  new=build/release/phosphor` (5 replicas, about 10 min, quiet machine, AC, display on); battery pause
  `tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: N/A for LIT-1 (same function, measured spread recorded first). If the pre-measurement shows a fragment-vs-resolve
max above 3 % on featureless spheres, the ticket stops before any shading code and the number goes to the planner; no threshold moves.
Out of this ticket: texture transform and COLOR_0 variants, feature and textured measurements (14b); sun visibility (15a, 15b); DDGI
(16); fog (17); rays and shadows cast by blended surfaces (18a, 18b); facing verification and mirrored instances (19); reactive mask
and clips (20a, 20b); the indexed draw itself (13); raster transport and `volumeScale` (26, 27); corpus baselines (43); budgets (45).

Proposed additions (for the planner):
1. Ticket 02 lacks three `GPUTransparencyParams` fields this lane needs: flag bit `TRANSPARENCY_PARAM_PHYSICAL_GI = 128` in `flags`
   (copy of the resolve's bit 16), `float sunAngularRadius` at offset 128 and `u32 corrupt` at offset 132 (the
   `--debug-transparency-corrupt` value read by the fragment: `gi-normal` 16, `fog-opaque-depth` 17, `cull-mirrored` 19), leaving
   `u32 reserved[2]` at 136; size stays 144 B.
2. Ticket 04's reserved key `lit-pane-sun` is replaced by `lit-grid`, `lit-grid-half` and `lit-limit` (this ticket's rigs).

Round 1 changes: M8 (argument table, signature and the two fields owned here; 15–17 only fill reserved slots), M3 (OVF-1 lit form
gated on `lit-grid-half`, with a control that can fail), M6/N9 (indexed draw through 13's own table, same fragment slots), M2/A6
(MetalFX denoised column no longer points at ticket 21), N10 (MetalFX temporal not tested for lit surfaces), m5 (blocked by 09b, not
09), m8 (`FrameConstants` 200 B), N6 (constant 28 = 9), N7 (stage-in of `transparency_mesh` / `transparency_vs`), A2 (back-face
discard), A5/A11 (forced overflow arguments), N17 (01, 04 as blockers), spec / decision 06 "Module" (the exact-module fragment of the
former 14b is removed: transparent fragments run the fast module), split into 14a / 14b.
