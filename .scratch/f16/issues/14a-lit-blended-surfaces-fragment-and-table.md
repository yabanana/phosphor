# 14a: Lit blended surfaces (part a): `shadeSurface` in the Transparency fragment, transparent light list, fragment signature (LIT-1)
Roadmap: F16.1   Blocked by: 09b — the transparent meshlet draw, the stage `transparency_mesh` and its stage-out struct (N7), `shaders/oit_rows.h` and the unlit fragment this ticket replaces; 02 — the Transparency argument tables of `src/renderer/transparency_bindings.h` (slots cited below), the `GPUTransparencyParams` fields `lightLimit` (84), `sunIndex` (88), `environment[3]` (96), `flags` bit `TRANSPARENCY_PARAM_PHYSICAL_GI` (128), `sunAngularRadius` (128), `TRANSPARENCY_FRAGMENT` (bit 3 of constant 28, N6), `TRANSPARENT_LIGHT_LIMIT`, `FrameConstants` 200 B; 03 — `--debug-transparency-corrupt sun` and the report keys; 04 — the bench class, the `/key=value` rig parameters and `tools/f16_check.py`; 01a — GPU lock (`tools/gpu_lock.py`) and `tools/f16_band.py`; 01b — `build/reference-f16-base`, `build/f16-baseline/exact`   Blocks: 14b, 15a, 15b, 16, 17, 19, 20b, 26, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: ed39ccf9, 14a1 34ef7844; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): LIT-1 `lit-grid` 1/1 (control fails) and `lit-limit` met (control fails), 11/11 keys; 14 own steps PASS (18.14a.c1 / c2 / d4-d11 / e6-e8, 6.14a.e9) and 6.14a.d12 met in substance with two declared deviations; 18.14a.c3 (R18 pre-measurement, forced overflow vs normal) FAIL: max 3.95 % against the 3 % stop rule, while the F15 binary itself gives max 18.46 % (D14: 14a stays accepted on its LIT-1 keys); PARTIAL: 18.14a.c3 R18 stop rule exceeded (measures the F15 indexed overflow fallback, D14). Planning status before writing: ready (round 3 corrected). First of two files (14a, 14b) split from ticket 14 (each about one agent-day); 14b starts when
14a is green.

Objective: every blended surface is shaded in the Transparency pass by one fragment function, `transparency_lit_fs`, that calls
`shadeSurface` with every directional light, at most `TRANSPARENT_LIGHT_LIMIT` = 8 local lights (unshadowed), the resolve-owned
ambient terms and its emission, and inserts the row `(a·C, 1 − a)`; with alpha 1 it equals the same surface authored OPAQUE within
LIT-1 on a featureless untextured fixture. This ticket also freezes the fragment signature of the pass (`TRANSPARENCY_FRAGMENT_ARGS`):
tickets 15a, 15b, 16 and 17 only bind slots that ticket 02 already declares and change bodies. Sun visibility is 1 and GI is off
(15a/15b, 16); fog is 17.

Contracts touched:
- Argument tables (R1: ticket 02 is their single owner; this ticket declares no slot, no bind count and no table). Ticket 09a creates
  "Transparency arguments" with 02's `TF_BUFFER_BIND_COUNT` (28) and `TF_TEXTURE_BIND_COUNT` (10); ticket 13b fills "Transparency
  indexed arguments" with the same fragment slots. This ticket binds, in 02's names: buffer 0 `MR_FRAME` (the frame's `FrameConstants`
  or this ticket's copy with the selected `lightCount`, below), buffer 4 `MR_LIGHTS` (engine list or selected list), buffer 17
  `TF_PARAMS` (`GPUTransparencyParams`); buffers 3 `MR_MATERIALS` and 5 `MR_TEXTURES` stay 09b's bindings. It binds dummies (below)
  at 20 `TF_SHADOW`, 21 `TF_PROBE_GRID`, 22 `TF_PROBE_STATES`, 23 `TF_FOG_PARAMS`, 24 `TF_FOG_INTEGRATED`, 25 `TF_FOG_CELLS` and at
  textures 1 `TF_TEX_IRRADIANCE`, 2 `TF_TEX_MOMENTS`, 3–6 `TF_TEX_CASCADE0..3`, which 15a / 15b (20, textures 3–6), 16 (21, 22,
  textures 1–2) and 17 (23–25) later bind to real resources. The fragment of this ticket reads none of 16 `TF_COUNTERS` (resolve
  only), 18 `TF_TLAS` / 19 `TF_IFT` (15a's RT twin), 26 / 27 `TF_RASTER_0` / `TF_RASTER_1`, textures 7 `TF_TEX_PYRAMID`, 8
  `TF_TEX_OPAQUE_DEPTH`, 9 `TF_TEX_RESERVED` (raster transport, 24–29).
- Fragment signature (frozen here; the only interface name this ticket owns): macro `TRANSPARENCY_FRAGMENT_ARGS` in
  `shaders/transparency.metal` declares every fragment parameter: the stage-in of 09b (`TransparencyVertexOut`, N7), `bool frontFacing
  [[front_facing]]`, `OitBlendingArray ib [[imageblock_data]]` (02's `oit_layout.h`), buffers `MR_FRAME`, `MR_MATERIALS`,
  `MR_LIGHTS`, `MR_TEXTURES`, `TF_PARAMS`, `TF_SHADOW`, `TF_PROBE_GRID`, `TF_PROBE_STATES`, `TF_FOG_PARAMS`, `TF_FOG_INTEGRATED`,
  `TF_FOG_CELLS` and textures `TF_TEX_IRRADIANCE`, `TF_TEX_MOMENTS` (`texture2d<float>`), `TF_TEX_CASCADE0..3` (`depth2d<float>`),
  each with the `[[buffer(…)]]` / `[[texture(…)]]` attribute of 02's constant (the header is included by `transparency.metal` with 02's
  `static_assert`s). The dummies bound by this ticket in `TransparencyPasses`: one 1 KiB zero buffer for 20–25 (`sizeof(GPUShadowParams)`,
  `GPUProbeGridParams` (184 B, `src/renderer/gpu_types.h:1083`) and `GPUFogParams` fit), one 1×1 RGBA16F and one 1×1 Depth32Float
  texture, all through `context.memory()`, allocated on the module's first request (09a's `requestAll`: at load when the scene
  declares a blended material, or on the first held BLEND edit; 22's wiring), never in a scene that neither declares nor edits a
  blended material (22's absence objective: no transparency allocation; round-3 review m11), so that 15b, 16 and 17 change only bodies
  and host bindings, never the signature. A draw is never encoded before its pipeline is final (22), and the pipelines are requested
  in the same call, so the dummies always exist when a transparent draw binds them. The RT twin `transparency_lit_rt_fs` (15a) is `TRANSPARENCY_FRAGMENT_ARGS` plus `TF_TLAS` and `TF_IFT` (the
  payload type is part of the signature, as `shaders/shadows.metal:549-564`).
- Facing (A2, decided by 09b's single stream with culling off): the first statement of `transparency_lit_fs` is the back-face discard
  of 09b's unlit fragment — a material without `MATERIAL_FLAG_DOUBLE_SIDED` discards when `!(frontFacing != (in.mirrored != 0))`
  (`shaders/material_shading.h:938`); `discard_fragment()` leaves the rows unchanged (F16-S2). Ticket 19 verifies it.
- `shaders/material_shading.h:713-720` `shadeSurface`, `:36-52` `SurfaceInput`, `:53-72` `ShadingResult`: **called, not changed**.
  Call: `shadeSurface(surface, frame, materials, lights, textures, /*alphaTest*/ false, float3(1), p.sunIndex, false, float3(0),
  /*useGI*/ false, float3(0), /*omitSpecularAmbient*/ false, physicalGI, /*externalDiffuse*/ false, environment, sunAngularRadius)`
  with `physicalGI` = `(p.flags & TRANSPARENCY_PARAM_PHYSICAL_GI) != 0`, `environment` = `p.environment`, `sunAngularRadius` =
  `p.sunAngularRadius`, copied by the host from what the resolve receives (`VisibilityRenderer::prepareLighting`,
  `src/app/engine.cpp:1830-1835`: bit 16 of the resolve flags; the resolve passes them at `shaders/visibility_resolve.metal:284-286`);
  without a lighting module (no F10+ flag) they are false / 0 / 0, as in the plain kernel (N25). Never copy the call of
  `forward_surface_lit_fs`, which passes `float3(0), 0.0f` (`shaders/forward_surface.inc:190`, defect D07, ticket 44c).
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
  `{<09b object stage>, transparency_mesh, transparency_lit_fs}`; Render kind `{transparency_vs, transparency_lit_fs}` with
  `indirectCommandBuffers = true` for 13b's indexed draw (whichever of 13b / 14a lands second puts `transparency_lit_fs` into 13b's
  descriptor; this ticket does not need the indexed draw to exist); colour 0 RGBA16F, imageblock sample length 56 (ticket 07),
  constants `TRANSPARENCY` (28) = `TRANSPARENCY_BLEND | TRANSPARENCY_FRAGMENT` = 9 (N6), `MATERIAL_FEATURES` (22) = the scene's union
  through `pipe::forward::withMaterialFeatures` (`src/pipeline/forward_variants.cpp:102-112`; it also moves `functions[0]` into the
  exact module, which maps only the two resolve kernels, `:86-95`: the transparent fragment stays in the fast module — spec, decision
  06 "Module"), `SPECULAR_MS` (25) appended by the cache when `--specular-ms on`. These descriptors join 22's readiness set
  (`TransparencyPasses::transparencyReady()`, directive R7) through 09a's request list; no new readiness rule here.
- `src/platform/metal/pipeline_cache.cpp:422-425` `runsShadeSurface`: add `transparency_lit_fs` (the `_vc` and `phx_exact::` forms
  are stripped at `:428-430`), or `SPECULAR_MS` is undefined in the fragment and the Kulla-Conty lobe is missing (LIT-1 fails on rough
  metals by construction).
- Light list: new `selectTransparentLights(std::span<const GPULight> lights, glm::vec3 camera, u32 limit, u32 sunIn,
  std::vector<GPULight>& out, u32& sunOut)` in `src/renderer/scene_extract.{h,cpp}` (next to `extractLights`,
  `scene_extract.cpp:40-76`, which keeps ECS order and has no camera): directional lights first, in list order, not counted; then the
  `limit` local lights nearest to the camera position, ties by list index (stable); `sunOut` = the index of `sunIn` in `out`
  (`0xFFFFFFFF` if none). When the scene has at most `limit` local lights the engine's list and `FrameConstants` are bound unchanged
  (`SceneRenderer::lightsAddress()` / `frameConstantsAddress()`, `src/platform/metal/scene_renderer.h:134-135`). Otherwise
  `TransparencyPasses::prepareFrame` uploads the selected list and a copy of the scene renderer's `FrameConstants` with `lightCount`
  replaced (`src/app/engine.cpp:1655`), through `context.frameUploads()`. The copy source is the record the scene renderer uploads at
  `src/platform/metal/scene_renderer.cpp:232-235` (`frameConstantsData`, which sets `materialExtensions`, `vertexColors` and, after
  02, `decalFrame`): a new getter `SceneRenderer::frameConstantsData()` returns it, so the copy follows every field 02 appends (consumer
  of 02's `FrameConstants` growth, round-2 review m15). The sun index comes from `ShadowPasses::sunIndex()`
  (`src/platform/metal/shadow_passes.cpp:675`) when a shadow module exists, else `0xFFFFFFFF`. doctest: `tests/test_scene_extract.cpp`.
- `GPUTransparencyParams` (02's layout, 144 B; R1: fields cited, not defined): this ticket writes `lightLimit` (84, =
  `TRANSPARENT_LIGHT_LIMIT`), `sunIndex` (88, remapped), `environment[3]` (96), the `TRANSPARENCY_PARAM_PHYSICAL_GI` bit (128) of
  `flags` (80) and `sunAngularRadius` (128).
- Negative-control switch `--debug-transparency-corrupt sun` (03's value, N15): `selectTransparentLights` drops the sun record from the
  transparent list (host side; the opaque path is unchanged).
- Graph: no new pass. "Transparency" additionally reads at StageFragment the materials, texture table, lights and frame constants
  (`scene.dataRef()`), all written before the pass by compute or uploads; consumer-side Fragment of a queue barrier is legal (F2.3).
  Graph key: unchanged (presence is 09a's / 22's).
- Targeted archive update: `tools/filter_pipeline_harvest.py RAW --constant 28 --skip-present shaders/pipelines.mtl4-json --output
  KEPT`, `tools/merge_pipeline_harvests.py`, `jq -S`; expected 2 descriptors per feature union of the fixtures (mesh + render), at
  most 6 here; decision-13 budget <= +8 % (2663 -> <= 2876).

F16 path matrix:
- meshlet: LIT-1 below.
- indexed overflow: N/A here (R5): the lit OVF-1 gate on this ticket's rig `lit-grid-half` needs 13b's indexed draw, which lands
  later; ticket 19 (blocked by 13b and 14a) runs it with the threshold and control of decision 12 (mean abs <= 2e-3, control
  `overflow-opaque`).
- forced Apple9: `lit-grid` pair with `--force-family apple9 --pipeline-sync`, same LIT-1 gate on the pair (both sides forced, N2: no
  preset-dependent pass in this configuration), `fallbackDraws == 0`.
- `--rt on/off`: gate at `--rt off`; rerun with `--rt on` (no RT consumer active): same gate.
- reconstruction: native = gate. MetalFX temporal: not tested — lit blended surfaces are not tested under MetalFX temporal (N10, N21,
  declared). MetalFX denoised: excluded (owner B3, A6): the composite writes reactive 1 under coverage there (20a); not a LIT-1
  configuration (`--lighting-denoise metalfx` creates `ReflectionPasses`, `src/app/engine.cpp:368-369`).
- fog / atmosphere / clouds: N/A — LIT-1 runs with the three off; the fog term is 17.
- mirrored instances: 19 (`cull-lit`). runtime activation: 22 (R7 gate; these pipelines are in its readiness set); every capture here
  uses `--pipeline-sync`.
- partial render: N/A — the imageblock contract does not change; 12's fixture is rerun with this fragment (acceptance).
- async-compute and graph-transients: `lit-grid-alpha1` with each flag == the plain capture, 0 ULP.
- scenes without the feature (directive S9: on the visibility path): `tools/f16_exact.sh` (five visibility-path cases, Sponza D2
  among them) PFM `cmp`-identical to `build/f16-baseline/exact`; the F15 material scenarios `base-grid-sun` and `specular-grid-sun`
  keep their `f15_check` states; no dummy allocated there (the module is never asked to request); `ctest -R pipelines` (descriptors
  byte-identical); D2 band. `visual_check` ×4 is the forward-path regression of decision 12, not an absence proof (it runs no
  transparency code).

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
  opaque back plane); `lit-grid-half/bg=1` without the spheres. Defined here (bench of 04), used by 19's lit OVF-1 gate (R5).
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
- [x] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3 %, on
      `lit-grid` — negative control: sun term dropped from the blended path (`--debug-transparency-corrupt sun`); expected: the
      sun-lit half of every sphere loses most of its radiance, max ≈ 100 %, p99 > 30 %; must exceed max 3 %.
Ticket acceptance:
- [x] `lit-limit-12` == `lit-limit-8ref` over the pane mask, 0 ULP (the same eight `GPULight` records in the same order) — control:
      `lit-limit-12` != `lit-limit-7ref` over the pane mask.
- [x] doctest of `selectTransparentLights`: directional first in list order, nearest locals, ties by index, `sunOut` remapped, `sunIn`
      dropped with the `sun` switch — control: a list with an equal-distance pair whose index order is reversed must change the output.
- [x] 09b's OIT rigs through `transparency_lit_fs`: OIT-1 thresholds and OIT-2 0 ULP, unchanged keys of `tools/f16_check.py`.
- [x] 12's partial-render fixture rerun with this fragment: its own acceptance unchanged.
- [ ] Pre-measurement, before any F16 shading code: LIT-1's metric between the normal and the forced-overflow capture of F15
      `base-grid-sun` (fragment `shadeSurface` vs the compute resolve, existing code) recorded in `docs/opt-log.md`. — open at the final battery (attempt 6): recorded in `docs/opt-log.md:2707` only at the final battery (not before any F16 shading code); 18.14a.c3 FAIL: max 3.949 % against the 3 % stop rule, measuring the F15 indexed overflow fallback itself (F15 binary max 18.46 %, D14, 14a stays accepted on its LIT-1 keys)
- [x] `frameConstantsData()` copy: with 12 local lights the uploaded copy equals the scene renderer's record byte for byte except
      `lightCount` (doctest on the CPU record) — control: a copy built from the engine's `constants` (without `materialExtensions` /
      `vertexColors`) must differ.
- [x] API + shader validation on `lit-grid-alpha1`: 0 messages; `fallbackDraws == 0`; 0 GPU allocations in measured frames.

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
Identity: scenes without blended materials 0 px 8 bit (`visual_check`, F13/F14 corpus, `f15_check` states unchanged). The four corpus
models with blended materials change and are baselined by ticket 43 after every image-changing ticket (owner G1, N5). Resolve module:
fast on both sides of LIT-1 (featureless). `--transparency off`: every existing image 0 px.
Determinism: bit-reproducible (no stochastic term; the light selection is a stable sort by (distance, index)).
Cost: estimate 0.15–0.55 ms per full-screen-equivalent of lit blended coverage at 1080p (compute resolve 0.095–0.49 ms per 1080p
frame, `docs/F15_HANDOFF.md:150`, plus row insertion 0.022 ms, F16-S3); inside "lit blended coverage <= 1.2 ms" of decision 13,
measured on "four panes" by ticket 45. Memory: dummies 1 KiB + two 1×1 textures, persistent from the module's first request (none in
scenes without blended materials), per-frame uploads 200 B + 64 B per selected light. No struct or payload growth (every field written is already in 02's 144-B `GPUTransparencyParams`).
D2: Sponza has no blended material (pass absent); band required once because `pipeline_cache.cpp` changes: 5-replica paired rotation,
median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate (A1).
Commands (one GPU process at a time; the runner takes the lock `/tmp/phosphor-gpu-verification.lock` itself, other GPU commands go
through `python3 tools/gpu_lock.py`; every capture with `--pipeline-sync`; every command line below checked against the refusal rules
of `src/core/launch_options.cpp:1325-1440`, R19: no F10+ flag, so `--material-scenario` with `--reflections off --lighting-denoise off`
is accepted for an environment-0 rig, `:1391`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only lit-grid --only lit-limit --out build/f16-check/t14a` (5 captures + 1
  control, about 2 min GPU); the OIT keys of 09b (`--only oit-planes-1 … --only oit-planes-4@orders`, 2 min); `--family apple9 --only
  lit-grid` (1 min); `--validate --only lit-grid` (1 min)
- one capture, for reference: `build/release/phosphor --scene procedural --bench 2 --material-scenario lit-grid-alpha1
  --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off
  --lighting-denoise off --atmosphere off --fog off --clouds off --post --upscaler native --specular-ms on --transparency on
  --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --lighting-seed 1
  --pipeline-sync --capture-linear build/f16-check/t14a/lit-grid-alpha1/engine.pfm --capture-linear-frame 127
  --capture-linear-signal hdr --report build/f16-check/t14a/lit-grid-alpha1/report.json`
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t14a` and `cmp` of the five PFM against
  `build/f16-baseline/exact` (≈2 min); `tools/archive_check.sh build/release build/reference-f16-base` (Release references of 01b
  step 1), `tools/hitch_check.sh build/release`, `tools/variant_check.sh build/release` (15 min);
  `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  base-grid-sun --only specular-grid-sun --expect green` (4 min)
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t14a --arm base=build/f16-base/phosphor --arm
  new=build/release/phosphor` (5 replicas, about 10 min, quiet machine, AC, display on); battery pause
  `tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: N/A for LIT-1 (same function, measured spread recorded first). If the pre-measurement shows a fragment-vs-resolve
max above 3 % on featureless spheres, the ticket stops before any shading code and the number goes to the planner; no threshold moves.
Out of this ticket: the argument tables, slots and `GPUTransparencyParams` fields (02, R1); texture transform and COLOR_0 variants,
feature and textured measurements (14b); sun visibility (15a, 15b); DDGI (16); fog (17); rays and shadows cast by blended surfaces
(18a, 18b); facing verification, mirrored instances and the lit OVF-1 gate on `lit-grid-half` (19, R5); reactive mask and clips (20a,
20b); the indexed draw itself (13b); run-time activation and its readiness rule (22, R7); raster transport and `volumeScale` (26, 27);
corpus baselines (43); budgets (45).

Proposed additions (for the planner):
1. Ticket 04's reserved key `lit-pane-sun` is replaced by `lit-grid`, `lit-grid-half` and `lit-limit` (this ticket's rigs).

Round 1 changes: M8 (argument table, signature and the two fields; superseded in round 2 by R1), M3 (OVF-1 lit form gated on
`lit-grid-half`, with a control that can fail; moved to 19 in round 2), M6/N9 (indexed draw through 13b's own table, same fragment
slots), M2/A6, N10, m5, m8 (`FrameConstants` 200 B), N6 (constant 28 = 9), N7, A2, A5/A11, N17, spec / decision 06 "Module", split
into 14a / 14b.

## Round 2 changes

- M1 / R1: the slot table, the "09b's tables are recreated with these counts" sentence, the texture 7–9 line and Proposed addition 1
  (the three `GPUTransparencyParams` fields, whose `reserved[2]` at 136 collided with 02's `skewIterations`) are deleted; every slot,
  bind count and field is cited from ticket 02 by name and offset; this ticket owns only `TRANSPARENCY_FRAGMENT_ARGS`.
- m3 / R5: the gate-only edge 14a ← 13b is removed; the lit OVF-1 gate on `lit-grid-half` moves to ticket 19, which lands after 13b
  and reruns it on this ticket's rig; the Render-kind descriptor no longer requires 13b to exist.
- m11: stale "13" references renamed (13b for the indexed draw and its table).
- m15: the `FrameConstants` copy is taken from the scene renderer's uploaded record (`scene_renderer.cpp:232-235`) through
  `frameConstantsData()`, listed as a consumer of 02's growth, with a byte-equality acceptance check and a control.
- R7 / R20: the pipelines of this ticket are part of 22's readiness set (no presence or deferral rule here).
- R19: the capture command lines were checked against the launcher's refusal rules (no F10+ flag, environment-0 rig).
- D07 is ticket 44c (was "44").

## Round 3 changes

- OIT review m11: the 1 KiB dummy buffer and the two 1×1 textures are allocated on the module's first request (declaration at load or
  first held BLEND edit), not at module construction, so a featureless visibility run allocates nothing for transparency (22's
  absence objective, which 22 now checks against a `--transparency off` run).
- OIT review m13: `archive_check` uses `build/reference-f16-base` (01b's Release references); `build/reference-release` is produced by
  no ticket.
- OIT review m14: `visual_check` runs four times (plain and each of the three graph debug flags, decision 12 "Regression").
- Directive S9: the "scenes without the feature" column runs on the visibility path (`tools/f16_exact.sh`, five cases including Sponza
  D2, and the `f15_check` material scenarios); `visual_check` is kept as the forward regression only.
- Directive S13: Blocks line regenerated from the Blocked-by lines of the other tickets (45 and 46 added); 01b also provides
  `build/f16-baseline/exact`.
