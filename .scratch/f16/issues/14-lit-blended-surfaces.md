# 14: Lit blended surfaces: `shadeSurface` in the fragment stage (LIT-1)
Roadmap: F16.1   Blocked by: 09 — the Transparency pass, row insertion, composite and the unlit blended draw that this ticket extends   Blocks: 15, 16, 20, 26, 43
Status: ready (not started). Split in two parts of about one agent-day each: **14a** (shader, pipeline, light list, LIT-1 on a
featureless untextured fixture) and **14b** (feature-union serving, exact module, `_vc` / texture-transform variants, LIT-1 on a
feature fixture, textured measurement). 14b starts when 14a is green.

Names used by role (tickets not written yet): module `TransparencyPasses` (decision 11), `shaders/transparency.metal` and the unlit
fragment (ticket 09), `tools/f16_check.py` and the Transparency validation bench (ticket 04; `$SCN <name>` = its scenario selector, the
analogue of `--bench 2 --material-scenario`), the band tool (ticket 01), `--debug-transparency-corrupt <name>` (negative-control switch,
see Proposed additions). Argument-table slots marked (proposed) need the freeze named there.

Objective: a blended surface is shaded by `shadeSurface` in the fragment function of the Transparency pass with every directional
light, at most `transparentLightLimit` local lights (unshadowed), the resolve-owned ambient diffuse and ambient specular and its
emission, and inserts one blending row `(a·C, 1 − a)`; with alpha 1 it equals the same surface with alphaMode OPAQUE within LIT-1 in
the configuration under Reference. Sun visibility is 1 and GI is off here (tickets 15, 16); fog is ticket 17.

Contracts touched:
- `shaders/material_shading.h:713-720` `shadeSurface`, `:36-52` `SurfaceInput`, `:53-72` `ShadingResult`: **called, not changed**
  (Sponza's shading code is untouched). Call: `shadeSurface(surface, frame, materials, lights, textures, /*alphaTest*/ false, float3(1),
  ~0u, false, float3(0), false, float3(0), /*omitSpecularAmbient*/ false, physicalGI, /*externalDiffuse*/ false, environment,
  sunAngularRadius)`. `physicalGI`, `environment`, `sunAngularRadius` are copied from what the resolve receives
  (`VisibilityRenderer::prepareLighting`, `src/app/engine.cpp:1830-1835`; bit 16 and the two values of `GPUResolveLightingParams`,
  `src/renderer/gpu_types.h:918-923`); without `ShadowPasses` (no lighting flag) they are false / 0 / 0, as in the plain kernel
  (`shaders/visibility_resolve.metal:221-249`). Do **not** copy the call of `forward_surface_lit_fs`: it passes `float3(0), 0.0f`
  (`shaders/forward_surface.inc:190`) where the resolve passes the declared values (`visibility_resolve.metal:285`) — finding F6.
- New shared body `shaders/transparency_shading.h`: `transparencyShade(SurfaceInput, …) -> half4 row colour, half transmittance`;
  `a = saturate(value.alpha)` (base alpha × base texture alpha × COLOR_0 alpha, `material_shading.h:742-752`), colour `a·value.color`
  (emission included: `:1297-1299`). New fragments in `shaders/transparency.metal`: `transparency_lit_fs`, `transparency_lit_fs_vc`
  (stage-in `VertexOut` / `VertexOutVC`, `shaders/meshlet.metal:451-459`, `:479-488`); mesh stages `meshlet_mesh` / `meshlet_mesh_vc`
  (`meshlet.metal:495`, `:662`: full varyings, same `MeshletPayload` `:292-297` as the visibility mesh stage); the object stage is
  ticket 08/09's. `SurfaceInput` is built as in `forward_surface.inc:134-146`: `uvDx/uvDy = dfdx/dfdy(in.uv) · exp2(mipBias)` with the
  resolve's bias (`GPUVisibilityParams::mipBias`, `src/renderer/visibility_layout.h:26`, set at `visibility_renderer.cpp:288`),
  `frontFacing` from `[[front_facing]]`, `volumeScale` 1 (default `material_shading.h:47`; needed only by ticket 27).
- KHR_materials_unlit: no special code. `lowerUnlit` (`src/renderer/material_description.cpp:51-79`) moves the colour to the emission and
  adds a SpecularBlock of factor 0, so the exact colour needs the feature-union pipeline (bit SPECULAR_IOR); ticket 09's unlit fixtures
  must stay inside OIT-1 / OIT-2 when drawn by this fragment.
- `src/platform/metal/pipeline_cache.cpp:422-425` `runsShadeSurface`: add `transparency_lit_fs` (the `_vc` and `phx_exact::` forms are
  stripped at `:428-430`), or `SPECULAR_MS` (25) is undefined in the fragment and the Kulla-Conty lobe is missing (LIT-1 fails on rough
  metals by construction).
- 14b: `src/pipeline/forward_variants.cpp:136-160` `applyVertexColorTwins`: the mesh-stage rename is tied to `forward_fs` (`:142`,
  `:153`); add the transparency fragment names. `:86-89` `exactModuleKernel` maps only the two resolve kernels and
  `shaders/material_passes_exact.metal:10-12` includes only `visibility_resolve.metal`: add `#include "transparency.metal"` to the exact
  module and map the transparency fragments, so that a feature scene shades opaque and blended surfaces in one maths mode (spec,
  "resolve module rule"; finding F3). Serving: `FeaturePipelines::handleFor` (`src/platform/metal/feature_pipelines.h:75-85`) builds the
  descriptor (constants 22, 26, 27), but the pass draws only a **final** pipeline (decision 11: deferred draws, never `:54-57`).
- Light list: new `selectTransparentLights(std::span<const GPULight>, glm::vec3 camera, u32 limit, std::vector<GPULight>& out, u32
  sunIn, u32& sunOut)` in `src/renderer/scene_extract.{h,cpp}` (next to `extractLights`, `scene_extract.cpp:40-76`, which keeps ECS
  array order and has no camera: finding F7): directional lights first in list order (not counted), then the `limit` local lights
  nearest to the camera position, ties by list index; when the scene has at most `limit` local lights the engine's list is used
  unchanged (`SceneRenderer::lightsAddress()` / `frameConstantsAddress()`, `scene_renderer.h:134-135`, uploads at
  `scene_renderer.cpp:232-240`). Otherwise `TransparencyPasses::prepareFrame` uploads the selected list and a second `FrameConstants`
  (192 B) with `lightCount` replaced (`engine.cpp:1655`) through `context.frameUploads()`. doctest: `tests/test_scene_extract.cpp`.
- Pipeline descriptors added (Mesh kind, colour 0 RGBA16F, imageblock per ticket 07): `{<object stage of 08/09>, meshlet_mesh,
  transparency_lit_fs}` and the `_vc` pair; constants `TRANSPARENCY` (28) = 1, 25 when `--specular-ms on`, 22 / 26 / 27 per scene.
  Targeted archive update from the fixtures below with `tools/filter_pipeline_harvest.py RAW --constant 28 --skip-present
  shaders/pipelines.mtl4-json --output KEPT`, `tools/merge_pipeline_harvests.py`, `jq -S`. Expected: 2 descriptors (14a) + at most 6
  (14b); budget of decision 13: <= +8 % (2663 -> <= 2876).
- Graph: no new pass. The Transparency pass additionally reads, at StageFragment: materials, texture table, lights, frame constants,
  DFG and sheen tables (`scene.dataRef()`), all written before the pass by compute or uploads; consumer-side Fragment of a queue barrier
  is legal (F2.3). Graph key: unchanged by this ticket (presence is ticket 22).
- Parameters: the frozen `GPUTransparencyParams` (ticket 02, 144 B): `lightLimit`, `sunIndex` (remapped, `0xFFFFFFFF` = none),
  `environment[3]`; `physicalGI` (resolve bit 16) and `sunAngularRadius` have no field there: they take `reserved[0]` (bit 0) and
  `reserved[1]` (float bits) — the freeze must name them (finding F21, Proposed additions 3).

F16 path matrix:
- meshlet: gated fixtures below. indexed overflow: `transparencyShade` is the body ticket 13's indexed fragment calls; test = forced
  overflow capture of `lit-grid-alpha1` (`--debug-meshlets 1 --debug-meshlets-corrupt count`) against the meshlet capture, judged by
  ticket 13 (no threshold in decision 12: Proposed additions).
- forced Apple9: `lit-grid` pair with `--force-family apple9 --pipeline-sync`, same gate, `fallbackDraws == 0`.
- `--rt on/off`: gate at `--rt off`; rerun with `--rt on` (no RT consumer active): same gate.
- reconstruction: native = gate. MetalFX temporal: ticket 20 (the plain kernel path is the only one where it runs). MetalFX denoised:
  N/A — `--lighting-denoise metalfx` creates `ReflectionPasses` (`engine.cpp:368-369`), the composite then owns the ambient terms:
  not a LIT-1 configuration; covered by ticket 21.
- fog / atmosphere / clouds: N/A here — the fog term is ticket 17; LIT-1 runs with the three off.
- mirrored instances: ticket 19 (`cull-lit`). runtime activation: ticket 22; here every capture uses `--pipeline-sync`.
- partial render: N/A — the imageblock contract does not change; ticket 12's fixture is rerun with the lit pipeline.
- async-compute and graph-transients: `lit-grid-alpha1` with `--debug-async-compute` and with `--debug-graph-transients` = the plain
  capture, 0 ULP.
- scenes without the feature: `ctest -R pipelines` (descriptors byte-identical), `tools/visual_check.sh` 0 px, D2 band.

Fixtures (1280×720, 128 frames, capture frame 127, `--fixed-timestep`, `--lighting-seed 1`, static, `--upscaler native`):
- `lit-grid-opaque` / `lit-grid-alpha1`: the grid of `base-grid-sun` (`src/testbench/material_validation.cpp:462-468`, `:637`): 7×5
  spheres, radius 0.4, spacing 1.0, x = −3..3, y = 0..4, z = 0; roughness {0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0} per column, metallic
  {0, 0.25, 0.5, 0.75, 1} per row, base colour (0.8, 0.35, 0.15), no texture; opaque back plane z = −2, 18×10 m, base 0.2, roughness 1.
  Lights: sun irradiance 3.0, towards the sun normalize(−0.8, 0.35, −0.3); point (−2, 2, 3) colour (1, 0.8, 0.6) intensity 20 range 12;
  point (2.5, 3.5, 2.5) colour (0.6, 0.8, 1) intensity 20 range 12; spot at (0, 5, 3) aimed at (0, 2, 0), cones 20° / 30°, intensity
  40, range 15. Camera (0, 2, 5.5) -> (0, 2, 0), fovY 60° (`material_validation.cpp:1213-1219`). `-alpha1`: every sphere material
  alphaMode BLEND, alpha 1; `-opaque`: the same, OPAQUE.
- `lit-limit-12` / `lit-limit-8ref`: one pane 3×3 m at (0, 1.5, 0) facing +z, base 0.8, roughness 0.5, BLEND alpha 1; camera
  (0, 1.5, 4) -> (0, 1.5, 0), fovY 60°; 12 point lights k = 0..11 at ((−1)^k · 0.3(k+1), 1.5, 1), intensity 5, range 10, colour = hue
  k/12 (camera distances strictly increasing with k); `-8ref` has only k = 0..7, created in the same order; limit 8.
- 14b `lit-features-opaque` / `-alpha1`: the `lit-grid` rig with the F15 `specular-grid-sun` materials (`material_validation.cpp:652-653`;
  ior per column, KHR_materials_specular per row) and COLOR_0 on two columns. `lit-textured-*`: the `lit-grid` rig with a procedural
  512² base-colour checker (0.2 / 0.9, 16 checks) and a tangent-space normal texture, per-slot KHR_texture_transform on one column.

Reference: the engine's own opaque path, `lit-*-opaque`, same binary, same flags: `--render-path visibility --geometry-path mesh
--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere off --fog off
--clouds off --post --upscaler native --specular-ms on`. With these flags no `ShadowPasses`, `DirectLightingPasses` or
`ReflectionPasses` exists (`engine.cpp:363-369`), the resolve is `visibility_resolve` and owns every term the fragment evaluates:
all analytic lights unshadowed (`material_shading.h:1021-1048`), legacy hemisphere ambient diffuse and specular (`:1240-1241`,
`:1278`), emission. `--ao` or `--lighting-denoise` other than off must stay off (they create the reflection composite, which takes the
ambient terms: finding F5). Reference noise: none (deterministic). Excluded band: 1-pixel silhouette band of the analytic sphere
projections (decision 12); the excluded fraction is reported and the gate is void below 90 % kept pixels.

Gates (decision 12, frozen):
- [ ] LIT-1 `lit-grid`: `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3 % — negative control: sun term
      dropped from the blended path (`--debug-transparency-corrupt sun`); expected p99 > 30 % (the sun carries most of the radiance of
      the lit hemispheres), must exceed max 3 %.
- [ ] LIT-1 `lit-features` (14b), same metric and thresholds, exact module on both sides — same control.
Ticket acceptance:
- [ ] `lit-limit-12` = `lit-limit-8ref` over the pane mask, 0 ULP (same eight `GPULight` records in the same order) — control: limit 7
      must differ.
- [ ] ticket 09's unlit fixtures through `transparency_lit_fs`: OIT-1 thresholds, OIT-2 0 ULP.
- [ ] `lit-textured`: LIT-1 statistics measured and **reported, not gated** (see Feasibility 3 and Proposed additions).
- [ ] pre-measurement before any F16 shading code: LIT-1's metric between the normal and the forced-overflow capture of F15
      `base-grid-sun` (fragment-stage `shadeSurface` against the compute resolve, existing code) recorded in `docs/opt-log.md`.

Feasibility:
1. Same function, same constants and tables (`frame.dfgTable`, `frame.sheenTable` through the same `FrameConstants`,
   `scene_renderer.cpp:118-130`, `:232-235`); inputs differ only by interpolation: hardware perspective-correct varyings at the pixel
   centre against `visibilityBarycentrics` at the pixel centre (`src/renderer/visibility_math.h:37-71`): float rounding, about 1e-6.
2. Facing: `[[front_facing]]` with counter-clockwise winding against the world-space cross product of the resolve
   (`visibility_resolve.metal:182`), both corrected by `front = frontFacing != mirrored` (`material_shading.h:938`); they differ
   only on edge-on triangles, inside the silhouette band.
3. Derivatives: the fragment uses raster `dfdx/dfdy` (2×2 quad, helper pixels at triangle edges), the resolve analytic barycentric
   derivatives (`visibility_resolve.metal:169-171`), both into `gradient2d` with an 8× anisotropic sampler (`material_shading.h:76`,
   `:89-94`). Untextured materials do not depend on them, so the gated fixtures cannot fail from this; a high-contrast texture can
   differ by a fraction of a mip level along interior triangle edges, with no prior measurement (finding F2).
4. Maths mode: fast maths compiles two shapes of the same source up to 1e-2 apart (`shaders/materials/exact_math_begin.h:4-7`); the
   existing precedent (indexed overflow fragments against the resolve) is a **mean** |d| <= 2e-3
   (`tools/f15_transport_overflow_check.sh:7`; maxima are only printed), not a maximum: p99 1 % has margin, max 3 % has none measured — hence the
   pre-measurement. Half-float rows add 2^-11 = 0.049 %.
5. What breaks it by construction: missing `SPECULAR_MS`; a different ambient owner (composite present); different module in a
   feature scene; `physicalGI` / environment not copied; more local lights than the limit; a base pipeline (no feature bits) serving.

Identity: scenes without blended materials 0 px 8 bit (visual_check, F13/F14 corpus, f15_check states unchanged); the two corpus
models with blended materials are baselined by ticket 43, not here; the fixtures of this ticket are new. Resolve module: base (fast)
for `lit-grid`, exact for `lit-features`.
Determinism: bit-reproducible (no stochastic term; the light selection is a stable sort by (distance, index)).
Cost: estimate 0.15–0.55 ms per full-screen-equivalent of lit blended coverage at 1080p for the BSDF and the analytic lights (basis:
the compute resolve costs 0.095–0.49 ms per 1080p frame, `docs/F15_HANDOFF.md:150`, plus row insertion 0.02–0.03 ms, F16-S3); it is
part of the 1.2 ms budget of decision 13 and is measured on fixture "four panes" by ticket 45. Memory: per-frame uploads only (192 B +
64 B per light), 0 MiB persistent. No struct or payload growth. D2: Sponza has no blended material (3 MASK, 0 BLEND in
`assets/sponza/Sponza.gltf`), so the pass is absent; the band A/B/A is run once because `PipelineCache::request` is touched.
Commands (one GPU process at a time, lock `/tmp/phosphor-gpu-verification.lock`; every capture with `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (CPU, about 5 min)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only lit-grid --only lit-limit
  --only lit-features --only lit-textured --out build/f16-check --expect green` (10 captures + 2 controls, about 4 min GPU)
- one capture, for reference: `build/release/phosphor $SCN lit-grid-alpha1 --render-path visibility --geometry-path mesh --rt off
  --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution
  1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --lighting-seed 1 --specular-ms on
  --pipeline-sync --capture-linear build/f16-check/lit-grid-alpha1/engine.pfm --capture-linear-frame 127 --capture-linear-signal hdr
  --report build/f16-check/lit-grid-alpha1/report.json`
- `tools/visual_check.sh build build/reference`, again with `EXTRA_ARGS=--debug-async-compute` and `--debug-graph-transients`;
  `tools/archive_check.sh build/release build/reference-release`; `tools/hitch_check.sh build/release`; `tools/variant_check.sh
  build/release` (about 15 min GPU in total); `tools/f15_check.py --run --only base-grid-sun --only specular-grid-sun --expect green`.
- D2 band: the tool of ticket 01 with the command of decision 13, A = main 06750122, B = this ticket (about 12 min, quiet machine, AC).
Timebox and fallback: 14b, exact-module fragment in a mesh pipeline (stage-in struct declared in two namespaces): half a day. Fallback:
the fast-module fragment serves feature scenes too, declared in the support table ("blended surfaces of feature scenes are shaded in
fast maths"), LIT-1 on `lit-features` still gates.
Out of this ticket: sun visibility (15), DDGI (16), fog (17), rays and shadows cast by blended surfaces (18), cull classes and
mirrored instances (19), reactive mask and clips (20), the indexed entry point (13), raster transport and `volumeScale` (26, 27),
corpus baselines (43), budgets (45).

Proposed additions (for the planner):
1. A gate (or a declared exclusion) for textured blended surfaces: raster against analytic texture derivatives has no threshold in
   decision 12; `lit-textured` is only reported.
2. `--debug-transparency-corrupt <name>` in the option list of ticket 03 (values used by 14–22: sun, visibility, gi-normal,
   fog-opaque-depth, cull-mirrored, lag, reactive-off, always-present).
3. Freeze the Transparency argument-table slots for tickets 14–17 (buffers 17–25, textures 1–6 are proposed here) in ticket 02 or 09,
   and add `physicalGI` and `sunAngularRadius` to the frozen `GPUTransparencyParams` (two of its `reserved` words).
4. An equality gate for the forced indexed overflow of blended instances (the spec says "(gate)"; decision 12 has DEC-6 only).
5. "Nearest first": nearest to the camera position, directional lights outside the limit (decision 06 does not say).
