# 15: Sun visibility on transparent fragments (LIT-2)
Roadmap: F16.1   Blocked by: 14 — the lit fragment, its light list (sun index) and its parameter block   Blocks: 26, 35 (same ray), 43
Status: ready (not started). Split: **15a** shadow ray in the fragment (RT active), about one agent-day with a timebox; **15b** CSM
cascade lookup (CSM without RT), half a day. 15b does not depend on 15a.

Names by role as in ticket 14 (`TransparencyPasses`, `shaders/transparency.metal`, `tools/f16_check.py`, `$SCN`, the band tool,
`--debug-transparency-corrupt`). Slots marked (proposed).

Objective: the sun term of a transparent fragment is multiplied by a visibility that is (15a) one lite any-hit shadow ray traced in
the fragment function towards the sun centre when RT is active and `--shadows` is not off, (15b) the hard comparison against the CSM
cascade depth maps when `--shadows csm` runs without RT, and 1 with `--shadows off`; a blended surface with alpha 1 then equals the
OPAQUE one within LIT-2 in the two configurations under Reference.

Contracts touched:
- `src/pipeline/pipeline_desc.h:68-70` `linkedFunctions` ("F9 static intersection functions"): today honoured only for compute
  (`src/platform/metal/pipeline_cache.cpp:182-196`); the Mesh branch (`:198-219`) and the Render branch (`:220-230`) ignore the field
  although the key hashes it (`src/pipeline/pipeline_key.cpp:119-121`) — finding F4. Add `setFragmentStaticLinkingDescriptor` to both
  (metal-cpp `MTL4MeshRenderPipeline.hpp:100`, `MTL4RenderPipeline.hpp:183`), with the specialisation rule of `:188-190`. Archive policy
  as for linked compute (`:523-530`, "compiler by policy, never archived"): a linked mesh pipeline is `ArchiveOutcome::NotTried`; no
  entry is added to `shaders/pipelines.mtl4-json` by 15a (0 descriptors against the +8 % budget; the run-time compile is measured by
  ticket 22).
- `src/platform/metal/gpu_memory.h:75`, `gpu_memory.cpp:234-246`: overload `newIntersectionFunctionTable(MTL::RenderPipelineState*,
  MTL::RenderStages, count, category, label)` (metal-cpp `MTLRenderPipeline.hpp:419`).
- `src/platform/metal/rt_consumer.h:19-23`, `rt_consumer.cpp:13-48`: compute-only (`pipelines_.compute`, `ComputePipelineState*`). New
  `RtRenderConsumer` (same file): table created from the resolved **render** state for `MTL::RenderStageFragment`, slot 0 =
  `functionHandle("rt_alpha_lite", RenderStageFragment)` (`MTLRenderPipeline.hpp:397`), recreated when the pipeline object or
  `pipelines_.generation()` changes (`rt_consumer.cpp:18`), buffers 0–7 refilled every frame from `AccelerationStructures::
  traceResources(slot)` (`rt_consumer.cpp:32-41`, `acceleration_structures.h:38-45`); one table per frame slot; owned by
  `TransparencyPasses` (decision 06, last comment). Proven sequence: `bench/f16_spike/s5_fragment_lookups.cpp:485-496`, `:510-521`,
  `:532-541`.
- `src/platform/metal/acceleration_structures.cpp:1045-1054` `declareTraceReads` hard-codes `StageDispatch`: add a stages argument;
  the Transparency pass calls it with `StageFragment` (TLAS, every BLAS, scene data, vertex / index / mesh tables). Writer: "RT TLAS"
  (compute, `:820-842`); consumer-side Fragment of a queue barrier is legal, no producer barrier inside the encoder.
- MSL, `shaders/transparency.metal`: `transparency_lit_rt_fs` (+ `_vc`), a separate entry point because the payload type and the
  two bindings are part of the signature (as `shadow_sun_rt` / `_lite`, `shaders/shadows.metal:514-564`). It calls
  `rtTrace<RtPayloadLite>` (`shaders/rt_common.h:114-146`, payload `:54-59`) like `s5ShadowLookup`
  (`bench/f16_spike/shaders/s5_fragment_lookups.metal:83-94`): `mask = RT_MASK_SHADOW`, `type = RT_PROBE_SHADOW`, `tmin = 0`, `tmax =
  GPUShadowParams::maxTraceDistance`, direction = unit vector to the sun centre (no cone sample: declared), origin =
  `rtOffsetRay(worldPos, n_g)` with `n_g = normalize(cross(dfdx(worldPos), dfdy(worldPos)))` flipped towards the sun — the rule of
  the opaque kernel (`shadows.metal:532-535`) and of `forward_shadow_receiver_fs` (`shaders/forward_surface.inc:89-92`). Linked
  function: `rt_alpha_lite` (`shaders/rt_intersections.metal:168-191`). Add both names to `runsShadeSurface`
  (`pipeline_cache.cpp:422-425`) and to the `_vc` rename (`src/pipeline/forward_variants.cpp:136-160`).
- Sun index: `ShadowPasses::sunIndex()` (`src/platform/metal/shadow_passes.cpp:675`) indexes the engine's list; ticket 14's
  `selectTransparentLights` returns the remapped index, passed as `shadowLight` (`shaders/material_shading.h:715`, used at `:1048`).
- 15b: `fogCsm` (`shaders/fog.metal:13-20`) moves verbatim to `shaders/shadow_csm_lookup.h` (`inline`), used by `fog.metal` and by
  `transparency_lit_fs` / `_rt_fs` (runtime flag). Inputs: `ShadowPasses::readResources()` (`shadow_passes.h:26-31`: `maps[4]`,
  `params`), the pattern of the CSM fog (`src/platform/metal/atmosphere_passes.cpp:343`, `:354`): four `depth2d` reads at
  StageFragment plus `GPUShadowParams`; 1×1 depth dummies when the mode is not CSM. No transmittance map is read (decision 06).
- Parameters: `GPUTransparencyParams::flags` (ticket 02) `TRANSPARENCY_PARAM_SUN_RT` (1) or `TRANSPARENCY_PARAM_SUN_CSM` (2), neither
  = visibility 1; `sunIndex` remapped by ticket 14.
- Proposed slots: buffers 18 TLAS, 19 intersection function table, 20 `GPUShadowParams`; textures 3–6 cascades.
- Mode rule: shadows off -> 1; else RT active (`rt_ && rt_->active()`) -> ray; else CSM lookup. With `--rt on --shadows csm` the
  transparent fragment traces a ray while the opaque path filters the CSM: declared mixed mode, not gated (open question).

F16 path matrix:
- meshlet: gated fixtures. indexed overflow: ticket 13's indexed fragment gets the `_rt` twin through the Render branch above; test =
  forced overflow capture of `lit-shadow-alpha1@rt` against the meshlet capture (ticket 13's judgement).
- forced Apple9: `lit-shadow` @rt and @csm with `--force-family apple9 --pipeline-sync`, same gate, `fallbackDraws == 0`.
- `--rt on/off`: @rt and @csm are the two halves of the gate.
- reconstruction: native = gate; MetalFX temporal: N/A — any `--shadows` mode makes the HDR Float32 and the scaler is refused
  (`src/platform/metal/post_processor.cpp:83-84`); MetalFX denoised: ticket 21.
- fog / atmosphere / clouds: N/A — independent term (ticket 17); gate runs with the three off.
- mirrored instances: `cull-lit` of ticket 19 rerun under the @rt configuration (geometric normal from derivatives is independent of
  winding; it is oriented by the sun direction).
- runtime activation: the linked pipeline compiles at run time (never archived): ticket 22 measures the hitch; deferred draws until
  final. partial render: N/A — no imageblock change.
- async-compute and graph-transients: `lit-shadow-alpha1@rt` with each debug flag = plain capture, 0 ULP.
- scenes without the feature: no transparency pipeline is requested, no table is created: `pipelines.measured.requests` and the RT
  memory category equal to main on D2; `visual_check` 0 px.

Fixture `lit-shadow-opaque` / `lit-shadow-alpha1` (1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static):
- floor: plane y = 0, 16×16 m, base 0.5, roughness 1, OPAQUE.
- receivers (BLEND alpha 1 in `-alpha1`, OPAQUE in `-opaque`; base 0.8, roughness 0.6, metallic 0, single-sided): horizontal pane
  4×4 m centred (0, 0.5, 0), normal +y; sphere radius 0.5 centred (1.2, 1.1, 0.3).
- casters (always OPAQUE, base 0.3): bar 0.2×0.2×3 m centred (−0.6, 0.85, 0), long axis z (0.25 m above the pane); plate
  1×0.02×1 m centred (−1.4, 0.76, 0.8).
- sun: towards the sun normalize(0.35, 0.85, 0.4), irradiance 3.0; no local light; camera (0, 3.2, 4.2) -> (0, 0.5, 0), fovY 60°.
- `@rt`: `--rt on --shadows rt --lighting legacy --gi off --reflections off --ao off --lighting-denoise off`;
  `@csm`: `--rt off --shadows csm --shadow-map-size 8192` and the same remaining flags.

Reference: the engine's own opaque path (`-opaque`, same flags). With `--lighting legacy` and no reflection / AO / denoise flag the
resolve (`visibility_lit_resolve`) owns sun × visibility, ambient and emission (`src/app/engine.cpp:1830-1835`: flags = bit 0, plus bit
16 only for a scenario with a declared environment); the opaque visibility is the filtered sun mask: one cone-sampled ray of the
0.00465 rad disc, temporal moments, 3×3 bilateral (`shadow_passes.cpp:630-646`, `shadows.metal:508-548`, `:638-659`), or PCSS on the
cascades. Noise: the static 128-frame capture converges the temporal mean; the opaque capture is rendered with seeds 1 and 2 and its
own `e` must be below one third of the gate. Bands: 1-pixel silhouette, 2-pixel shadow boundary (decision 12), and the shadow
terminator of the sphere (pixels with N·L < 0.15; declared class of decision 12's common rules); kept fraction reported, void < 90 %.

Gates (decision 12, frozen):
- [ ] LIT-2 `@rt`: as LIT-1, additionally minus a 2-pixel shadow-boundary band: p99 <= 1 %, max <= 3 % — negative control:
      visibility term forced to 1 (`--debug-transparency-corrupt visibility`); expected: umbra pixels (about 10 % of the pane) lit,
      `e` > 100 % there, p99 and max far above the bounds.
- [ ] LIT-2 `@csm`: same metric, thresholds and control.
Ticket acceptance:
- [ ] `fog.metal` after the `fogCsm` move: a CSM-mode fog capture (F14 rig `fog-depths`, `--rt off --shadows csm --atmosphere on
      --fog on`, the kernel `fog_inject`) is 0 ULP before / after; the F14 fog cases of `tools/f13_f14_check.py` keep their states.
- [ ] RT counters of the fragment rays: `alphaTests` / `opaqueAlphaTests` not required; validation layers: 0 messages on `@rt`.

Feasibility: outside the bands the visibility is 0 or 1 in both paths, so LIT-2 reduces to LIT-1. Band width of the opaque path:
penumbra 2 · 0.00465 · 0.25 m / 0.85 = 2.7 mm against a pixel footprint of 8–14 mm on the pane (5 m, 60°, 720 lines) = 0.2–0.35 px,
plus 1 px of the 3×3 filter: below 2 px. The fixture is built for this: **there is no option for the sun radius**
(`src/renderer/shadow_settings.h:18`) and no switch for the filters, so a caster far from the receiver would exceed the band
(finding F8); the gate is not claimed for such scenes. `@csm`: `--shadow-map-size 8192` keeps a texel below 2.2 mm for a cascade
radius up to 9 m; bias: the fragment uses `cascades[c].biasWorld` as `fogCsm` does, the 0.25 m gap is far above it. Fragment against
compute ray: bit-identical results at equal inputs and 0 of 518 400 rays wrong against the CPU BVH (F16-S5, decision 06). What breaks
it: a ray origin rule different from the opaque kernel (terminator acne on the sphere), a cone-sampled direction, the sun index not
remapped, the table not refilled after `pipelines_.generation()` changes.

Identity: scenes without blended materials 0 px (visual_check, F13/F14 corpus, f15_check); `fog.metal` 0 ULP; base module for the
fixture. Determinism: bit-reproducible (one deterministic ray per fragment, no seed).
Cost: ray 0.20–0.24 ms (procedural) to 0.50–0.51 ms (Sponza) per full-screen-equivalent of coverage at 1080p (F16-S5, decision 06);
CSM lookup estimated below 0.05 ms (one nearest depth tap in at most four cascades); both inside the 1.2 ms budget of decision 13,
measured on "four panes" by ticket 45. Memory: one intersection function table per frame slot (RayTracing category), below 0.1 MiB.
No payload growth (`RtPayloadLite` 16 B). D2 band A/B/A required once: `pipeline_cache.cpp` and `fog.metal` are code Sponza runs.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process, every capture `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only lit-shadow@rt --only
  lit-shadow@csm --out build/f16-check --expect green` (6 captures + 2 controls, about 3 min GPU)
- `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 build/release/phosphor $SCN lit-shadow-alpha1 --rt on --shadows rt --lighting legacy
  --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0
  --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --no-pipeline-archive` (validation, 20 s)
- `uv run … python -I tools/f13_f14_check.py` restricted to the fog cases (about 6 min); `tools/visual_check.sh build
  build/reference` (+ the two graph debug flags); `tools/hitch_check.sh build/release`; `tools/f15_check.py --run --only
  transmissive-shadow-pane-sun@rt --only transmissive-shadow-pane-sun@csm --expect green`; D2 band tool of ticket 01 (12 min, AC).
Timebox and fallback: 15a, one day, for the combination the spike did not cover: a static-linked intersection function in a **mesh**
pipeline whose fragment also writes an explicit imageblock (F16-S5 used a vertex + fragment `MTL4::RenderPipelineDescriptor` without
imageblock, `s5_fragment_lookups.cpp:510-521`). No fallback is fixed in decisions 06 / 00 (Proposed additions 1); until the planner
fixes one, a failure leaves 15a partial and 15b plus "visibility 1 with RT sun" declared.
Out of this ticket: blended casters and the lite-ray rule (18), particles' shadow ray (35, compute), DDGI (16), fog (17), soft
shadows on transparent fragments (declared limit of decision 06), the transmittance map on transparent receivers (declared).

Proposed additions (for the planner):
1. The declared fallback of 15a if mesh-pipeline linking fails: (i) blended instances of RT scenes drawn through the indexed vertex +
   fragment pipeline, the combination F16-S5 proved, or (ii) visibility 1 declared.
2. Whether LIT-2 also gates `--rt on --shadows csm` (ray on transparent fragments, PCSS on opaque ones).
3. A debug control for the sun angular radius, so that LIT-2 can be gated on fixtures with distant casters.
