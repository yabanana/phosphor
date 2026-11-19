# 15a: Sun visibility on transparent fragments (part a): one lite shadow ray in the fragment (LIT-2 @rt)
Roadmap: F16.1   Blocked by: 14a — the fragment signature, the reserved slots 18 (TLAS), 19 (intersection table), 20 (`GPUShadowParams`), the parameter block and the remapped sun index; 13b — the indexed draw (OVF-1 and the declared fallback both use its render pipeline); 03 — `--debug-transparency-corrupt visibility`; 04 — bench rig and runner keys; 01 — GPU lock, baselines, band tool; 44 (D07) — only for the OVF-1 lit gate: with a lighting module the opaque overflow fragment `forward_surface_lit_fs` passes a black environment and a zero sun radius (`shaders/forward_surface.inc:190`), which the meshlet resolve does not   Blocks: 26 (the raster transport traces the same ray), 43
Status: ready (round 1 corrected). First of two files split from ticket 15 (15a ray, 15b CSM; 15b does not depend on 15a); one
agent-day with the timebox below.

Objective: when RT is active and `--shadows` is not off, the sun term of a transparent fragment is multiplied by the visibility of one
lite any-hit shadow ray traced in the fragment function towards the sun centre; a blended receiver with alpha 1 then equals the OPAQUE
one within LIT-2 in the `@rt` configuration.

Contracts touched:
- `src/pipeline/pipeline_desc.h:68-70` `linkedFunctions` ("F9 static intersection functions") is honoured only for compute
  (`src/platform/metal/pipeline_cache.cpp:182-196`); the Mesh branch (`:198-219`) and the Render branch (`:220-232`) ignore it although
  the key hashes it (`src/pipeline/pipeline_key.cpp:119-121`). Add `setFragmentStaticLinkingDescriptor` to both (metal-cpp
  `Metal/MTL4MeshRenderPipeline.hpp:100`, `Metal/MTL4RenderPipeline.hpp:183`), with the specialisation rule of `:186-190`. Archive
  policy as for linked compute (`:523-529`, "compiler by policy, never archived"): a linked mesh or render pipeline is
  `ArchiveOutcome::NotTried` and logged; no descriptor is added to `shaders/pipelines.mtl4-json` (0 against the +8 % budget; the
  run-time compile is measured by 22).
- `src/platform/metal/gpu_memory.h:75`, `gpu_memory.cpp:234-246`: overload `newIntersectionFunctionTable(MTL::RenderPipelineState*,
  MTL::RenderStages, u32 count, MemoryCategory, const char* label)` (metal-cpp `Metal/MTLRenderPipeline.hpp:419`).
- `src/platform/metal/rt_consumer.h:17-24`, `rt_consumer.cpp:13-48` are compute-only (`pipelines_.compute`). New `RtRenderConsumer`
  (same files): one table per frame slot created from the resolved **render** state for `MTL::RenderStageFragment`, slot 0 =
  `functionHandle("rt_alpha_lite", RenderStageFragment)` (`Metal/MTLRenderPipeline.hpp:397`), recreated when the pipeline object or
  `pipelines_.generation()` changes (`rt_consumer.cpp:18`), buffers 0–7 refilled every frame from
  `AccelerationStructures::traceResources(slot)` (`rt_consumer.cpp:33-41`); `bind(table, TF_TLAS, TF_IFT)` as `:43-48`. Owned by
  `TransparencyPasses` (decision 06, comments). Proven sequence: `bench/f16_spike/s5_fragment_lookups.cpp:485-496`, `:510-528`,
  `:532-543`. One table per transparent pipeline that traces (meshlet and indexed).
- `src/platform/metal/acceleration_structures.cpp:1045-1054` `declareTraceReads` hard-codes `StageDispatch`: add a `rg::Stages`
  argument (default `StageDispatch`, every existing caller unchanged); the Transparency pass calls it with `StageFragment` (TLAS, every
  BLAS, scene data, vertex / index / mesh tables). Writer: "RT TLAS" (compute); consumer-side Fragment of a queue barrier is legal.
- MSL `shaders/transparency.metal`: `transparency_lit_rt_fs` = 14a's `TRANSPARENCY_FRAGMENT_ARGS` plus
  `instance_acceleration_structure as [[buffer(TF_TLAS)]]` and `intersection_function_table<triangle_data, instancing> ift
  [[buffer(TF_IFT)]]` (separate entry: the payload type and these bindings are part of the signature, as `shaders/shadows.metal:549-564`).
  Visibility: `rtTrace<RtPayloadLite>` (`shaders/rt_common.h:114-146`) like `s5ShadowLookup`
  (`bench/f16_spike/shaders/s5_fragment_lookups.metal:83-94`): `mask = RT_MASK_SHADOW`, `type = RT_PROBE_SHADOW`, `tmin = 0`, `tmax =
  shadow.maxTraceDistance`, `slotCount = shadow.slotCount` (slot 20, `GPUShadowParams`), direction = unit vector to the sun centre (no
  cone sample: declared, support table), origin = `rtOffsetRay(worldPos, n_g)` with `n_g = normalize(cross(dfdx(worldPos),
  dfdy(worldPos)))` flipped towards the sun — the rule of the opaque kernel (`shaders/shadows.metal:530-534`) and of
  `forward_shadow_receiver_fs` (`shaders/forward_surface.inc:89-92`). Linked function `rt_alpha_lite`
  (`shaders/rt_intersections.metal:167-191`). Visibility is passed as `sunVisibility` with `shadowLight = p.sunIndex` (14a).
- `src/platform/metal/pipeline_cache.cpp:422-425` `runsShadeSurface`: add `transparency_lit_rt_fs`; `src/pipeline/forward_variants.cpp`
  `applyVertexColorTwins` (14b's list): add `transparency_lit_rt_fs` so the `_vc` form exists.
- Pipelines: Mesh `{<09b object stage>, transparency_mesh, transparency_lit_rt_fs}` and Render `{transparency_vs,
  transparency_lit_rt_fs}` (13's indexed draw), `linkedFunctions = {"rt_alpha_lite"}`, constants as 14a; served final-only.
- Parameters: `GPUTransparencyParams::flags` `TRANSPARENCY_PARAM_SUN_RT` (1, ticket 02) set when `rt_ && rt_->active()` and
  `--shadows` != off; slot 20 bound to `ShadowPasses::readResources().params` (`src/platform/metal/shadow_passes.h:26-31`).
  `--debug-transparency-corrupt visibility` (03) clears the flag on the host: visibility 1.
- Mode rule: shadows off -> 1; RT active and shadows on -> ray (this ticket); CSM without RT -> 15b. With `--rt on --shadows csm` the
  transparent fragment traces a ray while the opaque path filters the CSM: declared mixed mode, measured and reported, not gated.

F16 path matrix:
- meshlet: LIT-2 @rt below. indexed overflow: OVF-1 lit form on `lit-shadow/alpha=0.5@rt` (13's render pipeline with the linked ray).
- forced Apple9: `lit-shadow@rt` pair with `--force-family apple9 --pipeline-sync`, same gate on the pair (both forced; the opaque sun
  mask kernel is not preset-dependent, N2), `fallbackDraws == 0`.
- `--rt on/off`: this ticket is the RT half; `--rt off` is 15b.
- reconstruction: native = gate; MetalFX temporal: N/A — any `--shadows` mode is a lighting flag and the launcher refuses the temporal
  scaler (`src/core/launch_options.cpp:1360`; N10); MetalFX denoised: excluded (B3, A6; reactive 1 tested by 20a).
- fog / atmosphere / clouds: N/A — independent term (17); the gate runs with the three off.
- mirrored instances: 19's `cull-lit` rerun in `@rt` (the ray origin uses the derivative normal oriented by the sun, independent of
  winding).
- runtime activation: the linked pipeline compiles at run time (never archived): 22 measures the hitch; deferred draws until final.
- partial render: N/A — no imageblock change.
- async-compute and graph-transients: `lit-shadow-alpha1@rt` with each flag == plain capture, 0 ULP.
- scenes without the feature: no transparent pipeline, no table: `pipelines.measured.requests` and the RT memory category equal to
  main on D2; `visual_check` 0 px.

Fixture `lit-shadow-opaque` / `lit-shadow-alpha1` (bench of 04; 1280×720, 128 frames, capture frame 127, fixed timestep, seed 1,
static, environment 0; N11: the casters are opaque, only the receiver pane is blended):
- floor: plane y = 0, 16×16 m, base 0.5, roughness 1, OPAQUE.
- receiver: horizontal pane 4×4 m centred (0, 0.5, 0), normal +y, single-sided, base 0.8, roughness 0.6, metallic 0: BLEND alpha 1 in
  `-alpha1`, OPAQUE in `-opaque`; `/alpha=0.5` variant for OVF-1.
- casters (always OPAQUE, base 0.3): bar 0.2×0.2×3 m centred (−0.6, 0.85, 0), long axis z (0.25 m above the pane); plate 1×0.02×1 m
  centred (−1.4, 0.76, 0.8); sphere radius 0.5 centred (1.2, 1.1, 0.3).
- sun: towards the sun normalize(0.35, 0.85, 0.4), irradiance 3.0; no local light; camera (0, 3.2, 4.2) -> (0, 0.5, 0), fovY 60°.
- shadows on the pane (doctest of the geometry, `tests/test_transparency_validation.cpp`): bar x ≈ −0.74, z ∈ [−1.67, 1.34]; plate
  centred (−1.51, 0.5, 0.68); sphere centred (0.95, 0.5, 0.02); every umbra inside the pane, together about 17 % of its area; exactly
  one blended object in the rig, so no blended receiver lies in a blended caster's shadow (B4).
- `@rt` flags: `--rt on --shadows rt --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere off
  --fog off --clouds off`.

Reference: the engine's own opaque path (`-opaque`, same flags). With `--lighting legacy` and no reflection / AO / denoise flag the
resolve (`visibility_lit_resolve`) owns sun × visibility, ambient and emission (`src/app/engine.cpp:1830-1835`: bit 0, plus bit 16 for
the bench's declared environment); the opaque visibility is the filtered sun mask (one cone-sampled ray of the 0.00465 rad disc,
temporal moments, 3×3 bilateral: `src/platform/metal/shadow_passes.cpp:630-646`, `shaders/shadows.metal:518-548`). Noise: the static
128-frame capture converges the temporal mean; the opaque capture is rendered with seeds 1 and 2 and its own `e` must be below one
third of the gate (else frames are raised first). ROI: the pane mask minus the 1-pixel silhouette band and the 2-pixel
shadow-boundary band (decision 12); kept fraction reported, void below 90 %.

Gates (decision 12, frozen, copied verbatim):
- [ ] LIT-2 alpha 1 = opaque, sun shadows on — as LIT-1 (`e` over the surface mask minus a 1-pixel silhouette band), additionally
      minus a 2-pixel shadow-boundary band: p99 <= 1 %, max <= 3 %, on `lit-shadow@rt` — negative control: visibility term forced to 1
      (`--debug-transparency-corrupt visibility`); expected: the umbrae (about 17 % of the pane) lit, `e` > 100 % there, p99 and max
      far above the bounds.
- [ ] OVF-1 forced overflow = meshlet, lit rigs: `lit-shadow/alpha=0.5@rt` forced (`--debug-meshlets 1 --debug-meshlets-corrupt
      count`, A11) vs meshlet capture: mean abs <= 2e-3 (the F15 overflow rule, over the frame and over the pane ROI) — negative
      control: blended instances left in the opaque overflow passes (`--debug-transparency-corrupt overflow-opaque`, 13): the pane is
      drawn opaque under its half-transparent row, mean abs over the pane ≫ 2e-3. Evaluated after ticket 44's D07 fix (dependency
      above); measured and reported before it.
Ticket acceptance:
- [ ] Rerun of LIT-2 @rt after ticket 18a lands (lite rays then ignore blended casters; the rig has none, so the result must not
      move: recorded).
- [ ] RT counters of the fragment rays: `opaqueAlphaTests` contribution 0 (the casters are opaque instances); API + shader validation
      0 messages on `lit-shadow-alpha1@rt` with `--no-pipeline-archive`.
- [ ] `declareTraceReads` default-stage callers unchanged: `tools/f15_check.py` transmissive-shadow keys `@rt` green.

Feasibility: outside the bands the visibility is 0 or 1 in both paths, so LIT-2 reduces to LIT-1 (14a). Penumbra of the opaque path:
bar 2 · 0.00465 · 0.30 m = 2.7 mm, sphere up to 2 · 0.00465 · 1.02 m = 9.5 mm, against a pixel footprint of 8–14 mm on the pane
(about 5 m, 60°, 720 lines) = 0.2–1.2 px, plus 1 px of the 3×3 filter: inside 2 px. There is no option for the sun radius
(`src/renderer/shadow_settings.h:18`) and no switch for the filters, so a caster far from the receiver would exceed the band; the gate
is not claimed for such scenes (declared). Fragment vs compute ray: bit-identical at equal inputs and 0 of 518 400 rays wrong against
the CPU BVH (F16-S5, decision 06). What breaks it: a ray origin rule different from the opaque kernel (acne), a cone-sampled
direction, the sun index not remapped, the table not refilled after `pipelines_.generation()` changes.
Identity: scenes without blended materials 0 px (`visual_check`, F13/F14 corpus, `f15_check`); base module for the fixture.
Determinism: bit-reproducible (one deterministic ray per fragment, no seed).
Cost: ray 0.20–0.24 ms (procedural) to 0.50–0.51 ms (Sponza) per full-screen-equivalent of coverage at 1080p (F16-S5); inside "lit
blended coverage <= 1.2 ms" (decision 13), measured on "four panes" by 45. Memory: one intersection function table per frame slot and
transparent pipeline (RayTracing category), below 0.1 MiB. No payload growth (`RtPayloadLite` 16 B). D2 band required once
(5-replica paired rotation, A1): `pipeline_cache.cpp` and `acceleration_structures.cpp` are code Sponza runs.
Commands (runner takes the lock; other GPU commands through `python3 tools/gpu_lock.py`; every capture `--pipeline-sync`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU; `tests/test_pipeline_key.cpp`
  gains a linked mesh descriptor case)
- `python3 -I tools/f16_check.py --run --expect green --only lit-shadow@rt --out build/f16-check/t15a` (opaque seeds 1 and 2, alpha1,
  control: 4 captures, 2 min GPU); `--variant overflow --only lit-shadow-half@rt` (after 44; 3 captures, 1 min); `--family apple9
  --only lit-shadow@rt` (1 min)
- `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2
  --material-scenario lit-shadow-alpha1 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting legacy --gi off
  --reflections off --ao off --lighting-denoise off --post --upscaler native --transparency on --resolution 1280x720 --frames 8
  --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --no-pipeline-archive` (validation, 20 s)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (+ the two graph debug flags, 9 min);
  `tools/hitch_check.sh build/release`; `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I
  tools/f15_check.py --run --only transmissive-shadow-pane-sun@rt --expect green` (3 min); D2 band `python3 -I tools/f16_band.py run
  --out build/f16-band/t15a --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` (10 min, quiet, AC).
Timebox and fallback: one day for the combination F16-S5 did not cover: a statically linked intersection function in a **mesh**
pipeline whose fragment also writes an explicit imageblock (F16-S5 used a vertex + fragment pipeline without imageblock,
`bench/f16_spike/s5_fragment_lookups.cpp:510-528`). Fallback fixed in advance (spec "Lighting of transparent fragments", decision 06
"Linking"): blended instances of RT scenes are drawn by the indexed vertex + fragment pipeline `{transparency_vs,
transparency_lit_rt_fs}` inside the Transparency pass in every frame (13's draw path; no object-stage culling: declared cost, measured
on `lit-shadow` and on "four panes"); the same gates apply.
Out of this ticket: the CSM lookup (15b); blended casters and the lite-ray rule (18a); particles' shadow ray (35, compute); DDGI (16);
fog (17); soft shadows on transparent fragments and the transmittance map on transparent receivers (declared limits of decision 06).

Round 1 changes: B4/N11 (the sphere is an opaque caster; geometry doctest; rerun after 18a), m4 (the fallback is fixed by the spec and
decision 06; the former proposed addition is removed), M8 (slots 18–20 and the signature come from 14a), M3 (OVF-1 lit form with a
control that can fail; D07 dependency), M2/A6 (no column points at ticket 21), N10, A11, N17 (01, 04), split into 15a / 15b.
