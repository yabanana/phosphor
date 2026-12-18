# 18a: Ray and light-list rules of blended instances (SHD-1, SHD-3)
Roadmap: F16.1   Blocked by: 06 — `MATERIAL_FLAG_BLEND` on the GPU material, the scene's blended counts and the blend gate's `heldBlendInstanceCount()` (R7 hook, 06's name), `tools/f15_corpus.py --engine-arg` and the `--transparency off` corpus gate whose image half 06 delegates here; 02 — the debug constants `RT_CORRUPT_BLEND_OPAQUE` (4) and `RT_TRANSMITTANCE_BLEND_OPAQUE` (`1u << 2`) and the option indices `TRANSPARENCY_CORRUPT_CASTER_OPAQUE` (7) / `_TLAS_OPAQUE` (8) (02's round-2 names, R1); 08 — blended instances out of the visibility buffer (`blend-ghost` needs the pane drawn by nothing opaque); 09b — the pane drawn by the Transparency pass and the identity composite of 09a; 13a — the three opaque overflow passes leave blended instances out, which the `blend-ghost` forced-overflow line needs (before 13a they draw the alpha-0 pane opaque, 08's declared interim; directive S6, round-3 OIT review M4); 13b is not needed for it: whether or not the indexed transparent draw adds the alpha-0 pane's rows, they are the identity (`(0·C, 1)`); 04 — the bench room helper and `tools/f16_check.py` (`blend-ghost` keys); 03 — `--debug-transparency-corrupt caster-opaque` (SHD-1 and, through 18b, SHD-2) and `tlas-opaque` (SHD-3), 03's names; 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, `build/f16-baseline/corpus`, forced-Apple9 baselines)   Blocks: 18b, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 9795c32f, 18a1 84e3c066; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): SHD-1 1/1 (1/1), SHD-3 3/3 (3/3), 13/13 keys including the RT-check keys (`coverage-rt-checks`, 3 controls fail), `shd1-coverage@rt-apple9` and `blend-ghost` under overflow, Apple9, async and transients; PARTIAL: device gates met; open boxes: the `--transparency off` corpus identity of the four blended models has no step. Planning status before writing: ready (round 3 corrected). First of two files split from ticket 18 (18a rays, light list, RT proxy, CPU check; 18b CSM);
about one agent-day.

Objective: every ray system of decision 10 treats an instance whose material has `MATERIAL_FLAG_BLEND` by one rule — transmitted
shadow rays attenuate by coverage `ln(1 − alpha)` and continue, every other ray type rejects the hit — and a blended emissive mesh is
not a sampled light; SHD-1 holds on the coverage-shadow rig at `@rt` and SHD-3 (alpha 0 = absent, 0 ULP) holds in every RT mode;
neither RT payload changes size.

Contracts touched:
- `shaders/rt_scene.metal:74-76`: instance option NonOpaque (8) also for BLEND (`:69`, double-sided -> no culling, unchanged). Decided
  on the GPU every frame from the material flags: no BLAS / TLAS rebuild (`src/platform/metal/acceleration_structures.cpp:298`,
  `setOpaque(false)`). Control `tlas-opaque`: `GPURtParams::corruption` (read by `rt_write_instances`, `shaders/rt_scene.metal:22-26`;
  `src/renderer/gpu_types.h:420`, values `RT_CORRUPT_*` `:388-391`) takes 02's `RT_CORRUPT_BLEND_OPAQUE` (= 4, the next free value
  after `RT_CORRUPT_BLAS` = 3; 02's round-2 constant, R1), set by `--debug-transparency-corrupt tlas-opaque`: BLEND instances keep the
  Opaque option (4).
- `shaders/rt_intersections.metal:115-163` `rt_alpha_generic`: a BLEND branch before the cutoff test: for
  `RT_PROBE_SHADOW_TRANSMITTED` add `ln(max(1 − a, 1e-6))` to the three channels of `payload.lnTransmittance` and return false (`a >=
  1` returns true: a blocker); every other ray type returns false (invisible). `a` = base alpha × base-colour texture alpha at level 0
  with the slot transform × COLOR_0 alpha × layer coverage: the arithmetic of `rtAlphaMaskedTest` (`:66-113`) factored into
  `rtCoverageAlpha()`, the cut-out test becoming `rtCoverageAlpha() >= cutoff` with unchanged operations. The duplicate filter
  (`:17-21`, `kRtTransmitList = 8`, `shaders/rt_common.h:29`) is factored out of `rtAccumulateTransmittance` and applied to blended hits
  as to glass. A material that is BLEND and transmissive is handled as BLEND only (decision 10: coverage only; it is drawn by the
  raster transport). `opaqueAlphaTests` (`:148`, `:187`, "must stay zero") does not count blended instances. Control `caster-opaque` (03's value for
  SHD-1; with RT shadows it acts here, with CSM in 18b): `GPURtParams::transmittanceFlags` (`gpu_types.h:421`, `RT_TRANSMITTANCE_*` `:401-402`) takes 02's
  `RT_TRANSMITTANCE_BLEND_OPAQUE` (= `1u << 2`, the next free bit; 02's round-2 constant, R1): the BLEND branch returns true (a blocker)
  for every ray type.
- `shaders/rt_intersections.metal:167-191` `rt_alpha_lite`: `if (blend) return false;` first: AO (`shaders/ao.metal:25-26`), fog rays
  (`shaders/fog.metal:27-28`), the lite sun kernel, the lite subsurface walk, base `reflection_rt` and the fragment ray of 15a ignore
  blended casters (decision 06); with `RT_TRANSMITTANCE_BLEND_OPAQUE` set (`caster-opaque`) it returns true.
- Payloads: `RtPayload` stays 128 B (`rt_common.h:47`), `RtPayloadLite` 16 B. The intersection functions are linked in every RT kernel:
  the pin comment `rt_common.h:41-46` applies — re-validate the metal-tt archive translation and the run-time JIT of
  `reflection_rt_lobe` (`--no-pipeline-archive`, PIPELINES failures 0).
- Kernel serving: the sun kernel is `shadow_sun_rt_lite` unless the feature union has TRANSMISSION
  (`src/platform/metal/shadow_passes.cpp:123`, `:437`), and the lite entry cannot attenuate. New predicate
  `transmittedShadowCasters` = transmission in the union, or (transparency effective and 06's `blendedInstanceCount() +
  heldBlendInstanceCount() > 0`: instances whose material requests BLEND, applied or still held by the R7 gate), passed by the engine to `ShadowPasses` and to the
  glass-walk choice `src/platform/metal/visibility_renderer.cpp:216-218`, used at `shadow_passes.cpp:437`. Requesting on the
  *requested* count lets the full kernel compile while a run-time BLEND edit is held: 22's readiness set includes the new accessor
  `ShadowPasses::coverageSunReady()` (full kernel final, or no RT sun consumer), so the edit is applied only when the full kernel
  serves and no frame draws a blended caster through the lite fallback. The existing `transmitPipes.serve` fallback (lite kernel,
  counted fallback use) remains only for the F15 case of a transmission feature appearing at run time; captures use `--pipeline-sync`.
  With `--transparency off` the requested count is not consulted (no transparency module): F15 kernel choice unchanged. The temporal kernel keeps its scalar history unless the scene has glass
  (`shadow_passes.cpp:380`: coverage is grey). DI, GI and lobe-reflection kernels already trace the full payload.
- `src/renderer/local_light_scene.cpp:15-18`: skip BLEND materials next to the UNLIT skip (`:17`).
- `src/renderer/rt_proxy.cpp:366`: protect meshes used by a BLEND material (coverage needs the full mesh's uvs); the refusal of a
  proxied mesh whose material changes (`acceleration_structures.cpp:614-620`) then covers a run-time switch to BLEND.
- `src/renderer/rt_check.cpp:102-139` `alphaTest`: a BLEND material is `Reject` for the probe types the readback check knows
  (`--rt-probe primary|shadow|ao|diffuse`, `src/core/launch_options.cpp:895-902`). doctest in `tests/test_rt_check.cpp`.
- `tools/f15_shadow_fixtures.py` gains the caster kind `coverage` (pane transmittance `1 − a`, straight line); `tools/f15_check.py`
  gains the keys `coverage-shadow-panes-sun@rt` (this ticket) and `@csm` (18b), kind `transmissive-shadow-ratio` (`:844` pattern),
  with the analytic truth below; `src/testbench/transmissive_shadow_validation.cpp` gains the scenario `coverage-shadow-panes-sun`.
- No pipeline descriptor added; the linked compute pipelines are never archived (`src/platform/metal/pipeline_cache.cpp:523-529`).

F16 path matrix:
- meshlet / indexed overflow: N/A for the rules (no camera raster path changes); `blend-ghost` also with 04's `--variant overflow`
  (`--debug-meshlets 1 --debug-meshlets-corrupt count`, A11, directive S5): 0 ULP against `blend-ghost-none --variant overflow` in RT
  mode A. 13a (a blocker) keeps the alpha-0 pane out of the three opaque overflow passes; with or without 13b's indexed draw the pane's
  rows are the identity, so the comparison needs 13a only; D07 (44c) acts equally on both captures (both drawn by the overflow
  fragments, environment 0).
- forced Apple9: `coverage-shadow@rt` and `blend-ghost` (mode A with DDGI on the reduced grid) with `--force-family apple9
  --pipeline-sync`, each against its own forced twin (N2: SHD-3 compares two forced runs; SHD-1 against the analytic truth).
- `--rt on/off`: this ticket is the RT half; the CSM half is 18b.
- reconstruction: N/A — no reconstruction input changes (the opaque receivers' sun mask is filtered as before).
- fog / atmosphere / clouds: `blend-ghost` mode A runs with `--atmosphere on --fog on` (RT froxel source: lite rays ignore the pane).
- mirrored instances: `coverage-shadow` has one pane with scale (−1, 1, 1): coverage does not depend on facing.
- runtime activation: the BLEND bit reaches the GPU only when 22's readiness holds (R7, including `coverageSunReady()` with RT
  shadows); the option changes on the next "RT instances" pass; 22's `activation-toggle` with `--rt on --shadows rt` covers it.
- partial render: N/A. async-compute and graph-transients: `blend-ghost` mode A with each flag, 0 ULP against plain.
- scenes without the feature (directive S9: on the visibility path): the new branches are never taken; `tools/f16_exact.sh` (five
  visibility-path RT cases, Sponza D2 among them) PFM `cmp`-identical to `build/f16-baseline/exact`; F13/F14 corpus and `f15_check`
  states, the 17 transmission and 8 transmissive-shadow keys of `tools/f15_check.py` green; D2 band. `visual_check` ×4 is the forward
  regression only.

Fixtures (1280×720, fixed timestep, seed 1, static, environment 0):
- `coverage-shadow-panes-sun@rt` (bench `TransmissiveShadowValidation`, `--bench 2 --material-scenario`; 128 frames, the engine
  capture is the mean of the last 8 frames as in F15): the F15 rig (`tools/f15_shadow_fixtures.py:17-21`): floor 16×16 m at y = 0,
  base 0.8, diffuse; five horizontal panes 1.2×1.2 m at y = 0.8, z = 0, BLEND, base colour 1, double-sided: x = −3.2 alpha 0.25;
  x = −1.6 alpha 0.5; x = 0 alpha 0.75; x = 1.6 alpha 1.0; x = 3.2 base alpha 1 with a procedural 8×8 alpha checker 0.2 / 0.8 in a 64²
  texture and scale (−1, 1, 1). Sun towards (0, cos 20°, −sin 20°), irradiance 3.0, angular radius 0.00465. Camera target
  (0, 0.4, 0), distance 6, elevation 35° (position (0, 3.84, 4.91)), fovY 60° (the shadows fall on z ∈ [−0.31, 0.89]; the panes hide
  the floor only for z ∈ [−2.05, −0.53]). Flags `--rt on --shadows rt --lighting legacy --gi off --reflections off --ao off
  --lighting-denoise off`.
- `blend-ghost` / `blend-ghost-none` (bench of 04, 64 frames, capture frame 63): the room of `TransparencyValidation::addRoom()`
  (shared with 16; interior x ∈ [−2, 2], y ∈ [0, 3], z ∈ [−2, 2], 0.1 m walls, roughness 1, metallic 0, floor / ceiling / back wall
  base 0.7, left wall (0.8, 0.1, 0.1), right wall (0.1, 0.8, 0.1), front open; sun towards normalize(0, 0.35, 0.94), irradiance 3.0)
  with an OPAQUE sphere radius 0.5 at (0.8, 0.5, 0) and, in `blend-ghost` only, one BLEND pane 2×2 m, alpha 0, double-sided, base
  0.8, emissive (2, 2, 2), centred (0, 1.5, 0.5) facing +z, created **last** (its bucket and slot come after every other instance, so
  no other slot changes, `src/renderer/scene_store.cpp:584-597`). RT modes (SHD-3 "every RT mode"): A `--rt on --shadows rt
  --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --atmosphere on
  --atmo-freeze-clock --fog on --clouds off`; B `--rt on --shadows rt --lighting clustered --gi cache --reflections rt --ao rtao
  --lighting-denoise custom`; C `--rt on --shadows rt --lighting brute --gi restir --reflections rt --ao rtao --lighting-denoise
  custom` (ReSTIR GI is refused under forced Apple9, `launch_options.cpp:1427-1428`: C is native only).

Reference: `coverage-shadow`: the analytic product for planar panes (decision 12): per caster region T = `1 − a` (0.75, 0.5, 0.25, 0,
and per pixel `1 − α(level-0 bilinear lookup of the checker at the straight-line hit point)` for the checker pane, mean 0.5), with
the masks, envelopes (0.06 m `rt`) and the ratio evaluator of the F15 runner (`tools/f15_check.py:231-238`); noise: none in the
truth, the engine capture is the 8-frame mean. `blend-ghost`: `blend-ghost-none` of the same mode (identity, 0 ULP).

Gates (decision 12, frozen, copied verbatim):
- [x] SHD-1 RT coverage shadow — per caster region, received light ratio vs reference: mean error <= 5 %, p95 <= 15 % (the F15
      transmissive-shadow bounds), on `coverage-shadow-panes-sun@rt` — negative control: blended caster treated as opaque
      (`--debug-transparency-corrupt caster-opaque`); expected T = 0 for every pane: errors of 100 % (alpha 0.25), 100 % (0.5), 100 %
      (0.75), must exceed mean 5 %.
- [x] SHD-3 ghost — a blended surface with alpha 0: 0 ULP against the scene without it, in every RT mode (`blend-ghost` vs
      `blend-ghost-none`, modes A, B, C, linear HDR capture) — negative control: blended instance kept opaque in the TLAS
      (`--debug-transparency-corrupt tlas-opaque`); expected: the pane shadows the back wall and appears in reflections and GI, more
      than 1 % of the pixels differ.
Ticket acceptance:
- [x] `RT checks N failures 0` (`src/app/engine.cpp:1081`) with `--debug-rt 1` on `coverage-shadow` for each `--rt-probe`; the
      existing controls `--debug-rt-corrupt transform|mask|blas` still fail.
- [x] `opaqueAlphaTests == 0` in the RT counters of `coverage-shadow@rt` and `blend-ghost` mode A. — final battery (attempt 6): `opaque_alpha_zero` true on `blend-ghost-rt-checks@A` and `opaque_alpha_tests` 0 on every `coverage-rt-checks` arm (published in summary.json, not part of the key verdict)
- [x] Alpha 1.0 pane: its shadow region equals that of the same pane authored OPAQUE, 0 ULP on its floor pixels (the ray ends at a
      blocker in both). — final battery (attempt 6): `coverage-opaque-twin` judge: 8136 region pixels, max 0 ULP, 0 differing
- [x] The light list of `blend-ghost` has no triangle light: `DirectLightingPasses::lightCount()` equal to `-none` (mode A). — final battery (attempt 6): `blend-ghost-lights@A` sampled_lights 0 / 0 for pane and none, control `transparency-off` fails
- [x] `blend-ghost` mode A forced overflow (above) 0 ULP against `-none`.
- [x] `reflection_rt_lobe` JIT with `--no-pipeline-archive` on F15 `specular-grid-sun --reflections rt`: PIPELINES failures 0. — final battery (attempt 6): 6.3 `runtime JIT of reflection_rt_lobe` PASS
- [ ] `--transparency off` identity of BLEND scenes, image half (written in 06, delegated by 06 to the first readers of bit 4,
      directive R5 / S13, round-3 OIT review m8; run here as 06 states it): the four corpus models with blended materials
      (ClearCoatTest, DiffuseTransmissionTest, IridescenceDielectricSpheres, IridescenceMetallicSpheres) captured by `tools/f15_corpus.py
      --engine-arg=--transparency --engine-arg=off` (06's repeatable option; the corpus rig `tools/f15_corpus.py:151-165` traces RT
      shadows and RT reflections, the systems this ticket changes) are 0 px (`image_diff` of the 8-bit `engine.png`) against 01b's
      `build/f16-baseline/corpus` — control: ClearCoatTest without the two `--engine-arg` must differ (bit 4 applied: its blended
      materials are drawn by the Transparency pass and follow this ticket's ray rules), proving the comparison sees the bit. — open at the final battery (attempt 6): no battery step runs the `--transparency off` corpus identity of the four blended models with the ClearCoatTest control on the final binary: 17.06.b1-b8 ran them transparency-on on the pre-09b tree (0 px, attempt 5 carried) and gate 43-RUN FAIL by rule (C1-BLEND unattributed 566 / 19 / 612 px)

Feasibility: SHD-1: the accumulation is the F15 path with a scalar factor: order independent (sum of logarithms), bounded (dedup list
of 8; a ninth surface is counted once per invocation: the declared F15 limit). T = 1 − a holds exactly for a straight ray through one
pane; the sun's cone sample and the filters act only inside the envelope the F15 evaluator excludes; the F15 transmissive keys pass the
same bounds with this evaluator. SHD-3: `ln(1 − 0) = 0` exactly, every other ray type rejects the hit, the pane is not a light, and the
composite is the identity where `T_total = 1` and colour 0 (spec), so no arithmetic differs; the TLAS holds one more instance, which
can change only a ray with two hits at equal distance (none in the fixture); the pane's slot is the last, so slot-keyed hashes and
histories of other instances are unchanged. A non-zero difference is explained before anything else is concluded.
Identity: scenes without blended materials 0 px (`visual_check`, F13/F14 corpus, `f15_check` states); `--transparency off` reproduces
F15 for scenes with blended materials (the flag is not set, ticket 06). Module: N/A (no resolve code).
Determinism: bit-reproducible with the same seed (no new random number; the accumulation is order independent).
Cost: one flag test per non-opaque candidate hit; the sun kernel with the 128-byte payload only in scenes with blended or transmissive
casters (+0.06 ms measured for glass on Sponza D2, comment at `shaders/shadows.metal:514-516`). No payload growth. D2 band A/B/A
**required** (5-replica paired rotation, A1): `rt_intersections.metal` and `rt_scene.metal` are code Sponza runs.
Commands (GPU lock; every capture `--pipeline-sync`; command lines checked against `src/core/launch_options.cpp`, R19: modes A–C
use `--rt on` with every RT-only flag, `:1364`, `:1371-1372`; `--gi` with a non-legacy `--lighting`, `:1424-1425`; `--gi restir` is refused
under forced Apple9, `:1427-1428`, so mode C is native only; `--atmo-freeze-clock` with F14; `--debug-rt` / `--rt-probe` with
`--rt on`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU; new cases in
  `tests/test_rt_check.cpp`, `tests/test_rt_proxy.cpp`, `tests/test_transmissive_shadow_validation.cpp`)
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  coverage-shadow-panes-sun@rt --expect green` (3 min GPU), then the 8 `transmissive-shadow-*` keys and the 17 transmission keys (20
  min GPU + reference cache)
- `python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2 --material-scenario coverage-shadow-panes-sun
  --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting legacy --debug-rt 1 --rt-probe shadow --frames 16
  --warmup 0 --fixed-timestep --no-ui --no-vsync --pipeline-sync` (repeat for primary, ao, diffuse; 4 × 10 s)
- `python3 -I tools/f16_check.py --run --expect green --only blend-ghost --out build/f16-check/t18a` (3 modes × 2 + controls + overflow
  + forced Apple9: 11 captures, 4 min GPU)
- `--transparency off` corpus identity (06's command; the tool holds the GPU lock itself, about 2 min): `python3 -I tools/f15_corpus.py
  --run --binary build/release/phosphor --corpus <approved corpus copy> --out build/f16-corpus/t18a-off --only ClearCoatTest --only
  DiffuseTransmissionTest --only IridescenceDielectricSpheres --only IridescenceMetallicSpheres --engine-arg=--transparency
  --engine-arg=off`, then `build/release/image_diff` of each `build/f16-corpus/t18a-off/captures/<model>/engine.png` against
  `build/f16-baseline/corpus/captures/<model>/engine.png` (`run_models` writes under `captures/`, `tools/f15_corpus.py:304`); the
  control: the same without the two `--engine-arg`, `--only ClearCoatTest --out build/f16-corpus/t18a-on` (launcher: `--transparency`
  is never refused, 03's row)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t18a` and `cmp` against `build/f16-baseline/exact`
  (≈2 min); `tools/archive_check.sh build/release build/reference-f16-base` (01b's Release references); D2 band `python3 -I tools/f16_band.py run --out build/f16-band/t18a
  --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` (10 min, quiet machine, AC).
Timebox and fallback: half a day for a compiler failure of the linked intersection functions after the edit (the ICE history of
`rt_common.h:41-46`); fallback: one helper shared by both entries and, if no form compiles, "blended instances have TLAS mask 0"
(invisible to every ray, no coverage shadow from rays): then SHD-1 fails and the ticket is partial, back to the owner (item D1); no
threshold changes.
Out of this ticket: the CSM depth maps and transmittance map (18b); the ray of transparent fragments (15a); particles in the TLAS
(excluded, decision 08); decals at secondary hits (excluded); D01 (ticket 44a, same shader sites); support-table entries (03); budgets
(45).

Round 1 changes: M3/A5 (SHD-1 and SHD-3 gated verbatim with decision 12's controls; the former "no gate" status and proposed additions
1 and 3 are removed), M9/N17 (blocked by 04, 08, 09b and 01a/01b; the room geometry defined here and shared with 16 through one helper),
SHD-3 "in every RT mode" made explicit (three modes), N2 (forced Apple9 against a forced twin), split into 18a / 18b.

## Round 2 changes

- M2 / R1: the SHD-1 control is 03's `caster-opaque` (round 2: 03 keeps one name for SHD-1 and SHD-2, index 7, refused without
  `--shadows rt|csm`), SHD-3's is 03's `tlas-opaque`; the constants `RT_CORRUPT_BLEND_OPAQUE` (4) and `RT_TRANSMITTANCE_BLEND_OPAQUE`
  (`1u << 2`) are cited from 02 (both values are free in `gpu_types.h:388-391`, `:401-402`); Proposed addition 1 deleted.
- R7: the sun-kernel choice reads 06's applied + held BLEND instance counts so the full kernel compiles while an edit is held, and
  `ShadowPasses::coverageSunReady()` joins 22's readiness set (round-2 OIT review B1's list); no lite-kernel frame for a blended
  caster after a run-time edit; `--transparency off` keeps the F15 choice.
- Blocks: "44" renamed 44a (D01 edits the same shader sites).
- R19: command lines checked against the launcher.

## Round 3 changes

- OIT review M4 / directive S6: blocked by 13a, the real dependency of the `blend-ghost` forced-overflow line (before 13a the opaque
  overflow passes draw the alpha-0 pane opaque); 13b is not needed because the pane's indexed rows would be the identity; the overflow
  arguments come from 04's `--variant overflow` (directive S5).
- OIT review m8 / directive S13 (coordinator's cross-lane item): the image half of 06's `--transparency off` corpus gate is re-run here
  with 06's command (`tools/f15_corpus.py --engine-arg=--transparency --engine-arg=off`, four models, RT corpus rig, 0 px against 01b's
  corpus baseline), with a control.
- OIT review m13: `archive_check` uses `build/reference-f16-base`.
- OIT review m14: `visual_check` runs four times.
- Directive S9: "scenes without the feature" on the visibility path (`tools/f16_exact.sh`).
- Directive S13: Blocks line = the reverse of the Blocked-by lines (18b, 43, 45, 46); 44a removed (its line names 18b only).
