# 44c: Inherited defect D07 — indexed-overflow lit fragments receive a black declared environment and a zero sun angular radius
Roadmap: F15 residue carried into F16 (audit D07; owner J2, 2026-11-19: fixed in F16 with a fixture that fails first, separate commit)
Blocked by: 01a — GPU lock (`tools/gpu_lock.py`), `tools/f16_exact.sh`, `tools/f16_band.py`; 01b — frozen base binary
`build/f16-base/phosphor` (the pre-fix control), `build/f16-baseline/exact`, `build/reference-f16-base`. Nothing else: the fix is one MSL call site and the
fixture is a versioned script on an existing `MaterialValidation` scenario (no bench rig, no `f16_check` key, so 04 is not needed).
Blocks: 19, 38c, 40, 43, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: partial (wave 3, merged at f7763ebb: correctness gates and the overflow procedure green; D2 band pending, residue W3-R10;
gate boxes below not yet reconciled). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): gate 44c-FIXTURE PASS (16.5, attempt 5 carried: the fixture fails on the base binary and passes on the fixed one), the four F13 / F15 overflow scripts 16.1-16.4 PASS (attempt 5, carried), 44c-VISUAL-IDENTITY (row 4, 0 px x4) and 44c-EXACT-IDENTITY (row 7, 5 / 5 byte-identical, attempt 5 carried); the sun-variant report and a before / after table of the four scripts' mean differences have no battery step; PARTIAL: device gates met; open boxes: the sun-variant reading and the before / after mean-difference comparison have no step. Original status: ready (round 3 corrected). New ticket split from the former 44 (review B2: D07 was in the owner's scope J2 and in the index but
in no ticket); about half an agent-day.

Objective: a frame drawn through the indexed overflow fallback passes the same declared environment and sun angular radius to
`shadeSurface` as the visibility resolve, so a lit forced-overflow capture equals the meshlet capture within the F15 overflow rule on a
rig with a declared environment > 0 and a sun; the fixture fails on the unfixed tree.

## Contracts touched
- Defect: `shaders/forward_surface.inc:186-190` (`forward_surface_lit_fs`, the lit overflow colour fragment) passes `float3(0), 0.0f`
  as `environment` and `sunAngularRadius` (`:190`) where the resolve passes `float3(lighting.environment[0], lighting.environment[1],
  lighting.environment[2]), lighting.sunAngularRadius` (`shaders/visibility_resolve.metal:285`). `shadeSurface`'s parameters
  (`shaders/material_shading.h:712-719`): `environment` is read wherever `physicalGI` is set (ambient diffuse / specular `:1240-1241`,
  coat `:1206`, sheen `:1219`, specular MS `:1229`, thin-walled back `:1247`, transmission `:1279`), `sunAngularRadius` by the sun-disk
  terms of the shadow light (`:1077-1113`).
- Fix: `shaders/forward_surface.inc:190`: replace `float3(0), 0.0f` by the resolve's expression. Host side: nothing to add — the overflow
  fragment already binds the resolve's `GPUResolveLightingParams` (`constant GPUResolveLightingParams& lighting [[buffer(9)]]`,
  `forward_surface.inc:171`; layout `src/renderer/gpu_types.h:918-923` with `environment[3]` and `sunAngularRadius`), filled once per frame
  by `VisibilityRenderer::prepareLighting` (`src/platform/metal/visibility_renderer.cpp:402-404`) from `engine.cpp:1835`
  (`environment.skyRadiance`, `environment.sunAngularRadius` of `declaredEnvironment`, `src/app/engine.cpp:96-104`; default disk
  0.00465 rad, `src/renderer/gi_lighting_epoch.h:9`) and bound for the fallback pass by `SceneRenderer::setLightingInputs`
  (`visibility_renderer.cpp:628`, `src/platform/metal/scene_renderer.cpp:451`, `BindLightingParams`).
- Other call sites, checked and unchanged: `forward_surface_fs` (`forward_surface.inc:147`, the unlit overflow fragment, defaults on both
  paths), `diReceiverResolve` (`:217`, guide receivers) and `material_lighting_guides` (`shaders/visibility_resolve.metal:507`) both pass
  the defaults (guides do not read the environment terms): the two paths stay consistent there.
- Pipelines: descriptors unchanged (same function, same constants); the metallib and the archive binary change, the archive script does
  not (`git diff --exit-code -- shaders/pipelines.mtl4-json`). Graph, passes, barriers, structs: unchanged.
- New `tools/f16_overflow_environment_check.sh BINARY OUTDIR [SCENARIO]`: the logic of `tools/f15_subsurface_overflow_check.sh:9-36`
  (normal run, forced-overflow run with `--debug-meshlets 1 --debug-meshlets-corrupt count`, exit 1 of the overflow run by design, mean
  |overflow - normal| over the frame and over the covered pixels, limit 2e-3) with `--pipeline-sync` added and the report's
  `fallbackDraws == 0` checked in both runs, `$EXTRA_ARGS` appended to both runs (as `tools/hitch_check.sh` does); default scenario
  `roughness-extremes`.
- Consumers of the changed data: the six resolve outputs written by the overflow colour fragment in an overflow frame
  (`forward_surface.inc:193-205`), then the reflection composite, fog, post: every lit overflow pixel of a scene with `physicalGI`.

## F16 path matrix
- meshlet: the reference run of the fixture. indexed overflow: this ticket.
- forced Apple9: the fixture with `--force-family apple9 --pipeline-sync` (appended through the script's `EXTRA_ARGS`): same verdict,
  `fallbackDraws == 0`; the configuration (`--lighting-denoise custom`) has a preset-dependent pass (`denoise_passes.cpp:82`), so the
  evidence is the verdict, not 0 px against native (N2).
- `--rt on/off`: the fixture runs `--rt off` (the F15 script flags); a second run with `--rt on --shadows rt --lighting restir` appended
  (same verdict) exercises the RT sun visibility with the sun-disk terms.
- reconstruction: native. MetalFX temporal: N/A — the launcher refuses it with lighting (`src/core/launch_options.cpp:1360`); this
  fragment is lit only. MetalFX denoised: excluded from F16 (owner B3).
- fog / atmosphere / clouds: N/A for the gate (they read the resolve outputs downstream, identically on both paths).
- mirrored instances: N/A — no handedness-dependent statement changes.
- runtime activation / partial render: N/A — no pass, pipeline or geometry added.
- async-compute and graph-transients: the fixture with each flag: same verdict.
- scenes without the feature (scenes without overflow frames): identity below.

## Fixture
`MaterialValidation` scenario `roughness-extremes` (`src/testbench/material_validation.cpp:648`: copper spheres, roughness {0, 1}
(0 = the 0.04 clamp), metallic {0, 0.5, 1}, sun intensity 3, declared environment 0.3), `--bench 2`, the flags of
`tools/f15_subsurface_overflow_check.sh:12` (`--render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi
off --reflections off --ao off --lighting-denoise custom --reflection-samples 8 --lighting-seed 1 --post --upscaler native --resolution
640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --debug-lighting 1 --capture-linear-signal hdr
--capture-linear-frame 63`) plus `--pipeline-sync`. With `--lighting-denoise custom` the reflection passes exist and the resolve flags
carry bit 16 (`src/app/engine.cpp:1830-1834`): `physicalGI` is on, the declared environment and the sun disk are evaluated. Camera of
`MaterialValidation` ((0, 2, 5.5) -> (0, 2, 0), fovY 60 deg). Second, reported arm: `roughness-extremes-sun` (environment 0: only the
sun-disk term differs).

## Reference
The meshlet capture of the same frame (the visibility resolve, which already passes the declared values). Deterministic, no noise.

## Gates (frozen before measurement; the F15 overflow rule, which decision 12's OVF-1 / DEC-6 cite)
- [x] Fixture first: on the unfixed tree (and with the frozen base binary `build/f16-base/phosphor`) `roughness-extremes` FAILS: mean
      |overflow - normal| over the covered pixels > 2e-3. After the fix: mean |overflow - normal| <= 2e-3 over the frame and over the
      covered pixels (any channel of either capture above 0.01), the measure of `tools/f15_subsurface_overflow_check.sh:24-36` —
      negative control: the base binary run (the defect itself) must fail; it is re-run with the fixed binary in the same session.
- [ ] `roughness-extremes-sun`: reported (difference before and after), not gated (a sun disk of 0.00465 rad may not move the mean
      above 2e-3: no failing-first guarantee). — open at the final battery (attempt 6): no battery step reads the sun variant (reported item; 44c-FIXTURE runs `roughness-extremes` only)
- [ ] The four existing F15/F13 overflow scripts keep their verdict (PASS) and their mean differences do not grow. — open at the final battery (attempt 6): verdicts PASS (16.1-16.4, attempt 5 carried); no before / after mean-difference comparison recorded

## Feasibility
Before the fix the overflow pixels of the metallic spheres lose the ambient specular `environment x envSpecularWeight`
(`material_shading.h:1241`): about 0.3 x the copper F0 (0.95, 0.64, 0.54) per channel on metallic spheres, two orders of magnitude above
2e-3 on the covered mean. After the fix both paths evaluate the same expression on the same inputs; the remaining differences are the
derivative-free interpolation differences that the F15 scripts already bound (measured |mean| <= 4e-5, `tools/f13_overflow_emission_check.sh:31`).
If the unfixed run passes, the fixture is redesigned (a scenario with a larger environment), never the bound.

## Identity (images this ticket changes, accepted under owner J2 — directive N5)
Only overflow frames of lit scenes with `physicalGI` change. Images that may change, each recorded with its before / after mean
difference in the ticket log by the identity run and accepted under J2:
1. `tools/f15_subsurface_overflow_check.sh` (default `subsurface-volumetric-sun`): the overflow capture (sun disk; environment of the
   scenario if non-zero).
2. `tools/f15_transport_overflow_check.sh` (`specular-grid-env`, environment 0.5, SSR): the overflow capture (the environment terms not
   owned by the composite: coat, sheen, specular MS, transmission).
3. `tools/f13_overflow_emission_check.sh` (bench 6 `rough-emitter`, `--reflections ssr`): the overflow capture where a directional shadow
   light exists (sun disk).
4. The overflow arms of `tools/f15_vertex_color_check.py` (`"overflow"`, `:184`) and `tools/f15_reactive_check.py` (`OVERFLOW`, `:141`)
   when their configuration is lit with `physicalGI` (the reactive signal itself is not an environment term).
Unchanged by construction (0 px / 0 ULP): `visual_check` (no lighting flag: `forward_surface_fs`), `tools/f6_check.sh` (unlit),
`tools/f16_exact.sh` (5 scenes, 0 overflow frames: asserted from their reports), `f15_check` (no forced overflow in any key; 0 overflow
frames asserted), the F13/F14 corpus (no meshlet overflow forced), the Khronos corpus (`meshlets.overflow_frames == 0`), Sponza D2 (0
overflow frames), the guide comparisons `tools/f15_lobe_guide_overflow_check.sh` and `tools/f15_lobe_guide_coplanar_check.py`
(receivers unchanged). Resolve module: the overflow fragments are base-module code in every scene.

## Determinism
Bit-reproducible per path (fixed timestep, seed 1, `--pipeline-sync`).

## Cost
No measurable cost (two loads of a constant buffer already bound). D2 band with `tools/f16_band.py` defaults (5-replica paired rotation,
order reversed every replica, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate): the lit overflow
fragment is compiled into Sponza's pipeline set although Sponza draws no overflow frame. No struct or payload growth.

## Commands (one GPU process at a time; the scripts check `pgrep -x phosphor`; run under `python3 tools/gpu_lock.py`)
- `python3 tools/gpu_lock.py zsh tools/f16_overflow_environment_check.sh build/f16-base/phosphor build/f16-defects/d07-base` (must FAIL,
  1 min) and the same with `build/release/phosphor` before the fix commit (must FAIL) and after it (must PASS);
  `... roughness-extremes-sun` (reported); with `EXTRA_ARGS="--force-family apple9"`, `"--debug-async-compute"`,
  `"--debug-graph-transients"`, `"--rt on --shadows rt --lighting restir"` (4 min).
- `for S in f13_overflow_emission_check f15_subsurface_overflow_check f15_transport_overflow_check f15_lobe_guide_overflow_check; do
  python3 tools/gpu_lock.py zsh tools/$S.sh build/release/phosphor build/f16-defects/regress/$S; done` (about 4 min), and the same with
  the base binary for the before / after table.
- `ctest --test-dir build/release --output-on-failure`; `python3 tools/gpu_lock.py tools/visual_check.sh build/release
  build/reference-f16-base` (3 min); `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t44c` (2 min);
  `python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base` (5 min).
- `python3 -I tools/f16_band.py run --out build/f16-band/t44c --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (about 8 min, quiet window). Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.

## Timebox and fallback
Half a day. No fallback: the fix is one argument list; a failure after it is diagnosed (e.g. a second divergent argument) and fixed.

## Out of this ticket
The lit overflow paths of blended surfaces (13, 14) and decals (38c), which inherit the fix; D01 (44a); D02 / D03 (44b).

## Proposed additions (for the planner)
- None. (The round-1 proposal is stale: the spec's identity criterion and decision 12 "Regression" list the 44c lit indexed-overflow
  captures with an environment, directive N29.)

## Round 1 changes
- B2 / A9: D07 has its own ticket, fixture failing first (base binary and unfixed tree), fix at `shaders/forward_surface.inc:190`, host
  side verified (no change), changed images listed (N5); 38c, 13, 14 are blocked by it.
- B3 / A1: D2 band with the `tools/f16_band.py` defaults (5 replicas).
- N2: forced Apple9 judged by the verdict (custom denoiser preset).
- N17: Blocked by 01 only (no runner, no bench rig).

## Round 2 changes
- Review round 2 m12: the Blocks line lists exactly the tickets whose own Blocked-by line names 44c (copied from those tickets when
  the index was rebuilt in this round), not "13 and 14".
- Stale proposal removed (N29 lists the 44c images in the spec and decision 12; same class as review round 2 m14).
- Directive R4 / R6: Blocked by 01a (lock, exactness, band) and 01b (base binary, base references). R19: the fixture command
  (`--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom --reflection-samples 8
  --debug-lighting 1`) is accepted: environment 0.3 with reflections off needs `--lighting-denoise custom` (`src/core/launch_options.cpp:
  1391`), no RT feature without `--rt on` (`:1371-1372`); the `--rt on --shadows rt --lighting restir` arm satisfies `:1371-1372`.

## Round 3 changes
- Directive S1: 40 now depends on this ticket (DEC-7's overflow arm runs on the R-mode forced-overflow pair, valid after D07's fix);
  the Blocks line names 40 and equals the reverse of the Blocked-by lines (directive S13).
- No other round-3 item concerns this ticket (`forward_surface.inc:190` vs `visibility_resolve.metal:285`, bit 16 at
  `engine.cpp:1830-1834` verified by the review). Checklist re-run: (13) Blocked by 01a, 01b only, with reasons.
