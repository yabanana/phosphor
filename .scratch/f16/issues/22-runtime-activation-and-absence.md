# 22: Runtime activation and absence (blend gate, presence, deferred edits and draws, hitch, zero cost)
Roadmap: F16.1   Blocked by: 06 — `blendedInstanceCount()` (presence, A7), `blendMaterialCount()` (declaration) and the blend gate hook in `SceneStore` that directive R7 assigns to 06 (`setBlendGate(bool open)`, `heldBlendMaterialCount()`, `heldBlendInstanceCount()`, 06's round-2 names; one requirement added below); 08 — the `TRANSPARENCY` candidate kernels (11's kernels are prewarmed with them, 11 §Pipeline descriptors), `MeshRenderer::requestTransparentKernels(bool loading)` and `transparentKernelsReady()`; 09a — `TransparencyPasses` with `requestAll(bool loading)`, `passReady()` and `present()`, the pass, its composite and the graph-key member `transparency_->version()`; 09b — the transparent meshlet draws (skipped and counted while not final); 13a — the `c28` opaque overflow pipelines of the three overflow passes, `requestTransparentOverflow(bool loading)` / `transparentOverflowReady()` (part of the readiness set); 13b — the indexed transparent draw (skipped and counted the same way); 03 — the report keys and option values listed below; 04 — bench rigs, runner, `tools/f16_activation_check.sh`, the bench toggle event (`TestBench::takeToggleEvent()` and its `SwitchRecord`), `TransparencyValidation::toggleTarget()` and the `--material-toggle-every` acceptance list (R26; moved from 22 to 04 in round 2); 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact` and `exact-apple9`, the `f15_check` and F13/F14 corpus reports of main 06750122 under `build/f16-baseline/`, the base binary `build/f16-base/phosphor`, forced-Apple9 baselines)   Blocks: 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 1e03a4e1, 22b fbc71606, 22c a8ed1fd7; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 21/21 absence and activation keys met (controls always-present, sync-cold, gate-off, no-toggle fail); hitches 0 on 6.6 (n=30), 6.24.e (n=30), 6.38c.d1 (n=4), 6.22c.c2 (n=5) and 6.2 (n=15, quiet window), control 6.38c.d2 1 hitch (exit 1 as designed); 6.22c.c1 `held-frames 2 | applies 1`, 6.22c.d1 / d2 (deferred_draws 0) PASS, 6.22c.c3 / d3 met by hand; D2 band met (+0.008 ms) and cost row 2 met (0.134 ms, 0.166 MiB); PARTIAL: 24.22.a8 (the ticket's R24 tiny-quad rotation) VOID in windows 2 and 3 (macOS daemons). Planning status before writing: ready (round 3 corrected); about one agent-day, at its upper edge — argued exception (directive S14): the store mechanism is
06's hook; `requestAll`, `passReady()` and `present()` are 09a's; the script, the toggle event and the toggle acceptance are 04's;
this ticket wires the gate, composes the readiness, counts the held frames, writes the `activation-toggle` rig's flips, and runs the
activation and absence checks. **Split point if it overruns:** 22a = the gate wiring, readiness, deferred counting, the
`activation-toggle` rig and its sequence / hitch / matrix checks; 22b = the absence key on the visibility path, the `tiny-quad` budget
and the D2 band (22b blocked by 22a only; 45 and 46 then depend on 22b). It covers the
presence bit "blended material"; the bits "raster transport", "emitter" and "decal" are added by 24, 30 and 36 through the mechanism
delivered here (R20).

Orchestrator note (2026-11-25, after the merges of 09a 3cbc05bb and 13a a2cc7557; binding for this ticket's brief): 09a's `present()` is: effective AND blended instances > 0 AND `passReady()` AND `MeshRenderer::transparentListEnabled()` (the last operand is not in this ticket's text below); `deferred_frames_total` does not count a frame whose list does not run. 13a: this ticket ANDs `transparentOverflowReady()` of the three overflow owners into its gate, and must not call `requestTransparentOverflow` under the `overflow-opaque` control (the helper ignores twins under the control). A scene with run-time BLEND edits needs `--pipeline-sync` on `--debug-meshlets` runs until this ticket (08 and 13a).

Objective: (1) absence — a scene without blended instances has no Transparency pass, no composite, no transparency pipeline request
and no transparency allocation (its `memory.categories` equal those of the same run with `--transparency off`, where no module
exists), checked on the visibility path (directive S9: Sponza D2, `tools/f16_exact.sh`, an F13/F14 corpus subset, F15 material
scenarios): 0 px, D2 inside the band; (2) activation (directive R7) — a run-time edit that makes a material BLEND
reaches the GPU only on the frame on which `TransparencyPasses::transparencyReady()` is true; until then the material is uploaded with
the blend bit cleared (drawn opaque, the previous state), the edit is held and each held frame is counted in
`transparency.deferred_draws`; the pass enters the graph only when its pipelines are final (never an empty encoder); scenes that
declare a blended material at load prewarm and never defer; no frame exceeds the existing bench-switch hitch bound; (3) deactivation
removes the passes again.

Contracts touched:
- Blend gate (R7; the hook is 06's, the wiring is this ticket's). 06's hook as 06 states it: `void SceneStore::setBlendGate(bool
  open)` (default open); while closed, `setMaterial` (`src/renderer/scene_store.cpp:341-353`) stores and uploads a record that newly
  sets `MATERIAL_FLAG_BLEND` with the bit cleared and marks it held (`heldBlend_`); `setBlendGate(true)` re-applies every held
  material with the bit in the same sync (`markMat`); an edit that removes BLEND is never held and cancels a held request; every count
  of 06 counts the applied bit; queries `heldBlendMaterialCount()`, `heldBlendInstanceCount()`; whether a build-time BLEND material is
  held depends only on the gate's state at `build()` (06's planner decision 1, directive R29; below). Engine wiring (`src/app/engine.cpp`): immediately before the per-frame `store_->sync` (`:1514`, after `pipelines_->beginFrame()`
  at `:1415` made this frame's compiles visible): `store_->setBlendGate(transparency_ && transparency_->transparencyReady())`; before
  the load sync in `switchTestBench` (`:1265`): `setBlendGate(transparency_ != nullptr)`: with a `TransparencyPasses` the gate is open at `build()`,
  so a scene with blended materials at load is a declared scene whose materials are applied at `build()` and prewarmed below; without
  one (forward path, `--transparency off`) the gate is closed before the load sync and stays closed for the whole run, so the
  build-time BLEND materials are held too (06's planner decision 1, directive R29), bit 4 never reaches the GPU, 18a / 18b's ray and
  CSM rules never act and `--transparency off` reproduces F15 for the four corpus models (spec identity criterion; 18a / 18b re-run
  that image check).
- Readiness (R7; composed here from 09a's `passReady()`): `bool TransparencyPasses::transparencyReady() const` = 09a's `passReady()`
  (clear `transparency_clear_rows`, resolve and composite final) AND every other pipeline of 09a's request list final — the fragment pipelines of the scene's
  current feature union, applied or held (09b, and 14a / 14b / 15a once they land: they join the set through 09a's request list,
  no change here), meshlet and indexed (13b) — and `MeshRenderer::transparentKernelsReady()` (08's `TRANSPARENCY` candidate kernels,
  11's ordering kernels included) and 13a's three overflow modules report their `c28` variants final (13a's accessors:
  `VisibilityRenderer`, `ShadowPasses`, `DirectLightingPasses` `::transparentOverflowReady()`, true when the module does not exist),
  and, with RT shadows / CSM, 18a's `ShadowPasses::coverageSunReady()` and 18b's `coverageMapReady()` (round-2 OIT review B1's list;
  true until those tickets land).
- Requests (activation; the engine wiring is this ticket's): 09a's `requestAll(bool loading)` (the module's request list) together with
  08's `MeshRenderer::requestTransparentKernels(bool loading)`, 13a's `requestTransparentOverflow(bool loading)` on its three modules
  and, through the engine predicate of 18a / 18b, `ShadowPasses`' coverage variants. Called (a) at scene load in `switchTestBench`, after the load sync, when
  transparency is effective and `blendMaterialCount() > 0` (declaration, decision 11; build-time materials are applied, not held), with `loading = true` and `PipelineCache::waitReady` on each handle
  (`src/platform/metal/pipeline_cache.h:89-94`: no flexible fallback, the caller waits for the final object, outside measured frames;
  archive hits with the targeted updates of 08, 09a, 09b, 13a, 13b, 14a); the first frame's `beginFrame()` then makes them final and the
  gate opens before that frame's sync: 0 deferred frames; (b) on the first frame after a sync with `blendMaterialCount() + heldBlendMaterialCount() > 0` (09a / 08 / 13a's request rule:
  declared or held, never applied-only) and no request issued yet (run-time edit in a scene that declared none), with `loading = false` (utility-QoS workers, visible at a later
  `beginFrame()`; the linked ray pipelines of 15a compile at run time by policy, `src/platform/metal/pipeline_cache.cpp:523-529`).
  Nothing is requested in a scene that neither declares nor edits a blended material (absence: `pipelines.requests` equal to main's;
  09a requests only on presence or declaration, round-2 review m10).
- Deferred counting (R7, 03's field `transparency.deferred_draws`, "draws skipped because their pipeline was not final, plus frames of
  a run-time BLEND edit deferred until its pipelines are final"): +1 for every frame whose sync ends with
  `heldBlendMaterialCount() > 0` (also reported per frame as 03's `transparency.held_blend_materials_last`); + the number of transparent draws (meshlet or indexed) skipped in a present frame because their
  pipeline is not final (a feature-union change of an applied material: the pass stays present because its clear / resolve /
  composite are final, so the encoder is never empty). Absence counter (03's `transparency.deferred_frames_total`, R20): frames in
  which the scene has applied blended content but the pass is absent because one of its pipelines is not final; with the gate this
  stays 0 on every activation (the bit is applied only when the pipelines are final), so it is the observable of the sequence
  check's control.
- Presence (R7, R20): 09a's `present()` = transparency effective && `blendedInstanceCount() > 0` && `passReady()` (plus the bits of
  24, 30, 36 later, each with its own final-pipeline condition); this ticket relies on it, it does not redefine it. With the gate
  the second term implies the third at the frame the bit is applied; the third is kept explicitly (a pipeline generation change on
  hot reload must not put a pass with a non-final pipeline in the graph, the `isFinal` precedent of
  `src/platform/metal/visibility_renderer.cpp:220`; no compute pipeline is ever bound non-final, `feature_pipelines.h:50`). The module
  bumps its `graphVersion` when `present()` flips — the transmittance-map precedent (`src/platform/metal/shadow_passes.cpp:286-289`,
  `version()` `:676`) — and the graph key member `transparency_->version()` is 09a's (`src/app/engine.h:293-316`, built at
  `engine.cpp:1885-1905`; round-2 review m15: no second member is added here); a change takes the existing compile path
  (`:1906-1911`). The flip, the material delta and the graph compile happen in the same frame: sync (`:1514`) precedes the key
  (`:1885`).
- Declaration in `Engine::declareFrameGraph` (09a's line, after the atmosphere block `engine.cpp:2420` and before the MetalFX denoised
  block `:2424`): `if (transparency_ && transparency_->present())` adds "Transparency" and "Transparency composite" and replaces the
  colour (`VisibilityRenderer::replaceColor`, `src/platform/metal/visibility_renderer.h:103`). R8: there is no "Transparent order"
  pass — the sorted transparent list is an output of "Meshlet candidates" (08, 11); nothing else is declared. Absent, never empty: an
  empty encoder is dropped by Metal and the next timed unit loses its timestamp (CLAUDE.md, mesh path rules).
- Serving rule (decision 11, A7): a transparent draw (meshlet or indexed) is encoded only when `PipelineCache::isFinal(handle)`;
  otherwise it is skipped and counted (above). The pass never uses `cache.available()` objects and never calls `noteFallbackUse()`
  (the F15 rule of `src/platform/metal/feature_pipelines.h:49-57` is not copied); `pipelines.measured.fallbackDraws`
  (`src/pipeline/pipeline_registry.cpp:52-55`) stays 0.
- Allocation (round-3 review m11): the accumulation target is a graph transient (present frames only); every persistent transparency
  buffer — 08's candidate-list buffers ("only while the transparent list is enabled"), 10's counters and readback copies, 14a's dummy
  buffer and 1×1 textures, 13b's every-frame ICB (only with `indexedEveryFrame`), 20b's `lag` targets (debug only) — is allocated through
  `context.memory()` at declaration (load) or at the first request / activation, never at module construction, kept while the scene
  lives (a deactivation removes the passes, not the buffers: later toggles allocate nothing) and reported as a structure change with
  its frame index; steady frames keep `GPU allocations` 0 (rule O7). 10's text allocates its counters "with the module"
  (`10-blending-array-overflow.md:21-22`); this ticket's absence check requires them at first presence (named for 10, Proposed
  addition 1) and fails until then — the check, not a threshold, decides.
- Run-time edit paths that request BLEND: entity materials through mutable ECS access (`applyMaterial`; 06 maps the description's
  `alphaMode` and `MaterialComponent::blend` to the flag), library materials through `GpuScene::setMaterialDescription`
  (`src/renderer/gpu_scene.cpp:172-187`) picked up by the library re-derivation of SceneStore without a rebuild
  (`scene_store.cpp:1122-1135`; only a double-sided flip rebuilds, `:1114-1118`). Both reach `setMaterial` (`scene_store.cpp:341-353`),
  where 06's gate acts. `--material-overrides` acts at load only (`src/testbench/scene_viewer.cpp:59-79`).
- `--material-toggle-every` acceptance and toggle event (R15 / R26; 04's, cited): 04 extends `src/core/launch_options.cpp:1385` to the
  literal list `activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle` (03's option row) whose
  `TransparencyValidation::toggleTarget(scenario)` is declared, adds `virtual bool TestBench::takeToggleEvent()`, records each event as a
  `SwitchRecord` with `fromBench == toBench` (`src/diagnostics/frame_trace.h:52`, the pending-switch pattern `engine.cpp:779-786`,
  `:1296-1306`) and counts `frames / materialToggleEvery` in `trace_.reserve` (`engine.cpp:764`). This ticket declares the target of its
  own rig: `activation-toggle` edits the pane's **entity** material (mutable `MaterialComponent`, the pattern of
  `src/testbench/material_validation.cpp:1182-1199`), OPAQUE ↔ BLEND.
- Activation script (owned and written by ticket 04, R26; signature fixed here, R15, cited verbatim by 04, 24, 27b, 38c):
  `tools/f16_activation_check.sh BUILD FRAMES [app args…]` — runs `BUILD/phosphor --frames FRAMES --warmup 120 --no-vsync --no-ui
  --frame-trace BUILD/activation-trace.csv [app args…]` with `MTL_DEBUG_LAYER` / `MTL_SHADER_VALIDATION` unset, **without**
  `--switch-every` and **without** `--pipeline-sync` unless the caller passes it (decision 11's stated exception: with it the compiles
  run on the render thread by definition), prints the app's `SWITCH` and `PIPELINES` lines; exit 1 when the app fails, when the `SWITCH`
  line reports `hitches N` with N > 0, or when the run produced no switch record. Because `--frame-trace` is always passed, the app
  prints the `SWITCH` line even without records (`src/app/engine.cpp:1110-1111`: `SWITCH n=0 hitches 0`), so "no switch record" is
  detected as `n=0` (04's rule). The records come from 04's toggle events (above); this ticket adds one record on every frame where
  `transparency_->version()` changes without a toggle event in that frame (the frame the gate applies a held edit), so the window of
  `analyzeHitches` covers the apply frame too.
- Bench rig `activation-toggle` (TransparencyValidation, 04's class; this ticket writes its `update()`): flips the pane's entity
  material OPAQUE ↔ BLEND every N frames (`TestBenchParams::materialToggleEvery`, passed where the params are built,
  `src/app/engine.cpp:1242`, and by 04's factory branch, `src/testbench/testbench.cpp:62-68`), and reports each flip through 04's
  `takeToggleEvent()`; its `toggleTarget` is the entity material.
- No pipeline descriptor added by this ticket; archive: the fixtures' pipelines are those of 08, 09a, 09b, 13a, 13b and 14a.

F16 path matrix:
- meshlet: `activation-toggle`. indexed overflow: `activation-toggle` with `--debug-meshlets 1 --debug-meshlets-corrupt count` (A11),
  120 frames: no validation message; the edit waits for 13a's overflow pipelines (readiness) and 13b's indexed transparent draw is
  skipped and counted until final.
- forced Apple9: `activation-toggle` with `--force-family apple9`: same hitch rule; absence (structural and images) on the five
  `tools/f16_exact.sh` cases with `EXTRA="--force-family apple9 --pipeline-sync"` against 01b's `build/f16-baseline/exact-apple9`
  (N2; visibility path, S9).
- `--rt on/off`: the toggle with `--rt on --shadows rt --lighting restir --gi ddgi` (the TLAS option, the sun-kernel choice of 18a and
  the light list change in the same frame as the applied bit; the readiness includes 18a's `coverageSunReady()` and 15a's linked
  pipelines, so no blended caster is traced by the lite fallback) and with `--rt off --shadows csm` (18b's `coverageMapReady()`).
- reconstruction: native (gate); MetalFX temporal: `activation-toggle` with `--post --upscaler temporal` and no lighting flag (20a's
  reactive write appears and disappears with the pass); MetalFX denoised: excluded (B3, A6).
- fog / atmosphere / clouds: the toggle once with `--atmosphere on --fog on` (17's bindings follow presence).
- mirrored instances: N/A. partial render: N/A.
- async-compute and graph-transients: `activation-toggle` with `--debug-async-compute` and with `--debug-graph-transients`, 240 frames,
  exit code 0, self-checks green (the recompile exercises both).
- scenes without the feature: the absence checks below, on the visibility path (directive S9): Sponza D2, the five `tools/f16_exact.sh`
  cases, the F13/F14 corpus subset and the F15 material scenarios named under Fixtures; `visual_check` ×4 stays the forward-path
  regression of decision 12 (it runs no transparency code, so it proves no absence; round-3 review M8).

Fixtures (bench of 04, environment 0, featureless materials, no F10+ lighting flag unless the matrix says so):
- `activation-toggle`: 5×4 grid of OPAQUE spheres (radius 0.4, spacing 1.0, base 0.7, roughness 0.5) at z = −2; one pane 2×1.5 m
  centred (0, 1.5, 0) facing +z, single-sided, base (0.2, 0.5, 0.9), alpha 0.5, roughness 0.3, whose entity material is OPAQUE at load
  and toggles (only `alphaMode` flips, so a held BLEND request is drawn exactly as `state=opaque`); sun irradiance 3.0 towards
  normalize(0.4, 0.7, 0.6); camera (0, 1.5, 5) -> (0, 1.5, 0), fovY 60°; 1920×1080; hitch run `--frames 600 --warmup 120
  --material-toggle-every 20`, fixed timestep, seed 1 (24 toggles measured). The scene declares no BLEND material at load: the
  run-time case.
- `activation-toggle/declared=1`: the same plus one unused library material with alphaMode BLEND and the pane's feature union
  (declaration at load, no instance: presence false until the first toggle; prewarm makes every pipeline of the toggle final).
- `activation-toggle/state=opaque|blend|absent`: static references at the same camera (pane OPAQUE; pane BLEND drawn; pane removed).
- Sequence run: `activation-toggle` at 960×540, `--frames 360 --warmup 0 --material-toggle-every 120` (toggles at frames 120 → BLEND,
  240 → OPAQUE, 360 → BLEND, the last uncaptured), `--capture-sequence DIR` every frame (8-bit PNG; only the last frame waits for final
  pipelines, `engine.cpp:1665`, `:1915`), no `--pipeline-sync`; the state references captured at the same resolution through the same
  path. If a cold window exceeds 120 frames the run is repeated with a larger N (reported), never judged on a cut cycle.
- `tiny-quad` / `tiny-quad/bg=1` (decision 13 budget): the same spheres, one **unlit** (KHR_materials_unlit) BLEND quad 0.342×0.342 m
  at (0, 1.5, 0) facing the camera (64×64 px at 1920×1080, 5 m, 60°), colour (0.2, 0.5, 0.9), alpha 0.5 (round-3 review m17: this
  ticket is not blocked by 14a, so it measures decision 13's "pass present, negligible coverage" row with 09b's fragment; the row is
  measured again with the final fragment by 45 row 2 on `cost-quad64`); `/bg=1` without the quad (decision 13: the A arm is the rig without the
  transparent object; a `--transparency off` arm would draw it opaque); `--frames 256 --warmup 128 --gpu-timing-serial --no-vsync`.
- absence set (directive S9, round-3 review M8; all on the visibility path): (a) Sponza D2 = decision 13's command with `--frames 8
  --warmup 0` in place of its frame counts; (b) the five `tools/f16_exact.sh` cases (`sponza-d2`, `cornell-restir`,
  `cornell-clustered-ssr`, `manylights-restir`, `grid-sky`; 01a); (c) the F13/F14 corpus subset `mirror-ssr`, `probe-box-t0`,
  `fog-homogeneous-oracle`, `fog-slicing`, `atmo-night` (`tools/f13_f14_check.py:212`, `:231`, `:307`, `:327`, `:421`); (d) the F15
  material scenarios `base-grid-sun`, `specular-grid-sun`, `specular-grid-env@rt`, `transmission-thin-volume` (`tools/f15_check.py`
  `SCENARIOS`, commands from its `capture_command`, `:1427-1451`); (e) 04's `oit-backdrop` (the transparency bench without blended
  instances). (a), (b), (d), (e) are launched by the runner key `absence` on both binaries with `--report X --dump-graph Y` appended;
  (c) reads the `renderer.json` reports of `tools/f13_f14_check.py --run --only …` (new binary) against those of 01b's F13/F14 run.

Reference: main 06750122 for absence (images and states captured by 01b; pass lists and pipeline request counts of the absence set
produced by the base binary `build/f16-base/phosphor` inside the `absence` key with the same command, or read from 01b's F13/F14
reports; D2 band against the base binary); for the allocation check, the same build with `--transparency off`; for activation, the
frame trace's own steady-state statistics (`analyzeHitches`) and the three static state captures. Noise: timing only on a quiet machine
through the band tool (a disturbed window is void).

Gates (frozen):
- [x] Regression (decision 12): Sponza D2, `tools/visual_check.sh` (8 benches, with each graph debug flag), the F13/F14 corpus and
      `tools/f15_check.py` stay at 0 px and at their recorded states.
- [x] D2 band (decision 13, owner H1): 5-replica paired rotation, order reversed every replica, median of the per-replica GPU p95 deltas
      <= 0.10 ms against main 06750122; absolute GPU p95 <= 16.67 ms; 0 GPU allocations in measured frames; quiet gate.
- [ ] "Transparency pass present, negligible coverage (one 64×64 px blended quad)" (decision 13): <= 0.40 ms, <= 20 MiB on `tiny-quad`
      against `tiny-quad/bg=1` (GPU p50 delta through the band tool's rotation, R24; memory from `memory.categories`, ticket 03). — open at the final battery (attempt 6): the ticket's R24 rotation on `tiny-quad` (24.22.a8) is VOID in windows 2 and 3 (macOS daemons); the same decision-13 row measured on the `cost-quad64` rig against its `/bg=1` twin in the ticket-45 cost run (24.5 r3): +0.134 ms, +0.166 MiB against 0.4 ms / 20 MiB, met (`docs/perf-log.md:1731`)
- [x] Hitch (user story 25, the existing bench-switch bound): `SWITCH … hitches 0` on `activation-toggle` and on
      `activation-toggle/declared=1`: no render-thread compile and no frame of the 10 after a toggle or an apply frame above
      `max(1.5 × p99, p99 + 0.5 ms)` of the steady frames (`src/diagnostics/frame_trace.h:84-88`, `frame_trace.cpp:38-40`,
      `:110-146`) — negative control: the same run with `--pipeline-sync --no-pipeline-archive` (round-2 review m6: without the archive
      every request is a full compile on the render thread; with the archive the targeted entries would turn them into lookups):
      `renderThreadCompileMs > 0`, expected `hitches >= 1` (script exit 1).
Ticket acceptance:
- [x] Absence, structural (directive S9, round-3 review M8): on every scene of the absence set the `--dump-graph` output has no pass
      named "Transparency" or "Transparency composite" ((a), (b), (d), (e)), the report has `transparency.pass_present == false`, and
      `pipelines.requests` equals the base binary's on the same command ((a), (b), (d), (e)) or 01b's F13/F14 report ((c)) — negative
      control: `--debug-transparency-corrupt always-present` with `--render-path visibility` (03's refusal requires it; `base-grid-sun`'s
      command is a visibility-path command) on `base-grid-sun`: the three checks fail (two passes in the dump, `pass_present` true,
      the module's requests counted) while the HDR capture stays 0 ULP against the run without the switch (identity composite:
      `T = 1`, colour 0).
- [x] Absence, allocation (round-3 review m11): on (a) and on `base-grid-sun`, `memory.categories.<name>.bytes_max` and `.count_last`
      (03) equal, per category, those of the same command with `--transparency off` (no module) — negative control: `always-present`
      on `base-grid-sun` must differ in at least one category (10's counters at first presence, the accumulation transient's heap);
      this check also fails while any transparency buffer is allocated at module construction (Proposed addition 1).
- [x] `ctest -R pipelines`: the "pipelines script" test is green with an unchanged `shaders/pipelines.mtl4-json` for featureless scenes
      (descriptors byte-identical).
- [x] Activation (R7 sequence check): on the sequence run of `activation-toggle`, once with the archive and once with
      `--no-pipeline-archive` (a long cold window), every frame between the BLEND request (frame 120) and the first frame with
      `transparencyReady()` equals `state=opaque` (0 px), every later frame up to the OPAQUE edit equals `state=blend`, every frame after
      it `state=opaque`; 0 frames equal `state=absent` or neither state; `transparency.deferred_draws` equals the number of held frames
      reported by the frame trace and stops growing from the apply frame; `transparency.deferred_frames_total == 0`; exactly one
      `FrameGraphCompile` at the apply frame and one at the OPAQUE edit; `fallbackDraws == 0`. On `activation-toggle/declared=1`:
      `deferred_draws == 0` and the BLEND frames equal `state=blend` from the toggle frame on — negative control: the same cold run with
      the gate forced open (`--debug-transparency-corrupt blend-gate-off`, 03's value, index `TRANSPARENCY_CORRUPT_BLEND_GATE_OFF` 14:
      the engine passes `setBlendGate(true)` every frame): `transparency.deferred_frames_total >= 1` is expected (the bit is applied on
      the request frame, when no requested pipeline can be final, so the content exists while the pass must stay absent, R20), must fail
      the `== 0` check; its image violations (frames equal `state=absent`,
      or opaque frames while the bit is applied) are counted and reported.
- [ ] `GPU allocations` during measured frames: 0 on `declared=1`; on the run-time case only at the first activation, listed with their
      frame index. — open at the final battery (attempt 6): no step asserts it: the BENCH lines of 6.22c.d1 (`declared=1`, 8 frames, no warm-up) and 6.22c.c1 (run-time case) report `GPU allocations` 15 and 30, counted from frame 0, and no step lists first-activation allocations with their frame index
- [x] 04's `--material-toggle-every` acceptance on `activation-toggle`; `tools/f16_activation_check.sh` exits 1 on `activation-toggle` with
      `--material-toggle-every 0` (`SWITCH n=0`: no record) — control: the same run with `--material-toggle-every 20` exits 0.
- [x] The RT matrix row (`--rt on --shadows rt --lighting restir --gi ddgi`): `fallbackDraws == 0` and no frame with an applied blended
      instance before `coverageSunReady()` (reported with the frame trace).

Feasibility: the opaque path of the fixture does not change when the pane toggles except for the pane, so the steady p99 is stable and
the rule has margin: a graph compile is CPU work of the order of the existing key changes (resize, capture) that `hitch_check` tolerates;
the pipeline compile is off the render thread by construction of `PipelineCache`. The gate makes the sequence check feasible by
construction: a held request uploads exactly the OPAQUE record (only `alphaMode` differs in the fixture), and the bit is applied only
when every pipeline the frame would bind is final. The risk is the first use of a new encoder configuration (imageblock sample length,
tile size) costing driver time on the render thread: measured here, not assumed; the prewarm of declared scenes removes it there.
Identity: scenes without blended materials 0 px 8 bit and byte-identical pipeline descriptors; with `--transparency off` every existing
image 0 px including the four corpus models with blended materials (the gate stays closed: no bit 4 on the GPU). Module: N/A.
Determinism: the image sequence of `activation-toggle` with `--pipeline-sync` is bit-reproducible; without it, the apply frame depends on
compile time (declared, support id `runtime_blend_edit_held_until_pipelines_final_counted`, 03's round-2 name:
held frames are counted, every frame is one of the legal states).
Cost: absent 0 ms / 0 MiB; present with negligible coverage <= 0.40 ms and <= 20 MiB (estimate: clear + resolve 0.04–0.08 ms measured by
F16-S3; accumulation target RGBA16F at 1080p = 16 MiB). No struct growth; CPU: one predicate per frame and one gate call per sync. GPU
time of the ticket: about 45 min including two band rotations and the two sequence runs.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process; captures with `--pipeline-sync` except the hitch and
sequence runs; every command line checked against `src/core/launch_options.cpp`, R19: `--material-toggle-every` needs 04's
list (`:1385` as extended by 04), `--material-scenario` needs `--bench 2` (`:1386`), the environment-0 rig is accepted without a
reflection transport (`:1391`), `--upscaler temporal` only without F10+ flags (`:1360`), `--lighting restir --gi ddgi` need `--rt on`
(`:1371-1372`, `:1424-1425`), the forced overflow needs the mesh path (visibility forces it, `:1326`), `always-present` needs
`--render-path visibility` (03's refusal; every absence-set command has it), `--transparency off` is never refused (03)):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario
  activation-toggle --material-toggle-every 20 --render-path visibility --geometry-path mesh --resolution 1920x1080 --fixed-timestep
  --lighting-seed 1` (20 s); the same with `--material-scenario activation-toggle/declared=1`; the negative control with
  `--pipeline-sync --no-pipeline-archive` appended (expected exit 1); the flag sets of the matrix appended in turn
- `tools/hitch_check.sh build/release` (the existing bench-switch check stays at 0 hitches, 30 s)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `tools/archive_check.sh build/release build/reference-f16-base` (01b's Release references, 4 min)
- `python3 -I tools/f13_f14_check.py --run --only mirror-ssr --only probe-box-t0 --only fog-homogeneous-oracle --only fog-slicing
  --only atmo-night --out build/f16-check/t22/f13-f14` (the tool holds the lock; about 10 min GPU), whose `renderer.json` reports the
  `absence` key reads for subset (c)
- `python3 -I tools/f16_check.py --run --expect green --only absence --only tiny-quad --only activation-sequence --out
  build/f16-check/t22` (the absence set (a), (b), (d), (e) on both binaries with `--report` and `--dump-graph`, the `always-present`
  control on `base-grid-sun`, the two `--transparency off` allocation twins, the two sequence runs, the gate-off control and the state
  captures; about 15 min GPU); forced Apple9: `EXTRA="--force-family apple9 --pipeline-sync" python3 tools/gpu_lock.py zsh
  tools/f16_exact.sh build/release build/f16-exact/t22-apple9` and `cmp` against `build/f16-baseline/exact-apple9` (2 min); native:
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t22` and `cmp` against `build/f16-baseline/exact`
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t22 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (5 replicas, about 10 min, quiet machine, AC, display on); `tiny-quad` vs `/bg=1` through the same tool with the fixture command
  (10 min).
Timebox and fallback: half a day for the hitch at a run-time edit. Fallback: the prewarm covers declared scenes (the hitch gate applies
there unchanged); for a material edited in at run time the measured worst frame and the held window are reported as a declared limit
until the owner decides (user story 25 is not weakened here). The R7 behaviour itself has no fallback (an edit is never applied with a
non-final pipeline).
Out of this ticket: the store side of the gate (06's hook); `requestAll`, `passReady()`, `present()` (09a); the script, the toggle
event, `toggleTarget()` and the toggle acceptance list (04, R26); the presence bits of raster transport (24), emitters (30) and decals (36), each following
R20; archive growth and per-feature budgets (45); the corpus baselines with `--transparency on` (43).

Proposed additions (for the planner):
1. Ticket 10 allocates its counters and readback copies "with the module" (`10-blending-array-overflow.md:21-22`); the absence
   objective (no transparency allocation, checked here against `--transparency off`) needs them allocated at the first presence or
   declaration, like 08's list and 14a's dummies (round-3 review m11). Name for the 01–13 lane; until 10 changes, this ticket's
   allocation check fails by construction and is reported as such.
(The former item on 06's build-time hold is implemented by 06, directive R29.)

Round 1 changes: M5a/A7 (no "Transparent candidates" pass), M5b/A7 (presence = blended instances; declaration = blended materials), M5c
(activation window), M7/N15 (report and option keys owned by 03), closure M4/M5 (generic activation script), A1/B3 (5-replica band),
decision 13 / F-M12 (`tiny-quad` A arm = `/bg=1`), M2/A6, N2, A11, N17.

## Round 2 changes

- B1 / R7: the N20 deferral is implemented here with 06's hook (`setBlendGate`, `heldBlendMaterialCount()`,
  `heldBlendInstanceCount()`): the gate is set before every sync from `transparencyReady()` (09a's clear / resolve / composite, the
  fragment pipelines, 08's / 11's kernels, 13a's overflow pipelines, 18a / 18b's coverage kernels); a held edit is uploaded with the
  bit cleared and counted in `transparency.deferred_draws`; presence needs the pass's pipelines final (R20); declared scenes prewarm
  with `loading` and never defer. The image-sequence check now expects `state=opaque` until the ready frame and `state=blend` after it,
  0 `absent` / mixed frames; its control (gate forced open, 03's `blend-gate-off`) is judged on 03's R20 counter
  `transparency.deferred_frames_total`, which the gated run keeps at 0. The former owner question is deleted: R7 decided it.
- M4 / R8: "Transparent order" removed from the objective, the declaration and the absence check; the order is produced inside
  "Meshlet candidates".
- R5: the edge 22 ← 11 is removed (11's kernels are prewarmed with 08's and covered by `transparentKernelsReady()`); 22 → 13b corrected
  to 13a (the `c28` opaque overflow pipelines) and 13b (the indexed transparent draw) (round-2 review M5).
- m6: the hitch control adds `--no-pipeline-archive`, so `hitches >= 1` is guaranteed.
- m7: the run-time activation behaviour gets the support id `runtime_blend_edit_held_until_pipelines_final_counted`
  (03's round-2 name).
- m11: stale "13" references renamed (13a, 13b).
- m15: no second graph-key member: 09a's `transparency_->version()` is used.
- R15: the script signature is cited verbatim from 04; the `--material-toggle-every` acceptance list and the toggle event are 04's
  (follow-up of round 2); this ticket declares only its own rig's target (entity material).
- R26: the script, the toggle event and the toggle acceptance are 04's; "Blocks: 38c" removed; 24 / 27b / 38c depend on 04 only.
- Follow-up: `requestAll(bool loading)`, `passReady()` and `present()` are 09a's (cited); 22 composes `transparencyReady()` from
  `passReady()` and wires the calls; 08's `requestTransparentKernels` and 13a's `requestTransparentOverflow` / `transparentOverflowReady`
  cited by their tickets' names; 04's `n=0` rule cited.
- R20: presence and every later presence bit follow the final-pipeline rule.
- R24: the `tiny-quad` budget uses the band tool's rotation with the `/bg=1` twin as A arm.
- R19: command lines checked against the launcher.

## Round 3 changes

- OIT review M8 / directive S9: the absence checks run on the visibility path — Sponza D2, the five `tools/f16_exact.sh` cases, the
  F13/F14 subset `mirror-ssr`, `probe-box-t0`, `fog-homogeneous-oracle`, `fog-slicing`, `atmo-night`, the F15 scenarios
  `base-grid-sun`, `specular-grid-sun`, `specular-grid-env@rt`, `transmission-thin-volume` and `oit-backdrop` — with pass lists from
  `--dump-graph` and request counts against the base binary; the `always-present` control runs with `--render-path visibility` on
  `base-grid-sun` (03's refusal rejected it on bench 1); `visual_check` stays the forward regression only; forced-Apple9 absence uses
  01b's `exact-apple9` baseline.
- OIT review m11: "no transparency allocation" is kept and made checkable (memory categories equal to the `--transparency off` run,
  control `always-present`); every persistent transparency buffer is allocated at declaration / first request (14a's dummies changed in
  round 3); 10's counters are named for the 01–13 lane (Proposed addition 1).
- OIT review m13: `archive_check` uses `build/reference-f16-base`.
- OIT review m14: `visual_check` runs four times.
- OIT review m17: `tiny-quad` is unlit (09b's fragment; this ticket is not blocked by 14a); 45 row 2 re-measures the row with the final
  fragment on `cost-quad64`.
- OIT review m18: the hook summary no longer says "materials present at `build()` are not held"; whether a build-time BLEND material is
  held depends only on the gate state at `build()` (open with a module, closed without).
- Directive S14: the Status line argues the one-day exception and names the split point (22a activation / 22b absence and budget).

## Round 4 changes (planner, targeted review)

- Round 4 m1: set (e) `oit-backdrop` runs on the candidate binary only (the base binary at 06750122 has neither the scenario nor `--transparency`): pass absent in `--dump-graph`, 0 px against the same rig with `--transparency off`.
- Round 4 m2: ticket 10 allocates its counters at the first `requestAll` (10:21-25); the former Proposed addition about 10 is withdrawn.
