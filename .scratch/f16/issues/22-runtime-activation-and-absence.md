# 22: Runtime activation and absence (blend gate, presence, deferred edits and draws, hitch, zero cost)
Roadmap: F16.1   Blocked by: 06 — `blendedInstanceCount()` (presence, A7), `blendMaterialCount()` (declaration) and the blend gate hook in `SceneStore` that directive R7 assigns to 06 (`setBlendGate(bool open)`, `heldBlendMaterialCount()`, `heldBlendInstanceCount()`, 06's round-2 names; one requirement added below); 08 — the `TRANSPARENCY` candidate kernels (11's kernels are prewarmed with them, 11 §Pipeline descriptors), their request entry and `MeshRenderer::transparentKernelsReady()`; 09a — `TransparencyPasses`, the pass, its composite and the clear / resolve / composite pipelines whose finality gates presence, the graph-key member `transparency_->version()`; 09b — the transparent meshlet draws (skipped and counted while not final); 13a — the `c28` opaque overflow pipelines of the three overflow passes (part of the readiness set); 13b — the indexed transparent draw (skipped and counted the same way); 03 — the report keys and option values listed below; 04 — bench rigs, runner and `tools/f16_activation_check.sh` (R26, 04's script with the signature fixed here); 01 — GPU lock, baselines (`build/reference-f16-base`, main 06750122 reports), band tool   Blocks: 45, 46 (24, 27b and 38c run 04's script on their own toggle rigs; the toggle event and the `--material-toggle-every` rule they need are written here, see Proposed addition 3 on R26)
Status: ready (round 2 corrected); about one agent-day (the store mechanism is 06's hook and the script is 04's; this ticket wires the
gate, the readiness, the counters, presence, the toggle event and the `--material-toggle-every` rule, and runs the activation and
absence checks). It covers the
presence bit "blended material"; the bits "raster transport", "emitter" and "decal" are added by 24, 30 and 36 through the mechanism
delivered here (R20).

Objective: (1) absence — a scene without blended instances has no Transparency pass, no composite, no transparency pipeline request
and no transparency allocation: 0 px, D2 inside the band; (2) activation (directive R7) — a run-time edit that makes a material BLEND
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
  of 06 counts the applied bit; queries `heldBlendMaterialCount()`, `heldBlendInstanceCount()`; materials present at `build()` are not
  held. Engine wiring (`src/app/engine.cpp`): immediately before the per-frame `store_->sync` (`:1514`, after `pipelines_->beginFrame()`
  at `:1415` made this frame's compiles visible): `store_->setBlendGate(transparency_ && transparency_->transparencyReady())`; before
  the load sync in `switchTestBench` (`:1265`): `setBlendGate(transparency_ != nullptr)` (a scene with blended materials at load is a
  declared scene: its materials are applied at `build()` and prewarmed below). Requirement added to 06's hook (Proposed addition 1):
  with the gate closed **at `build()`** the build-time BLEND materials are held too — without a `TransparencyPasses` (forward path,
  `--transparency off`) the gate is closed before the load sync and stays closed for the whole run, so bit 4 never reaches the GPU,
  18a / 18b's ray and CSM rules never act and `--transparency off` reproduces F15 for the four corpus models (spec identity
  criterion); with 06's text as written ("materials present at `build()` are never held") bit 4 would be uploaded there and change the
  RT and CSM shadows of those models.
- Readiness (R7): `bool TransparencyPasses::transparencyReady() const` = every pipeline of the module's current request set is
  `PipelineCache::isFinal` — 09a's clear (`transparency_clear_rows`), resolve and composite; the fragment pipelines of the scene's
  current feature union, applied or held (09b, and 14a / 14b / 15a once they land: they join the set through 09a's request list,
  no change here), meshlet and indexed (13b) — and `MeshRenderer::transparentKernelsReady()` (08's `TRANSPARENCY` candidate kernels,
  11's ordering kernels included) and 13a's three overflow modules report their `c28` variants final (accessors requested from 13a:
  `VisibilityRenderer`, `ShadowPasses`, `DirectLightingPasses` `::transparentOverflowReady()`, true when the module does not exist),
  and, with RT shadows / CSM, 18a's `ShadowPasses::coverageSunReady()` and 18b's `coverageMapReady()` (round-2 OIT review B1's list;
  true until those tickets land).
- Requests (activation): `void TransparencyPasses::requestAll(bool loading)` requests the module's pipelines and asks 08
  (`MeshRenderer`), 13a's three modules and, through the engine predicate of 18a / 18b, `ShadowPasses` to request their `c28` /
  coverage variants (accessor names requested from 08 and 13a: `requestTransparentKernels(bool loading)`,
  `requestTransparentOverflow(bool loading)`). Called (a) at scene load in `switchTestBench`, after the load sync, when
  `blendMaterialCount() > 0` (declaration, decision 11; build-time materials are applied, not held), with `loading = true` and `PipelineCache::waitReady` on each handle
  (`src/platform/metal/pipeline_cache.h:89-94`: no flexible fallback, the caller waits for the final object, outside measured frames;
  archive hits with the targeted updates of 08, 09a, 09b, 13a, 13b, 14a); the first frame's `beginFrame()` then makes them final and the
  gate opens before that frame's sync: 0 deferred frames; (b) on the first frame after a sync with `heldBlendMaterialCount() > 0` and
  no request issued yet (run-time edit in a scene that declared none), with `loading = false` (utility-QoS workers, visible at a later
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
- Presence (R7, R20): `TransparencyPasses::present()` = transparency effective && `blendedInstanceCount() > 0` && 09a's clear,
  resolve and composite pipelines final (plus the bits of 24, 30, 36 later, each with its own final-pipeline condition). With the gate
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
- Allocation: the accumulation target is a graph transient; the persistent buffers (candidate list of 08, counters of 10) are allocated
  at declaration (load) or at the first activation through `context.memory()`, kept while the scene lives (a deactivation removes the
  passes, not the buffers: later toggles allocate nothing) and reported as a structure change with their frame index; steady frames keep
  `GPU allocations` 0 (rule O7).
- Run-time edit paths that request BLEND: entity materials through mutable ECS access (`applyMaterial`; 06 maps the description's
  `alphaMode` and `MaterialComponent::blend` to the flag), library materials through `GpuScene::setMaterialDescription`
  (`src/renderer/gpu_scene.cpp:172-187`) picked up by the library re-derivation of SceneStore without a rebuild
  (`scene_store.cpp:1122-1135`; only a double-sided flip rebuilds, `:1114-1118`). Both reach `setMaterial` (`scene_store.cpp:341-353`),
  where 06's gate acts. `--material-overrides` acts at load only (`src/testbench/scene_viewer.cpp:59-79`).
- `--material-toggle-every` acceptance (R15; owned here: the list, the rule at `src/core/launch_options.cpp:1385` and the bench field,
  as 03's option row states "22 (rule and toggle event)"): the option is accepted with a MaterialValidation specular grid (today's rule, `src/core/launch_options.cpp:1385`) or with a
  TransparencyValidation scenario whose `TransparencyValidation::toggleTarget(name)` (a field this ticket adds to 04's bench spec) is
  not `None`. The F16 rigs that
  declare a target are exactly: `activation-toggle` (this ticket: the pane's **entity** material, OPAQUE ↔ BLEND), `route-toggle` (24:
  an entity material, OPAQUE ↔ BLEND transmissive), `ras-volume-toggle` (27b: an entity material, slab 0, OPAQUE ↔ BLEND transmissive),
  `decal-toggle` (38c: decal entities created / destroyed). Material toggles always edit **entity** materials through mutable ECS
  access (`getComponent<MaterialComponent>`, the pattern of `src/testbench/material_validation.cpp:1182-1199`), never library
  materials (a library edit reaches every instance that references it). doctest (this ticket, `tests/test_launch_options.cpp`): the
  set of bench names with a toggle target equals this literal list (names a later ticket has not added yet are skipped until their
  rig exists) and each declares the target kind named here; any other `--material-scenario` with the option is refused naming both
  options.
- Activation script (owned and written by ticket 04, R26; signature fixed here, R15, cited verbatim by 04, 24, 27b, 38c):
  `tools/f16_activation_check.sh BUILD FRAMES [app args…]` — runs `BUILD/phosphor --frames FRAMES --warmup 120 --no-vsync --no-ui
  --frame-trace BUILD/activation-trace.csv [app args…]` with `MTL_DEBUG_LAYER` / `MTL_SHADER_VALIDATION` unset, **without**
  `--switch-every` and **without** `--pipeline-sync` unless the caller passes it (decision 11's stated exception: with it the compiles
  run on the render thread by definition), prints the app's `SWITCH` and `PIPELINES` lines; exit 1 when the app fails, when the `SWITCH`
  line reports `hitches N` with N > 0, or when the run produced no switch record. Because `--frame-trace` is always passed, the app
  prints the `SWITCH` line even without records (`src/app/engine.cpp:1110-1111`: `SWITCH n=0 hitches 0`), so "no switch record" must
  be detected as `n=0`, not as a missing line (04's text tests a missing line: Proposed addition 2). The records come from this
  ticket's toggle events (`TestBench::takeToggleEvent()` polled after the bench update, recorded as a `SwitchRecord` with `fromBench ==
  toBench`, `src/diagnostics/frame_trace.h:52`, the pending-switch pattern `engine.cpp:779-786`, `:1295-1306`; `trace_.reserve`,
  `engine.cpp:764`, also counts `frames / materialToggleEvery`); this ticket adds one record on every frame where
  `transparency_->version()` changes without a toggle event in that frame (the frame the gate applies a held edit), so the window of
  `analyzeHitches` covers the apply frame too.
- Bench rig `activation-toggle` (TransparencyValidation, 04's class; this ticket writes its `update()`): flips the pane's entity
  material OPAQUE ↔ BLEND every N frames (`TestBenchParams::materialToggleEvery`, passed where the params are built,
  `src/app/engine.cpp:1242`, and by 04's factory branch, `src/testbench/testbench.cpp:62-68`), and reports each flip through
  `takeToggleEvent()`.
- No pipeline descriptor added by this ticket; archive: the fixtures' pipelines are those of 08, 09a, 09b, 13a, 13b and 14a.

F16 path matrix:
- meshlet: `activation-toggle`. indexed overflow: `activation-toggle` with `--debug-meshlets 1 --debug-meshlets-corrupt count` (A11),
  120 frames: no validation message; the edit waits for 13a's overflow pipelines (readiness) and 13b's indexed transparent draw is
  skipped and counted until final.
- forced Apple9: `activation-toggle` with `--force-family apple9`: same hitch rule; absence on the 8 benches compared with the forced
  baseline of 01b (N2).
- `--rt on/off`: the toggle with `--rt on --shadows rt --lighting restir --gi ddgi` (the TLAS option, the sun-kernel choice of 18a and
  the light list change in the same frame as the applied bit; the readiness includes 18a's `coverageSunReady()` and 15a's linked
  pipelines, so no blended caster is traced by the lite fallback) and with `--rt off --shadows csm` (18b's `coverageMapReady()`).
- reconstruction: native (gate); MetalFX temporal: `activation-toggle` with `--post --upscaler temporal` and no lighting flag (20a's
  reactive write appears and disappears with the pass); MetalFX denoised: excluded (B3, A6).
- fog / atmosphere / clouds: the toggle once with `--atmosphere on --fog on` (17's bindings follow presence).
- mirrored instances: N/A. partial render: N/A.
- async-compute and graph-transients: `activation-toggle` with `--debug-async-compute` and with `--debug-graph-transients`, 240 frames,
  exit code 0, self-checks green (the recompile exercises both).
- scenes without the feature: the absence checks below, on the 8 benches of `visual_check` and on Sponza D2.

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
- `tiny-quad` / `tiny-quad/bg=1` (decision 13 budget): the same spheres, one lit BLEND quad 0.342×0.342 m at (0, 1.5, 0) facing the
  camera (64×64 px at 1920×1080, 5 m, 60°), alpha 0.5; `/bg=1` without the quad (decision 13: the A arm is the rig without the
  transparent object; a `--transparency off` arm would draw it opaque); `--frames 256 --warmup 128 --gpu-timing-serial --no-vsync`.
- absence: the 8 `visual_check` benches and the Sponza D2 command of decision 13, unmodified.

Reference: main 06750122 for absence (images, pipeline request counts, pass lists, D2 band; captured by ticket 01); for activation, the
frame trace's own steady-state statistics (`analyzeHitches`) and the three static state captures. Noise: timing only on a quiet machine
through the band tool (a disturbed window is void).

Gates (frozen):
- [ ] Regression (decision 12): Sponza D2, `tools/visual_check.sh` (8 benches, with each graph debug flag), the F13/F14 corpus and
      `tools/f15_check.py` stay at 0 px and at their recorded states.
- [ ] D2 band (decision 13, owner H1): 5-replica paired rotation, order reversed every replica, median of the per-replica GPU p95 deltas
      <= 0.10 ms against main 06750122; absolute GPU p95 <= 16.67 ms; 0 GPU allocations in measured frames; quiet gate.
- [ ] "Transparency pass present, negligible coverage (one 64×64 px blended quad)" (decision 13): <= 0.40 ms, <= 20 MiB on `tiny-quad`
      against `tiny-quad/bg=1` (GPU p50 delta through the band tool's rotation, R24; memory from `memory.categories`, ticket 03).
- [ ] Hitch (user story 25, the existing bench-switch bound): `SWITCH … hitches 0` on `activation-toggle` and on
      `activation-toggle/declared=1`: no render-thread compile and no frame of the 10 after a toggle or an apply frame above
      `max(1.5 × p99, p99 + 0.5 ms)` of the steady frames (`src/diagnostics/frame_trace.h:84-88`, `frame_trace.cpp:38-40`,
      `:110-146`) — negative control: the same run with `--pipeline-sync --no-pipeline-archive` (round-2 review m6: without the archive
      every request is a full compile on the render thread; with the archive the targeted entries would turn them into lookups):
      `renderThreadCompileMs > 0`, expected `hitches >= 1` (script exit 1).
Ticket acceptance:
- [ ] Absence, structural: on every `visual_check` bench and on D2 the report's graph has no pass named "Transparency" or "Transparency
      composite", `transparency.pass_present == false`, and `pipelines.requests` equals main's — negative control:
      `--debug-transparency-corrupt always-present` on bench 1: the three checks fail while the image stays 0 px (identity composite).
- [ ] `ctest -R pipelines`: the "pipelines script" test is green with an unchanged `shaders/pipelines.mtl4-json` for featureless scenes
      (descriptors byte-identical).
- [ ] Activation (R7 sequence check): on the sequence run of `activation-toggle`, once with the archive and once with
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
      frame index.
- [ ] The `--material-toggle-every` doctest above; `tools/f16_activation_check.sh` exits 1 on `activation-toggle` with
      `--material-toggle-every 0` (`SWITCH n=0`: no record) — control: the same run with `--material-toggle-every 20` exits 0.
- [ ] The RT matrix row (`--rt on --shadows rt --lighting restir --gi ddgi`): `fallbackDraws == 0` and no frame with an applied blended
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
sequence runs; every command line checked against `src/core/launch_options.cpp`, R19: `--material-toggle-every` needs this ticket's
list (`:1385` as extended by 03), `--material-scenario` needs `--bench 2` (`:1386`), the environment-0 rig is accepted without a
reflection transport (`:1391`), `--upscaler temporal` only without F10+ flags (`:1360`), `--lighting restir --gi ddgi` need `--rt on`
(`:1371-1372`, `:1424-1425`), the forced overflow needs the mesh path (visibility forces it, `:1326`)):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario
  activation-toggle --material-toggle-every 20 --render-path visibility --geometry-path mesh --resolution 1920x1080 --fixed-timestep
  --lighting-seed 1` (20 s); the same with `--material-scenario activation-toggle/declared=1`; the negative control with
  `--pipeline-sync --no-pipeline-archive` appended (expected exit 1); the flag sets of the matrix appended in turn
- `tools/hitch_check.sh build/release` (the existing bench-switch check stays at 0 hitches, 30 s)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base`, then with `EXTRA_ARGS=--debug-async-compute`
  and `EXTRA_ARGS=--debug-graph-transients` (9 min); `tools/archive_check.sh build/release build/reference-release` (4 min)
- `python3 -I tools/f16_check.py --run --expect green --only absence --only tiny-quad --only activation-sequence --out
  build/f16-check/t22` (reports of the 8 benches and D2 against main's, the two sequence runs, the gate-off control and the state
  captures; about 8 min GPU)
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t22 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (5 replicas, about 10 min, quiet machine, AC, display on); `tiny-quad` vs `/bg=1` through the same tool with the fixture command
  (10 min).
Timebox and fallback: half a day for the hitch at a run-time edit. Fallback: the prewarm covers declared scenes (the hitch gate applies
there unchanged); for a material edited in at run time the measured worst frame and the held window are reported as a declared limit
until the owner decides (user story 25 is not weakened here). The R7 behaviour itself has no fallback (an edit is never applied with a
non-final pipeline).
Out of this ticket: the store side of the gate (06's hook); the script and its unit test (04, R26); the presence bits of raster transport (24), emitters (30) and decals (36), each following
R20; archive growth and per-feature budgets (45); the corpus baselines with `--transparency on` (43).

Proposed additions (for the planner):
1. Ticket 06: with the gate closed **at `build()`** (the engine closes it before the load sync when no `TransparencyPasses` exists:
   forward path, `--transparency off`), build-time BLEND materials must be held as run-time edits are; 06's text says "materials
   present at `build()` are never held", which would upload bit 4 there and let 18a / 18b change the RT and CSM shadows of the four
   corpus models under `--transparency off` (spec identity criterion). 06's opaque-drawing warning then reads
   `blendedInstanceCount() + heldBlendInstanceCount()`.
2. Ticket 04: the activation script must treat `SWITCH n=0` as "no switch record" (exit 1): with `--frame-trace` the app always
   prints the line (`src/app/engine.cpp:1110-1111`), so 04's "no SWITCH line" test cannot fail on a run without toggles.
3. Ticket 08: `MeshRenderer::requestTransparentKernels(bool loading)` next to `transparentKernelsReady()`; ticket 13a:
   `requestTransparentOverflow(bool loading)` / `transparentOverflowReady()` on its three modules; both request when
   `blendMaterialCount() + heldBlendMaterialCount() > 0` (declared or held) and keep using their `c28` variants only on applied
   instances (08's enable condition), or the gate could never open (13a's round-1 text requests "while the transparent list is
   enabled", i.e. on applied instances only).
4. R26 vs R15: the toggle event and the `--material-toggle-every` rule are this ticket's code (03's option row, 04's script text), so
   the activation runs of 24, 27b and 38c still need this ticket's toggle part; either that part lands early (it touches no
   transparency code: `TestBench::takeToggleEvent()`, the `SwitchRecord`, the reserve term, the launcher rule and `toggleTarget`), or
   the planner moves it to 04 with the script.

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
- R15: the `--material-toggle-every` acceptance list (four rigs, entity materials / decal entities) and the script signature are fixed
  here and cited verbatim by 04, 24, 27b, 38c (glass-lane review M7).
- R26: the script is 04's (signature fixed here; "Blocks: 38c" removed); the toggle event and the launcher rule stay here, as 03 and 04
  state them; the residual dependency of 24 / 27b / 38c's activation runs on that part is Proposed addition 4.
- 04's script cannot detect a run without toggle records as written (the `SWITCH` line is always printed with `--frame-trace`,
  `engine.cpp:1110-1111`): Proposed addition 2.
- R20: presence and every later presence bit follow the final-pipeline rule.
- R24: the `tiny-quad` budget uses the band tool's rotation with the `/bg=1` twin as A arm.
- R19: command lines checked against the launcher.
