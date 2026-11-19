# 22: Runtime activation and absence (presence, graph key, deferred draws, hitch, zero cost)
Roadmap: F16.1   Blocked by: 09a — the Transparency pass, its composite and `TransparencyPasses`, whose presence this ticket governs; 09b — the transparent draws (skipped while not final); 08 — the `TRANSPARENCY` candidate kernels inside "Meshlet candidates" and their serving rule; 13b — the `c28` opaque overflow pipelines and the indexed transparent draw (deferred the same way); 11 — the "Transparent order" pass whose presence follows the same bit; 06 — the blended counts (instances for presence, A7; materials for declaration); 03 — report keys (`transparency.pass_present`, `transparency.deferred_draws`, `memory.categories`), `--debug-transparency-corrupt always-present` and `--material-toggle-every` accepted on the Transparency bench; 04 — bench rigs and runner; 01 — GPU lock, baselines (`build/reference-f16-base`, main 06750122 reports), band tool   Blocks: 38c (uses `tools/f16_activation_check.sh`), 45, 46 (and gives 24, 30, 36 the presence pattern for raster transport, emitters and decals)
Status: ready (round 1 corrected); about one agent-day. It covers the presence bit "blended material"; the bits "raster transport",
"emitter" and "decal" are added by 24, 30 and 36 through the mechanism delivered here.

Objective: (1) absence — a scene without blended instances has no Transparency pass, no composite, no "Transparent order" pass, no
transparency pipeline request and no transparency allocation: 0 px, D2 inside the band; (2) activation — the first blended instance
that appears at run time causes exactly one graph compile and background pipeline requests; blended instances are never drawn by a
non-final pipeline (their draws are skipped and counted, decision 11, A7) and no frame exceeds the existing bench-switch hitch bound;
(3) deactivation removes the passes again.

Contracts touched:
- Presence fact (A7, spec "Presence counts referenced blended materials (instances)"): 06's per-instance count of slots whose material
  has `MATERIAL_FLAG_BLEND`, maintained by SceneStore beside `emissiveCount_` / `ttCount_` (`src/renderer/scene_store.cpp:341-353`,
  queries `src/renderer/scene_store.h:162-178`). `TransparencyPasses::prepareFrame` derives `present = transparency effective &&
  blendedInstances > 0` (plus the bits of 24, 30, 36 later) and bumps its `graphVersion` when it flips — the transmittance-map
  precedent (`src/platform/metal/shadow_passes.cpp:286-289`, `version()` `:676`).
- Declaration fact (decision 11: "allocated when the scene declares the feature"): 06's count of live materials with
  `MATERIAL_FLAG_BLEND` (library and entity materials, the semantics of `emissiveCount_`). When it is non-zero at scene load,
  `TransparencyPasses` prewarms: it requests the scene's transparent pipelines (09b / 14a / 14b / 15a), asks 08 for the `TRANSPARENCY`
  candidate kernels and 13 for the `c28` overflow pipelines, before `PipelineCache::waitAllReady()` (`src/app/engine.cpp:458`), and
  allocates its persistent buffers; a declared scene's first present frame then finds final pipelines (archive hits).
- Graph key: new member `u64 transparencyResources` in `Engine::GraphKey` (`src/app/engine.h:293-316`), filled where the key is built
  (`src/app/engine.cpp:1885-1905`) from `transparency_->version()`; a change takes the existing path (`:1906-1911`: `FrameGraphCompile`,
  `buildFrameGraph`).
- Declaration in `Engine::declareFrameGraph`, after the atmosphere block (`engine.cpp:2420`) and before the MetalFX denoised block
  (`:2424`): `if (transparency_ && transparency_->present())` adds "Transparent order" (11), "Transparency" and "Transparency
  composite" and replaces the colour (`VisibilityRenderer::replaceColor`, `src/platform/metal/visibility_renderer.h:103`). The
  transparent list is built inside "Meshlet candidates" (08, A7): no other pass. Absent, never empty: an empty encoder is dropped by
  Metal and the next timed unit loses its timestamp (CLAUDE.md, mesh path rules).
- Serving rule (decision 11, A7): a transparent draw (meshlet or indexed) is encoded only when `PipelineCache::isFinal(handle)`;
  otherwise it is skipped and its count added to `transparency.deferred_draws` (report, ticket 03). The pass never uses
  `cache.available()` objects and never calls `noteFallbackUse()` (the F15 rule of `src/platform/metal/feature_pipelines.h:49-57` is
  not copied); `pipelines.measured.fallbackDraws` (`src/pipeline/pipeline_registry.cpp:52-55`) stays 0. While deferred, the pass still
  runs its clear and resolve and the composite is the identity.
- The activation window (review M5c): until 08's `TRANSPARENCY` candidate kernels are final, "Meshlet candidates" runs its base
  kernels, which keep blended instances in the opaque list (08's serving rule): they are drawn **opaque** in those frames. For a
  declared scene the window does not exist (prewarm). For a material edited to BLEND at run time in a scene that declared none, the
  window is measured here (frames, ms) and reported; it is not accepted silently: Proposed additions 1 asks the owner.
- Requests at activation (run-time case): at the first present frame, through `PipelineCache::request` (utility-QoS workers; visible at
  `beginFrame()`), the same set as the prewarm; the linked ray pipeline of 15a is compiled at run time by policy
  (`src/platform/metal/pipeline_cache.cpp:523-529`).
- Allocation: the accumulation target is a graph transient; the persistent buffers (candidate list of 08, counters of 10) are allocated
  at declaration (load) or at the first activation through `context.memory()`, kept while the scene lives (a deactivation removes the
  passes, not the buffers: later toggles allocate nothing) and reported as a structure change with their frame index; steady frames keep
  `GPU allocations` 0 (rule O7).
- Run-time edit paths that flip presence: entity materials through mutable ECS access (`applyMaterial`; 06 maps the description's
  `alphaMode` to the flag), library materials through `GpuScene::setMaterialDescription` (`src/renderer/gpu_scene.cpp:172-187`) picked
  up by the library re-derivation of SceneStore without a rebuild (`scene_store.cpp:1122-1135`; only a double-sided flip rebuilds,
  `:1114-1118`). `--material-overrides` acts at load only (`src/testbench/scene_viewer.cpp:59-79`).
- Test hook: `--material-toggle-every N` (`src/core/launch_options.cpp:666-667`) is accepted today only for the specular grids
  (`:1385`): extended (03) to the Transparency bench's `activation-toggle`, whose `update()` flips the pane's entity material OPAQUE <->
  BLEND every N frames through mutable ECS access (the pattern of `src/testbench/material_validation.cpp:1182-1199`). Each flip is
  reported by a new `TestBench::takeToggleEvent()` polled by the engine after the bench update and recorded as a `SwitchRecord`
  (`src/diagnostics/frame_trace.h:52`, `fromBench == toBench`; the pending-switch pattern `engine.cpp:780-785`, `:1294-1296`) so that
  `analyzeHitches` applies unchanged; `trace_.reserve` (`engine.cpp:764`) also counts `frames / materialToggleEvery`.
- New script `tools/f16_activation_check.sh BUILD FRAMES [app args…]`: the logic of `tools/hitch_check.sh` (runs the app with
  `--warmup 120 --no-vsync --no-ui --frame-trace`, prints and parses the `SWITCH n=… hitches …` line, exit 1 when hitches > 0) **without**
  `--switch-every` and **without** `--pipeline-sync` (decision 11's stated exception: with it the compiles run on the render thread by
  definition); the scenario's own toggles produce the records. 38c reuses it for decal activation.
- No pipeline descriptor added by this ticket; archive: the fixtures' pipelines are those of 08, 09b, 13 and 14a.

F16 path matrix:
- meshlet: `activation-toggle`. indexed overflow: `activation-toggle` with `--debug-meshlets 1 --debug-meshlets-corrupt count` (A11),
  120 frames: no validation message, deferred draws counted (13's indexed transparent pipeline is deferred the same way).
- forced Apple9: `activation-toggle` with `--force-family apple9`: same hitch rule; absence on the 8 benches compared with the forced
  baseline of 01b (N2).
- `--rt on/off`: the toggle with `--rt on --shadows rt --lighting restir --gi ddgi` (the TLAS option, the sun-kernel choice of 18a and
  the light list change in the same frame) and with `--rt off`.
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
  and toggles; sun irradiance 3.0 towards normalize(0.4, 0.7, 0.6); camera (0, 1.5, 5) -> (0, 1.5, 0), fovY 60°; 1920×1080; `--frames
  600 --warmup 120 --material-toggle-every 20 --no-vsync --no-ui`, fixed timestep, seed 1 (24 toggles measured). The scene declares no
  BLEND material at load: the run-time case.
- `activation-toggle/declared=1`: the same plus one unused library material with alphaMode BLEND (declaration at load, no instance:
  presence false until the first toggle).
- `activation-toggle/state=opaque|blend|absent`: static references at the same camera (pane OPAQUE; pane BLEND drawn; pane removed).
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
      against `tiny-quad/bg=1` (GPU p50 delta through the same rotation; memory from `memory.categories`, ticket 03).
- [ ] Hitch (user story 25, the existing bench-switch bound): `SWITCH … hitches 0` on `activation-toggle` and on
      `activation-toggle/declared=1`: no render-thread compile and no frame of the 10 after a toggle above `max(1.5 × p99, p99 + 0.5 ms)`
      of the steady frames (`src/diagnostics/frame_trace.h:84-88`, `frame_trace.cpp:38-40`, `:110-146`) — negative control: the same run
      with `--pipeline-sync` (the pipelines compile on the render thread): `renderThreadCompileMs > 0`, expected `hitches >= 1`.
Ticket acceptance:
- [ ] Absence, structural: on every `visual_check` bench and on D2 the report's graph has no pass named "Transparency", "Transparency
      composite" or "Transparent order", `transparency.pass_present == false`, and `pipelines.requests` equals main's — negative control:
      `--debug-transparency-corrupt always-present` on bench 1: the three checks fail while the image stays 0 px (identity composite).
- [ ] `ctest -R pipelines`: the "pipelines script" test is green with an unchanged `shaders/pipelines.mtl4-json` for featureless scenes
      (descriptors byte-identical).
- [ ] Activation: exactly one frame with `FrameGraphCompile` per toggle in the frame trace; `fallbackDraws == 0`;
      `transparency.deferred_draws` grows on a cold compiler cache (`--no-pipeline-archive` run) and stops growing from the first frame
      after the pipelines are final.
- [ ] Image sequence (`--capture-sequence`, 60 frames around the first toggle, no `--pipeline-sync`): every frame equals, 0 px, the
      state capture its material implies — OPAQUE -> `state=opaque`; BLEND -> `state=blend` or `state=absent` (deferred) — on
      `activation-toggle/declared=1`: 0 violating frames — control: the same check on the run-time case `activation-toggle` with
      `--no-pipeline-archive` (a long cold-compile window) must report violating frames (BLEND frames equal to `state=opaque`). On
      `activation-toggle` with the archive, the violating frames are counted and reported with their duration (the activation window).
- [ ] `GPU allocations` during measured frames: 0 on `declared=1`; on the run-time case only at the first activation, listed with their
      frame index.

Feasibility: the opaque path of the fixture does not change when the pane toggles except for the pane, so the steady p99 is stable and
the rule has margin: a graph compile is CPU work of the order of the existing key changes (resize, capture) that `hitch_check` tolerates;
the pipeline compile is off the render thread by construction of `PipelineCache`. The risk is the first use of a new encoder
configuration (imageblock sample length, tile size) costing driver time on the render thread: measured here, not assumed; the prewarm
of declared scenes removes it there.
Identity: scenes without blended materials 0 px 8 bit and byte-identical pipeline descriptors; with `--transparency off` every existing
image 0 px including the four corpus models with blended materials (spec). Module: N/A.
Determinism: the image sequence of `activation-toggle` with `--pipeline-sync` is bit-reproducible; without it, the frame at which the
pane first appears depends on compile time (declared: deferred draws are counted, every frame is one of the legal states).
Cost: absent 0 ms / 0 MiB; present with negligible coverage <= 0.40 ms and <= 20 MiB (estimate: clear + resolve 0.04–0.08 ms measured by
F16-S3; accumulation target RGBA16F at 1080p = 16 MiB). No struct growth besides the graph-key member. GPU time of the ticket: about
40 min including two band rotations.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process; captures with `--pipeline-sync` except the hitch and
sequence runs):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario
  activation-toggle --material-toggle-every 20 --render-path visibility --geometry-path mesh --resolution 1920x1080` (20 s); the same
  with `--material-scenario activation-toggle/declared=1`; the negative control with `--pipeline-sync`; the flag sets of the matrix
- `tools/hitch_check.sh build/release` (the existing bench-switch check stays at 0 hitches, 30 s)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base`, then with `EXTRA_ARGS=--debug-async-compute`
  and `EXTRA_ARGS=--debug-graph-transients` (9 min); `tools/archive_check.sh build/release build/reference-release` (4 min)
- `python3 -I tools/f16_check.py --run --expect green --only absence --only tiny-quad --only activation-sequence --out
  build/f16-check/t22` (reports of the 8 benches and D2 against main's, the sequence and its state captures; about 6 min GPU)
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t22 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (5 replicas, about 10 min, quiet machine, AC, display on); `tiny-quad` vs `/bg=1` through the same tool with the fixture command
  (10 min).
Timebox and fallback: half a day for the hitch at a run-time edit. Fallback: the prewarm covers declared scenes (the hitch gate applies
there unchanged); for a material edited in at run time the measured worst frame and the activation window are reported as a declared
limit until the owner decides (user story 25 is not weakened here).
Out of this ticket: the presence bits of raster transport (24), emitters (30) and decals (36); archive growth and per-feature budgets
(45); the corpus baselines with `--transparency on` (43).

Proposed additions (for the planner):
1. Owner item for the run-time activation window (review M5c): while 08's `TRANSPARENCY` candidate kernels compile after a material is
   edited to BLEND in a scene that declared no blended material, blended instances are drawn opaque for the measured window. Options:
   (a) accept it as a declared limit; (b) request the `TRANSPARENCY` candidate kernels at load in every visibility scene (no
   descriptor of a featureless scene changes, but the request counts and the harvested archive do); (c) defer the material edit's GPU
   effect until the transparency pipelines are final.
2. 06 must expose both counts (blended instances for presence, A7; blended live materials for the declaration).

Round 1 changes: M5a/A7 (no "Transparent candidates" pass; the list is built in "Meshlet candidates"; the order pass is 11's), M5b/A7
(presence = blended instances; declaration = blended materials), M5c (activation window made explicit, prewarm for declared scenes,
measured for run-time edits, owner item), M7/N15 (report and option keys owned by 03: `memory.categories`, `deferred_draws`,
`--material-toggle-every` on the bench), closure M4/M5 (the activation script is generic and named for 38c), A1/B3 (5-replica band),
decision 13 / F-M12 (`tiny-quad` A arm = `/bg=1`, not `--transparency off`), M2/A6 (no reference to ticket 21), N2, A11, N17 (01, 04,
and the real blockers 08, 09b, 11, 13).
