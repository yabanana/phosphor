# 22: Runtime activation and absence (hitch, graph key, zero cost)
Roadmap: F16.1   Blocked by: 09 — the Transparency pass, its composite and `TransparencyPasses`, whose presence this ticket governs
Blocks: 45, 46 (and gives 24, 33, 38 the presence pattern for raster transport, emitters and decals)
Status: ready (not started); about one agent-day. It covers the presence bit "blended material"; the bits "raster transport",
"emitter" and "decal" are added by tickets 24, 30 and 36 through the mechanism delivered here.

Names by role as in ticket 14 (`TransparencyPasses`, `tools/f16_check.py`, `$SCN`, the band tool, `--debug-transparency-corrupt`).

Objective: (1) absence — a scene without blended materials has no Transparency pass, no composite, no transparent candidate pass,
no transparency pipeline request and no transparency allocation: 0 px, D2 inside the band; (2) activation — the first blended
material that appears at run time causes exactly one graph compile and background pipeline requests, blended instances are not
drawn until their pipeline is final (counted as deferred draws, never a fallback draw), and no hitch by the existing bench-switch
rule; (3) deactivation removes the passes again.

Contracts touched:
- Presence fact: `SceneStore::blendCount()` (ticket 06; counter maintained in `setMaterial`, `src/renderer/scene_store.cpp:341-353`,
  beside `emissiveCount_` / `ttCount_`; queries `src/renderer/scene_store.h:163-178`). `TransparencyPasses::prepareFrame` derives
  `present = options.transparency && blendCount > 0` and bumps its `graphVersion` when it flips — the transmittance-map precedent
  (`src/platform/metal/shadow_passes.cpp:282-289`, `version()` `:676`).
- Graph key: new member `u64 transparencyResources` in `Engine::GraphKey` (`src/app/engine.h:293-316`), filled where the key is
  built (`src/app/engine.cpp:1885-1905`) from `transparency_->version()`; a change takes the existing path (`:1906-1911`:
  `FrameGraphCompile`, `buildFrameGraph`).
- Declaration: in `Engine::declareFrameGraph`, after the atmosphere block (`engine.cpp:2420`) and before the MetalFX denoised block
  (`:2424`): `if (transparency_ && transparency_->present())` adds "Transparent candidates", "Transparency", "Transparency
  composite" and replaces the colour (`VisibilityRenderer::replaceColor`, `visibility_renderer.h:103`). Absent, never empty: an empty
  encoder is dropped by Metal and the next timed unit loses its timestamp (CLAUDE.md, mesh path rules).
- Serving rule (decision 11): the pass draws a transparent draw only when `PipelineCache::isFinal(handle)`; otherwise it skips the
  draw and adds its candidate count to `transparency.deferred_draws_total` (report schema 13, ticket 03). It never uses
  `cache.available()` objects and never calls `noteFallbackUse()` — the F15 rule of `src/platform/metal/feature_pipelines.h:49-57`
  is **not** copied (a base pipeline would shade a KHR_materials_unlit surface with a specular lobe, see ticket 14).
  `pipelines.measured.fallbackDraws` (`src/pipeline/pipeline_registry.cpp:52-55`) stays 0. While deferred, the pass still runs its
  clear and resolve and the composite is the identity.
- Requests: at the first frame with `present`, through `PipelineCache::request` (utility-QoS workers; visible at `beginFrame()`),
  for the scene's union; the linked ray pipeline of ticket 15a is compiled at run time by policy
  (`src/platform/metal/pipeline_cache.cpp:523-530`).
- Allocation: the accumulation target is a graph transient; candidate buffers and the overflow counter are allocated at first
  activation through `context.memory()` and reported as a structure change; steady frames keep `GPU allocations` 0 (rule O7).
- Run-time edit paths that flip presence: `GpuScene::setMaterialDescription` (`src/renderer/gpu_scene.cpp:172-187`; alphaMode -> flag
  is ticket 06) picked up by the library re-derivation of SceneStore without a rebuild (`scene_store.cpp:1122-1135`; only a
  double-sided flip rebuilds, `:1114-1118`); entity materials through `applyMaterial`. `--material-overrides` acts at load only
  (`src/testbench/scene_viewer.cpp:59-79`).
- Test hook: `--material-toggle-every N` (`src/core/launch_options.cpp:666-667`) is accepted today only for the specular grids of
  `MaterialValidation` (`:1385`): extend the check to the scenario `activation-toggle` of the Transparency bench, which flips one
  library material OPAQUE <-> BLEND every N frames. Each flip is recorded as a `SwitchRecord` (`src/diagnostics/frame_trace.h:52`;
  the bench-switch pattern at `engine.cpp:1294-1296`, `:784-785`) so that `analyzeHitches` applies unchanged.
- New script `tools/f16_activation_check.sh`, a copy of the logic of `tools/hitch_check.sh` (parses the `SWITCH n=… hitches …`
  line) with `--material-toggle-every 20` in place of `--switch-every 20`; **without** `--pipeline-sync` (finding F20).
- No pipeline descriptor added by this ticket; archive: the fixtures' pipelines are those of tickets 09 / 14.

F16 path matrix:
- meshlet: `activation-toggle`. indexed overflow: `activation-toggle` with `--debug-meshlets 1 --debug-meshlets-corrupt count`, 120
  frames: no validation message, deferred draws counted (the indexed transparent pipeline of ticket 13 is deferred the same way).
- forced Apple9: `activation-toggle` with `--force-family apple9`: same hitch rule.
- `--rt on/off`: the toggle with `--rt on --shadows rt --lighting restir --gi ddgi` (the TLAS option, the sun-kernel choice of
  ticket 18 and the light list change in the same frame) and with `--rt off`.
- reconstruction: native (gate); MetalFX temporal: `activation-toggle` with `--post --upscaler temporal` (the reactive write of
  ticket 20 appears and disappears with the pass); MetalFX denoised: N/A — ticket 21 (diagnostic mode only).
- fog / atmosphere / clouds: the toggle once with `--atmosphere on --fog on` (ticket 17's bindings follow presence).
- mirrored instances: N/A. partial render: N/A.
- async-compute and graph-transients: `activation-toggle` with `--debug-async-compute` and with `--debug-graph-transients`, 240
  frames, exit code 0, self-checks green (the recompile exercises both).
- scenes without the feature: the absence checks below, on the 8 benches of `visual_check` and on Sponza D2.

Fixtures:
- `activation-toggle`: 5×4 grid of OPAQUE spheres (radius 0.4, spacing 1.0, base 0.7, roughness 0.5) at z = −2; one pane 2×1.5 m
  centred (0, 1.5, 0) facing +z, base (0.2, 0.5, 0.9), alpha 0.5, roughness 0.3, whose library material is OPAQUE at load and
  toggles; sun irradiance 3.0 towards normalize(0.4, 0.7, 0.6); camera (0, 1.5, 5) -> (0, 1.5, 0), fovY 60°; 1920×1080;
  `--frames 600 --warmup 120 --material-toggle-every 20 --no-vsync --no-ui`, fixed timestep, seed 1 (24 toggles measured).
- `tiny-quad` (budget of decision 13): the same spheres, one BLEND quad 0.342×0.342 m at (0, 1.5, 0) facing the camera (64×64 px
  at 1920×1080, 5 m, 60°), alpha 0.5, lit; run with `--transparency on` and `--transparency off`, `--frames 256 --warmup 128
  --gpu-timing-serial --no-vsync`.
- absence: the 8 `visual_check` benches and the Sponza D2 command of decision 13, unmodified.

Reference: main 06750122 for absence (images, pipeline request counts, pass lists, D2 band); for activation, the frame trace's own
steady-state statistics (`analyzeHitches`). Noise: timing only on a quiet machine through the band tool (a disturbed window is void).

Gates (frozen):
- [ ] Regression (decision 12): Sponza D2, `tools/visual_check.sh` (8 benches, with each graph debug flag), the F13/F14 corpus and
      `tools/f15_check.py` stay at 0 px and at their recorded states.
- [ ] D2 band (decision 13): median of three A/B/A GPU p95 deltas <= 0.10 ms against main 06750122; absolute GPU p95 <= 16.67 ms;
      0 GPU allocations in measured frames.
- [ ] "Transparency pass present, negligible coverage (one 64×64 px blended quad)" (decision 13): <= 0.40 ms, <= 20 MiB on
      `tiny-quad` (GPU p50 delta on / off; memory from the per-category accounting).
- [ ] Hitch (user story 25, the existing bench-switch bound): `SWITCH … hitches 0` on `activation-toggle`: no render-thread
      compile and no frame of the 10 after a toggle above `max(1.5 × p99, p99 + 0.5 ms)` of the steady frames
      (`src/diagnostics/frame_trace.h:84-88`, `frame_trace.cpp:38-40`, `:113-146`) — negative control: the same run with
      `--pipeline-sync` (the pipelines compile on the render thread): `renderThreadCompileMs > 0`, expected `hitches >= 1`.
Ticket acceptance:
- [ ] absence, structural: on every `visual_check` bench and on D2 the report's graph has no pass named "Transparency",
      "Transparency composite" or "Transparent candidates", `transparency.pass_present == false`, and
      `pipelines.requests` equals main's — negative control: `--debug-transparency-corrupt always-present` on bench 1: the three
      checks fail while the image stays 0 px (identity composite).
- [ ] `ctest -R pipelines`: the "pipelines script" test is green with an unchanged `shaders/pipelines.mtl4-json` for featureless
      scenes (descriptors byte-identical).
- [ ] activation: exactly one frame with `FrameGraphCompile` per toggle in the frame trace; `fallbackDraws == 0`;
      `transparency.deferred_draws_total` grows on a cold compiler cache and stops growing from the first frame after the pipelines are final; the pane
      never appears opaque or unlit in a frame of a 60-frame capture sequence around a toggle (`--capture-sequence`): each frame
      equals either the "pane absent" or the "pane composited" capture, 0 px.
- [ ] `GPU allocations` during measured frames: 0 in steady frames; allocations at toggles are listed with their frame index.

Feasibility: the opaque path of the fixture does not change when the pane toggles except for the pane itself, so the steady p99
is stable and the rule has margin: a graph compile is CPU work of the order of the existing key changes (resize, capture) that
`hitch_check` already tolerates inside its window; the pipeline compile is off the render thread by construction of
`PipelineCache`. The risk is the first use of a new encoder configuration (imageblock sample length, tile size) costing driver time
on the render thread: measured here, not assumed; if it exceeds the bound the pipelines and one dummy pass are prewarmed at scene
load when the scene **declares** a blended material (decision 11: "allocated when the scene declares the feature"), which does not
apply to a material edited in at run time: that case is then declared (see Timebox).

Identity: scenes without blended materials 0 px 8 bit and byte-identical pipeline descriptors; with `--transparency off` every
existing image 0 px including the two corpus models with blended materials (spec). Module: N/A.
Determinism: the image sequence of `activation-toggle` with `--pipeline-sync` is bit-reproducible; without it, the frame at which
the pane first appears depends on compile time (declared: deferred draws are counted, the frames before and after are exact).
Cost: absent 0 ms / 0 MiB; present with negligible coverage <= 0.40 ms and <= 20 MiB (estimate: clear + resolve 0.04–0.08 ms
measured by F16-S3, composite and encoder overhead estimated; accumulation target RGBA16F at 1080p = 16 MiB). No struct growth
besides the graph key member. GPU time of the ticket: about 40 min including three band rotations.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one GPU process; captures with `--pipeline-sync` except the hitch runs):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `tools/f16_activation_check.sh build/release 600 $SCN activation-toggle --render-path visibility --geometry-path mesh
  --resolution 1920x1080` (20 s; again with `--pipeline-sync` as the negative control; again with the flag sets of the matrix)
- `tools/hitch_check.sh build/release` (the existing bench-switch check must stay at 0 hitches, 30 s)
- `tools/visual_check.sh build build/reference`, then with `EXTRA_ARGS=--debug-async-compute` and
  `EXTRA_ARGS=--debug-graph-transients` (about 6 min); `tools/archive_check.sh build/release build/reference-release` (4 min)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only absence --only tiny-quad
  --out build/f16-check --expect green` (reports of the 8 benches and D2 against main's, about 5 min GPU)
- D2 band: the tool of ticket 01 with the command of decision 13, A = main 06750122 worktree, B = this ticket, three A/B/A
  replicas (about 30 min, quiet machine, AC, display on).
Timebox and fallback: half a day for the hitch at a run-time edit. Fallback: prewarm at scene load for scenes that declare the
feature (gate applies), and the run-time-edit case reported with its measured worst frame as a declared limit until the owner
decides (user story 25 says "without a hitch longer than the existing bench-switch bound": not weakened here).
Out of this ticket: presence bits of raster transport (24), emitters (30) and decals (36); archive growth and per-feature budgets
(45); the corpus baselines with `--transparency on` (43); the hitch of the MetalFX denoised scaler re-creation (21).

Proposed additions (for the planner):
1. `--material-toggle-every` extended to the Transparency bench and a toggle recorded as a `SwitchRecord`: neither is in the option
   or report lists of the spec (ticket 03).
2. Decision 11 says "every F16 capture uses `--pipeline-sync`": the hitch runs must be the stated exception.
3. Whether a blended material edited in at run time (not declared at load) may be prewarmed lazily, i.e. whether the hitch gate
   covers that case or only declared scenes.
