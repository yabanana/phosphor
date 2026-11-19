# 20: Reconstruction contract: reactive mask, clips, F8.7 suite
Roadmap: F16.1 (and F8.7, `docs/ROADMAP.md:458`)   Blocked by: 14 — a lit blended surface to put in the clips   Blocks: 21, 26 (adds
the raster-glass ROI to the clip), 35 and 42 (their clips reuse the runner), 46
Status: ready (not started). Split: **20a** reactive-mask rule, its capture check and the documentation (half a day); **20b** the
two clips and their runner (one agent-day, most of it GPU time).

Names by role as in ticket 14 (`TransparencyPasses`, the composite of ticket 09, `tools/f16_check.py`, `$SCN`,
`--debug-transparency-corrupt`).

Objective: decision 04 holds for blended surfaces and is recorded: (20a) with the MetalFX temporal scaler the Transparency
composite raises the reactive mask to `max(existing, min(1 − ΠT, reactiveLimit))`, `reactiveLimit` = 0.9 (owner item B2), and
nothing else is written for reconstruction (no depth, no motion); (20b) a blended-pane clip passes the F13.6 thresholds in the
native lit path and in the MetalFX temporal path, and the clips are part of the F8.7 suite.

Contracts touched:
- Where the mode exists: the MetalFX temporal scaler runs only without any lighting, atmosphere, fog or cloud flag
  (`src/platform/metal/post_processor.cpp:83-84`, `src/core/launch_options.cpp:1360`): the HDR is RGBA16F and the resolve is the
  plain kernel. The lit path reconstructs with `post_native` or the MetalFX denoised scaler (`post_processor.cpp:299-302`).
- Reactive mask today: "Reactive mask" R8Unorm, output 5 of the resolve at backing size
  (`src/platform/metal/visibility_renderer.h:109`); 1 without valid history and on the background (clear
  `shaders/visibility_resolve.metal:65`), 0.75 for alpha-tested or transmissive materials, 0 otherwise (`:213-217`); the same rule in
  the indexed overflow fragments (`shaders/forward_surface.inc:160`, `:203`).
- 20a: the composite (compute, ticket 09) reads the mask and the accumulation target and writes a new transient "Reactive mask with
  transparents" (R8Unorm, backing size, active region = render size) **only while** `post_` reports the temporal scaler in use
  (`PostProcessor::temporalReady`, `post_processor.cpp:296-298`) or the MetalFX denoised route asks for it (ticket 21).
  `VisibilityRenderer` gains `replaceReactive(ref)` beside `replaceColor` (`visibility_renderer.h:103-104`). Consumers of the new
  version: `PostProcessor::addToGraph` (`post_processor.cpp:514`) -> `setReactiveMaskTexture` (`:442`) and the isolated worker's
  transfer (`:515-518`); `MetalfxDenoise::Inputs::reactiveMask` (`src/app/engine.cpp:2428`). Reads and writes at StageDispatch.
  `reactiveLimit`: the frozen field `GPUTransparencyParams::reactiveLimit` (offset 108, ticket 02), 0.9 from the owner batch; the
  write is enabled by flag `TRANSPARENCY_PARAM_REACTIVE` (16).
- Graph key: the presence of the extra write depends on the upscaler mode, which is a launch constant, and on the presence bit of
  ticket 22: nothing new.
- No depth and no motion write: the pass binds the depth attachment read-only (spec); asserted by the capture check below.
- Documentation: `docs/RENDERING_F7_F8.md:47` (reactive row) rewritten: "1 invalid history or background; 0.75 alpha-tested or
  transmissive; raised to max(existing, min(1 − ΠT, 0.9)) under blended coverage with the MetalFX temporal scaler; 0 stable opaque";
  the F16 sentence at `:49-53` updated.
- 20b tooling: new `tools/f16_clip_check.py`, modelled on `tools/f15_clip_check.py` (modes `--plan` / `--run` / `--evaluate`,
  `--group`, `--only`, `--control-seeds`, `:729-738`; GPU lock; converged control with the A / B self-test at one third of the gates,
  docstring `:52-58`); metrics `tools/temporal_light_metrics.py` (`analyse_clips`, `:127`); thresholds imported from
  `tools/f13_f14_check.py:28-29`, never copied by hand. F8.7: the `--quality` loop of `tools/f7_f8_check.py:116-141` gains the
  transparency bench as a third entry (reference / control / temporal variants, 480 frames, 320×180, `--temporal-script`, cuts
  (119, 239, 359), `tools/testdata/temporal_thresholds.json`, negative `lag=3`).
- No pipeline descriptor (the composite's kernel is ticket 09's; the extra texture is an optional binding selected by a flag of the
  same kernel); no archive change.

F16 path matrix:
- meshlet: both clips. indexed overflow: N/A — the reactive rule is in the composite, after either geometry path.
- forced Apple9: `reactive-pane` and `clip-pane-temporal` (60 frames) with `--force-family apple9 --pipeline-sync`.
- `--rt on/off`: `clip-pane-orbit` runs with `--rt on`; the MetalFX temporal clip can only run with `--rt off` effects (no lighting).
- reconstruction: native = `clip-pane-orbit`; MetalFX temporal + reactive mask = `reactive-pane`, `clip-pane-temporal`; MetalFX
  denoised = ticket 21.
- fog / atmosphere / clouds: `clip-pane-orbit` once more with `--atmosphere on --fog on` after ticket 17 (regression, same gate).
- mirrored instances: N/A — no dependence. runtime activation: ticket 22.
- partial render: N/A — no imageblock change. async-compute and graph-transients: `reactive-pane` with each flag, 0 ULP.
- scenes without the feature: no composite, the mask is the resolve's: `tools/f7_f8_check.py` suites unchanged, `visual_check` 0 px.

Fixtures (seed 1, fixed timestep 1/60):
- common rig `pane-room`: floor y = 0, 16×16 m, procedural albedo checker 0.3 / 0.7 with 1 m checks; back wall z = −3, 16×6 m, base
  0.5; both OPAQUE, roughness 0.8. Pane A: 2×1.5 m centred (0, 1.2, 0) facing +z, BLEND, base (0.2, 0.5, 0.9), alpha 0.5, roughness
  0.3, metallic 0, single-sided; pane B: 1.5×1.5 m centred (1.2, 1.2, −1.0), yaw −30°, BLEND, base (0.9, 0.4, 0.1), alpha 0.8,
  double-sided. Sun irradiance 3.0, towards the sun normalize(0.4, 0.7, 0.6); point light (−2, 2.5, 2), intensity 20, range 12.
- `reactive-pane` (20a): static camera (0, 1.6, 4.5) -> (0, 1.2, 0), fovY 60°, 1280×720, `--post --upscaler temporal`, no lighting
  flag, 16 frames, `--capture-linear-signal reactive` at frame 15 (`launch_options.cpp:737-749`).
- `clip-pane-orbit` (20b, native lit): camera on a circle of radius 4.5 m at height 1.6 m about (0, 1.2, 0), azimuth
  12° · sin(2π t / 4 s), 240 frames, 1280×720; flags `--rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64
  --reflections rt --ao rtao --lighting-denoise custom --post --upscaler native`; candidate `--lighting-seed 1`; control: per-frame
  mean of N seeds 1000 + k with the A / B self-test. ROIs declared before any run: the projections of panes A and B per frame minus
  a 2-pixel band.
- `clip-pane-temporal` (20b, MetalFX temporal): the same rig, default camera = the static camera above, `--temporal-script`
  (`src/app/engine.cpp:1430-1470`), 480 frames at 320×180, `--post --upscaler temporal --render-scale .75`; reference `--upscaler
  native --reference-scale 4`; spatial control `--upscaler temporal --render-scale .75 --debug-upscaler-reset`.

Reference: 20a: analytic. For the static camera `1 − ΠT` per pixel is 0.5 (A only), 0.8 (B only), 0.9 (A over B: 1 − 0.5 · 0.2) and
0 elsewhere; the expected mask is `max(existing, min(·, 0.9))`, with `existing` = the reactive capture of the same rig without the
panes (`reactive-pane-bg`; `--transparency off` is not usable for it: the panes would be opaque surfaces). 20b native:
the converged control of the same configuration (decision 04 item 5; the judge of F15 ticket 13); its own noise is bounded by the
self-test (at most one third of each gate, else exit 5 "control not converged"). 20b temporal: the 4× supersampled native clip, as
every F8.7 clip. Band: 2 pixels around pane edges in every case.

Gates (decision 12 "Temporal", frozen; values of `tools/f13_f14_check.py:28-29`):
- [ ] `clip-pane-orbit`, per ROI: linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25,
      recovery <= 4 frames — negative control (proposed, decision 04 names none for this clip): the composite uses the previous
      frame's accumulation target (`--debug-transparency-corrupt lag`); expected: ghost fraction and RMSE p95 above the bounds
      while the camera moves; must fail at least one gate.
- [ ] `clip-pane-temporal` through `temporal_check.measure` with the same five thresholds (identical values in
      `tools/testdata/temporal_thresholds.json`) — negative control of the suite: `lag=3` must fail.
Ticket acceptance:
- [ ] `reactive-pane`: |captured − expected| <= 1/255 (one R8Unorm step) on every pixel outside the 2-pixel band — negative
      control: `--debug-transparency-corrupt reactive-off` (mask not raised): pane pixels read 0 instead of 0.5 / 0.8 / 0.9.
- [ ] no depth and no motion write: in the `--dump-graph` of `reactive-pane` the Transparency pass binds "Depth" as
      `Usage::DepthRead` (`src/rendergraph/render_graph.h:116`) and neither it nor the composite writes "Depth" or "Motion pixels"
      (no capture signal exists for depth or motion: `launch_options.cpp:749`).
- [ ] `clip-pane-temporal` with the mask not raised, and with `reactiveLimit` 1.0: measured and reported beside the gated run
      (decision 04: the value is validated by the clip, not assumed). If the gated run fails, the ticket is partial and item B2 goes
      back to the owner; no threshold moves.
- [ ] `docs/RENDERING_F7_F8.md` updated in the same commit as 20a.

Feasibility: native: the composite is a deterministic function of the frame, so in a pane ROI the candidate's error against the
control is `(1 − a)` times the error of the opaque image behind it, which passes F13.6 on the F13 corpus; the pane adds no history
of its own. MetalFX temporal: a pane pixel has the depth and motion of the wall behind it; under camera motion the scaler
reprojects the pane with the wall's motion unless the mask makes it favour the current frame: the mask is the only control Apple
gives (research note B.1, B.4), 0.9 is unvalidated, hence the measured variants. The reactive check is exact up to quantisation
because T per pane is known. What breaks it: the mask written at the wrong size (backing against render), raised in the native
path (it would change nothing visible but breaks the absence identity), or a composite reading a stale accumulation target.

Identity: scenes without blended materials 0 px and an unchanged reactive mask (`tools/f15_reactive_check.py` green,
`tools/f7_f8_check.py --quality` states unchanged); native path: the mask is not rewritten. Module: base.
Determinism: bit-reproducible per seed; the clip judgement is statistical only through the stochastic lighting of the opaque image
(declared; control self-test).
Cost: one R8Unorm texture at backing size (2 MiB at 1080p) and one extra read / write in the composite, only with the temporal
scaler: estimate below 0.02 ms; inside "Transparency pass present" (<= 0.40 ms, <= 20 MiB, decision 13). D2: not affected (native
upscaler, no blended material). GPU time of the ticket: about 50 min (clips and control seeds), on AC, one GPU process.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`; captures with `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only reactive-pane --out
  build/f16-check --expect green` (3 captures, 1 min)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_clip_check.py --run --group control
  --control-seeds 8 --out build/f16-clip` (8 × 240 frames, about 15 min GPU), then `… --run --group pane --out build/f16-clip`
  (candidate + negative, about 4 min), `… --evaluate --out build/f16-clip` (CPU)
- `python3 tools/f7_f8_check.py --quality-only --out build/f7f8-f16` (three benches × 5 clips of 480 frames, about 25 min GPU)
- `python3 tools/f15_reactive_check.py --run` (regression of the 0.75 rule, 2 min); `tools/visual_check.sh build build/reference`.
Timebox and fallback: 20b temporal clip: one day including the variants. Fallback if no `reactiveLimit` in {0.9, 1.0} passes: the
result is recorded, the MetalFX temporal mode is declared "blended surfaces may ghost under camera motion" only by an owner
decision (item B2), never by this ticket.
Out of this ticket: the raster-glass half of clip 1 (26), the particle clip (35), the decal clip (42), the MetalFX denoised route
(21), motion vectors for transparents (declared: none), the rough-glass history of F15 (out of F16, owner item C4).

Proposed additions (for the planner):
1. A negative control for decision 04's clip 1 (it names controls for the particle and decal clips only): the one-frame lag above.
2. The F8.7 suite's thresholds file also gates `mean_psnr_srgb_min_db` 25.0 (`tools/testdata/temporal_thresholds.json:5`), which
   decision 12 does not list: say whether it applies to `clip-pane-temporal`.
3. A debug option to set `reactiveLimit` to 1.0 for the measured variant (the field exists in ticket 02; no option sets it).
