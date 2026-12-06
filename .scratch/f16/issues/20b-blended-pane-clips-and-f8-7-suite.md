# 20b: Reconstruction contract (part b): the blended-pane clips and the F8.7 suite (temporal gates)
Roadmap: F16.1 (and F8.7, `docs/ROADMAP.md:458`)   Blocked by: 04 — `tools/f16_clip_check.py` (plan / run / evaluate, GPU lock, converged control, the `CLIP_GROUPS` registry, N4), to which this ticket adds its group, and the bench class `TransparencyValidation` its two rigs join; 14a — a lit blended pane for the native clip; 20a — the reactive rule the MetalFX temporal clip judges; 09a — the composite and its accumulation target (the `lag` control acts in it); 03 — `--debug-transparency-corrupt lag`, `reactive-off` and `reactive-limit-1` (03's values 10, 11, 12; `reactive-limit-1` refused without `--upscaler temporal`); 02 — `GPUTransparencyParams::reactiveLimit`, `TRANSPARENCY_PARAM_REACTIVE`, `TRANSPARENCY_REACTIVE_LIMIT` and the composite slot `TF_COMPOSITE_ACC` (R1); 01a — GPU lock; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, forced-Apple9 baselines)   Blocks: 26b, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 493a2c4e, 20b1 dbd734b0; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): `clip-blend-orbit`, `clip-blend-orbit/lag=1` and `blend-fog` 3/3 keys met (5/5 controls fail); 18.20b1.c1-c5 / f1-f5, 20.20b1.20B1-F7F8, 21.20b1.d2 and 22.20b.20B-LAG-FLAGS PASS; verified on M5 for its gates. Planning status before writing: ready (round 3 corrected). Second of two files split from ticket 20; about one agent-day, most of it GPU time.

Objective: a blended pane passes the F13.6 thresholds under a camera orbit in the native lit path (`clip-blend-orbit`, the blended-pane
half of decision 04 item 5's first clip, against the converged control) while a one-frame lag of the transparent composite fails them,
and in the MetalFX temporal path (`clip-pane-temporal`, unlit panes, N10); both clips are part of the F8.7 motion-quality suite.
Ownership (directive S11): this ticket owns only the blended-pane clip; the raster-glass half of the orbit clip is 26b's (glass lane
split of 26) and the particle clip with its `reseed` control is 35b's.

Contracts touched:
- `tools/f16_clip_check.py` (ticket 04, N4): this ticket adds the group `blend` to `CLIP_GROUPS` (the candidate clip, its negative
  control `clip-blend-orbit/lag=1` and the control seeds `--group control --control-seeds N`) with the two rectangular ROIs below,
  computed by the plan step from the analytic camera path and pane corners and frozen in the plan before any run (`validate_config`,
  `tools/temporal_light_metrics.py:108`, requires `frozen_before_run`; `bounds`, `:69-81`, takes one fixed rectangle per ROI, so a
  per-frame projection cannot be an ROI); metrics `analyse_clips` (`:127`); thresholds imported from `tools/f13_f14_check.py:28-29` by
  the tool, never copied by hand. New synthetic case in `tools/test_f16_clip_check.py` (04's test file, registered in ctest by 04):
  the expected ghost of the `lag` control (Gates). No other edit of the tool.
- `src/testbench/transparency_validation.{h,cpp}` (04's class; round-3 review m16): the scenarios `clip-blend-orbit` and `clip-pane`;
  `clip-blend-orbit` overrides `TestBench::scriptedCamera(double t, glm::vec3& position, glm::vec3& target, bool& cut)`
  (`src/testbench/testbench.h:77`, called every frame at `src/app/engine.cpp:1455` when `--temporal-script` is absent) with the orbit
  below (`cut` always false); pane A of `clip-blend-orbit` gets a procedural base-colour checker texture (below). `clip-pane` uses no
  scripted camera of its own (the engine's `--temporal-script` moves the default camera, `src/app/engine.cpp:1430-1453`). Doctest in
  `tests/test_transparency_validation.cpp`: the camera at frames 0, 30, 60 equals the formula; the plan step's ROI rectangles equal
  the analytic intersection (C++ and Python computed from the same literals).
- `tools/f7_f8_check.py:116-141` (the `--quality` loop over benches 1 and 4): a third entry, the Transparency bench scenario
  `clip-pane` (`--bench 2 --material-scenario clip-pane`, scene procedural) with the variants reference (`--upscaler native
  --reference-scale 4`), control (`--upscaler temporal --render-scale .75 --debug-upscaler-reset`) and temporal (`--upscaler temporal
  --render-scale .75`), 480 frames at 320×180, `--temporal-script`, cuts (119, 239, 359), `tools/testdata/temporal_thresholds.json`
  unchanged, negative `lag=3`; the adaptive and tile variants are not added for this bench (they exercise opaque resolve variants,
  covered by benches 1 and 4).
- Negative control of decision 04 for the pane clip, `--debug-transparency-corrupt lag` (03, index 10; round-3 review m16): with the
  switch the module owns **two** persistent RGBA16F targets at the accumulation target's size (09a), allocated only with the switch
  through `context.memory()` and cleared once to (0, 0, 0, 1) (the identity composite) at allocation; in frame n the Transparency pass
  (clear, rows, resolve) writes target `n mod 2` in place of the transient accumulation target and the composite reads target
  `(n + 1) mod 2`, written in frame n − 1, bound at 02's `TF_COMPOSITE_ACC` (no new slot). Both are graph imports without
  `ImportPerFrame` (CLAUDE.md: an import written by the graph is persistent and its first access waits for the previous frame), so
  the read of frame n is ordered after the write of frame n − 1. The composite thus applies the previous frame's rows and
  transmittance over the current opaque image: a one-frame lag of the transparent composite only.
- Measured variants of B2 (decision 04: the value is validated by the clip, not assumed): `--debug-transparency-corrupt reactive-off`
  (mask not raised) and `reactive-limit-1` (`reactiveLimit` 1.0 instead of `TRANSPARENCY_REACTIVE_LIMIT`); both are 03's values
  (`reactive-limit-1` refused without `--upscaler temporal`; the clip runs with it).
- No shader or pipeline descriptor change; graph change only under the debug switch above.

F16 path matrix:
- meshlet: both clips. indexed overflow: N/A — the reconstruction contract does not depend on the geometry path (20a checks the mask
  under forced overflow).
- forced Apple9: `clip-pane-temporal` (60 frames, reported) with `--force-family apple9 --pipeline-sync`; `clip-blend-orbit` N/A under
  forced Apple9 (the forced preset changes ReSTIR / DDGI and the denoiser, N2: no forced-Apple9 converged control exists).
- `--rt on/off`: `clip-blend-orbit` runs with `--rt on`; the MetalFX temporal clip runs without any lighting flag (`--rt off`).
- reconstruction: native = `clip-blend-orbit`; MetalFX temporal + reactive mask = `clip-pane-temporal`; MetalFX denoised: excluded (B3,
  A6; 20a tests the reactive-1 rule).
- fog / atmosphere / clouds: `clip-blend-orbit@fog` (group `blend-fog`: `--atmosphere on --atmo-freeze-clock --fog on --clouds off`)
  after 17 (regression, same gates; reported, not run, if 17 is not merged).
- mirrored instances: N/A. runtime activation: 22 (R7: presence only with final pipelines; no clip covers it).
- partial render: N/A. async-compute and graph-transients: N/A for clips (20a covers them on the mask); the `lag` switch's two imports
  are exercised by one `clip-blend-orbit/lag=1` run of 16 frames with each graph debug flag, exit 0, 0 validation messages.
- scenes without the feature (directive S9: on the visibility path): no run-time code changes without the debug switch:
  `tools/f16_exact.sh` PFM `cmp`-identical to `build/f16-baseline/exact`; `tools/f7_f8_check.py --quality` states of benches 1 and 4
  unchanged. `visual_check` ×4 is the forward regression only.

Fixtures (bench of 04; seed 1, fixed timestep 1/60; 20a's `pane-room` rig: floor y = 0 with the 1 m albedo checker, back wall z = −3,
sun and point light as 20a):
- `clip-blend-orbit` (native lit): panes A and B **lit** — A: 2×1.5 m centred (0, 1.2, 0) facing +z, base (0.2, 0.5, 0.9) multiplied by
  a procedural 256×192 base-colour checker texture (16×12 cells of 16 texels, values 0.25 and 1.0; one cell = 0.125 m, about 17 px at
  4.5 m), alpha 0.5, roughness 0.3, metallic 0, single-sided; B: 1.5×1.5 m centred (1.2, 1.2, −1.0), yaw −30°, base (0.9, 0.4, 0.1),
  alpha 0.8, double-sided, untextured (directive S8: A is the textured pane that carries the lag control). Camera (round-3 review M7,
  directive S8): an orbit about the back-wall point C = (0, 1.2, −3), radius 7.5 m, height 1.6 m: position (7.5 sin φ, 1.6, −3 + 7.5
  cos φ), target C, φ(t) = 12° · sin(2π t / 2 s), t = frame / 60, 240 frames (two periods), 1280×720, fovY 60°; at φ = 0 the camera is
  20a's static position (0, 1.6, 4.5). Pane A lies 3 m in front of C, so the orbit moves it across the image: its angular offset from
  the view axis is atan(3 sin φ / (7.5 − 3 cos φ)), amplitude 0.137 rad = 85 px, peak rate 0.667 · 0.628°/frame = 0.0073 rad = 4.6 px
  per frame (623.5 px per radian at 720 lines, 60°); what A shows behind it (the wall and the floor next to C) barely moves. Flags
  `--rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom
  --post --upscaler native`; candidate `--lighting-seed 1`; control: per-frame mean of N seeds 1000 + k with the A / B self-test (one
  third of each gate, else exit 5 "control not converged"). ROIs (declared before any run, rectangles): `pane-a` = the largest
  axis-aligned rectangle contained in pane A's projected quadrilateral in every one of the 240 frames, shrunk by 2 px on each side (about 85 × 200 px: 260 px of foreshortened width minus twice
  the 85 px amplitude, 208 px of height); `pane-b` = the same for pane B (about 25 × 160 px). Both include the panes' interiors (S8).
- `clip-blend-orbit/lag=1`: the same with `--debug-transparency-corrupt lag`.
- `clip-pane` (MetalFX temporal, F8.7 entry): 20a's `pane-room` with **unlit**, untextured panes (N10), default camera = the static
  camera of 20a, `--temporal-script` (`src/app/engine.cpp:1430-1453`), 480 frames at 320×180, no lighting flag.

Reference: `clip-blend-orbit`: the converged control of the same configuration (decision 04 item 5; the judge of F15 ticket 13); its
own noise bounded by the self-test. `clip-pane`: the 4× supersampled native clip, as every F8.7 clip. Band: the 2 px by which the ROI
rectangles are shrunk.

Gates (decision 12 "Temporal", frozen, copied verbatim: F13.6 thresholds unchanged, `tools/f13_f14_check.py:28-29`):
- [x] `clip-blend-orbit`, per ROI (`pane-a`, `pane-b`): linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost
      fraction <= 0.25, recovery <= 4 frames (no event in the orbit: recovery not applicable) — negative control (decision 04 item 5):
      `clip-blend-orbit/lag=1`, the pane clip with a one-frame lag of the transparent composite, evaluated on `pane-a`; expected: ghost
      fraction about 0.6 (the value computed by the synthetic case below and recorded in the plan before any GPU run), must exceed the
      ghost bound 0.25.
- [x] `clip-pane-temporal` through `temporal_check.measure` with the same five thresholds (identical values in
      `tools/testdata/temporal_thresholds.json:6-10`) — negative control of the suite: `lag=3` must fail. — final battery (attempt 6): the pane entry of the F7/F8 suite (20.20b1.20B1-F7F8 PASS) measures `clip-pane-temporal` with the shared thresholds and the lag-3 negative
Ticket acceptance:
- [x] Synthetic expectation of the `lag` control (round-3 review M7; no GPU), in `tools/test_f16_clip_check.py`: a 240-frame float
      sequence of pane A's checker (cells 17 px, values 0.25 · (0.2, 0.5, 0.9) and (0.2, 0.5, 0.9), alpha 0.5 over a uniform 0.5
      background, area-weighted edges) translated by the clip's per-frame displacement profile (85 px · sin(2π n / 120)), evaluated by
      `analyse_clips` on the `pane-a` rectangle: against itself every gate passes and the ghost fraction is 0; the one-frame-lagged
      sequence (the `stale_clip` delay 1 of 04's skeleton test) gives a ghost fraction above 0.25 in the ghost kind 04's tool uses
      (support, radius 1; the error-change kind is also reported): the computed value is the expected value of the GPU control. If the
      synthetic value is not above 0.25, the fixture is redesigned before any GPU run (decision 12: a fixture whose control passes is
      redesigned), never the threshold.
- [x] `clip-pane-temporal` with `reactive-off` and with `reactive-limit-1`: measured and reported beside the gated run (decision 04).
      If the gated run fails, the ticket is partial and item B2 goes back to the owner; no threshold moves. — final battery (attempt 6): `clip-pane-reactive-off` and `-reactive-limit-1` are measured and reported (report-only) beside the gated run in 20.20b1.20B1-F7F8
- [x] The suite's other thresholds file entries (its PSNR floor, `temporal_thresholds.json:5`) are evaluated by `measure` as for every
      F8.7 clip and reported. — final battery (attempt 6): evaluated by `measure` inside 20.20b1.20B1-F7F8
- [x] Camera and ROI doctest (above); the `lag` switch with each graph debug flag: exit 0, 0 validation messages.

Feasibility: native: the composite is a deterministic function of the frame, so in a pane ROI the candidate's error against the
control is `(1 − a)` times the error of the opaque image behind it plus the noise of the pane's own lit terms (the DDGI lookup reads
the stochastic atlas, which the control averages); what the panes show is the wall and the floor next to the orbit centre, the most
stable part of the frame (its image motion is a fraction of the panes'), and the pane adds no history of its own. The `lag` control:
in `pane-a` the lagged composite shows the checker displaced by the previous frame's motion, up to 4.6 px at the peak rate against
17 px cells; the support ghost (`tools/temporal_light_metrics.py:86-105`, `:151-154`: out-of-envelope residual of a 3 × 3 neighbourhood regressed
on the reference change) counts the displaced pixels farther than one pixel from the current cell edges, about (4.6 − 1.5) / 4.6 ≈
0.65 of the changed energy at peak frames, and the gate takes the maximum over frames; the synthetic case fixes the number before the
GPU run. The round-2 design (orbit about pane A, uniform panes) moved pane A by about 0.1 px per frame and its interior not at all, so
its control could not fail (round-3 review M7). MetalFX temporal: a pane pixel has the depth and motion of the wall behind it; under
camera motion the scaler reprojects the pane with the wall's motion unless the mask makes it favour the current frame: the mask is
the only control Apple gives (research note B.1, B.4), 0.9 is unvalidated, hence the measured variants. What breaks it: the mask
written at the wrong size, a composite reading a stale accumulation target outside the control, a lag switch whose targets are not
ping-ponged (the composite would read a target nobody writes), ROI rectangles not frozen before the run.
Identity: scenes without blended materials: the F8.7 suite of benches 1 and 4 unchanged (same clips, same results within the suite's
own determinism); `tools/f16_exact.sh` cmp-identical; `visual_check` 0 px. Module: base.
Determinism: bit-reproducible per seed; the clip judgement is statistical only through the stochastic lighting of the opaque image
(declared; control self-test).
Cost: none at run time without the debug switches; with `lag`, two RGBA16F targets (16 MiB each at 1080p, debug only). GPU time of
the ticket: about 75 min (control seeds 8 × 240 frames, candidate, lag clip, the fog group with its own 8 control seeds, three F8.7
benches × clips), on AC, one
GPU process, battery pauses between groups.
Commands (the tools take the lock; command lines checked against `src/core/launch_options.cpp`, R19: `clip-blend-orbit` uses `--rt on`
with every RT-only flag, `:1364`, `:1371-1372`, and reflections on, so the environment rule `:1391` does not apply; `lag` is refused
only with `--transparency off` or without `--render-path visibility` (03), neither applies; the `clip-pane` variants use no F10+ flag,
so `--upscaler temporal` is accepted, `:1360`; `--reference-scale 4` only with native reconstruction, `:1295`; `--material-scenario`
with `--bench 2`, `:1386`; no F14 camera control is passed, so the bench's scripted camera is allowed, `src/app/engine.cpp:1469-1471`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU; includes the synthetic lag case
  and the camera / ROI doctest)
- `python3 -I tools/f16_clip_check.py --run --group control --control-seeds 8 --out build/f16-clip` (8 × 240 frames, about 15 min GPU,
  resumable), then `--run --group blend --out build/f16-clip` (candidate + `lag=1`, about 4 min), `--evaluate --out build/f16-clip`
  (CPU); the fog rerun after 17: the group `blend-fog` (registered by this ticket in the same `CLIP_GROUPS` entry: the case
  `clip-blend-orbit@fog` = the same flags plus `--atmosphere on --atmo-freeze-clock --fog on --clouds off`, with its own control
  seeds), `--run --group blend-fog --control-seeds 8 --out build/f16-clip-fog` then `--evaluate` (about 19 min)
- `python3 tools/f7_f8_check.py --quality-only --out build/f7f8-f16` (three benches × their clips of 480 frames, about 25 min GPU)
- the `lag` switch under the graph flags: `python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2
  --material-scenario clip-blend-orbit --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
  --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --post --upscaler native --transparency on
  --debug-transparency-corrupt lag --resolution 1280x720 --frames 16 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing
  --pipeline-sync --debug-async-compute` (and once with `--debug-graph-transients`; seconds each)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t20b` and `cmp` against `build/f16-baseline/exact`
  (≈2 min).
Timebox and fallback: one day including the variants. If no `reactiveLimit` in {0.9, 1.0} passes, the result is recorded and the MetalFX
temporal mode is declared "blended surfaces may ghost under camera motion" only by an owner decision (item B2), never by this ticket.
If the native candidate fails a gate on `pane-a`, the failing metric and frames are reported (the opaque image behind the pane is
checked first against the same control); no threshold moves and the camera path is not changed after the control has been run.
Out of this ticket: the reactive rule itself (20a); the raster-glass half of the orbit clip (26b, directive S11; it reuses this
ticket's camera script and `lag` switch); the particle clip and its `reseed` control (35b, S11); the decal clip (42); the clip tool's
skeleton (04); motion vectors for transparents (declared: none); the rough-glass history of F15 (owner C4).

Note: ticket 04's reserved key `clip-blend-orbit` is used as named; the F8.7 entry `clip-pane` is new (added by this ticket to
`tools/f7_f8_check.py`).

Round 1 changes: N4 / closure M6 (the clip tool is 04's; this ticket only adds its group: the 20 <-> 42 cycle is gone, "Blocks 21, 35,
42" removed), m4 (the pane clip's negative control is decision 04's one-frame lag; the former proposed addition 1 is removed), N10
(the MetalFX temporal clip uses unlit panes), M2/A6 (no reference to ticket 21), the PSNR question resolved as the suite's existing
rule (reported), N2 (no forced-Apple9 converged control: N/A with the reason), split from 20 (part b), N17 (01a/01b, 04).

## Round 2 changes

- M2 / R1: `reactive-limit-1` is 03's round-2 value (index 12); Proposed addition 1
  deleted; the constant and field names are 02's.
- R19: command lines checked against the launcher (clip, F8.7 variants, forced Apple9).
- R7 / R20: runtime activation column points to 22's final-pipeline presence.

## Round 3 changes

- OIT review M7 / directive S8: the `lag` control acts on a textured pane that moves across the image: pane A carries a 17 px checker
  and the orbit is centred on the back wall (C = (0, 1.2, −3), radius 7.5 m, period 2 s), so A moves up to 4.6 px per frame while what
  it shows barely moves; the ROIs are fixed rectangles (the metric's only ROI form) that contain the panes' interiors; the expected
  ghost of the control is computed on a synthetic sequence in `tools/test_f16_clip_check.py` before any GPU run.
- OIT review m16: the `lag` switch ping-pongs two persistent targets (the pass writes one, the composite reads the one written the
  previous frame, both cleared to the identity at allocation); `src/testbench/transparency_validation.{h,cpp}` with the two rigs, the
  checker texture and the scripted camera (`TestBench::scriptedCamera`) is listed in "Contracts touched".
- Directive S11 / glass review M1, M2: this ticket owns only the blended-pane clip; the raster-glass half is 26b's (which reuses the
  camera script and the `lag` switch: Blocks 26b, matching 26b's Blocked-by line), the particle clip and `reseed` are 35b's.
- OIT review m14: `visual_check` runs four times. Directive S9: "scenes without the feature" adds `tools/f16_exact.sh`.
- Directive S13: Blocks line = 26b, 45, 46 (the reverse of the Blocked-by lines).
