# 20b: Reconstruction contract (part b): the blended-pane clips and the F8.7 suite (temporal gates)
Roadmap: F16.1 (and F8.7, `docs/ROADMAP.md:458`)   Blocked by: 04 — `tools/f16_clip_check.py` (plan / run / evaluate, GPU lock, converged control, N4), to which this ticket adds its group; 14a — a lit blended pane for the native clip; 20a — the reactive rule the MetalFX temporal clip judges; 09a — the composite (the `lag` control acts in it); 03 — `--debug-transparency-corrupt lag`, `reactive-off` and `reactive-limit-1` (03's round-2 value, index 12; refused without `--upscaler temporal`); 02 — `GPUTransparencyParams::reactiveLimit`, `TRANSPARENCY_PARAM_REACTIVE`, `TRANSPARENCY_REACTIVE_LIMIT` (R1); 01a — GPU lock; 01b — baselines (`build/reference-f16-base`, forced-Apple9 baselines)   Blocks: 26 (adds the raster-glass ROI to `clip-blend-orbit`), 46
Status: ready (round 2 corrected). Second of two files split from ticket 20; about one agent-day, most of it GPU time.

Objective: a blended pane passes the F13.6 thresholds under a camera orbit in the native lit path (`clip-blend-orbit`, decision 04
item 5, against the converged control) and in the MetalFX temporal path (`clip-pane-temporal`, unlit panes, N10), and both clips are
part of the F8.7 motion-quality suite.

Contracts touched:
- `tools/f16_clip_check.py` (ticket 04, N4): this ticket adds the group `blend` (the candidate clip, its negative control and the
  control seeds `--group control --control-seeds N`) with the ROIs below; metrics `tools/temporal_light_metrics.py` (`analyse_clips`,
  `:127`); thresholds imported from `tools/f13_f14_check.py:28-29` by the tool, never copied by hand. No other edit of the tool.
- `tools/f7_f8_check.py:116-141` (the `--quality` loop over benches 1 and 4): a third entry, the Transparency bench scenario
  `clip-pane` (`--bench 2 --material-scenario clip-pane`, scene procedural) with the variants reference (`--upscaler native
  --reference-scale 4`), control (`--upscaler temporal --render-scale .75 --debug-upscaler-reset`) and temporal (`--upscaler temporal
  --render-scale .75`), 480 frames at 320×180, `--temporal-script`, cuts (119, 239, 359), `tools/testdata/temporal_thresholds.json`
  unchanged, negative `lag=3`; the adaptive and tile variants are not added for this bench (they exercise opaque resolve variants,
  covered by benches 1 and 4).
- Negative control of decision 04 for the pane clip: `--debug-transparency-corrupt lag` (03): the composite reads the previous frame's
  accumulation target (a one-frame lag of the transparent composite): the module keeps the target of frame n − 1 (one persistent
  RGBA16F target at the render size, allocated only with the switch, through `context.memory()`), graph import without
  `ImportPerFrame` (its first access waits for the previous frame), bound at 02's `TF_COMPOSITE_ACC` in place of the current
  target (no new slot).
- Measured variants of B2 (decision 04: the value is validated by the clip, not assumed): `--debug-transparency-corrupt reactive-off`
  (mask not raised) and `reactive-limit-1` (`reactiveLimit` 1.0 instead of `TRANSPARENCY_REACTIVE_LIMIT`); both are 03's values
  (`reactive-limit-1`: 03's round-2 value, refused without `--upscaler temporal`; the clip runs with it).
- No shader, pipeline descriptor or graph change outside the debug switch above.

F16 path matrix:
- meshlet: both clips. indexed overflow: N/A — the reconstruction contract does not depend on the geometry path (20a checks the mask
  under forced overflow).
- forced Apple9: `clip-pane-temporal` (60 frames, reported) with `--force-family apple9 --pipeline-sync`; `clip-blend-orbit` N/A under
  forced Apple9 (the forced preset changes ReSTIR / DDGI and the denoiser, N2: no forced-Apple9 converged control exists).
- `--rt on/off`: `clip-blend-orbit` runs with `--rt on`; the MetalFX temporal clip runs without any lighting flag (`--rt off`).
- reconstruction: native = `clip-blend-orbit`; MetalFX temporal + reactive mask = `clip-pane-temporal`; MetalFX denoised: excluded (B3,
  A6; 20a tests the reactive-1 rule).
- fog / atmosphere / clouds: `clip-blend-orbit` once more with `--atmosphere on --fog on` after 17 (regression, same gates, reported
  if 17 is not merged).
- mirrored instances: N/A. runtime activation: 22 (R7: presence only with final pipelines; no clip covers it).
- partial render: N/A. async-compute and graph-transients: N/A for clips (20a covers them on the mask).
- scenes without the feature: `tools/f7_f8_check.py --quality` states of benches 1 and 4 unchanged.

Fixtures (bench of 04; seed 1, fixed timestep 1/60; 20a's `pane-room` rig):
- `clip-blend-orbit` (native lit): panes A and B **lit** (base (0.2, 0.5, 0.9) alpha 0.5 roughness 0.3 metallic 0 single-sided; base
  (0.9, 0.4, 0.1) alpha 0.8 double-sided; same placement as 20a); camera on a circle of radius 4.5 m at height 1.6 m about
  (0, 1.2, 0), azimuth 12° · sin(2π t / 4 s), 240 frames, 1280×720; flags `--rt on --shadows rt --lighting restir --gi ddgi --gi-grid
  16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --post --upscaler native`; candidate `--lighting-seed 1`;
  control: per-frame mean of N seeds 1000 + k with the A / B self-test (one third of each gate, else exit 5 "control not converged").
  ROIs declared before any run: the projections of panes A and B per frame minus a 2-pixel band.
- `clip-pane` (MetalFX temporal, F8.7 entry): 20a's `pane-room` with **unlit** panes (N10), default camera = the static camera of 20a,
  `--temporal-script` (`src/app/engine.cpp:1430-1470`), 480 frames at 320×180, no lighting flag.

Reference: `clip-blend-orbit`: the converged control of the same configuration (decision 04 item 5; the judge of F15 ticket 13); its
own noise bounded by the self-test. `clip-pane`: the 4× supersampled native clip, as every F8.7 clip. Band: 2 pixels around pane
edges.

Gates (decision 12 "Temporal", frozen, copied verbatim: F13.6 thresholds unchanged, `tools/f13_f14_check.py:28-29`):
- [ ] `clip-blend-orbit`, per ROI: linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25,
      recovery <= 4 frames — negative control (decision 04 item 5): the pane clip with a one-frame lag of the transparent composite
      (`--debug-transparency-corrupt lag`); expected: ghost fraction above 0.25 while the camera moves (the composite shows the panes at
      the previous frame's position); must exceed the ghost bound.
- [ ] `clip-pane-temporal` through `temporal_check.measure` with the same five thresholds (identical values in
      `tools/testdata/temporal_thresholds.json:6-10`) — negative control of the suite: `lag=3` must fail.
Ticket acceptance:
- [ ] `clip-pane-temporal` with `reactive-off` and with `reactive-limit-1`: measured and reported beside the gated run (decision 04).
      If the gated run fails, the ticket is partial and item B2 goes back to the owner; no threshold moves.
- [ ] The suite's other thresholds file entries (its PSNR floor, `temporal_thresholds.json:5`) are evaluated by `measure` as for every
      F8.7 clip and reported.

Feasibility: native: the composite is a deterministic function of the frame, so in a pane ROI the candidate's error against the
control is `(1 − a)` times the error of the opaque image behind it, which passes F13.6 on the F13 corpus; the pane adds no history of
its own. The `lag` control moves the pane image by the per-frame camera displacement (peak angular rate 12° · 2π / 4 s = 18.8 °/s, i.e.
0.31° and about 25 mm per frame at 4.5 m, about 3 px at 1280×720), which the ghost metric of F13.6 detects. MetalFX temporal: a pane pixel has the
depth and motion of the wall behind it; under camera motion the scaler reprojects the pane with the wall's motion unless the mask
makes it favour the current frame: the mask is the only control Apple gives (research note B.1, B.4), 0.9 is unvalidated, hence the
measured variants. What breaks it: the mask written at the wrong size, a composite reading a stale accumulation target outside the
control, a pane ROI that includes the edge band.
Identity: scenes without blended materials: the F8.7 suite of benches 1 and 4 unchanged (same clips, same results within the suite's
own determinism); `visual_check` 0 px. Module: base.
Determinism: bit-reproducible per seed; the clip judgement is statistical only through the stochastic lighting of the opaque image
(declared; control self-test).
Cost: none at run time without the debug switches. GPU time of the ticket: about 50 min (control seeds 8 × 240 frames, candidate,
control, three F8.7 benches × clips), on AC, one GPU process, battery pauses between groups.
Commands (the tools take the lock; command lines checked against `src/core/launch_options.cpp`, R19: `clip-blend-orbit` uses `--rt on`
with every RT-only flag, `:1364`, `:1371-1372`, and reflections on, so the environment rule `:1391` does not apply; the `clip-pane`
variants use no F10+ flag, so `--upscaler temporal` is accepted, `:1360`; `--reference-scale 4` only with native reconstruction,
`:1295`; `--material-scenario` with `--bench 2`, `:1386`):
- `python3 -I tools/f16_clip_check.py --run --group control --control-seeds 8 --out build/f16-clip` (8 × 240 frames, about 15 min GPU,
  resumable), then `--run --group blend --out build/f16-clip` (candidate + negative, about 4 min), `--evaluate --out build/f16-clip`
  (CPU)
- `python3 tools/f7_f8_check.py --quality-only --out build/f7f8-f16` (three benches × their clips of 480 frames, about 25 min GPU)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (3 min).
Timebox and fallback: one day including the variants. If no `reactiveLimit` in {0.9, 1.0} passes, the result is recorded and the MetalFX
temporal mode is declared "blended surfaces may ghost under camera motion" only by an owner decision (item B2), never by this ticket.
Out of this ticket: the reactive rule itself (20a); the raster-glass half of the orbit clip (26); the particle clip (35b); the decal clip
(42); the clip tool's skeleton (04); motion vectors for transparents (declared: none); the rough-glass history of F15 (owner C4).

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
