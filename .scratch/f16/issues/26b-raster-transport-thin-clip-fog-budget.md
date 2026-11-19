# 26b: Raster transport, thin-walled: orbit clip, fog measurement, budget run and published F15 runs
Roadmap: F16.2 (and F8.7, `docs/ROADMAP.md:458`)   Blocked by: 26 — the shaded raster glass (the `shadeSurface` edit, the raster row and   Blocks: 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
its fog call, the pyramid serving rule) whose temporal behaviour, fogged image and cost are measured here; 20b — the `lag` control
(`--debug-transparency-corrupt lag`: the composite reads the previous frame's accumulation target, which also holds the raster-glass rows)
implemented there, and the `blend` clip group whose configuration and judge this group copies; 04 — `tools/f16_clip_check.py` (plan / run /
evaluate, GPU lock, converged control, registry of clip groups, N4), `tools/f16_check.py` with the report-only key class (`"gated":
False`), the bench class; 25b — the `@fog` suffix (R11 arguments plus fog, directive S12), the `ras-thin-smooth` rig and the budget rig
`ras-budget-pane` with its `/bg=1` twin; 24 — `tools/f15_check.py --engine-arg` (R14) for the published runs; 01a — GPU lock, band tool;
01b — baselines (`build/reference-f16-base`)   Blocks: 46 (row 20: the raster-glass clip group)
Status: ready (round 3 corrected). Created in round 3 by splitting ticket 26 (directive S14, review m12) and assigning it the raster-glass
half of decision 04's orbit clip (directive S11, review M1); no engine code, about one agent-day of which most is GPU time.

Objective: a thin raster-transport glass passes the F13.6 thresholds under a camera orbit in the native lit path (`clip-glass-orbit`, the
raster-glass half of decision 04 item 5, against the converged control) while the one-frame lag of the transparent composite fails them;
the fogged raster glass is measured and published (directive S12, not gated); the decision-13 raster-glass budget is measured
provisionally; the F15 transmission keys are published on the raster transport.

Contracts touched (no shader, struct, constant, pipeline descriptor or graph change):
- `tools/f16_clip_check.py` (ticket 04, N4): this ticket adds the group `glass` — the candidate clip `clip-glass-orbit`, its negative
  control `clip-glass-orbit/lag=1` (`--debug-transparency-corrupt lag`, 03 index 10, implemented by 20b), and the control seeds (`--group
  control --control-seeds N`) — with the ROI below; metrics `tools/temporal_light_metrics.py` (`analyse_clips`); thresholds imported from
  `tools/f13_f14_check.py:28-29` by the tool, never copied by hand. 04's registry declares the group owners 20b, 26b, 35b, 42.
- Validation bench (ticket 04's class): rig `clip-glass-orbit` (doctest of name and constants against the runner).
- `tools/f16_check.py`: key `ras-thin-smooth@fog` of the report-only class (`"gated": False`, selected with `--report-only`; captured,
  evaluated and published, never asserted), `pending: "17"` until ticket 17's fog bindings are merged (the raster row's fog call is written
  by whichever of 17 / 26 lands second).
- Consumers: the F8.7 motion-quality suite (decision 04 comments: the three clips join it), ticket 46 row 20, ticket 45 (budget row).

Fixtures:
- `clip-glass-orbit` (native lit; the raster-glass half of decision 04's first clip, the blended-pane half being 20b's `clip-blend-orbit`):
  20a's `pane-room` geometry and lights without panes A and B (floor y = 0, 16×16 m, procedural albedo checker 0.3 / 0.7 with 1 m checks;
  back wall z = −3, 16×6 m, roughness 0.8 — here with a 0.25 m albedo checker 0.3 / 0.7 so that the refracted image has edges every
  ~24 px; sun irradiance 3.0 towards normalize(0.4, 0.7, 0.6); point light (−2, 2.5, 2), intensity 20, range 12) plus one thin glass pane
  G: unit plane 2 × 1.5 m centred (0, 1.2, 0) facing +z (pane A's placement), double-sided, thickness 0, transmission 1, ior 1.5, roughness
  0.2 (level of detail 1.72, so the pyramid filter is in the clip), base colour texture = 20b's pane-A checker literal (cells of about 17 px
  at the clip's mean distance), metallic 0, alphaMode OPAQUE (routed by `--transmission raster`). Camera, frames and flags of
  `clip-blend-orbit` (20b): 20b's clip camera script verbatim (orbit centred on the back wall at (0, 1.2, −3), radius 7.5 m, azimuth
  12° · sin(2π t / 2 s)), 240 frames, 1280×720, fixed timestep 1/60, seed 1; `--rt on --shadows rt --lighting restir --gi ddgi
  --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --post --upscaler native --transmission raster`;
  candidate `--lighting-seed 1`; control: per-frame mean of N seeds 1000 + k with the A / B self-test (one third of each gate, else exit 5
  "control not converged"). ROI declared before any run: one fixed rectangle per ROI for the whole clip (the metric accepts rectangles only,
  `tools/temporal_light_metrics.py:69-77`), computed by the runner's plan step as the intersection of pane G's projections over the 240
  frames minus a 2-pixel band (interior included).
- `ras-thin-smooth@fog` (report-only): 25b's `ras-thin-smooth` with 25b's common (R11) arguments plus 25b's `@fog` suffix `--atmosphere on
  --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous --volume-oracle <dir> --debug-lighting 1`.
- budget: 25b's `ras-budget-pane` and `ras-budget-pane/bg=1` (1920×1080).

F16 path matrix:
- meshlet: the clip and the fog run (mesh path). indexed overflow: N/A — the clip judges the reconstruction contract, which does not depend
  on the geometry path (26 gates the overflow path with RAS-1).
- forced Apple9: N/A for the clip (the forced preset changes ReSTIR / DDGI and the denoiser, N2: no forced-Apple9 converged control exists,
  20b's rule); the fog run: N/A (a report-only measurement without a reference; 26 gates the forced-Apple9 raster path with RAS-1).
- `--rt on/off`: the clip runs with `--rt on` (every RT-only flag with it: `src/core/launch_options.cpp:1364,1371-1373`); the fog run at
  `--rt off` (25b's arguments).
- reconstruction: native = `clip-glass-orbit` (decision 04 item 2: no history after the composite; the clip proves it for raster glass).
  MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (N10; the clip's lighting flags are refused with the temporal
  upscaler, `:1332-1333,1360`). MetalFX denoised: N/A — `--transmission raster` is refused there (A6).
- fog / atmosphere / clouds: `ras-thin-smooth@fog`, measured and reported (directive S12); `clip-glass-orbit` once more with `--atmosphere
  on --fog on` after 17 (reported).
- mirrored instances: N/A (26's `@mirrored` key). runtime activation: N/A (26 re-runs 24's `route-toggle`).
- partial render: N/A. async-compute and graph-transients: N/A for clips (26 runs both flags on RAS-1).
- scenes without the feature: no engine code changes here; the F8.7 suite states of benches 1 and 4 unchanged (`tools/f7_f8_check.py
  --quality-only`, 20b's run, not repeated).

Reference: `clip-glass-orbit`: the converged control of the same configuration (decision 04 item 5; the judge of F15 ticket 13), its own
noise bounded by the self-test; band 2 pixels around the pane's edges. `ras-thin-smooth@fog`: none (directive S12: no reference models a
raster row with fog — a `--fog on` run creates the atmosphere module, `src/app/engine.cpp:370-371`, which inserts the physical sun,
`:1516-1520`, and owns the declared environment, `:96`, so the run has an analytic light and an environment other than the rig's 0.5,
which ticket 25's tool refuses; ticket 17's FOG-1 reference models unlit constant-colour panes only).

Gates (decision 12 "Temporal", frozen, copied verbatim: F13.6 thresholds unchanged, `tools/f13_f14_check.py:28-29`):
- [ ] `clip-glass-orbit`, ROI pane G: linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25,
      recovery <= 4 frames — negative control (decision 04 item 5, applied to the raster row): a one-frame lag of the transparent composite
      (`--debug-transparency-corrupt lag`); expected: ghost fraction above 0.25 while the camera moves (the composite shows the glass row of
      the previous frame: its silhouette and its signed refraction term `T_rgb · bgR − t_l · bg0` of frame n − 1 over the image of frame n,
      i.e. the pane's own checker and the back-wall checker seen through it displaced by the per-frame motion, up to about 4.6 px per frame
      with 20b's camera, against 17 px cells); must exceed the ghost bound; the expected ghost value is computed first on a synthetic
      sequence in `tools/test_f16_clip_check.py` (20b's method), before any GPU run. If it does not, the rig is redesigned (finer checker behind the glass)
      before the candidate is judged, never the threshold.
Ticket acceptance:
- [ ] `ras-thin-smooth@fog` measured and published (report-only, never asserted): HDR and 8-bit images; per-pane mean and p99 of the HDR
      glass pixels beside the same statistics of the unfogged `ras-thin-smooth@model` capture; the run's declared environment and sun read
      from the report; 0 validation messages, `fallbackDraws == 0`, no non-finite and no negative pixel (the composite clamp); the support
      table declares the fogged raster row (03's id `refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter`, and the S12
      declaration "raster glass under fog: measured, not validated" — name requested from 03).
- [ ] the budget of decision 13 "Raster glass fixture (one pane, 50 % of the screen, with pyramid) <= 1.6 ms": GPU p50 of
      `ras-budget-pane` against `ras-budget-pane/bg=1` at 1920×1080 in the rotation of `tools/f16_band.py` (R24: the `/bg` twin as A arm, no
      debug check in either arm), measured with legacy lighting and re-measured by ticket 45 in the full lighting configuration
      (provisional per-ticket measurement; a miss is reported to 45).
- [ ] published, not gated: the F15 keys `transmission-thin-volume`, `transmission-thin-rough`, `transmission-roughness-ior`,
      `transmission-glass-behind-glass` run with `--engine-arg=--transmission --engine-arg=raster` (R14, 24's option) in their own RT
      configuration (`--rt on --reflections rt`, `tools/f15_check.py:764-808`; adding `--rt off` would be refused, `launch_options.cpp:1364`)
      against their Mitsuba references: per-object mean and p95 in the handoff.
- [ ] clip control noise: the A / B self-test of the control seeds passes before the candidate is judged.

Feasibility: native: the raster glass is a deterministic function of the frame — one pyramid sample of the current frame's opaque image and
the reflective lobes of `shadeSurface` (ticket 26) — so in the pane ROI the candidate's error against the control is `T_rgb` times the
pyramid-filtered error of the opaque image behind it plus the reflection term's error; the opaque image passes F13.6 on the F13 corpus
(20b's argument) and the level-1.72 pyramid sample averages its noise over about 3 × 3 pixels, so the glass ROI is at most as noisy as the
opaque ROI behind it. The lag control moves the refracted image by the per-frame camera displacement, which the ghost metric detects. What
breaks it: a pyramid built from a stale opaque image (a persistent import read before it is rewritten), a reflection term with its own
history.
Identity: no engine code changes (0 px everywhere by construction; the rig is a new bench entry). Determinism: the clip judgement is
statistical only through the stochastic opaque image (declared; control self-test); the fog run is bit-reproducible.
Cost: none at run time. GPU time of the ticket: about 60 min (control seeds 8 × 240 frames, candidate and lag clips, the fog run, the budget rotation ~25 min, the published F15 keys ~10 min), on AC, one GPU process, battery pauses between groups.
Commands (the tools take the GPU lock themselves; command lines checked against `src/core/launch_options.cpp`, R19: the clip uses `--rt
on` with every RT-only flag, `:1364`, `:1371-1373`, and reflections on, so `:1391` does not apply; `--transmission raster` is accepted with
the visibility path and without `--lighting-denoise metalfx` (03's refusals); the fog run: `--fog-homogeneous` with `--fog on` and
`--volume-oracle` (`:1342`), the oracle with F14 and `--debug-lighting` (`:1341`), `--debug-lighting` with a lighting option (`:1433`),
`--atmo-freeze-clock` with F14 (`:1344`), `--lighting-denoise custom` with the environment-0.5 rig (`:1391`)):
- `python3 -I tools/f16_clip_check.py --run --group control --control-seeds 8 --out build/f16-clip` (the `glass` group's seeds, about 15
  min GPU, resumable), then `--run --group glass --out build/f16-clip` (candidate + lag, about 4 min), `--evaluate --out build/f16-clip`.
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --report-only --only ras-thin-smooth@fog
  --out build/f16-check/t26b` (under 1 min GPU).
- budget: `python3 -I tools/f16_band.py run --out build/f16-band/t26-glass --arm a=build/release/phosphor --arm b=build/release/phosphor`
  with 01a's arm extra arguments (A: `ras-budget-pane/bg=1`, B: `ras-budget-pane`, both 1920×1080 `--frames 256 --warmup 128
  --gpu-timing-serial --no-vsync`, no capture, no debug flag; quiet window, AC power, display on).
- published: `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  transmission-thin-volume --only transmission-thin-rough --only transmission-roughness-ior --only transmission-glass-behind-glass
  --engine-arg=--transmission --engine-arg=raster --out build/f15-raster-t26` (about 10 min GPU, Mitsuba references from the F15 cache).
Battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.
Timebox and fallback: 1 day. If the candidate clip fails while the lag control exceeds, the raster glass has a temporal defect: the ticket
is partial and the defect goes back to 26 (never a threshold change).
Out of this ticket: the shading itself and RAS-1 / RAS-2 (26); the blended-pane clip and the `lag` implementation (20b); the particle clip
(35b); the decal clip (42); a fog reference for raster rows (none in F16: declared, S12); final budgets (45).

Effect on existing checks: none — no engine code; `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` and Sponza D2 are not
touched (the published F15 runs use `--engine-arg` and leave the default plan unchanged, 24's tests).

## Proposed additions (for the planner)
- (Ticket 04 already declares the clip groups 20b, 26b, 35b, 42 in round 3: nothing to add there.)
- Ticket 20b: its Blocks line "26 (adds the raster-glass ROI to `clip-blend-orbit`)" becomes "26b (group `glass`, `clip-glass-orbit`, same
  configuration and judge)".
- Ticket 46: row 20 runs the groups `blend` (20b), `glass` (26b), `particles` (35b) and the decal group (42).
- Ticket 03: a support id for directive S12, e.g. `raster_transport_under_fog_measured_not_validated` in the `rasterTransport` entry
  (verified here).

## Round 3 changes
- New file (directive S14 split of 26, review m12). Review M1 / directive S11: the raster-glass half of decision 04's orbit clip is owned
  here (`clip-glass-orbit`, native lit configuration of `clip-blend-orbit`, the judge and control-noise rule of 04, 20b's `lag` control
  applied to the raster row, a group `glass` in `tools/f16_clip_check.py`, row 20 of 46 requested). Review M3 / directive S12: the fogged
  raster glass is measured and reported on 25b's `@fog` suffix with R11 arguments the launcher accepts; no gate. The budget run and the
  published F15 raster runs moved here from 26.

## Round 3 late additions (planner)

- Camera: 26b's glass clip uses 20b's clip camera script verbatim (orbit centred on the back wall at (0, 1.2, −3), radius 7.5 m,
  12°·sin(2πt / 2 s)); the raster pane carries the checker texture so the `lag` control moves its interior by up to about 4.6 px per frame
  (20b's computed expectation applies; 20b's argument, not the round-2 "about 3 px").

## Round 4 changes (planner, targeted review)

- M1: fixture and gate rewritten from 20b's camera and pane-A checker; fixed-rectangle ROI; synthetic lag expectation. m7: `--volume-oracle` takes an output directory (`src/core/launch_options.cpp:721`).
