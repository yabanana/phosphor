# Report of brief 35b1 (runner side of ticket 35b: the PAR-6 / PAR-7 keys and backend, the reference's fog and soft fade, the particle clip group)

Status: written (ready script GREEN at ab809785d9, first full run, no tidy or lint finding). Nothing was run on a GPU; no renderer, no `phosphor`, no
`*_check.sh`, no `--run` of any runner. Branch `f16/35b1`, base 7b99b2ea.

## Commits
- b207800e step 1, red: the three test files complete (`tools/test_f16_particle_media_check.py`, `tools/test_f16_clip_particles.py`, additions of
  `tools/test_f16_particles_reference.py`), `tests/f16/35b1.cmake`, inert stubs (`tools/f16_keys/35b.py` with empty KEYS / ACTIVATES,
  `tools/f16_particle_media_check.py` exiting 3, the new reference functions raising `NotImplementedError` without a changed existing line,
  `particles_groups()` returning `{}` inside the clip tool's new section). `--red`: "recorded 3 failing tests at b207800e48".
- 16df3dc7 step 2: items 1, 2, 4, 5 and line 72 of `tools/test_f16_clip_check.py` (04's two rows, the key module, the reference, the clip section).
- ab809785 step 3: item 3 (`tools/f16_particle_media_check.{py,sh}`) and the key module without numeric literals.
- the report commit follows this file (the ready script ran at ab809785, not amended).

## Red failures
`build/f16-ready/red-35b1.json`: `f16_clip_particles_python`, `f16_particle_media_check_python`, `f16_particles_reference_python` (the third only
through the new cases of item 4: no existing case failed). Counts (ctest-release.log at b207800e): reference 131 tests, 44 errors; media backend 90
tests, 10 failures and 117 errors (subTests count separately); clip 29 tests, 3 failures and 23 errors. Three messages:
- `NotImplementedError: brief 35b1 step 2` at `tools/f16_particles_reference.py:754` (`floor_depth`, FloorDepth.test_a_camera_looking_straight_down_sees_the_height_everywhere)
- `AttributeError: module 'f16_particle_media_check' has no attribute 'RIGS'` (Commands.test_the_rig_table_names_every_key_row)
- `KeyError: 'particles'` (clip Commands.test_the_candidate_and_the_reseed_case) and `AttributeError: module 'f16_clip_check' has no attribute 'particles_rois'`

## Green counts
- Step 2 `ctest -R 'f16_clip_particles_python|f16_clip_check_python|f16_clip_blend_python|f16_clip_glass_python|f16_clip_decal_python|f16_particles_reference_python|f16_check_python'`:
  7 of 7 after one fix of my own test (below).
- Step 3 `ctest -R 'f16_.*python|f16_keys' -j 4`: 57 of 57 (`f16_particle_media_check_python` 13 s, `f16_clip_particles_python` 12 s,
  `f16_particles_reference_python` 1 s, `f16_clip_decal_python` / `blend` / `glass` / `check` / `clip_check` included).
- Test counts: media backend 90, clip group 29, reference 139 (131 ran in the red state because the setUpClass of `MediaJudges` raised, which skips
  its 8 tests).
- Ready script (full run) GREEN at ab809785d9; the 35B1 gates (TOOLS-ONLY, KEYS-ACTIVE, 04-ROWS) are part of it.

## Numbers the tests assert (typed from the ticket, the brief or the base; none produced by the code under test)
- Clip ROIs `"lit sheet"` `[282, 269, 716, 225]`, `"additive"` `[706, 256, 192, 128]` (brief item 5): the tool's output equals them exactly, no typed
  number was wrong; the canary band 3 gives `[283, 270, 714, 223]` / `[707, 257, 190, 126]` (the same projected bounds inset by 3).
- `fog_pixel` (0.3001, 1, +1, 1280) -> 832, (0.3001, 1, -1, 720) -> 251, clamps 1279 / 0 / 0 / 719, NaN -> 0; `T(0, 6 m)` 0.942 and `T(0, 36 m)` 0.698
  (ticket 35b, sigma 0.01 /m); soft factor 0 at the floor, 1 at 0.5 m above, 0.5 midway; pixel values 0.35 / 0.2 / 0.65 (alpha row), 0.45 / 0.35 / 0.65
  (additive row), 0.55 / 0.4 / 0.85 (additive with the term added), 0.55 and 0.85 (soft factor 0.5 and 1); the soft camera's centre-row floor depth
  6.324555320336759 (sqrt 40); reseed `params_words[43]` 5 / 0; process timeouts 120 / 200 / 30; budget 270.
- Identity pin `BASE_DIGESTS` (sha256 of image, masks and summary JSON of four base renders): read from the UNMODIFIED reference at the red commit (the
  first run printed the actual values, which I typed in); equal after the edits. Platform risk: a golden digest of float64 renders (see "Not sure of").

## Deviations and slips
1. Rule breach (no effect): while the first reference ctest run executed in the background I issued one placeholder background command (`echo waiting`).
   Nothing else was run during any wait.
2. A bug of my own test, fixed (not a weakened test): `MediaCommandLine.test_fog_renders...` compared the subcommand's image (it reads the float32 export
   files) with an image rendered from the float64 in-memory export; the expected image now uses `read_fog_export` of the stored files.
3. `particles_rois(width, height)` raises ValueError when no rectangle is left after the 2 px band (`particles_rois(8, 4)`), a rule I added (the brief
   gives no such refusal); the real size yields the typed rectangles and the reduced 160 x 90 size of the tests a valid pair.
4. Backend rules the brief does not type (chosen, each tested): (a) `transparency.deferred_draws` is judged (0) on the fog and reseed rigs, only
   recorded on the soft rigs (a soft scene holds its first frame); (b) the forced-overflow rig accepts return code 1 in the rig AND its background (the
   background keeps `--debug-meshlets 1 --debug-meshlets-corrupt count`, as 35b's doctest R6 builds it) through `overflow_run_problems`; (c) image rigs
   require the dump to be step 120 with 12 particles (RB4); (d) the additive acceptance's void rule is "no region of interest" because `kept_fraction`
   is relative to ALL covered pixels (an excluded subset would always be void): `par6_judge` / `par7_judge` take an extra optional `void` argument
   (`tools/f16_particles_reference.py:886`, `:892`; the brief's signature has none); (e) `soft-transparency-off` with another `particles.reason` is a
   gate failure (1), a bitwise difference too; (f) `soft-late-async` records `gpu_allocations` and does not judge it, `soft-late` judges 0; (g)
   TRANSPARENCY-ACTIVATION lines are recorded when present and not required; (h) `particles.effective` is not required on main runs (35a1's convention),
   only the clip key requires it; (i) `render --fog DIR --soft` together judges with PAR-6 (no extra refusal).
5. The clip group refuses no inherited `PHOSPHOR_DIAGNOSTIC_*` / `PHOSPHOR_METALFX_*` environment (the other groups do; the brief says only
   `"env": {}`).
6. `tools/test_f16_particle_media_check.py` imports its scene helpers (`media_dump`, `media_export`, `soft_dump`, `write_export_files`, `camera`,
   `SOFT_CAMERA`) from `tools/test_f16_particles_reference.py` (never copied: 26b's precedent for the blend helpers).
7. The reference module docstring's "Usage" lines are unchanged (outside item 4's list); the new options are documented in the new block and `_parser`.
8. Timebox: no condition fired; first full ready run green.

## Not sure of
- `tools/f16_particle_media_check.py:410` (`rig_process`): the soft rigs' `deferred_draws` is only recorded; if the engine reports a skipped draw of
  the JUDGED frame the image judge fails instead of the run being invalid. Likewise `:501` (`read_inputs`): the real soft dump at frame 120 must be step
  120 with 12 particles (RB4, 35b report "step 120, 12 particles"); a different step makes every soft key an invalid run.
- `tools/f16_particle_media_check.py:578` (additive): the engine judgement uses void = "empty region of interest" and the discrimination bound is PAR-6's
  threshold; the brief's "about 13 %" is printed, not asserted.
- `tools/f16_particles_reference.py:786` (`particle_fog`): the fog pixel is computed from the camera's basis in float64 without the jitter (the fog keys
  run native); the `fog-at-opaque` ray is the pixel-centre ray of the (offset, clamped) fog pixel, `+inf` (clamped to `far`) where it misses the plane.
- `tools/test_f16_particles_reference.py` `BASE_DIGESTS`: sha256 of float64 renders and of masks (`np.hypot` comparisons): bit-identical on this machine,
  possibly different on another libm / numpy build; a mismatch would show on the identity test only.
- Plan mode of `f16_check` for a script key prints its state line only; `tools/f16_check.py` is not edited.

## What needs the GPU (item 7, copied)
Every key on the device (PAR-6 and its `fog-at-opaque-depth` control, PAR-7 and `soft-fade-off`, `particles-fog@additive`'s two judgements, the path
matrix, both late keys, `transparency-off`, `reseed` with `params_words[43]` = 5 in its `pool-119.json`); that the engine's log, report, dump, PFM,
snapshot and fog-export forms are as brief 35b froze them; that a one-pixel / few-ulp difference of the GPU's fast-math fog pixel and soft factor stays
far below the bounds on the real fixtures (RB14); the control discrimination numbers on the real fixtures (the ticket's > 1 %; the additive check's
about 13 %); each process under its timeout and each invocation under 300 s (`process_seconds` in `summary.json` `facts`; `soft-late-async` up to 200 s);
the clip group's captures, its control self-test (one third of each gate), the candidate against the converged control, the `reseed` control exceeding
the flicker bound, the ROI rectangles against the real discs, the per-process time against RB6's 240 s and the disk peaks against RB6's figures; that
17b's `fog_lookup` matches the engine's `fogLookup` on a real export.

## Plan lines (tools/f16_check.py plan mode, `python3 -I tools/f16_check.py --out build/35b1-scratch/plan-1 --only <the fifteen keys>`; script and clip keys print their state line only)
```
# particles-fog: active (ticket 35b, gate PAR-6)
# particles-soft: active (ticket 35b, gate PAR-7)
# particles-fog@apple9: active (ticket 35b, gate PAR-6)
# particles-fog@rt-off: active (ticket 35b, gate PAR-6)
# particles-fog@additive: active (ticket 35b, gate None)
# particles-soft@overflow: active (ticket 35b, gate PAR-7)
# particles-soft@temporal: active (ticket 35b, gate PAR-7)
# particles-soft@apple9: active (ticket 35b, gate None)
# particles-soft@async: active (ticket 35b, gate None)
# particles-soft@transients: active (ticket 35b, gate None)
# particles-soft@transparency-off: active (ticket 35b, gate None)
# particles-soft-late: active (ticket 35b, gate None)
# particles-soft-late@async-compile: active (ticket 35b, gate None)
# particles-lit-sun@reseed: active (ticket 35b, gate None)
# clip-particles-light: active (ticket 35b, gate temporal)
NOT_EXECUTED: planned 15 keys, 8 of 40 gates pending
```

## Backend command lists (typed in `tools/test_f16_particle_media_check.py`: FOG_LINE, FOG_RT_OFF_LINE, FOG_BACKGROUND_LINE, SOFT_LINE, SOFT_BACKGROUND_LINE, SOFT_TRANSPARENCY_OFF_LINE, SOFT_LATE_LINE, SOFT_LATE_ASYNC_LINE, LIT_RESEED_LINE, LIT_TWIN_LINE; `O` = the key folder)
- `MEDIA(SCENE, F, C)`: `B --scene procedural --bench 2 --material-scenario SCENE --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames F --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on --particle-capacity 4096 --particle-sort on --debug-particles F --debug-particles-dump O/dump --capture-linear O/engine.pfm --capture-linear-frame C --capture-linear-signal hdr --export-reference O/snapshot --export-reference-frame C --report O/report.json`; a rig's tokens through `f16_check.replace_options` (in place, else right before `--capture-linear`), then its removed options with their values.
- `fog` (particles-fog, 120, 119): `--rt on --shadows rt --lighting brute` in place, then before `--capture-linear`: `--atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous --volume-oracle O/oracle --debug-lighting 1 --export-fog O/fog`.
- `fog-apple9` = fog + `--force-family apple9` (after `--export-fog`); `fog-rt-off` = fog with `--rt off --shadows off --lighting legacy`; `fog-additive` = the command of fog.
- `soft` (particles-soft, 121, 120; none); `soft-overflow` + `--debug-meshlets 1 --debug-meshlets-corrupt count`; `soft-apple9` + `--force-family apple9`; `soft-temporal` `--upscaler temporal` in place; `soft-async` + `--debug-async-compute`; `soft-transients` + `--debug-graph-transients`; `soft-transparency-off` `--transparency off` in place, removed `--debug-particles --debug-particles-dump`.
- `soft-late` (particles-soft/late=1, 56, 119): `--warmup 64 --debug-particles 1` in place, `--pipeline-sync` kept; `soft-late-async` (472, 599): `--warmup 128 --debug-particles 1` in place, `--pipeline-sync` removed.
- `lit-reseed` (particles-lit-sun, 120, 119): `--rt on --shadows rt --lighting restir --lighting-denoise custom` in place, then `--lighting-seed 1 --debug-particles-corrupt reseed` before `--capture-linear`; twin (`O/twin`): the same without `--debug-particles-corrupt reseed`.
- Backgrounds (`O/background`): the rig's command built under `O/background` (a fog background keeps `--export-fog O/background/fog` and `--volume-oracle O/background/oracle`) without `--particle-capacity --particle-sort --debug-particles --debug-particles-dump --debug-particles-corrupt --export-reference --export-reference-frame`, and `--particles off` right before `--capture-linear`.
- Twins of the 0-px rigs (`O/twin`): `soft`'s command.
- Clip (planned by `tools/f16_clip_check.py`, see below): `B --scene procedural --bench 2 --material-scenario particles-lit-sun/clip=1 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720 --frames 360 --warmup 0 --fixed-timestep --lighting-seed S --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on --particle-capacity 30 --capture-linear-sequence O/linear --capture-linear-signal hdr --report O/report.json [--debug-particles-corrupt reseed] --offscreen`.

## Clip group planned commands (`uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_clip_check.py --out build/35b1-scratch/clip-1 --only particles-seeds-0 --only particles-seeds-1 --only particles`)
10 cases of 3 groups, plan at `build/35b1-scratch/clip-1/plan.json`: `particles-control-0` ... `particles-control-7` with `--lighting-seed 1000` ... `1007` (blocks of four), `clip-particles-light` with `--lighting-seed 1`, `clip-particles-light-reseed` with `--lighting-seed 1 --debug-particles-corrupt reseed` before `--offscreen`; every folder `<out>/particles/<case>`, `"env": {}`.

## Frozen for 46 (battery)
- Runner key of every row: kind `script`, `tools/f16_particle_media_check.sh`, `zsh <script> BINARY <key dir> RIG` for the gate run, then one `zsh <script> BINARY <key dir>/control-<NAME> RIG --control NAME` per control of the key (`tools/f16_check.py:542-563`; a control invocation starts no renderer, requires `<key dir>/summary.json` of the gate run with `exit` 0 or 1 and `rig` equal, and the folder name `control-<NAME>`). Exits 0 gate met, 1 gate failed (for a control: the control fails the gate, as it must), 2 usage, 3 invalid; `summary.json` in OUTDIR for 0, 1, 3.
- Keys (name, gate, rig, controls): `particles-fog` (PAR-6, `fog`, `fog-at-opaque-depth`), `particles-soft` (PAR-7, `soft`, `soft-fade-off`), `particles-fog@apple9` (PAR-6, `fog-apple9`), `particles-fog@rt-off` (PAR-6, `fog-rt-off`), `particles-fog@additive` (None, `fog-additive`), `particles-soft@overflow` (PAR-7, `soft-overflow`), `particles-soft@temporal` (PAR-7, `soft-temporal`), `particles-soft@apple9` (None, `soft-apple9`), `particles-soft@async` (None, `soft-async`), `particles-soft@transients` (None, `soft-transients`), `particles-soft@transparency-off` (None, `soft-transparency-off`), `particles-soft-late` (None, `soft-late`), `particles-soft-late@async-compile` (None, `soft-late-async`), `particles-lit-sun@reseed` (None, `lit-reseed`); all owner 35b, scene None, gated True; the first two rows are 04's lines turned into script keys (RB1); `ACTIVATES = ["particles-fog", "particles-soft", "pending:temporal:35b", *KEYS]`.
- Clip key `clip-particles-light` (gate `temporal`, kind `particles-clip`, controls `["stale-clip", "reseed"]`, scene None, gated True): `KINDS = {"particles-clip": evaluate_particles_clip}`; it judges `<f16_check out>/clip-particles` (group folder `<out>/clip-particles/particles`); f16_check starts no process for it, so the three clip invocations run FIRST: `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_clip_check.py --run --only particles-seeds-0 --out <f16_check out>/clip-particles --timeout 240`, then `--only particles-seeds-1`, then `--only particles` (exits of a seed block 0 or 3 continue). The evaluator never raises (`pass` false + `invalid` true); validity: `control-state/state.json` A == B == 4 with the names `particles-control-0` ... `-7`, every case folder with `log.txt` (`fallback_draws` 0) and a readable `report.json` with `particles.effective` true, 360 `linear/frame-*.pfm` in the candidate and the reseed case.
- Clip tool names: `PARTICLES_GROUP` "particles", entries `particles-seeds-0` (seeds `particles-control-0..3`), `particles-seeds-1` (`4..7`), `particles` (candidate `clip-particles-light`, `control_seeds` 8, `frames` 360), `PARTICLES_RESEED_CASE` "clip-particles-light-reseed", ROIs `lit sheet` / `additive` (`PARTICLES_BAND` 2), `particles_rois()`, `particles_config()`, `particles_groups(width, height, frames)`; `tools/test_f16_clip_check.py:72` lists the three new names.
- Reference: `tools/f16_particles_reference.py render ... [--fog DIR] [--soft] [--control pool-order|fog-at-opaque|soft-off]` (`fog-at-opaque` needs `--fog`, `soft-off` needs `--soft`, else exit 2); functions `fog_tint`, `fog_pixel`, `particle_fog`, `floor_depth`, `soft_factor`, `par6_judge`, `par7_judge`, constants `FOG_BACKDROP_Z` -30.0, `FOG_CONTROL`, `SOFT_CONTROL`.
- Output folders under a key folder: `engine.log`, `report.json`, `engine.pfm`, `dump/`, `snapshot/`, `fog/` and `oracle/` (fog rigs, `oracle/frame-000119-view-0.json` recorded, its absence too), `background/` (same names, its own `fog/` and `oracle/`), `twin/` (0-px rigs, `lit-reseed`), `cli/` (late rigs), `summary.json`, `script-result.json` (runner), `control-<NAME>/summary.json`. `summary.json` fields: `rig`, `control`, `exit`, `returncode`, `background_returncode`, `reason`, `commands`, `check_frames`, `reference`, `judge`, `control_discrimination` (`p99`, `threshold`, `roi_pixels`), `deferred_draws`, `facts` (`process_seconds`, `oracle`, `export_frame`, `additive_discrimination`, `pixels_8bit`, `pixels_bitwise`, `reason`, `deferred_frames_total`, `gpu_allocations`, `graph_compiles` "not observable", `step`, `activation`, `params_word_43`, `engine_pixels_bitwise`).
- Printed before the verdicts (record them): `control discrimination: p99 X (bound 0.01) for <control>` in each control invocation (below the bound: invalid, "non-discriminating fixture: move the backdrop") and `additive discrimination: p99 X (bound 0.01)` in the additive row.

## Ready-script output
Red run (at b207800e48):
```
f16_ticket_ready: 01:20:40 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 01:21:22 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 01:21:48 ctest release
f16_ticket_ready: 01:27:43 ctest asan
f16_ticket_ready --red: recorded 3 failing tests at b207800e48
```
Green run (at ab809785d9):
```
f16_ticket_ready: 01:46:16 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 01:46:16 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 01:46:16 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 01:46:16 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 01:46:16 ctest release
f16_ticket_ready: 01:51:52 ctest asan
f16_ticket_ready: 01:57:45 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 35b1: GREEN at ab809785d9
```
