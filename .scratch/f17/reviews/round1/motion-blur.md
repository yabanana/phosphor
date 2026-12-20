# Round 1 — resolution note of the lane `motion-blur` (epic F17.3)

Tickets revised: 30, 31, 32, 33, 34, 35, 36, 37, 38. Ticket added: 35b. Written on 2026-12-13 against the worktree
`plan-f17`. Nothing was built or run except the linter and `python3` one-liners for arithmetic; every number in the tickets
quotes its command or is marked `open:`.

## 1. Assigned open items

- M1 — fixed in 35, 35b, 36, 37: ticket 35 is now the portable description of the six scenes only; the new ticket 35b
  replaces the six stub headers `src/testbench/post_scenes/mb-<name>.h` of ticket 08c (rule R5; each stub is in `owns` and
  `shares`), ticket 36 replaces `mb-transparent.h`; `SCENE(name)` of ticket 37 is `["--post-scene", name]`. Open part:
  ticket 08c does not exist yet, so the stub form is stated as a requirement (request 2.1) and step 1 of 35b stops when
  the stub cannot carry a `TestBench`.
- M2 — fixed in 34 (and 32): the stage reads `io.blocks->temporalParams` (rule R1); 0 is "history invalid"
  (`GPUMotionBlurFrame::temporalValid`, a zeroed 192-byte block is bound in that case).
- M3, E11 — fixed in 35b, 36, 37, 38: a reference key is ONE accumulated capture, `--frames (F+1)·n
  --capture-linear-frame (F+1)·n−1 --capture-linear-accumulate n` with F = 3, n = 64 → `--frames 256
  --capture-linear-frame 255 --capture-linear-accumulate 64` (`python3 -c "F,n=3,64;print((F+1)*n,(F+1)*n-1,n)"` →
  `256 255 64`). Ticket 37 builds the three numbers from two constants, a test checks them, and `evaluate_reference`
  requires the engine's log line `Linear HDR capture accumulated 64 frames ending at frame 255`. No key uses the output
  kind `sequence`; no `mean_of` over sub-frames is left.
- M4, E12 — fixed in 32, 33, 34: signals 26 and 27 are read from the view texture of the pass `Post debug view`
  (output-sized RGBA16Float, rule R3) that the stage adds for `f17EffectiveDebugView`; one raw encoding per view
  (`motionBlurViewValue`, ticket 32): `blur-vector` = (vector x, vector y, depth, 1), `blur-tiles` = (tile max x, tile max
  y, |neighbour max|, 1). The stage output never changes under a view.
- M5 — fixed in 32, 33: `GPUMotionBlurFrame { u32 corrupt, view, temporalValid, pad0; }` (16 bytes) lives in the maths
  header of ticket 32 and is filled by `motionBlurFrameBlock` of the rules header of ticket 33 (rule R2).
- M6 — fixed in 32, 34, 35, 38: no camera-only mode; object motion is measured on `mb-object` (static camera), camera
  motion on `mb-camera` (static world), both by MBL-2 (decision D10 as amended).
- M7 — fixed in 37, 38: `CST-38` is now gate `MBL-9` (keys `motion-blur-cost`, `motion-blur-cost-samples`, evaluators
  `evaluate_cost`, `evaluate_cost_rises`), one native 3840×2160 run of `mb-camera`; the preset rows of D17 stay with
  tickets 93 and 03c.
- M8, G9 — fixed in 30, 37: both import `fixture("motion-bars", w, h)` of `tools/f17_fixtures.py` (ticket 08d); the second
  implementation of `motion-bars` and its eight-point tie are removed. Rehearsal records have the six keys of rule R4.
- M9 — fixed in 35, 35b, 37: read in `src/core/launch_options.cpp` (the settled reference is refused without temporal
  upscaling); the paused key and gate MBL-S7 run with `--upscaler temporal`, the control of MBL-S7 is that refusal.
- M10 — open, decision: D09 as amended is quoted in 33 and 34 (tile side = maximum radius; spike S7 of ticket P09 measures
  `ceil(R/2)`); ticket 34 carries `needs: spike`. Closed by the record of S7; MBL-9 is measured again if the tile changes.
- M11 — fixed in 35b, 37, 38: every key states its bytes through `planned_bytes`: 11059200 per capture, 22118400 for a key
  with one control, 33177600 for `motion-blur-spin`; 26 capture keys, 36 runs, 398131200 bytes (0.37 GiB), 796262400 with
  the `@apple9` variants (command quoted in 37). A reference is one file. Request 2.8 gives ticket 95 the number.
- M12 — fixed in 36, 37, 38: `blur-sign` is the second device control of `motion-blur-spin` (gate MBL-3; the bar is at 48°
  on the capture frame, so the flipped vector crosses its path) with a CPU rehearsal on the layered scene `diagonal`;
  where motion is horizontal it is no control. Particles: declared only, stated in 36, 38 and in the support-table sentence;
  MBL-8 measures a transparent surface.
- M13 — partly fixed; the rest is verified on the device (section 3): frame index from 0 and the accumulate rule read in
  the source; MSL array decay has the precedent of `shaders/forward_surface.inc` and the probe `f17_32_msl_math`; the cut
  frame gets two neighbour keys (`motion-blur-cut-before`, `-after`); run-to-run determinism gets a probe (38 step 3).
- M14 — open, decision: tickets 30 and 32 name the weights and the constants 0.05 and 0.5 px as a proposal that P03 checks
  (D09 as amended). Closed by the research note of P03.
- M15 — open: closed by step 1 of ticket 38 (the rehearsal exits 1 with `64 sub-frames are not enough` or `margin below
  9`) and by the stop of its step 4 (threshold does not transfer to the device scene).

Corruption names of this lane for ticket 03a (all need `--motion-blur on`): `blur-scale`, `blur-sign`, `blur-stale`,
`blur-depth`, `blur-sky`. They are already in the revised list of 03a; no name is added or removed. The control
`motion-blur-off` of the cost key is the option `--motion-blur off`, not a corruption.

Contract update of the coordinator (rule R7): ticket 31 now states that sub-frame `i` of `n` samples the time
`(i + 0.5) / n` of the open interval, equal to its integer formula, and names tickets 09e and 09d as dependants. The gate
commands of ticket 38 are `{NPY} tools/f17_check.py run … --wait-lock` with the runner's `control` mode as control.

## 2. Requests to other lanes and contracts

1. **Ticket 08c (does not exist yet; the linter reports `blocked by unknown ticket '08c'` for 35b and 36, as for 47).**
   Text to hold: "Each scene has a stub header `src/testbench/post_scenes/<name>.h` with one declaration the fixture ticket
   keeps while it replaces the body. Through it a scene supplies a `TestBench`-derived object (or its hooks: setup, update,
   camera). The host calls the update hook on every frame, also when `dt == 0`. The host overrides neither the camera
   intrinsics nor the resolution and adds no entity and no light. A stub body contains the text `not implemented`."
   Fixture tickets of the `mb-*` scenes: **35b** (six scenes) and 36 (`mb-transparent`).
2. **Ticket 03a.** (a) Replace "fixture tickets 26, 28, 35, 36, 47" by "26, 28, 35b, 36, 47". (b) `--motion-blur-shutter`
   must parse without `--motion-blur on` (the reference keys pass it with `--post-reference shutter:64`, which row 21
   forbids to combine with `--motion-blur on`). (c) `--post-scene mb-*` must be accepted at `--resolution 3840x2160`
   (cost key) and with `--upscaler temporal --settled-reference 16` (paused key).
3. **Tickets 07, 07a.** Relied on as written: 3-argument factory, `PostFrameBlocks::temporalParams`, rule 10 (the stage adds
   `Post debug view`, `captureSource(26|27|kPostDebugViewQuery)`). No change asked.
4. **Ticket 07b.** The chain facts must be built as `historyValid = temporal.historyValid != 0`, `deltaTime =
   temporal.deltaTime`, and `temporalParams` filled on every frame that has the block; MBL-5 and MBL-6 test exactly this.
5. **Tickets 04, 06.** `GPUMotionBlurParams::tileSize` is in output pixels and equals `motionBlurTileSize` of ticket 33;
   default 12 samples, range 4…32 (the cost key uses 32).
6. **Ticket 09e.** Gate MBL-S6 (35b) and `evaluate_reference` (37) assume that a capture at the last frame of the run is
   drained (`Engine::finishBenchmark()` calls `drainFrameReadbacks()`) and that the capture frame index equals the
   presented frame number; 09e marks the second as `open:`.
7. **Ticket P08 (owner batch).** Add the entry "motion blur share of the 2.0 ms line of decision D16, in milliseconds";
   without it MBL-9 is recorded and not gated. Decision D08 (default: transparent surfaces and particles blurred with the
   opaque motion behind them) gates tickets 36 and 38.
8. **Tickets 91, 95.** 91 runs the `@apple9` variants of the keys of ticket 37 (the cost keys have none). 95 adds
   398131200 bytes (native) and the same again for the Apple9 variants to the disk need of the battery.
9. **`conventions.md`.** Rule R5 could name the ticket of each scene (35b, 36); nothing else asked.

## 3. Statements still unverified, and what verifies them

- The stub form of ticket 08c: step 1 of 35b and of 36 (stop), then gates MBL-S5 and MBL-S8.
- An accumulated capture that ends on the last frame of a run is written, and its log line names that frame: gate MBL-S6
  (35b), then every `-reference` key (38 step 4).
- History and motion valid on capture frame 3; the cut on frame 12; a held frame on frame 2 of the paused clip: gates MBL-2
  (control `blur-scale` must fail), MBL-5 with its neighbour keys, MBL-6, MBL-S7.
- Two runs of one argv give the same bits (MBL-4 (a), MBL-5, MBL-6 compare captures of different runs): the `same` probe
  of 38 step 3 on three `-input` keys; the temporal scaler of the paused key is the weakest case.
- The yaw sign of the sky evaluator against the scene: MBL-7 (the stop of 38 step 4 names the signature, 21.77 px).
- The MSL twin of the maths header, array arguments included: ctest `f17_32_msl_math`, `f17_34_msl_motion_blur`.
- The four motion blur passes are separate timed units: `evaluate_cost` fails with `mixes` otherwise (38 step 5).
- `blur-sign` fails on the real spin as on the layered scene `diagonal`: gate MBL-3.
- The value a mutant of the twin test prints (ticket 32, `open:` with its command) and the wall time of a reference key
  (ticket 37, `open:`; the timeout 900 s is a bound, not a measurement).
- Thresholds transfer from the layered CPU scenes to the device, and 64 sub-frames suffice: 38 steps 1 and 4.

## 4. Counts

- Tickets changed: 9 (30, 31, 32, 33, 34, 35, 36, 37, 38). Tickets added: 1 (35b).
- Gates: 17 (L2 smoke: MBL-S1…S4 in 34, MBL-S5…S7 in 35b, MBL-S8 in 36; L3: MBL-1…MBL-9 in 38). With `argv`,
  `expect_exit`, `control_argv` and `control_expect_exit`: 17. Without: 0.
- Thresholds still `open:`: 7 (MBL-1, MBL-2, MBL-3, MBL-4 (b), MBL-7, MBL-8 from the rehearsal records; MBL-9 from the
  owner). MBL-5, MBL-6 and MBL-4 (a) are exact counts.
- Linter (`python3 -I tools/phase_plan.py lint --anchors`): two problems name files of this lane, both `blocked by unknown
  ticket '08c'` (35b, 36); they disappear when the fixtures lane writes 08c. No other problem names a file of this lane.

## Review round 1 (independent review, closed 2026-12-13)
Supersedes the counts above. Findings: 4 blockers, 17 majors, 23 minors in `reviews/{30,31,32,33,34,35,35b,36,37,38}-r1.md`;
each file has a `## Resolution` section, one line per finding. Result: 44 fixed, 0 rejected, 0 open (the evidence of every
finding was recomputed or read in the sources first; none was wrong).

What changed beyond single lines:
- MBL-4 (37 B1 / 38 B1): part (a) counts the changed pixels of the `occluder` (static geometry at least 1.05 times nearer
  than every moving pixel), not of every static pixel; ticket 30's layered scene gained a static far layer so that the
  rehearsal shows both counts.
- MBL-5 (37 B2 / 38 B2): `blur-stale` is the capture control of the new role of `motion-blur-cut-vector` (signal 26);
  the colour key keeps exact counts with evaluator controls.
- MBL-8 (37 M2 / 38 M3): two-sided band metric `|ratio − 0.625|` at the pane's two edges; ticket 36 moved the pane to
  x = 0.0625 m so that both edges are on picket centres on the capture frame.
- D15 (37 M3 / 38 m2; harness finding 09d M1): `validate_segment` of ticket 09d now has its caller,
  `evaluate_reference_segment` of ticket 37 on `motion-blur-object-reference` (edge 37 → 09d); ticket 35 added a small
  marker mover to `mb-object` for it. Only that reference is validated; the other four are taken by the same mechanism.
- MBL-9 (38 M1, 37 M1 / 38 M2): moved to the new ticket **38b** (`quiet-window`, model 29b); the camera of `mb-camera`
  is periodic so the 420 frames stay in view, and the new key `motion-blur-cost-coverage` measures the fraction of the
  image with a non-zero neighbour maximum (bound 0.42).
- Rules R8 / R9: scene headers keep the declaration of ticket 08c; every `--post-scene` argv states `--fov-y 60`;
  smoke captures are under `{OUT}` (34, 35b, 36); 34 reruns `f17_07_doctest` and depends on 07b; MSL probes in 31, 32, 34.
- New smoke gate MBL-S9 (35b, scene `mb-cut`).

Counts now: tickets of the lane 11 (30 … 38, 35b, 38b). Gates 18: L2 smoke MBL-S1 … S4 (34), MBL-S5, S6, S7, S9 (35b),
MBL-S8 (36); L3 MBL-1 … MBL-8 (38), MBL-9 (38b). Thresholds still `open:` 7 (MBL-1, 2, 3, 4 (b), 7, 8 from the rehearsal
records; MBL-9 from the owner batch). Bytes: `plan --owner 37` 497664000 without `--variant`, 398131200 with
`--variant apple9`. Linter (`python3 -I tools/phase_plan.py lint --anchors`): `96 tickets, 20 decisions: 0 problems`.

Requests to other lanes (files I may not edit):
1. `conventions.md`, rule R7: "registered by the helper of ticket 02 for probes" names a helper ticket 02 does not
   define. Tickets 31, 32 and 34 register their probe with the direct `add_test` of ticket 05's form and the name
   `f17_<id>_msl_<stem>`; either ticket 02 adds the helper or the rule names ticket 05's form.
2. Ticket 09b: its text still says that MBL-S1 … S6 and S8 "name such paths today"; they are `{OUT}/…` now.
3. Ticket 09e, Contracts 4, and ticket 09d ("Who calls the validators"): the caller exists; the key is
   `motion-blur-object-reference`, tolerance 0.5 pixel, `subframes=64`.
4. Ticket 00b / manifest: new gate ids MBL-S9 (35b) and MBL-9 in ticket 38b (no longer in 38); ticket 95: disk need of
   the lane 895795200 bytes over the two selections.
5. Tickets 93 / P08: the motion blur share of the D16 line is the threshold of 38b; without it 38b stops at step 1.

Still unverified until the device (unchanged): the yaw sign of `yaw_view` against the scene (MBL-7), run-to-run bit
equality (probe of ticket 38 step 3), whether the blended pane reaches signal 21 with alpha 0.5 (MBL-8), the marker's
lit luminance above the sky's (stop `no marker in the window`).
