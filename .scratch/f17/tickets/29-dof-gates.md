```json plan-ticket
{
 "id": "29",
 "title": "Depth-of-field gates on the device: analytic disc, thin occluders, focus pull, halo at borders, energy, the transparent approximation, depth under the temporal scaler, the polygonal aperture",
 "epic": "F17.2",
 "kind": "gate",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "24",
   "why": "the stage that the gates measure, its debug view and the capture signals 22 and 25"
  },
  {
   "id": "25",
   "why": "gate DOF-7 measures the de-jittered depth lookup and its control switches it off"
  },
  {
   "id": "20",
   "why": "the rehearsal records DOF-1, DOF-4, DOF-5 and DOF-7, whose thresholds are copied into the gate objects of this ticket"
  },
  {
   "id": "27",
   "why": "the keys and evaluators every gate command runs, the mirror subcommand, and the rehearsal records DOF-2, DOF-3, DOF-6 and DOF-9"
  },
  {
   "id": "28",
   "why": "the scene of DOF-2, DOF-3, DOF-7 and DOF-9"
  },
  {
   "id": "26",
   "why": "the scene of DOF-6"
  },
  {
   "id": "09a",
   "why": "tools/f17_check.py, whose modes run and control are the argv and the control_argv of every gate"
  },
  {
   "id": "00b",
   "why": "it generates tools/f17_thresholds.json from the threshold_value of the gate objects below; the evaluators read their thresholds from it"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} that step 1 runs on every argv of the keys"
  }
 ],
 "needs": ["gpu-window", "spike"],
 "decisions": [
  "D01",
  "D06",
  "D07",
  "D08",
  "D15",
  "D20"
 ],
 "lane": "dof",
 "owns": [],
 "tests": [],
 "gates": [
  {
   "id": "DOF-1",
   "level": "L3",
   "metric": "focus chart at 1920x1080 with the fixture lens, capture post-dof. Row radius: abs(rms radius of the far point at 6 m / sqrt(12.693859122611588^2 / 2 + FAR_POINT_FILTER_M2) - 1), FAR_POINT_FILTER_M2 the stage-filter second moment of tools/f17_reference_dof.py (ticket 20, amendment 2026-12-20 DOF-1 radius). Row twin: relative L1 between the capture and the numpy algorithm model of ticket 20 on the chart. Key dof-chart-coc first checks the capture of post-coc against the model radius within 0.03125 px",
   "threshold": "open: field threshold (rows radius and twin) of .scratch/f17/rehearsal/DOF-1.json, written by {NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal (ticket 20, step 5)",
   "control": "--debug-post-corrupt dof-radius-half: both gathers use half the radius, the radius row reports about 0.5 and the control run must fail the evaluator (key dof-chart-coc has its own control coc-sign)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-1", "--only", "dof-chart-coc", "--only", "dof-chart", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-1", "--key", "dof-chart", "--control", "dof-radius-half"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-chart dof-radius-half",
   "timeout": 1800
  },
  {
   "id": "DOF-2",
   "level": "L3",
   "metric": "scene dof-occluders, capture post-dof against the accumulation reference (one capture of post-input accumulated over the sub-frames of --post-reference lens:<n>, checked first against the analytic disc of the highlight, row disc_px): the largest relative L1 over the regions near-over-focus, near-over-far, focus-over-far, panel-edge and highlight (row regions)",
   "threshold": "open: field threshold (rows regions and disc_px) of .scratch/f17/rehearsal/DOF-2.json, written by {NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal (ticket 27, step 5)",
   "control": "--debug-post-corrupt coc-sign: near and far exchange their layers and the control run must fail the evaluator; the reference key has the evaluator control half-diameter (the disc check with half the predicted diameter must fail)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-2", "--only", "dof-occluders-ref", "--only", "dof-occluders", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-2", "--key", "dof-occluders", "--control", "coc-sign"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-occluders coc-sign",
   "timeout": 3600
  },
  {
   "id": "DOF-3",
   "level": "L3",
   "metric": "scene dof-occluders under --lens-focus-script 2:4:9, one run, nine captured frames of post-dof (focus 2 m to 4 m in steps of 0.25 m), each compared with the accumulation reference of its own step: step_mismatch = max over consecutive steps of abs(mean abs(I(k+1) - I(k)) - mean abs(R(k+1) - R(k))) / mean R(k) over the five regions (row step); every reference is checked against the analytic disc (row disc_px)",
   "threshold": "open: field threshold (rows step and disc_px) of .scratch/f17/rehearsal/DOF-3.json, written by {NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal (ticket 27, step 5)",
   "control": "--debug-post-corrupt dof-radius-quantise: the radius snaps to multiples of 4 px, the frame-to-frame change no longer follows the reference and the control run must fail the evaluator",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-3", "--only", "dof-pull", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-3", "--key", "dof-pull", "--control", "dof-radius-quantise"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-pull dof-radius-quantise",
   "timeout": 3600
  },
  {
   "id": "DOF-4",
   "level": "L3",
   "metric": "focus chart, capture post-dof. Row far: the largest red value (the colour of the in-focus cell) inside the far green cell from 2 px to 64 px beyond their border, divided by 2. Row near: stripe contrast (max - min) / (max + min) of the column profile in the last three stripe periods of the near cell before its border with the in-focus cell",
   "threshold": "open: field threshold (rows far and near) of .scratch/f17/rehearsal/DOF-4.json, written by {NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal (ticket 20, step 5)",
   "control": "row far: --debug-post-corrupt dof-far-bleed (the control command below); row near: --debug-post-corrupt dof-near-bleed (the second control of the key: the run exits 3 unless it fails too); each breaks its own row",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-4", "--only", "dof-chart-halo", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-4", "--key", "dof-chart-halo", "--control", "dof-far-bleed"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-chart-halo dof-far-bleed",
   "timeout": 1800
  },
  {
   "id": "DOF-5",
   "level": "L3",
   "metric": "focus chart: abs(sum of the capture post-dof / sum of the capture post-input - 1) over ROI_ENERGY of tools/f17_reference_dof.py (ticket 20), the top row of cells down to 64 px above the near row: the near cells are composited over their neighbours, an occlusion that conserves no energy, so the whole image is not a region where a correct stage conserves it; key dof-chart-input first checks the capture of post-input against the chart of tools/f17_fixtures.py",
   "threshold": "open: field threshold of .scratch/f17/rehearsal/DOF-5.json, written by {NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal (ticket 20, step 5)",
   "control": "--debug-post-corrupt dof-unnormalised: the far gather divides by 1.1 times its weight sum, the far layer loses one eleventh of its radiance and the control run must fail the evaluator (key dof-chart-input has its own control fixture-shift)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-5", "--only", "dof-chart-input", "--only", "dof-chart-energy", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-5", "--key", "dof-chart-energy", "--control", "dof-unnormalised"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-chart-energy dof-unnormalised",
   "timeout": 1800
  },
  {
   "id": "DOF-6",
   "level": "L3",
   "metric": "scene dof-pane, capture post-dof against the accumulation reference (checked first by the blue ratio of the pane interior): E = relative L1 in the region pane; the gate holds when abs(E - expected) <= band, two-sided: expected is the declared error of decision D08",
   "threshold": "open: field threshold (expected and band) of .scratch/f17/rehearsal/DOF-6.json, written by {NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal (ticket 27, step 5); expected is the error the owner approves through ticket P08",
   "control": "--debug-post-corrupt dof-radius-half: the pane is blurred with half the wall radius, E leaves the band and the control run must fail the evaluator; the reference key has the evaluator control wall-only",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-6", "--only", "dof-pane-ref", "--only", "dof-pane", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-6", "--key", "dof-pane", "--control", "dof-radius-half"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-pane dof-radius-half",
   "timeout": 3600
  },
  {
   "id": "DOF-7",
   "level": "L3",
   "metric": "scene dof-occluders through the temporal scaler at render scale 0.75: capture post-coc of 16 consecutive frames against post-coc of the native run, in the region near-over-far (the strip of slope 1:16): mean number of pixels whose radius differs by more than 1 px, per pixel pair of edge length; the flicker width is reported without a threshold (declared limit A2 of ticket 25, decision D01 as amended)",
   "threshold": "open: field threshold of .scratch/f17/rehearsal/DOF-7.json, written by {NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal (ticket 20, step 5); a bound between the lookup (0.3333 in the one-dimensional model of ticket 25) and the lookup without the jitter (0.4349)",
   "control": "--debug-post-corrupt dof-depth-jitter: the depth lookup ignores the frame jitter, the width rises above the bound and the control run must fail the evaluator (key dof-coc-native has its own control coc-sign)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-7", "--only", "dof-coc-native", "--only", "dof-coc-temporal", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-7", "--key", "dof-coc-temporal", "--control", "dof-depth-jitter"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-coc-temporal dof-depth-jitter",
   "timeout": 1800
  },
  {
   "id": "DOF-9",
   "level": "L3",
   "metric": "scene dof-occluders at focus 2 m with --lens-blades 5 --lens-blade-rotation 10 (not 0: a pentagon at a multiple of 36 degrees is symmetric about the image x axis, so a gather mirrored in y or with the sign of bladeRotation inverted would pass), capture post-dof against the accumulation reference of the same pentagonal lens (checked first against the analytic second moment of a pentagon: measured diameter 0.8773097 times the predicted 51.328767 px, row disc_px, and against the phase -5 * 10 degrees = -0.872665 within 0.5), on the region highlight: the fifth angular harmonic c5 = sum w exp(-5 i theta) / sum w of the luminance above the border median, about its centroid, theta measured in image orientation (y down). Row phase: abs(arg c5(capture) - arg c5(reference)) wrapped to [0, pi]. Row amplitude: 1 - min(abs c5(capture) / abs c5(reference), 1)",
   "threshold": "open: field threshold (rows phase, amplitude and disc_px) of .scratch/f17/rehearsal/DOF-9.json, written by {NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal (ticket 27, step 5); the control value of row phase is the nearer of the two wrong orientations (-10 and 46 degrees)",
   "control": "row phase: the option control blades-mirrored (--lens-blade-rotation -10 for the engine run only: exactly the image a gather mirrored in y or built with the inverted sign of bladeRotation draws at 10 degrees, ticket 27; the control command below) and the option control blades-rotated (--lens-blade-rotation 46: half a blade step, also the point mirror of the pentagon at 10 degrees, the phase row reports about pi); row amplitude: the option control blades-off (--lens-blades 0: a circular gather, the amplitude row reports about 1); the second and third controls of the key are covered by the run itself, which exits 3 unless they fail too; the reference key has the evaluator control mirrored-phase (expected phase +0.872665)",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-9", "--only", "dof-blades-ref", "--only", "dof-blades", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-9", "--key", "dof-blades", "--control", "blades-mirrored"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-blades blades-mirrored",
   "timeout": 3600
  }
 ],
 "state": "reviewed"
}
```

## Objective
Every acceptance statement of roadmap task F17.2 (thin occlusions and focus pull against a reference, near/far borders
without halo) is a device gate with a rehearsed threshold, a command and a control that fails, the declared
approximations of the effect are reported with their measured size, and the "physical bokeh" of the roadmap line is seen
once on the device with a polygonal aperture (gate DOF-9: review finding 29 m2 and the coverage review found that no
device run used `--lens-blades`).

## How a gate of this ticket runs
- The command of a gate is its `argv`: `tools/f17_check.py run` (ticket 09a) on the keys of ticket 27, with `--wait-lock`
  (conventions rule R7: the runner takes `tools/gpu_lock.py` itself and is never wrapped in a lock tool); it starts with
  `{NPY}` because every evaluator imports numpy. The run adds the keys named by `needs` (the nine references of
  `dof-pull`, for example), runs every control of every selected key, and prints `GREEN` and exits 0 only when every key
  is `green`: its evaluator passes **and every one of its controls fails the gate**. Exit 3 means a control did not fail.
- The `control_argv` reads the result file of that run (`tools/f17_check.py control`) and exits 1 with
  `CONTROL FAILS <key> <control>` when the named control failed its gate: the uniform control command of ticket 09a. A gate
  whose key has several controls (DOF-4: two, DOF-9: three) names one of them there; the others are covered by the exit
  status of the run. The three controls of DOF-9 are option controls (another value of `--lens-blade-rotation`, of
  `--lens-blades`), not corruptions: no corruption of the closed list changes the aperture shape, and each control is the
  effect under test set wrong — the form rule R11 ("Option controls") names for DOF-9. Its control command names
  `blades-mirrored`, the nearest wrong orientation and exactly the image of the defect of review finding 29-r2 B1.
- Thresholds: the text `threshold` of each gate names the rehearsal record; the machine value is the field
  `threshold_value` (conventions rule R7), copied from the field `threshold` of that record when this ticket is frozen —
  a number for DOF-5 and DOF-7; an object for DOF-1 (`radius`, `twin`), DOF-2 (`regions`, `disc_px`), DOF-3 (`step`,
  `disc_px`), DOF-4 (`far`, `near`), DOF-6 (`expected`, `band`) and DOF-9 (`phase`, `amplitude`, `disc_px`). Ticket 00b generates
  `tools/f17_thresholds.json` from them. Until then every threshold is `open:` and a run reports `gate <id>: no threshold
  value`.
- Declared limits, and who accepts each number (review finding 29 m3):
  - approximation A1 of ticket 22 (a thin near occluder is gathered from the prefiltered layer): its size is the
    per-region value of DOF-2 in `near-over-focus` and `near-over-far`. It is JUDGED, by the row `regions` of DOF-2, whose
    threshold is the geometric mean of the model's own error and the control's. Its absolute size needs no new decision:
    it is the consequence of decision D07 (one gather per layer at half resolution), and the number goes to the hand-off
    as the measured cost of D07, for the owner to read with the image, not to approve;
  - limit A2 of ticket 25 (`flicker_width` in the metrics of `dof-coc-temporal`): reported, not judged; no decision is
    asked — it is the declared limit of decision D01 as amended (the stage runs after reconstruction and keeps no
    history), and removing it is spike S5;
  - decision D08 (the value of DOF-6): judged two-sided against the error the owner approves through ticket P08. This
    is the one number of the three that waits for an owner decision.
- Bytes written (conventions rule R4; `plan` of ticket 09a prints them per key): the two sequence keys write 447897600
  bytes (`dof-pull`, nine frames and its control) and 796262400 bytes (`dof-coc-temporal`, sixteen frames and its
  control), by `python3 -I -c "print(2*9*1920*1080*12, 2*16*1920*1080*12)"`; every other capture is one file of 24883200
  bytes (`python3 -c "print(1920*1080*12)"`).

## Steps
### Step 1 — Preconditions (no GPU)
- **Do:** Check that the eight records `.scratch/f17/rehearsal/DOF-1.json` … `DOF-7.json` and `DOF-9.json` exist and that
  every `open:` threshold of the eight gates has been replaced, with its `threshold_value`, by the value of its record;
  `{PY} tools/phase_status.py check-thresholds --phase f17 tools/f17_thresholds.json` (ticket 00b). Run
  `{NPY} tools/f17_dof_check.py mirror src/testbench/post_dof_scenes.h dof-occluders` and
  `{NPY} tools/f17_dof_check.py mirror src/testbench/post_dof_pane_scene.h dof-pane`. Run
  `{NPY} tools/f17_check.py plan --argv-json build/f17-check/dof-argv.json` with one `--only` per key of
  `tools/f17_keys/27.py`, and `{ARGS}` on that file (method rule M3). Check that `REFERENCE_SAMPLES` of the key module
  equals `reference_samples` of the records DOF-2, DOF-3, DOF-6 and DOF-9, and that the ring count chosen by spike S3 (ticket
  P09) is the `kDofDefaultRings` of ticket 22 and the `RINGS` of ticket 20 (if the spike changed it, ticket 20 and ticket
  27 rehearse again first).
- **Green:** eight records; `check-thresholds` exits 0; two `mirror` runs print `OK`; every argv of the plan is accepted
  by `{ARGS}`; the sample count and the ring count agree. A missing item stops the ticket before any GPU run.

### Step 2 — Focus chart: DOF-1, DOF-4, DOF-5
- **Do:** In a GPU window run the commands of gates DOF-1, DOF-4 and DOF-5 and their control commands, one at a time.
- **Green:** each run prints `GREEN` and exits 0; each control command exits 1 with its `CONTROL FAILS` line. No key is
  `non-discriminating`, `capture-failed` or `error`. Under `dof-radius-half` the `radius` row of DOF-1 reports about 0.5.
- **Stop if:** a CoC map that looks transposed between depth and motion, or scaled by the render/output ratio, on a kernel
  whose doctest twin is green: check first the fixture bindings pinned by case 6 of ticket 08b and case 11 of ticket 08a,
  and report them before changing the effect kernel.

### Step 3 — Scenes against the accumulation reference: DOF-2, DOF-3, DOF-6
- **Do:** Run the commands of gates DOF-2, DOF-3 and DOF-6 and their control commands. Each run renders its reference
  keys first (one accumulated capture each: 512 frames for a still reference and up to 2304 for the last step of the
  pull when the sample count is 256).
- **Green:** each run prints `GREEN`. The reference keys pass their analytic check (the disc validator of ticket 09d on
  the highlight, the blue ratio of the pane: decision D15 demands it before a reference is trusted) and their evaluator
  controls fail. For DOF-6 the value lies inside the band around the declared error; a value **below** the band is also a
  failure (the approximation changed without a decision).

### Step 4 — Depth under the temporal scaler: DOF-7
- **Do:** Run the command of gate DOF-7 and its control command.
- **Green:** `GREEN`; the metrics of `dof-coc-temporal` hold `misclassified_width` and `flicker_width`. That the run
  really went through the temporal scaler is checked by the evaluator, not by reading a log (review finding 29 m4): it
  raises `ValueError` when the sixteen decoded frames are identical, which is what a run without jitter produces, and
  the key is then in state `error` — stop and report (the gate would measure nothing). The control `dof-depth-jitter`
  is the second proof: it can only fail the gate when the frames carry a jitter.

### Step 5 — The polygonal aperture: DOF-9
- **Do:** Run the command of gate DOF-9 and its control command.
- **Green:** `GREEN`; `dof-blades-ref` passes its analytic check (diameter 45.03 px within `disc_px`, amplitude at least
  0.04, phase within 0.5 of −0.872665, the vertex at 10° in image orientation) and its evaluator control
  `mirrored-phase` fails; the control command exits 1 with `CONTROL FAILS dof-blades blades-mirrored`; in the result
  file the `phase` row of `blades-mirrored` and of `blades-rotated` and the `amplitude` row of `blades-off` are each
  above their threshold. For orientation only (the reference pattern of the command at `evaluate_reference_polygon`
  of ticket 27, not the engine): a pentagon at −10° lies 1.52 to 1.90 from the one at 10°, one at 46° 2.98 to 3.14.
- **Stop if:** the reference fails its phase bound: with a phase near +0.87 (about 1.7 from −0.873) the lens camera of
  ticket 21 mirrors the aperture in y or turns it by −`bladeRotation`; with a phase near +2.27 (about π from −0.873)
  its shift has the wrong overall sign (the image of the aperture behind the focus plane is upright in the convention
  of tickets 21 and 22, x right, y down); report the measured phase, change no threshold. Or the engine fails the
  `phase` row while a control passes it: with a distance of about 1.5 to 1.9 the gather offsets have the wrong y sign
  or the table the wrong rotation sign (ticket 22, sections C and E; its CPU case `gather offsets keep the signs of the
  image axes and of the rotation` should have caught it: name it), with a distance near π the far gather adds its
  offset; report the measured phases.

### Step 6 — Record the declared approximations
- **Do:** Write into the hand-off: the eight gate values with their thresholds and controls; the measured size of
  approximation A1 (the value of DOF-2 in the regions `near-over-focus` and `near-over-far`), of limit A2 (the flicker
  width of DOF-7) and of D08 (the value of DOF-6 with its approved error), each with the sentence of "Declared limits"
  that says who accepts it. (The first version also asked for the transient bytes of the stage from `--dump-graph`: no
  key of this lane dumps the graph, so the item is removed — review finding 29 m1. `dofTransientBytes` is tested on the
  CPU by ticket 23 and the memory total of the chain is measured by ticket 93.)
- **Green:** the hand-off holds the three approximations with numbers; D08 names the owner decision it waits for (ticket
  P08); A1 and A2 are marked "no decision: declared limits of decisions D07 and D01".

## Done when
DOF-1 … DOF-7 and DOF-9 are green with every control failing as stated and the results are recorded by the manifest run. Task F17.2
of `docs/ROADMAP.md` is ticked only when ticket 29b (the cost gate DOF-8) has also reported, for the scope "M5 Max,
development acceptance".

## Out of scope
The cost of the stage (gate DOF-8, ticket 29b: it needs a quiet window, and a ticket that lists `quiet-window` runs all
its gates under the heavy lock, which correctness gates must not take). The whole-chain budget and the memory total
(ticket 93).
Identity and absence with every effect off (ticket 90). The run of every `@apple9` key of ticket 27 (ticket 91; a forced
Apple9 path on the M5 Max is not an M3 measurement). Removing limit A2 (a history of the radius, or depth of field before
reconstruction: spike S5) or approximation D08 (a front depth from the transparency resolve: not decided).
The polygon in the NEAR field: DOF-9 measures the highlight, which is behind the focus plane (upright aperture image).
In front of the focus plane the image is point-mirrored — for five blades at 10° the pentagon at 46° that the control
`blades-rotated` applies. That mirror is verified on the CPU only (ticket 22, the triangle literals of the near gather
and the case `gather offsets keep the signs of the image axes and of the rotation`; ticket 21, the pattern and its
rotated pentagon). Blade
counts other than 5, and rotations other than 10° (and −10° and 46° of the controls), on the device.
