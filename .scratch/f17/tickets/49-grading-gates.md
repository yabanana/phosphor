```json plan-ticket
{
 "id": "49",
 "title": "Grading gates on the device: identity and look table, range policy, SDR/EDR equality and coherence",
 "epic": "F17.4",
 "kind": "gate",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "45",
   "why": "the pass Post grade and the look table exist on the device only after its stage is merged"
  },
  {
   "id": "40",
   "why": "the thresholds are the rehearsal records GRD-1 to GRD-5 its command writes"
  },
  {
   "id": "47",
   "why": "the keys grade-rig, grade-rig-png and grade-rig-png-edr run its scene"
  },
  {
   "id": "47b",
   "why": "the three committed tables the keys pass to --grade-lut and the measures C1, C2, C3 are defined there"
  },
  {
   "id": "48",
   "why": "the keys and evaluators these gates run are registered there"
  },
  {
   "id": "08b",
   "why": "the gamut-chart reaches the chain only through its Post fixture pass"
  },
  {
   "id": "07b",
   "why": "the capture points post-input and post-display and the report object post exist in the frame only after the chain is inserted"
  },
  {
   "id": "00b",
   "why": "step 1 regenerates tools/f17_thresholds.json with its command, and the battery runs these gates from its manifest"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D02",
  "D11",
  "D18"
 ],
 "lane": "grading",
 "owns": [],
 "tests": [],
 "gates": [
  {
   "id": "GRD-1",
   "level": "L3",
   "metric": "rel = max over the pixels whose three input components lie inside the shaper range of |S28 - S21| / max(|S21|, 2^-14) between the capture post-display and the capture post-input of the gamut-chart, through the committed identity tables of 33 and of 17 per axis (keys grade-identity-33, grade-identity-17); dimensionless",
   "threshold": "open:.scratch/f17/rehearsal/GRD-1.json (ticket 40, rehearsed for sizes 17, 33 and 65)",
   "control": "--debug-post-corrupt lut-shift (the table position computed as u * N - 0.5): the same metric must exceed the threshold for both sizes",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "grade-identity-33",
    "--only",
    "grade-identity-17",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "grade-identity-33",
    "--control",
    "lut-shift"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS grade-identity-33 lut-shift",
   "timeout": 1800
  },
  {
   "id": "GRD-2",
   "level": "L3",
   "metric": "rel = max over every component of |S28 - R| / max(|R|, 2^-14), R = the numpy grade of the captured chain input through the committed look table of 33 per axis (key grade-look); dimensionless",
   "threshold": "open:.scratch/f17/rehearsal/GRD-2.json (ticket 40)",
   "control": "--debug-post-corrupt lut-shift: the same metric must exceed the threshold (the transposed table, mutant axis-swap, is rehearsed on the CPU by ticket 40)",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "grade-look",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "grade-look",
    "--control",
    "lut-shift"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS grade-look lut-shift",
   "timeout": 1800
  },
  {
   "id": "GRD-3",
   "level": "L3",
   "metric": "rel over the components of the chain input outside the range -4 to 4 stops (below 0.01125, negative ones included, or above 2.88) between the capture post-display and clip(S21, 0.01125, 2.88), through the identity table with --grade-ev-min -4 --grade-ev-max 4 (key grade-range); dimensionless",
   "threshold": "open:.scratch/f17/rehearsal/GRD-3.json (ticket 40)",
   "control": "--debug-post-corrupt grade-abs (a negative component is replaced by its absolute value before the shaper): the same metric must exceed the threshold",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "grade-range",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "grade-range",
    "--control",
    "grade-abs"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS grade-range grade-abs",
   "timeout": 1800
  },
  {
   "id": "GRD-4",
   "level": "L3",
   "metric": "pixels in which the capture post-display of the --output edr run differs from the capture of the --output sdr run, with the look table of 17 per axis on the gamut-chart (keys grade-look17, grade-look17-edr); the EDR leg must report rendering.edr true",
   "threshold": "0 pixels (a count gate, exact by definition); the control count is open:.scratch/f17/rehearsal/GRD-4.json (ticket 40)",
   "threshold_value": 0,
   "control": "--debug-post-corrupt lut-shift on the EDR leg: the count must be above 0",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "grade-look17-edr",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "grade-look17-edr",
    "--control",
    "lut-shift"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS grade-look17-edr lut-shift",
   "timeout": 1800
  },
  {
   "id": "GRD-5",
   "level": "L3",
   "metric": "max(C2, C3) in 8-bit codes between the PNG captures of the --output sdr and --output edr runs: C2 = largest |P_edr - P_sdr| over the components whose graded value is at most 1, C3 = largest P_sdr - P_edr over every component; on the gamut-chart and on the scene grade-rig with the look table of 17 per axis (keys grade-look17-png-edr, grade-rig-png-edr); at least 64 components on each side of 1 and rendering.edr true",
   "threshold": "open:.scratch/f17/rehearsal/GRD-5.json (ticket 40, rehearsed on the gamut-chart for headrooms 2 and 8)",
   "control": "--debug-post-corrupt lut-shift on the EDR leg: the same measure must exceed the threshold",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "grade-look17-png-edr",
    "--only",
    "grade-rig-png-edr",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "grade-look17-png-edr",
    "--control",
    "lut-shift"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS grade-look17-png-edr lut-shift",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The grading acceptance points of roadmap task F17.4 ("LUT identity, colori fuori gamut e output SDR/EDR coerenti") are
measured on the device, each with a control that turns it red: the identity table within its bound, a non-identity look
against the numpy reference, the policy for values outside the shaper range and for negative (out-of-gamut) values, and
the agreement of the SDR and EDR outputs.

## What each gate is, in one place
- A gate's command is the runner of ticket 09a on the keys of ticket 48: `run … --wait-lock` takes `tools/gpu_lock.py`
  itself (the command is never wrapped in a lock tool, conventions rule R7), captures every selected key and the keys they
  list in `needs`, and prints one line per key and a last line `GREEN` (exit 0) or `RED (exit <n>)`. Exit 3 means that a
  negative control did not fail its gate: `GREEN` therefore already states that every control of every selected key was
  red. `control` reads the result file of the same `{OUT}` folder and exits 1 with `CONTROL FAILS <key> <control>` when
  that control made the gate fail, which is what a control must do. The runner starts with `{NPY}` because the evaluators
  import numpy.
- Thresholds: a gate object holds an `open:` text that names its record. Step 1 adds the machine value as the gate field
  `threshold_value` (a JSON number, rule R7) and rewrites `threshold` as that number with its record; ticket 00b then
  generates `tools/f17_thresholds.json`, the only file the runner reads (`context["thresholds"]["<gate id>"]`). Nothing
  else stores a threshold. A count gate (0 pixels) carries `threshold_value` 0 already: its bound is exact by definition,
  and its record only proves that the control count is above 0.
- Every key runs at 1280×720, the size of the rehearsal, with grain off except in the grain gates (D12).

## Steps
### Step 1 — Freeze the thresholds
- **Do:** Read the records `.scratch/f17/rehearsal/GRD-1.json` … `GRD-5.json` (ticket 40; format of conventions rule R4:
  `gate`, `command`, `value`, `control_value`, `noise`, `threshold`). For GRD-1, GRD-2, GRD-3 and GRD-5 check
  `control_value >= 9 * noise` and copy `threshold` into this ticket's gate object as `threshold_value`, naming the commit
  of the record in the gate's `threshold` text; for GRD-4 check `value == 0` and `control_value > 0` and replace the
  `open:` part of its text by the control count. Read the value of `POST_GRADE_HARDWARE_TRILINEAR` in
  `src/renderer/post/grade_math.h` (ticket 42): the records are valid for the value 0 (the computed tetrahedral lookup,
  D11 as amended 2026-12-17); with the value 1 they are not, and this step stops. Copy into the epic handoff `.scratch/f17/handoff/F17.4.md` the informative
  line `GRD-2 trilinear <t> threshold <T> separated <yes|no>` that the rehearsal of ticket 40 printed: with `separated no`
  GRD-2 cannot tell a trilinear device kernel from the tetrahedral one, and the guard against it is the site test of
  ticket 45 (four `lut.read(`, `postLutTetra(` once) and the literal tests of ticket 42. Then regenerate the threshold
  file:
  `{PY} tools/phase_status.py thresholds --phase f17 --out tools/f17_thresholds.json`.
- **Green:** no gate of this ticket holds `open:`; `{PY} tools/phase_status.py check-thresholds --phase f17
  tools/f17_thresholds.json` exits 0 and the file holds one value for each of GRD-1 … GRD-5.

### Step 2 — Check every command line without the device
- **Do:** `{PY} tools/f17_check.py plan --only grade-identity-33 --only grade-identity-17 --only grade-look --only
  grade-range --only grade-look17-edr --only grade-look17-png-edr --only grade-rig-png-edr --argv-json {OUT}/49.json`,
  then `{ARGS} {OUT}/49.json`.
- **Green:** the plan lists the seven keys and the keys they need (`display-chart-input`, `grade-look17`,
  `grade-look17-png`, `grade-rig`, `grade-rig-png`); every entry is `ACCEPT`, the control entries (`<key>#<control>`)
  included.

### Step 3 — Look table: identity, look, range
- **Do:** In one GPU window, one process at a time, run the `argv` of GRD-1, GRD-2 and GRD-3, each followed by its
  `control_argv`; for GRD-1 also the `control` command with `--key grade-identity-17`.
- **Green:** each runner command prints `GREEN` and exits 0; each control command prints its `CONTROL FAILS` line and
  exits 1. Record for each gate the measured distance, the threshold and the distance of the control (from
  `results.json`), and for `display-chart-input` the metric `differing` (0 means that the device rounds the fixture to
  half floats as the rehearsal assumed).
- When `grade-identity-33` or `grade-identity-17` is **red with correct code** (the look-up arithmetic of the device
  differs from the model by more than the rehearsed bound): do not weaken the threshold; report the distance and the patch
  that gave it.

### Step 4 — SDR/EDR equality and coherence
- **Do:** With the display on, run the `argv` of GRD-4 and of GRD-5, each followed by its `control_argv`; for GRD-5 also
  the `control` command with `--key grade-rig-png-edr`. The three EDR keys of ticket 48 run with
  `--output edr --debug-display-headroom 2` (ticket 03a row 35, applied by ticket 07b; rule R8: the option replaces the
  headroom NUMBER only when the layer is really EDR, it never forces `rendering.edr`). Record `headroom`,
  `forced_headroom`, `headroom_applied` and `extended_range` from the metrics of
  `grade-look17-png-edr` and `grade-rig-png-edr`, and for `grade-rig-png-edr` the member counts `c2_members`,
  `c3_members` and the control measure (its threshold was rehearsed on the chart, not on the scene).
- **Green:** `GREEN` twice; the controls print `CONTROL FAILS grade-look17-edr lut-shift`,
  `CONTROL FAILS grade-look17-png-edr lut-shift` and `CONTROL FAILS grade-rig-png-edr lut-shift`; `extended_range` is true
  (`display_headroom_last` above 1; with the forced number it is 2 when `headroom_applied` is true).
- When an EDR key is red with the reason `edr leg invalid` (the `--offscreen` run did not get an EDR output: open item
  G13, not verified before this step), GRD-4 and GRD-5 are **not measured**: report the reason, the display state and the
  report's `rendering` object; they stay unticked. When the EDR leg reports `rendering.edr` true but a headroom of exactly
  1, the equality (GRD-4) and the EDR output path were measured and the highlight roll-off was not: GRD-5 is reported as
  **partial** and stays unticked, with the display state that gave headroom 1 (with the forced headroom this case means
  that the option was not applied although the layer is EDR: `headroom_applied` false; quote the `rendering` object and
  report it as a defect of the seam of ticket 07b, not as a display state). The forced headroom does NOT close open item
  G13: if the `--offscreen` layer is never EDR on this machine, `rendering.edr` stays false whatever the option says,
  GRD-4 and GRD-5 are not measured, G13 stays open and the epic handoff `.scratch/f17/handoff/F17.4.md` says so in these words: "GRD-4/GRD-5
  not measured: the offscreen layer was not EDR (G13 open); the forced headroom cannot apply". When `grade-rig-png-edr` is
  `non-discriminating` (runner exit 3: its control did not exceed the threshold on the scene), the chart key decides
  GRD-5 and the scene leg is reported as not discriminating, with both measures.

### Step 5 — Residue
- **Do:** Re-read roadmap task F17.4 literally and the exit criteria of the epic; for each grading acceptance word (look
  table, its identity, out-of-gamut and out-of-range values, SDR/EDR coherence) name the gate, the measured value, the
  threshold and the control result in the epic handoff `.scratch/f17/handoff/F17.4.md`. List what no gate measured: a 65-per-axis table on the
  device, the hardware trilinear look-up candidate (the computed tetrahedral one shipped; spike S1 of ticket P09 compares
  them), whether GRD-2 separates a trilinear kernel (the informative line of step 1), sharpening together with a chain.
- **Green:** every acceptance word has a row; anything not measured is listed as open with its reason.

## Done when
GRD-1 … GRD-5 are green on the device with every control failing its gate (`CONTROL FAILS`), GRD-5 with `extended_range`
true; or a gate is recorded as open or partial with its numbers (then its acceptance point of F17.4 is not met and the
roadmap task stays unticked); the residue table has no empty row. The forced-Apple9 variants of the same keys are run by
ticket 91.

## Out of scope
The lens gates (ticket 49b). The cost of the three passes (ticket 49c) and of the whole chain (tickets 50 and 93). The
fused chain and its equivalence with these passes (tickets 52 to 54). The smokes at merge (gates GRD-S1, GRD-S2 of ticket
45, GRD-S3 of ticket 47). Any change of a threshold rule (ticket 40).
