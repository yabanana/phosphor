```json plan-ticket
{
 "id": "49b",
 "title": "Lens gates on the device: chromatic aberration, vignette, grain against its model, every operator at strength 0, grain determinism",
 "epic": "F17.4",
 "kind": "gate",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "45",
   "why": "the passes Post chromatic aberration and Post vignette exist on the device only after its stage is merged"
  },
  {
   "id": "46",
   "why": "grain inside post_fs exists only after it"
  },
  {
   "id": "40b",
   "why": "the thresholds are the rehearsal records LNS-1 to LNS-5 its command writes"
  },
  {
   "id": "47",
   "why": "the keys lens-rig-grain-off, lens-rig-grain, lens-zero-base and lens-zero run its scene"
  },
  {
   "id": "48",
   "why": "the keys and evaluators these gates run are registered there"
  },
  {
   "id": "08b",
   "why": "the gamut-chart and the edge fixture reach the chain only through its Post fixture pass"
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
  "D12",
  "D18"
 ],
 "lane": "grading",
 "owns": [],
 "tests": [],
 "gates": [
  {
   "id": "LNS-1",
   "level": "L3",
   "metric": "amp = max |S28 - R| / (max R - min R), R = the numpy chromatic aberration (strength 0.5) of the captured chain input of the edge fixture (key lens-chromatic); dimensionless",
   "threshold": "open:.scratch/f17/rehearsal/LNS-1.json (ticket 40b)",
   "control": "--debug-post-corrupt ca-swap (the red and blue scales exchanged): the same metric must exceed the threshold",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "lens-chromatic",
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
    "lens-chromatic",
    "--control",
    "ca-swap"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS lens-chromatic ca-swap",
   "timeout": 1800
  },
  {
   "id": "LNS-2",
   "level": "L3",
   "metric": "rel = max over the components with |R| >= 2^-14 of |S28 - R| / |R|, R = the numpy cos^4 vignette (strength 0.5, the field of view of the report) of the captured chain input of the gamut-chart (key lens-vignette); dimensionless",
   "threshold": "open:.scratch/f17/rehearsal/LNS-2.json (ticket 40b)",
   "control": "--debug-post-corrupt vignette-cos2 (cos^2 in place of cos^4): the same metric must exceed the threshold",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "lens-vignette",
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
    "lens-vignette",
    "--control",
    "vignette-cos2"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS lens-vignette vignette-cos2",
   "timeout": 1800
  },
  {
   "id": "LNS-3",
   "level": "L3",
   "metric": "largest difference in 8-bit codes between the PNG of a run with --grain 0.5 and the numpy grain model applied to the PNG of the same run without grain, the frame index searched over the frames of the run; for seed 1 and seed 2 on the gamut-chart and for seed 1 on the scene grade-rig (keys lens-grain-seed1, lens-grain-seed2, lens-rig-grain)",
   "threshold": "open:.scratch/f17/rehearsal/LNS-3.json (ticket 40b, rehearsed on the gamut-chart for seeds 1 and 2)",
   "control": "--debug-post-corrupt grain-unseeded (the seed replaced by 0 in the hash): the same measure must exceed the threshold for every searched frame",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "lens-grain-seed1",
    "--only",
    "lens-grain-seed2",
    "--only",
    "lens-rig-grain",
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
    "lens-grain-seed1",
    "--control",
    "grain-unseeded"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS lens-grain-seed1 grain-unseeded",
   "timeout": 1800
  },
  {
   "id": "LNS-4",
   "level": "L3",
   "metric": "pixels that differ (a) between the PNG of the scene grade-rig with --chromatic-aberration 0 --vignette 0 --grain 0 and the PNG without any F17 option, with post.passes 0 and post.display.present false in the report, and (b) between the capture post-display with --vignette 0.5 --chromatic-aberration 0 --grain 0 and the capture with --vignette 0.5 alone, with the vignette as the only display unit (keys lens-zero, lens-zero-mixed)",
   "threshold": "0 pixels (a count gate, exact by definition); the control count is open:.scratch/f17/rehearsal/LNS-4.json (ticket 40b)",
   "threshold_value": 0,
   "control": "the control runs replace a zero strength by 0.5 (vignette-on for lens-zero, chromatic-on for lens-zero-mixed): the count must be above 0",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "lens-zero",
    "--only",
    "lens-zero-mixed",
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
    "lens-zero",
    "--control",
    "vignette-on"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS lens-zero vignette-on",
   "timeout": 1800
  },
  {
   "id": "LNS-5",
   "level": "L3",
   "metric": "pixels that differ (a) between the PNG captures of two runs with --grain 0.5 --grain-seed 1 and (b) between the PNG with --grain 0 --grain-seed 1 and the PNG without a grain option, on the gamut-chart over 8 frames (keys lens-grain-repeat, lens-grain-zero)",
   "threshold": "0 pixels (a count gate, exact by definition); the control count is open:.scratch/f17/rehearsal/LNS-5.json (ticket 40b)",
   "threshold_value": 0,
   "control": "the control runs change the seed to 2 (seed-2 for lens-grain-repeat) and the strength to 0.5 (grain-on for lens-grain-zero): the count must be above 0",
   "argv": [
    "{NPY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "lens-grain-repeat",
    "--only",
    "lens-grain-zero",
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
    "lens-grain-repeat",
    "--control",
    "seed-2"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS lens-grain-repeat seed-2",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The lens acceptance points of roadmap task F17.4 are measured on the device, each with a control that turns it red:
chromatic aberration and the vignette against the numpy reference, grain against its model for two seeds, every operator
absent and exact at strength 0, and grain that is deterministic for a seed.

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
- **Do:** Read the records `.scratch/f17/rehearsal/LNS-1.json` … `LNS-5.json` (ticket 40b; format of conventions rule R4).
  For LNS-1, LNS-2 and LNS-3 check `control_value >= 9 * noise` and copy `threshold` into this ticket's gate object as
  `threshold_value`, naming the commit of the record in the gate's `threshold` text; for LNS-4 and LNS-5 check
  `value == 0` and `control_value > 0` and replace the `open:` part of the text by the control count. Then regenerate the
  threshold file: `{PY} tools/phase_status.py thresholds --phase f17 --out tools/f17_thresholds.json`.
- **Green:** no gate of this ticket holds `open:`; `{PY} tools/phase_status.py check-thresholds --phase f17
  tools/f17_thresholds.json` exits 0 and the file holds one value for each of LNS-1 … LNS-5.

### Step 2 — Check every command line without the device
- **Do:** `{PY} tools/f17_check.py plan` with one `--only` for each of `lens-chromatic`, `lens-vignette`,
  `lens-grain-seed1`, `lens-grain-seed2`, `lens-rig-grain`, `lens-zero`, `lens-zero-mixed`, `lens-grain-repeat`,
  `lens-grain-zero` and `--argv-json {OUT}/49b.json`, then `{ARGS} {OUT}/49b.json`.
- **Green:** the plan lists the nine keys and the keys they need (`display-edge-input`, `display-chart-input`,
  `lens-grain-off`, `lens-rig-grain-off`, `lens-zero-base`); every entry is `ACCEPT`, the control entries included.

### Step 3 — Chromatic aberration and vignette
- **Do:** In one GPU window, one process at a time, run the `argv` of LNS-1 and LNS-2, each followed by its
  `control_argv`.
- **Green:** `GREEN` twice; the controls print `CONTROL FAILS lens-chromatic ca-swap` and `CONTROL FAILS lens-vignette
  vignette-cos2`. Record the two distances, the thresholds and the control distances.
- When `lens-chromatic` is **red with correct code** (the hardware bilinear filter differs from the model with 1/256
  weights by more than the rehearsed bound): do not weaken the threshold; report the distance and the pixel that gave it
  (the assumption of ticket 40b about the filter weights is then wrong, and the kernel needs a computed bilinear lookup:
  a planning decision).

### Step 4 — Grain
- **Do:** in this order, because every gate command writes into the one folder `{OUT}` of the step and the `run` mode of
  ticket 09a moves a non-empty folder to `{OUT}.stale-<k>` before it starts (a `control` command then exits 2 for a key
  that is no longer in the results):
  1. the `argv` of LNS-3, then its `control_argv`, then the `control` commands with
     `--key lens-grain-seed2 --control grain-unseeded` and `--key lens-rig-grain --control grain-unseeded` (both keys are
     in the results of the LNS-3 run);
  2. the `argv` of LNS-5, then its `control_argv`, then the `control` command with
     `--key lens-grain-zero --control grain-on` (the key is in the results of the LNS-5 run; `lens-grain-repeat` needs
     `lens-grain-seed1`, so that run adds it and runs it first, ticket 09a "Run order").
  Record the frame index the grain model found for each key (metric `frame`; expected 7, the last of 8 frames, which is
  the index the rehearsal used) and, for `lens-rig-grain`, its measure and its control measure (the threshold was
  rehearsed on the chart, not on the scene).
- **Green:** `GREEN` twice; every control command prints its `CONTROL FAILS` line; and LNS-5 compared two executions, read
  from the folder of the LNS-5 run: `{OUT}/lens-grain-seed1/log.txt` and `{OUT}/lens-grain-repeat/log.txt` (the two keys
  have the same argv on purpose, ticket 48) both exist, each holds its own `EXIT 0` line, the two files differ byte for
  byte (a copied folder gives two equal files), and the first timestamp of `lens-grain-repeat/log.txt` is not earlier than
  the last timestamp of `lens-grain-seed1/log.txt` (two processes, the second after the first; the lines written through
  `LOG_*` start with `[LEVEL] [YYYY-MM-DD HH:MM:SS]`, the format of `src/core/log.h`, so the timestamps compare as text;
  take the first and the last such line of each file: `EXIT` (`src/main.cpp`, `std::printf`) and the other `printf`
  result lines carry no timestamp).
- When one of these four checks fails (a log missing, the two logs equal, or the two time spans overlapping), the runner
  captured `lens-grain-repeat` without starting a second process after the first: LNS-5 measured nothing about
  repeatability. Report which check failed and leave the gate unticked (ticket 48 then gives the key a distinguishing
  argument).
- When the frame found is not 7, report it (the frame counter `post_fs` hashes is not the index of the captured frame:
  the gate still holds, the model of ticket 46 needs the correction in its text). When `lens-rig-grain` is
  `non-discriminating` (exit 3), the chart keys decide LNS-3 and the scene leg is reported with both measures.

### Step 5 — Strength zero
- **Do:** Run the `argv` of LNS-4 and its `control_argv`, and the `control` command with
  `--key lens-zero-mixed --control chromatic-on`. Record `post.passes` of `lens-zero`.
- **Green:** `GREEN`; `CONTROL FAILS lens-zero vignette-on` and `CONTROL FAILS lens-zero-mixed chromatic-on`.

### Step 6 — Residue
- **Do:** Re-read roadmap task F17.4 literally and the exit criteria of the epic; for each lens acceptance word (chromatic
  aberration, vignette, grain, its seed, strength 0) name the gate, the measured value, the threshold and the control
  result in the epic handoff `.scratch/f17/handoff/F17.4.md`. List what no gate measured: grain above reference white in EDR, grain together with
  the sharpening, the constants of decision D12 against a primary source (ticket P03).
- **Green:** every acceptance word has a row; anything not measured is listed as open with its reason.

## Done when
LNS-1 … LNS-5 are green on the device with every control failing its gate (`CONTROL FAILS`); or a gate is recorded as open
with its numbers (then its acceptance point of F17.4 is not met and the roadmap task stays unticked); the residue table
has no empty row. The forced-Apple9 variants of the same keys are run by ticket 91.

## Out of scope
The grading gates (ticket 49). The cost of the passes (ticket 49c). The fused chain (tickets 52 to 54). The smoke at merge
(gate LNS-S1) and the curve-check and hot-reload gates of ticket 46 (LNS-R1, LNS-R2). The identity with grain 0 against
the frozen baselines (gate CHN-1 of ticket 07b). Any change of a threshold rule (tickets 40, 40b).
