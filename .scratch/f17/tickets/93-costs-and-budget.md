```json plan-ticket
{
 "id": "93",
 "title": "Budget of the roadmap exit: the whole post chain plus reconstruction against 2.0 ms at the T2 preset, the cost with every effect off, the forced-Apple9 rows recorded, no hitch",
 "epic": "F17.9",
 "kind": "gate",
 "roadmap": [
  "F17.1",
  "F17.2",
  "F17.3",
  "F17.4",
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "93b",
   "why": "the tool tools/f17_budget.py, its keys and its evaluators are the whole measurement: this ticket defines no unit list, window or control"
  },
  {
   "id": "03c",
   "why": "the three preset rows of decision D17"
  },
  {
   "id": "54b",
   "why": "the fused-pass verdict (gate FUS-2) is recorded: the chain mode the binary runs by default is the one the budget judges"
  },
  {
   "id": "46",
   "why": "grain is inside the display kernel the budget counts"
  },
  {
   "id": "15",
   "why": "the dirt image tools/testdata/f17_dirt128.png is in the effect set"
  },
  {
   "id": "47b",
   "why": "the look table tools/testdata/f17_look33.cube is in the effect set"
  },
  {
   "id": "38b",
   "why": "gate MBL-9 is the motion-blur cost on a moving image, reported beside the budget"
  },
  {
   "id": "01",
   "why": "build/f17-base/phosphor is the 'before' arm of gate CST-2"
  },
  {
   "id": "92",
   "why": "the archive of the reference build holds the F17 pipelines: the band tool refuses a run with an archive miss, and a miss inside the window would be a compile, not a cost"
  },
  {
   "id": "90",
   "why": "a cost difference with every effect off is interpreted only after the captures are shown identical"
  },
  {
   "id": "90b",
   "why": "the option set ALL_ON typed in the argv of gate CST-5 is the line its command options --all prints"
  }
 ],
 "needs": ["gpu-window", "quiet-window"],
 "decisions": [
  "D16",
  "D17"
 ],
 "lane": "closure",
 "owns": [
  ".scratch/f17/budget.md"
 ],
 "anchors": [
  {
   "file": "docs/ROADMAP.md",
   "find": "**Uscita**: post completo entro 2 ms su T0 incluso MetalFX.",
   "why": "the exit line: on T0, which is not available; on this device the statement is the T2 preset of decision D16 and the line itself has no checkbox"
  },
  {
   "file": "docs/perf-log.md",
   "find": "p50, 2 run): 2,92 / 6,11 / 11,81 ms per 4000 / 8000 / 16000 iterazioni",
   "why": "the recorded cost of the known-cost pass: the source of the iteration counts of the control keys; the control measures both values again and trusts neither"
  },
  {
   "file": "tools/f16_band.py",
   "find": "6 invalid run, 7 void (disturbed window), 75 no quiet window.",
   "why": "the exits of the band tool gate CST-2 goes through: a disturbed window is void, never a result"
  }
 ],
 "tests": [],
 "gates": [
  {
   "id": "CST-1",
   "level": "L3",
   "metric": "budget_ms of tools/f17_budget.py (ticket 93b): per run the sum of gpu_ms.p50 over the timed units made only of post passes (every 'Post ' pass, the exposure metering, the reconstruction of the row, Display tone map; a run in which Histogram clear, Luminance histogram, Exposure, Display tone map or Post pre-exposure is not a summed member is invalid), every effect on, chain mode of the binary default, window MEASURE of ticket 50 (256 frames after 384 warm-up frames, saturated clocks, serial timing), at the T2 preset 2560x1440 to 3840x2160; per row the median of three repetitions; judged rows: temporal (a) and denoised (b) of decision D17",
   "threshold": "median of rows (a) and (b) not above 2.0 ms on the M5 Max (decision D16, owner); the native row, the fused-mode keys and the forced-Apple9 rows are recorded and not judged; T0 stays EXTERNAL_VALIDATION_PENDING",
   "threshold_value": 2.0,
   "control": "command measure --control known-cost (review findings 93/B1, 93b/B1): the keys budget-temporal-known-n and -2n add the known-cost pass at n and 2n iterations and count it as a budget pass, so their budget_ms is measured, never added by hand; the pass must scale (ratio between 1.5 and 2.5) and the measured sum must move with it ((budget_ms(2n) - budget_ms(n)) / (known_ms(2n) - known_ms(n)) between 0.5 and 1.5), else the control is invalid (exit 6); then the gate's own judgement applied to budget_ms of the 2n run must be red (exit 1). Inside the gate run itself every key also has the runner control dof-off, which must be cheaper or the run is invalid (bloom-off is refused by ticket 03a beside the dirt path, review finding 93b/B2)",
   "argv": [
    "{PY}",
    "tools/f17_budget.py",
    "measure",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--repeat",
    "3",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_budget.py",
    "measure",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}/control",
    "--control",
    "known-cost",
    "--wait-lock"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS CST-1 known-cost",
   "timeout": 3600
  },
  {
   "id": "CST-2",
   "level": "L3",
   "metric": "with every F17 option at its default on the Sponza D2 scene of tools/f16_band.py: median over the paired replicas of the GPU p95 frame-time difference between the tip binary and the baseline binary of ticket 01, with the baseline measured against itself as the A/A arm (command off-cost of ticket 93b)",
   "threshold": "inside the band of 0.10 ms (F16 decision 13, the band of that tool) and the A/A arm inside the same band; a disturbed window is void (exit 7) and is run again, never read",
   "threshold_value": 0.1,
   "control": "command off-cost --control: the tip binary with --debug-gpu-cost 4000 as the control arm must be outside the band (the band tool exits 1); inside the band means the comparison cannot see a cost of that size",
   "argv": [
    "{PY}",
    "tools/f17_budget.py",
    "off-cost",
    "--binary",
    "{APP}",
    "--base",
    "build/f17-base/phosphor",
    "--out",
    "{OUT}/band"
   ],
   "expect_exit": 0,
   "control_argv": [
    "{PY}",
    "tools/f17_budget.py",
    "off-cost",
    "--binary",
    "{APP}",
    "--base",
    "build/f17-base/phosphor",
    "--out",
    "{OUT}/band-control",
    "--control"
   ],
   "control_expect_exit": 1,
   "timeout": 5400
  },
  {
   "id": "CST-4",
   "level": "L3",
   "metric": "the three budget rows with --force-family apple9 (keys budget-<row>@apple9-budget of ticket 93b), three repetitions: validity of every run (every stage present, full frames, 0 allocations, render size of the preset) and hardware.effective_capabilities of every report; a quiet-window row because it runs the timing window of the budget keys, judged on validity only (review finding 93/m1)",
   "threshold": "three valid repetitions per row and effective_capabilities apple9 in every report; the times are recorded beside the native rows and compared with no number (decision D16: reported separately; a forced run on an M5 is not an M3 measurement)",
   "control": "the evaluator control native-report of key budget-temporal@apple9-budget: the family check repeated on the same report with the effective capabilities replaced by the physical family must fail (a run that lost the option would be refused)",
   "argv": [
    "{PY}",
    "tools/f17_budget.py",
    "measure",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--repeat",
    "3",
    "--variant",
    "apple9-budget",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}/r1",
    "--key",
    "budget-temporal@apple9-budget",
    "--control",
    "native-report"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS budget-temporal@apple9-budget native-report",
   "timeout": 3600
  },
  {
   "id": "CST-5",
   "level": "L3",
   "metric": "tools/hitch_check.sh on the reference build with every F17 effect on (the option set ALL_ON of ticket 90b appended to the application arguments): the number of bench switches the application reports as hitches over 300 frames with a switch every 20, pipelines served by the archive of ticket 92",
   "threshold": "0 switches with hitches (the script prints 'OK: no hitches' and exits 0)",
   "threshold_value": 0,
   "control": "the same command with --pipeline-sync --no-pipeline-archive appended: every pipeline is then compiled inside the frame that first requests it, the switch frames are long, and the script must print FAIL with a count above 0 and exit 1",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "bash",
    "tools/hitch_check.sh",
    "build/f16-reference",
    "300",
    "--bloom",
    "on",
    "--dof",
    "on",
    "--motion-blur",
    "on",
    "--chromatic-aberration",
    "0.5",
    "--vignette",
    "0.5",
    "--grade-lut",
    "tools/testdata/f17_identity33.cube",
    "--grain",
    "0.5",
    "--bloom-dirt",
    "tools/testdata/f17_dirt128.png",
    "--bloom-dirt-intensity",
    "1"
   ],
   "expect_exit": 0,
   "expect_regex": "^OK: no hitches",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "bash",
    "tools/hitch_check.sh",
    "build/f16-reference",
    "300",
    "--bloom",
    "on",
    "--dof",
    "on",
    "--motion-blur",
    "on",
    "--chromatic-aberration",
    "0.5",
    "--vignette",
    "0.5",
    "--grade-lut",
    "tools/testdata/f17_identity33.cube",
    "--grain",
    "0.5",
    "--bloom-dirt",
    "tools/testdata/f17_dirt128.png",
    "--bloom-dirt-intensity",
    "1",
    "--pipeline-sync",
    "--no-pipeline-archive"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^FAIL: [1-9][0-9]* switch",
   "timeout": 900
  }
 ],
 "state": "reviewed"
}
```

## Objective
The statement of the roadmap exit that this device can make — the whole post chain plus reconstruction within 2.0 ms at
the T2 preset, decision D16 — is measured once, by one tool, with a control that is able to fail, and reported with its
limits. The same quiet window measures that the phase costs nothing when every effect is off.

## What is measured, and by what
- **Decisions D16 and D17 are owner decisions** (`needs: owner`). The number 2.0 ms, the preset (2560 × 1440 rendered,
  3840 × 2160 output), the three repetitions and the rows come from them; this ticket changes none.
- **One definition** (review findings 93/B1, 93/B2, 93/M1, 93/M2). Units, effects, window, statistic and controls are
  the Contracts of ticket 93b and are not repeated here. In one sentence: every effect on, the chain mode the binary runs
  by default after the verdict of ticket 54b, the window `MEASURE` of ticket 50, the sum over the units made only of
  `Post ` passes, exposure metering, the reconstruction of the row and `Display tone map`.
- **The gate can pass and can fail.** It passes when the median of rows (a) and (b) is not above the value; it fails
  when one is above. The control proves the second on a sum the tool measures (review findings 93/B1, 93b/B1): two runs
  of row (a) with `--debug-gpu-cost` at n and 2n iterations count the `Known cost` unit as a budget pass; the unit must
  scale with its iteration count (trust of the timing), the measured `budget_ms` must move by about the same amount
  (proof that the sum contains a unit the rule attributes, not a number added by hand), and the gate's own judgement of
  the 2n sum must be red. Inside every run the control `dof-off` must be cheaper (rule R7: the cost-gate control is the
  same run with the effect off; `bloom-off` is refused by ticket 03a while the dirt path is in the argv, review finding
  93/B2). An evaluator that drops a whole unit (an exposure pass, the reconstruction of row (b)) fails the run through the
  required members of ticket 93b, not through this control.
- **A red CST-1 is a result, not a defect of this ticket.** It is recorded with the per-pass table; the exit is then not
  accepted (ticket 96) and the table says which unit to look at. No pass is optimised here.
- **The exit line cannot be "ticked"** (review finding 93/m1): it has no checkbox and names T0 (first anchor). A green
  CST-1 is `DEVELOPMENT_ACCEPTED` on the M5 Max for the T2 preset; T0 is `EXTERNAL_VALIDATION_PENDING`. Ticket 96 writes
  both.
- **Forced Apple9** (review finding 93/M6): recorded, not judged — gate CST-4 checks only that the runs are valid and
  really ran with the Apple9 effective capabilities. It sits in this quiet-window ticket because it runs the timing window
  of the budget keys three times (rule R7: such a ticket holds only quiet-window gates); conventions rule R12 lists
  CST-4 among the timing gates of this ticket (CST-1, CST-2, CST-4, CST-5; CST-4 measured in the window, judged on
  validity only), amending R11 (review findings 93/m1 of rounds 2 and 3).
- **Only timing gates here** (rule R7; review finding 93/M4). The allocation and heap check (gate CHN-8j) is in
  ticket 94. Gate CST-2 came from ticket 90 for the same reason (review finding 90/M2), and the hitch row (gate CST-5) is
  here because a hitch is a frame-time judgement (review finding 92/M3).
- **Limits stated in the record.** (1) The preset scene is the procedural bench of ticket 03c; if nothing moves in it,
  motion blur takes its cheap path. The record therefore puts gate MBL-9 (ticket 38b: motion blur on a moving image, native
  3840 × 2160) beside the budget, and says that the two were not measured in one frame. (2) Particles are in no row.
  (3) The fused mode is measured beside the default mode; a fused mode that is cheaper but was rejected by ticket 54b does
  not change the judged number.
- **Files** (review finding 93/M5): this ticket writes `.scratch/f17/budget.md` and nothing tracked under `docs/`;
  `docs/perf-log.md` is written once by ticket 96 from this record. `tools/perf_record.sh` is not used (it runs every
  bench and appends to the history files; it cannot measure a preset row).

## Steps
### Step 1 — Preconditions (CPU)
- **Do:** `{PY} tools/phase_status.py check-thresholds --phase f17 tools/f17_thresholds.json` (the value of CST-1 is in the file).
  `{PY} tools/f17_check.py plan --only budget-native --only budget-temporal --only budget-denoised --only
  budget-native-fused --only budget-temporal-fused --only budget-denoised-fused --only budget-temporal-known-n --only
  budget-temporal-known-2n --argv-json build/f17-args/93.json`, the same with `--variant apple9-budget` into
  `build/f17-args/93-apple9.json`, then `{ARGS}` on both files. Read `.scratch/f17/rehearsal/FUS-2.json` (ticket 54b) and
  write the chain mode it records into the record of step 5.
- **Green:** `check-thresholds` exits 0; the checker prints `0 refused` twice.
- When ticket 54b recorded `adopt` and its follow-up changed the default chain mode, nothing changes here: the keys carry
  no `--post-chain` and the report of every run states the mode (`post.chain`).

### Step 2 — CST-1 in a quiet window
- **Do:** The orchestrator takes the quiet window (no build, no agent, no other benchmark; display on, AC power) and runs
  `["python3", "-I", "tools/f16_gates.py", "--phase", "f17", "--ticket", "93", "--only", "CST-1"]`.
- **Green:** three valid repetitions; one line `BUDGET budget-temporal <m> ms <= 2.0 ms` and one for `budget-denoised`;
  `GREEN`; the control prints `KNOWN COST n <a> ms, 2n <b> ms, ratio <r>`, `BUDGET SUM n <x> ms, 2n <y> ms, moved <d> ms
  for <k> ms` and `CONTROL FAILS CST-1 known-cost`.
- `INVALID …` (exit 6) is not a verdict: the reason is fixed or reported and the gate is run again. `RED (exit 1)` is a
  verdict: go to step 6 with it. A control that ends `INVALID: the budget sum does not contain the known cost` means the
  sum the gate judges does not follow a GPU cost the rule attributes to it: the gate is non-discriminating, a defect of
  ticket 93b, reported with the two `budget_ms` and `known_ms` pairs. A control that prints `control not detected` means
  the measured 2n sum is not above the value: report the numbers; the fix is a larger `KNOWN_N` in ticket 93b, never a
  changed threshold.

### Step 3 — CST-4: the forced-Apple9 rows
- **Do:** In the same window: the gate command with `--only CST-4`.
- **Green:** `GREEN` (three valid repetitions per row), three `RECORDED` lines, and the control prints `CONTROL FAILS
  budget-temporal@apple9-budget native-report`.

### Step 4 — CST-2: nothing costs with every effect off
- **Do:** The gate command with `--only CST-2` (the band tool takes its own quiet gate and rests between runs).
- **Green:** exit 0 (band met, A/A inside the band); the control exits 1.
- Exit 7 (void) or 75 (no quiet window): wait and run again; nothing is read from such a run. Exit 1: the tip costs more
  than the band with every effect off — report the per-pass differences the tool prints; it is a defect of the phase
  (the chain must be absent, decision D14), not a threshold to move.

### Step 5 — CST-5: no hitch when the effects are switched on with the benches
- **Do:** `{PY} tools/f17_tip_check.py options --all` and compare its line with the eighteen option tokens of the argv of
  CST-5 (they must be equal, in order). Then, in the quiet window: the gate command with `--only CST-5`.
- **Green:** the two lists are equal; `OK: no hitches`; the control prints `FAIL: <n> switch(es) with hitches`.
- The control is unverified until it runs: if synchronous compilation without the archive causes no hitch on this
  device, the gate is recorded as non-discriminating (not green) with the `SWITCH` and `PIPELINES` lines of both runs,
  and the hand-off says that the hitch statement of this phase rests on gate CHN-7c alone (the F17 pipelines are archive
  hits). A red gate is reported with the frame trace the script names.

### Step 6 — Record
- **Do:** Write `.scratch/f17/budget.md`: device, OS build, commit, power and display state; the content of
  `record.json` of CST-1 and CST-4; per row the table `{PY} tools/f17_budget.py table --runs
  build/f17-gates/93/CST-1/out/r1 build/f17-gates/93/CST-1/out/r2 build/f17-gates/93/CST-1/out/r3` prints; the known-cost
  line; the result and the paired deltas of CST-2; the `SWITCH` line of CST-5; MBL-9 as measured by ticket 38b; the three limits above; the sentence
  on T0.
- **Green:** every number of the file stands next to the command that printed it; rows are named after what the report
  says ran (`rendering.upscaler_effective`, and `lighting.denoise_effective` or `none` when the report has no `lighting`
  object, as for the UNLIT rows native and temporal; review finding 93/m2), as decision D17 asks.

## Done when
CST-1, CST-2, CST-4 and CST-5 are green with their controls failing as declared, or a red gate is recorded with its table; the
record is committed. This ticket ticks nothing and edits no file under `docs/`.

## Out of scope
The tool, the keys and the unit list (ticket 93b). Allocations and heap bytes (gate CHN-8j, ticket 94). Certifying T0.
Optimising a pass (a measured bottleneck selects an OPT candidate: a separate decision). A budget preset with a moving
camera (a request to ticket 03c).
