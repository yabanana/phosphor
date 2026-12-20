```json plan-ticket
{
 "id": "50b",
 "title": "Gate FUS-0: the cost of the explicit chain measured on the three budget presets, per pass, with bytes (rule O1 baseline)",
 "epic": "F17.5",
 "kind": "gate",
 "roadmap": [
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "50",
   "why": "the keys fused-baseline-*, the evaluator and the record command this gate runs"
  },
  {
   "id": "16",
   "why": "the bloom stage must be green on the device before its cost is a baseline (the image gates of ticket 16; the bloom's own cost gate BLM-4 of ticket 16b is not needed here: this gate records, it does not judge a share)"
  },
  {
   "id": "29",
   "why": "the depth-of-field stage must be green on the device before its cost is a baseline"
  },
  {
   "id": "38",
   "why": "the motion blur stage must be green on the device before its cost is a baseline"
  },
  {
   "id": "49",
   "why": "the grade (look table) must be green on the device before its cost is a baseline"
  },
  {
   "id": "49b",
   "why": "chromatic aberration and vignette must be green on the device before their cost is a baseline"
  }
 ],
 "needs": ["gpu-window", "quiet-window"],
 "decisions": [
  "D13",
  "D17"
 ],
 "lane": "fusion",
 "owns": [
  ".scratch/f17/rehearsal/FUS-0.json",
  ".scratch/f17/rehearsal/FUS-0.md"
 ],
 "tests": [],
 "gates": [
  {
   "id": "FUS-0",
   "level": "L3",
   "metric": "the three keys fused-baseline-native, fused-baseline-temporal, fused-baseline-denoised are green: explicit chain, every stage present, every Post unit timed in all measured frames, GPU allocations 0, render size 2560x1440. The gate row is one run (folder -r1); the record is built from three repetitions (steps 1 to 3)",
   "threshold": "none: a recorded baseline, not a bound. The numbers it produces (median and spread of post_ms per key) are the reference of gate FUS-2 (ticket 54b)",
   "threshold_value": null,
   "control": "the control bloom-off of key fused-baseline-native: without the bloom units the evaluator must report 'bloom absent'",
   "argv": ["{PY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/FUS-0-r1", "--only", "fused-baseline-native", "--only", "fused-baseline-temporal", "--only", "fused-baseline-denoised", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/FUS-0-r1", "--key", "fused-baseline-native", "--control", "bloom-off"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS fused-baseline-native bloom-off",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The cost of the explicit post chain is measured before any fused kernel is judged: per pass and per preset, GPU time and
estimated DRAM bytes, with the run-to-run spread. Rule O1 asks for exactly this baseline before a fusion is adopted.

## What the manifest row runs
The gate object holds one command, with `--out build/f17-check/FUS-0-r1`: ticket 00b builds one manifest row from it, so
the final battery runs that command **once**, and its state (green or red) is the state of the row. The three
repetitions and the record are steps 1 to 3 of this ticket and are run before the battery. Ticket 09a renames an existing
non-empty `--out` folder to `<folder>.stale-<k>`, so the battery run moves the first of the three folders: the three runs
of the record are identified in the table `.scratch/f17/rehearsal/FUS-0.md` (step 3), never by a path alone (review
50b-r1, m1; review 50b-r2, m1): the commit and the `binary_sha256` of the three `results.json` identify the build, the
same for the three runs; each repetition is identified by the name its folder had when the record was written
(`build/f17-check/FUS-0-r1`, `-r2`, `-r3`) together with its own `post_ms` per key, both written in the table.
`threshold_value` is `null`: the gate has no fixed number (conventions rule R7).

## Steps
### Step 1 — Three measured runs
- **Do:** In a quiet window (no build, no other benchmark, display on, mains power: quote the output of
  `["pmset", "-g", "batt"]`; the orchestrator holds `tools/heavy_lock.py` weight 2 around this step, conventions rule R7;
  the runner itself takes only the GPU lock through `--wait-lock`) run the `argv` of FUS-0 three
  times with `--out build/f17-check/FUS-0-r1`, `…-r2`, `…-r3`.
- **Green:** each run ends with the line `GREEN` and exit 0.
- **Stop if:** a run is red: quote the reason of the key. The reasons and what they mean: `<stage> absent` (a stage did not
  come up on that preset: a defect of the stage's ticket, not a cheaper chain); `render size …` (the preset did not render
  2560 × 1440: report to ticket 03c); `<unit>: <n> of <m> frames` (a pass is missing in some frames, the sum would be
  wrong); `gpu allocations <n>` (rule O7); a refusal of the launch (`EXIT 1` with `Invalid arguments`: quote it, the row
  belongs to ticket 03c). Do not change a key to make the run green.

### Step 2 — The control
- **Do:** Run the `control_argv` of FUS-0 on the first run folder.
- **Green:** exit 1 and the line `CONTROL FAILS fused-baseline-native bloom-off`: with bloom off the evaluator reported
  `bloom absent`.
- **Stop if:** exit 0 (the evaluator accepts a chain with a missing stage: every sum of step 1 is then unproven).

### Step 3 — The record and the per-pass table
- **Do:** Run `{PY} tools/f17_chain_cost.py record --gate FUS-0 --runs build/f17-check/FUS-0-r1 build/f17-check/FUS-0-r2
  build/f17-check/FUS-0-r3 --out .scratch/f17/rehearsal/FUS-0.json`. Write into `.scratch/f17/rehearsal/FUS-0.md` the tables it prints
  (ticket 96 copies them into `docs/perf-log.md`; rule R10: no other ticket edits that log; per preset: every `Post ` unit with p50, p95 and `dram_bytes`, the sum `post_ms`, the frame sum), with chip, OS, the
  commit, the three argv, the spread per preset and, for the row `denoised`, the value of `reconstruction` (decision D17
  as amended: the row is named after the reconstruction the report states).
- **Green:** the record exists with one `value`, `noise` and `control_value` per key; the table is in `.scratch/f17/rehearsal/FUS-0.md`
  and names the commit and the `binary_sha256` of the build (ticket 09a writes that field into each `results.json`) and,
  for each repetition, its folder name at the time of the record and its `post_ms` per key: that pair is what identifies
  each run after the battery has renamed the folder `FUS-0-r1` to `FUS-0-r1.stale-<k>`.
- **Stop if:** the spread of a key is above the gain a fusion could plausibly show — do not judge it here; write the spread
  and say so in the hand-off: gate FUS-2 (ticket 54b) refuses to conclude when the gain is below the spread.

## Done when
FUS-0 is green three times with its control red, the record `.scratch/f17/rehearsal/FUS-0.json` and the per-pass table
`.scratch/f17/rehearsal/FUS-0.md` exist (orchestrator, L3, quiet window). No budget verdict is given here.

## Out of scope
The 2.0 ms verdict of decision D16 (ticket 93). The fused chain and its comparison (tickets 52, 53, 54, 54b). The forced-Apple9
row (ticket 91 runs the same keys with `--variant apple9` if the runner offers the variant for these keys; this ticket
measures the native family only).
