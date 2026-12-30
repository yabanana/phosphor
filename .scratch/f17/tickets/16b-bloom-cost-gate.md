```json plan-ticket
{
 "id": "16b",
 "title": "Gate BLM-4: GPU time of the bloom level chain at 3840x2160 in a quiet window, against the bloom share of the post budget",
 "epic": "F17.1",
 "kind": "gate",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "16",
   "why": "the image gates BLM-1, BLM-2, BLM-3, BLM-7 and BLM-8 must be green at the same tip: the time of a chain that filters wrongly is not a result, and BLM-7 green is what says the twelve measured passes are the specified ones"
  },
  {
   "id": "15",
   "why": "the key bloom-cost, its control bloom-off and the evaluator evaluate_cost (stdlib only, so the gate starts with {PY}) are registered there"
  },
  {
   "id": "00b",
   "why": "it generates tools/f17_thresholds.json, the file the runner reads, from the gate object this ticket freezes, and builds the manifest row that runs this gate under the heavy lock"
  }
 ],
 "needs": ["gpu-window", "quiet-window"],
 "decisions": [
  "D16",
  "D17"
 ],
 "lane": "bloom",
 "owns": [
  ".scratch/f17/rehearsal/BLM-4.json",
  ".scratch/f17/rehearsal/BLM-4.md"
 ],
 "anchors": [
  {
   "file": "docs/perf-log.md",
   "find": "# Phosphor — Perf log",
   "why": "the log ticket 96 writes once from this ticket's record and table (rule R10); read only here"
  }
 ],
 "tests": [],
 "gates": [
  {
   "id": "BLM-4",
   "level": "L3",
   "metric": "sum of gpu_ms.p50 of the twelve units named Post bloom ... (six down, five up, the composite) over 300 frames at 3840x2160 after 120 warm-up frames, --no-vsync --gpu-timing-serial, fixture impulse; gpu_allocations 0. The gate row is one run; the recorded value is the median of three repetitions in one quiet window (step 2)",
   "threshold": "0.176 ms: the bloom slice 0.22·E, E = max(2.0 - R, 0.8) = 0.8 ms with R = 6.7529 ms, the record of spike S8 in .scratch/f17/spikes.md (2026-12-18; decision D16 item 4: R > 1.2 ms)",
   "threshold_value": 0.176,
   "control": "the control run bloom-off replaces --bloom on by --bloom off: no Post bloom unit exists and the evaluator must fail with bloom absent, never a cost of 0 ms that passes (rule R7: the control of a cost gate is the same run with the effect off)",
   "argv": ["{PY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/BLM-4", "--only", "bloom-cost", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/BLM-4", "--key", "bloom-cost", "--control", "bloom-off"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS bloom-cost bloom-off",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The fourth acceptance point of roadmap task F17.1, the cost of the level chain, is a device gate under the bloom prefix
(conventions rule R4, open item M7): the GPU time of the twelve bloom passes at 3840×2160, with the bloom share of the
budget line of decision D16 as the threshold and a control that proves the measured units exist.

## Why this gate has its own ticket
A ticket that lists `quiet-window` runs every one of its gates under `tools/heavy_lock.py` with weight 2 (tickets 00a and
00b), which is reserved for timing windows, and its `needs` hold for the whole ticket (conventions rule R7: "A ticket with
a `quiet-window` gate holds only such gates"). The seven image gates of ticket 16 must take neither the heavy lock nor the
wait for the owner's number; this gate needs both (review 16-r1, M1).

## What is measured
- Key `bloom-cost` of ticket 15: the fixture `impulse` at 3840×2160, `--bloom on` with the default six levels,
  `--upscaler native`, `--no-vsync --gpu-timing-serial --warmup 120 --frames 300`, output `report`. A fixture run is used
  because its content does not depend on scene loading and it exists at any resolution. The formulas of ticket 11 are
  fixed sums without a branch on the data; whether the time of an impulse frame equals the time of a frame with real
  content (lossless compression of the level textures, cache behaviour) is **not measured here**: the bloom units on the
  three budget presets are in the per-pass table of gate FUS-0 (ticket 50b), and a difference between the two is
  reported there.
- The value of a run is the sum of `gpu_ms.p50` of the twelve units `Post bloom down 0 … 5`, `Post bloom up 4 … 0` and
  `Post bloom composite` of `report["passes"]` (per-pass times are exclusive contributions to the queue timeline, so
  their sum is the stage's span); the evaluator also requires `report["post"]["bloom"]["present"]`, every one of the
  twelve units with `frames > 0`, and `gpu_allocations` 0 (rule O7).
- The evaluator imports no numpy (ticket 15, test `test_15_cost_key_runs_without_numpy`), so the gate command starts with
  `{PY}` (review 16-r1, M2). `run … --wait-lock` takes `tools/gpu_lock.py` itself; the heavy lock is taken by the manifest
  row (ticket 00b) or, in step 2, by the orchestrator; the command is never wrapped in a lock tool by hand.
- The control `bloom-off` replaces `--bloom on` by `--bloom off`: the report then holds no `Post bloom` unit and the
  evaluator must fail with `bloom absent`. That the timing itself can be trusted (a known-cost pass measured through
  `--debug-gpu-cost`) is a chain-level control of ticket 93 and is not repeated per effect.
- Filled on 2026-12-18 from the record of spike S8 (`.scratch/f17/spikes.md`: `R` = 6.7529 ms > 1.2 ms, so `E` = 0.8 ms):
  the threshold is 0.176 ms; step 1 recomputes it with its command and must print the same number. It was **open:** the bloom slice of decision D16 as decided 2026-12-18 (owner batch P08): `0.22·E` with
  `E = max(2.0 − R, 0.8)` ms and `R` from the record of spike S8 of ticket P09. No time of another device is quoted here: a number that was not measured on the available
  device is not a fact.
- What the result is and is not: a measurement on the M5 Max (`DEVELOPMENT_ACCEPTED` scope). The key has no `@apple9`
  variant (ticket 15: a forced-Apple9 time on this device is not an Apple9 measurement).
- The manifest row of BLM-4 is the single run of the `argv` above (state green or red). The three repetitions and the
  record are steps 2 and 3 of this ticket and are run before it; ticket 09a renames an existing non-empty `--out` folder
  to `<folder>.stale-<k>`. The commit and the `binary_sha256` of the three `results.json` (ticket 09a writes that field)
  identify the build, the same for the three runs; each repetition is identified by the name its folder had when the
  record was written (`build/f17-check/BLM-4`, `build/f17-check/BLM-4-r2`, `build/f17-check/BLM-4-r3`) together with its
  own sum of the twelve units, both written in the table of step 3. A later manifest run may rename the first folder to
  `build/f17-check/BLM-4.stale-<k>`: the table, not the path, is the evidence (review 16b-r2, m1).

## Steps
### Step 1 — Preconditions and the threshold (no GPU)
- **Do:** Check that ticket 16 reported BLM-1, BLM-2, BLM-3, BLM-7 and BLM-8 green at the same tip. Write
  `.scratch/f17/rehearsal/BLM-4.json` in the format of conventions rule R4: `gate` = `BLM-4`, `threshold` = the bloom
  slice of D16 in milliseconds, `python3 -I -c "R=<R of the S8 record>; print(0.22*max(2.0-R, 0.8))"` with `R` read from the S8 entry of `.scratch/f17/spikes.md`, `command` = that
  command and the S8 entry (stop when S8 has no recorded `R`: the gate cannot be frozen), `value`, `control_value` and `noise` = `null` until step 3 fills them. Copy the number into
  `threshold_value` of the gate object above and rewrite `threshold` as the text of that number and its source;
  regenerate the threshold file with the command of ticket 00b, then
  `{PY} tools/phase_status.py check-thresholds --phase f17 tools/f17_thresholds.json`. Run
  `{PY} tools/f17_check.py plan --only bloom-cost --argv-json build/f17-args/16b.json` and `{ARGS}` on that file.
- **Green:** the gate holds no `open:` and has a `threshold_value`; `check-thresholds` exits 0; `{ARGS}` prints `ACCEPT`
  for `bloom-cost` and for `bloom-cost#bloom-off`. Without the owner's share the gate cannot be frozen: stop and say so
  (the acceptance point "cost of the chain" of F17.1 then stays open and the roadmap task unticked).

### Step 2 — Measure in a quiet window
- **Do:** In a quiet window (no agent, build, solver or other benchmark; display on; power state recorded with
  `["pmset", "-g", "batt"]`; the orchestrator holds `tools/heavy_lock.py` weight 2 around this step, conventions rule
  R7; the runner itself takes only the GPU lock) run the `argv` of BLM-4 three times with the output folders
  `build/f17-check/BLM-4`, `build/f17-check/BLM-4-r2`, `build/f17-check/BLM-4-r3`, then the `control_argv`.
- **Green:** the three runs print `GREEN` and exit 0; the control prints `CONTROL FAILS bloom-cost bloom-off` and exits
  1; `gpu_allocations` is 0 in the three reports. A red run is quoted with its reason (`bloom absent`, `missing unit
  <name>`, a cost above the threshold, `gpu allocations <n>`): it is never fixed by the threshold.

### Step 3 — Record and table
- **Do:** Write into `.scratch/f17/rehearsal/BLM-4.md` a table with chip, OS build, commit, the power state, the twelve
  units (p50, p95, `dram_bytes`) of each repetition, the three sums and their median (ticket 96 copies it into `docs/perf-log.md`; rule R10: no other ticket edits that log); fill `value`, `control_value` and `noise` of
  `BLM-4.json` with the median of the three sums, the reason the control failed with (`bloom absent`) and the spread
  `(max − min) / median`, and add the commit, the `binary_sha256` of the build, and for each repetition its folder name
  and its sum to its `command` text. Add the row "cost of the chain"
  to the residue table of the epic handoff `.scratch/f17/handoff/F17.1.md` (step 5 of ticket 16 left it open): gate, median, threshold, control result.
- **Green:** the median sum is at or below the threshold and the record and the table exist. When the spread exceeds one
  third of the distance between the median and the threshold the gate is not decided: repeat steps 2 and 3 in another
  quiet window and report both sets. A set of three values with two clusters (the machine was not quiet) is not a
  result. A median above the threshold is reported as a miss with the per-pass table, the most expensive pass named with
  its share; the roadmap task then stays unticked.

## Done when
BLM-4 is green in three repetitions with its control failing (`CONTROL FAILS bloom-cost bloom-off`), the record
`.scratch/f17/rehearsal/BLM-4.json` is filled and the table is in `.scratch/f17/rehearsal/BLM-4.md`; or the gate is reported as open
(no owner share) or as a miss with its numbers, and the acceptance point "cost of the chain" of F17.1 is listed as not
met (orchestrator, L3, quiet window).

## Out of scope
The image gates of the bloom (ticket 16). The cost of the complete chain on the budget presets and the 2.0 ms verdict
(tickets 50, 50b and 93). The trust of the per-pass timing (`--debug-gpu-cost`, ticket 93). A forced-Apple9 time. Any
optimisation of the level chain: a miss is reported, a candidate is a new ticket with a measured bottleneck first.
