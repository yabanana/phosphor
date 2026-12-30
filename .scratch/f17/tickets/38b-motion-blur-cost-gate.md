```json plan-ticket
{
 "id": "38b",
 "title": "Motion blur cost gate MBL-9: the GPU time of the four passes at 3840x2160 on a scene that stays in view, in a quiet window",
 "epic": "F17.3",
 "kind": "gate",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "34",
   "why": "the stage whose four timed units the gate sums: tile side R (decision D09, ticket 33), and the tile-maximum form and threadgroup shape that spike S7 chose, recorded by ticket 34"
  },
  {
   "id": "37",
   "why": "the keys motion-blur-cost, motion-blur-cost-samples and motion-blur-cost-coverage and their evaluators evaluate_cost, evaluate_cost_rises and evaluate_coverage"
  },
  {
   "id": "35b",
   "why": "the scene mb-camera on the host of --post-scene, with the periodic camera path of ticket 35 that keeps the scene in view for 420 frames"
  },
  {
   "id": "09a",
   "why": "tools/f17_check.py, whose modes run and control are the argv and the control_argv of the gate, and its reader of the report"
  },
  {
   "id": "00b",
   "why": "it generates tools/f17_thresholds.json from the threshold_value of the gate object below"
  },
  {
   "id": "38",
   "why": "the cost of a stage is measured only after its image gates are green: a time of a wrong image is not a result"
  }
 ],
 "needs": ["gpu-window", "quiet-window", "spike"],
 "decisions": [
  "D16"
 ],
 "lane": "motion-blur",
 "owns": [
  ".scratch/f17/rehearsal/MBL-9.md"
 ],
 "tests": [],
 "gates": [
  {
   "id": "MBL-9",
   "level": "L3",
   "metric": "cost of the effect, key motion-blur-cost: the sum of gpu_ms.p50 of the timed units of Post blur vector, Post blur tile max, Post blur neighbour max and Post motion blur over 300 frames after 120 warm-up frames on mb-camera (periodic camera path) at 3840x2160 native, --no-vsync --gpu-timing-serial, each of three repetitions in a quiet window; gpu_allocations 0; key motion-blur-cost-samples: with 32 samples the p50 of Post motion blur is higher than with the default 12; key motion-blur-cost-coverage: on frame 200 of the same scene at the same resolution at least 0.42 of the pixels have a neighbour maximum longer than 1 + 2^-10 pixels (signal 27, MOVING_MIN_PX of ticket 37 item 11)",
   "threshold": "0.176 ms: the motion blur slice 0.22·E for 3840 × 2160 native, E = max(2.0 - R, 0.8) = 0.8 ms with R = 6.7529 ms, the record of spike S8 in .scratch/f17/spikes.md (2026-12-18; decision D16 item 4: R > 1.2 ms)",
   "threshold_value": 0.176,
   "control": "the control run motion-blur-off replaces --motion-blur on by --motion-blur off: no motion blur unit exists and the evaluator must fail with 'motion blur absent', never with a cost of 0 ms that passes",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/MBL-9", "--only", "motion-blur-cost", "--only", "motion-blur-cost-samples", "--only", "motion-blur-cost-coverage", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/MBL-9", "--key", "motion-blur-cost", "--control", "motion-blur-off"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS motion-blur-cost motion-blur-off",
   "timeout": 3000
  }
 ],
 "state": "reviewed"
}
```

## Objective
The GPU time of motion blur is a device gate under the effect's own prefix (conventions rule R4, open item M7: `CST-n` is
reserved for the chain-level gates of tickets 90 and 93), with its share of the budget line of decision D16 as the
threshold, a control that proves the measured units exist, and a capture that proves the measured frames have work.

## Why this gate has its own ticket
A ticket that lists `quiet-window` runs every one of its gates under `tools/heavy_lock.py` with weight 2 (ticket 00a),
which has strict priority over the builds and is reserved for timing windows (conventions rule R7: "a ticket with a
`quiet-window` gate holds only such gates", like tickets 29b, 49c and 50b). The eight image gates of ticket 38 must not
take it; this one must (review finding 38-r1 M1).

## What is measured
- Keys of ticket 37, all on the scene `mb-camera` with `--fov-y 60 --resolution 3840x2160 --upscaler native
  --motion-blur on`: `motion-blur-cost` and `motion-blur-cost-samples` (`--no-vsync --gpu-timing-serial --warmup 120
  --frames 300`, output `report`; the second adds `--motion-blur-samples 32`) and `motion-blur-cost-coverage`
  (`--frames 201 --capture-linear-frame 200 --capture-linear-signal post-blur-tiles`, one capture of 99532800 bytes:
  `python3 -c "print(3840*2160*12)"`).
- The gate's `timeout` of 3000 s is the bound of the runner command it calls (rule R10): the sum of the process bounds
  of its keys, 900 for `motion-blur-cost`, 900 for its device control, 900 for `motion-blur-cost-samples` and the default
  300 for `motion-blur-cost-coverage` (`python3 -c "print(900+900+900+300)"` → `3000`; review finding 38b-r2 m2).
- **The scene stays in view** (review findings 37-r1 M1 and 38-r1 M2). The camera of `mb-camera` moves from x = −1.5 m
  to +1.5 m and back once per second, 0.1 m per frame on every frame (ticket 35, pinned by its test of the period), so
  all 420 frames show the ground, the pickets and at least four of the five boxes of the near row, the near row's
  front face (2.85 m) with a blur vector of 32.82 pixels, a half-spread of 16.41 under the maximum radius `R` = 32 (the
  vector is clamped only above `2R` = 64, decision D09 as amended 2026-12-17; ticket 37 quotes the commands; review
  finding 38b-r2 m3). The ground alone gives at least 42.79 % of the pixels a neighbour maximum longer than 1 + 2^−10
  pixels for every camera position of the path (ticket 37, "The cost keys"); the coverage key measures the fraction on
  frame 200 and fails below 0.42. A cost measured on a frame where the gather returns at its half-spread test (ticket 32
  item 10) is not the cost of the effect.
- The value of a run is the sum of `gpu_ms.p50` of the units that hold `Post blur vector`, `Post blur tile max`,
  `Post blur neighbour max` and `Post motion blur` in `report["passes"]` (per-pass times are exclusive contributions to
  the queue timeline, so their sum is the stage's span); the evaluator refuses a unit that mixes one of them with
  another pass (`mixes`: the time cannot be attributed) and requires `gpu_allocations` 0 (rule O7).
- `motion-blur-cost-samples` must show a higher gather time with 32 samples than with the default 12: the proof that
  the per-pass timing resolves the gather on these frames.
- The control `motion-blur-off` replaces `--motion-blur on` by `--motion-blur off`: the report then holds none of the
  four units and the evaluator must fail with `motion blur absent` (rule R7: the control of a cost gate is the same
  run with the effect off, not a corruption). That the timing itself can be trusted (a known-cost pass measured
  through `--debug-gpu-cost`) is a chain-level control of ticket 93 and is not repeated per effect.
- Filled on 2026-12-18 from the record of spike S8 (`.scratch/f17/spikes.md`: `R` = 6.7529 ms > 1.2 ms, so `E` = 0.8 ms):
  the threshold is 0.176 ms; step 1 recomputes it with its command and must print the same number. It was **open:** the motion blur slice of decision D16 as decided 2026-12-18 (owner batch P08), `0.22·E`
  with `E = max(2.0 − R, 0.8)` ms and `R` from spike S8 of ticket P09, in milliseconds, for 3840 × 2160 native. It is written into `threshold_value` as one JSON
  number when the ticket is frozen. No time of another device is quoted here: a number that was not measured on the
  available device with `bench/` or with this gate is not a fact. The need `spike`: the tile side is `R` (decision D09,
  ticket 33); spike S7 of ticket P09 chooses only between the single-pass tile maximum and a separable reduction, and the
  threadgroup shape, and ticket 34 records that choice; when that choice changes, this gate is measured again.
- What the result is and is not: a measurement on the M5 Max (`DEVELOPMENT_ACCEPTED` scope), of the effect alone on one
  native preset. The preset rows of decision D17 (temporal reconstruction) are ticket 93's, with the presets of ticket
  03c. The three keys have no `@apple9` variant: a forced Apple9 time on this device is not an Apple9 measurement.

## Steps
### Step 1 — Preconditions (no GPU)
- **Do:** Check that ticket 38 reported MBL-1 … MBL-8 green at the same tip, that the S7 choice ticket 34 records (single
  pass or separable reduction, threadgroup shape) is the one in the tree, and that `threshold_value` of MBL-9 holds the number `python3 -I -c "R=<R of the S8 record>; print(0.22*max(2.0-R, 0.8))"` prints with `R` read from
  the S8 entry of `.scratch/f17/spikes.md` (then rewrite `threshold` as that number, the command and the S8 entry, and regenerate the file with
  `{PY} tools/phase_status.py thresholds --phase f17 --out tools/f17_thresholds.json`);
  `{PY} tools/phase_status.py check-thresholds --phase f17 tools/f17_thresholds.json`;
  `{PY} tools/f17_check.py plan --only motion-blur-cost --only motion-blur-cost-samples --only
  motion-blur-cost-coverage`.
- **Green:** the three hold, `check-thresholds` exits 0, and the last line of `plan` is `TOTAL BYTES 99532800`.
- **Stop if:** the owner batch holds no motion blur share or spike S8 has no record of R: the gate cannot be frozen; stop and say so (the roadmap task
  then stays unticked on this line, and the epic handoff `.scratch/f17/handoff/F17.3.md` lists MBL-9 as open, not as recorded).

### Step 2 — Measure in a quiet window
- **Do:** In a quiet window (no agent, build, solver or other benchmark; display on; AC power) run the command of gate
  MBL-9 three times and its control command once, the control after the third run. The gate's `--out` is
  `build/f17-check/MBL-9` every time, and `run` of ticket 09a renames a non-empty `--out` folder to `DIR.stale-<k>`
  before it writes, never deleting anything: after the three runs the first is in
  `build/f17-check/MBL-9.stale-1/results.json`, the second in `build/f17-check/MBL-9.stale-2/results.json` and the third
  in `build/f17-check/MBL-9/results.json`. Before the first run check that no folder `build/f17-check/MBL-9` and no
  `build/f17-check/MBL-9.stale-*` folder exists. If one does, delete nothing: the first run then moves the old folder to
  the smallest free `stale-<k>` and the numbering above no longer holds, so take the folders of runs 1 and 2 from the line
  `STALE moved to <path>` that runs 2 and 3 print (ticket 09a), the folder of run 3 being `build/f17-check/MBL-9`, and
  say so in the table (review finding 38b-r2 m1). The control command and the manifest row read the third run only. From each `results.json` take `cost_ms` and
  the four unit times (key `motion-blur-cost`), `gather_ms` at 12 and at 32 samples (key `motion-blur-cost-samples`)
  and `coverage` (key `motion-blur-cost-coverage`). Write the table of the three runs (the four unit times, their sum,
  the 32-sample gather time, `gpu_allocations`, the coverage) with chip, OS and the key's argv into
  `.scratch/f17/rehearsal/MBL-9.md` (ticket 96 copies it into `docs/perf-log.md`; rule R10: no other ticket edits that log).
- **Green:** the three runs print `GREEN` (the largest of the three sums is the recorded value; `gpu_allocations` is 0,
  the 32-sample gather is slower than the default one and the coverage is at least 0.42 in each run) and the control
  command exits 1 with `CONTROL FAILS motion-blur-cost motion-blur-off`; or the miss is reported with the per-pass
  table, the gather pass named with its share, and the roadmap task stays unticked.
- **Stop if:** `motion-blur-cost-coverage` is red (the measured scene is not the one of ticket 35: report the fraction
  and the camera x of frame 200; no time of that run is recorded); `motion-blur-cost-samples` is red (the timing does
  not resolve the gather: record nothing); the evaluator reports `mixes` (report the unit); the largest of the three
  sums minus the smallest is above a tenth of the median (the machine was not quiet or the frame times are bimodal:
  repeat the window, do not average); the cost is above the share (the gate is red: report the four times; the remedy
  belongs to ticket 34, to spike S7 of ticket P09 for the tile-maximum form, or to the owner).

## Done when
MBL-9 is green in three repetitions with its control failing, or reported as a miss with the per-pass table; the numbers
are in `.scratch/f17/rehearsal/MBL-9.md` and in the hand-off (orchestrator, L3).

## Out of scope
The image gates (ticket 38). The chain total, the reconstruction and tone-map times and the trust of the timing (ticket
93). The presets (ticket 03c). Choosing the tile-maximum form and the threadgroup shape (spike S7, ticket P09); the tile side is `R` (D09).
