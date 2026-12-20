```json plan-ticket
{
 "id": "29b",
 "title": "Depth-of-field cost gate DOF-8: the GPU time of the five passes at 1920x1080 and 3840x2160 in a quiet window",
 "epic": "F17.2",
 "kind": "gate",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "24",
   "why": "the stage whose five timed units the gate sums"
  },
  {
   "id": "27",
   "why": "the keys dof-cost-1080 and dof-cost-2160 and their evaluator evaluate_cost"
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
   "id": "29",
   "why": "the cost of a stage is measured only after its image gates are green: a time of a wrong image is not a result"
  }
 ],
 "needs": ["gpu-window", "quiet-window", "spike"],
 "decisions": [
  "D07",
  "D16"
 ],
 "lane": "dof",
 "owns": [
  ".scratch/f17/rehearsal/DOF-8.md"
 ],
 "tests": [],
 "gates": [
  {
   "id": "DOF-8",
   "level": "L3",
   "metric": "sum of gpu_ms.p50 of the five units Post CoC, Post DoF prefilter, Post DoF near tiles, Post DoF gather and Post DoF composite on the focus chart with the fixture lens, 300 frames after 120 warm-up frames, --no-vsync --gpu-timing-serial, at 1920x1080 (row 1080) and 3840x2160 (row 2160), each of three repetitions in a quiet window; gpu_allocations 0",
   "threshold": "{\"1080\": 0.0768, \"2160\": 0.256} ms: the depth-of-field slice 0.32·E for the row 2160 and 0.3 × 0.32·E for the row 1080, E = max(2.0 - R, 0.8) = 0.8 ms with R = 6.7529 ms, the record of spike S8 in .scratch/f17/spikes.md (2026-12-18; decision D16 item 4: R > 1.2 ms)",
   "threshold_value": {"1080": 0.0768, "2160": 0.256},
   "control": "the control run dof-off replaces --dof on by --dof off: no Post DoF unit exists and the evaluator must fail with dof absent, never a cost of 0 ms that passes",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/DOF-8", "--only", "dof-cost-1080", "--only", "dof-cost-2160", "--wait-lock"],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/DOF-8", "--key", "dof-cost-2160", "--control", "dof-off"],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS dof-cost-2160 dof-off",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The GPU time of depth of field is a device gate under the effect's own prefix (conventions rule R4, open item M7), with
its share of the budget line of decision D16 as the threshold and a control that proves the measured units exist.

## Why this gate has its own ticket
A ticket that lists `quiet-window` runs every one of its gates under `tools/heavy_lock.py` with weight 2 (ticket 00a),
which has strict priority over the builds and is reserved for timing windows (conventions rule R7). The eight image gates
of ticket 29 must not take it; this one must.

## What is measured
- Keys `dof-cost-1080` and `dof-cost-2160` of ticket 27: the focus chart with the fixture lens (planes at 1.5 m, 2 m,
  3 m, 6 m and infinity, so the near gather, the far gather and the composite all have work), `--dof on`,
  `--upscaler native`, `--no-vsync --gpu-timing-serial --warmup 120 --frames 300`, output `report`. A fixture run is used
  because its content does not depend on scene loading and it exists at any resolution.
- The value of a run is the sum of `gpu_ms.p50` of the units `Post CoC`, `Post DoF prefilter`, `Post DoF near tiles`,
  `Post DoF gather`, `Post DoF composite` of `report["passes"]` (per-pass times are exclusive contributions to the queue
  timeline, so their sum is the stage's span); the evaluator also requires `gpu_allocations` 0 (rule O7).
- The control `dof-off` replaces `--dof on` by `--dof off`: the report then holds none of the five units and the
  evaluator must fail with `dof absent`. That the timing itself can be trusted (a known-cost pass measured through
  `--debug-gpu-cost`) is a chain-level control of ticket 93 and is not repeated per effect.
- Filled on 2026-12-18 from the record of spike S8 (`.scratch/f17/spikes.md`: `R` = 6.7529 ms > 1.2 ms, so `E` = 0.8 ms):
  the threshold is 0.256 ms for the row 2160 and 0.0768 ms for the row 1080; step 1 recomputes it with its command and must print the same number. It was **open:** the depth-of-field slice of decision D16 as decided 2026-12-18 (owner batch P08), per row,
  `0.32·E` for 2160 and `0.3 × 0.32·E` for 1080, `E = max(2.0 − R, 0.8)` ms with `R` from spike S8 of ticket P09, after spike S3 of ticket P09 has fixed the ring count of the gather (decision D07
  as amended). It is written into `threshold_value` as `{"1080": <ms>, "2160": <ms>}` when the ticket is frozen. No time
  of another device is quoted here: a number that was not measured on the available device with `bench/` or with this
  gate is not a fact.
- What the result is and is not: a measurement on the M5 Max (`DEVELOPMENT_ACCEPTED` scope). The keys have no `@apple9`
  variant: the stage has no path that depends on the family, and a forced Apple9 time on this device is not an Apple9
  measurement.

## Steps
### Step 1 — Preconditions (no GPU)
- **Do:** Check that ticket 29 reported DOF-1 … DOF-7 and DOF-9 green at the same tip, that the ring count of spike S3 is the
  `kDofDefaultRings` of ticket 22, and that `threshold_value` of DOF-8 holds the two rows `python3 -I -c "R=<R of the S8 record>; print(0.32*max(2.0-R, 0.8))"` and `python3 -I -c "R=<R of the S8 record>; print(0.3*0.32*max(2.0-R, 0.8))"` print, `R` read
  from the S8 entry of `.scratch/f17/spikes.md`;
  `{PY} tools/phase_status.py check-thresholds --phase f17 tools/f17_thresholds.json`.
- **Green:** the three hold and `check-thresholds` exits 0. Without a recorded `R` of spike S8 the gate cannot be frozen:
  stop and say so.

### Step 2 — Measure in a quiet window
- **Do:** In a quiet window (no agent, build, solver or other benchmark; display on; AC power) run the command of gate
  DOF-8 three times and its control command once, the control after the third run. Where the three results are (review
  findings 29b m1 and 29b-r2 m1): the gate's `--out` is `build/f17-check/DOF-8` every time, and `run` of ticket 09a renames
  a non-empty `--out` folder to `DIR.stale-<k>` (the smallest `k` ≥ 1 not in use) and prints `STALE moved to <path>`
  before it writes, never deleting anything. Read the three folders from the runs' own output, never from the stale
  numbers: run 2 prints `STALE moved to <path>` with the folder of run 1, run 3 prints it with the folder of run 2, and
  run 3 itself is `build/f17-check/DOF-8`. (When no `DOF-8` and no `DOF-8.stale-*` folder existed before run 1, those
  two paths are `DOF-8.stale-1` and `DOF-8.stale-2`; with older folders present they are other numbers, possibly out
  of order because a gap is filled first, and run 1 also prints a `STALE` line, for the older run.) Copy the two paths
  printed by runs 2 and 3 into `DOF-8.md`. The three sums per row are the field `metrics` of the keys `dof-cost-1080`
  and `dof-cost-2160` in the `results.json` of each of the three folders, and the per-pass times are in the
  `report.json` of each key's folder. The control command and the manifest row read the third run only. Write the
  per-pass table of the three runs, at both resolutions, into
  `.scratch/f17/rehearsal/DOF-8.md` (ticket 96 copies it into `docs/perf-log.md`; rule R10: no other ticket edits that log).
- **Green:** the three runs print `GREEN` (the largest of the three sums per row is the recorded value) and the control
  command exits 1 with `CONTROL FAILS dof-cost-2160 dof-off`; or the miss is reported with the per-pass table, the gather
  pass named with its share, and the roadmap task stays unticked. A bimodal set of three values (the machine was not
  quiet) is not a result: repeat the window.

## Done when
DOF-8 is green in three repetitions with its control failing, or reported as a miss with the per-pass table; the numbers
are in `.scratch/f17/rehearsal/DOF-8.md` and in the hand-off.

## Out of scope
The image gates (ticket 29). The chain total, the reconstruction and tone-map times and the trust of the timing (ticket
93). The fused display pass (epic F17.5). Choosing the ring count (spike S3, ticket P09).
