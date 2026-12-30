```json plan-ticket
{
 "id": "49c",
 "title": "Cost gate of the display operators: GPU time of chromatic aberration, vignette and grade at 4K in a quiet window",
 "epic": "F17.4",
 "kind": "gate",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "45",
   "why": "the three display-operator passes exist on the device only after its stage is merged"
  },
  {
   "id": "47",
   "why": "the key display-cost runs its scene"
  },
  {
   "id": "47b",
   "why": "the key passes its committed look table of 33 per axis to --grade-lut"
  },
  {
   "id": "48",
   "why": "the key display-cost and the evaluator evaluate_cost are registered there"
  },
  {
   "id": "00b",
   "why": "step 1 regenerates tools/f17_thresholds.json with its command, and the battery runs this gate from its manifest under the weight-2 lock"
  }
 ],
 "needs": ["gpu-window", "quiet-window"],
 "decisions": [
  "D16"
 ],
 "lane": "grading",
 "owns": [
  ".scratch/f17/rehearsal/GRD-6.md"
 ],
 "tests": [],
 "gates": [
  {
   "id": "GRD-6",
   "level": "L3",
   "metric": "sum of gpu_ms.p50 of the timed units of Post chromatic aberration, Post vignette and Post grade over 300 frames at 3840x2160 after 120 warm-up frames on the scene grade-rig, --no-vsync --gpu-timing-serial, median of three repetitions in a quiet window; gpu_allocations 0; milliseconds",
   "threshold": "0.112 ms: the display-operator slice 0.14·E, E = max(2.0 - R, 0.8) = 0.8 ms with R = 6.7529 ms, the record of spike S8 in .scratch/f17/spikes.md (2026-12-18; decision D16 item 4: R > 1.2 ms)",
   "threshold_value": 0.112,
   "control": "the control run ops-off sets --chromatic-aberration 0 --vignette 0: two of the three units do not exist and the evaluator must fail with display operators absent, never a smaller cost that passes",
   "argv": [
    "{PY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "display-cost",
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
    "display-cost",
    "--control",
    "ops-off"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS display-cost ops-off",
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The GPU time of the three explicit display-operator passes is measured at 4K on the available device and compared with the
share of the post budget the owner assigns to them (decision D16), with a control that proves the gate cannot pass on a
run in which the operators are missing.

## What the gate is
- The cost gate of the grading lane carries the lane prefix (GRD-6, conventions rule R4); `CST-n` is reserved for the
  chain-level gates of tickets 90 and 93. It measures the explicit chain (D13): the fused pass has its own gates (ticket
  54).
- The command is the runner of ticket 09a on the key `display-cost` of ticket 48 (`run … --wait-lock`; it starts with
  `{PY}`: the cost evaluator reads only the report). This ticket lists `quiet-window`, so the battery driver of ticket 00b
  holds `tools/heavy_lock.py` weight 2 around the gate (rule R7); nothing else of the grading lane does.
- The times are per timed unit of the report (`passes[].gpu_ms.p50`, milliseconds), exclusive contributions to the queue
  timeline at saturated clocks (`--no-vsync --gpu-timing-serial`). They are M5 Max measurements: they are never presented
  as T0 or as measurements of another device (decision D16, `docs/plans/HARDWARE_VALIDATION.md`).
- The threshold is not rehearsed: it is an owner number. The gate has no rehearsal record.

## Steps
### Step 1 — The threshold
- Filled on 2026-12-18 from the record of spike S8 (`.scratch/f17/spikes.md`: `R` = 6.7529 ms > 1.2 ms, so `E` = 0.8 ms):
  the threshold is 0.112 ms; this step recomputes it with its command and must print the same number.
- **Do:** Compute the display-operator slice of decision D16 (decided 2026-12-18, owner batch P08) with
  `python3 -I -c "R=<R of the S8 record>; print(0.14*max(2.0-R, 0.8))"`, `R` read from the S8 entry of `.scratch/f17/spikes.md` (ticket P09). Write it into this ticket's
  gate object as `threshold_value` and name the command and the S8 entry in the gate's `threshold` text; regenerate the threshold file:
  `{PY} tools/phase_status.py thresholds --phase f17 --out tools/f17_thresholds.json`.
- **Green:** the gate holds no `open:`; `tools/f17_thresholds.json` holds a value for GRD-6.
- When spike S8 has no recorded `R`: the gate stays open and unmeasured against a bound; step 3 is still run and its
  numbers are reported as measurements without a verdict.

### Step 2 — Check the command line without the device
- **Do:** `{PY} tools/f17_check.py plan --only display-cost --argv-json {OUT}/49c.json`, then `{ARGS} {OUT}/49c.json`.
- **Green:** `ACCEPT display-cost` and `ACCEPT display-cost#ops-off`.

### Step 3 — Measure
- **Do:** In a quiet window (no agent, build or other GPU process; display on; power state recorded with
  `["pmset", "-g", "batt"]`), run the `argv` of GRD-6 three times, keeping the three result folders (the runner moves the
  previous one to `<out>.stale-<k>`), then the `control_argv`. Write into `.scratch/f17/rehearsal/GRD-6.md` a table with chip, OS
  build, commit, the three units (p50, p95, `dram_bytes`) of each repetition, the three sums and their median (ticket 96 copies it into `docs/perf-log.md`; rule R10: no other ticket edits that log).
- **Green:** the three runs are green and the median sum is at or below the threshold; the control prints
  `CONTROL FAILS display-cost ops-off`; `gpu_allocations` is 0 in the three reports. The spread `(max − min) / median` of
  the three sums is recorded; when it exceeds one third of the distance between the median and the threshold, the gate is
  not decided: repeat in another quiet window and report both sets.
- A cost above the threshold is never fixed by the threshold: report the three units and stop; an optimisation is a
  separate, measured decision (ticket 93 owns the chain budget).

### Step 4 — Residue
- **Do:** State in the epic handoff `.scratch/f17/handoff/F17.4.md` the median, the threshold, the spread, the control result, and that the number
  is an M5 Max measurement at 3840×2160 of the explicit chain; list as not measured: the forced-Apple9 cost (ticket 91),
  the cost under a temporal upscaler (ticket 93), the cost of a 65-per-axis table.
- **Green:** the row exists; anything not measured is listed as open with its reason.

## Done when
GRD-6 is green with its control failing (`CONTROL FAILS display-cost ops-off`) and the table is in `.scratch/f17/rehearsal/GRD-6.md`; or
the gate is recorded as open (no owner number) or red with its three measurements.

## Out of scope
The budget of the whole chain and of the frame (tickets 50, 93). The fused display pass (tickets 52 to 54). Any
optimisation of a kernel. The correctness gates (tickets 49, 49b).
