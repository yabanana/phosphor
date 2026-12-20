```json plan-ticket
{
 "id": "P09",
 "title": "Device spikes: the questions only the GPU can answer, before the tickets that depend on them are frozen",
 "epic": "F17.P",
 "kind": "spike",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "P05",
   "why": "each spike exists because a decision needs a measurement"
  }
 ],
 "needs": ["gpu-window", "quiet-window"],
 "decisions": [
  "D01",
  "D07",
  "D11",
  "D13",
  "D18",
  "D16",
  "D17"
 ],
 "lane": "planning",
 "owns": [
  ".scratch/f17/spikes.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
Each device question that changes the design of a ticket is answered by a measurement with a timebox, a negative control and an
entry in `spikes.md` (ticket 96 copies it into `docs/opt-log.md`; rule R10), before that ticket is frozen.

## Steps
### Step 1 — Protocols
- **Do:** In `spikes.md` write one protocol per question: the question, the two outcomes and what each changes, the fixture, the
  metric, the negative control that must fail, the timebox, the GPU and quiet-window cost. Candidate questions: S1 hardware trilinear
  filtering of the 3D LUT against the computed tetrahedral lookup of ticket 42 (D11 as amended 2026-12-17: relative distance
  on the look table at N = 33 and N = 17 against the GRD-2 threshold; GRD-2 probably cannot tell them apart, so S1 measures
  it directly); S2 cost of the bloom mip chain as separate dispatches, render
  passes or a single-pass downsampler; S3 cost of the depth-of-field gather against sample count, native and forced Apple9;
  S4 where the final display kernel can write (fragment into the drawable pass, or compute into an intermediate); S5 the temporal
  scaler fed with an image already blurred by depth of field against depth of field after the scaler; S6 half-float against
  packed-float intermediates for bloom and depth of field; S7 cost of tile-maximum velocity; S8 the part `R` of the CST-1 sum that is not F17, at the budget preset 1440p→4K (decision D16 as decided
  2026-12-18: the F17 budget `E = max(2.0 − R, 0.8)` ms and its five slices come from it; consumers: tickets 16b, 29b, 38b,
  49c and 93). Runs: the application of main, rows `temporal` and `denoised` of ticket 03c typed from its table (the module
  `tools/f17_presets.py` does not exist on main), followed by the `MEASURE` list of ticket 50 (`--frames 256 --warmup 384
  --fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync`) and `--report`, no effect option;
  three repetitions per row in a quiet window. `R` per run = `budget_ms` under the budget-pass rule of ticket 93b
  (`Post pre-exposure` does not exist without an effect); a run counts only when its report shows the render and output
  sizes ticket 03c declares for the row, `gpu_allocations` 0, no timed unit that mixes a budget pass with another pass,
  and the reconstruction it ran. `R` = the larger of the two row medians. Control, the form and tolerances of CST-1's (ticket 93
  `control`): row `temporal` run once with `--debug-gpu-cost 4000` and once with `--debug-gpu-cost 8000`, the `Known cost`
  unit counted as a member of the sum for these two runs only; the unit must scale (`known(8000) / known(4000)` between 1.5
  and 2.5) and the measured sum must move with it (`(sum(8000) − sum(4000)) / (known(8000) − known(4000))` between 0.5 and
  1.5); otherwise the timing is not trusted and S8 records no `R` (review minor-pass-check, N1). S8 needs no spike binary.
- **Green:** every protocol names the decision it resolves and the tickets that wait for it.

### Step 2 — Run
- **Do:** After the F16 battery, in a GPU window (timing spikes in a quiet window, one GPU process at a time), run each spike in
  `bench/f17_spike` and record result, control and decision in `spikes.md` (ticket 96 copies them into `docs/opt-log.md`).
- **Green:** every spike has a result with its control failing as predicted, or is recorded as not conclusive with the default
  kept.

## Done when
No ticket carries `needs: spike` for a spike without a recorded outcome.

## Out of scope
Product code. A spike binary is a measurement tool and is never linked into the engine.
