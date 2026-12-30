```json plan-ticket
{
 "id": "17",
 "title": "Spike: firefly weighting of the first down step as a measured candidate, run only if the peak-stability gate BLM-8 is red or cannot be frozen",
 "epic": "F17.1",
 "kind": "spike",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "10",
   "why": "the spike measures on the reference model (tools/f17_reference_bloom.py) and compares with the rehearsal records of BLM-1, BLM-3 and BLM-8 (BLM-8: value = the 13-tap reference, control_value = the box filter, row phase = the device control)"
  },
  {
   "id": "16",
   "why": "the trigger is step 1 of ticket 16 (BLM-8 cannot be frozen: the rehearsal record fails the margin rule, the 13-tap reference not separated from the box filter) or its step 4 (BLM-8 red with correct code); its numbers are the starting point of the spike"
  }
 ],
 "needs": [],
 "decisions": [
  "D04"
 ],
 "lane": "bloom",
 "owns": [
  "tools/f17_spike_bloom_firefly.py",
  ".scratch/f17/rehearsal/BLM-8-firefly.json",
  ".scratch/f17/rehearsal/BLM-8-firefly.md"
 ],
 "anchors": [
  {
   "file": "docs/opt-log.md",
   "find": "# Phosphor — Opt log",
   "why": "the log where ticket 96 records every spike, adopted or not, from the entries the spikes leave (rule R10); read only here"
  }
 ],
 "tests": [],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
Answer one question with numbers, on the CPU, before any kernel changes: does a firefly weighting of the first down step
bring the sub-pixel peak variation of the bloom (`V_peak`, gate BLM-8) under its bound, and what does it cost in energy
(gate BLM-1) and in energy stability (gate BLM-3)?

Decision D04 keeps the baseline without firefly weighting because the weighting is non-linear and breaks the energy identity
of BLM-1 ([R122] slides 163–164 use it on the first down step; research `bloom.md` B28–B30: it loses impulse energy and
can pulse). This ticket is **not run** unless ticket 16 reports one of its two triggers: step 1 could not freeze BLM-8 (the
rehearsal record fails a check of the margin rule: the reference filter's own `V_peak` is not separated from the box
filter's; no primary-source bound exists, `bloom.md` B40), or step 4 found BLM-8 red while BLM-7 is green (the device
equals the model). When neither happens the ticket is closed with the line "not triggered" and the measured `v_total`
and `v_peak` of ticket 16.

## Steps
### Step 1 — Trigger and negative control of the harness
- **Do:** Quote from ticket 16 the trigger, the measured `v_total` and `v_peak` (when a device run exists) and the fields
  `value`, `noise`, `threshold` of `.scratch/f17/rehearsal/BLM-3.json` and `BLM-8.json`, and the check of the margin rule
  that failed when the trigger is step 1 of ticket 16. Write `tools/f17_spike_bloom_firefly.py` (numpy: every
  command of this ticket starts with `{NPY}`): it imports `f17_reference_bloom` (ticket 10) and `fixture` of
  `tools/f17_fixtures.py` (ticket 08d), and adds one argument `weighting` to a copy of the down step of level 0 only. With
  `weighting='none'` the five group means m_g of the 13 taps (centre group weight 1/2, four outer groups 1/8 each, ticket 10)
  are combined as `Σ W_g · m_g`.
- **Green:** with `weighting='none'` on the fixture `impulse-sweep` at 1280×720, three levels, strength 1, half storage, the
  script reproduces `value` of `BLM-8.json` within its `noise` and a `V_total` at or below the `threshold` of `BLM-3.json`
  (the harness measures the same thing as the gates; a difference is a bug of the spike, not a result). The same run
  with the `phase` mutant of ticket 10 reproduces `rows[1]["control_value"]` of `BLM-8.json` within `noise`.

### Step 2 — The candidate
- **Do:** Add `weighting='karis'`: `k_g = 1 / (1 + Y(m_g))` with `Y = 0.2126 R + 0.7152 G + 0.0722 B` (the luminance of
  conventions, "Units and conventions"), and the first down step returns `Σ W_g · k_g · m_g / Σ W_g · k_g`. Every other level
  and the up chain are unchanged. Run the sweep and the BLM-1 fixture (`impulse`, 1920×1080, six levels) with half storage,
  for the impulse amplitude of the fixture and for that amplitude multiplied by 16 and by 256 (the weighting depends on the
  amplitude; two more points show the trend).
- **Green:** the script prints, per amplitude and per weighting, `V_total`, `V_peak` and the BLM-1 deviation
  `abs(E(out) / E(S) − 1)`, and writes them to `.scratch/f17/rehearsal/BLM-8-firefly.json` with its command line.

### Step 3 — Two controls the weighting acts on
The `box` mutant of ticket 10 cannot be a control here: it has one group, and the weighted mean of one group is the group
itself (`W · k · m / (W · k) = m` for every `k`), so a weighted box filter equals the plain one bit for bit (review
17-r1, M1). Both controls below have the five groups.
- **Do:** (a) Energy control: add `weighting='karis-raw'`, the weights applied but **not renormalised**
  (`Σ W_g · k_g · m_g`), and run the BLM-1 fixture at the three amplitudes. (b) Filter control: run the `phase` mutant of
  ticket 10 with `weighting='karis'` on the sweep (the `phase` mutant keeps the 13 taps and the five groups and moves
  them by half a source texel; unweighted, its `V_peak` is `rows[1]["control_value"]` of `BLM-8.json`).
- **Green:** (a) at every amplitude the BLM-1 deviation of `karis-raw` is above the `threshold` of `BLM-1.json` and above
  the deviation of `karis` at the same amplitude (the harness sees the energy a weighting removes; a `karis-raw` that
  keeps the energy means the weights are not applied). (b) `V_peak` of the weighted `phase` mutant is still above
  `control_value` of `BLM-8.json`, the box filter's value, hence above the bound (the weighting does not hide a filter
  that loses whole impulses: an impulse whose groups are all zero stays zero under any weighting, so a value below the
  box filter's means the weighted code reads other taps than the unweighted one, a bug of the spike). When either
  control does not behave as stated the outcome is B with the reason.

### Step 4 — Outcome
- **Do:** Decide by the table and write the entry into `.scratch/f17/rehearsal/BLM-8-firefly.md` (question, fixture, the
  table of step 2, both controls, the outcome, what was not measured: no device run, no real scene); ticket 96 copies it
  into `docs/opt-log.md` (rule R10: no other ticket edits that log).

| Outcome | Condition | Consequence |
|---|---|---|
| A — candidate | at the fixture amplitude `V_peak` (karis) ≤ the bound of BLM-8 that triggered the spike (the `threshold_value` ticket 16 froze or, when the trigger is step 1 of ticket 16 and BLM-8 is recorded as not frozen, the field `threshold` (`T`) of `.scratch/f17/rehearsal/BLM-8.json`, ticket 10 step 5, which exists in both cases) and both controls of step 3 behave as stated | propose an amendment of D04 to the planner with the measured BLM-1 deviation and `V_total` per amplitude (the energy the weighting removes and the stability it costs); new kernel, runner and gate tickets are drafted only after the amendment; nothing is implemented here |
| B — rejected | any other result | the weighting is recorded as rejected; BLM-8 stays red or unfrozen and is reported to the owner as an open acceptance point of F17.1 with the measured values |

- **Green:** the entry exists and names A or B; no file under `src/` or `shaders/` changed.

## Done when
Either the line "not triggered" with the values of ticket 16, or the entry `.scratch/f17/rehearsal/BLM-8-firefly.md` with outcome A or B and the JSON record.
The record holds the command line of each run, and each starts with the interpreter `{NPY}` resolves to (the script
imports numpy; this ticket registers no ctest, so the record is the evidence of the interpreter; review 17-r1, m1).
Timebox: one writer session on the CPU; when it ends without both controls green the outcome is B with the reason.

## Out of scope
Changing `bloom_math.h`, the kernels or any gate threshold. A device measurement. Any other anti-flicker method (temporal
accumulation of the bloom, a wider first filter): each would be its own spike.
