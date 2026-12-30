```json plan-ticket
{
 "id": "P10",
 "title": "Process metrics and the pilot wave: measure the method against F16",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "planning",
 "owns": [
  ".scratch/f17/metrics.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
`.scratch/f17/metrics.md` holds the F16 baseline of the planning process and the same numbers for the first F17 wave, so the
method is kept, changed or dropped on evidence.

## Steps
### Step 1 — F16 baseline
- **Do:** From the F16 tracker count: tickets planned and briefs finally written; brief-review findings per brief by severity;
  writer stops and brief amendments; fix rounds after merge; tickets split after planning; residues opened; battery attempts and
  what stopped each.
- **Green:** each number names the files it was counted from.

### Step 2 — What is recorded per F17 ticket
- **Do:** Define the record written at every transition: review findings by severity, cold-read rounds until pass, writer stops,
  amendments, fix rounds, defects found at L2 and at L3 that L0 or L1 should have caught.
- **Green:** the record is one JSON line per ticket and transition in `metrics.jsonl`.

### Step 3 — Pilot
- **Do:** Run the first wave (foundation tickets) under the method and compare its numbers with the baseline.
- **Green:** `metrics.md` states, per rule of `method.md`, whether the pilot supports it, with the numbers; a rule without a
  measurable effect is removed.

## Done when
The pilot comparison is written and the owner has seen it before the second wave starts.

## Out of scope
Comparing writers or models with each other.
