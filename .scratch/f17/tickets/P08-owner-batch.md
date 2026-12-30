```json plan-ticket
{
 "id": "P08",
 "title": "Owner batch: one question list with recommendations and defaults",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "P05",
   "why": "owner-level decisions are extracted from the register"
  }
 ],
 "needs": [],
 "decisions": [
  "D08",
  "D14",
  "D16",
  "D19"
 ],
 "lane": "planning",
 "owns": [
  ".scratch/f17/owner-batch.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
The owner answers every owner-level question of F17 once, in one batch, before any ticket is frozen.

## Steps
### Step 1 — Collect
- **Do:** Copy every decision marked `owner` into `owner-batch.md` with: the question in one sentence, the options, the
  recommended option with its reason, the default that applies without an answer, and the tickets it changes. Add the
  numbers the cost gates cannot be frozen without, each a share of the 2.0 ms line of decision D16 in milliseconds: the
  bloom (gate BLM-4, ticket 16b: six levels, 3840×2160, native), the depth of field (gate DOF-8, ticket 29b: two numbers,
  `{"1080": ms, "2160": ms}`, asked after spike S3 of ticket P09 has fixed `kDofDefaultRings`), the motion blur (gate
  MBL-9, ticket 38b) and the display operators (gate GRD-6, ticket 49c: chromatic aberration, vignette and grade, explicit
  chain, 3840×2160).
- **Green:** the batch contains no question the code, the research or a spike can answer.

### Step 2 — Record
- **Do:** Write each answer verbatim with its date into `decisions.md` and reopen the consumer tickets of every decision whose
  answer differs from the default.
- **Green:** no decision is `owner` without an answer or an explicit "default accepted".

## Done when
`owner-batch.md` has an answer or "default accepted" on every line.

## Out of scope
Decisions that come up during implementation: they follow the same form in a dated addendum, and their default lets the writer
continue.
