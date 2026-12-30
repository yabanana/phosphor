```json plan-ticket
{
 "id": "P05",
 "title": "Decision register: every design choice resolved with evidence and a default",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "P04",
   "why": "the grilling produces the questions that need a decision"
  }
 ],
 "needs": [],
 "decisions": [
  "D05",
  "D09",
  "D10",
  "D12",
  "D15",
  "D17"
 ],
 "lane": "planning",
 "owns": [
  ".scratch/f17/decisions.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
Every decision of `.scratch/f17/decisions.md` is `resolved` with the evidence that decided it, or `owner` with a recommended
option and the default that applies while the owner has not answered.

## Steps
### Step 1 — Resolve what evidence can resolve
- **Do:** For each `proposed` decision, cite the code, research claim or measurement that decides it and set it to `resolved`.
  A decision that needs a device measurement names its spike (ticket P09) and keeps the default until the spike is run.
- **Green:** no decision is `proposed`.

### Step 2 — Impact sets
- **Do:** Run `python3 -I tools/phase_plan.py index` and read the "Decisions and their consumers" table.
- **Green:** every decision has at least one consumer ticket, and every ticket whose design depends on a choice cites it.

## Done when
`python3 -I tools/phase_plan.py lint` prints 0 problems and `decisions.md` has no `proposed` entry.

## Out of scope
Changing a decision after tickets are frozen: that reopens exactly the tickets listed as its consumers.
