```json plan-ticket
{
 "id": "P07",
 "title": "Review rounds, cold-read test and freeze of the tickets",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "P06",
   "why": "tickets are reviewed against the spec"
  },
  {
   "id": "P10",
   "why": "the process metrics define what a round must record"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "planning",
 "owns": [],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
Every ticket is `frozen`: it passed the adversarial review rounds and the cold-read test, and its gates carry numeric thresholds.

## Steps
### Step 1 — Adversarial rounds
- **Do:** In each round a fresh read-only reviewer, with no context of the planning, checks every ticket against the precision
  checklist of `TEMPLATE.md`, the spec and the code, and tries to state for every gate a wrong implementation that would still
  pass. Findings go to `reviews/<id>-r<round>.md` as blocker, major or minor; the author fixes the ticket, not the review.
- **Green:** a round ends when no ticket has an open blocker or major; at least three rounds are run.

### Step 2 — Cold-read test
- **Do:** For each code ticket a fresh agent of the writer class reads only the ticket and the files it names, writes no code,
  and answers the questionnaire of `method.md` section 6. The answers are compared with the ticket's cold-read answer key and
  stored in `cold-read/<id>-r<n>.json` with `verdict`.
- **Green:** `verdict` is `pass`: files, first red test and done command match the key, and the reader lists no missing symbol
  and no sentence it had to interpret. After any edit of the ticket the test is rerun with a new reader.

### Step 3 — Freeze
- **Do:** Replace every `open:` threshold with its number and its absolute floor, set the state to `frozen`, regenerate the
  index and the mirror.
- **Green:** `python3 -I tools/phase_plan.py lint --anchors` prints 0 problems with every code ticket `frozen`.
- **Staged freeze (decided 2026-12-18, owner delegation "prendi tu le decisioni migliori possibili"):** most `open:`
  thresholds are fields of rehearsal records (`.scratch/f17/rehearsal/<gate>.json`) that the reference tickets (10, 20,
  30, 40, …) write when they are executed, so they cannot be filled during planning. A ticket is therefore frozen when it
  becomes ready to start: its blockers are merged, every threshold source it cites exists, and one cold-read round (a
  second only after a blocking defect, `method.md` section 6) passes against the tree as it then stands. Filled during
  planning: the four cost gates from spike S8 (BLM-4, DOF-8, MBL-9, GRD-6). States on 2026-12-18: 82 `reviewed` (four
  adversarial rounds, no open blocker or major), 4 `cold-read` (03a, 08a, 30, 93b), planning tickets `draft`.

## Done when
The index shows every ticket of epics F17.0 to F17.9 as `frozen` and the owner batch (ticket P08) is answered.

## Out of scope
Writing code. Tickets marked `needs: f16-merge` are frozen only on the merged tree.
