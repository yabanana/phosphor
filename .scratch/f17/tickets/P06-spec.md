```json plan-ticket
{
 "id": "P06",
 "title": "Spec and the rewritten plan document",
 "epic": "F17.P",
 "kind": "planning",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "P05",
   "why": "the spec states the resolved decisions as contracts"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "planning",
 "owns": [
  ".scratch/f17/spec.md",
  "docs/plans/F17.md"
 ],
 "tests": [],
 "gates": [],
 "state": "draft"
}
```

## Objective
`.scratch/f17/spec.md` states the composition order, the layouts, the options, the passes with their barriers, the testing and
identity rules, the budgets and the declared approximations of F17; `docs/plans/F17.md` (Italian) summarises it for the owner.

## Steps
### Step 1 — Contracts
- **Do:** Write the sections: problem; solution; composition order (which effect reads and writes which target, at which
  resolution, before or after the temporal scaler); settings and GPU layouts; options and report fields; graph passes and
  barriers; pipelines and archive; testing decisions; identity criterion (post off = 0 px against the frozen baselines);
  budgets; declared approximations; out of scope.
- **Green:** every sentence that constrains code names the decision it comes from.

### Step 2 — Plan document
- **Do:** Rewrite `docs/plans/F17.md` in Italian from the spec, keeping the roadmap as the authority on task status.
- **Green:** the document's task list equals the roadmap's five task lines and links the ticket index.

## Done when
A reviewer who reads only the spec can say, for each ticket, which section it implements.

## Out of scope
Ticket-level detail (it lives in the tickets).
