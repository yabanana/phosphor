# F16 plan — refinement rounds summary

| round | date | active tickets | blockers found / resolved | major found / resolved | minor found / resolved | open owner decisions | estimate (agent-hours, best / realistic / worst) |
|---|---|---|---|---|---|---|---|
| 0 (writers) | 2026-11-19 | 46 (first drafts) | 9 / 9 | ~45 / ~45 | ~55 / ~55 | owner batch asked | — |
| 1 | 2026-11-19 | 59 | 9 / 9 | 35 / 35 | 52 / 52 (via directives N1–N29 and lane corrections) | 0 (all answered as recommended) | 240 / 360 / 590 |

Notes on round 1:
- Active tickets: 59 (68 files minus the index, the template, three pointer
  files 31 / 33 / 35 and ticket 21, out by owner B3).
- Every item was resolved by a directive or by a ticket correction; residual
  points that the lane correctors flagged are inputs of round 2 (the index
  rewritten while lane 01–13 was still editing; the 21-ticket critical path
  with gate-only dependencies; the run-time activation window decided by N20).
- Estimate: per ticket 4 h (best), 6 h (realistic: implementation + tests +
  GPU verification of its gates), 10 h (worst: one redesign); closure 46 counts
  two days; the serial GPU lock and quiet-machine timing windows add wall time
  not counted here.
