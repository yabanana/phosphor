# F16 plan — refinement rounds summary

| round | date | active tickets | blockers found / resolved | major found / resolved | minor found / resolved | open owner decisions | estimate (agent-hours, best / realistic / worst) |
|---|---|---|---|---|---|---|---|
| 0 (writers) | 2026-11-19 | 46 (first drafts) | 9 / 9 | ~45 / ~45 | ~55 / ~55 | owner batch asked | — |
| 1 | 2026-11-19 | 59 | 9 / 9 | 35 / 35 | 52 / 52 (via directives N1–N29 and lane corrections) | 0 (all answered as recommended) | 240 / 360 / 590 |
| 2 | 2026-11-19 | 63 | 3 / 3 | 21 / 21 | 51 / 51 (via directives R1–R35 and lane corrections) | 0 | 250 / 380 / 630 |
| 3 | 2026-11-19 | 64 | 2 / 2 | 14 / 14 | 48 / 48 (directives S1–S14) | 0 | 260 / 390 / 650 |
| 4 (targeted, final) | 2026-11-19 | 64 | 0 / 0 | 2 / 2 (fixed by the planner; re-reviewed on owner request: both PARTIALLY RESOLVED, residues closed, `round-4-closure.md`) | 7 / 7 (+ the re-review's minors and the Blocks-line splice, closed) | 0 | 260 / 390 / 650 |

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


Notes on round 2:
- Active tickets: 63 (01 split into 01a / 01b; 13 into 13a / 13b in round 1).
- Index rebuilt from the tickets' own lines: acyclic, 508 edges, critical
  path 17 tickets (01a → 01b → 02 → 03 → 04 → 06 → 08 → 09a → 09b → 24 → 25b
  → 26 → 27 → 27b → 28 → 45 → 46); the decal lane has slack 4.
- The character of the findings moved from design to cross-ticket
  consistency (names, ownership, dependency edges); new design items were
  the run-time BLEND gate (R7, R29, R30), mesh-shader raster order (R9) and
  the presence-when-final rule (R20).
- Estimate grows with the ticket count (63) and the added rigs.

Notes on rounds 3 and 4:
- Round 3 (full, three lanes): no design change; two gates frozen in round 2
  with an unreachable configuration (DEC-7 in an RGBA16F mode, PAR-5's DDGI
  furnace) fixed by configuration before any measurement, thresholds
  unchanged; controls made able to fail; clip ownership; 39 gate ids pinned.
- Round 4 (owner decision 2026-11-19: last round, targeted on the tickets the
  round-3 findings touched): all 16 round-3 blockers and majors verified
  RESOLVED with evidence; 2 new majors (26b clip fixture still in its round-2
  form, 45 row 6 measured on a rig without a consumer) and 7 minors, all
  corrected by the planner in 144e749f. Convergence statement: the tickets
  reviewed in round 4 converged; the rest of the plan's last full review is
  round 3. The new majors were corrected without a further review round, by
  the owner's decision to stop at round 4.
- Final graph: 64 active tickets (65 rows with ticket 21 OUT), 535 edges,
  acyclic, critical path 17 tickets.
