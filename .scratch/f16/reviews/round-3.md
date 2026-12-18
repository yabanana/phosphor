# F16 plan — refinement round 3 (2026-11-19)

Base 98cab009. Three fresh reviewers (code + plan, no planner notes):
- `round-3-oit.md`: 0 blockers, 8 major, 18 minor.
- `round-3-glass-particles.md`: 1 blocker, 3 major, 16 minor.
- `round-3-decals-closure.md`: 1 blocker, 3 major, 14 minor; index verified
  by script (63 tickets, 508 edges, acyclic, critical path 17).
Totals: 2 blockers, 14 major, 48 minor. Not converged (round 4 follows).

Character: no design change; two gates frozen in round 2 with a
configuration that cannot reach them (DEC-7 in the RGBA16F unlit mode; the
PAR-5 DDGI furnace whose probes strip first-hit emission and whose emitter
leaves the probe grid), verifiability of controls (lights missing, ROI bands
hiding the effect, a fallback ICB that is reset every frame), clips without
an owner, and the four round-2 gates missing from the runner tables.
