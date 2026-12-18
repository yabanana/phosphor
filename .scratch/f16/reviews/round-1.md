# F16 plan — refinement round 1 (2026-11-19)

Base: 853a46af. Three independent adversarial reviewers (fresh contexts, code +
plan, without the planner's notes), one per lane; each also applied the
precision checklist to every ticket of its lane:
- `round-1-oit.md` (tickets 01–22): 4 blockers, 9 major, 12 minor; 1 of 22
  active tickets passes the checklist (09a).
- `round-1-glass-particles.md` (23–35): 2 blockers, 10 major, 18 minor; 1 of 16
  passes (30).
- `round-1-decals-closure.md` (36–46 + index + audit): 3 blockers, 16 major,
  22 minor.
Input already disposed before the round: `writer-findings.md` (about 110
findings of the ticket writers, 9 blockers, with planner dispositions applied
to the spec and decisions 04–13 in commits 6641afc2..853a46af).

Totals: **9 blockers, 35 major, 52 minor** found; resolution in
`round-1-directives.md` (planner decisions on new issues) and in the rewritten
tickets (commit "F16: plan refinement round 1").

## Character of the findings

1. About half of the items are tickets written before the planner's
   dispositions and the owner's answers (3 replicas instead of 5, per-class
   draws instead of one stream, ticket 12 overriding decision 03, SHD-1..3 and
   OVF-1 not adopted, the MetalFX denoised exclusion not implemented, depth copy
   owned three times, angle fade written into reserved words, D07 missing). They
   are fixed by applying the existing decisions, not by new ones.
2. New design issues found against the code (decided in the directives):
   decal guide gates read signals that unlit / legacy modes do not produce;
   forced Apple9 "0 px vs native" fails by construction where Apple9 changes
   presets; the `shadeSurface` transmitted-term edit was keyed on a bit that
   opaque overflow pipelines also carry; `volumeScale` is not output by the
   stages the raster transport reuses; the raster reference's mask rule
   removed every pixel of closed slabs and omitted the MS term; the lit
   overflow path's argument table cannot carry the transparency bindings;
   MetalFX temporal tests are refused with any lighting option; a decal
   control that cannot fail; LIT-2's caster was itself blended.
3. Process issues: dependency cycle through the clip tool (20 ↔ 42),
   capture-signal id collisions, missing options and report fields in 03,
   tickets larger than one agent-day (31, 33, 35, 38b).
