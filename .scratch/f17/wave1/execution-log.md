# F17 wave 1: execution log (input of ticket P10)

Raw observations of the first execution wave, 2026-12-20, kept by the orchestrator. Ticket P10 turns them into
`metrics.md`; nothing here is a measurement of the engine.

## Process deviations found while executing

1. Briefs and ready records. The tickets merged before 00b (00a, 02, 03a, 03b, 04, 05, 06, 08a, 08d, 09a, 09c, 09d, 00b,
   01 step 1) were launched without a committed brief and merged without a ready record, so `phase_status.py status`
   reports them below `merged`. From 03c on every merge has a ready record, and from 31 on every writer starts from a brief
   committed under `.scratch/f17/briefs/`.
2. The brief omits the plan-ticket JSON block. `tools/phase_brief.py render` copies the prose but not the `tests` list,
   so a writer that follows only the brief invents test-case names (seen on 35; renamed by the orchestrator before the merge).
   Until the generator is fixed, the writer prompt asks for the JSON block of the ticket file as well (it sits above the
   answer key).
3. Writers did not write `<id>-report.md` nor run `f16_ticket_ready.py` (writer rules of 00a); the hand-back message was
   the report. The orchestrator writes the ready record.
4. Recurrent cold-read defects that became conventions instead of per-ticket fixes: R13 (sys.path insert under `-I`,
   exceptions count as FAIL), its amendment (the stricter AssertionError-only runner of the reference tickets), R14
   (doctest summaries are numbers).
6. Rehearsals that stopped on a real finding (method rule M2 working as intended): DOF-5 (whole-image energy includes the
   near-over-far composite by design; the metric now sums `ROI_ENERGY`) and DOF-1 radius (the correct model exceeds R/sqrt(2)
   by the second moment of the algorithm's own filters, derived 8.495838 px^2 against 8.495829 measured; the metric now
   compares with `sqrt(R^2/2 + FAR_POINT_FILTER_M2)`). Both were found on the CPU before any device run.
7. Convention R15 (runner wording "not caught" means the R13 amendment; record and margin format) replaced four per-ticket
   fixes of the same defect (10, 15, 40b, 47b, 48 use the wording).
5. Owner decision D21 (2026-12-20): the F13/F14 corpus leaves the baseline, because its reference clips were deleted on
   2026-12-18.

## Per-ticket counts

| ticket | cold-read rounds | blocking defects | writer deviations | orchestrator mutant |
|---|---|---|---|---|
| 03b | 1 + check | 1 | step-2 red not observed | referenceSamples = 0 |
| 06 | 1 + check | 1 | none | NaN written through |
| 07 | 1 | 0 | none | stub returns true |
| 03c | 1 + check | 3 | none | module tuple returned |
| 00b | 2 + check | 6 + 5 | none | Refused handler removed |
| 31 | 1 | 0 | none | stratum width doubled |
| 21 | 1 + check | 1 | none | no sqrt |
| 07a | 1 | 0 | missing include, one extra commit | hand clamp in the kernel |
| 41 | 2 + check | 4 + 6 | none | tab no longer a separator |
| 35 | 2 + check | 3 + 1 | steps 2+3 in one commit; test names (deviation 2) | cut time moved one frame |
| 30 | 4 + check | r4: 3 | none | box-filter crossing at n + 0.25 |
| 40 | 2 + check | 9 + 2 | duplicate-size test line corrected (3, not 5) | last two tetrahedral weights swapped (a tie-break mutant is equivalent) |
| 47b | 1 + check | 6 | none | above: s >= hi |
| 40b | 1 + check | 8 | steps 2-4 in one pass | aspect applied to the vertical vignette coordinate |
| 42 | 1 + check | 2 | comparison script from a scratch file | red and green index strides exchanged |
| 20 | 2 + check | r1: several; r2: 3 | steps 2-4 in one pass | (not merged: step-5 rehearsal stopped, see 6) |
