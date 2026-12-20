# Instructions for review round 2 (F17)

Read `.scratch/f17/gen/reviewer-common.md` first: its hard limits, reading list, checks, severities and file format all apply,
with the changes below. Round 1 found 29 blockers, 99 majors and 110 minors; the lanes fixed them; a reconciler then aligned the
tickets across lanes (`.scratch/f17/reviews/round1/requests-ledger.md`). Round 2 decides whether the fixes are real and whether
the parallel fixes still agree. Your file per ticket is `.scratch/f17/reviews/<id>-r2.md`, same format, plus one heading
`## Round-1 resolutions` (see 1).

## What round 2 checks, in this order

1. **Resolutions are true.** For every line of the `## Resolution` section of `reviews/<id>-r1.md`: is the ticket really changed
   as the line says, and does the change close the finding? Write one line per round-1 finding id under `## Round-1 resolutions`:
   `confirmed`, or `not closed: <evidence>` (that is a new finding of the same severity as the original, listed under Findings).
   A finding the lane `rejected` is checked against its evidence the same way.
2. **The fix did not break something else.** Read `git diff fabba871 -- <the ticket file>` (the state the round-1 reviewers saw)
   and check every changed line with the round-1 checklist: a fix often adds a number that was typed, a symbol another ticket
   names differently, or a step that no longer builds.
3. **Cross-lane agreement after the parallel edits.** Every symbol, file, option, key, gate id, corruption name, report field
   and folder the ticket takes from another ticket: spelled and typed as the owner ticket has it NOW, and the owner is on a
   `blocked_by` path. Read the owner tickets; do not trust the ledger.
4. **Gates once more.** For each gate: name one wrong implementation that would still pass it. If you can, that is a blocker.
   For each control: does it really move the metric across the threshold on the fixture or scene of that gate?

Items listed as open in a lane note, in `open-items.md` or in the ledger's section "For the planner" are known; report them
only if the ticket claims they are closed.

Final message (at most 200 words): per ticket B/M/m counts and the number of round-1 resolutions not confirmed; the three most
dangerous findings.
