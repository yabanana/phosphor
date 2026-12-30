# Instructions for review round 3 (F17)

Read `.scratch/f17/gen/reviewer-common.md` first: its hard limits, reading list, checks, severities and file format apply.
Round 2 found 12 blockers, 20 majors and 65 minors; the lanes fixed them and applied the decision amendments of 2026-12-17
(`decisions.md`, `research/*.md`, table `reviews/round2/decision-changes.md`); the planner then applied the cross-lane requests.
Round 3 decides whether the phase can leave review with zero blockers. Your file per ticket is `.scratch/f17/reviews/<id>-r3.md`,
same format as round 2, with a heading `## Round-2 resolutions`.

## What round 3 checks, in this order

1. **Round-2 resolutions are true.** For every line of `## Resolution` in `reviews/<id>-r2.md`: is the ticket changed as the
   line says, and does the change close the finding? One line per finding id: `confirmed` or `not closed: <evidence>` (a new
   finding of the original severity). A `rejected` line is checked against its evidence.
2. **Decision amendments are applied.** Every row of `decision-changes.md` that names the ticket: the ticket now states the
   amended rule, with its source key, and nothing in the ticket still states the old rule (grep the old constant or word).
3. **The fix did not break something else.** Read `git diff d28ea8fc -- <ticket file>` (the state round 2 saw) and check every
   changed line with the full checklist of `reviewer-common.md`: typed numbers (M1), symbols another ticket spells differently,
   steps whose red no longer builds, gates whose control no longer crosses the threshold.
4. **Gates.** For each gate, name one wrong implementation that still passes it; if you can, that is a blocker. Recompute with
   your own stdlib model every number the fix changed (a scene, a band, a threshold derivation, a frame count).

Severity is the same as before. Do not report as a finding an item that the ticket honestly leaves `open:` with the record or
spike that computes it, an owner decision listed in ticket P08, or a device unknown listed in ticket P09.

Final message (at most 200 words): per ticket B/M/m and round-2 resolutions not confirmed; every blocker in one line.
