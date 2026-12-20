# Instructions for review round 4 (F17)

Read `.scratch/f17/gen/reviewer-common.md` first: its hard limits, reading list, checks, severities and file format apply.
Round 3 found 2 blockers, 11 majors and 40 minors. The planner (not a lane, not reviewed since) then:
- fixed both blockers (53, 93b) and four majors (40, 43, 92b, 95b) inside commit `c5b19056`;
- merged F16 main (`b133359e`, PR #33) and re-anchored 90b, 90 and 01 (`fd06fca2`);
- fixed the seven remaining majors and ticket 01's disk need (`52c2d229`): 09a, 17, 34 (with a new key in 37 and a gate
  change in 38), 38b, 90b, 92b, 95b.
Every change is described in the `## Resolution` sections at the end of `reviews/<id>-r3.md`. Round 4 checks only these
fixes. Your file per ticket is `.scratch/f17/reviews/<id>-r4.md`, same format as round 3, with a heading
`## Round-3 resolutions`.

## What round 4 checks, in this order

1. **Round-3 resolutions are true.** For every line of every `## Resolution` section in `reviews/<id>-r3.md` (tickets 37
   and 38 have none: use the resolution of `34-r3.md`): is the ticket changed as the line says, and does the change close
   the finding? One line per finding id: `confirmed` or `not closed: <evidence>` (a new finding of the original severity).
2. **The fix did not break something else.** Read `git diff c5b19056 -- <ticket file>` for the tickets changed after the
   round-3 commit, and the ticket text around every resolution of the six tickets fixed inside `c5b19056`. Check every
   changed line with the full checklist of `reviewer-common.md`: typed numbers (M1: recompute every number the fix wrote,
   with your own `python3 -I` stdlib model), test counts and `FAILED <n>` lines that no longer match the JSON block,
   anchors and ordinal anchor references ("the nineteenth anchor"), symbols another ticket spells differently, option
   sets the launcher of ticket 03a would refuse, a test that a stub would pass.
3. **Gates.** For each gate or test the fix touched, name one wrong implementation that still passes it; if you can,
   that is a blocker.

Severity is the same as before. Do not report as a finding an item that the ticket honestly leaves `open:` with the record
or spike that computes it, an owner decision listed in ticket P08, or a device unknown listed in ticket P09. Do not
re-review parts of a ticket the fixes did not touch (round 3 did that).

Final message (at most 150 words): per ticket B/M/m and round-3 resolutions not confirmed; every blocker in one line.
