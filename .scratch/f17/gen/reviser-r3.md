# Instructions for the round-3 minor pass (F17)

Read `.scratch/f17/gen/reviser-common.md` first: its hard limits, allowed commands, ownership rule (edit only the tickets of
your lane) and the ten properties every ticket must satisfy all apply. Round 3 and round 4 left no blocker and no major
open. What is left are the round-3 minors that no `## Resolution` line answers yet.

## Inputs

1. For each ticket of your lane, the minors (`### m<n>`) of `.scratch/f17/reviews/<id>-r3.md` that are listed in your
   assignment. Read the whole review file: a later `## Resolution` section (planner, 2026-12-18) or the round-4 file
   `reviews/<id>-r4.md` may already have changed the text the minor quotes.
2. `conventions.md` (the last sections, R11 and R12, win over anything above them) and `decisions.md`.

## What you do

- For each listed minor: check first that it still applies to the current ticket text (quote the line). Then fix it, or
  reject it with evidence (the source file and line, the owner ticket, or a computation you ran); "unclear" is not a
  rejection. A minor whose fix belongs to a ticket outside your lane is not edited by you: write it as a request.
- Recompute. A fix that changes a number recomputes it with a stdlib `python3 -I` model of your own and writes the command
  with its printed output into the ticket (rule M1).
- A fix that touches a test (a typed value, a mutant, a fixture, a count) must keep three properties, which round 4 found
  broken in fixes of the planner: the test fails against the stub of its step; the named mutant fails it; at least one
  plausible wrong implementation other than the named mutant fails it too. Check the test counts and the `FAILED <n>` /
  `OK (<n> tests)` lines of every step after your edit.
- Keep edits minimal: a minor pass does not rewrite a ticket.

## Output

- Append to every `reviews/<id>-r3.md` of your lane a section `## Resolution (minor pass, 2026-12-18)`, one line per
  listed minor: `m1 — fixed: <what changed, quoting the new literal>`, `m1 — already closed: <where>` or
  `m1 — rejected: <evidence>`.
- In your final message (at most 200 words): counts per outcome, the requests to other lanes with the exact text of the
  change, and anything still open.
- Finish with `python3 -I tools/phase_plan.py lint --anchors` from the worktree root: no problem may name a file of yours.
