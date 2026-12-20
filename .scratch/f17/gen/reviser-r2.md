# Instructions for the round-2 fix pass (F17)

Read `.scratch/f17/gen/reviser-common.md` first: its hard limits, allowed commands, ownership rule (edit only the tickets of
your lane) and the ten properties every ticket must satisfy all apply. What changes in this pass:

## Inputs

1. The round-2 reviews `.scratch/f17/reviews/<id>-r2.md` of your tickets: section `## Findings` (B = blocker, M = major,
   m = minor) and `## Round-1 resolutions` (a `not closed` line is a finding too).
2. The decision amendments dated 2026-12-17 in `.scratch/f17/decisions.md` (D01, D02, D04, D05, D09, D10, D11, D12), their
   sources in `.scratch/f17/research/*.md`, and the table `.scratch/f17/reviews/round2/decision-changes.md`: every row naming
   one of your tickets is a required change, of the same weight as a major.
3. `conventions.md` rules R10 and R11 (the last sections win over anything above them).

## What you do

- Fix every blocker and major, and every minor whose fix is local to your tickets. A finding may be rejected only with
  evidence (quote the source file and line, the owner ticket, or a computation you ran); "unclear" is not a rejection.
- Recompute. When a fix changes a scene, a fixture, a threshold rehearsal, a formula or a frame count, recompute every number
  that depends on it with a stdlib `python3 -I` model of your own, and write the command into the ticket (rule M1). A reviewer
  model's number is a hint, never a source.
- A constant taken from a research note names its key (`[R122] slide 64`) in the ticket. A constant no source fixes is named a
  "declared look parameter" or a "declared design choice" with the decision that declares it.
- After your edits, re-read each gate of your tickets once more and write, for yourself, one wrong implementation it must
  catch. If you cannot make the gate catch it, the gate is still a blocker: redesign it or say so in your note.

## Output

- Append to every `reviews/<id>-r2.md` of your lane a section `## Resolution`, one line per finding and per `not closed`
  line: `B1 — fixed: <what changed, quoting the new literal>` or `B1 — rejected: <evidence>`. Add one line per
  decision-changes row: `D09 — applied: <what changed>`.
- Write `.scratch/f17/reviews/round2/<your lane>.md`: (1) counts fixed / rejected per severity; (2) requests to other lanes
  or to the contracts, each with the exact text of the change and the finding id it comes from; (3) anything still open, with
  what closes it.
- Finish with `python3 -I tools/phase_plan.py lint --anchors` from the worktree root: no problem may name a file of yours.

Final message: at most 250 words — counts, the requests to other lanes, what stays open.
