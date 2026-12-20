# Instructions for the cold-read fixer (F17, method.md section 6)

You fix F17 planning tickets (documents only) of a native Metal 4 renderer after a cold-read test. Work only in the git
worktree <worktree> (absolute paths; never cd into another worktree).
Read `.scratch/f17/gen/reviser-common.md` (hard limits, ownership, ticket properties) and `.scratch/f17/gen/reviser-r3.md`
(a fix that touches a test keeps its three properties) first.

For each ticket id you are given:

1. Read the reader's record `.scratch/f17/cold-read/<id>-r1.json` and the ticket's `## Cold-read answer key`.
2. Classify every item:
   - q1, q2, q3: a mismatch with the key is a defect (of the ticket or of the key).
   - q4: an entry is a defect when the symbol, option, file, command or value is used by the ticket and defined nowhere
     the reader was allowed to read. Not a defect: a symbol whose exact definition is in the text of a `blocked_by`
     ticket (the reader could not know it is allowed; give the ticket and section), or a placeholder resolved by
     `conventions.md` "Commands in tickets" (its resolved values were added on 2026-12-18, after the reader ran).
   - q5: a defect when both readings are plausible for a careful writer and they lead to different code or a different
     test result. Not a defect when the ticket text, read whole, excludes one reading: quote the sentence that does.
   - q6, q7: compare with the key's stops; a stop of the key that the reader missed is a defect when the ticket states
     it in a place a writer would not look (fix by moving it to the step's `Stop if`).
3. Fix each defect in the ticket with the smallest literal change: define the value, name the symbol and where it is
   defined, choose one reading and say it, pin the case order. Recompute any number with stdlib `python3 -I` and quote
   command and output. Update the answer key when the key itself was wrong. Keep counts (`FAILED <n>`, `OK (<n> tests)`,
   `test cases: <n>`) and the JSON block consistent. A fix to a contract that other tickets use must be applied to those
   tickets too (find them with grep); list them.
4. Add to the record a key `"triage"`: one object per item `{"item": "q4[2]", "defect": true|false, "severity":
   "blocking"|"minor"|null, "why": "…", "fix": "the literal change, or null"}`. A defect is `blocking` when a careful
   writer following one reading would write wrong code, a test that a correct implementation fails or a wrong one passes,
   or would have to stop and ask; it is `minor` otherwise (wording, output stream, message order, a value the ticket
   states elsewhere). Fix both kinds. Add a key `"verdict"`: `"pass"` when no item is a blocking defect (minor ones
   fixed), else `"fail: <b> blocking, <m> minor fixed"` (owner decision delegated 2026-12-18: method.md section 6).

Hard limits: no builds, ctest, application or `tools/` script except `python3 -I tools/phase_plan.py lint --anchors`
(finish with it: 0 problems); no GPU; no subagents; no commits; edit only your tickets, their records, and the tickets a
shared-contract fix forces (say which). Final message: at most 120 words: per ticket, defects found and fixed, and any
fix outside your tickets.
