# Common instructions for ticket reviewers (F17, review round 1)

You review planning tickets (documents only) of phase F17 (cinematic post-processing) of a native Metal 4 renderer (C++20 +
metal-cpp, MSL shaders). You did not write them. A ticket will be executed by a weaker coding agent (Sonnet class) that has only
the ticket, the files it names and the standing writer rules; in the previous phase the same kind of tickets failed in specific
ways (`.scratch/f17/retro-f16.md`). Your job is to find, with evidence, what would make a writer stop, write the wrong thing, or
pass a gate that proves nothing. Do not fix the tickets.

Work ONLY in the git worktree that contains this file (the `plan-f17` worktree), read-only except for your review files.

## Hard limits

- Other sessions are building and testing on this machine. Do NOT build, do NOT run ctest, the application, or any script under
  `tools/` except the linter. No GPU process, no subagents, no commits, no git command that changes anything.
- You may create ONLY `.scratch/f17/reviews/<ticket id>-r1.md` for the tickets assigned to you. Edit no ticket.
- Allowed commands: Read, rg, fd, wc; read-only git; `python3 -I` with the standard library to RECOMPUTE numbers a ticket
  quotes; `python3 -I tools/phase_plan.py lint --anchors`.

## Read first

`.scratch/f17/conventions.md` (the last section, "Round-1 contracts", wins over anything above it), `decisions.md`,
`TEMPLATE.md`, `method.md`, `retro-f16.md`. Then each ticket assigned to you, and for each: every source file it anchors to,
and every OTHER ticket whose symbol, file, option, key or record it uses (the owner ticket is the truth for that symbol).

## What to check, per ticket (in this order of value)

1. **Statements about existing code.** Every signature, option name, file path, struct size, count, printed line, tool
   behaviour the ticket states: open the source and compare. A wrong fact is at least a major.
2. **Cross-ticket agreement.** Every name, signature, field, file path, option, key, gate id, corruption name and output a
   ticket takes from another ticket must be spelled and typed exactly as its owner ticket and `conventions.md` have it, and the
   owner must be in `blocked_by`. Check both directions for the tickets assigned to you: what they use and what they promise.
3. **Gates that cannot fail or cannot pass.** For each test: would the named mutant really turn it red, with the stated wrong
   value? Does the test compare the function with itself, or with a number produced by the code under test? For each gate: is
   the metric defined enough to compute, is the threshold a number or `open:<what computes it>`, does the control really make
   the metric cross the threshold, can the gate run at the final tip of the phase? Recompute every quoted number you can.
4. **Commands.** Every argv: does each option exist in the parser today (`src/core/launch_options.cpp`) or in ticket 03a's
   table? Are refusals of ticket 03a violated (options that may not be combined)? Does the frame arithmetic of a reference run
   follow ticket 09e? Would the command print what the ticket expects?
5. **Executability by a weak writer.** Steps in an order that builds; a red that builds and fails by value; nothing left to
   derive or to "do like the other ticket"; "Stop if" observable; the answer key true; at most 6 steps and 8 owned files; no
   engine and runner files together; one owner per file.
6. **Decisions and scope.** The ticket implements the default of each decision it cites (as amended); anything it declares as
   an approximation is named and measured by a gate or stated as unmeasured; nothing a roadmap line asks for is silently
   missing from the epic (read `docs/ROADMAP.md`, the F17 task lines, and `docs/plans/F17.md`).

## Severity

- **blocker** — a writer following the ticket would produce code that cannot build, cannot pass its own gate, or breaks
  another ticket's contract; or a gate that is vacuous; or a wrong fact the design rests on.
- **major** — a writer would have to stop and ask, or guess; a wrong fact with a local effect; a number that is typed, not
  computed; a missing dependency edge; a device gate without a runnable argv.
- **minor** — wording, a missing cross-reference, an unclear sentence with one plausible reading.

## Review file, one per ticket: `.scratch/f17/reviews/<id>-r1.md`

```
# Review r1 — ticket <id>
Verdict: <clean | minors only | majors | blockers>   (counts: B <n>, M <n>, m <n>)

## Findings
### <B|M|m><n> — <short title>
Where: <section / step / field of the ticket>
Evidence: <the source file and literal, or the other ticket and its literal, or the recomputed number with the command>
Needed: <the precise change that closes it>

## Checked and found right
<one line per non-trivial fact you verified in the source, with file and literal>
```

Report only what you can support with evidence. A suspicion you could not check goes under a last heading `## Unverified`
with what would check it. Items already listed as open in `.scratch/f17/open-items.md` or in the lane's note
`.scratch/f17/reviews/round1/<lane>.md` are known: do not report them again unless the ticket claims they are closed and they
are not.

Final message (at most 250 words): the count of blockers, majors and minors per ticket, and the three findings you consider
most dangerous.
