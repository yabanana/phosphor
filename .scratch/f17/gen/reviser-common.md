# Common instructions for ticket revisers (F17, round 1)

You revise planning tickets (documents only) of phase F17 (cinematic post-processing) of a native Metal 4 renderer (C++20 +
metal-cpp, MSL shaders). The tickets were drafted eleven days ago; the drafters reported gaps (`.scratch/f17/open-items.md`),
and the cross-epic contracts were then fixed in `.scratch/f17/conventions.md`, section "Round-1 contracts" (rules R1–R6), and
in `.scratch/f17/decisions.md` (amendments dated 2026-12-13, new decision D20). Your job: make YOUR tickets correct against
those contracts and against the source tree as it is now, and close the open items assigned to you.

Work ONLY in the git worktree that contains this file (the `plan-f17` worktree). Use absolute paths. Never read-modify or write
any other worktree.

## Hard limits

- Other sessions are building and testing on this machine. Do NOT build, do NOT run ctest, the application, or any script under
  `tools/` except the linter. Do NOT start any GPU process. Do not spawn subagents. Do not commit, do not use git to change
  anything (read-only `git log`, `git show`, `git diff` are fine).
- You may edit or create ONLY: the ticket files of your id range in `.scratch/f17/tickets/`, new tickets explicitly assigned to
  you, and your resolution note (below). You may not edit `conventions.md`, `decisions.md`, `map.md`, `TEMPLATE.md`,
  `method.md`, `open-items.md` or another lane's ticket: when one of them is wrong or insufficient, say so in your note.
- Allowed commands: reading tools (Read, rg, fd, wc); `python3 -I` with the standard library (arithmetic, and text edits of
  your own ticket files); `python3 -I tools/phase_plan.py lint --anchors` from the worktree root.

## What changed since the draft

- The tree was merged with the current F16 branch (502 commits). Anchors are literal strings and almost all survived, but every
  statement a ticket makes about existing code (a signature, an option, a count, a file path, what a tool prints) must be
  re-read in the source now. `tools/f16_battery.py`, `tools/f16_check.py`, `tools/f16_corpus.py`, `src/app/engine.cpp`,
  `src/core/launch_options.*`, `src/platform/metal/linear_capture.cpp`, `src/renderer/gpu_types.h` changed most.
- The engine has `--capture-linear-frame`, `--capture-linear-accumulate N` and `--capture-linear-sequence` (read them in
  `src/core/launch_options.h` and `.cpp`).

## Read first

`.scratch/f17/conventions.md` (whole, the last section wins), `decisions.md`, `TEMPLATE.md`, `method.md`, `open-items.md`,
`tools/phase_plan.py` (lint rules), then your tickets and the source they anchor to.

## What every ticket of yours must satisfy after the revision

1. **Contracts R1–R6** applied literally: names, signatures, block ownership, closed lists, placeholders, the capture rules.
2. **Red runs build.** In every code ticket the first step creates stubs (functions returning 0, false or the input unchanged)
   together with the tests; the red is a test that builds and fails BY VALUE, with the count it reports. No red by compile
   error. Later steps replace stubs.
3. **Test names.** `tests/f17/<id>.cmake` registers ctest `f17_<id>_doctest` (and `f17_<id>_python` per Python test file);
   "Done when" quotes the ctest names; the JSON `tests` keep the case names with their mutants.
4. **Device gates carry argv.** Every gate of level L2 or L3 has `argv` (a JSON list starting with `"{APP}"` or with
   `"{PY}"`/`"{NPY}"` and a runner script), `expect_exit`, and `control_argv` + `control_expect_exit` where the control is a
   separate run. Every option in an argv must exist in the parser now or be an option ticket 03a adds (name it exactly as in
   `conventions.md`). No shell syntax.
5. **Rule M1, no typed number.** Every expected value, size, count and tolerance quotes the command that computed it (run it
   again if a contract changed the inputs) or is `open:<the command or record that will compute it>`.
6. **Mutants and controls are real.** Every test names the code change that turns it red and the wrong value it then gives;
   every gate's control is a named corruption from the closed list of rule R3 (tell ticket 03a's reviser your names through
   your note) or a CPU control computed by the evaluator.
7. **Ownership.** One owner per file; a stub another ticket created is in both `owns` and `shares`; no ticket owns engine and
   runner files together; size waivers only as rule R6 allows (otherwise split the ticket and give the new ticket an id in
   your range).
8. **`needs`.** `f16-merge` when it anchors into existing code that F16 may still change; `gpu-window`, `quiet-window`,
   `spike`, `owner` as `gen/drafter-common.md` defines them (rule R6 for `owner`).
9. **Dependencies are true.** `blocked_by` lists every ticket whose file, symbol or record yours needs, each with its reason;
   no edge without a need. If you add a new ticket, wire it.
10. **A weaker agent can execute it.** The reader is a Sonnet-class writer with only the ticket and the files it names:
    formulas written out with units, every symbol named, "Stop if" observable, the cold-read answer key filled and true.

## The open items

Your prompt lists the ids assigned to you. For each: fix it in the tickets, or state precisely why it stays open and what
closes it (a spike of ticket P09, the research of P03, the owner). Items of kind `verify` are closed only by reading the source
(quote file and symbol) or stay open with the device step that will check them (an L2 smoke gate in the right ticket).

## Resolution note

Write `.scratch/f17/reviews/round1/<your lane>.md`:

1. One line per assigned open item: `<id> — fixed in <ticket(s)>: <what>` or `<id> — open: <why, what closes it>`.
2. Requests to other lanes or to the contracts: exact text of the change you need (a name for rule R3, a field, an option).
3. Statements still unverified, with the gate or step that will verify them.
4. Counts: tickets changed, tickets added, gates with argv / gates without, thresholds still `open:`.

Finish with `python3 -I tools/phase_plan.py lint --anchors`: no problem may name a file of yours (problems naming other lanes'
files are expected while they work). Your final message: at most 300 words — what you changed, what stays open, and the
requests of point 2.
