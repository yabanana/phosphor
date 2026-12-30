# Common instructions for ticket drafters (F17)

You are drafting planning tickets (documents only) for phase F17 (cinematic post-processing) of a native Metal 4 renderer
(C++20 + metal-cpp, MSL shaders). Work ONLY in the git worktree whose root is the directory that contains this file's
`.scratch/` folder (the `plan-f17` worktree). Use absolute paths. Never `cd` into, read-modify or write any other worktree.

## Hard limits

- A long GPU test battery is running on this machine. Do NOT build, do NOT run ctest, the application, or any script under
  `tools/` except the linter command below. Do NOT start any GPU process.
- Do not spawn subagents. Do not commit. Do not edit any file except the ticket files assigned to you (create them in
  `.scratch/f17/tickets/`). You may create throw-away files only in your session scratch directory.
- Allowed commands: reading tools (Read, rg, fd, wc); `python3` with the standard library only, for arithmetic; and
  `python3 -I tools/phase_plan.py lint --anchors` run from the worktree root (instant, CPU only).

## Read first, fully, in this order

All under `.scratch/f17/`: `method.md`, `TEMPLATE.md`, `conventions.md`, `decisions.md`, `map.md`, `retro-f16.md`. Then the three
exemplar tickets `tickets/02-*.md`, `tickets/04-*.md`, `tickets/05-*.md`: they show the expected precision and the exact
format. Then `tools/phase_plan.py`: its lint rules are binding. Then the source files your tickets anchor to.

## Who reads a ticket

A weaker coding agent (Sonnet class) that has ONLY the ticket, the files it names and the standing writer rules. Therefore:

- Write out every formula with every symbol and its unit. Name every file, function, struct, field and option exactly.
- Rule M1, no typed number: every expected value, threshold, count or tolerance is computed by a command you actually ran, and
  the ticket quotes that command. If you cannot compute it now, write `open:<what will compute it>`; never guess.
- For every test, name the concrete mutant: the code change that must turn it red and the wrong value it then produces.
- Every "Stop if" is an observable condition. Never write "as usual", "similar to", "like the others", "etc.".
- A test never compares the function under test with itself. No test asserts a total over a set other tickets extend.
- Every gate must be runnable at the final tip of the phase (each effect has its own option).

## Format (enforced by the linter)

- The file starts with one fenced block whose info string is `json plan-ticket`, holding strict JSON (no comments) with the keys
  `id`, `title`, `epic`, `kind`, `roadmap`, `blocked_by` (objects `{id, why}`), `needs`, `decisions`, `lane`, `owns`, optional
  `shares`, optional `anchors` (objects `{file, find, why}`; `find` is a literal string that occurs EXACTLY once in that file of
  this worktree: verify with `rg -cF`), `tests` (objects `{id, level, mutant}`), `gates` (objects `{id, level, metric,
  threshold, control}`), `state` = `"draft"`. The helper `.scratch/f17/gen/mk.py` can write the block for you; using it is
  optional.
- Sections for code kinds (`harness`, `contract`, `reference`, `kernel`, `integration`, `runner`, `fixture`): `## Objective`,
  `## Contracts`, `## Steps`, `## Done when`, `## Out of scope`, `## Cold-read answer key`. Each step is `### Step N — title`
  (an em dash) with `- **Do:**`, `- **Green:**`, `- **Stop if:**`, and `- **Red:**` in at least one step of the ticket.
- Sections for kinds `planning`, `decision`, `spike`, `gate`, `closure`: `## Objective`, `## Steps` (each with `- **Do:**` and
  `- **Green:**`), `## Done when`, `## Out of scope`.
- Limits: at most 6 steps, 8 owned files and one `.metal` file per ticket. A ticket never owns both engine files (`src/`,
  `shaders/`, `bench/`) and runner files (`tools/`). One owner per file across ALL tickets; a file created as a stub by ticket
  07 and then replaced is listed in both `owns` and `shares` of the replacing ticket.
- `needs`: `f16-merge` when the ticket anchors into a file that the F16 closure may still change (anything existing under
  `src/app`, `src/platform/metal`, `src/core`, `src/diagnostics`, `shaders/post.metal`, `tools/f16_*`); `gpu-window` for L2 or
  L3 work; `quiet-window` for timing; `spike` when it waits for a spike of ticket P09; `owner` when it depends on a decision
  whose status is `owner`.
- No absolute home paths and no e-mail addresses anywhere (the tickets are mirrored to a public tracker).

## Conventions

Use `conventions.md` exactly: file locations and names, pass names, option names, capture ids, gate id prefixes, the stage
interface (declared by ticket 07; the insertion into the frame and the identity gates are ticket 07b), the command placeholders
(`{TESTS}`, `{PY}`, `{SYNTAX}`, `{ARGS}`, `{APP}`), the levels L0–L3, and the feature slice reference → kernel → integration
(portable rules, then Metal) → runner → gate. Device commands (`{APP} …`) are argv lists for the orchestrator only. Cite
decisions by id in `decisions` and say in Contracts which default you implement. If your design needs a decision, an option, a
pass name, a capture id or a stage hook that does not exist, do not invent it inside a ticket: list it in your final report.

## The linter and the other drafters

Other agents are drafting other id ranges in the same folder at the same time. The linter output will contain problems about
their files, about roadmap coverage and about unconsumed decisions. Fix every problem that names YOUR files and leave the rest.

## Final report (at most 500 words)

1. Tickets written: id, kind, one-line objective.
2. Decisions, options, names or hooks you needed that do not exist.
3. Contradictions or gaps you found in `conventions.md`, `decisions.md` or `map.md`.
4. Every statement in your tickets that you could not verify in the source.
5. Every number left `open:`, with what will compute it.
