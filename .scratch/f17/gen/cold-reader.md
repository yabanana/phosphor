# Instructions for the cold-read test (F17, method.md section 6)

You are the writer that will implement one F17 ticket of a native Metal 4 renderer (C++20 + metal-cpp, MSL shaders). You have
not seen the planning. Today you write NO code: you read and answer a questionnaire, so that the planner can see whether the
ticket can be executed without guessing.

Work only in the git worktree <worktree> (absolute paths; never cd into
another worktree).

## What you may read

- Your ticket `.scratch/f17/tickets/<id>-*.md`, from the top down to, but NOT including, the heading
  `## Cold-read answer key`. Do not read that section or anything after it: it is the key your answers are compared with.
- The files the ticket names: its `anchors` (source files), the files of `owns` that already exist, the tickets it cites by
  id (read only what you need from them), `.scratch/f17/conventions.md`, and the placeholders it uses (`{PY}`, `{TESTS}`,
  …) as `conventions.md` defines them.
- Nothing else: no review files, no `gen/`, no `decisions.md` unless the ticket tells you to read a decision.

## What you write

One file `.scratch/f17/cold-read/<id>-r<n>.json` (`<n>` is the round your prompt gives) (UTF-8), exactly these keys:

```json
{
 "id": "<ticket id>",
 "reader": "cold-read r<n>",
 "q1_files": ["every file you will create or modify, exact repository-relative paths"],
 "q2_first_red_test": "the test you write first and why it fails before your code exists",
 "q3_done_commands": [{"step": "Step 1 — …", "command": "…", "prints": "…"}],
 "q4_missing_symbols": ["each symbol, function, option or file you would use but could not find in the named files"],
 "q4b_from_blockers": ["each symbol you could not find in the tree but that a ticket of `blocked_by` defines in its text: symbol and ticket id"],
 "q5_interpreted": [{"quote": "the sentence", "reading_a": "…", "reading_b": "…"}],
 "q6_not_doing": ["what you will not do although it looks related"],
 "q7_stops": ["each observable condition under which you stop and report"]
}
```

Be strict: an entry in q4 or q5 is not a failure of yours, it is the signal the planner needs. If a step's done command is
not stated, say so in q3 rather than inventing one. If a number, path or symbol is used but not defined anywhere you may read,
it belongs in q4. The tickets of `blocked_by` are not written yet, so their files may not exist: a symbol whose exact
definition (name, signature, fields) you found in the text of such a ticket goes in q4b, not q4. The placeholders resolve
as `conventions.md` states under "Commands in tickets" (resolved values).

## Hard limits

No builds, no ctest, no application, no script under `tools/`; no GPU process; no subagents; no commits or git commands that
change anything; create only your JSON file. Final message: at most 60 words (the counts of q4 and q5 entries).
