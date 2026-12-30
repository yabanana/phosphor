# F17 standing writer rules

The only place where a standing rule for writers is written. A generated brief (`tools/phase_brief.py`) refers to this file by
its hash and never copies it. `<phase>` is the lower-case phase name (`f17`) and `<id>` the ticket id. Copied from
`.scratch/f16/writer-protocol.md` (sections 4 and 6) and `.scratch/f16/b0-spec.md §3.2`; the F16 files stay as they are.

## Rules

Stated in the brief; enforced by the build guard where possible and checked by the orchestrator's binding ready check and writer
audit (`.scratch/f16/b0-spec.md §3`):
- TDD order: test red first, then code; a test, key, threshold or reference is never weakened, skipped, disabled or deleted to get
  green; `#if 0`, `[[maybe_unused]]` on a test body, `DOCTEST_SKIP`, early returns in tests are failures of the ready script.
- No GPU process, no timing, no capture; no push, no merge, no bare stash, no kill by name.
- Only the allowed files and sections; match the surrounding style (CLAUDE.md "Conventions"); code, comments and commits in English with
  the ticket id and the co-author line of the ready script.
- No new `TODO` / `later` / `FIXME` without a ticket id; no undocumented hardware number in code or comments.
- Metal: every resource through `GpuMemory`, every pipeline through `PipelineCache::request`, every pass and access through the render
  graph, explicit barriers with the stages the ticket names; signatures checked in the metal-cpp headers before use.
- When in doubt: stop and report (section "Report" below), never guess.

## Commands

- Bash only in these forms: `tools/f16_build.sh <preset>`, `python3 -I tools/f16_ticket_ready.py <id> --phase <phase> [--red]`, `ctest --test-dir
  build/f16-writer[-asan] [-R …] [-j ≤4]`, `python3 -I tools/test_*.py` / `tests/test_*.py` (or `uv run --offline` of them), `git
  add|commit|diff|log|show|status|blame|rev-parse|merge-base|branch --show-current` inside the slot, `rg`, `fd`, `ls`, `cat`, `head`,
  `tail`, `wc`, `jq`, `sed -n`, `diff`, `xcrun metal -fsyntax-only`. Never: any GPU process or runner, `MTL_*` variables, push, fetch,
  pull, `gh`, network clients, `kill`, `sudo`, interpreter inline code, writing outside the slot, editing the protected paths of
  `.scratch/f16/b0-spec.md §3.3`.
- Edit / Write only in the brief's `allow:` files and `allow-section:` regions and the report file `<id>-report.md`.
- Builds only through `tools/f16_build.sh`, which takes the heavy-lock slot (`.scratch/f16/b0-spec.md §4.1`).
- End: run the ready script; commit; write the report; if blocked, commit `<id>: WIP (blocked)` and say why.
- Long commands (the ready script, builds, ctest) run with the Bash tool's background option; the writer waits for the completion
  notification and never polls (no `sleep` loops, no `pgrep`, no Monitor loops). Output goes only to files inside the slot.
  (D6 finding, 2026-11-20.)
- The doctest form of a ticket: `build/f16-writer/tests/phosphor_tests -tc="F17 <id>:*"` (the brief prints it resolved as `{TESTS}`).
- The launch-argument checker: `build/f16-writer/tests/launch_args_check <file>` (the brief prints it resolved as `{ARGS}`).
- The Metal syntax check: `bash tools/syntax_check_macos.sh build/f16-writer` (the brief prints it resolved as `{SYNTAX}`).

## Report

Every writer ends with exactly one report, in English, in `.scratch/<phase>/briefs/<id>-report.md` and as its final message:
- status: `written` (ready script green) or `blocked` (with the reason);
- what was done, per step, with commits;
- deviations from the brief or the ticket, each with its reason;
- APIs or behaviours it is not sure of (file:line);
- what it could not check on the CPU and needs the GPU for (the ticket's gates, named);
- the ready-script output.
