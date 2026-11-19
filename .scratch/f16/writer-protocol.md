# F16 writer protocol (part B)

Adopted by the owner on 2026-11-19. It applies only after the owner's "Sì, implementa" for part B; until then nothing here is built,
installed or run. It changes how the 64 tickets are executed, not which tickets exist: the ticket set in `issues/` stays final (owner,
2026-11-19), and no ticket's gates, thresholds or references change.

## 1. Roles

- **Writers: Sonnet subagents only.** One subagent per ticket, in its own git worktree and branch (`f16/<ticket-id>`) cut from the
  current tip of `phase/f16`. A writer writes code, tests, runners and shaders, and runs CPU-side checks only (section 5). It never runs
  a GPU process, never measures, never merges.
- **Orchestrator: Opus.** Writes the brief of every ticket (section 3), merges, reviews, runs every GPU process under the lock, judges
  every gate, routes fixes, keeps the status lines. The local model (DwarfStar / DeepSeek V4.1 Flash) is not used (owner, 2026-11-19).
- At most four writers at a time; one heavy job (build or GPU run) at a time on the machine (battery pacing note).

## 2. Step B0: guardrails before wave 1

Opus sets up the guardrails before any ticket is written. Each guardrail has a negative control that must trip (a deliberate violation
attempted in a scratch worktree), recorded in `docs/opt-log.md` with the B0 entry. B0 is a process step, not a ticket; its files land in
one commit `F16: writer guardrails (B0)`.

1. **Hooks** in the writers' Claude Code settings (configured with the update-config skill):
   - PreToolUse, Bash: refuse `phosphor`, `soc_bench`, `f*_spike`, `visual_check`, `archive_check`, `hitch_check`, `f15_check`,
     `f16_check --run`, `f16_clip_check --run`, `f16_band`, `xctrace`, `leaks`, any `MTL_*` environment (every GPU process); refuse
     `git push`, bare `git stash`, `git stash pop`, `pkill`, `killall`, `git reset --hard`, `git checkout` of another branch, `sudo`.
   - PreToolUse, Edit / Write: refuse a path outside the ticket's allowed list (read from the brief's machine-readable block, section 3)
     and always refuse `.scratch/f16/decisions/**`, `.scratch/f16/issues/**`, `build/reference*/**`, `tools/testdata/**` thresholds,
     `shaders/pipelines.mtl4-json` (regenerated only by `tools/harvest_pipelines.sh`, run by Opus), `docs/ROADMAP.md`.
   - PostToolUse, Edit / Write on a C++ / MSL file: compile only the touched translation unit (`ninja -C build/f16-asan <object>` or the
     MSL compile of that file) and return the diagnostics to the writer at once.
   - SubagentStop / Stop: refuse to end while `tools/f16_ticket_ready.sh <id>` (step 4) is not green, unless the writer ends with the
     "blocked" report of section 6.
   - Whether project hooks fire for subagent tool calls and inside subagent worktrees is checked first; if they do not, the same
     rules run as a wrapper the writer must call (`tools/f16_writer_exec.sh`), and the ready script re-checks the diff after the fact.
2. **Sanitizer build** `build/f16-asan`: Debug, `-fsanitize=address,undefined -fno-omit-frame-pointer`,
   `-D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG`, used for `ctest` of `phosphor_core` and the Python tests. Leaks are not
   checked by ASan on macOS; `leaks --atExit` stays a GPU-side check run by Opus.
3. **Warnings and static analysis** for files new or changed in F16: `-Werror -Wconversion -Wsign-conversion -Wshadow
   -Wimplicit-fallthrough` (a per-file list, so existing code is not touched), clang-tidy (`.clang-tidy`: `bugprone-*`,
   `clang-analyzer-*`, `cppcoreguidelines-pro-bounds-*`, `cppcoreguidelines-init-variables`, `performance-*`, project naming), run on the
   diff only; `scan-build` on the portable targets. Tools from `$(brew --prefix llvm)/bin`, versions recorded.
4. **Ready script** `tools/f16_ticket_ready.sh <id>` (section 5).
5. **Compile-time contracts** (written inside tickets 02 and 03, which own layouts, flags and constants; B0 only checks the mechanism):
   - every struct shared with MSL has `static_assert` on size (and member offsets where the compiler accepts `offsetof`) on BOTH sides,
     the C++ side in `src/renderer/gpu_types.h`, the MSL side next to the struct's include (precedent:
     `shaders/forward.metal:56`, `shaders/gpu_scene.metal:29-30`);
   - function-constant indices (28 `TRANSPARENCY`, 29 `DECALS`), the `TRANSPARENCY` bits, buffer slots and graph pass names of F16 are
     constants in one header each, never string or number literals at the use site; a pass name used by a plan, a runner or a budget row
     is checked against that header by a unit test;
   - the render-graph lint (`LintMode` in `CompileOptions`) runs in `ctest` on the portable F16 graphs (Transparency, pyramid, depth
     copy, particle and decal passes).

## 3. Ticket brief

Opus writes one brief per ticket at the start of its wave, against the code of that moment (not in advance: earlier waves change the
code it targets). It lives in `.scratch/f16/briefs/<id>.md` and is the writer's whole context besides the ticket itself.

```
# Brief <id> (wave N, base <sha of phase/f16>)
Ticket: .scratch/f16/issues/<id>-….md (read in full; it wins over this brief, report any conflict)
Steps, in order (one commit per step, message "<id>: …"):
  1. red: add the tests / runner keys listed below; show they fail for the stated reason
  2. code: …
  3. green: the same tests pass; ready script green
Allowed files (machine-readable, read by the hooks):
  allow: src/…/foo.cpp, src/…/foo.h, shaders/…, tests/test_….cpp, tools/…
  allow-section: src/core/launch_options.cpp "F16 transparency options" (between the markers of 03)
Forbidden: everything else; thresholds, references, decisions, other tickets' sections.
APIs: exact metal-cpp signatures, copied from build/linux/_deps/metal_cpp-src/Metal/MTL4*.hpp (file:line)
Contracts: layouts / constants / pass names it must use (header:line), owned by 02 / 03
Traps that apply: the project rules relevant to this ticket (CLAUDE.md sections, recorded Metal 4 findings), quoted
Not in this ticket: …
Stop and report (do not improvise) if: the spec is silent or contradicts the code; an API does not exist as written; a test can pass
  only by weakening it; a file outside the allowed list must change.
```

## 4. Rules for writers

Enforced by the hooks (section 2) where they can be, stated in the brief where they cannot:
- TDD order: test red first, then code; a test, key, threshold or reference is never weakened, skipped, disabled or deleted to get
  green; `#if 0`, `[[maybe_unused]]` on a test body, `DOCTEST_SKIP`, early returns in tests are failures of the ready script.
- No GPU process, no timing, no capture; no push, no merge, no bare stash, no kill by name.
- Only the allowed files and sections; match the surrounding style (CLAUDE.md "Conventions"); code, comments and commits in English with
  the ticket id and the co-author line.
- No new `TODO` / `later` / `FIXME` without a ticket id; no undocumented hardware number in code or comments.
- Metal: every resource through `GpuMemory`, every pipeline through `PipelineCache::request`, every pass and access through the render
  graph, explicit barriers with the stages the ticket names; signatures checked in the metal-cpp headers before use.
- When in doubt: stop and report (section 6), never guess.

## 5. Ready script (`tools/f16_ticket_ready.sh <id>`)

Green only if every item passes; it prints one line per item and exits non-zero on the first failure class:
1. `cmake --build build/release` and `cmake --build build/f16-asan` without warnings in the F16 file list;
2. `ctest --test-dir build/release` and `ctest --test-dir build/f16-asan` (no sanitizer report), Python tests included;
3. `metal_syntax_check` (Linux-stub type check, run through `tools/syntax_check_macos.sh`, which ticket 01a creates; tickets merged
   before it skip this item and say so) and the macOS MSL compile of every shader target the ticket touches;
4. clang-tidy on the diff: 0 findings in the enabled checks;
5. the diff (`git diff phase/f16...HEAD`) touches only the brief's allowed files and sections;
6. no weakened test: no removed or skipped test case, no changed number in a test assertion, a runner threshold or `tools/testdata/`,
   no new skip marker;
7. every new TODO-like marker carries a ticket id; every commit message starts with the ticket id and has the co-author line;
8. the red-then-green evidence of step 1 is in the commit history (the red commit's failing output is quoted in the report).

## 6. Writer report

Every writer ends with exactly one report, in English, in `.scratch/f16/briefs/<id>-report.md` and as its final message:
- status: `written` (ready script green) or `blocked` (with the reason);
- what was done, per step, with commits;
- deviations from the brief or the ticket, each with its reason;
- APIs or behaviours it is not sure of (file:line);
- what it could not check on the CPU and needs the GPU for (the ticket's gates, named);
- the ready-script output.

## 7. Waves and verification

Waves and order: `issues/00-index.md` (levels 1–17).

| part | writing | GPU verification and review |
|---|---|---|
| waves 1–5 (01a, 01b, 02, 03, 04, 07, 25, 30, 36, 44c) | writers in dependency order, at most two at a time | immediately, ticket by ticket: everything later builds on them |
| waves 6–15 | up to four writers in parallel per wave | at the end of the wave (below) |
| exceptions inside waves 6–15: 09b (mesh-shader raster order gate), 11 and 42 (timeboxes), 12 (partial render), 33b (intersection-function linking timebox) | as their wave | immediately when written: their outcome changes the design of later tickets; the later briefs are written after it |
| waves 16–17 (45, 46) | Opus | quiet machine, no writer running |

End of a wave:
1. Opus reads every report; a `blocked` ticket is resolved (brief corrected, or the question goes to the owner if it touches a frozen
   decision) before the wave is closed.
2. Merge of the ticket branches into `phase/f16` in the order of the index, one merge commit per ticket (`<id>: merge (written, not
   verified)`); conflicts resolved by Opus, never by rewriting a ticket's tests.
3. `code-review` of the wave's diff (correctness level), findings fixed before the GPU runs.
4. GPU battery under the lock, one process at a time: every gate and negative control of the wave's tickets, then the regression set
   of the plan (ctest, `metal_syntax_check`, `visual_check` with the graph debug flags, `archive_check`, `hitch_check`, F13/F14
   corpus, `f15_check`; the D2 band only in quiet windows).
5. A failure is located by ticket (each ticket is its own merge commit: bisect over them); the fix goes back to the same writer
   (continued with its context) with the failing output, unless the cause is an interaction between tickets, which Opus fixes. Each fix
   is committed as soon as it is verified, with its ticket id.
6. Status per ticket: `written` → `verified` (every gate of the ticket green with its control failing, on this device) or `partial`
   (reported, never ticked). The roadmap is ticked only for verified scope, per `docs/plans/HARDWARE_VALIDATION.md`.

## 8. What this protocol does not do

It does not catch GPU synchronisation, barrier, residency or imageblock-capacity errors at compile time: those are found only by the
tickets' gates and negative controls on the device. It does not authorise new tickets, changed thresholds or F16.5 / F17+ work, and it
starts nothing before the owner's go-ahead for part B.
