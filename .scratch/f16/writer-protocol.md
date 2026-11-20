# F16 writer protocol (part B)

Adopted by the owner on 2026-11-19. It applies only after the owner's "Sì, implementa" for part B; until then nothing here is built,
installed or run. **`b0-spec.md` (v2, after review B0-1) is the binding specification of step B0 and supersedes §2, §5, the writer
count and slots of §1, the merge rhythm of §7 and items 1–3 of §8 below wherever they differ.** It changes how the 64 tickets are
executed, not which tickets exist: the ticket set in `issues/` stays final (owner,
2026-11-19), and no ticket's gates, thresholds or references change.

## 1. Roles

- **Writers: Sonnet subagents only.** One subagent per ticket, in one of two persistent slot worktrees on branch `f16/<ticket-id>` cut from
  the brief's base sha (b0-spec §3.1). A writer writes code, tests, runners and shaders, and runs CPU-side checks only (section 5). It never runs
  a GPU process, never measures, never merges.
- **Orchestrator: Opus.** Writes the brief of every ticket (section 3), merges, reviews, runs every GPU process under the lock, judges
  every gate, routes fixes, keeps the status lines. The local model (DwarfStar / DeepSeek V4.1 Flash) is not used (owner, 2026-11-19).
- Two writers at a time (b0-spec §6.3: file coupling makes a third useless); heavy work through the weighted heavy lock
  (b0-spec §4.1: a build takes one of two slots, a GPU run both).

## 2. Step B0: guardrails before wave 1

Opus sets up the guardrails before any ticket is written. Each guardrail has a negative control that must trip (a deliberate violation
attempted in a scratch worktree), recorded in `docs/opt-log.md` with the B0 entry. B0 is a process step, not a ticket; its files land in
one commit `F16: writer guardrails (B0)`.

1. **Writer guardrails without Claude Code hooks** (owner, 2026-11-19: rules in the brief only): prevention in the build
   (`PHOSPHOR_NO_GPU_RUN` in writer builds, offline dependency cache, no archive), the brief's Bash and file rules, and Opus's binding
   checks run from `phase/f16` plus automatic violation detection (GPU-process watch, writer audit: no push, no change outside the
   slot, correct base) (b0-spec §3).
2. **Sanitizer build** `f16-writer-asan`: ASan + UBSan + libc++ hardening on project targets only (b0-spec §4.1; measured on the
   current tree: one real use-after-free found, D08, and one third-party UB, B0-T1).
3. **Warnings and static analysis**: warnings on new files, failing only on added lines; clang-tidy through `clang-tidy-diff.py` with
   the calibrated check set (b0-spec §4.2–4.3).
4. **Ready script** (b0-spec §5.2).
5. **Compile-time contracts**: size `static_assert`s in both languages and one names header that re-exports 02's and 03's constants
   (b0-spec §4.5–4.6).
6. **Trap linter**: semgrep rules on changed files, findings filtered to added lines, each rule with positive and negative samples
   (b0-spec §4.4).
7. **Graph snapshots**: cut by review B0-1 (the real F16 graph is built in Metal code; a portable snapshot would test stand-ins).
   Replaced by Opus's `--dump-graph` diff of each F16 configuration at merge time (b0-spec §4.5).
8. **Shared maths**: only where a ticket already demands a bit-exact C++ twin (30 / 31a, 36 / 39 / 40, 02 / 07), with
   `PHOSPHOR_FP_STRICT` per function as `src/renderer/cull_math.h:51,62`; the independent references (05, 25) stay independent
   (b0-spec §4.5).
9. **Early spikes for the two open design risks**, in the B0 window, as measurements in `bench/f16_spike` (spike method of A3: a timebox,
   a negative control, an `opt-log` entry), not as tickets: (a) primitive raster order of mesh-shader draws into the explicit imageblock
   (the question 09b's gate answers); (b) linking intersection functions in a mesh pipeline that declares an imageblock (33b's
   timebox). Their outcome decides, before any brief is written, whether 09b / 33b take the mesh or the indexed route; the gates of
   09b and 33b still run as written.
10. **Lean writer builds**: presets, dependency cache, heavy lock and persistent slots as b0-spec §4.1 and §3.1.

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
Allowed files (machine-readable, read by the binding ready check and the writer audit):
  allow: src/…/foo.cpp, src/…/foo.h, shaders/…, tests/test_….cpp, tools/…
  allow-section: src/core/launch_options.cpp "F16 transparency options" (between the markers of 03)
Forbidden: everything else; thresholds, references, decisions, other tickets' sections.
APIs: exact metal-cpp signatures, copied from the dependency cache's metal_cpp-src/Metal/MTL4*.hpp (file:line)
Machine-readable blocks: allow, allow-section, allow-test-change, deferred-to-merge, base-red, red, layout-map, gates (b0-spec §5.1)
Contracts: layouts / constants / pass names it must use (header:line), owned by 02 / 03
Traps that apply: the project rules relevant to this ticket (CLAUDE.md sections, recorded Metal 4 findings), quoted
Not in this ticket: …
Stop and report (do not improvise) if: the spec is silent or contradicts the code; an API does not exist as written; a test can pass
  only by weakening it; a file outside the allowed list must change.
```

## 4. Rules for writers

Stated in the brief; enforced by the build guard where possible and checked by Opus's binding ready check and writer audit
(b0-spec §3):
- TDD order: test red first, then code; a test, key, threshold or reference is never weakened, skipped, disabled or deleted to get
  green; `#if 0`, `[[maybe_unused]]` on a test body, `DOCTEST_SKIP`, early returns in tests are failures of the ready script.
- No GPU process, no timing, no capture; no push, no merge, no bare stash, no kill by name.
- Only the allowed files and sections; match the surrounding style (CLAUDE.md "Conventions"); code, comments and commits in English with
  the ticket id and the co-author line.
- No new `TODO` / `later` / `FIXME` without a ticket id; no undocumented hardware number in code or comments.
- Metal: every resource through `GpuMemory`, every pipeline through `PipelineCache::request`, every pass and access through the render
  graph, explicit barriers with the stages the ticket names; signatures checked in the metal-cpp headers before use.
- When in doubt: stop and report (section 6), never guess.

## 5. Ready script

As b0-spec §5.2 (canonical copy, seven items, negative control per item).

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
| waves 1–5 (01a, 01b, 02, 03, 04, 07, 25, 30, 36, 44c) | writers in dependency order, two at a time | immediately, ticket by ticket; their correctness gates unblock the next tickets, timing gates may stay pending |
| waves 6–15 | two writers, continuous flow: a ticket starts when its blockers are merged as written (b0-spec §6.3) | in batches at the wave boundaries (below) |
| exceptions inside waves 6–15: 09b (mesh-shader raster order gate), 11 and 42 (timeboxes), 12 (partial render), 33b (intersection-function linking timebox) | as their wave | immediately when written: their outcome changes the design of later tickets; the later briefs are written after it |
| waves 16–17 (45, 46) | Opus | quiet machine, no writer running |

Merge and wave boundary (each ticket is merged as soon as its ready script is green; the GPU batch runs at the wave boundary):
1. Opus reads every report; a `blocked` ticket is resolved (brief corrected, or the question goes to the owner if it touches a frozen
   decision) before the wave is closed.
2. Merge of the ticket branches into `phase/f16` in the order of the index, one merge commit per ticket (`<id>: merge (written, not
   verified)`); conflicts resolved by Opus, never by rewriting a ticket's tests.
3. `code-review` of the wave's diff (correctness level), findings fixed before the GPU runs.
4. GPU battery under the lock, one process at a time: every gate and negative control of the wave's tickets, then the regression
   checks named in each merged ticket's "Identity:" line. The full regression set of the plan (ctest, `metal_syntax_check`, `visual_check` with
   the graph debug flags, `archive_check`, `hitch_check`, F13/F14 corpus, `f15_check`) runs at the milestones only: after waves 5, 9,
   13 and 15, and in 46. The D2 band only in quiet windows.
5. A failure is located by ticket (each ticket is its own merge commit: bisect over them); the fix goes back to the same writer
   (continued with its context) with the failing output, unless the cause is an interaction between tickets, which Opus fixes. Each fix
   is committed as soon as it is verified, with its ticket id.
6. Status per ticket: `written` → `verified` (every gate of the ticket green with its control failing, on this device) or `partial`
   (reported, never ticked). The roadmap is ticked only for verified scope, per `docs/plans/HARDWARE_VALIDATION.md`.

## 8. Machine load

1. Writer builds, slots and the heavy lock: b0-spec §3.1 and §4.1; the archive, `harvest_pipelines.sh` and every GPU process
   belong to Opus.
2. Test selection: the wave's gates plus each merged ticket's "Identity:" checks; full regression at the milestones (§7, step 4).
   (The source-to-check map was cut by review B0-1.)
3. Grouped GPU runs: cut by review B0-1 (not checkable).
5. **Opus never edits the phase worktree while writers run** (the audit checks it unchanged): harness fixes made during a
   writer run go to a separate worktree and are merged after the writers (wave-1 finding).
4. **Unattended correctness runs**: the correctness part of a battery (no timing) may run at night or while the owner is away: AC
   power, `caffeinate -d`, the GPU lock, battery pacing; results are read the next session. Timing (budgets, D2 band) runs only in
   quiet-gated windows with no writer, build or agent running.

## 9. Process

1. **Brief review**: before a brief goes to a writer, a fresh subagent (read-only, no context of the planning rounds) checks it against
   the code at the brief's base: every file:line exists and says what the brief claims, every API exists with the quoted signature,
   every allowed file is the right one, no step needs a file outside the list. Its findings are fixed in the brief, not passed on.
2. **Wave pre-mortem**: before writing the briefs of a wave, Opus writes three ways the wave could fail (`.scratch/f16/briefs/wave-N-
   premortem.md`) and adds a check for each to a brief's `gates:` block or the trap linter.
3. **Running residue ledger** `.scratch/f16/residues.md`: every writer report's deviations, partial items, `later` / TODO notes and
   unverified points go into it at merge time with ticket id and status; Opus closes or carries each entry at every end of wave. Ticket
   46's residue audit (rule 1 of `CLAUDE.md`) starts from this ledger and re-reads every task line as before.
4. **Intermittent failures**: a check that fails and then passes is never re-run until green; it is reproduced and explained first
   (rule 1), and the explanation goes into the ledger.

## 10. What this protocol does not do

It does not catch GPU synchronisation, barrier, residency or imageblock-capacity errors at compile time: those are found only by the
tickets' gates and negative controls on the device. It does not authorise new tickets, changed thresholds or F16.5 / F17+ work, and it
starts nothing before the owner's go-ahead for part B.
