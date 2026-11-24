# F16 step B0: guardrails, diagnostics and scheduling (specification, v2)

Owner direction, 2026-11-19: refine every practical detail of part B (process and coding) BEFORE implementation, with the advanced
diagnostic tools, so that neither Opus nor the Sonnet writers have to work out by hand what happened or what to do next, with minimal
load on the machine. This file is the specification of step B0 of `writer-protocol.md` and **supersedes that file's §2 (B0 items),
§5 (ready script) and the writer count and merge rhythm of §1 / §7** where they differ. It is built only after the owner's
"Sì, implementa". The 64 tickets, their gates and thresholds do not change; the layout rules of §6.2 change only where code is placed.

v2 applies review B0-1 (`reviews/b0-round-1.md`: 3 blockers, 15 majors, 17 minors, all dispositioned in §11); v2.1 applies the
owner's B0 answers of 2026-11-19 (§10: no Claude Code hooks, so §3 is rules + prevention + detection).

Claim labels: **MEASURED** (run here on 2026-11-19, command in `research/b0-probes/`), **DOC** (Claude Code documentation read by
subagents on 2026-11-19), **HEADER** (metal-cpp line), **SPIKE** (decided in the B0 window, §8, with a negative control).

## 1. Evidence (CPU only; GPU probes not run because the owner's `ds4-agent` holds the GPU and 64 GB, and it is not ours to stop)

| item | result | label |
|---|---|---|
| Toolchain | Apple clang 21.0.0; Homebrew LLVM 23.1.6 (`clang-tidy`, `clang-tidy-diff.py`, `scan-build`, `clangd`, `llvm-symbolizer`, not on PATH); semgrep 1.186.0; Metal 32023.922; cmake 4.5.0; ninja 1.13.2; git 2.54.0; doctest 2.5.3 (junit, xml reporters); lldb, atos, sample, leaks, heap, vmmap, xctrace; Claude Code 2.1.327. Absent: ccache, sccache, cppcheck, IWYU | MEASURED |
| Sanitizer build | offline configure (`FETCHCONTENT_FULLY_DISCONNECTED=ON`, `FETCHCONTENT_SOURCE_DIR_*` = main checkout `build/release/_deps/*-src`), Debug, app off, ASan + UBSan (no recover) + libc++ hardening (debug): 34 s wall / 174 s CPU at `-j6`, 58 warnings | MEASURED |
| Sanitizer runs | run 1: abort in third-party `mikktspace.c:1667` (shift by 32, B0-T1); run 2: **ASan heap-use-after-free in `tests/test_terrain_fixture.cpp:152`** (D08); run 3 (both excluded): 972 cases, 2 353 678 assertions, 0 reports, 16 skipped | MEASURED |
| clang-tidy baseline (5 core files) | 467 warnings, 413 of them from four noisy checks (pointer-arithmetic 196, signed-bitwise 136, constant-array-index 78, enum-size 23) and 12 from intentional bit-exact `memcmp` | MEASURED |
| semgrep | whole tree in 3.7 s; only existing legitimate sites; partial parse in 6 files; C++ range-for statements are not matched by its parser, a PCRE rule matches exactly D08 | MEASURED |
| File overlap | 110 file × wave overlaps; `engine.cpp` in 29 tickets, `launch_options.cpp` 21, `f16_check.py` 20, `gpu_types.h` 19, `material_shading.h` 18 | MEASURED (from tickets) |
| Crash reports and log | `.ips` in `~/Library/Logs/DiagnosticReports` (JSON header line + JSON body: `exception`, `faultingThread`, `threads[].frames`, `usedImages`); `log show --style ndjson` works without root | MEASURED |
| Metal 4 diagnostics | `CommitOptions::addFeedbackHandler`, `CommitFeedback::error()` (used, `metal_context.cpp:356,379-390`); `Device::newLogState` (`MTLDevice.hpp:474`), `LogState::addLogHandler` (`MTLLogState.hpp:51-52`), `CommandBufferOptions::setLogState` (`MTL4CommandBuffer.hpp:59`); `PipelineOptions::setShaderValidation` (`MTL4PipelineState.hpp:69`; values `MTLPipeline.hpp:39-41`) | HEADER; behaviour SPIKE D1, D2 |
| Claude Code | hooks fire for subagent tool calls; input carries `agent_id`, `agent_type`; deny by exit 2 or `permissionDecision: "deny"`; an exit-2 hook block wins over allow rules; PostToolUse `additionalContext`; SubagentStop `decision: "block"` + `reason`; subagent frontmatter `hooks:` are scoped to that subagent; `permissions.deny` applies to every session and subagent; Bash rules match text only; desktop worktree sessions read settings and agents from the main checkout; built-in subagent worktrees are `.claude/worktrees/agent-<hex>` on branch `worktree-agent-<hex>` cut from `worktree.baseRef` (fresh = origin/HEAD, head = the main checkout's HEAD, which is `main`) | DOC + MEASURED (`git worktree list`); hooks not used (owner, §10.1) |
| Inherited permissions | the main checkout's `.claude/settings.local.json` allows `Bash(git push *)`, `Bash(git checkout *)`, `Bash(git pull *)`, `Bash(gh pr *)`, `Bash(gh run *)`, `Bash(cd *)` (40 allow rules, no deny); writers would inherit them, so the writer hooks must deny by exit 2 (which wins over allow); the owner's file is not edited | MEASURED |
| Disk | 247 GiB free (87 % used); 73 registered worktrees | MEASURED |

## 2. Diagnostic system: nobody reads a raw log

### 2.1 Run record

`tools/run_checked.py` (existing) is extended:
- `--record DIR` writes `record.json` (command, environment diff, times, exit, signal, `EXIT` marker, timeout, commit, diff hash,
  binary / metallib sha256, heavy-lock holder and interval, quiet tag) and `log.txt`;
- it switches from `subprocess.run(timeout=)` (`run_checked.py:61`, which kills before returning) to `Popen` + `wait(timeout)`, so the
  hang collector can `sample` the child before killing **that PID**;
- every record carries an environment fingerprint (`sw_vers -buildVersion`, `xcrun metal --version`, MetalFX framework version,
  GPU name), compared first with 01b's frozen manifest: a difference is class `environment-changed`, never a pixel diff.
Runners are wrapped whole (`run_checked.py --record DIR -- tools/f16_check.py …`); per-capture records exist only where 04's brief adds
them. The briefs of 01a and 04 carry the rule "every tool that starts a GPU process goes through `run_checked` or records the same
fields".

### 2.2 Collectors

| source | collector | output |
|---|---|---|
| compiler | `-fno-color-diagnostics -fdiagnostics-absolute-paths`, parsed `file:line:col:` | `diagnostics.json`; a writer fails only on locations inside lines its diff added (`git diff -U0`) |
| unit tests | doctest `-r=junit -o=…`, Python tests through a junit wrapper; `ctest -N` listing | `tests.json`: failed case, file:line, values; every test named in the brief must be listed AND executed (not skipped) |
| sanitizers | `ASAN_OPTIONS=log_path=…`, `UBSAN_OPTIONS=print_stacktrace=1:log_path=…`; the default atos symbolizer (MEASURED 2026-11-20: it prints basenames with lines; Homebrew `llvm-symbolizer` prints only module offsets because the debug info stays in the `.o` debug map), basenames resolved to repo paths through `git ls-files` (unique match only) | `sanitizer.json`: kind, first project frame, alloc / free sites |
| crash | `.ips` whose `procName` is in the GPU-process set or the test binaries and whose capture time lies inside the heavy-lock interval of the run (one GPU process at a time makes this unambiguous; pids are not used because runners spawn many); project frames through `atos -o <binary> -l <load address>` | `crash.json` |
| killed | signal without `.ips` (jetsam, SIGKILL) plus the unified-log memory-pressure events of the interval | class `killed` |
| hang | timeout: `sample <pid> 3`, then kill that PID | `hang.json` |
| Metal | one shared allowlist file (moved from `tools/visual_check.sh:50`), "GPU feedback failure" lines with NSError domain / code, validation messages with their pass labels | `metal.json` (pass → owning ticket through `src/renderer/f16_names.h`) |
| system | `log show --start … --end … --style ndjson` for GPU restart, watchdog and WindowServer events | class `gpu-reset` |
| report | `gpu_allocations`, `fallbackDraws`, `archiveMisses`, `overflow_frames`, `transparency.*`, `EXIT` | `report-check.json` |
| images | `image_diff`, heatmap, bounding box, first 16 differing pixels, per-ROI statistics | `image.json`, `diff.png` |
| gates | runner result JSON | `gate.json` |
| timing | quiet-gate record, A/A noise | `timing.json` |

### 2.3 Classes (`tools/f16_triage.py`, table `tools/f16_triage_table.json`; about 14 classes)

| class | owner | automatic next step |
|---|---|---|
| `build-error`, `lint`, `snapshot-free` test failures (`test-failure`) | writer of the file's ticket | none: the JSON is the answer |
| `sanitizer`, `crash` | writer if the first project frame is in its diff, else Opus; third-party first frame ⇒ ledger | CPU: rerun of the single case under ASan if portable (diagnostic only) |
| `nondeterministic` | Opus | any pass-after-fail is this class, never a pass (writer-protocol §9.4); three reruns with per-frame hashes |
| `hang`, `killed` | Opus | none (sample, log) |
| `gpu-fault`, `metal-validation`, `pixel-diff` | writer of the pass's ticket (from the pass label or the capture signal of the first differing pixel) | ladder §2.4 |
| `gpu-reset` | Opus | stop every GPU run; cleared only when the frozen base binary's first `f16_exact.sh` case passes once; a second reset in the same key ⇒ that key `partial` |
| `gate-miss` | writer with `gate.json`; a second miss after a fix ⇒ Opus | none |
| `non-discriminating` | Opus → owner when the fixture is frozen | fixture redesign, never the threshold |
| `report-field` | Opus (archive) or writer (allocations) | targeted archive update proposal |
| `timing-void`, `lock-busy` (exit 4), `no-quiet-window` (exit 75) | automatic | re-queue; at most three windows (01a's timebox), then `partial` |
| `environment-changed` | Opus | stop; rebaseline only with the owner's word |
| `base-red` | none (known) | recorded in `base-ready.json` at the brief's base; expected red, not attributed |
| `merge-conflict` | Opus | resolved at merge; a ticket's tests are never rewritten to resolve it |
| `writer-blocked`, `writer-failed-ready`, `writer-incomplete` (max turns) | Opus | continue the same writer with SendMessage, or correct the brief |
| `writer-violation` (§3.4) | Opus; owner at once for a push or an unlocked GPU run | the work is not merged until the effect is undone |
| `unclassified` | Opus | **stop**; the signature enters the table with a test before the run counts |

Self-test: `tools/testdata/triage/<class>/` holds a synthetic run directory per class with the expected verdict; negative control: an
unseen signature gives `unclassified`.

### 2.4 Ladder for GPU failures (Opus's session only, under the heavy lock, one rerun per step)

Every step reruns the failing key's own rig at its own resolution for at most 8 frames, never the Sponza D2 command, and never with a
command buffer that could approach the GPU-safety limit (CLAUDE.md).
1. Same command again: a different result ⇒ `nondeterministic`, stop.
2. API validation (`MTL_DEBUG_LAYER=1`) with errors aborting at the faulty call (`MTL_DEBUG_LAYER_ERROR_MODE=assert`, SPIKE D3); the
   `.ips` gives the encoding call after symbolication.
3. Shader validation on the implicated pipelines only (`PipelineOptions::setShaderValidation`, SPIKE D2), else global
   `MTL_SHADER_VALIDATION=1` with `--no-pipeline-archive`, the constant-array caveat recorded.
4. The pass's capture signal at the first differing pixel (03's ids); with the owner's §7 switch, the shader log of that pixel.
Each step appends to `triage.json`. No `.gputrace` step: it needs `--no-pipeline-archive` and the capture layer before `SDL_Init`,
changes the graph key and is unreadable by agents.

### 2.5 Attribution and bisect

A located failure is blamed (`git blame`) on the merges since the last verified milestone (first parent) to a ticket id. A location
older than those merges, or no location, is bisected: `git bisect run tools/f16_bisect_probe.sh <check-id>` in a dedicated worktree
`.claude/worktrees/f16-bisect` (never the phase worktree), built with the preset of the check's references (archive ON for archive,
image and timing checks: captures are comparable only in the same mode), the build slot released before the GPU slot is taken, at most
4 GPU runs per wave.

### 2.6 Routing

The owner of a verdict receives `triage.json` and the evidence paths, never a raw log: a writer through SendMessage (context intact),
Opus in the wave report.

## 3. Writer harness (owner, 2026-11-19: no Claude Code hooks or agent files; the rules live in the brief)

The owner chose "rules in the brief" over Claude Code hooks. Nothing in Claude Code's configuration changes (no agent files, no
settings, no copies under `~/.claude`). Safety therefore rests on three layers: mechanical prevention where it lives in the build,
the brief's rules, and **binding checks and automatic violation detection run by Opus**, which a writer cannot edit or skip.

### 3.1 Slots and spawning

- Two persistent slots, `.claude/worktrees/f16-slot-A` and `f16-slot-B`, created once by Opus with `git worktree add`, each keeping
  incremental builds (`build/f16-writer`, `build/f16-writer-asan`). For a ticket Opus runs `git -C <slot> switch -C f16/<id>
  <brief base sha>` and records `{slot, ticket, base, brief sha256, start time}` in `.scratch/f16/briefs/active.json` on `phase/f16`.
- Writers are spawned with the Agent tool (general-purpose, `model: sonnet`), without `isolation` (the slot is the isolation; built-in
  worktrees would start from `main` and build cold). The brief gives the slot's absolute path; every command and every Edit uses
  absolute paths inside the slot.
- No `git rerere`, no `worktree.baseRef`, no permission change: the owner's existing allow rules (§1) stay as they are, which is why
  the detection layer (§3.4) watches for pushes and GPU processes.

### 3.2 Rules stated in the brief (the writer's contract)

- Bash only in these forms: `tools/f16_build.sh <preset>`, `python3 -I tools/f16_ticket_ready.py <id> [--red]`, `ctest --test-dir
  build/f16-writer[-asan] [-R …] [-j ≤4]`, `python3 -I tools/test_*.py` / `tests/test_*.py` (or `uv run --offline` of them), `git
  add|commit|diff|log|show|status|blame|rev-parse|merge-base|branch --show-current` inside the slot, `rg`, `fd`, `ls`, `cat`, `head`,
  `tail`, `wc`, `jq`, `sed -n`, `diff`, `xcrun metal -fsyntax-only`. Never: any GPU process or runner, `MTL_*` variables, push, fetch,
  pull, `gh`, network clients, `kill`, `sudo`, interpreter inline code, writing outside the slot, editing the protected paths of §3.3.
- Edit / Write only in the brief's `allow:` files and `allow-section:` regions and the report file `<id>-report.md`.
- Builds only through `tools/f16_build.sh`, which takes the heavy-lock slot (§4.1).
- End: run the ready script; commit; write the report; if blocked, commit `<id>: WIP (blocked)` and say why.
- Long commands (the ready script, builds, ctest) run with the Bash tool's background option; the writer waits for the completion
  notification and never polls (no `sleep` loops, no `pgrep`, no Monitor loops). Output goes only to files inside the slot.
  (D6 finding, 2026-11-20.)

### 3.3 Mechanical prevention (in the build, independent of the writer's behaviour)

- `PHOSPHOR_NO_GPU_RUN` in the writer presets: `main()` of `phosphor`, `bench/soc/harness.cpp` and every standalone spike print
  `writer build: GPU runs forbidden` and return 97 before any device is created. A writer binary cannot touch the GPU even if run.
- `FETCHCONTENT_FULLY_DISCONNECTED=ON` with the local dependency cache: a writer configure cannot download.
- The writer presets never build the archive (`PHOSPHOR_BUILD_PIPELINE_ARCHIVE=OFF`) and never run `harvest_pipelines.sh`.
Protected paths (a diff touching them is refused at merge): `.scratch/f16/{decisions,issues}/**`, the briefs except the report file,
`build/reference*/**`, `tools/testdata/**/*threshold*`, `tools/f16_thresholds.json`, `shaders/pipelines.mtl4-json`,
`docs/ROADMAP.md`, `CLAUDE.md`, `tools/f16_ticket_ready.py`, `tools/f16_writer_audit.sh`, `tools/f16_triage*`, `tools/semgrep/**`,
`.clang-tidy`, `CMakePresets.json`, `.claude/**` paths of the repository.

### 3.4 Binding checks and violation detection (Opus, automatic)

- **GPU-process watch** `tools/gpu_process_watch.py`, started by Opus in the background for the whole writing period: polls `ps -axo
  pid,ppid,lstart,comm,args` every second for the GPU-process set (`phosphor`, `soc_bench`, `*_spike`, `agx_link_stress`, and the
  scripts and runners that start them, including `tools/f16_exact.sh` and `metalfx_lifetime_check.py`) and records every one whose
  ancestor is not Opus's heavy-lock holder. Negative control: a deliberate `sleep`-named fake process with a GPU name started outside
  the lock must be recorded.
- **Writer audit** `tools/f16_writer_audit.sh <slot> <id>`, after every writer turn and before every merge: the phase worktree and the
  main checkout unchanged (`git status --porcelain` empty, HEAD unchanged), the other slot unchanged; the slot on `f16/<id>` with the
  brief base as ancestor; remote-tracking refs and the remote reflogs unchanged since the snapshot taken at the writer's start (no push);
  no `.ips` of a GPU process in the interval; the GPU watch log empty for the interval; the heavy-lock log shows every writer build.
  Negative controls: each item on a scratch slot with the violation made by Opus (a commit in the phase worktree, a branch from `main`,
  a moved remote ref, a fake watch entry) must fail.
- **Binding ready check** at merge: Opus runs the ready script, the trap linter, `.clang-tidy` and the triage table **from
  `phase/f16`** (`git show phase/f16:<path>` into a temporary directory), never from the slot; the writer's own ready run is advisory.
- A violation is class `writer-violation`: the slot's work is not merged until the effect is undone; a push or a GPU run outside the
  lock is reported to the owner at once.

## 4. Coding guardrails

### 4.1 Builds and the heavy lock

- `CMakePresets.json` (committed: names, cache variables) plus an untracked `CMakeUserPresets.json` (absolute paths of the read-only
  dependency cache, `FETCHCONTENT_SOURCE_DIR_<DEP>` for doctest, glm, highs, imgui, meshoptimizer, metal_cpp, mikktspace, tinygltf;
  SDL3 as `find_package` resolves it; never `FETCHCONTENT_BASE_DIR`, whose `-build` directories would race).
- `f16-writer`: Release, app on, `PHOSPHOR_BUILD_PIPELINE_ARCHIVE=OFF`, `PHOSPHOR_NO_GPU_RUN`, `FETCHCONTENT_FULLY_DISCONNECTED=ON`,
  `jobs: 4`. `f16-writer-asan`: Debug, app off, `PHOSPHOR_SANITIZE=ON` (new option: sanitizers and libc++ hardening on project
  targets only; `mikktspace` is its own target, `Dependencies.cmake:66`), `jobs: 4`.
- One weighted semaphore `tools/heavy_lock.py` with two slots: a build takes one, a GPU correctness run takes both, a timing window
  takes both plus the quiet gate; acquired atomically, released before any other acquisition (no nested holds, so no deadlock); until
  01a lands it wraps `research/f15-d2-scripts/gpulock.py`. Writers build only through `tools/f16_build.sh`, which takes the slot; the
  brief forbids any other `cmake --build`, `ninja` or `ctest -j>4`, and the writer audit checks the lock log. Writer builds therefore pause
  while Opus runs the GPU.
- ccache optional (the slots keep incremental builds); its installation is a download, asked of the owner.
- Disk: after each merge, the bisect worktree's build is pruned; slot builds are kept; agent worktrees left by earlier phases are
  listed for the owner, never removed without the word.

### 4.2 Warnings

New F16 source files: `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wimplicit-fallthrough`, as warnings
(`-Wno-error`), with project headers included as they are; `diagnostics.json` fails a writer only on locations inside lines its diff
added. Existing files keep `CMakeLists.txt:45`. New `.metal` files: Metal `-Werror`.

### 4.3 clang-tidy (`tools/clang-tidy/f16.clang-tidy`, not a root `.clang-tidy`, so editors and clangd are unaffected; run through `clang-tidy-diff.py` on added lines)

Enabled: `bugprone-*` except `easily-swappable-parameters`, `signed-bitwise`, `suspicious-memory-comparison`; `clang-analyzer-*`;
`cppcoreguidelines-init-variables`; `performance-*` except `enum-size`; `misc-redundant-expression`, `misc-unused-using-decls`. Not
enabled: `cppcoreguidelines-pro-bounds-*` (bounds are checked at run time by the hardening of the ASan preset), naming checks.

### 4.4 Trap linter (canonical `tools/semgrep/phosphor-traps.yml`; scanned on the changed files, findings filtered to added lines; `--metrics=off --disable-version-check`, no network)

Rules with a positive and a negative sample each (`semgrep --test`): GPU resources created outside `GpuMemory`
(`$D->newBuffer`, `newSharedBuffer`, `newTexture`, `newTextureView`, `newHeap`, excluding `memory_->` and `heap_->` receivers and
`gpu_memory.cpp`); `writeTimestampIntoHeap`; `invalidateCounterRange`; `newCompiler` outside the pipeline cache;
`executeCommandsInBuffer`; `range-for-over-member-of-temporary` (the PCRE of `research/b0-probes/`, measured: exactly D08);
`while (true)` / `for (;;)` in shaders; program-scope constant arrays in shaders; vector members in `gpu_types.h`; a header included by
a `.metal` file that uses `clang fp contract` without the `PHOSPHOR_FP_STRICT` macro. Not attempted statically: data-dependent loop
bounds, empty encoders, 1D mesh grids, barrier stages (they are runtime / graph properties checked by the tickets' gates). Exceptions:
`// nosemgrep: <rule>` plus a separate `// F16-EXCEPTION(<ticket id>): <reason>` line, listed in the report.

### 4.5 Layout and maths

- `static_assert` on struct size in BOTH languages: C++ in `gpu_types.h`; MSL in the shader that includes the struct, because
  `PHOSPHOR_STATIC_ASSERT` expands to nothing under MSL (`gpu_types.h:16-18`); precedent `shaders/rt_common.h:21-22`.
- Shared C++ / MSL headers only where a ticket already demands a bit-exact C++ twin (30 / 31a step, 36 / 39 / 40 projection and
  gradients, 02 / 07 `imageblockFits`), with `PHOSPHOR_FP_STRICT` per function as `src/renderer/cull_math.h:51,62` defines it. The
  independent references (05 numpy, 25 Python) stay independent of the engine code.
- Property tests: 10^4 cases under ASan, 10^6 in Release.
- No graph snapshots or new graph-lint rules in B0: the real F16 graph is built in Metal code (`Engine::buildFrameGraph`), so a
  portable snapshot would test stand-ins, and `Usage::IndirectArgs` cannot tell mesh from ICB arguments. Instead Opus diffs
  `--dump-graph` of each F16 configuration (one `--frames 1` run) at merge time, as a GPU step.

### 4.6 Names

`src/renderer/f16_names.h`, created by Opus in B0, holds the F16 graph pass-name strings and **re-exports** by `#include` the constants
02 defines (`gpu_types.h`, generated `variants.def` tables, `transparency_bindings.h`) and 03's capture-signal ids; it never defines a
second copy. Runners and triage read it (a Python unit test parses it).

## 5. Brief additions and the ready script

### 5.1 Machine-readable brief blocks (added to the protocol's brief template)

```
allow: <paths>                         allow-section: <file> "<marker>"
allow-test-change: <file>:<lines> — <reason>     (only these hunks may modify existing test lines)
deferred-to-merge: <test ids> — <reason>          (e.g. the pipelines-script test after Opus's harvest)
base-red: <test ids>                              (copied from base-ready.json at the base sha)
red: cpu <test ids> | gpu (by Opus at merge)
layout-map: engine.cpp:<N> → src/app/engine_f16_<lane>.cpp, launch_options.cpp:<N> → launch_options_f16.cpp
gates:
  - id: <gate id>   cmd: <command>   expect-exit: <n>   expect-regex: <re>   artifacts: <paths>
    control: <command>   control-expect: fail <how>
```
The ticket wins on behaviour, gates and thresholds; the owner-approved layout rules (§6.2) win on file location, mapped by `layout-map`.

### 5.2 Ready script (`tools/f16_ticket_ready.py <id>`, canonical copy)

1. scope: clean tree, branch `f16/<id>`, base ancestor, diff only in `allow` / `allow-section` / `allow-test-change` hunks; existing
   test files append-only outside `allow-test-change`;
2. no weakened test: every test named in the brief listed by `ctest -N` and executed in junit (not skipped); no `CHECK` → `WARN`, skip
   marker or removed case; F16 thresholds only in the protected `tools/f16_thresholds.json` (written by 04 from decision 12, read by
   the runners);
3. trap linter and clang-tidy-diff on added lines;
4. `tools/f16_build.sh f16-writer` and `f16-writer-asan` (incremental);
5. ctest of both builds with junit (Release catches fp-contraction and `-O2` behaviour; ASan catches memory and UB), compared with
   `base-ready.json` (`base-red` allowed, `deferred-to-merge` reported);
6. `metal_syntax_check` emulation and the Metal compile of touched shader targets, compared with `base-ready.json` (the known 48 / 49
   entry, `docs/F15_HANDOFF.md:287`);
7. commit hygiene: ticket id, co-author line; red evidence: `--red` run at the red commit wrote `red-<id>.json` (ticket, sha, failing ids; one record per ticket since W4-R8), the sha is
   an ancestor and those cases are green now; GPU-only red is stated in the brief.
It writes `build/f16-ready/ready.json` (green, HEAD, timings) or `triage.json` of the first failure. Negative controls: one scratch
branch per item (scope violation, weakened check, missing registration, lint finding, build error, ASan error, wrong base, missing
red) must make the script fail; they run in B0 and after any change of the script.

## 6. Scheduling

### 6.1 Measured problem

With one writer per file at a time, the tickets as written need about 44 sequential writer steps instead of 17 levels (simulation over
the index edges and the tickets' contract files, unit duration: 2 writers 44, 3 writers 42, 4 writers 42; without file locks
34 / 25 / 21 but with conflicting merges). `research/b0-probes/overlap_and_schedule.py`.

### 6.2 Layout rules (owner decision; applied through the briefs of 02, 03, 04 and the brief `layout-map`)

- Per-ticket registries: runner keys in `tools/f16_keys/<id>.py` (04), test registration in `tests/f16/<id>.cmake` included by
  glob, harvest-filter entries in `tools/f16_harvest/<id>.json`.
- Lane files: `src/app/engine_f16_{oit,glass,particles,decals}.cpp` behind one hook in `Engine::buildFrameGraph`;
  `src/core/launch_options_f16.cpp` with one section per lane.
- Effect: about 36 steps with 2 writers, 35 with 3–4; the rest is real coupling in shared shading and layout code.

### 6.3 Flow

- **Two writers.** Continuous flow: a ticket starts when its blockers are merged as written and its files are free of the other
  writer's locked files (shared shading / layout files from the contracts, refined from the real diffs); Opus merges each ticket when
  its ready script is green; conflicts are resolved by Opus at merge.
- GPU verification: immediately for waves 1–5 (their **correctness** gates unblock; timing gates may stay pending without blocking)
  and for 09b, 11, 12, 33b, 42; for the rest in batches at the wave boundaries of the index (milestones), with the full regression set
  at waves 5, 9, 13, 15 and in 46, and in between the wave's gates plus the checks named in each merged ticket's "Identity:" line.
- If SPIKE D5(a) (mesh raster order) fails, 09b's fallback needs 13b's every-frame indexed ICB before 09b, which the graph forbids
  (13b is blocked by 09b; `issues/09b…:150-157`): the owner chooses between splitting a "13b-0: every-frame indexed ICB" ahead of 09b
  and the A5 route (weighted blended OIT for the pass), asked in §10.

## 7. Engine diagnostic switches (owner option)

`--debug-shader-log PASS[:x,y]` (logging variant of the pass's pipelines with `-fmetal-enable-logging`, `LogState` on the frame's
command buffers; SPIKE D1) and `--debug-shader-validation PASS` (SPIKE D2). Constraint: 02 freezes the function-constant budget
(index 30 stays free, `issues/02…:71-74`); the logging variant therefore uses a separate diagnostic library, never harvested into the
archive and never present in a run without the switch (identity-neutral, proved by 01b's baselines). Recommendation: yes, after D1 and
D2 pass; otherwise the ladder runs without step 4's shader log.

## 8. Spikes for the B0 window (GPU quiet: the owner stops `ds4-agent`)

| id | question | negative control |
|---|---|---|
| D1 | MSL `os_log` with `LogState` on MTL4 command buffers on macOS 27.3 | a pipeline without logging prints nothing |
| D2 | per-pipeline shader validation with the archive loaded; constant-array behaviour | a deliberate out-of-bounds write must be reported |
| D3 | `MTL_DEBUG_LAYER_ERROR_MODE=assert` aborts at the faulty call with a usable `.ips` | a deliberate API misuse |
| D5 | the two design-risk spikes (mesh raster order; intersection-function linking in a mesh pipeline with an imageblock) | as in protocol B0 item 9 |
| D6 | dry run of the harness: one Sonnet writer on a trivial scratch ticket in slot A follows the brief; the writer audit, the GPU watch and the binding ready check pass on it | each audit item fails on a violation staged by Opus (§3.4) |
D4 (TSan) is dropped: noise, no consumer.

## 9. Defects found by the probes (ledger; failing fixture first, owner rule J2)

- **D08**: `tests/test_terrain_fixture.cpp:152` (F15.4) range-for over a member of a temporary `Built`; heap-use-after-free under ASan;
  the check reads freed memory. Fixture: the ASan run of the case (fails today). Fix: a named local before the loop. Lands in B0 (the
  ASan preset cannot be green without it).
- **B0-T1**: third-party `mikktspace.c:1667` shift by 32 in `QuickSortEdges`; excluded by the project-only sanitizer option; recorded.

## 10. Owner decisions for B0 (asked 2026-11-19, AskUserQuestion)

1. Writer guardrails as Claude Code configuration (agent files with frontmatter hooks): **no — rules in the brief only** (owner).
   Applied: §3 (prevention in the build, brief rules, binding checks and violation detection by Opus).
2. B0 engine commits `PHOSPHOR_NO_GPU_RUN`, `PHOSPHOR_SANITIZE`, presets, **and** the diagnostic switches of §7 after D1 / D2:
   **yes, all** (owner, as recommended).
3. Layout rules of §6.2 and `tools/f16_thresholds.json`: **yes** (owner, as recommended).
4. If D5(a) fails: **split "13b-0: every-frame indexed ICB" ahead of 09b** (owner, as recommended).
5. Scope of B0 (2026-11-20, owner: "preferisco fare il lavorone prima"): **the full B0 of this specification**, not the reduced
   variant proposed in chat (core guardrails + basic triage, with D1–D3, the diagnostic switches and the rare triage classes deferred).
   Every item of §2–§8 is built and proved by its negative control before wave 1.
Not asked, still open: ccache (optional with persistent slots; a download, asked when B0 starts); the B0 window with a quiet GPU (the
owner stops `ds4-agent`; never stopped by Opus).

## 11. Review B0-1 dispositions

All 35 findings of `reviews/b0-round-1.md` are applied: 1 → §3.2–3.3; 2 → §3.1, §3.4; 3 → §3.4; 4 → §3.1–3.2; 5 → §3.6; 6 → §4.1;
7 → §3.1; 8 → §4.5 (snapshots and lint rules cut); 9 → §4.6, §5.1; 10 → §4.5; 11 → §4.2, §5.1, §5.2; 12 → §5.2; 13 → §2.3; 14 → §2.1–2.2;
15 → §6.3; 16 → §5.1; 17 → §2.5; 18 → §2.4; 19 → §4.1; 20 → header note, §5.2; 21 → §4.3; 22 → §4.5; 23 → protocol brief template;
24 → §4.4; 25 → §3.5; 26 → §3.1; 27 → §3.1; 28 → §2.3, protocol §6; 29 → §4.5; 30 → §2.4; 31 → §7; 32 → §6.3 (no selection map);
33 → §4.1; 34 → §5.2, §3.6; 35 → §4.1. Cut as over-engineered: graph snapshots and lint rules, TSan, scan-build per wave, the
selection map, the conflict radar, rerere, the `.gputrace` step, the wrapper fallback for hooks, "grouped GPU runs". After the owner's
answer 1 (§10) the hook-based items of findings 1–5 and 26 are realised without hooks: prevention in the build (§3.3), rules in the
brief (§3.2), binding checks from `phase/f16` and automatic violation detection (§3.4).

## 12. Implementation notes (B0 in progress, 2026-11-20)

- Presets: `CMakePresets.json` holds hidden bases (`f16-base`, `f16-writer-base`, `f16-writer-asan-base`, `f16-reference-base`);
  `tools/f16_user_presets.py` writes the untracked `CMakeUserPresets.json` (presets `f16-writer`, `f16-writer-asan`,
  `f16-reference`, build jobs 4) and a read-only dependency cache in `~/Library/Caches/phosphor-f16/deps` (125 MB, copied from the
  main checkout's `build/release/_deps`). MEASURED: `f16-writer-asan` configures offline and builds `phosphor_tests` in 50 s wall at
  `-j4`; `f16-writer` builds `phosphor`, `soc_bench`, `f16_spike` in 63 s; each exits 97 with `writer build: GPU runs forbidden`
  (`nm`: guard symbol present; absent from a build without the option).
- `PHOSPHOR_SANITIZE` instruments `variant_gen`, `phosphor_variants`, `phosphor_core`, the tool executables and `phosphor_tests`;
  `imgui`, `metal_cpp`, `tinygltf`, `mikktspace` stay uninstrumented. MEASURED after the D08 fix: the full suite passes under it
  (exit 0, 0 sanitizer reports, 188 s) — the ready script's ASan ctest budget.
- Brief block: a fenced ```` ```json f16-brief ```` block with the keys of §5.1 in JSON (`tools/f16_brief.py`, self-test with 14
  malformed briefs rejected); gates run through `tools/f16_gates.py` (heavy lock + run record + triage; a control that passes or
  fails for the wrong reason makes the gate `non-discriminating`).
- Names: `src/renderer/f16_names.h` holds the nine F16 pass names with a compile-time uniqueness check.

## 13. Spike outcomes (2026-11-20, `docs/opt-log.md` "F16 B0 spikes D1–D3, D5a–D5b")

- D1 shader logging works with no environment: `--debug-shader-log PASS[:x,y]` is built in B0 (owner §10.2).
- D2: per-pipeline shader validation does nothing without the global layer, and the global layer ignores per-pipeline `Disabled`;
  reports come only on stderr with `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` (one line: function, offset, buffer length).
  `--debug-shader-validation PASS` is dropped; ladder step 3 = global `MTL_SHADER_VALIDATION=1` +
  `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` + `--no-pipeline-archive`; the Metal collector parses "Invalid Metal usage:" lines.
- D3: `MTL_DEBUG_LAYER_ERROR_MODE=assert` aborts at the faulty call; the `.ips` names the debug-encoder method and the calling project
  function (symbol; file:line needs a dSYM or atos on the debug map, not implemented).
- D5a / D5b: mesh raster order with the explicit imageblock is exact and bit-identical to the vertex path; a mesh pipeline with the
  imageblock links an alpha-test intersection function with exact visibility. 09b and 33b take the mesh route; owner decision 5
  (13b-0 split) is not triggered.
- D6: green after four harness fixes (`reviews/b0-d6-dryrun.md`).

## 14. B0 status (2026-11-20)

Built and verified on phosphor/f16 (merges 26842f1f lint, 34f77f9c diagnostics, c85f45b4 lock/watch/audit, c1af35c7 and 841e156f
spikes, 48699f1d `--debug-shader-log`), each piece with its negative controls: presets and the offline dependency cache;
`PHOSPHOR_SANITIZE` (project targets) and `PHOSPHOR_NO_GPU_RUN` (exit 97, `nm`-checked); D08 fixed red→green under ASan; run records,
collectors and triage (verified on real ASan, junit, `.ips`, shader-validation lines); trap linter and clang-tidy on added lines;
heavy lock, build wrapper, GPU-process watch (0.25 s), writer audit (main-checkout edits are warnings); brief parser, gate runner
(cwd = ticket worktree, controls state why they fail), binding ready script (canonical copy, junit outcome, HEAD fixed during the run,
ignored files refused); `f16_names.h`; spikes D1–D3, D5a–D5b on the M5; D6 dry run green; `--debug-shader-log` through the full
process (brief B0: writer, audit, canonical ready, gate on the M5, identity 0 px on 8 benches under validation, at the merge and again
at the phase tip after the review fixes). Code review of the B0 range: 8 findings, 6 fixed, 1 no change needed, 1 declared.
Residues: `.scratch/f16/residues.md`. Not part of B0: the 64 tickets (wave 1 starts with 01a).

