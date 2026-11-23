# F16 running residue ledger (writer-protocol §9.3)

Every deviation, partial item, `later` note and unverified point found while executing part B goes here with its source and status.
Ticket 46's residue audit starts from this file. Status: open | closed (with evidence) | declared (accepted limit, stated in the docs).

## Step B0 (2026-11-20)

| id | source | residue | status |
|---|---|---|---|
| B0-R1 | owner decision §10.1 | No Claude Code hooks: a writer's forbidden command (push, GPU run, network) is detected after the fact (writer audit, GPU watch), not prevented; the owner's settings already allow `git push *`, and a push cannot be undone | declared |
| B0-R2 | D6 dry run | The writer audit sees only git worktrees: a write outside every worktree (e.g. the session scratchpad) is invisible to it | declared |
| B0-R3 | review B0 | The GPU watch polls every 0.25 s: a GPU process shorter than that can still be missed (the writer builds cannot start one: `PHOSPHOR_NO_GPU_RUN`) | declared |
| B0-R4 | spike D3 | Crash frames of the main binary carry symbols but no file:line in Release (no dSYM; atos on the debug map not implemented) | open (implement if a crash needs it) |
| B0-R5 | review B0 | `run_checked` marks any `error:` line as a failure; callers whose control prints an expected compiler error must pass `allowed_error_lines` | declared |
| B0-R6 | review B0 | `--debug-shader-log` has no rate limit: log calls must be guarded (thread 0, one pixel) or the 1 MiB buffer drops messages | declared |
| B0-R7 | lint writer | semgrep parses 6 files only partially (Objective-C blocks, macros); range-for misuse is a regex rule | declared |
| B0-R8 | spike D2 | Per-pipeline shader validation does not work; `--debug-shader-validation` dropped; ladder step 3 uses the global layer + `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` | closed (decision recorded, opt-log 2026-11-20) |
| B0-R9 | b0-spec §8 | D4 (TSan) dropped (noise, no consumer) | declared |
| B0-R10 | b0-spec §10 | ccache not installed (a download, not asked; the persistent slots keep builds incremental) | open (ask when builds become the bottleneck) |
| B0-R11 | D6 | Branch `f16/99` (dry run) is kept unmerged as evidence; the B0 writer worktrees of the merged branches can be removed | open (housekeeping, with the owner's word) |
| B0-R12 | B0 writer | Hot reload under `--debug-shader-log` is refused, not supported | declared |
| B0-T1 | sanitizer probe | Third-party UB in `mikktspace.c:1667`, excluded from the sanitizer | declared |
| D08 | sanitizer probe | Use-after-free in `tests/test_terrain_fixture.cpp:152` | closed (4b69352b, red/green under ASan) |

## Wave 1 (2026-11-20)

| id | source | residue | status |
|---|---|---|---|
| W1-R1 | 01a audit | Opus edited harness files in the phase worktree during the writers' interval (commit of the GPU-set fix), so both wave-1 audits show `phase-worktree` changed for a reason that is not the writers'; every other audit item is judged normally. Rule from now on: harness fixes during writer runs go to a separate worktree and are merged after the writers | closed (explained; rule recorded in writer-protocol §8) |
| W1-R2 | 01a timing gates | Pending. Attempt 1 (2026-11-20, after the merges): 01a-QUIET non-discriminating because the `sleep 25` twin was disturbed (Google Chrome Helper renderer at 102 % / 53 %); the spinner control's record also showed the Claude desktop renderer (74 %) and `git` processes near 100 % (likely the app polling the 73 registered worktrees); the Mac was on battery (64 %, discharging), so no timing run was started (battery rule). Still to do in quiet windows on AC power: 01a-QUIET, calibration of N, A/A (`--two-sided`), known-cost, absolute, floor archive + `--fat`, `syntax_check_macos.sh --strict` (48 / 49 on f16-base), perf-log entry. The ticket's timebox allows three attempts; parameters are never relaxed | open |

## Wave 3 (2026-11-20)

| id | source | residue | status |
|---|---|---|---|
| W3-R1 | wave-3 launch | The wave-3 writers (02, 44c) start while the unattended 01b correctness chain (writer-protocol §8.4) still runs `f15_check` and the F13/F14 corpus on `build/f16-base/phosphor`. Those tools take the GPU lock themselves, not a weight-2 heavy lock, so the GPU watch records their processes as offenders. Rule fixed before launch: an offender is Opus's chain process iff its `chain` contains the chain's zsh PID 6176 (caffeinate 6179, launcher 6175) and its `args` start with the frozen binary or a chain tool; every other offender is a writer violation. No timing runs during the interval | open (judged at the wave-3 audits) |
| W3-R2 | 01b chain | `f15_check` skipped its 8 `cc0` keys: the owner-approved CC0 terrain sets are unpacked only in `.claude/worktrees/f15-plan-c38b51/build/terrain-materials` (no download needed); rerun those keys with `TERRAIN_MATERIALS_DIR` pointing there and `--only` after the chain | open |
| W3-R3 | audit 02 | `remote-refs` failed: remote-tracking refs and reflogs are identical before and after; only `.git/packed-refs` changed, at 15:27:30, when Opus ran `git worktree add -b f16/harness-inc-deps` (the harness worktree). Not the writer's, no push or fetch | closed (explained) |
| W3-R4 | writer 02 | Blocked at ready item 3: `tools/f16_tidy_diff.sh` feeds the MSL headers under `shaders/` (`material_shading.h`, `rt_common.h`) to clang-tidy (`'metal_stdlib' file not found`). Harness fix: exclude `shaders/` from the tidy diff, with a control. The writer verified items 4-6 by hand (builds, ctest, syntax 50 / 1 known). Writer rule breaches with no effect on the tree: an empty inline `python3 - <<EOF`, a scratch file via `cat >` (ignored, in the slot), two test files extended with `cat >>`. Unverified: the MSL branch of `oit_layout.h` is compiled by no shader (needs a one-off `xcrun metal -fsyntax-only`) | open |
| W3-R5 | writer 44c | `shaders/*.inc` are not dependencies of the metallib (`cmake/App.cmake` globs `*.h` only): the ready run of 44c was GREEN with a stale metallib; the writer rebuilt with `--clean-first`. Defect of main. Backstop committed on `f16/harness-inc-deps` (ready item 6 refuses a stale metallib). Still to do: the glob fix, and a discriminating control: the `ninja -n phosphor_shaders` probe printed 0 compiles after touching a `.inc` AND after touching a globbed `.h`, so that probe does not discriminate (wrong target or method); 44c reference builds need a clean shader rebuild until the fix is merged. Script exit 2 for "another phosphor running" (F15 scripts use 3) accepted by the contract | open |
| W3-R6 | owner pause 2026-11-20 15:3x | The owner asked to pause (on battery, 53 %). The 01b chain was stopped by Opus during `f15_check` (reference computation, after hitch exit 0 and archive exit 2); no process left. Still to run for 01b: archive_check (after the `pipelines.mtl4-json` copy), f15_check, the cc0 keys (W3-R2), the F13/F14 corpus, MANIFEST + sha check. Wave 3: both writers done (02 blocked by W3-R4, 44c written); audits pass under W3-R1 / W3-R3; nothing merged; no GPU gate run | open |
| W3-R7 | gate 44c-VISUAL-IDENTITY | Gate definition error (Opus's): the 01b reference sets (`build/reference-f16-base*`) were captured with `BENCH8_ARGS="--instances 100000"` (the base bench-8 log says 100000 instances), but the wave-3 visual gates ran bench 8 at the default 1 000 000 instances: bench 8 differed by 5 593 107 px (a different scene), benches 1-7 were 0 px. The visual gates and controls of briefs 02 and 44c now pass `BENCH8_ARGS=--instances 100000` | closed (briefs corrected; gate rerun) |
| W3-R4 | addendum | The MSL branch of `oit_layout.h` (with `transparency_bindings.h`) compiles with `xcrun metal -std=metal4.0 -fsyntax-only` (exit 0); a control asserting `sizeof(OitBlendingArray) == 47` fails, so the branch is compiled and the MSL struct is 48 bytes | closed for that item |
| W3-R8 | canonical ready | `--canonical` re-executed only the phase copies of `f16_ticket_ready.py` / `f16_brief.py`; the trap lint and tidy diff ran from the slot (cut at the brief base), so 02 stayed red at tidy after the phase fix. Fixed in 0a0ba20f (phase copies of the checking tools and their configuration); builds and the syntax check keep the slot's scripts | closed (self-test 15 controls) |

