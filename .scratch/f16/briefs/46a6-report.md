# Report 46a6 (battery manifest part 4: briefs 27b1, 27c, 28, 28a1, 29, 29a1, 29b, pending item P10, marker at-27b1)

Status: written, the ready script is GREEN (`f16_ticket_ready 46a6: GREEN at 46e18dc55c`). Slot `/Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-C`, branch `f16/46a6`, base 2f403c23 (19c merged at the base).

## Step 0 (no commit)
All checks matched the brief: `log -1` = 2f403c23; the six reader functions found (`variant_only` :789, `rt_capture` :812, `procedure_text` :1583, `merged_briefs` :1604, `fired_pending` :1631, `check_manifest` :2008); none of the seven files existed; the seven-brief `check-manifest` exited 1 with seven `no manifest file` problems and the seven hash lines equal to "Code at the base"; `pending.json` ids ended `P9, P11` (19c merged, `19c.json`, `19c.md` and `19c-report.md` present; no P10) and P11's `what` equals the block's P11 line; the three marker commits matched; markers ended with `at-22`, no `at-27b1`; `git rev-parse aec1051f...` printed the same id; the sibling ids (27b.e1/e3/f1/g/h3/h6/i, 27.g6, 14a.e9, 24.d1-d3) are present; `ras-volume-toggle@activation` / `@deferral` are in `tools/f16_keys/27b.py:74-75`; `pending:OVF-1:19c` is in `tools/f16_keys/19.py:132`. No stop condition.

## Steps and commits
1. Red: af511f2b `46a6: red test of the battery manifest part 4 (briefs 27b1-29b, P10, at-27b1)` (`tests/f16/46a6.cmake`, `tools/test_f16_battery_manifest_d.py`). `f16_ticket_ready.py 46a6 --repo ... --red`: `recorded 1 failing tests at af511f2b14`. The ready script prints no messages, so I ran `ctest -R f16_battery_manifest_d_python --output-on-failure` on the same tree afterwards; the test ran 8 tests, failures=3 errors=5. Three messages:
   - M1: `AssertionError: Lists differ: ['27b1.json: no manifest file for merged b[312 chars]29b'] != []` (seven `no manifest file for merged brief` problems, from 27b1 to 29b).
   - M2: `AssertionError: False is not true : 27b1.json is missing`.
   - M5: `KeyError: 'at-27b1'`; M6: `AssertionError: 0 != 1 : P10`.
2. 78f45db1 `46a6: manifest files of 27b1, 27c, 28, 28a1, pending item P10 and marker at-27b1`. `check-manifest --brief 27b1 --brief 27c --brief 28 --brief 28a1`: `manifest (briefs 27b1,27c,28,28a1): 73 steps, 4 weight-2 gates classified; 0 problems`. `git diff --stat` of `pending.json` and `markers.json`: 5 insertions each, no deletions (P10 after P11, `at-27b1` after `at-22`).
3. 46e18dc5 `46a6: manifest files of 29, 29a1, 29b`. Seven-brief `check-manifest`: `manifest (briefs 27b1,27c,28,28a1,29,29a1,29b): 118 steps, 7 weight-2 gates classified; 0 problems`. Full `check-manifest` (no `--brief`), last line: `manifest: 111 merged briefs, 56 weight-2 gates classified, 1220 steps (manual=48 marker=47 merge-time=53 none=130 owner=24 prep=33 row=462 step=375 superseded=48), 20 markers, 12 pending, 3 owner items (0 open); 0 problems` (identical to the brief's drafter-probe line for a tree with 19c merged).
4. Green: ready script `f16_ticket_ready 46a6: GREEN at 46e18dc55c` (lint, tidy, f16-writer and asan builds, ctest release and asan, shaders syntax check all ran; exit 0). Output:
   ```
   f16_ticket_ready: 12:33:34 lint: bash tools/f16_trap_lint.sh --base
   f16_ticket_ready: 12:33:34 tidy: bash tools/f16_tidy_diff.sh --base
   f16_ticket_ready: 12:33:34 build: bash tools/f16_build.sh f16-writer
   f16_ticket_ready: 12:33:34 build: bash tools/f16_build.sh f16-writer-asan
   f16_ticket_ready: 12:33:34 ctest release
   f16_ticket_ready: 12:38:29 ctest asan
   f16_ticket_ready: 12:44:02 shaders: bash tools/syntax_check_macos.sh
   f16_ticket_ready 46a6: GREEN at 46e18dc55c
   ```
   Afterwards `ctest --test-dir .../build/f16-writer -R f16_battery -j 4`: 6 of 6 passed (`f16_battery_python`, `f16_battery_reader_python`, `f16_battery_manifest_python`, `_b_python`, `_c_python`, `f16_battery_manifest_d_python`). Direct run of the new test before the ready script: `Ran 8 tests ... OK`. Report commit follows (this file only).

## Per-brief files (entry counts as typed: 27b1 13, 27c 17, 28 32, 28a1 11, 29 30, 29a1 12, 29b 3; total 118)
Values are copied from the brief's C3 blocks; `resolves: ["P10"]` only in 27b1.json; markers `at-27b1` (27c.g1), `pre-27c` (27c.h1), `pre-28` (28.i3), `pre-29` (29.g3), each with its form P pair as the next entry.

## Deviations
- Layout only (no value changed): the seven files are written in the layout of the merged sibling files (27b.json, 19c.json): top-level keys one per line at two-space indent, each `gates` entry and each `steps` entry on one line, key order as in the block (`schema, brief, procedure_sha256, gates, resolves, steps`). C1 literally says `json.dumps(indent=2)`; I could not run a generator (no inline interpreter, no redirection) and the entry-per-line layout is what 46a3 / 46a5 / 19c merged. The reader and the test parse JSON, so layout does not matter to them.
- `pending.json`: only P10 appended (P11 was already present, last after P9, from 19c's merge, text identical to the block's); the old closing `    }` of P11 stays the closing line of P10 (diff = five added lines).
- The test's `foreign_marker_runs` helper is shared by `pre27c_foreign` and `at27b1_foreign` (same behaviour as C5 describes); M2 additionally asserts the typed hash against the file value.
- The ready script prints no failure messages in `--red` mode; the three quoted red messages come from a `ctest --output-on-failure` run (an allowed form) after the red was recorded.

## Not sure / not checked
- Every device run, the marker builds (at-27b1 included) and whether the tip registry drives the marker binaries' rigs; whether 18.1's `ras-volume-slab@model` folder holds `reference/report.json` on the device (27b1.c8, code path cited only); the manual entries. No entry id I doubt. No rule broken; no runner, GPU process, push or fetch was run.
