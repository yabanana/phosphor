# Report of brief 46a4 (final-battery manifest, part 2: briefs 14a-26c without 17b, 19, 26b)

## Status

`written`: the test `f16_battery_manifest_b_python` (M1-M8) is green and `python3 -I tools/f16_ticket_ready.py 46a4 --repo <slot>` is GREEN at `02622fc0bb`.
Slot `/Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-C`, branch `f16/46a4`, base `f636d80065`.

## Commits

| step | sha | subject |
|---|---|---|
| 1 red | `191a0f38ca84f21e019f3db0e416576d4501be4b` | 46a4: red test (M1-M8) for the manifest files of briefs 14a-26c, 25.json |
| 2 | `51102094de9f6c8e8e91aec2e5ddcd148d6636f0` | 46a4: manifest files of briefs 14a-18b1 (16 files, 193 steps) |
| 3 | `02622fc0bbc2e45485cefcc72bb4beaf42e50dc8` | 46a4: manifest files of briefs 20a-26c (15 files, 141 steps; 25.json from step 1) |
| 4 | the commit holding this report | 46a4: report |

Plain fact: the subject of step 3 says "15 files"; the commit holds 16 files (20a, 20a1, 20b, 20b1, 22, 22b, 22c, 23, 23b, 24, 24b1, 25b, 25c, 26, 26a1, 26c). My count in the subject is wrong. The totals are right: 16 + 16 + `25.json` (step 1) = 33 files, 193 + 141 = 334 steps. I did not amend (the Common rules forbid `--amend`).

Every commit body ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (the brief's literal trailer). A harness reminder suggested other attribution lines (Claude Sonnet 5.5 and a session URL); I kept the brief's line because the ready check matches it literally.

## Red phase (step 1)

`--red` recorded 1 failing test at `191a0f38ca` (`f16_battery_manifest_b_python`). Three of the failure messages (from `ctest -R f16_battery_manifest_b --output-on-failure`; the ready script itself prints only the count):

- M1: `AssertionError: Lists differ: ['14a.json: no manifest file for merged br[1595 chars]26c'] != []`
- M2: `AssertionError: Lists differ: ['14a', '14a1', '14b', '14b1', '15a', '15a[182 chars]26c'] != []`
- M8: `AssertionError: Lists differ: ['14a.c1', '14a.c2', '15a.c3', '17.d6', '26.b1', '26.b2', '26.b3'] != []`

## Green

`python3 -I /Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-C/tools/test_f16_battery_manifest_b.py`: `Ran 24 tests ... OK`.
M8 covered ids (all seven rebuilt in process from the pure builders, `derived_mismatches == []`, the canary controls fail as required): 14a.c1, 14a.c2, 15a.c3, 17.d6, 26.b1, 26.b2, 26.b3. No C3a argv differed from the builder's output; none was edited.

## check-manifest

Step 2 (16 briefs 14a-18b1): `unchecked: 7 references (markers.json absent)`, `unchecked: 3 references (owner.json absent)`, `manifest (briefs 14a,14a1,14b,14b1,15a,15a1,15a2,15b,15b1,16,16b,17,18a,18a1,18b,18b1): 193 steps, 0 weight-2 gates classified; 0 problems`.

Step 3, one run with the 33 `--brief` ids (the form of the brief's step 3), exit 0, exactly three lines:

```
unchecked: 13 references (markers.json absent)
unchecked: 9 references (owner.json absent)
manifest (briefs 14a,14a1,14b,14b1,15a,15a1,15a2,15b,15b1,16,16b,17,18a,18a1,18b,18b1,20a,20a1,20b,20b1,22,22b,22c,23,23b,24,24b1,25,25b,25c,26,26a1,26c): 334 steps, 15 weight-2 gates classified; 0 problems
```

These equal the re-typer's probe (13 and 9 references, 334 steps).

## Ready script output

```
f16_ticket_ready: 11:17:33 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 11:17:33 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 11:17:33 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 11:17:33 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 11:17:33 ctest release
f16_ticket_ready: 11:23:43 ctest asan
f16_ticket_ready: 11:29:18 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 46a4: GREEN at 02622fc0bb
```

Not red on `f16_b0_heavy_lock` or anything else.

## Departures from C3

None in classification, ids, rows, phases, anchors or argv. Every C3 entry was written with its id; the 33 procedure hashes are the values `check-manifest` printed while the files were missing, and the test recomputes them independently.

Choices where C3 left wording or placement to me:

- 22: C3's inventory has no entry for the `archive_check` named in the text ("`visual_check` x4 and `archive_check`"); I added none (ids are binding). The `why` of 22.a3 says that archive_check is row 5, which 46a runs for every merge.
- 26c.c5: C3 says "c1 + `--no-pipeline-archive`"; the flag is appended last, after `--report {STEP}/report.json`. Its `env` is the API-only pair (`MTL_DEBUG_LAYER=1`, `MTL_DEBUG_LAYER_WARNING_MODE=nslog`) because the run is RT; the text's shader validation is omitted and `why` says so.
- 20b1.d1 and 20a1.a1 (`row` entries): their `why` wording names what row 18 evaluates, taken from the retired gate command (20b1.md:743) and the 20a1 gate texts; I did not read the runner's partition to confirm it.
- 25b.b: the thirteen keys are `<rig>@load-<raster|auto|rt-transport>` for ras-thin-smooth, ras-thin-rough, ras-blended-pane, ras-budget-pane plus `ras-budget-pane/bg=1@absence`; `check-manifest` accepted them all as registered keys.

## Uncertainties

- 26.b3 has `expect_regex` `\| failures 0 \|` on a run that exits 1 by design (forced overflow). C3 states both; I did not verify that the PIPELINES line is printed on that exit path (no GPU run allowed).
- 22c.c1 asserts `applies 1` only; the equality of `held-frames` with the number of flag-32 rows is by hand (22c.c3 is `manual`).
- 20b1.c1 `disk_gib` 22.259 is C3's typed value; 23.9 GB / 2^30 = 22.2586, consistent.
- `{STEP of 18.24b1.c1}` (a marker step's id) is C3's spelling; `check-manifest` accepts it, whether it resolves at run time is for the battery.

## Plain facts, rules

- No runner, GPU process, lock tool, heredoc, pipe, redirection, `cp` / `mv` / `rm`, `sed -i`, amend, `git worktree`, push / fetch / network, kill or sudo was used. No command was denied by the permission system.
- Deviation of form: while the red and green states were iterated (earlier context) I ran four test cases by passing unittest method names to the test script (`RangeCase.test_m5_...` and similar), which is not the literal command form of the brief. CPU only, nothing written. The final runs used the literal forms (`python3 -I .../test_f16_battery_manifest_b.py`, the ready script).
- Files written: `tests/f16/46a4.cmake`, `tools/test_f16_battery_manifest_b.py`, 33 files `tools/f16_battery/<brief>.json`, this report.
- The files reference markers by name (`pre-14a`, `pre-15a2`, `pre-15b`, `pre-16`, `pre-17`, `pre-18b`, `at-22`, `pre-26`, `pre-26c`) and owner items (W10-R5); `markers.json` and `owner.json` come from 46a3, so those references are `unchecked:` in this slot (13 and 9). The full `check-manifest` after the three merges checks them.
