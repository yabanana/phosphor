# Report of brief 46a2 (the battery manifest layer; slot A, branch f16/46a2, base f91760a1)

Status: **written** (the ready script is GREEN at aa40f94867; nothing was run on a GPU; the report commit follows it and touches only this file).

## Commits
| step | commit | content |
|---|---|---|
| 0 | none | the checks below (all met, line drift only) |
| 1 red | 8915d752 | `tests/f16/46a2.cmake`, `tools/test_f16_battery_reader.py` (R1-R8), inert stubs in `tools/f16_battery.py` (`check-manifest` parses and returns 0, `Invocation.selector`, `check_manifest` / `procedure_text` / `merged_briefs` / `fired_pending` / `manifest_folder` return None / [] / {}) |
| 2 | b290ebbb | B2 / B3 / B7: reader, `load_manifest`, `build_manifest`, `procedure_text`, `merged_briefs`, `fired_pending`, `check_manifest` (full and per-brief), the `check-manifest` subcommand, the six lines of `tools/test_f16_battery.py` |
| 3 | aa40f948 | B4: `manifest_folder`, `ctx_for`, hooks, 0.2 / 0.3 / 0.5, 1.8, clips, partitions, validate split, builtins, `table.md` sections; four extra test classes of cases |

## Step 0 (no commit)
Base f91760a1, branch f16/46a2. 18 `def` names found; the `EMPTY_MANIFEST` / `RAW_FLOCK_TOOLS` / `BUSY_RULES` / `DEFAULT_DERIVED_RIG_KEYS` constants, the classes `Manifest` `Step` `Invocation` `Battery` `Context` and the methods `hook` `partition` `expand` `expand_arg` `finalize` `run_step` `build_plan` found; `1.8 not planned` / `manifest: none at` / `no manifest layer` found once each; `sed -n 873,878p` of the 46a test printed B7's first block; no `tools/f16_battery` folder; `test_f16_battery.py` 98 OK; `match_process` / `load_set` found (`gpu_process_watch.py:53`, `:40`); `rest 120` found at `42b.md:802` (brief says 801-803), `Stop rule before EVERY invocation` at `20b1.md:657`; `git log b88b0525.. -- 08.md 09c.md` printed nothing. Typed facts checked: 08 / 09c procedure hashes equal B5's values (R1 test `test_the_real_hashes_of_briefs_08_and_09c` is green), merged briefs 102 (below).

## Red (`--red` at 8915d752): `f16_ticket_ready --red: recorded 1 failing tests at 8915d752f5`
`f16_battery_reader_python`: 61 unittest cases, 10 failures + 51 errors. Three messages (`build/f16-ready/ctest-release.log` of that run):
1. `AssertionError: "x.json: schema None, expected 'phos.f16-battery-brief.v1'" not found in "manifest files present at /var/folders/.../m2: the reader is brief 46a2's"`
2. `AssertionError: Lists differ: [] != ['01a', '02', '03']` (`merged_briefs` stub)
3. `TypeError: cannot unpack non-iterable NoneType object` (`check_manifest` stub; 6 cases)

## Green
`f16_battery_reader_python`: 65 cases OK (the 61 of the red commit + 4 added after it, see deviation 8). `f16_battery_python`: 98 cases OK, unchanged outside lines 873-878. Ready script (release ctest 169 / 169, asan 1 / 1):
```
f16_ticket_ready: 03:30:39 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 03:30:39 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 03:30:39 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 03:30:39 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 03:30:39 ctest release
f16_ticket_ready: 03:35:19 ctest asan
f16_ticket_ready: 03:40:50 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 46a2: GREEN at aa40f94867
```
Scope of the diff `f91760a1..aa40f948`: `tests/f16/46a2.cmake` (+7), `tools/f16_battery.py` (+1696), `tools/test_f16_battery.py` (4 changed lines, 873-878), `tools/test_f16_battery_reader.py` (+1030). No engine, shader, registry or other tool file.

## `check-manifest` on the slot (no manifest folder: absent-directory mode), exit 1
Run once, at b290ebbb's code (step 2; the absent-directory branch and the reader are unchanged by step 3). The number of merged briefs is **102**, the brief's figure for 2970706a (no brief merged between 2970706a and f91760a1). First ten lines:
```
manifest directory .../f16-slot-A/tools/f16_battery is absent
01a: procedure sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
02: procedure sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
03: procedure sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
04: procedure sha256 08913cb4f28ef0e4484b22e8a7392276be849a2c6082b0851bf3f669fcec47c2
05: procedure sha256 95b0dc7c485b245453cbcdb1bd311a6d78de2e5669d89368405d8df260d5f26a
06: procedure sha256 fb7b46ca34f00cb2fe7f7095987f02ca403a25ac51703b4c4bf19dfc2b381753
07: procedure sha256 6e08d60620a754bb4d749ae53f37180e8cd730af8d521713e23c23f835d1c237
08: procedure sha256 932887f1d177668b38bd5bb5c7a4942237158844c34974fbba113f55a00fc853
09a: procedure sha256 2b91edb4afe5c38430146ad8b2d775c68e798f3aa36735909e2413cb2cc7b826
```
Last ten lines:
```
41b: procedure sha256 6459dbe7e7d210018a016fb0848c5218323b9552883e737c1ae0c0436c5c4653
42: procedure sha256 c42d5d6287a1f668aec3af74849c45ac860e26f22d756fb6366865faadeba75a
42b: procedure sha256 d4bca4c5fe1a1c3c8f865727de65821c842964b5964fc990c673a26f3b38ee16
43: procedure sha256 f5910df7832ef9deec9d6bc913e0e9bdbb5ab40897df9ffc065799dc2a7e76a9
44a: procedure sha256 bc9dfe99104de2d6d480d511a362be845cff3a0fd2e3cf663271c63126d54add
44b: procedure sha256 d6d6fa72094d2c113fed15aecdcbf7345eb4a08742c842fea4da3814bbff4d4d
44c: procedure sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
45: procedure sha256 08143085a133cdf331eb616a2074f46ed61f2bdd0969741a7a604ba13dfdb208
B0: procedure sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
manifest: 1 problems
```
The `08` line matches the gate regex of 46A2-HASH (`^08: procedure sha256 932887f1...$`) and 09c matches B5 (`c97295d4...`). Gate commands themselves were not run. Per-brief run: `check-manifest --repo SLOT --brief 08 --brief 46a` printed `08.json: no manifest file for merged brief 08`, `08: procedure sha256 932887f1...`, `46a: not a merged brief`, `manifest: 2 problems`, exit 1. A per-brief run against the real registry and an existing non-manifest folder (`--brief 08`) ran `check_rows` / the default-partition collision check on the real registry without error.

## `plan` with an absent manifest folder (`plan build/46a2-scratch/plan-1 --repo SLOT --manifest build/46a2-scratch/absent --row 1 --row 2 --row 3`, exit 0, 18 lines)
46a's text is unchanged: `# manifest: none at <dir> (A6a defaults)`, `0.1 0.2 0.4 0.6 0.7` (no 0.3, no 0.5), `# 1.8 not planned: no marker to build (--markers required)`, `# 1.post: no manifest steps`, `# 2.post: ...`, `# 3.post: ...` (no `# N.pre` line), last line `planned: 18 steps in rows 0-3; manual 0; owner-open 0; markers 0 ()`. The full default plan is exercised by 46a's own `test_plan_is_pure_and_prints_the_anchor_lines` (green).

## Deviations (with reasons)
1. **`composite` Step kind**: a `f16-run` with `validate: true` and a `clip` need the registry or the state of the attempts, so `Manifest.steps` holds them as Steps with `kind="composite"` (`args["composite"]` = `"f16-run"` | `"clip"`); `Battery.hook` expands them (`manifest_items`, `f16_run_parts`, `clip_items`). They never reach `finalize` or the executor. Every other manifest step is a complete command / builtin / manual Step.
2. **Hook silence**: `Battery.hook(row, phase, quiet=False)`; the new pre hooks of rows 2-26 and the new row-24 post hook are quiet when empty, 46a's `# 18.pre:` and `# <row>.post:` lines stay (R11, "46a's plan text stays identical").
3. **`Battery.watch_set`** (attribute, default None = `gpu_process_watch.load_set()`): the seam the 0.3 process_set checks and their tests use (B4 "tests pass their own data").
4. **`_check_step(battery, inv, row, out_token, expect="green", binary="{BIN}")`**: two parameters appended with defaults for the manifest's `f16-run` (`--expect red`, `{MBIN}`); 46a's calls are unchanged.
5. **Selectors skip derived rig keys**: `resolve_partitions` removes names containing `/rig=` from `rest` (an earlier `select` registers them in the registry; at run time 0.2 sees a registry mutated by the plan). No derived key is added to a selector, as B2 says.
6. **`manifest_folder("run", ...)`** follows B4 (`{O}/root` exists -> `{O}/root/tools/f16_battery`). R8's sentence "once that folder exists" could also mean the manifest folder inside the root; I did not guess: the middle case (root present, folder absent) is untested.
7. **Link rule is literal** (R5): a link needs a PASS line ending ` a<N-1>` for EVERY clip step of the subdir; the skipped clip steps of an attempt leave no line, so a THIRD attempt after a linked second one re-captures the clips (the free-space bound of `min_free_gib` then stops it, never disk exhaustion). Links are planned only for clip steps of row 18.
8. **Tests after the red commit**: I fixed four test bugs of my own and added four cases. Fixes: `PlanCase` passes a fake `read_brief` (row 24's `f16_gates.py` steps read their ticket); the per-brief `Query` double answers rev-parse for the marker root; `battery.planned` is replaced by `execute()`, so the owner test collects its steps first; the `manifest_folder` test no longer asserts the middle case of deviation 6 (an assertion I had invented beyond B4 / R8: removed, not weakened elsewhere). Added: typed `gate` steps (row, marker, gates map) and the raw-flock refusal, typed `owner` entries, the `table.md` coverage / marker sections. No assertion that the brief dictates was weakened, skipped or deleted.
9. **Command forms**: I passed unittest class / test names to `python3 -I tools/test_f16_battery_reader.py <names>` for three debugging runs, and ran `check-manifest --repo SLOT --manifest SLOT/tools/clang-tidy --brief 08` (an existing read-only folder) to exercise the registry path; both are CPU-only and write nothing, but are not the literal forms of the brief's Common rules.

## Not sure of (file:line in tools/f16_battery.py at aa40f948)
- `procedure_text` :1581: `splitlines()` + `rstrip()`, the lines of the section joined with `\n`; a blank line before the terminating `## ` / fence line therefore leaves a trailing `\n` in the text. This variant matches the typed hashes of 08 and 09c (both end with a blank line), so it is the drafter's rule.
- `check_manifest` :2006: the layout of `lines` (problems and hash lines in the order found; unchecked lines before the final line; the absent-directory line is a problem counted in `manifest: 1 problems`). The brief's probe said "103 lines" for the absent mode (no final problems line); the text of B1 asks for the final line, which is printed (104 lines).
- Per-brief success line counts `G` over the gates entries that read without problems, `S` over the raw `steps` entries.
- `_parse_type` :1190 / `_parse_entry` :1330: the brief fixes the type fields but not every value domain; I chose: `subdir` and marker names `[A-Za-z0-9][A-Za-z0-9_-]*`, file-id label `[A-Za-z0-9_-]+` (no dot), id prefix must equal the file's brief, `why` one line, `clip` forbidden as a marker type, `log-check` needs `require` and/or `forbid`.
- `Battery.clip_items` :2677: the clip's previous attempt is `next_attempt(out) - 1` at plan time (row 18 always creates the next attempt in the same invocation).
- `b_prep` :3201 reads the tree as `manifest_dir.parent.parent` (the same tree as 0.2); with a custom `--manifest` elsewhere the allowlist, script and briefs are looked up in that parent's parent.

## What I could not check (the brief's list)
Every executed step; the marker builds (whether a marker tree configures with the phase's dependency cache); whether `git rev-parse` of a marker's source equals its commit on the orchestrator's clone (0.5 only runs at the battery; the unit test uses a fake `query`); the clip pause and the clip links on a real battery; the first-invocation manifest rule (R9) on a real root; the run-time resume check of a built marker (`run_invocation`, no unit test).

## Frozen for 46a3 / 46a4 / 46a5
- **Files** (folder `tools/f16_battery/`): `<brief>.json` for every merged brief (stem = `[0-9A-Za-z]+`), and `markers.json`, `rows.json`, `pending.json`, `owner.json`; any other name (dot files, folders, other extensions) is a problem in full mode. Every file is JSON; unknown keys are problems.
- **`<brief>.json`**: required `schema` = `phos.f16-battery-brief.v1`, `brief` (= stem), `procedure_sha256` (64 hex), `gates`, `steps`; optional `accepted_changes` `{"row": 8, "scenarios": [...], "ticket", "why"}` (feeds `Manifest.accepted_changes["8"]`), `resolves` (pending ids).
- **gates map** (every weight-2 gate of the brief, `weight` default 2): `{"class": "gate"|"row", "row": 1-26, "why"}`, `{"class": "marker", "row", "marker", "required": bool, "why"}`, `{"class": "retired", "why"}`, `{"class": "superseded", "by", "why"}`; `why` one line. A `gate` / `marker` entry becomes the step `<row>.<brief>.<gate id>` (gate id `[A-Za-z0-9_-]+`; phase post, after the file's `steps` entries of the same hook): `python3 -I {ROOT}/tools/f16_gates.py --ticket <brief> --only <gate id> --repo {ROOT|MROOT} --out {STEP}/gates`, cwd `{ROOT}` / `{MROOT}`, `Step.source` `<brief>.json:gates/<gate id>`. Entries of the other classes go to `Manifest.coverage` with the gate id as id.
- **step entry**: always `id` (`<brief>.<label>`, label `[A-Za-z0-9_-]+`, no dot, prefix = the file's brief, unique), `anchor` (>= 12 characters, an exact substring of the procedure text), `class`, `why` (one line). Class fields: `row`: `row`; `step`: `row`, `type`, [`phase`, `owner`]; `marker`: `row`, `type`, `marker`, `required`, `cwd` (`root` | `marker`), [`phase`, `owner`, `debug`]; `manual`: [`row` (default 26), `owner`]; `prep`: `check`, [`owner`]; `owner`: `owner`, [`row`, `phase`, `type`] (a typed one needs `row`); `merge-time` and `none`: nothing; `superseded`: `by`. `phase` pre|post (default post), `pre` not in row 1. `owner` ids `[A-Za-z0-9][A-Za-z0-9_.-]*`.
- **types** (fields inline in the entry): `f16-run` {`only`, `out` row18|own, `expect` green|red, [`variant` overflow, `family` apple9, `signal`, `extra`, `validate`, `timeout` (int)]}; `compare-files` {`left`, `right`: {`out`, `key`, [`suffix`], `files` (equal length)}}; `command` {`argv`, `expect_exit` (int or list), [`env`, `lock`, `expect_regex`, `reject_regex`, `timeout`, `disk_gib`, `min_free_gib`]}; `log-check` {`out`, `keys`, [`suffix`, `require`, `forbid`]}; `report-check` {`out`, `keys`, `fields`, [`suffix`]}; `gate` {`ticket`, `gates`}; `clip` {`group`, `subdir`, `timeout`, `min_free_gib`, `continue_exits`, [`disk_gib`]}. `out` = `row18` | `step:<file id>` | `marker:<name>:<file id>` (the target must be a step that runs; a `marker:` target a marker step of that marker). A marker `f16-run` has `out: own`; a `clip` is never a marker step.
- **lock rule**: `lock` (none | self | gpu_lock) REQUIRED when the argv, after an optional leading `{LOCK}`, starts with `zsh -c` / `bash -c`, FORBIDDEN otherwise; the data write `{LOCK}` themselves for `gpu_lock`. `{MDEBUG}` needs `debug: true`; a marker placeholder outside a marker step is a problem; `MTL_SHADER_VALIDATION=1` with `--rt on` (adjacent words or `--rt=on`) is a problem.
- **executor ids** (plans, `steps.txt`, folders, `{STEP of X}`): `<row>.<file id>` (`18.13b.c`, `4.08.a1`); parts `<row>.<file id>.pause` (clip pause) and `<row>.<file id>.api` (RT part of a validate split); prep `0.3.<file id>`; gates map `<row>.<brief>.<gate id>`; marker builds `1.8.<name>.<n>` (1 worktree, 2 presets, 3 configure, 4 build, 5 links, 6 hashes; with a `debug` step 7 Debug configure, 8 Debug build, 9 Debug hash); manual `<row>.<file id>` (default row 26); references inside the files use FILE ids.
- **hook rules**: `steps[(row, "pre")]` runs right after `# row N:` in rows 2-26 except 18 (before the row's fixed steps; row 24 included), row 18's after `18.pre0`; `steps[(row, "post")]` for rows 1-26 (24 now too, inside `--row 24`) after the fixed steps, before the row's pause. Manual entries without row land in `(26, "post")`. A marker step whose marker is not built prints `# <id> skipped: marker <name> not built (--markers all)` (built = this plan's 1.8 or `{O}/markers/<name>/binary.sha256`). `Battery.hook(row, phase, quiet=False)`.
- **clip** = `<row>.<id>.pause` (`python3 -I {PHASE}/tools/battery_pause.py --rest 120 --low 40 --high 60`) + `<row>.<id>` (`{U} tools/f16_clip_check.py --binary {BIN} --run --only <group> --out {CHECK}/<subdir> --timeout T`, timeout 28800, `expect_exit` = `continue_exits`, `min_free_gib`, `disk_gib` when given). Row-18 link: a previous attempt `a<N-1>/<subdir>` that exists with every clip step of the subdir PASS ` a<N-1>` -> first step `builtin link-clip a<N-1>/<subdir>` (symlink, an existing path refuses), the others `# <id> skipped: <subdir> linked from a<N-1>`.
- **`markers.json`**: `{"schema", "markers": {name: {"commit" 40 hex, "source", "why"}}}`; name `[A-Za-z0-9][A-Za-z0-9_-]*`; `source` = `branch f16-battery/<its own name>` | `first-parent <40 hex>` | `commit <40 hex>`; every marker must be used. `marker_specs[name]` = `{"commit", "source", "required", "debug"}` (true when some using entry says so). 0.5 resolves `git -C {PHASE} rev-parse` of `f16-battery/<name>`, `<merge>^1` or the commit.
- **`rows.json`**: `{"schema", "row18"?, "row19"?, "row22"?, "exclusions"?, "automatic"?}`; invocation `{"id": "<row>.<n>", "only": [keys] | "rest" | "capture-rest", "variant"?, "signal"?, "extra"?, "validate"?, "timeout"?, "why"}`, at most one selector per row, row 19 gets `family apple9`, row 22 `validate` true and the RT split (`<id>` / `<id>.api`); `exclusions` / `automatic` keyed `"18"|"19"|"22"` -> {key: why}; `automatic[R]` must equal the keys the selectors drop by rule whenever the row or its automatic list is in the file (row 18: non-retired rigless script and variant-only keys; rows 19 / 22: variant-only keys that pass `capture_rest`'s other filters).
- **`pending.json`**: `{"schema", "pending": [{"id", "trigger": {"file", "regex"} | {"merged": brief}, "what"}]}`; **`owner.json`**: `{"schema", "items": {id: {"question", "answer": null|text, "rows": [0-26]}}}`.
- **`check-manifest` lines**: problem `<file>: <text>` (texts: `no manifest file for merged brief <b>` + the hash line, `procedure_sha256 <stored> is stale, expected <hash>`, `<id>: anchor not found in the procedure text of <b>.md` / `anchor shorter than 12 characters`, `weight-2 gate <g> is not classified in gates`, `gates id <g> is not a weight-2 gate of <b>`, `unknown class|type|phase|marker|owner id|pending id|key`, `pending <id> triggered (<file or brief>) and not resolved`, `resolves <id>, which did not fire`, `marker <name> is used by no step or gates-map entry`, `automatic[<row>]: missing|<key> is not dropped...`, `partition: <ids> both select <key> ...`); the absent directory line `manifest directory <path> is absent`; hash line `<brief>: procedure sha256 <64 hex>`; final `manifest: <P> problems` or the success line `manifest: <B> merged briefs, <G> weight-2 gates classified, <S> steps (<class>=<n> ... sorted, space separated), <M> markers, <P> pending, <O> owner items (<open> open); 0 problems`; per-brief: `<id>: not a merged brief`, `unchecked: <n> references (<file> absent)` (markers.json, owner.json, pending.json order, before the final line), success `manifest (briefs <ids in argument order, comma separated>): <S> steps, <G> weight-2 gates classified; 0 problems`. Per-brief mode reads only the named brief files and the support files (no pending resolution, no unused-marker rule, no `file` trigger).
- **API**: `check_manifest(repo, manifest_dir=None, briefs_dir=None, only=None, registry=None) -> (problems, lines)` (`lines` = everything printed, problems included; raises `UsageError` for an absent briefs folder or a registry error), `procedure_text(path)`, `merged_briefs(briefs_dir)`, `fired_pending(repo, pending_doc, briefs_dir=None)` (the raw parsed `pending.json`), `manifest_folder(command, repo, out)`, `read_manifest_folder(path, only=None)`, `build_manifest(data)`, `resolve_partitions(registry, partition, exclusions)`, `automatic_keys(registry)`. `Manifest` gains `files`, `marker_specs`, `prep`, `coverage`; `Invocation` gains `selector`. New builtins: `prep`, `markers`, `marker-links`, `marker-hashes`, `marker-hash-debug`, `compare-files`, `log-check`, `report-check`, `link-clip` (`manifest` now runs `check_manifest`).
- **Hooks of the executor**: `Battery.ctx_for(step)` (marker steps expand with their marker's Context); `Battery.watch_set`; `Battery.building` (the markers of this plan's 1.8).
