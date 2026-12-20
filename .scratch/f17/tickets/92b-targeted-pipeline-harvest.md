```json plan-ticket
{
 "id": "92b",
 "title": "Runner: tools/f17_pipeline_harvest.py, the targeted update of the pipeline script, its row table and the archive keys of gate CHN-7c",
 "epic": "F17.9",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {"id": "01", "why": "the field commit of build/f17-baseline/MANIFEST.json read by --script-manifest and --old-manifest (round-3 finding 92b M2)"}, {
   "id": "02",
   "why": "its Python test becomes the ctest f17_92b_python through the helper f17_add_python"
  },
  {
   "id": "09a",
   "why": "the key format, read_report and the control mode of tools/f17_check.py that the archive keys use"
  },
  {
   "id": "03a",
   "why": "the options of the rows (--bloom, --dof, --motion-blur, --post-fixture, --post-chain, --grade-lut, --debug-post-corrupt identity-offset) are frozen there"
  },
  {
   "id": "05",
   "why": "the row table excludes ticket 05's compile probe post_common_probe (shaders/post_common.metal) from the audit by name (review finding 92b/B1)"
  },
  {
   "id": "09c",
   "why": "step 4 parses every row and key argv with {ARGS}"
  }
 ],
 "needs": [],
 "decisions": [
  "D19"
 ],
 "lane": "closure",
 "owns": [
  "tools/f17_pipeline_harvest.py",
  "tools/test_f17_pipeline_harvest.py",
  "tools/f17_pipeline_rows.json",
  "tools/f17_keys/92b.py",
  "tests/f17/92b.cmake"
 ],
 "anchors": [
  {
   "file": "tools/harvest_pipelines.sh",
   "find": "mv \"$tmp/normalised.json\" \"$out\"",
   "why": "the full harvest REPLACES shaders/pipelines.mtl4-json with what one run recorded: the reason no F17 step may start that script"
  },
  {
   "file": "tools/filter_pipeline_harvest.py",
   "find": "def filter_harvest(corpus, constant, present=None, functions_by_name=()):",
   "why": "the existing targeted filter: keeps the pipelines of named library functions that the committed script does not hold yet"
  },
  {
   "file": "tools/filter_pipeline_harvest.py",
   "find": "def semantic_keys(corpus):",
   "why": "the label-independent identity of a pipeline descriptor: how 'already in the script' is decided"
  },
  {
   "file": "tools/merge_pipeline_harvests.py",
   "find": "def merge(left, right, path=\"root\"):",
   "why": "the existing additive merge: identity is the complete state, nothing of the left corpus is dropped"
  },
  {
   "file": "tools/merge_pipeline_harvests.py",
   "find": "def normalize_library(corpus, label):",
   "why": "it refuses a corpus that names anything but the engine metallib and rewrites the path to @PHOSPHOR_METALLIB@"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "} else if (arg == \"--harvest-pipelines\") {",
   "why": "the option that records every pipeline descriptor of a run into a file"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "} else if (arg == \"--pipeline-archive\") {",
   "why": "the option that replaces the archive a run looks pipelines up in: the device control of the archive keys"
  },
  {
   "file": "src/pipeline/pipeline_registry.cpp",
   "find": "PIPELINES requests",
   "why": "the summary line and the report object pipelines: requests, archiveHits, archiveMisses, archiveUnavailable, failures"
  },
  {
   "file": "tests/test_pipeline_script.cpp",
   "find": "covers the F16 transparency, particle and decal pipelines (targeted harvest prep)",
   "why": "the existing cases name pipelines of earlier phases by hand: a full re-harvest with other options drops them and turns these cases red"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "def hold(blocking=True, poll=None):",
   "why": "the lock the command add takes around its runs unless the caller already holds it"
  },
  {
   "file": "src/platform/metal/pipeline_cache.cpp",
   "find": "done.archive    = archive_ ? pipe::ArchiveOutcome::Miss : pipe::ArchiveOutcome::Unavailable;",
   "why": "a request counts as archiveUnavailable only when no archive is loaded: with a loaded archive every lookup is a hit or a miss, so a key run with archiveUnavailable above 0 ran without an archive"
  },
  {
   "file": "src/platform/metal/pipeline_cache.cpp",
   "find": "archiveStatus_ = \"disabled (incompatible with MTL_SHADER_VALIDATION)\";",
   "why": "MTL_SHADER_VALIDATION in the environment disables the archive: the runner of ticket 09a does not remove it, so the evaluators name the counter"
  }
 ],
 "tests": [
  {
   "id": "test_92b_add_keeps_every_descriptor_of_the_script",
   "level": "L1",
   "mutant": "write the filtered harvest instead of the merge: the fixture script loses its 3 descriptors and the total is 2 instead of 5"
  },
  {
   "id": "test_92b_only_listed_functions_are_added",
   "level": "L1",
   "mutant": "keep every pipeline the run recorded: the fixture pipeline of forward_fs is added and the total is 6 instead of 5 with one UNLISTED line; judge UNLISTED per row: with the rows bloom and bloom-dirt in one call, the bloom-dirt harvest (the fixture harvest, one pipeline of post_bloom_composite_dirt and a variant of post_bloom_down with one state field changed) also prints UNLISTED lines for the post_bloom_down and post_bloom_up pipelines that row bloom keeps, instead of exactly the two forward_fs lines (one per row) and 'UNLISTED bloom-dirt: <kind> post_bloom_down' for the variant; judge the functions against every row of the table (drop 'outside this call'): the variant prints ELSEWHERE instead of UNLISTED in that call. With --row bloom-dirt alone the line 'ELSEWHERE bloom-dirt: <kind> post_bloom_down (listed by bloom)' appears exactly twice (one line per pipeline: the plain one and the variant) and neither pipeline has an UNLISTED line"
  },
  {
   "id": "test_92b_a_second_add_changes_nothing",
   "level": "L1",
   "mutant": "compare by label instead of by semantic key: the same harvest under other labels is added again and the second run prints changed instead of unchanged"
  },
  {
   "id": "test_92b_a_listed_function_the_run_did_not_request_is_an_error",
   "level": "L1",
   "mutant": "report only added pipelines: a row that lists post_bloom_view while the harvest lacks it exits 0 instead of 1 with NOT REQUESTED bloom: post_bloom_view"
  },
  {
   "id": "test_92b_two_libraries_in_a_harvest_are_refused",
   "level": "L1",
   "mutant": "read libraries[0] only: a harvest with a second, framework library is merged instead of exit 6 with '2 libraries'"
  },
  {
   "id": "test_92b_a_failed_run_writes_nothing",
   "level": "L1",
   "mutant": "merge whatever file the run left: after a child exit 1 the script's sha256 changes instead of staying equal"
  },
  {
   "id": "test_92b_ticket_selects_its_rows_and_an_unknown_ticket_is_exit_3",
   "level": "L1",
   "mutant": "run every row when no row names the ticket: add --ticket 99 starts 8 children instead of none and exit 3"
  },
  {
   "id": "test_92b_held_lock_takes_no_lock",
   "level": "L1",
   "mutant": "always enter gpu_lock.hold: with --lock held the injected hold function is called once instead of never"
  },
  {
   "id": "test_92b_a_harvest_the_modules_refuse_ends_with_the_last_line_and_exit_6",
   "level": "L1",
   "mutant": "let the ValueError of the merge escape: a fixture raw whose version.minor is 2 ends with a traceback and exit 1 instead of the lines 'row bloom: incompatible harvest metadata at root.version.minor' and 'pipelines script: not written (1 errors)' and exit 6"
  },
  {
   "id": "test_92b_audit_finds_an_unlisted_kernel_and_a_function_missing_from_the_script",
   "level": "L1",
   "mutant": "audit the table against itself: a fixture shader with 'kernel void post_new(' and a script without post_grade print 0 problems instead of the two lines"
  },
  {
   "id": "test_92b_audit_subtracts_the_declared_probe_kernels",
   "level": "L1",
   "mutant": "ignore not_pipelines: fixture shaders holding 'kernel void post_common_probe(' and 'kernel void post_new(' print two UNLISTED KERNEL lines and '2 problems' instead of one line for post_new and '1 problems'"
  },
  {
   "id": "test_92b_lost_reports_a_descriptor_missing_from_the_new_script",
   "level": "L1",
   "mutant": "compare the totals of the two scripts: a new script with one descriptor replaced by another prints 'lost: 0 of 3' instead of 'lost: 1 of 3' and exit 1"
  },
  {
   "id": "test_92b_archive_key_needs_more_hits_and_no_more_misses_than_the_base_run",
   "level": "L1",
   "mutant": "three typed row reports against the base report {pipelines: failures 0, archiveHits 40, archiveMisses 1, archiveUnavailable 0; post.passes 0}, each row report with failures 0, archiveUnavailable 0, post.passes 3: (a) hits 40, misses 1 must fail with 'archive hits did not grow (40, base 40)'; (b) hits 44, misses 2 must fail with 'archive misses 2 (base 1)' (one row pipeline missing from the archive while the others hit: review 92b-r3 m1); (c) hits 44, misses 1 must pass (the base miss stays a miss in the row run). Mutants: judge misses only: (a) passes instead of failing; judge hits only: (b) passes instead of failing with 'archive misses 2 (base 1)'; compare misses with >= instead of >: (a) fails with 'archive misses 1 (base 1)' instead of 'archive hits did not grow (40, base 40)' and (c) fails with 'archive misses 1 (base 1)' instead of passing; compare misses with 0 instead of the base: (a) and (c) fail with 'archive misses 1 (base 1)' (minor-pass check m3; step 1 quotes the command)"
  },
  {
   "id": "test_92b_archive_keys_fail_when_no_archive_was_loaded",
   "level": "L1",
   "mutant": "judge failures and hits only: a base report with archiveUnavailable 40 and archiveHits 0 passes instead of failing with 'archive unavailable 40: no archive loaded'"
  },
  {
   "id": "test_92b_keys_validate_and_rows_hold_no_option_twice",
   "level": "L1",
   "mutant": "append the row options to a base that already holds --post-chain: the fused row holds --post-chain twice"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The F17 pipelines reach the committed pipeline script by a targeted, additive update — never by the full harvest — through
one tool that the device smoke of ticket 09b calls at every merge and that ticket 92 calls for all rows at the tip; the same
ticket owns the runner keys that prove, per row, that the tip archive serves those pipelines.

## Contracts

**Why (review findings 92/B1, 92/B2, 92/M1, 92/M4; open item H10).** `tools/harvest_pipelines.sh` runs one option set and
moves its result over `shaders/pipelines.mtl4-json` (first anchor): every pipeline that option set does not request is
dropped, and the cases of `tests/test_pipeline_script.cpp` that name pipelines of earlier phases turn red (ninth anchor).
The F15 and F16 closures therefore add pipelines by a targeted update: record a run, keep the pipelines of the new
functions that the script does not hold (second and third anchors), merge additively (fourth anchor). This ticket wraps
those two existing modules; it writes no filter and no merge of its own.

**Row table `tools/f17_pipeline_rows.json`** — `{"schema": "phos.f17-pipeline-rows.v1", "base": [...], "rows": [{"name",
"tickets": [...], "options": [...], "functions": [...]}], "not_pipelines": [{"name", "file", "ticket", "why"}]}`. `base` is the argv of smoke CHN-S1 of ticket 07b without the
binary: `["--scene","procedural","--bench","2","--render-path","visibility","--geometry-path","mesh","--rt","off",
"--shadows","off","--lighting","legacy","--gi","off","--reflections","off","--ao","off","--lighting-denoise","off","--post",
"--upscaler","native","--resolution","1280x720","--frames","4","--warmup","0","--fixed-timestep","--no-ui","--no-vsync",
"--offscreen","--pipeline-sync"]` (`--upscaler native`: a harvest must name one library, fifth anchor, and a MetalFX
scaler adds a framework library). `tickets` = the tickets at whose merge smoke the row is harvested.

| row | tickets | options | functions (the kernel names those tickets declare) |
|---|---|---|---|
| `chain` | 07b | `--debug-post-corrupt identity-offset` | `post_pre_exposure` |
| `fixture` | 08b | `--post-fixture impulse` | `post_fixture` |
| `bloom` | 13 | `--bloom on` | `post_bloom_down`, `post_bloom_up`, `post_bloom_composite`, `post_bloom_view` |
| `bloom-dirt` | 14 | `--bloom on --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1` | `post_bloom_composite_dirt` |
| `dof` | 24 | `--dof on` | `post_dof_coc`, `post_dof_prefilter`, `post_dof_reduce`, `post_dof_near_tiles`, `post_dof_gather`, `post_dof_composite`, `post_dof_view` |
| `motion-blur` | 34 | `--motion-blur on` | `post_blur_vector`, `post_blur_tile_max`, `post_blur_neighbour_max`, `post_motion_blur`, `post_blur_debug_view` |
| `display` | 45 | `--chromatic-aberration 0.5 --vignette 0.5 --grade-lut tests/f17/data/identity17.cube` | `post_chromatic_aberration`, `post_vignette`, `post_grade` |
| `fused` | 52 | `--chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_fused_square17.cube --post-chain fused` | `post_fused_display`, `post_fused_display_grade` |

Eight rows, 24 functions (`python3 -I -c "print(1+1+4+1+7+5+3+2)"` → `24`). The look tables (review finding 92b/M1): the
`display` row is harvested at the merge of ticket 45, which does not wait for ticket 50, so it loads the table ticket 45
commits itself (`tests/f17/data/identity17.cube`, the table of 45's own smoke); the `fused` row (52) loads ticket 50's
`tools/testdata/f17_fused_square17.cube`, the table of 52's smoke (52 reaches 50 through `blocked_by`).
`not_pipelines` holds one entry: `{"name": "post_common_probe", "file": "shaders/post_common.metal", "ticket": "05", "why":
"a compile probe of ticket 05 that builds its two shared headers, in no pipeline and no pass"}` (review finding 92b/B1:
the file matches `post_*.metal`, and no option set requests the kernel, so listing it in a row would only turn
`UNLISTED KERNEL` into `MISSING`). `load_rows()` refuses a table in which a name of `not_pipelines` is also a function of
a row (`ValueError: <name> is listed and excluded`). The names are copied from the tickets of the
column `tickets` (07a for `post_pre_exposure`); they are data, not truth: the command `audit` below compares them with the
shader files, and ticket 92 runs it at the tip. A stage requests every one of its pipelines in a harvest run (tickets 13,
45 and 52 say so through `PipelineCache::harvesting()`); for a row whose stage does not, `NOT REQUESTED` below shows it at
the merge of that ticket. No row forces a family: when the audit of ticket 91 finds an F17 kernel requested only under
`--force-family apple9`, a row with that option is added here (the table is the one place).

**`tools/f17_pipeline_harvest.py`** (standard library; `sys.path` gets `tools/`; imports `filter_pipeline_harvest`,
`merge_pipeline_harvests`, `gpu_lock`, `run_checked`). Every child process starts through one injectable function
`runner(argv, env) -> (exit, output)`; the unit tests replace it and the lock function.
- `rows [--ticket T]`: one line `ROW <name> <JSON list of base + options>` per row (all rows, or those of `T`).
  `argv-json --out FILE` writes `{"entries": [{"id": "harvest-<name>", "argv": base + options}]}` for `{ARGS}`.
- `add --binary PATH (--ticket T | --row NAME ... | --all) [--script FILE] [--out DIR] [--lock take|held] [--wait-lock]
  [--strict] [--dry-run]` — default `FILE` `shaders/pipelines.mtl4-json`, default `DIR` `build/f17-harvest`. A `DIR` that exists and
  is not empty is renamed to `DIR.stale-<k>` before the first run (the smallest `k` ≥ 1 not in use; nothing is deleted;
  conventions rule R10).
  1. Selection: `--ticket T` with no row naming `T` → the line `pipelines script: skipped (ticket <T> has no row)` and
     exit 3, before any process.
  2. The script must be in normal form: `["jq", "-S", ".", FILE]` must print the bytes of `FILE`; otherwise
     `script is not in jq -S form` and exit 6 (the tool would otherwise rewrite every line).
  3. With `--lock take` (default) all runs happen inside one `gpu_lock.hold(blocking=<--wait-lock>)` (last anchor; busy →
     exit 4 before any process); with `--lock held` the tool takes no lock: the caller holds it (the smoke of ticket 09b
     calls the tool inside its own hold, and a holder never acquires again).
  4. Per row: `[PATH, *base, *options, "--harvest-pipelines", DIR/<row>/raw.json]`, log `DIR/<row>/log.txt`, with the four
     validation variables (`MTL_DEBUG_LAYER`, `MTL_DEBUG_LAYER_WARNING_MODE`, `MTL_SHADER_VALIDATION`,
     `MTL_SHADER_VALIDATION_REPORT_TO_STDERR`) removed from the environment and `SDL_MAC_BACKGROUND_APP=1`,
     `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` set. The run must exit 0, end with `EXIT 0` and show `| failures 0 ` on its
     `PIPELINES` line (eighth anchor); else `row <name>: run failed (<reason>)` and exit 6. A raw file whose `libraries`
     list has not exactly one entry → `row <name>: <n> libraries in the harvest` and exit 6.
  5. Per row: a listed function that is not the `name` of a library function of the raw corpus → `NOT REQUESTED <row>:
     <function>` (exit 1 at the end). `kept = filter_harvest(raw, NO_CONSTANT, present=<script>, functions_by_name=
     <functions>)` with `NO_CONSTANT = -1` (no function constant has that index, so only the named functions select).
     After every selected row has run, each row's raw corpus is judged against the table, not against the row (review
     92b-r3, M1): a pipeline whose semantic key (third anchor) is neither in the script nor in the `kept` of any row of
     this call, and none of whose library functions is a function of a row of the table outside this call, →
     `UNLISTED <row>: <kind> <names of its library functions>`: the run built a pipeline the script lacks and the table
     does not list (a kernel missing from the table, a pipeline of an earlier phase this option set needs, or a variant
     of a listed function that only this row's options build). When one of its library functions belongs to a row
     outside this call the line is `ELSEWHERE <row>: <kind> <names> (listed by <other row>)` (one line per pipeline, as
     for `UNLISTED`: two pipelines of one function print two identical lines), which never changes the
     exit (that row's own call adds it, unless only this row's options build it: `--all` then reports it as `UNLISTED`;
     with `--all` the line cannot occur). Example: row `bloom-dirt` runs `--bloom on`,
     so its raw corpus holds the bloom pipelines that row `bloom` keeps; with both rows in the call they are in the
     `kept` of `bloom` and give no line. An `UNLISTED` line makes the exit 1 only with `--strict`; ticket 92 passes it.
  6. `merged` = the script, then every `kept`, each through `normalize_library(corpus, <label of the script's library>)`
     and folded with `merge` (fourth and fifth anchors). The wrapped modules refuse a corpus by raising `ValueError`
     (review finding 92b/M2): `filter_harvest` for "descriptor references unknown functions" (`filter_pipeline_harvest.py`
     line 95), `merge` for incompatible types, a conflicting labeled descriptor or "incompatible harvest metadata" (a raw
     corpus whose `generator` or `version` differs from the script's, e.g. after an OS update: the committed script holds
     `"generator": "MetalFramework"` and `"version": {"major": 0, "minor": 1, "sub_minor": 0}`), `normalize_library` for
     a library other than the engine metallib or an unknown library reference; reading a raw file that is not JSON raises
     `json.JSONDecodeError`, a `ValueError` too. Every such exception of the row's filter, normalisation or merge, and of
     reading its raw file, is caught and printed as the error line `row <name>: <message>`; the tool then writes nothing
     and ends with `pipelines script: not written (<e> errors)` and exit 6 (a bad harvest). Written to `DIR/merged.json`, then `["jq", "-S", ".",
     DIR/merged.json]` gives the bytes of the new script. Without `--dry-run`, and only when no error line was printed and
     the bytes differ, the tool writes them over `FILE`. It never commits: after a last line `pipelines script: changed (…)` the orchestrator
     commits the file alone with the subject `F17 <ticket id>: pipeline script, targeted update` and rebuilds the
     reference build before the next merge (the smoke tool of ticket 09b calls this command with `--ticket <id>
     --lock held --out <smoke folder>/harvest` and relies on exits 0 and 3 and on that last line; with `--lock held` the
     tool takes no lock and has no process guard, so the caller's own children are never counted).
  7. Output: per row `ADD <row>: <n> pipelines`; last line `pipelines script: changed (+<n> descriptors, total <t>)`,
     `pipelines script: unchanged (total <t>)` or `pipelines script: not written (<e> errors)`; `<t>` is the sum of the
     lengths of the four arrays of `pipeline_descriptors`. Every exit except 2 (usage) ends with exactly one line that
     starts with `pipelines script: `: `changed (…)` or `unchanged (…)` with exit 0, `skipped (ticket <T> has no row)`
     with exit 3 (item 1), `not written (<e> errors)` with exit 1, 4 or 6 (`<e>` = the number of error lines printed).
     The smoke of ticket 09b relays that line unchanged and records `null` when there is none (exit 2).
  Exit: 0 written or unchanged; 1 an error line; 2 usage; 3 no row for the ticket; 4 GPU busy; 6 a failed run, a bad
  harvest or a script not in normal form.
- `audit [--script FILE | --script-manifest FILE] [--shaders DIR]` (no GPU process, no lock; with `--script-manifest`
  the script is the output of `["git", "show", "<commit>:shaders/pipelines.mtl4-json"]`, `<commit>` being the field
  `commit` of the baseline manifest of ticket 01, `build/f17-baseline/MANIFEST.json`): `K` = the names matched by `^kernel void ([a-z0-9_]+)\(`
  in the files `DIR/post_*.metal` (the F17 shader files; the existing `shaders/post.metal` has no underscore and is not
  read) minus the names of `not_pipelines` found in their declared file, `L` = the functions of the table. Each excluded
  name prints `EXCLUDED <name> (<file>, ticket <t>)`; an excluded name that the scan does not find in its declared file is
  the problem line `NO SUCH EXCLUDED KERNEL <name> (<file>)` (the exclusion would hide nothing and must go). Lines: `UNLISTED KERNEL <name> (<file>)` for `K − L`; `NO SUCH KERNEL
  <function> (row <row>)` for `L − K`; `MISSING <row>: <function>` for a listed function with no pipeline in the script
  that references a library function of that name. Last line `audit: <k> kernels, <l> listed, <m> in the script,
  <p> problems`; exit 1 when `p` > 0.
- `lost --new FILE (--old FILE | --old-manifest FILE) [--reverse]` (no GPU process): `--old-manifest` takes the old
  script from git as above. One line `LOST <kind> <names of its library functions>` per pipeline descriptor of the old
  script whose semantic key (third anchor) is not in the new one; last line `lost: <n> of <m> descriptors are missing`;
  exit 1 when `n` > 0. `--reverse` swaps the two scripts (the descriptors the new script added are then "missing" from the
  old one: the control of the gate that uses this command).
- `count --script FILE`: prints `descriptors: total: <t>` (the same number `tools/f16_archive_metrics.py --script` prints;
  ticket 92 uses that tool for the gate, this command only for the tool's own last line).

**Keys of `tools/f17_keys/92b.py`** (`owner` `"92b"`, gate `CHN-7c`, outputs `["report"]`; the rows are read from the table
file at import time through `f17_pipeline_harvest.load_rows()`):

| key | argv | control | evaluator |
|---|---|---|---|
| `archive-base` | `base` | none (`cpu_controls` true) | `evaluate_archive_base` |
| `archive-<row>` (8) | `base + options` | `baseline-archive`: `["--pipeline-archive","build/f17-base/shaders/phosphor-archive.metallib"]` | `evaluate_archive`, `needs` `archive-base` |
| `archive-base@apple9`, `archive-<row>@apple9` (9) | the same + `["--force-family","apple9"]` | the same | the same, `needs` `archive-base@apple9` |

`evaluate_archive_base`: `pipelines.failures == 0` (else `pipeline failures <n>`), then `archive unavailable <u>: no
archive loaded` when `archiveUnavailable` > 0, `post.passes == 0` for the plain key (the object `post` may be absent:
then 0), metrics `requests`, `hits`, `misses`, `unavailable`; evaluator control `one-failure`: the same check on a copy of
the report with `pipelines.failures` 1 must fail. `evaluate_archive` with `B` = the report of the needed base key: fails
with `pipeline failures <n>`; `archive unavailable <u>: no archive loaded` when `archiveUnavailable` > 0 (checked before
the hits, so the reason names the cause); `archive misses <m> (base <b>)` when `archiveMisses > B.archiveMisses`;
`archive hits did not grow (<h>, base <b>)` when `archiveHits <= B.archiveHits`; `chain absent` when `post.passes` is 0.
A request counts as unavailable only when no archive is loaded (anchor `pipe::ArchiveOutcome::Unavailable`): with a loaded
archive each lookup is a hit or a miss, so 0 is the value of every correct run, the control's included. So a pass means: every pipeline the row adds to the base run was
found in the archive the build made from the committed script. A run under the default archive of the binary's build
folder is the main run; the control passes the frozen archive of the baseline build (ticket 01 lists it in its manifest):
it holds no F17 pipeline, so hits cannot grow and the evaluator must fail. No new artefact is built for the control.
The runner of ticket 09a passes the caller's environment plus the two window variables and removes nothing (review
finding 92b/m1; only `add` removes the validation variables, item 4). `MTL_SHADER_VALIDATION` in the environment of the
battery disables the archive (anchor `disabled (incompatible with MTL_SHADER_VALIDATION)`): the environment that runs
gate CHN-7c must not hold it, and when it does the evaluators fail with `archive unavailable <u>: no archive loaded`
instead of a misleading hit count.

**Unverified until the first device use** (each is a stop of the step that meets it): that `--pipeline-sync` and
`--harvest-pipelines` combine and that four frames record every pipeline of a row (the smoke of ticket 07b is the first
use); that a run with `--pipeline-archive` naming the baseline archive ends with exit 0 (the control of ticket 92;
`tools/archive_check.sh` exercises such archives on bench 1 only); that the base run has the same hits and misses from run
to run (ticket 92 runs `archive-base` twice).

## Steps
### Step 1 — Stub, table and tests
- **Do:** Write `tools/f17_pipeline_rows.json` as in Contracts. Write `tools/f17_pipeline_harvest.py` as a stub:
  `load_rows()` returns the parsed file; every command accepts its options, starts no child, writes nothing, prints
  nothing and exits 0; `evaluate_archive_base` and `evaluate_archive` return `{"pass": True}`. Write
  `tools/f17_keys/92b.py` with `KEYS = {}`. Write `tools/test_f17_pipeline_harvest.py` with the fifteen tests of the JSON
  block. Fixture corpora are small dicts the test types in the serializer's shape (`libraries`, `function_descriptors`
  with `library_function_descriptors` and `specialized_function_descriptors`, `pipeline_descriptors` with the four
  arrays): a script of 3 descriptors, a harvest of 3 (two of `post_bloom_down`/`post_bloom_up`, one of `forward_fs`), so
  the sums are `python3 -I -c "print(3+2, 3+3)"` → `5 6`. The fake runner writes the harvest file named after
  `--harvest-pipelines`: for row `bloom-dirt` the fixture harvest plus one pipeline of `post_bloom_composite_dirt` and a
  second pipeline of `post_bloom_down` with one state field changed (a variant the fixture harvest lacks: review 92b-r4,
  B1), for every other row the fixture harvest. The refused harvest is the fixture harvest with `version.minor` 2; the audit fixture is a
  temporary shader folder with `post_common.metal` holding `kernel void post_common_probe(` and `post_new.metal` holding
  `kernel void post_new(`, against a table whose `not_pipelines` names the first. The three row reports of
  `test_92b_archive_key_needs_more_hits_and_no_more_misses_than_the_base_run` (base hits 40, misses 1) give, in the order
  of checks of Contracts, with `>`, with the `>=` mutant and with the compare-with-0 mutant:
  `python3 -I -c "B=(40,1); R={'a':(40,1),'b':(44,2),'c':(44,1)}; f=lambda h,m,gt:('archive misses %d (base %d)'%(m,B[1]) if gt(m) else 'archive hits did not grow (%d, base %d)'%(h,B[0]) if h<=B[0] else 'pass'); print([f(h,m,lambda m:m>B[1]) for h,m in R.values()]); print([f(h,m,lambda m:m>=B[1]) for h,m in R.values()]); print([f(h,m,lambda m:m>0) for h,m in R.values()])"`
  → `['archive hits did not grow (40, base 40)', 'archive misses 2 (base 1)', 'pass']`,
  `['archive misses 1 (base 1)', 'archive misses 2 (base 1)', 'archive misses 1 (base 1)']` and the same third line.
  A test that needs `jq` and finds none prints `SKIP <name>: jq not found` and counts as a
  failure. Last line `OK` or `FAILED <n>`. Register with `f17_add_python(92b stdlib tools/test_f17_pipeline_harvest.py)`
  in `tests/f17/92b.cmake` (ctest `f17_92b_python`).
- **Red:** `{PY} tools/test_f17_pipeline_harvest.py` ends with `FAILED 15`: the stub writes no script, prints no line and
  exits 0 where 1, 3 or 6 is expected; the evaluators pass every typed report; the registry has no key.
- **Green:** after step 3.
- **Stop if:** a test passes against the stub; a test needs the real `shaders/pipelines.mtl4-json` to be written (every
  test works on a copy in a temporary folder).

### Step 2 — `add`, `rows`, `argv-json`
- **Do:** Write the three commands as in Contracts.
- **Green:** the nine tests of `add` and its lock pass (the first nine of the JSON block). `{PY} tools/f17_pipeline_harvest.py add --binary build/f16-reference/phosphor --all
  --dry-run --lock held` is NOT run by the writer (it starts the application).
- **Stop if:** `filter_harvest` or `merge` no longer has the signature of the anchors.

### Step 3 — `audit`, evaluators, keys
- **Do:** Write `audit`, `lost`, `count`, the two evaluators and the key module.
- **Green:** `{PY} tools/test_f17_pipeline_harvest.py` prints `OK` (15 tests). `{PY} tools/f17_pipeline_harvest.py audit`
  on the writer's tree prints one `NO SUCH KERNEL` or `MISSING` line per function whose ticket is not merged yet and exits
  1: expected before the tip, quoted in the report.
- **Stop if:** `validate_spec` of ticket 09a refuses a key field.

### Step 4 — The parser accepts rows and keys
- **Do:** `{PY} tools/f17_pipeline_harvest.py argv-json --out build/f17-args/92b-rows.json`; `{PY} tools/f17_check.py
  plan --only archive-chain --only archive-fixture --only archive-bloom --only archive-bloom-dirt --only archive-dof
  --only archive-motion-blur --only archive-display --only archive-fused --argv-json build/f17-args/92b.json`; `{ARGS}`
  on both files.
- **Green:** eight `ACCEPT harvest-<row>` lines; the plan lists nine keys (the base key through `needs`); 0 refused.
- **Stop if:** an entry is refused (quote the line; an option of ticket 03a excludes the row as written — for example a
  dirt image without the file existing is a run-time matter, a refused combination is a table error to report).

## Done when
ctest `f17_92b_python` passes (`{PY} tools/test_f17_pipeline_harvest.py` → `OK`, 15 tests); the parser accepts the eight
rows and the keys (writer, L1). The first device use is the smoke of ticket 07b; the complete script and the archive gate
are ticket 92.

## Out of scope
Committing the script, the F17 case of the pipeline-script test, the descriptor count and the archive budget (ticket 92).
The call from the smoke tool (ticket 09b, Contracts "The pipeline script": the argv of item 6, exits 0 and 3, the last
line of item 7). The full
harvest script, which stays as it is for a deliberate full regeneration outside this phase. Hitch measurements.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `test_92b_add_keeps_every_descriptor_of_the_script`, failing by value against the stub (the copy of the
  script is unchanged: total 3, expected 5); the script ends with `FAILED 15`.
- Command that proves the ticket is written: `{PY} tools/test_f17_pipeline_harvest.py` printing `OK`, then the plan and
  `{ARGS}` of step 4.
- Why the audit can reach 0 problems at the tip: the compile probe of ticket 05 is excluded by name in `not_pipelines`.
- What may write `shaders/pipelines.mtl4-json` in this phase: only `add`, additively; never `tools/harvest_pipelines.sh`.
- What a green archive key proves: more archive hits than the base run and no more misses, with the archive built from
  the committed script; the control with the baseline archive must fail.
- Stops: a test green against the stub; a changed signature of the two existing modules; a refused row or key.
