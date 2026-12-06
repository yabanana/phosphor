# Closure round (attempt 7): step fragments and the `patch-run` step type (WP BAT contract)

Status: contract, committed first by WP BAT so CTRL / STEPS / MARK can write against it.  The driver (`tools/f16_battery.py`,
`check-manifest`) enforces every rule below; `tools/f16_closure_merge.py` merges the fragments.

## 1. Fragments

Each WP writes two files in `.scratch/f16/closure-a7/steps/`:

- `<WP>.json`: a JSON list of step entries in the manifest step schema of `tools/f16_battery/<brief>.json` (`steps` list): classes
  `step` / `marker` / `manual` (and the other classes of `ENTRY_CLASSES`), types `command`, `f16-run`, `compare-files`, `log-check`,
  `report-check`, `gate`, `clip`, `patch-run`.
- `<WP>.md`: the procedure text.  Every entry's `anchor` (>= 12 characters) must be a substring of this text; name the ticket box the
  step closes (`ticket:line`, as in `open-boxes.txt`).  Do not start a line with `## ` (it would end the procedure text; the merge
  demotes such lines to `#### ` and says so) and do not write a ```` ```json f16-brief ```` fence.

Ids: write `"<WP>.<label>"` (e.g. `"CTRL.09b1-d3"`), directly `"46c.<WP>-<label>"`, or `"<ticket>.<label>"` / `"<stem>.<label>"`
(e.g. TINY's `22.a8r`, STEPS' `a7s.x`: the prefix stays, `46c.TINY-22-a8r`).  The merge rewrites every id to `46c.<WP>-<label>` (a
`.` inside the label becomes `-`) and the references: `out` values `step:<id>` / `marker:<m>:<id>` and `{STEP of <row>.<id>}`
placeholders, own ids first, then ids exactly one other fragment writes.  An id equal to an entry of another manifest file is
refused.  Executor ids are `<row>.46c.<WP>-<label>`.  Files beside the fragments that are not `<WP>.json` + `<WP>.md` pairs (generators,
parts, notes) belong in `.scratch/f16/closure-a7/steps-notes/`: in `steps/` the merge refuses a `.json` not named `<WP>.json` and a
`.md` without its `.json`.

Supersession (bat2): an entry that replaces an existing one names it in `"supersedes": [...]` (the merge applies it to the old files
and drops the field from 46c.json): `"<brief>.<id>"` (an entry: it becomes class `superseded`, `by` = every claiming 46c id),
`"gate:<brief>:<gate id>"` (a gates-map entry; row 17 skips a superseded 43 gate), `"selector:<row>:<key>"` (an f16-run of that row
whose `only` names the key, or a patch-run whose embedded `run` is one: rows.json gets a row exclusion naming the step, so the key has
one judging entry; an exclusion that already existed keeps its reason after ` || `).  A patch never forces a CMake `CACHE` entry
(`tools/f16_patch_build.py` refuses it: the reused slot's CMakeCache.txt would keep it for later patches); set a normal variable.  Re-running the merge
changes nothing once applied; `--check` reports a pending one; dropping a claim later does not restore the old entry.

Shader validation (decision D1, refined 2026-12-06): a `command` that runs the renderer under `MTL_SHADER_VALIDATION=1` always passes
`--no-pipeline-archive`, and `--pipeline-sync` unless the entry declares `"async": true` with `"async_why": "<one line>"` (a run that
asserts counts, compile indices, graph dumps or the engine's own in-frame checks, never images: without `--pipeline-sync` the images
depend on compile timing).  check-manifest refuses: `async` on a run that is not shader-validated or that passes `--pipeline-sync`;
a `compare-files` side `step:<async id>`; any entry text that names an image (`.png` / `.pfm` / `.exr`) under `{STEP of <row>.<async
id>}` or runs an image judge (`cmp`, `image_diff`, `*_compare.py`) in a text naming that folder; an async step comparing images itself.

The closure brief is `.scratch/f16/briefs/46c.md` (generated: header, `## Orchestrator procedure` = the fragments' `.md` texts under
`### <WP>` headings, then an empty-gates f16-brief fence) and the manifest is `tools/f16_battery/46c.json` (generated, with its
`procedure_sha256`).  `46c` is the only `46*` id the driver accepts as a manifest brief (`CLOSURE_BRIEFS`).  Merge:

    python3 -I tools/f16_closure_merge.py            # reads .scratch/f16/closure-a7/steps/*.json + .md, writes 46c.md + 46c.json,
                                                      # applies every `supersedes`, then runs check-manifest; exit 0 only when clean
    python3 -I tools/f16_closure_merge.py --check     # writes nothing: fails when 46c.md / 46c.json are stale or a supersession is pending

## 2. `patch-run`

A patched control binary built by the battery from a recorded patch, then one run with it.

```json
{
  "id": "CTRL.12b-c", "class": "step", "row": 26, "type": "patch-run",
  "anchor": "<text of CTRL.md>", "why": "<one line>",
  "patch": "tools/f16_battery/patches/12b-c.patch",
  "patch_sha256": "<sha256 of the patch file bytes, 64 hex>",
  "base": "root",
  "run": {"type": "f16-run", "only": ["oit-partial-render/over=1"], "out": "own", "expect": "green", "variant": "overflow"},
  "expect": "red",
  "red_exit": [1],
  "red_regex": ["unexpected"]
}
```

Fields:

- `patch` (required): repo-relative path under `tools/f16_battery/patches/`, a `git diff` style patch (`git apply` format, paths
  relative to the repository root).  `patch_sha256` (required): the sha256 of the file; check-manifest and the run refuse a mismatch.
- `base` (required): `"root"` = the battery root's commit (head.txt), or the name of a marker of `markers.json` = that marker's commit.
  The patch must apply to that tree (`git apply --check`, refused otherwise: FAIL, never a red).
- `run` (required): an embedded step spec of type `command` or `f16-run`, with exactly that type's fields (no id / anchor / class /
  row).  An f16-run writes `out: "own"` only (row18 is the root binary's attempt).  Inside `run`, `{ROOT}`, `{B}`, `{BIN}` name the
  PATCH tree (base + patch, its Release build at `build/release`); `{BASE_ROOT}` / `{BASE_BIN}` name the unpatched base tree and
  binary (A/B in one command); `{STEP}`, `{O}`, `{PHASE}`, `{CHECK}`, `{SHA}`, `{STEP of X}`, `{M}`, `{U}`, `{LOCK}` keep their meaning.
  `{DEBUG}` and the marker placeholders `{MB}` `{MBIN}` `{MROOT}` `{MDEBUG}` are refused (no Debug build of a patch tree).  The
  command runs with cwd = the patch tree.  Lock rules are those of the embedded type (a renderer command needs `{LOCK}` etc.).
- `expect` (required): `"green"` = the run must meet its own criterion (command: `expect_exit` and the regexes; f16-run: exit 0);
  `"red"` = the run must NOT meet it, for a stated reason: its exit is in `red_exit` (optional; default f16-run `[1]` = f16_check's
  "unexpected result"; command: any exit outside `expect_exit` except 2, 4, 124, 126, 127 and >= 128) and every `red_regex`
  (optional, re.M over the run's log) matches.  A patch that does not apply, a failed build, a busy GPU, a timeout or a crash is
  never a red.
- `row` / `phase`: as for any step.  Put GPU patch-runs in the row whose evidence they control; timing A/Bs (`tools/f16_costs.py`,
  `tools/f16_band.py`) only in row 24 (check-manifest refuses them elsewhere).

Execution: the plan expands a patch-run into `<row>.<id>.build` (builtin: the patch tree from the cache, else built now) and
`<row>.<id>` (the run).  The patch tree is `<cache>/<key>/root` with `key = <base commit[:12]>-<patch sha256[:12]>` and
`<cache>` = `{PHASE}/build/f16-patch-cache`: a registered detached worktree of the base commit holding the patched files (its
`git status` is the patch's footprint; recorded in the build step's log) and an APFS clone of the build that compiled them; `build.json`
records the base commit, the source key (sha256 of the binary-relevant `git ls-tree` lines, `tools/f16_patch_build.py`), the patch sha256
and the binary sha256 (phosphor, metallib, archive).  A cached tree is reused only when all of these match and the binaries still hash to
the record; a tree of another commit with the same source key and patch (a binary-neutral delta) is cloned instead of built.  Builds run in two persistent build slots (`<cache>/slots/s0`, `s1`: worktrees with
their own f16-reference build) so every patch after the first is an INCREMENTAL Release build: the slot is reset to the base commit
(`git checkout -f`, `git clean` of untracked non-ignored files), the patch applied, `cmake --build -j 4` under
`heavy_lock.py --weight 1`, then the tree and build are cloned (`cp -cR`, clonefile) into the key folder.  A clone at a new path
cannot be built incrementally in place (every compile command embeds the tree's absolute path: `INCLUDES`, `PHOSPHOR_SHADER_FLAGS`,
`PHOSPHOR_RENDERER_SOURCE_DIR`), hence the slots; the patched binary embeds its slot's source path, used only by the Debug hot
reloader.

`python3 -I tools/f16_battery.py prebuild OUT [--manifest DIR] [--markers required|all] [--reuse-markers DIR]` builds every marker of
the selection and every patch tree before the GPU rows (two at a time, heavy_lock weight 1, `-j 4`; one line per job in
`OUT/prebuild.jsonl`, logs in `OUT/prebuild/`); `--reuse-markers build/f16-final-a6` clones an attempt-6 marker tree whose commit is
identical and whose `binary.sha256` still verifies (the copy is re-hashed; `prebuilt.json`).  `run` then finds them: row 1.8 skips a
marker whose `binary.sha256` verifies and `<id>.build` finds the cached tree (it builds in slot s0 only when prebuild did not run).

## 3. Invocations by binary identity; timing last

- A later `run` on the same OUT is allowed on the SAME binary when every path changed between the root's commit (`OUT/heads.jsonl`,
  else `head.txt`) and HEAD is binary-neutral (`tools/f16_patch_build.py` `binary_relevant`: `src`, `shaders`, `cmake`, the CMake
  files, `tests`, `bench`, `assets`, and the C/C++ / CMake build inputs under `tools/` are relevant; `.scratch`, docs and the Python /
  shell tools are not).  `run` then moves the battery root to HEAD (`git checkout --detach`, builds untouched), appends
  `{"head", "from", "paths", "binary_sha256"}` to `OUT/heads.jsonl`, and plans step `0.8 tree delta` (logs every path and re-verifies
  `binary.sha256`; FAIL when the binary changed).  A binary-relevant delta is a usage error (exit 2) naming the paths.  `plan` shows 0.8.
- Row 24 (`--row 24` alone, last): the invocation and its first step `24.pre0` refuse while `heavy_lock.py status` lists any holder
  or waiter (a build holds weight 1, a GPU run weight 2) or `ps` shows ninja / `cmake --build` / clang / metal; the 01a-QUIET gate stays.
