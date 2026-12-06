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

Ids: write `"<WP>.<label>"` (e.g. `"CTRL.09b1-d3"`) or directly `"46c.<WP>-<label>"`.  The merge rewrites every id to
`46c.<WP>-<label>` (a `.` inside the label becomes `-`) and rewrites the references inside the same fragment: `out` values
`step:<id>` / `marker:<m>:<id>` and `{STEP of <row>.<id>}` placeholders.  Executor ids are `<row>.46c.<WP>-<label>`.

The closure brief is `.scratch/f16/briefs/46c.md` (generated: header, `## Orchestrator procedure` = the fragments' `.md` texts under
`### <WP>` headings, then an empty-gates f16-brief fence) and the manifest is `tools/f16_battery/46c.json` (generated, with its
`procedure_sha256`).  `46c` is the only `46*` id the driver accepts as a manifest brief (`CLOSURE_BRIEFS`).  Merge:

    python3 -I tools/f16_closure_merge.py            # reads .scratch/f16/closure-a7/steps/*.json + .md, writes 46c.md + 46c.json,
                                                      # then runs check-manifest; exit 0 only when check-manifest is clean
    python3 -I tools/f16_closure_merge.py --check     # writes nothing: fails when 46c.md / 46c.json are stale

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
`<row>.<id>` (the run).  The patch tree is `<cache>/<key>/root` with `key = <base tree hash[:12]>-<patch sha256[:12]>` and
`<cache>` = `{PHASE}/build/f16-patch-cache`: a registered detached worktree of the base commit holding the patched files (its
`git diff` is the patch; recorded in the build step's log) and an APFS clone of the build that compiled them; `build.json` records the
base commit, tree, patch sha256 and the binary sha256 (phosphor, metallib, archive).  A cached tree is reused only when all of these
match and the binaries still hash to the record.  Builds run in two persistent build slots (`<cache>/slots/s0`, `s1`: worktrees with
their own f16-reference build) so every patch after the first is an INCREMENTAL Release build: the slot is reset to the base commit
(`git checkout -f`, `git clean` of untracked non-ignored files), the patch applied, `cmake --build -j 4` under
`heavy_lock.py --weight 1`, then the tree and build are cloned (`cp -cR`, clonefile) into the key folder.  A clone at a new path
cannot be built incrementally in place (every compile command embeds the tree's absolute path: `INCLUDES`, `PHOSPHOR_SHADER_FLAGS`,
`PHOSPHOR_RENDERER_SOURCE_DIR`), hence the slots; the patched binary embeds its slot's source path, used only by the Debug hot
reloader.

`python3 -I tools/f16_battery.py prebuild OUT [--manifest DIR] [--reuse-markers DIR]` builds every patch tree and every marker of the
plan before the GPU rows (two at a time, heavy_lock weight 1); `run` then finds them in the cache.
