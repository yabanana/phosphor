```json plan-ticket
{
 "id": "01",
 "title": "Gate: frozen identity baselines of the F16 merge commit, native and forced Apple9, with a sha256 manifest",
 "epic": "F17.0",
 "kind": "gate",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "the Python test of the manifest tool becomes the ctest f17_01_python through the helper f17_add_python that 02 adds"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": ["D21"],
 "lane": "foundation",
 "owns": [
  "tools/f17_baseline.py",
  "tools/test_f17_baseline.py",
  "tests/f17/01.cmake"
 ],
 "anchors": [
  {
   "file": ".scratch/f16/issues/01b-frozen-identity-baselines.md",
   "find": "# 01b: Frozen native and forced-Apple9 identity baselines of main 06750122",
   "why": "the F16 ticket this one repeats on the F16 merge commit, with its measured durations and the three files it froze next to the binary"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "return [command_step(\"8.1\", \"f15_check\", [\"env\", f\"TERRAIN_MATERIALS_DIR={TERRAIN_MATERIALS_DIR}\", \"{M}\", \"tools/f15_check.py\", \"--run\", \"--expect\", \"green\",",
   "why": "row 8.1 of the F16 final battery: the f15_check command, its expected exit 1 with the line RED (exit 1), its 6 h timeout"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "\"19\": [Invocation(step_id=\"19.1\", only=capture, family=\"apple9\")],",
   "why": "rows 18 and 19 of the F16 final battery: which keys tools/f16_check.py runs natively and with --family apple9"
  },
  {
   "file": "tools/f16_check.py",
   "find": "with gpu_lock.hold(blocking=bool(getattr(args, \"wait_lock\", False))):",
   "why": "tools/f16_check.py takes the GPU lock itself and waits for it only with --wait-lock"
  },
  {
   "file": "tools/f16_corpus_freeze.sh",
   "find": "# Starts GPU processes: run it under `python3 tools/gpu_lock.py zsh tools/f16_corpus_freeze.sh ...`.",
   "why": "a STALE header line that this ticket does not follow: the checker the script starts takes a non-blocking flock on the same file, so under that wrapper it can never take it (see the three anchors on the corpus lock)"
  },
  {
   "file": "tools/f16_apple9.sh",
   "find": "LOCK=(python3 -I $ROOT/tools/gpu_lock.py)",
   "why": "this script takes the GPU lock for each process itself: it is NOT started through tools/gpu_lock.py"
  },
  {
   "file": "tools/visual_check.sh",
   "find": "echo \"visual check: all benches pass\"",
   "why": "the line that proves a run against frozen references differs in 0 pixels"
  },
  {
   "file": "tools/f16_exact.sh",
   "find": "# usage: f16_exact.sh BUILD_DIR OUTDIR [--sponza FILE]",
   "why": "the five exactness captures (linear PFM, PNG, report) and the EXTRA variable"
  },
  {
   "file": "tools/f16_apple9.sh",
   "find": "# usage: f16_apple9.sh BINARY OUTDIR [--corpus CORPUS]",
   "why": "the six forced-Apple9 scenarios and the corpus rig"
  },
  {
   "file": "tools/f16_corpus_freeze.sh",
   "find": "# usage: f16_corpus_freeze.sh BINARY OUTDIR [--clips DIR] [--clips-ms DIR]",
   "why": "the F13/F14 corpus run on one binary"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "Command:  python3 -I tools/gpu_lock.py CMD ARGS...   runs CMD holding the lock (blocking wait), exit code of CMD",
   "why": "how a script that starts GPU processes is run under the GPU lock"
  },
  {
   "file": "tools/f13_f14_check.py",
   "find": "try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)",
   "why": "corpus lock 1: the F13/F14 checker takes a NON-blocking flock on its --gpu-lock file, whose default is the shared GPU lock file"
  },
  {
   "file": "tools/f16_corpus_freeze.sh",
   "find": "[[ ${F16_HEAVY_LOCK_WEIGHT:-} == 2 ]] && GPULOCK=(--gpu-lock $P/gpu.lock)",
   "why": "corpus lock 2: the script passes a private lock file only under the heavy lock of weight 2; otherwise the checker takes the shared file itself"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "return [command_step(\"9.1\", \"F13/F14 corpus\", [\"zsh\", \"tools/f16_corpus_freeze.sh\", \"{BIN}\", \"{STEP}/f13-f14\"]",
   "why": "corpus lock 3: row 9.1 of the F16 battery starts the script directly, never through tools/gpu_lock.py (the battery lists it among its raw-flock tools)"
  },
  {
   "file": "tools/f16_apple9.sh",
   "find": "# Exit: 0 finished (read the log lines: the verdict is the reader's), 2 usage.",
   "why": "the Apple9 script exits 0 whatever its runs did: its green is read from the lines of steps.txt"
  },
  {
   "file": "tools/visual_check.sh",
   "find": "out_dir=\"$build_dir/visual-check\"",
   "why": "tools/visual_check.sh writes its captures and logs into the build folder it is given: build/f17-base/visual-check is written by every run and is not frozen"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "LOG_INFO(\"GPU family: physical %s, effective %s%s\", context_->physicalFamilyName(), context_->effectiveFamilyName(),",
   "why": "the log line that proves which family a capture ran with"
  }
 ],
 "tests": [
  {
   "id": "test_01_manifest_lists_every_file_sorted",
   "level": "L1",
   "mutant": "do not descend into sub-folders: the fixture with a.png and b/x.pfm yields the paths ['r/a.png'] instead of ['r/a.png', 'r/b/x.pfm']"
  },
  {
   "id": "test_01_empty_file_has_the_known_digest",
   "level": "L1",
   "mutant": "hash the file name instead of the file content: the entry of an empty file no longer has the sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
  },
  {
   "id": "test_01_verify_detects_a_flipped_bit",
   "level": "L1",
   "mutant": "compare only the byte counts: a file with one bit inverted on disk verifies with exit 0 instead of exit 1 and a MISMATCH line"
  },
  {
   "id": "test_01_verify_detects_missing_and_extra",
   "level": "L1",
   "mutant": "check only the files the manifest lists: a new file inside a listed folder is not reported and verify exits 0 instead of 1 with an EXTRA line"
  },
  {
   "id": "test_01_manifest_inside_a_listed_folder_is_not_extra",
   "level": "L1",
   "mutant": "report every unlisted file of a listed folder: with the manifest written into the listed folder r, verify prints 'EXTRA r/MANIFEST.json' and 'EXTRA r/MANIFEST.sha256' and exits 1 instead of '0 extra' and exit 0"
  },
  {
   "id": "test_01_flip_bit_control_fails_on_an_intact_baseline",
   "level": "L1",
   "mutant": "hash the file on disk instead of the modified bytes in --flip-bit mode: the control prints 'control not detected' and exits 0 instead of printing MISMATCH and exiting 1"
  },
  {
   "id": "test_01_manifest_is_deterministic_and_written_once",
   "level": "L1",
   "mutant": "store the modification time of each file: writing the manifest of an identical copy of the folder gives different bytes"
  },
  {
   "id": "test_01_diff_reports_bit_different_captures",
   "level": "L1",
   "mutant": "compare file sizes in diff: two PFM files that differ in one bit are reported as equal and diff exits 0 instead of 1 with a DIFFERENT line"
  }
 ],
 "gates": [
  {
   "id": "CHN-0",
   "level": "L3",
   "metric": "tools/f17_baseline.py verify over the frozen binaries, the two reference folders and the capture folder: the numbers of MISMATCH, MISSING and EXTRA lines. The row re-checks the manifest only; the A/A rerun (0 differing captures) is established once by step 5 before the manifest is written and recorded in the report of this ticket, not re-run by this row",
   "threshold": "0 mismatched, 0 missing, 0 extra (the number of files verified, printed by tools/f17_baseline.py write on the device, is recorded, not judged)",
   "control": "verify --flip-bit: bit 0 of the last byte of the first non-empty .pfm entry of the manifest's files array (sorted by path) is inverted in memory and that entry alone is checked; it must print the single line MISMATCH <path> and exit 1 (exit 0 with 'control not detected' means the manifest check cannot fail)",
   "argv": ["{PY}", "tools/f17_baseline.py", "verify", "--base", "build", "--manifest", "build/f17-baseline/MANIFEST.json"],
   "expect_exit": 0,
   "expect_regex": "^baseline: [0-9]+ files verified, 0 mismatched, 0 missing, 0 extra$",
   "control_argv": ["{PY}", "tools/f17_baseline.py", "verify", "--base", "build", "--manifest", "build/f17-baseline/MANIFEST.json", "--flip-bit"],
   "control_expect_exit": 1,
   "control_expect_regex": "^MISMATCH ",
   "timeout": 600
  }
 ],
 "state": "frozen"
}
```

## Objective
The captures of the F16 merge commit, native and with `--force-family apple9`, are frozen under `build/` with a sha256
manifest that a one-bit change breaks: they are what every later F17 ticket means by "post off = 0 px".

## Contracts

**Who does what.** Step 1 (the manifest tool and its tests) is writer work with a generated brief; steps 2 to 6 are run by
the orchestrator on the device, one GPU process at a time. The ticket owns three files, all of step 1.

**The manifest tool** `tools/f17_baseline.py` (standard library only; exit 2 for a usage error):
  - `write --base DIR --manifest FILE --commit SHA PATH...`: each `PATH` is a file or a folder relative to `DIR`; a folder is
    listed recursively (`os.walk`, links to folders not followed; an empty folder adds no entry). A `PATH` that does not
    exist under `DIR` is a usage error (exit 2, nothing written). `paths` stores each `PATH` after `posixpath.normpath`, in
    the order given. Writes `FILE` as `{"schema": "phos.f17-baseline.v1", "commit", "paths": [...], "files": [{"path",
    "bytes", "sha256"}]}` with `files` sorted by `path` (POSIX separators, relative to `DIR`), never listing `FILE` itself or
    `MANIFEST.sha256`; then writes `MANIFEST.sha256` next to it with the one line `<sha256 of FILE>  MANIFEST.json` (two
    spaces: the format `shasum -a 256 -c` reads). No time and no absolute path is stored. Prints
    `baseline: <n> files listed`. Exits 2 without writing when `FILE` or the `MANIFEST.sha256` beside it exists.
  - `verify --base DIR --manifest FILE [--flip-bit]`: prints `MISMATCH <path>` (bytes or sha256 differ), `MISSING <path>`,
    `EXTRA <path>` (a file inside a listed folder that the manifest does not list; the manifest file itself and the
    `MANIFEST.sha256` beside it are never `EXTRA`, wherever they lie: `write` does not list them and step 6 writes them
    into the listed folder `f17-baseline`), then
    `baseline: <n> files verified, <m> mismatched, <x> missing, <e> extra`; exit 0 only when m, x and e are 0. With
    `--flip-bit` it picks one entry of the manifest's `files` array, in that array's order (sorted by `path`): the first
    entry whose `bytes` is greater than 0 and whose path ends in `.pfm`, else the first entry whose `bytes` is greater than
    0 (an empty file has no last byte and is never picked). It reads that file, inverts bit 0 of its last byte in memory,
    checks that one entry (bytes and sha256) against the modified bytes and prints exactly one line: `MISMATCH <path>`
    (exit 1), or `control not detected` (exit 0) when the modified bytes still match or no entry has `bytes` greater than
    0. It checks no other entry, scans no folder for `MISSING` or `EXTRA` and prints no summary line in this mode; a picked
    file absent on disk prints `MISSING <path>` (exit 1, and the gate's `^MISMATCH ` control regex then fails). It never
    writes to the baseline.
  - `diff LEFT RIGHT --suffix .pfm` (`--suffix` required): compares by sha256 every file of `LEFT` with that suffix against
    the same relative path in `RIGHT`; prints `DIFFERENT <path>`, `ONLY-LEFT <path>`, `ONLY-RIGHT <path>` (files of
    `RIGHT` with the suffix that `LEFT` lacks) and `diff: <n> compared, <d> different, <l> only left, <r> only right`, where
    n counts the files present on both sides (so n = matching + d); exit 0 only when n > 0 and d, l and r are 0. A `LEFT`
    or `RIGHT` that is not a folder is a usage error (exit 2).
  - Exit 2 for a usage error.

**Folders.** `build/f17-base/` holds the four frozen binary files and, beside them, the folder
`build/f17-base/visual-check/`: `tools/visual_check.sh` writes its captures and logs into the build folder it is given
(anchor `out_dir=`), every run of it replaces that folder, and it is neither frozen nor listed in the manifest (the manifest
lists the four files by name, not the folder). After commands 3.1 and 4.1 the orchestrator copies it
(`["cmake", "-E", "copy_directory", "build/f17-base/visual-check", "build/f17-baseline/visual-check-<native|apple9>"]`) so
that the log of each family is kept and listed. `build/reference-f17-base/` and `build/reference-f17-base-apple9/` are the
references of `tools/visual_check.sh`; `build/f17-baseline/` holds every other capture and the manifest.

**Locks (lesson of the F16 closure, 2026-12-06; each rule read in the tool's source on 2026-12-13).** Every GPU command of
this ticket is a correctness run: it takes the GPU lock file of `tools/gpu_lock.py` and is never wrapped in
`tools/heavy_lock.py run --weight 2` (reserved for timing windows). Which command takes the lock how:

| command | lock | started |
|---|---|---|
| `tools/visual_check.sh`, `tools/f16_exact.sh` | none | through `python3 -I tools/gpu_lock.py` (blocking wait) |
| `tools/f16_apple9.sh` | `tools/gpu_lock.py` around each process, itself | directly |
| `tools/f16_check.py` | `gpu_lock.hold` itself; it waits only with `--wait-lock` (fourth anchor) | directly, with `--wait-lock` |
| `tools/f15_check.py` | a non-blocking lock itself; a busy lock is its exit 4 | directly, when no other GPU job is queued |
| `tools/f16_corpus_freeze.sh` (not run since 2026-12-20, D21) | none itself, but the checker it starts (`tools/f13_f14_check.py`) takes a NON-blocking flock on the shared file (anchors "corpus lock 1" and "corpus lock 2") | directly (anchor "corpus lock 3"), when no other GPU job is queued |

A tool of the last four rows that is wrapped in `tools/gpu_lock.py` waits for, or fails on, the lock file its own wrapper
holds. For the corpus script this is certain, not a risk: the wrapper holds the flock, the checker's non-blocking attempt
on the same file fails with `another cooperating Phosphor GPU verification owns the lock`, and the run ends without one
case (review 01-r1, B1). The header line of the script that says "run it under `python3 tools/gpu_lock.py ...`" (fifth
anchor) is stale and is not followed; the F16 battery and the F16 baseline ticket started the script directly. Its lock is
not a waiting one: when the GPU is busy the run ends at once with status 1 and the line `F13/F14 run stopped: another
cooperating Phosphor GPU verification owns the lock` in `build/f17-baseline/f13-corpus.log` (the checker catches the
error, prints it and ends with `return 0 if selected_evidence_complete else 1`; no path of it returns 4, so the retry loop
of the script, which waits only on status 4, does not fire). The orchestrator then renames the
output folder and its log to `f13-corpus.busy-<k>` (the script refuses an output folder that exists; nothing is deleted)
and starts the command again when the GPU is free. The only build of this ticket (step 2) goes through
`tools/f16_build.sh`, which takes one heavy slot (weight 1) itself.

**Files ticket 90b and ticket 95b read (closure request 5a, 2026-12-18; void since 2026-12-20, D21: command 3.3 is not run, no
`f13-corpus` folder exists and neither ticket reads one).** The F13/F14 baseline folder keeps no linear capture (the
corpus script deletes every `.pfm` except the twelve authored probe faces under `probe-inputs/`, PR #33, which no ticket
compares). Ticket 90b compares each `result.json` minus `lighting.volume_oracle` and `cross_check.twin`, the
`volume-oracle/frame-*-view-*.json` files minus `provenance`, and reads `frozen-manifest.json`, which ticket 95b also reads for
its disk term. No step of this ticket deletes, moves or rewrites those files after the run that wrote them.

## Steps

Every command is an argv list run from the root of the phase worktree unless it says "in `<W>`"; each is followed by its
time limit `(limit <s> s)`, a safety bound (rule R10: not a measured threshold), taken from the F16 battery step that runs
the same command (`tools/f16_battery.py`: `DEFAULT_TIMEOUT = 7200` for a step without its own, `TIMEOUT_9_1 = 14400`,
`TIMEOUT_ROW18 = 28800`) or 600 s for a short command (the L2 default of rule R10).

**The F16 merge commit.** It is `9d7b1f5379542b050a30fe293b6f82710169de92` (PR #33), resolved with
`["git", "rev-parse", "9d7b1f53^{commit}"]`; it is on `origin/main` (`["git", "merge-base", "--is-ancestor",
"9d7b1f5379542b050a30fe293b6f82710169de92", "origin/main"]` exits 0). The local branch `main` is stale (it does not contain
this commit, 2026-12-20) and is never used. `<sha>` below means this full sha. `<W>` is the dedicated detached worktree
`<main checkout>/.claude/worktrees/f17-base-9d7b1f53`, where `<main checkout>` is the path of the first `worktree` line of
`["git", "worktree", "list", "--porcelain"]` (the rule `tools/f16_exact.sh` uses to find Sponza); step 2 creates it. The
tools this ticket runs from the phase worktree are byte-identical at `<sha>` and at the phase tip of 2026-12-20
(`["git", "diff", "--stat", "<sha>", "HEAD", "--", "tools/f16_check.py", "tools/f16_battery.py", "tools/f15_check.py",
"tools/visual_check.sh", "tools/f16_exact.sh", "tools/f16_apple9.sh", "tools/f16_corpus_freeze.sh", "tools/f13_f14_check.py",
"tools/gpu_lock.py", "tools/f16_keys", "tools/f16_battery"]` printed nothing); the orchestrator reruns that command before
step 3 and, if it prints a file, runs that tool from `<W>` instead and records it.

Folders written: `build/f17-base/` (the frozen binaries), `build/reference-f17-base/` and
`build/reference-f17-base-apple9/` (references of `tools/visual_check.sh`), `build/f17-baseline/` (every other capture, the
manifest). "The report of this ticket" is the file `.scratch/f17/handoff/F17.0.md` (rule R5b: the gate tickets of an epic
write their measured numbers there). Preconditions the orchestrator checks first: AC power and the display on; the Sponza scene in the main checkout
(`tools/f16_exact.sh` reads it there); [amended 2026-12-20, D21: the reference clips `tools/f16_corpus_freeze.sh` names in
its header, `<main checkout>/build/f13-reference-clips-20261110` and `<main checkout>/build/f15-reference-clips-ms`, were
deleted on 2026-12-18 and are no longer a precondition: command 3.3 is not run]; the CC0 terrain sets at `build/terrain-materials` of the phase worktree,
checked with `["python3", "-I", "tools/fetch_terrain_materials.py", "verify", "build/terrain-materials"]` (limit 600 s),
which prints `terrain materials: OK` and exits 0 (when the folder is absent, `["python3", "-I",
"tools/fetch_terrain_materials.py", "fetch", "build/terrain-materials"]`, limit 600 s, downloads the four owner-approved sets
of its header first). `tools/f15_check.py` resolves the sets from the environment variable `TERRAIN_MATERIALS_DIR`, else
from `build/terrain-materials` of its own tree (`terrain_materials_dir`); command 3.4 passes
`TERRAIN_MATERIALS_DIR=build/terrain-materials`, relative to the phase worktree root, which is its working directory and
that of every engine process it starts (its `capture` passes no `cwd`). The F16 battery's absolute value (row 8.1,
`TERRAIN_MATERIALS_DIR` constant of `tools/f16_battery.py`) names another worktree and is not used. The two variables
`SDL_MAC_BACKGROUND_APP=1` and `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` are in the environment of the process that starts every
command of steps 2 to 5 (owner rule of 2026-12-10: a test window never takes the front); no argv repeats them, and every
tool here passes its environment on to its children. Further preconditions: the approved copy of the Khronos glTF sample models at `build/khronos-corpus` of the phase worktree (the default corpus
folder of `tools/f15_corpus.py`, the one the F16 battery names in `KHRONOS_CORPUS_DIR`; command 4.3 reads its 24 models);
[amended 2026-12-20, D21: the rule "no merge, checkout or edit in the phase worktree while command 3.3 runs" and the
75 GiB of the frozen text fall with command 3.3]; at least 16 GiB free under `build/`: the `f15-check` folder of command
3.4 keeps 15.4 GiB, rounded up by `DISK_F15_CHECK_GIB` in `tools/f16_battery.py`
(`python3 -I -c "import re; print(re.search(r'^DISK_F15_CHECK_GIB = ([0-9]+)', open('tools/f16_battery.py').read(), re.M).group(1))"`
→ `16`); the transient linear captures of command 3.3 are no longer counted, and the other folders of steps 3 to 5 were
not counted by the frozen arithmetic either (the F16 record of the same steps is 37 709 files, the F13/F14 corpus among them).

Durations of the F16 run of the same steps are in the header of the first anchor (for example `f15_check` 6 h 21 min
without a reference cache); the durations of this run are recorded by the orchestrator while running it.

### Step 1 — Manifest tool: stub, tests, then the tool (CPU, writer)
- **Do:** Write `tools/f17_baseline.py` as a stub whose three commands accept their options, print nothing, write nothing
  and exit 0. Write `tools/test_f17_baseline.py` with the eight tests of the JSON block (fixtures are files the test creates
  in a temporary folder; the script runs every test, prints one line `FAIL <name>: <reason>` per failing test and a last
  line `OK` (exit 0) or `FAILED <n>` (exit 1)) and register it in `tests/f17/01.cmake` with
  `f17_add_python(01 stdlib tools/test_f17_baseline.py)` (ctest `f17_01_python`, helper of ticket 02). The fixture of
  `test_01_flip_bit_control_fails_on_an_intact_baseline` holds an empty `r/a.pfm` and a non-empty `r/b.pfm`, and the test
  expects the single output line `MISMATCH r/b.pfm` with exit 1 (an implementation that picks the empty file fails it too).
  Commit the red, then replace the stub by the tool of Contracts.
- **Red:** against the stub `{PY} tools/test_f17_baseline.py` ends with `FAILED 8`: no manifest file is written (three
  tests), `verify` and `diff` exit 0 without a `MISMATCH`, `EXTRA` or `DIFFERENT` line (four tests), and `verify` prints
  no line `baseline: <n> files verified, 0 mismatched, 0 missing, 0 extra` for the manifest inside a listed folder (one
  test).
- **Green:** `{PY} tools/test_f17_baseline.py` prints `OK`. The digest of the empty file in the second test was computed with
  `python3 -c "import hashlib; print(hashlib.sha256(b'').hexdigest())"`.
- **Stop if:** a test can pass only by reading a file of the real `build/` folder; or a test passes against the stub.

### Step 2 — Freeze the binaries (orchestrator)
- **Do:** Create `<W>`: `["git", "worktree", "add", "--detach", "<W>", "9d7b1f5379542b050a30fe293b6f82710169de92"]`
  (limit 600 s); when `<W>` already exists, `["git", "-C", "<W>", "rev-parse", "HEAD"]` (limit 600 s) must print that sha
  and the worktree is reused. In `<W>`: `["python3", "-I", "tools/f16_user_presets.py", "--worktree", "<W>"]` (limit
  600 s; prints `wrote <W>/CMakeUserPresets.json`), then
  `["env", "F16_BUILD_ALLOW_ANY_PRESET=1", "bash", "tools/f16_build.sh", "f16-reference"]` (limit 7200 s, the battery's
  `DEFAULT_TIMEOUT` of its build step 1.4; it takes one heavy-lock slot, configures `<W>/build/f16-reference` when it has
  no `CMakeCache.txt`, builds it, prints `f16_build: log <W>/build/f16-build-logs/f16-reference-<utc>.log` and exits 0; on a
  failure it prints `f16_build: FAILED (exit <rc>)` and the last 40 log lines). Then, from the phase worktree root,
  `["cmake", "-E", "make_directory", "build/f17-base/shaders"]` (limit 600 s) and four copies into `build/f17-base/` with
  `["cmake", "-E", "copy", "<W>/build/f16-reference/<file>", "build/f17-base/<file>"]` (limit 600 s each) for `<file>` = `phosphor`,
  `image_diff`, `shaders/phosphor.metallib`, `shaders/phosphor-archive.metallib` (the binary, the metallib and the archive
  are the three files the F16 baseline froze, first anchor; that a copy starts with these alone is not yet verified: the
  next command verifies it). Start the copy once:
  `["python3", "-I", "tools/gpu_lock.py", "build/f17-base/phosphor", "--frames", "1", "--no-ui", "--offscreen"]` (limit
  600 s).
- **Green:** the last command exits 0 and its last output line is `EXIT 0`. From this step on nothing rebuilds or replaces
  one of the four files of `build/f17-base/`; the sub-folder `build/f17-base/visual-check/` is written by every run of
  `tools/visual_check.sh` and is not part of the frozen set (Contracts, "Folders").
- **Stop if:** `<W>` exists at another commit; the build fails; the copy does not start because it needs a file other than
  the four (report the file; the list is then incomplete).

### Step 3 — Native captures (orchestrator, one GPU process at a time)
- **Do:** Run, in this order:
  1. `["python3", "-I", "tools/gpu_lock.py", "env", "BENCH8_ARGS=--instances 100000", "bash", "tools/visual_check.sh",
     "build/f17-base", "build/reference-f17-base", "--update"]` (limit 7200 s, battery row 4), then the copy of
     `build/f17-base/visual-check` to `build/f17-baseline/visual-check-native` (Contracts, "Folders"; limit 600 s)
  2. `["python3", "-I", "tools/gpu_lock.py", "zsh", "tools/f16_exact.sh", "build/f17-base", "build/f17-baseline/exact"]`
     (limit 7200 s, battery step 7.1)
  3. **Not run (note of 2026-12-20, decision D21: its reference clips were deleted on 2026-12-18; Amendment below).** The
     frozen text of the command follows for the record:
     `["zsh", "tools/f16_corpus_freeze.sh", "build/f17-base/phosphor", "build/f17-baseline/f13-corpus"]` (limit 14400 s,
     `TIMEOUT_9_1`; the F16 runs took 2 h 43 min each, header of the first anchor) — started
     directly, NOT through `tools/gpu_lock.py`: its checker takes the shared lock file itself, without waiting (Contracts,
     "Locks"). "No other GPU job is queued" means: the orchestrator starts no other GPU command until this one ends; a
     foreign holder of the lock is handled by the busy rule of Contracts, "Locks" (the run ends at once, the folder is
     renamed, the command is started again)
  4. `["env", "TERRAIN_MATERIALS_DIR=build/terrain-materials", "uv", "run", "--offline", "--no-project", "--python", "3.13",
     "--with", "mitsuba==3.9.1", "--with", "numpy", "python", "-I", "tools/f15_check.py", "--run", "--expect", "green",
     "--binary", "build/f17-base/phosphor", "--out", "build/f17-baseline/f15-check"]` (limit 28800 s, below; it takes the
     GPU lock itself; its exit 4 is `GPU busy`, handled like the busy rule of command 3). No reference cache: the F16 record
     `build/f16-baseline` was deleted on 2026-12-18 to free disk, so the checker renders its 590 Mitsuba references again
     (6 h 21 min without a cache in the F16 record, header of the first anchor; `tools/f15_check.py` prints `reference cache
     not used` and goes on when a cache is missing). `build/f17-baseline/f15-check` is the reference cache of every later
     f15 run (ticket 90b, leg `f15`; review 01-r4, M1)
  5. `["uv", "run", "--offline", "--no-project", "--python", "3.13", "--with", "mitsuba==3.9.1", "--with", "numpy",
     "python", "-I", "tools/f16_check.py", "--run", "--expect", "green", "--wait-lock", "--binary",
     "build/f17-base/phosphor", "--out", "build/f17-baseline/f16-check"]` followed by one `"--only", "<key>"` pair per key
     of the selection of step 18.1 of the F16 final battery (limit 28800 s, `TIMEOUT_ROW18`; it takes the GPU lock itself).
     The selection is not a list of this ticket: `Battery.partition` of `tools/f16_battery.py` computes it from the F16 key
     registry and the battery manifest folder `tools/f16_battery/` (its partition and exclusions; without them
     `default_partition`: `rest(registry)` plus `DEFAULT_DERIVED_RIG_KEYS`), and the F17 key modules `tools/f17_keys/*.py` hold no key
     of it (both merged modules, `02.py` and `09a.py`, define `KEYS = {}`). It is the `"--only"` pairs of the plan line
     that starts with "18.1 " (565 pairs on 2026-12-20 at phase/f17 00cc8c23), printed by `["python3", "-I", "tools/f16_battery.py", "plan",
     "build/f17-baseline/battery-plan", "--row", "18"]` (limit 600 s; the plan mode writes nothing and creates no folder,
     docstring of the battery; it prints one line per step, `<id> <lock> <argv>`, and a last line `planned: ...`). The
     orchestrator copies the pairs of that line in its order into the argv and records the plan line in the report (third
     anchor: the battery never runs the runner without a selection, and a key folder that is not empty is a usage error of
     the runner, so each output folder is new).
- **Green:** 1, 2 and 5 exit 0 (3 is not run, D21; the frozen text read "1, 2, 3 and 5"); with `--update`, every `bench <n>: ...` line of 1 reads `bench <n>: reference updated`
  and its last line is `visual check: all benches pass` (`tools/visual_check.sh`); the output of 2 has one line `<case> ok ...` for each of its five cases, in this order
  (`${(ok)CASE}` of `tools/f16_exact.sh`): `cornell-clustered-ssr`, `cornell-restir`, `grid-sky`, `manylights-restir`,
  `sponza-d2`. Command 4 is run in mode `--expect green`, and in that mode the F16 merge commit is RED by design: its green
  for this ticket is exit 1 with the last output line `RED (exit 1)` (the expectation of row 8.1 of the F16 final battery,
  second anchor), a stderr without the line `skipping <n> cc0 keys` (the terrain sets were found), and a red set equal to
  the declared one. The red set is the names of the `scenarios` entries of `build/f17-baseline/f15-check/results.json`
  whose `expectation_met` is `false` (the rule of `f15_states` in `tools/f16_battery.py`, row 8.2); the declared set is
  `EXPECTED_RED_F15` of `tools/f16_battery.py` (`["rg", "-n", "^EXPECTED_RED_F15", "tools/f16_battery.py"]` prints one
  line holding `EXPECTED_RED_F15 = ("aniso-narrow-sun", "combo-all-lobes-env")`, from `docs/F15_HANDOFF.md:302`), the set row 8 of the F16 battery accepted
  for the F16 merge commit (header of the first anchor: "row 8 `f15_check` states equal to 01b"). The 01b table itself
  (`build/f16-baseline/f15-check`) was deleted, so no state other than the red set is compared. Command 4's time limit is 8 h (28800 s, the
  timeout of CHN-4d in ticket 90: the 6 h of row 8.1 assumed a reference cache, and the uncached F16 run took 6 h 21 min).
- **Stop if:** a command reports another GPU process or a busy lock while a battery runs (nothing is retried then; outside
  a battery the busy rule of command 3 in Contracts applies), or an output folder already exists; or
  [void since 2026-12-20, D21: command 3 is not run] `build/f17-baseline/f13-corpus.log` holds `source tree changed between
  corpus cases`; or command 4 exits 0 (`GREEN`), exits with a status other than 1 and 4, prints
  `skipping <n> cc0 keys`, or its red set differs from `EXPECTED_RED_F15` (report the names; nothing is accepted locally);
  or the plan command of 3.5 exits non-zero or prints no line starting with `18.1 `.

### Step 4 — Forced-Apple9 captures (orchestrator)
- **Do:** Run, in this order:
  1. `["python3", "-I", "tools/gpu_lock.py", "env", "BENCH8_ARGS=--instances 100000",
     "EXTRA_ARGS=--force-family apple9 --pipeline-sync", "bash", "tools/visual_check.sh", "build/f17-base",
     "build/reference-f17-base-apple9", "--update"]` (limit 7200 s, battery step 11.3), then the copy of
     `build/f17-base/visual-check` to `build/f17-baseline/visual-check-apple9` (limit 600 s)
  2. `["python3", "-I", "tools/gpu_lock.py", "env", "EXTRA=--force-family apple9 --pipeline-sync", "zsh",
     "tools/f16_exact.sh", "build/f17-base", "build/f17-baseline/exact-apple9"]` (limit 7200 s, battery step 11.2)
  3. `["zsh", "tools/f16_apple9.sh", "build/f17-base/phosphor", "build/f17-baseline/apple9", "--corpus",
     "build/khronos-corpus"]` (limit 14400 s: the bound of gate CHN-4c of ticket 90 for the same command, twice the
     battery's 7200 s for the run without `--corpus`; it takes the GPU lock for each process itself). `--corpus` is the folder of the glTF
     models: the script hands it to `f15_corpus.capture_command(binary, corpus, name, folder)`. It is not the output of
     the F13/F14 corpus run of command 3.3 (which is not run, D21)
  4. `["uv", "run", "--offline", "--no-project", "--python", "3.13", "--with", "mitsuba==3.9.1", "--with", "numpy",
     "python", "-I", "tools/f16_check.py", "--run", "--expect", "green", "--wait-lock", "--family", "apple9", "--binary",
     "build/f17-base/phosphor", "--out", "build/f17-baseline/f16-check-apple9"]` followed by the `"--only", "<key>"` pairs
     of step 19.1 (limit 28800 s, `TIMEOUT_ROW18`, which the battery gives every partition step of rows 18 and 19):
     the `"--only"` pairs of the plan line that starts with "19.1 " (501 pairs on 2026-12-20 at phase/f17 00cc8c23), printed by `["python3", "-I",
     "tools/f16_battery.py", "plan", "build/f17-baseline/battery-plan", "--row", "19"]` (limit 600 s; the same partition rule,
     whose default for 19.1 is `capture_rest`, captures only, third anchor; copied and recorded as in command 3.5). The runner writes these key
     folders under `build/f17-baseline/f16-check-apple9/family-apple9/`.
- **Green:** all four exit 0; command 1 prints the lines of command 3.1 (`reference updated` per bench, last line
  `visual check: all benches pass`); command 2 prints one `<case> ok ...` line for each of the five cases of step 3. For command 3 the exit status proves nothing (the script ends with `exit 0` whatever its
  runs did: anchor "the Apple9 script exits 0"); its green is read from `build/f17-baseline/apple9/steps.txt`, which holds
  one line per run of the form `<time> <scenario> <native|apple9> (sv=<0|1>) exit <rc> fallbackDraws <n> validation <n>
  effective <text>` and, for the corpus, `<time> corpus <model> apple9 exit <rc> fallbackDraws <n> validation <n>`:
  the last line ends with ` done`; `["rg", "-c", " exit [1-9]", "build/f17-baseline/apple9/steps.txt"]` and
  `["rg", "-c", " validation [1-9]", "build/f17-baseline/apple9/steps.txt"]` both find nothing (status 1);
  `["rg", "-c", "^[0-9:]+ corpus .* apple9 exit 0 ", "build/f17-baseline/apple9/steps.txt"]` prints the number of models
  (the count of names tools/f15_corpus.py lists, 24 in the F16 record; a different count is copied into the report and explained). The lines `... native vs apple9 ...: <n> px
  differ, max delta <d>` and every non-zero `fallbackDraws` are copied into the report; they are findings to read, not a
  pass condition of a baseline. The family line is the last anchor; its words come from `physicalFamilyName` and
  `effectiveFamilyName` of `src/platform/metal/metal_context.h` (`"apple10"`, `"apple9"` or `"apple7"`) and, when forced,
  the suffix ` (--force-family apple9: Apple10 specialisations off, not an Apple9 emulation)`. For each of the five cases,
  `["rg", "-c", "GPU family: physical apple10, effective apple9 \\(--force-family apple9", "build/f17-baseline/exact-apple9/<case>.log"]`
  prints `1` (limit 600 s). Negative control: `["rg", "-c", "GPU family: physical apple10, effective apple10$",
  "build/f17-baseline/exact/<case>.log"]` prints `1` for the same case; if it does not, the forced run was not forced or the
  machine is not Apple10. The two lines as logged are copied into the report.
- **Stop if:** the effective family of a forced run is not `apple9`, or the physical family is not `apple10` (the M5 this
  baseline is declared for is Apple10); or a plan command of 4.4 exits non-zero or prints no line starting with `19.1 `.

- **Record (closure request 5b):** the wall-clock duration of command 3 (the forced-Apple9 run with `--corpus
  build/khronos-corpus`), in seconds, written into the report of this ticket: from the time of the line `<time> sync=…`
  (the second line of `build/f17-baseline/apple9/steps.txt`; its first line is the binary's hash and carries no time) to
  the time of its last line `<time> done`; the times are `date +%H:%M:%S` without a date, so add 86400 s when the second
  time is earlier than the first. The safety bound of gate CHN-4c (ticket 90, command `leg apple9` of ticket 90b,
  `"timeout": 14400`) may then be lowered to three times that duration (rule R10); a duration above 4800 s
  (`python3 -I -c "print(14400/3)"` → `4800.0`) is reported instead and the bound is left as it is.

### Step 5 — A/A rerun: the baseline reproduces itself (orchestrator)
- **Do:** Run commands 3.1 and 4.1 again without `"--update"`, with the same environment and limits (each run replaces
  `build/f17-base/visual-check`, which is not frozen; nothing is copied this time). Run 3.2 and 4.2 again with the output
  folders `build/f17-baseline-aa/exact` and `build/f17-baseline-aa/exact-apple9` (limits as in steps 3 and 4), then
  `["python3", "-I", "tools/f17_baseline.py", "diff", "build/f17-baseline/exact", "build/f17-baseline-aa/exact",
  "--suffix", ".pfm"]` and the same for `exact-apple9` (limit 600 s each).
- **Green:** both `visual_check.sh` runs print `visual check: all benches pass` (the anchor in `tools/visual_check.sh`); both `diff` runs exit 0
  with `0 different`. The two `diff` lines are recorded in the report of this ticket: they are the only evidence of the A/A
  rerun, because gate CHN-0 re-checks the manifest and does not repeat this step.
- **Stop if:** a capture differs from itself. It is then not an identity baseline: reproduce it three times, record which
  capture and how many pixels, and report before writing the manifest.

### Step 6 — Manifest and its control (orchestrator, CPU)
- **Do:** `["python3", "-I", "tools/f17_baseline.py", "write", "--base", "build", "--manifest",
  "build/f17-baseline/MANIFEST.json", "--commit", "<sha>", "f17-base/phosphor", "f17-base/image_diff",
  "f17-base/shaders/phosphor.metallib", "f17-base/shaders/phosphor-archive.metallib", "reference-f17-base",
  "reference-f17-base-apple9", "f17-baseline"]` (limit 600 s); then the two commands of gate CHN-0; then
  `["shasum", "-a", "256", "-c", "MANIFEST.sha256"]` with `build/f17-baseline` as the working directory (limit 600 s).
  Everything under `build/f17-baseline/` at this moment is listed, logs included (the runs have ended; since D21 no
  `f13-corpus` folder, log or `f13-corpus.busy-<k>` folder exists to list); after this step nothing writes under the listed paths.
  The 600 s of `write` and of gate CHN-0 (one sha256 pass over the listed files each) is an estimate, not a measurement of
  this baseline: the listed bytes are at most the 75 GiB the frozen preconditions reserved (an upper bound kept as written:
  D21 removed the `f13-corpus` folder from the listed paths and lowered the reserve); stdlib sha256 on this machine hashes
  `python3 -I -c "import hashlib,time; b=bytes(range(256))*(1<<22); t=time.perf_counter(); hashlib.sha256(b).hexdigest(); print(1/(time.perf_counter()-t))"`
  → `3.1028148734140863` GiB/s (1 GiB in memory, 2026-12-20), so `python3 -I -c "print(75/3.1028148734140863, 75/600)"` →
  `24.171600001864135 0.125`: about 24 s of hashing, and 600 s holds as long as files are read at 0.125 GiB/s or more. The
  orchestrator records the duration of the first `verify` in the report; rule R10 then allows three times it.
- **Green:** gate CHN-0: `verify` prints `baseline: <n> files verified, 0 mismatched, 0 missing, 0 extra` and exits 0;
  `verify --flip-bit` prints a `MISMATCH` line and exits 1; `shasum` prints `MANIFEST.json: OK`. The number `<n>` and the
  sha256 of `MANIFEST.json` are recorded in the report of this ticket.
- **Stop if:** `verify --flip-bit` exits 0.

### Amendment 2026-12-20 (D21)
The owner chose option B of decision D21 on 2026-12-20. The reference clips that command 3.3 reads by default,
`<main checkout>/build/f13-reference-clips-20261110` and `<main checkout>/build/f15-reference-clips-ms`, were deleted in the
disk cleanup of 2026-12-18 at the owner's request (`["rg", "-n", "reference-clips",
"<main checkout>/.claude/cleanup-2026-12-18.txt"]` prints one line per folder). The steps above are frozen and stay as
written, with dated notes where they change; this section states the effect once:
- Command 3.3 is not run. `build/f17-baseline/` holds no `f13-corpus` folder, no `f13-corpus.log` and no
  `f13-corpus.busy-<k>` folder; the busy rule of Contracts, "Locks", still applies to command 3.4 (exit 4).
- Step 3 is green when commands 1, 2 and 5 exit 0 and command 4 meets its RED expectation; the stop line on
  `source tree changed between corpus cases` cannot fire. The precondition "no merge, checkout or edit while command 3.3
  runs" falls with it.
- Preconditions: the reference clips are not required. Disk: at least 16 GiB free under `build/`, the `f15-check` term
  alone (`python3 -I -c "import re; print(re.search(r'^DISK_F15_CHECK_GIB = ([0-9]+)', open('tools/f16_battery.py').read(), re.M).group(1))"`
  → `16`), in place of the 75 GiB that also covered the transient linear captures of command 3.3.
- Step 6 lists the same paths; `f17-baseline` simply holds no F13/F14 folder. Gate CHN-0 is unchanged.
- The section "Files ticket 90b and ticket 95b read" is void: ticket 90b has no leg `f13` and ticket 95b no `f13 transient`
  term (both amended under D21); gate CHN-4b of ticket 90 is removed and recorded as an open gap.
- The anchors on `tools/f16_corpus_freeze.sh` and `tools/f13_f14_check.py` stay: they document the frozen text and the
  reason the command is not run; the tool list of the `git diff --stat` check before step 3 may keep the two files.
- The ticket keeps the state `frozen`.

## Done when
ctest `f17_01_python` passes: `["ctest", "--test-dir", "build/f16-writer", "-R", "^f17_01_python$"]` (the form of
`conventions.md`, "Commands in tickets"; the writer build is configured and built with `tools/f16_build.sh f16-writer`)
reports it passed, and `{PY} tools/test_f17_baseline.py` prints `OK` (8 tests; writer, L1). Then, orchestrator only, on
the device: steps 2 to 5 green; gate
CHN-0 green with its control failing (step 6). The folder `build/f17-baseline-aa/` and the worktree `<W>` are kept until the
phase is closed.

## Out of scope
Comparing a later commit with these baselines (ticket 90 and the gate ticket of each effect). The pipeline script and the
archive (ticket 92). Timing baselines (ticket 93). Any new capture of an F17 option: at this commit none exists.

## Cold-read answer key
- Files touched by the writer (step 1): the three files of `owns`. Steps 2 to 6 write only under `build/`.
- First red test: `test_01_manifest_lists_every_file_sorted`, failing by value against the stub (no manifest file); the
  script ends with `FAILED 8`.
- Command that proves the writer part: `{PY} tools/test_f17_baseline.py` printing `OK` (ctest `f17_01_python`, run as
  `ctest --test-dir build/f16-writer -R "^f17_01_python$"`).
- The F16 merge commit is `9d7b1f5379542b050a30fe293b6f82710169de92` (on `origin/main`; local `main` is stale), built in the
  worktree `<main checkout>/.claude/worktrees/f17-base-9d7b1f53` that step 2 creates.
- `--flip-bit` picks the first entry of the sorted `files` array that is a non-empty `.pfm` (else the first non-empty file)
  and prints exactly one line.
- Command 3.4 passes `TERRAIN_MATERIALS_DIR=build/terrain-materials`; its expected result is exit 1 with `RED (exit 1)` and
  the red set `EXPECTED_RED_F15` of `tools/f16_battery.py`.
- The `--only` lists of 3.5 and 4.4 come from the plan lines `18.1` and `19.1` of `tools/f16_battery.py plan ... --row 18`
  / `--row 19`, not from `tools/f17_keys/` (empty).
- Locks: `tools/visual_check.sh` and `tools/f16_exact.sh` through `tools/gpu_lock.py`; `tools/f16_apple9.sh`,
  `tools/f16_check.py` (`--wait-lock`) and `tools/f15_check.py` directly (`tools/f16_corpus_freeze.sh`, command 3.3, is not run: D21); nothing under
  `heavy_lock.py --weight 2`.
- `verify` never reports the manifest file or `MANIFEST.sha256` as `EXTRA`.
- `--corpus` of the Apple9 script is the model folder `build/khronos-corpus`; its green is read from `steps.txt`.
- Stops: a test that reads the real `build/`; `<W>` at another commit or a failed build; a copy that needs a fifth file; a
  busy lock during a battery; command 3.4 GREEN, with another exit than 1 or
  4, skipping cc0 keys, or with a red set other than `EXPECTED_RED_F15`; a plan command without its `18.1` / `19.1` line; a
  forced run whose effective family is not `apple9` or whose physical family is not `apple10`; a capture that differs from
  itself; `verify --flip-bit` exiting 0.
