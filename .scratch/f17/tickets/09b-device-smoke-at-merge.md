```json plan-ticket
{
 "id": "09b",
 "title": "Runner: tools/f17_smoke.py, the device smoke at merge; after a green smoke it calls the targeted pipeline-script update of ticket 92b (never the full harvest)",
 "epic": "F17.0",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_09b_python through the helper f17_add_python that 02 adds"
  },
  {
   "id": "00a",
   "why": "it reads a ticket with phase_brief.load_ticket and resolves {APP} with phase_brief.resolve_argv, and the smoke argv lists are the gate machine fields that 00a defines"
  },
  {
   "id": "92b",
   "why": "after a green smoke the tool starts tools/f17_pipeline_harvest.py add, whose options, exit codes and last line are defined there; the unit tests use a fake of it, the first device use needs the real tool"
  }
 ],
 "needs": [],
 "decisions": [
  "D19"
 ],
 "lane": "foundation",
 "owns": [
  "tools/f17_smoke.py",
  "tools/test_f17_smoke.py",
  "tests/f17/09b.cmake"
 ],
 "anchors": [
  {
   "file": "tools/visual_check.sh",
   "find": "MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog \\",
   "why": "the three variables of API plus shader validation; the smoke uses two of them"
  },
  {
   "file": "tools/visual_check.sh",
   "find": "pipeline_failures=$(sed -nE 's/^PIPELINES .*\\| failures ([0-9]+) .*/\\1/p' \"$log\")",
   "why": "how the pipeline summary line of the application log is read"
  },
  {
   "file": "tools/f16_exact.sh",
   "find": "env -u MTL_SHADER_VALIDATION MTL_DEBUG_LAYER=1",
   "why": "an existing run under API validation only: the shader validation variable is removed from the environment"
  },
  {
   "file": "src/main.cpp",
   "find": "std::printf(\"EXIT %d\\n\", result);",
   "why": "the last line the application prints: the exit marker"
  },
  {
   "file": "tools/run_checked.py",
   "find": "def run_checked(command, log, expected=0, required=(), timeout=120, marker=True, env=None, allowed_error_lines=(),",
   "why": "the function that starts the application and checks the exit status and the marker"
  },
  {
   "file": "tools/run_checked.py",
   "find": "'exit_marker': end_marker, 'expected_exit': expected, 'timed_out': timed_out,",
   "why": "the status dict it returns: the smoke reads returncode, exit_marker, passed and failures (verified in the source)"
  },
  {
   "file": "tools/f16_collect.py",
   "find": "def load_allowlist(path=ALLOWLIST_FILE):",
   "why": "the loader of tools/testdata/metal_log_allowlist.txt: one regular expression per non-empty line"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "def hold(blocking=True, poll=None):",
   "why": "the GPU lock the smoke takes, and the only lock it takes"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "def running_gpu_processes(ps_output=None, own_pid=None):",
   "why": "the process-list guard read again before every process, as tools/f16_check.py does"
  },
  {
   "file": "tools/harvest_pipelines.sh",
   "find": "mv \"$tmp/normalised.json\" \"$out\"",
   "why": "the full harvest script REPLACES shaders/pipelines.mtl4-json by what one application run requested: the smoke never starts it (round 0 of this ticket did)"
  },
  {
   "file": "tools/filter_pipeline_harvest.py",
   "find": "A full re-harvest of shaders/pipelines.mtl4-json duplicates entries (the serializer records every pipeline the",
   "why": "the targeted update procedure (filter, merge, normalise) that the committed script is the result of; tools/f17_pipeline_harvest.py of ticket 92b wraps it and the smoke only starts that tool"
  },
  {
   "file": "src/platform/metal/pipeline_cache.cpp",
   "find": "LOG_INFO(\"Pipeline archive miss: %s (%s)\", desc.label.c_str(), reason(error).c_str());",
   "why": "the log line of a pipeline the archive does not hold: the smoke records its label"
  },
  {
   "file": "tools/f13_f14_check.py",
   "find": "# (counted as a miss, compiled, \"failures 0\"), not an error.",
   "why": "the existing practice for a run with the archive on: the miss line is passed to run_checked as an allowed error line (the pattern is on the next line of that file)"
  },
  {
   "file": "tools/run_checked.py",
   "find": "def scrub_allowed_error_lines(text, allowed_error_lines=()):",
   "why": "allowed error lines are full-line expressions (fullmatch) removed from the error scan only; the raw log is kept"
  },
  {
   "file": "src/pipeline/pipeline_registry.cpp",
   "find": "\"PIPELINES requests %u | archive hits %u, misses %u, unavailable %u (miss rate %.1f%%) | \"",
   "why": "the summary line with the archive hit, miss and unavailable counts next to the failures count"
  }
 ],
 "tests": [
  {
   "id": "test_09b_child_environment_is_api_validation_only",
   "level": "L1",
   "mutant": "set the three variables of tools/visual_check.sh: the fake application reports MTL_SHADER_VALIDATION=1 instead of unset"
  },
  {
   "id": "test_09b_missing_exit_marker_fails",
   "level": "L1",
   "mutant": "judge a run by the process status alone: a fake application that exits 0 without printing 'EXIT 0' gives exit 0 instead of 1"
  },
  {
   "id": "test_09b_unlisted_log_line_fails",
   "level": "L1",
   "mutant": "skip the allowlist check: a log holding the line '[WARN] unexpected' gives exit 0 instead of 1 with that line in unmatched_log_lines"
  },
  {
   "id": "test_09b_per_ticket_allowlist_file_is_read",
   "level": "L1",
   "mutant": "load only tools/testdata/metal_log_allowlist.txt: with the fixture file 12.txt holding the pattern of the warning the run still exits 1 instead of 0"
  },
  {
   "id": "test_09b_pipeline_failure_fails",
   "level": "L1",
   "mutant": "do not read the PIPELINES line: a log with '| failures 1 |' gives exit 0 instead of 1 (the line itself is on the allowlist)"
  },
  {
   "id": "test_09b_plan_needs_no_device",
   "level": "L1",
   "mutant": "take the GPU lock in plan mode: with the process list fixture naming a running phosphor the plan exits 4 instead of 0"
  },
  {
   "id": "test_09b_gpu_busy_starts_nothing",
   "level": "L1",
   "mutant": "catch GpuBusy and go on: the fake application writes its marker file instead of the run exiting 4 with no marker file"
  },
  {
   "id": "test_09b_out_placeholder_points_into_the_run_folder",
   "level": "L1",
   "mutant": "pass an empty out to resolve_argv: the fake application receives the element '/report.json' instead of '<DIR>/<gate id>/out/report.json'"
  },
  {
   "id": "test_09b_archive_misses_are_recorded_and_do_not_fail",
   "level": "L1",
   "mutant": "judge a miss as a failure: the fake application in mode 'miss' (two miss lines, 'misses 2', 'failures 0') gives exit 1 instead of exit 0 with archive.missed == ['post_bloom_down', 'post_bloom_up'] in smoke.json"
  },
  {
   "id": "test_09b_gate_expect_regex_is_required_in_the_log",
   "level": "L1",
   "mutant": "do not pass the gate's expect_regex to run_checked: a run whose log lacks the line 'Linear HDR capture 1280x720 frame 0' gives exit 0 instead of 1"
  },
  {
   "id": "test_09b_gate_with_nonzero_expect_exit_is_refused",
   "level": "L1",
   "mutant": "ignore expect_exit of the gate: a level-L2 gate with expect_exit 1 is planned as a run instead of exit 2 with 'gate S-9: a smoke gate expects exit 0'"
  },
  {
   "id": "test_09b_output_path_outside_out_is_refused",
   "level": "L1",
   "mutant": "accept any value of an output option: the argv with '--capture-linear', 'build/f17-smoke/x.pfm' is planned instead of exit 2 with 'gate S-8: --capture-linear must write under {OUT}'"
  },
  {
   "id": "test_09b_green_smoke_starts_the_targeted_update_inside_the_lock",
   "level": "L1",
   "mutant": "start the update after the lock hold is released: the fake update tool records 'lock free' instead of 'lock held' (its argv record must equal add --binary <binary> --ticket 12 --lock held --out <DIR>/harvest)"
  },
  {
   "id": "test_09b_failed_smoke_does_not_update_the_script",
   "level": "L1",
   "mutant": "start the update whatever the runs gave: after a run in mode 'warn' the argv record of the fake update tool exists instead of being absent, and the line 'pipelines script: not updated (smoke failed)' is missing"
  },
  {
   "id": "test_09b_update_status_three_is_skipped_and_any_other_is_exit_6",
   "level": "L1",
   "mutant": "treat every non-zero status of the update tool as a failure: a ticket without a row (status 3) gives exit 6 instead of exit 0 with harvest.status 'skipped' (status 1 must give exit 6 and 'HARVEST FAILED (exit 1)')"
  },
  {
   "id": "test_09b_ticket_without_smoke_is_exit_3",
   "level": "L1",
   "mutant": "treat an empty run list as passed: a ticket with no level-L2 gate argv gives exit 0 and a smoke.json with passed true instead of exit 3 and no file"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
`tools/f17_smoke.py` runs the level-L2 command lines of one merged ticket for a few frames under API validation, checks the
exit marker, the log and the pipeline summary, and, when every run passed, starts the targeted update of the pipeline
script (the tool of ticket 92b), in one hold of the GPU lock. It never starts the full harvest and never writes
`shaders/pipelines.mtl4-json` itself.

## Contracts

**Decision.** D19 (status `owner`): the recommended default is implemented, one short device run per merged integration
ticket. If the owner chooses the alternative (no device run before the battery) this tool is still written and its `run`
mode is first used at the battery; nothing else in the ticket changes.

**Which commands are a ticket's smoke.** The ticket is read with `phase_brief.load_ticket`. Every gate with `"level": "L2"`
and a machine field `argv` (ticket 00a) whose first element is `{APP}` is one smoke run, in the order of the ticket. The
argv must contain `--frames`; without it the run is refused with exit 2 and `gate <id>: a smoke argv needs --frames` (an
application without `--frames` does not end). The argv is resolved with `phase_brief.resolve_argv(argv, builds, out)` with
`out` = `<DIR>/<gate id>/out` (created before the run), so an element `{OUT}/report.json` lands in the folder of its run;
`--binary PATH` overrides the resolved application. Two more refusals, both exit 2 before any process and also in `plan`:
a level-L2 gate whose `expect_exit` is given and is not 0 (`gate <id>: a smoke gate expects exit 0`; no L2 gate
of the tickets expects another status); and an output option whose value does not start with `{OUT}/`
(`gate <id>: <option> must write under {OUT}`), for the options `OUTPUT_OPTIONS = ("--report", "--capture",
"--capture-linear", "--capture-linear-sequence", "--dump-graph", "--frame-trace", "--export-reference",
"--gpu-capture-dir")`, checked on the unresolved argv. Reason: a fixed path such as `build/f17-smoke/34-s1.pfm` is
outside the run folder, so the stale-folder rule below does not cover it and a second smoke of the same ticket writes
over the file of the first (review 09b-r1, m2; every level-L2 gate argv of the tickets writes under `{OUT}/`, the gates MBL-S1 … MBL-S9 of
tickets 34, 35b and 36 included). The smoke runs the gate command only: the negative control of a
level-L2 gate (`control_argv`) runs with the gate's manifest row (ticket 00b), not at merge.

**How validation is enabled.** The child environment is the environment of the tool with `MTL_SHADER_VALIDATION` and
`MTL_SHADER_VALIDATION_REPORT_TO_STDERR` removed and with exactly these two validation variables set: `MTL_DEBUG_LAYER=1`
and `MTL_DEBUG_LAYER_WARNING_MODE=nslog`. That is API validation only. Two more variables are set for every process,
`SDL_MAC_BACKGROUND_APP=1` and `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` (owner rule of 2026-12-10: a test window never takes the
front). `tools/visual_check.sh` (first anchor) sets a third one,
`MTL_SHADER_VALIDATION=1`: the smoke does not, as `tools/f16_exact.sh` does not (third anchor), because the pipeline archive
refuses lookups under shader validation and D19 asks for API validation.

**How one run is judged.** The command is started with `run_checked(command, log, expected=0, required=<[expect_regex]
when the gate has one, else ()>, env=child_env, allowed_error_lines=(MISS_LINE,), timeout=<the gate's "timeout">)` (fifth anchor; conventions rule R10 gives every
smoke gate `"timeout": 600` unless its ticket states a longer bound; `--timeout SECONDS` overrides it); the log is `<out>/<gate id>/log.txt`. `required` makes the smoke judge the gate as its metric says: several
level-L2 gates carry an `expect_regex` (for example CHN-S4 of ticket 08b: `Linear HDR capture 1280x720 frame 0`), and
`run_checked` searches each required expression in the log with `re.M`. The run passes when all of these hold:
1. `run_checked` reports `passed` true (the keys of its status dict are at the sixth anchor): process status 0, the last
   line that matches `^EXIT (\d+)$` is `EXIT 0` (fourth anchor), no time-out, every required expression found, none of
   its own error patterns in the log
   (`failed assertion`, `[ERROR]`, `| FAIL`, `GPU timeout`, `command buffers failed`, a validation error, `error:`);
2. every non-blank log line matches (`search`) at least one pattern of the allowlist. The allowlist is the patterns of
   `tools/testdata/metal_log_allowlist.txt`, loaded with `f16_collect.load_allowlist()` (seventh anchor), followed by the
   non-empty lines of every file `tools/f17_log_allowlist/*.txt` in name order (one file per ticket, named
   `<ticket id>.txt`, owned by that ticket: rule M4). The folder may be absent;
3. the log holds at least one line that matches `^PIPELINES .*\| failures ([0-9]+) ` (the expression of the second anchor)
   and the number is 0 in each.

**How the GPU lock is taken (lesson of the F16 closure, 2026-12-06).** A correctness run takes `tools/gpu_lock.py` and
nothing heavier; `tools/heavy_lock.py run --weight 2` is reserved for timing windows (weight 2 has strict priority over the
builds and starved them for more than an hour). `run` therefore wraps every process it starts in one
`with gpu_lock.hold(blocking=<--wait-lock given>):` (eighth anchor) and takes no other lock. Without `--wait-lock` a busy
GPU raises `GpuBusy` → exit 4 before any process starts; with it the tool waits (a non-blocking attempt never wins against
the blocking waiters of `tools/gpu_lock.py CMD`, measured in F16). Before every process it also calls
`gpu_lock.running_gpu_processes()` (ninth anchor) and exits 4 with `refusing to start <gate id>: other GPU jobs are
running: ...` when the list is not empty. The orchestrator starts the tool directly:
`["python3", "-I", "tools/f17_smoke.py", "run", "--ticket", "<ticket id>", "--wait-lock"]`, never through `heavy_lock.py`
and never through `gpu_lock.py` (the tool would then wait for the lock file its own wrapper holds). The smoke is never
started while a battery runs.

**The pipeline script: targeted update only (review 09b-r1, B1; decision D19; the F16 closure rule).** Round 0 of this
ticket started `tools/harvest_pipelines.sh` after a green smoke. That script makes ONE application run and then replaces
`shaders/pipelines.mtl4-json` by what that run requested (anchor `mv "$tmp/normalised.json" "$out"`). The committed
script is not such a file: it is a merge of targeted harvests (`tools/filter_pipeline_harvest.py`, anchor, then
`tools/merge_pipeline_harvests.py`, then `jq -S`), and the plan of the F16 closure states the rule: "never
`tools/harvest_pipelines.sh` (a full re-harvest overwrites the script and drops every F15/F16 targeted entry)"
(`.scratch/f16/closure-a7/plan.md`, item 2). So the smoke starts no harvest script and passes no `--harvest-pipelines`
option itself. D19 still asks that the script is regenerated in the same run (the unit test `pipelines script` of a
ticket that adds a pipeline is red until then), so the smoke hands that to the one tool that may write the file, the
additive update of ticket 92b:
- when every run passed, and still inside the lock hold, the smoke starts once `[sys.executable, "-I",
  "tools/f17_pipeline_harvest.py", "add", "--binary", <the resolved binary>, "--ticket", <ticket id>, "--lock", "held",
  "--out", "<DIR>/harvest"]` through one injectable function `tool_runner(argv) -> (exit, output)` (the option
  `--harvest-tool PATH` replaces the script path; the unit tests pass a fake). `--lock held` tells that tool to take no
  lock: the smoke holds it, and a holder never acquires again. Its output goes to `DIR/harvest.log`;
- its last output line that starts with `pipelines script: ` is printed unchanged (ticket 92b, item 7 of `add`:
  `changed (+<n> descriptors, total <t>)` or `unchanged (total <t>)` with status 0, `skipped (ticket <T> has no row)` with
  status 3, `not written (<e> errors)` with status 1, 4 or 6); with status 2 (usage) the tool prints no such line, so
  `harvest.line` is `null` and only `HARVEST FAILED (exit 2)` is printed;
- status 0 → `harvest.status` `"done"`; status 3 (the ticket has no row in the table of ticket 92b: it adds no pipeline)
  → `"skipped"`, and the smoke still passes; any other status → `"failed"`, the line `HARVEST FAILED (exit <n>)` and
  exit 6 (the runs passed, the script did not get the pipelines: the merge is not smoke-clean);
- when a run failed the tool is not started: `pipelines script: not updated (smoke failed)`, `harvest.status`
  `"not-run"`. With the option `--no-harvest` likewise: `pipelines script: not updated (--no-harvest)` (a second smoke of
  a ticket whose update is already committed, and the smokes the battery of ticket 95 repeats).
Neither tool commits. When the relayed line says `changed`, the working tree holds a modified
`shaders/pipelines.mtl4-json`; the orchestrator commits it on the phase branch before the next merge and rebuilds, and
the next build makes its archive from it (the file is owned by ticket 92; ticket 92b states the subject of that commit, `F17 <ticket id>: pipeline script,
targeted update`).

**Archive misses do not fail a smoke run.** A smoke run uses the pipeline archive of the build it starts (API validation
only: the archive refuses lookups under shader validation), and that archive was built BEFORE the update above: the
pipelines a ticket adds are absent from it by construction. A pipeline the archive does not hold is compiled at run time
and logged as `[INFO] [<time>] <file>:<line>: Pipeline archive miss: <label> (Failed with error: <Metal's text>)` (anchor
in `src/platform/metal/pipeline_cache.cpp`). The allowlist admits it (an `[INFO]` line), but the log rule of
`run_checked` does not: for an expected exit 0 it fails a log that holds `error:` at a word boundary, and the reason of
a miss quotes exactly that. Without a provision the smoke of every ticket that adds a pipeline would fail. The smoke
therefore passes one allowed error line, as `tools/f13_f14_check.py` does for its runs with the archive on (anchor):
`MISS_LINE = r"\[INFO\] \[[^\]]+\] \S+/pipeline_cache\.cpp:\d+: Pipeline archive miss: .+ \(Failed with error: .*"`
(one line in the code; a full-line expression, removed from the error scan only: anchor in `tools/run_checked.py`). Any
other line with `error:` still fails the run. Condition 3 above (`failures 0`) is what proves that Metal could build the
new pipelines — the defect D19 is about. The summary line counts the misses (`PIPELINES requests <n> | archive hits <h>,
misses <m>, unavailable <u> (miss rate ...) | ... | failures <f> | ...`, anchor in `src/pipeline/pipeline_registry.cpp`).
For each run the tool records `"archive": {"hits": h, "misses": m, "unavailable": u, "missed": [...]}`: the three numbers
of the LAST `PIPELINES` line of the log, read with `archive hits ([0-9]+), misses ([0-9]+), unavailable ([0-9]+)`, and
`missed` = the sorted, de-duplicated labels, a label being the text between `Pipeline archive miss: ` and ` (Failed with
error: ` of a line that matches `MISS_LINE`. A run whose `PIPELINES` line does not match that expression gets `"archive":
null`. The field is a record for the orchestrator and for the inventory of ticket 92 (which command lines requested
pipelines the archive of that day lacked); nothing judges it.

**Modes and results.**
- `{PY} tools/f17_smoke.py plan --ticket ID [--phase f17] [--binary PATH] [--argv-json FILE]`: prints `RUN <gate id> <JSON
  list>` per run and one line `ENV MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog`. Starts no process, takes no
  lock, needs no binary. `--argv-json FILE` writes `{"entries": [{"id": "<gate id>", "argv": [...]}]}`
  for the launch-argument checker of ticket 09c, `argv` without the binary; it creates the missing parent folders of `FILE`
  (`os.makedirs(os.path.dirname(os.path.abspath(FILE)), exist_ok=True)`: tickets 13, 14 and 52 write into
  `build/f17-args/`, which no build step creates) and no other folder.
- `{PY} tools/f17_smoke.py run --ticket ID [--phase f17] [--binary PATH] [--out DIR] [--timeout SECONDS] [--wait-lock]
  [--allowlist-dir DIR] [--no-harvest] [--harvest-tool PATH]`: default `DIR` is
  `build/<phase>-smoke/<ticket id>`; when it exists and is not empty it is renamed to `DIR.stale-<k>` (the smallest `k` ≥ 1
  not in use; nothing is deleted), the rule of `tools/f17_check.py`. Writes `DIR/smoke.json`:
  `{"schema": "phos.phase-smoke.v1", "ticket", "commit", "binary_sha256", "runs": [{"gate", "argv", "returncode",
  "exit_marker", "passed", "failures", "unmatched_log_lines", "pipeline_failures", "archive"}], "harvest": {"status",
  "exit", "line"}, "passed"}`; `commit` is `git rev-parse HEAD`; `binary_sha256` is the sha256 of the resolved binary
  file, computed by the tool with `hashlib` (the field of the same name that `run_checked` fills is set only for a file
  named `phosphor`, so it is not copied); `unmatched_log_lines` holds at most the first 20 lines; `harvest.exit` and
  `harvest.line` are `null` when the update tool was not started; `passed` is true only when every run passed and
  `harvest.status` is not `"failed"`. Prints one line per run `<pass|FAIL> <gate id>`, then the `pipelines script:` line
  (and `HARVEST FAILED (exit <n>)` when it applies), then `SMOKE PASS` or `SMOKE FAIL`.
- Exit codes: 0 every run passed and the update is done, skipped or switched off; 1 a run failed; 2 usage or refused
  argv; 3 the ticket declares no smoke run (nothing is written, no tool is started); 4 GPU busy; 6 every run passed and
  the update tool ended with a status other than 0 or 3.

**Unit tests never touch the device.** They set `F16_GPU_LOCK_FILE` to a file in a temporary folder and
`F16_GPU_LOCK_PS_FILE` to a file they write (empty: free; one line `999999 1 phosphor`: busy), and they remove
`F16_HEAVY_LOCK_WEIGHT` and `F16_HEAVY_LOCK_HOLDER` from the environment of the tool and of every child they start
(`os.environ.pop("F16_HEAVY_LOCK_WEIGHT", None)` and the same for the holder, inside a patched copy of `os.environ` in the
test's set-up, as `tools/test_f16_check.py` does in `class Runs(Env)` and `tools/test_f16_band.py` does in `child_env`).
Reason (review 09b-r2, m1): `gpu_lock.hold` opens no lock file when `F16_HEAVY_LOCK_WEIGHT=2` is set (`if not
under_heavy_lock(): handle = open(lock_path(), "a+")` in `tools/gpu_lock.py`), so a ctest run inside a weight-2 hold would
make the fake update tool record `lock free` and fail the update test with a correct tool. The fake application is an
executable Python script the test writes into the temporary folder and passes as `--binary`. It creates a marker file, prints
`[INFO] env MTL_DEBUG_LAYER=<value or unset> MTL_SHADER_VALIDATION=<value or unset>`, then, selected by the environment
variable `FAKE_APP_MODE`: `ok` prints `PIPELINES requests 3 | archive hits 3, misses 0, unavailable 0 (miss rate 0.0%) |
failures 0 | fake` and `EXIT 0`; `warn` adds the line `[WARN] unexpected` before them; `pipeline` prints `| failures 1 |`
in the summary line; `nomarker` omits `EXIT 0`; `miss` prints, in the real form,
`[INFO] [2026-12-13 10:00:00] src/platform/metal/pipeline_cache.cpp:595: Pipeline archive miss: post_bloom_up (Failed with
error: Failed to find compute function post_bloom_up)` (one line), the same line for `post_bloom_down`, the first of the
two a second time, and the summary line with `archive hits 1, misses 2, unavailable 0` and `failures 0`. The `miss` test
also runs the mode `othererror`, which prints the line `[INFO] shader error: x` instead of the miss lines: that run must
fail (the allowed line is the miss line, not every line with `error:`). It always exits 0. Fixture tickets are written into the
temporary folder. The fake update tool is a second Python script the test writes and passes as `--harvest-tool`: it
writes its arguments as a JSON list into the file named by the environment variable `FAKE_HARVEST_RECORD`, tries
`fcntl.flock(<F16_GPU_LOCK_FILE>, LOCK_EX | LOCK_NB)` on its own descriptor and appends `lock held` (the attempt raised)
or `lock free` to that record, prints the line given by `FAKE_HARVEST_LINE` and exits with the status given by
`FAKE_HARVEST_EXIT`. The lines the tests give it are forms of ticket 92b: `pipelines script: changed (+2 descriptors,
total 5)` with status 0, `pipelines script: skipped (ticket 12 has no row)` with status 3 and `pipelines script: not
written (1 errors)` with status 1. Every test of `run` that is not one of the three update tests passes `--no-harvest`. No test starts
`tools/harvest_pipelines.sh` or the real `tools/f17_pipeline_harvest.py`, and none writes under the real `shaders/`
folder.

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/f17_smoke.py` as a stub whose `main(argv)` accepts the two modes and every option of Contracts,
  prints nothing, starts nothing, writes nothing and returns 0. Write `tools/test_f17_smoke.py` with the sixteen tests of the
  JSON block as described in Contracts; every test asserts a printed line, a file or a non-zero exit. The script runs every
  test, prints one line `FAIL <name>: <reason>` per failing test and a last line `OK` (exit 0) or `FAILED <n>` (exit 1).
  Register it in `tests/f17/09b.cmake` with `f17_add_python(09b stdlib tools/test_f17_smoke.py)` (ctest `f17_09b_python`).
- **Red:** `{PY} tools/test_f17_smoke.py` ends with `FAILED 16`: the stub writes no `smoke.json` and no `RUN` line,
  starts no fake application and no fake update tool (no marker file, no environment line, no argv record), prints no
  `pipelines script:` line and exits 0 where the tests expect 1, 2, 3, 4 or 6.
- **Green:** after steps 2 to 5 it prints `OK`.
- **Stop if:** a test starts `tools/harvest_pipelines.sh` or the real update tool, or writes under the real `shaders/`
  folder; or a test passes against the stub.

### Step 2 — Plan mode
- **Do:** Write the selection of the smoke runs with its three refusals (`--frames`, `expect_exit`, output paths), the
  child environment and `plan`.
- **Green:** `test_09b_plan_needs_no_device`, `test_09b_ticket_without_smoke_is_exit_3`,
  `test_09b_gate_with_nonzero_expect_exit_is_refused` and `test_09b_output_path_outside_out_is_refused` pass
  (`FAILED 12`).
- **Stop if:** `phase_brief.resolve_argv` does not resolve `{APP}` to one element (the interface of ticket 00a changed).

### Step 3 — One run, its three checks and the result file
- **Do:** Add `run` without the lock: the run of each command with the gate's `expect_regex`, the allowlist check, the
  pipeline summary check and `smoke.json`.
- **Green:** the seven tests `child_environment`, `missing_exit_marker`, `unlisted_log_line`, `per_ticket_allowlist_file`,
  `pipeline_failure`, `out_placeholder` and `gate_expect_regex` pass (`FAILED 5`).
- **Stop if:** the status dict of `run_checked` has no key `passed` or no key `exit_marker` (report the keys it has).

### Step 4 — Lock, stale folder and the archive record
- **Do:** Add the lock hold, the process guard, the stale-folder rule, the allowed miss line and the `archive` field of
  each run.
- **Green:** `test_09b_gpu_busy_starts_nothing` and `test_09b_archive_misses_are_recorded_and_do_not_fail` pass
  (`FAILED 3`).
- **Stop if:** `gpu_lock.hold(blocking=False)` blocks instead of raising when the process list fixture names a running
  application.

### Step 5 — The targeted update after a green smoke
- **Do:** Add the call of the update tool inside the lock hold, `--no-harvest`, `--harvest-tool`, the `harvest` field,
  the relayed line and exit 6, as in Contracts.
- **Green:** `{PY} tools/test_f17_smoke.py` prints `OK`.
- **Stop if:** the options, the exit codes or the last line of `add` in the text of ticket 92b on the phase branch
  (`git show phase/f17:.scratch/f17/tickets/92b-targeted-pipeline-harvest.md`) differ from the ones quoted in Contracts
  (`--binary`, `--ticket`, `--lock held`, `--out`; 0 and 3; a last line that starts with `pipelines script: `): report
  both, the interface is that ticket's.

## Done when
ctest `f17_09b_python` passes (`{PY} tools/test_f17_smoke.py` → `OK`, 16 tests; writer, L1). The first device use is not
part of this ticket: it is the merge of the first ticket that declares a level-L2 gate argv, started by the orchestrator
with the command of Contracts.

## Out of scope
The content of `shaders/pipelines.mtl4-json`, the targeted harvest itself, its row table and its tool (ticket 92b); the
commit of an updated script (orchestrator; file owned by ticket 92). Judging whether the archive serves a row (the archive
keys of ticket 92b, gate CHN-7). The
level-L3 gates (the manifest of ticket 00b and ticket 95). Shader validation runs. Any retry of a failed run.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `test_09b_child_environment_is_api_validation_only`, which fails by value against the stub (no
  environment line, because no process was started); the script ends with `FAILED 16`.
- Pipeline script: the smoke never writes it and never starts the full harvest; after a green smoke it starts
  `tools/f17_pipeline_harvest.py add --binary ... --ticket <id> --lock held --out <DIR>/harvest` (ticket 92b) inside its
  lock hold; status 3 = no row, skipped; another non-zero status = exit 6. An archive miss does not fail a run.
- Command that proves the ticket is written: `{PY} tools/test_f17_smoke.py` printing `OK` (ctest `f17_09b_python`).
- Lock: `gpu_lock.hold` only, blocking with `--wait-lock`; never `heavy_lock.py`.
- Stops: a test that starts a harvest script or writes under `shaders/`; `{APP}` not resolved to one element; a status
  dict without `passed` or `exit_marker`; a non-blocking lock that blocks; an `add` interface that differs from ticket 92b.
