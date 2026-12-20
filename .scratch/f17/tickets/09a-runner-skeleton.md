```json plan-ticket
{
 "id": "09a",
 "title": "Runner skeleton: tools/f17_check.py with plan, run, evaluate and control modes, capture readers and a result that records the controls",
 "epic": "F17.0",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "it loads the keys through f17_registry.load of ticket 02, and its Python test becomes a ctest through the helper f17_add_python that 02 adds"
  }
 ],
 "needs": [],
 "decisions": [
  "D20"
 ],
 "lane": "foundation",
 "owns": [
  "tools/f17_check.py",
  "tools/test_f17_check.py",
  "tools/f17_keys/09a.py",
  "tests/f17/09a.cmake"
 ],
 "anchors": [
  {
   "file": "tools/f16_check.py",
   "find": "REQUIRED_FIELDS = (\"gate\", \"kind\", \"owner\", \"threshold\", \"controls\", \"scene\", \"gated\")",
   "why": "the fields every F16 key carries; the F17 key format is derived from it (and drops kind, scene, gated and threshold)"
  },
  {
   "file": "tools/f16_check.py",
   "find": "    return evaluator(context, name, spec, folder)",
   "why": "the F16 evaluator call whose signature is kept"
  },
  {
   "file": "tools/f16_check.py",
   "find": "EXIT_OK, EXIT_UNEXPECTED, EXIT_USAGE, EXIT_NON_DISCRIMINATING, EXIT_GPU_BUSY, EXIT_INTERNAL, EXIT_CAPTURE_FAILED = range(7)",
   "why": "the exit codes of the F16 runner, kept with the same meaning"
  },
  {
   "file": "tools/f16_check.py",
   "find": "with gpu_lock.hold(blocking=bool(getattr(args, \"wait_lock\", False))):",
   "why": "how the F16 runner takes the GPU lock once around all captures, blocking only with --wait-lock"
  },
  {
   "file": "tools/f16_check.py",
   "find": "raise GpuBusy(f\"refusing to start {n}: other GPU jobs are running:",
   "why": "the second guard of the F16 runner: the process list is read again before every process"
  },
  {
   "file": "tools/f16_check.py",
   "find": "def replace_options(command, tokens):",
   "why": "the replace rule for extra tokens that apply_control copies: an option already in the command has its values replaced"
  },
  {
   "file": "tools/f16_keys/15a.py",
   "find": "def lit2_pair(context, name, spec, folder):",
   "why": "one real evaluator: what it reads, what it returns, how it reports its control"
  },
  {
   "file": "tools/run_checked.py",
   "find": "def run_checked(command, log, expected=0, required=(), timeout=120, marker=True, env=None, allowed_error_lines=(),",
   "why": "the one function that starts an application process and checks its exit status and its EXIT marker"
  },
  {
   "file": "tools/run_checked.py",
   "find": "'passed': not reasons, 'failures': reasons}",
   "why": "the status dict run_checked returns: the runner reads the keys passed and failures"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "def running_gpu_processes(ps_output=None, own_pid=None):",
   "why": "the process-list guard the runner calls before every process"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "Test-only variables: F16_GPU_LOCK_PS_FILE",
   "why": "the two variables that let a unit test take the lock without the real lock file and process list"
  },
  {
   "file": "src/renderer/offline_reference.cpp",
   "find": "out<<\"PF\\n\"<<w<<' '<<h<<\"\\n-1.0\\n\";",
   "why": "the header of the linear capture file the reader parses"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "captureThisFrame_ = capture_ && lastFrame && !captured_;",
   "why": "which frame --capture records: the last frame of the run (open item G14)"
  },
  {
   "file": "src/platform/metal/linear_capture.cpp",
   "find": "<< \"frame-\"",
   "why": "the file names of a linear sequence: frame-<six digits>.pfm, one per frame whose index is a multiple of --capture-every"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "Choose single linear capture or linear sequence",
   "why": "the parser refuses --capture-linear together with --capture-linear-sequence: one key cannot hold both output kinds"
  },
  {
   "file": "tools/f16_check.py",
   "find": "sys.path.insert(0, str(REPO / \"tools\"))",
   "why": "the F16 runner puts tools/ on sys.path before it loads key modules: under python3 -I the script folder is not on the path"
  },
  {
   "file": "tools/f16_check.py",
   "find": "# That single line is allowed in a capture that requests the burst; any other archive miss still fails the capture.",
   "why": "the F16 policy for archive-miss lines in a capture (one line allowed, any other miss fails it): this runner allows every miss line instead and counts them"
  },
  {
   "file": "tools/run_checked.py",
   "find": "def scrub_allowed_error_lines(text, allowed_error_lines=()):",
   "why": "how a caller of run_checked exempts one full-line expression from the error scan"
  },
  {
   "file": "src/platform/metal/pipeline_cache.cpp",
   "find": "LOG_INFO(\"Pipeline archive miss: %s (%s)\", desc.label.c_str(), reason(error).c_str());",
   "why": "the log line of a pipeline the archive does not hold; its reason quotes Metal's 'Failed with error:'"
  },
  {
   "file": "tools/f16_check.py",
   "find": "parser.add_argument(\"--keys-dir\", type=pathlib.Path, default=KEYS_DIR, help=\"registry modules (tests use a temporary directory)\")",
   "why": "the F16 runner takes its registry folder as an option so that tests load fixture keys from a temporary folder; the F17 runner has the same option in every mode"
  }
 ],
 "tests": [
  {
   "id": "test_09a_plan_starts_no_process",
   "level": "L1",
   "mutant": "call the capture function for each planned run in plan mode: run_checked creates <tmp>/out/k/log.txt before the missing binary fails to start, so the folder <tmp>/out exists instead of not existing (whatever exit the mutated mode returns)"
  },
  {
   "id": "test_09a_outputs_go_to_one_folder_per_run",
   "level": "L1",
   "mutant": "give the control run the folder of the main run: the planned control argv ends in <out>/k/engine.pfm instead of <out>/k/control-c/engine.pfm"
  },
  {
   "id": "test_09a_control_tokens_replace_an_option",
   "level": "L1",
   "mutant": "append the control tokens instead of replacing: the control argv holds --bloom twice (on, then off) instead of once with off"
  },
  {
   "id": "test_09a_process_control_keeps_the_key_argv",
   "level": "L1",
   "mutant": "take the argv of a process control as the whole command after the binary (the second reading of review 09a-r2 m1): the planned CONTROL list of the fixture key is [\"{APP}\", \"--fake-exit\", \"1\", ...] without --frames 3 and --resolution 64x32 of the key instead of the key argv with --fake-exit 1 appended"
  },
  {
   "id": "test_09a_folder_placeholder_follows_the_run",
   "level": "L1",
   "mutant": "replace {FOLDER} by the folder of the main run in every command: the control argv holds <out>/k/graph.dot instead of <out>/k/control-c/graph.dot"
  },
  {
   "id": "test_09a_key_without_control_is_refused",
   "level": "L1",
   "mutant": "drop the control requirement in validate_spec: plan exits 0 instead of 2 with 'key k: no negative control'"
  },
  {
   "id": "test_09a_apple9_key_needs_force_family",
   "level": "L1",
   "mutant": "do not inspect the argv of a key whose name ends in @apple9: plan exits 0 instead of 2 with 'key k@apple9: argv lacks --force-family apple9'"
  },
  {
   "id": "test_09a_sequence_bytes_are_declared",
   "level": "L1",
   "mutant": "count one frame per sequence in planned_bytes: the 16-frame 1280x720 key with one control reports 22118400 instead of 353894400"
  },
  {
   "id": "test_09a_sequence_with_a_missing_frame_is_capture_failed",
   "level": "L1",
   "mutant": "do not count the frame files after the run: a fake application that writes 3 of 4 frames leaves the key green instead of capture-failed"
  },
  {
   "id": "test_09a_needs_cycle_is_refused",
   "level": "L1",
   "mutant": "drop the cycle check of validate_registry: the selection never places a or b, so plan exits 0 without their KEY lines (or a selection loop that waits for a placeable key never ends and fails at the ctest TIMEOUT 300) instead of exit 2 with the stderr line 'key a: needs cycle'"
  },
  {
   "id": "test_09a_needed_key_is_captured_first",
   "level": "L1",
   "mutant": "ignore the field needs when selecting: --only b plans and runs b alone and b's evaluator finds no folder of a"
  },
  {
   "id": "test_09a_control_that_passes_is_exit_3",
   "level": "L1",
   "mutant": "count a control whose evaluation passes as satisfied: the run exits 0 and the key state is 'green' instead of exit 3 and 'non-discriminating'"
  },
  {
   "id": "test_09a_process_control_is_judged_by_its_exit",
   "level": "L1",
   "mutant": "run a control that declares expect_exit 1 with expected exit 0: run_checked fails the fake application's exit 1, the control is recorded with fails_gate false, and the run exits 3 with the line 'non-discriminating k' instead of exit 0 with 'green k'"
  },
  {
   "id": "test_09a_evaluator_named_device_control_is_error",
   "level": "L1",
   "mutant": "let the evaluator's control c overwrite the device record of c: c is recorded with fails_gate true and the run exits 0 with 'green k' instead of 5 with 'error k' (letting the device record win instead gives exit 3 with 'non-discriminating k', which fails the test too)"
  },
  {
   "id": "test_09a_evaluator_exception_is_exit_5",
   "level": "L1",
   "mutant": "catch the exception and treat it as a failed gate: the run exits 1 with state 'red' instead of 5 with state 'error'"
  },
  {
   "id": "test_09a_gpu_busy_starts_nothing",
   "level": "L1",
   "mutant": "catch the GpuBusy of gpu_lock.hold and continue: the guard before the first process refuses instead, so the first stderr line starts with 'refusing to start k: ' instead of 'GPU busy: ' (with that guard removed too, the fake application writes <tmp>/fakeapp.marker and the run exits 0 instead of 4)"
  },
  {
   "id": "test_09a_stale_out_folder_is_moved_aside",
   "level": "L1",
   "mutant": "write into an existing out folder: the old results.json is overwritten and no folder <out>.stale-1 exists"
  },
  {
   "id": "test_09a_control_mode_reads_the_result",
   "level": "L1",
   "mutant": "exit 1 from control mode whatever the record says: a control recorded with fails_gate false exits 1 instead of 0"
  },
  {
   "id": "test_09a_evaluate_judges_the_status_files",
   "level": "L1",
   "mutant": "judge the folders in evaluate without reading the status files (or start the runs again, which rewrites them): after the main run's status is set to passed false, evaluate exits 0 with key k green instead of 6 with k capture-failed"
  },
  {
   "id": "test_09a_pfm_reader_puts_the_top_row_first",
   "level": "L1",
   "mutant": "do not reverse the row order: for the 36-byte fixture the first pixel returned is (1, 2, 3) instead of (4, 5, 6)"
  },
  {
   "id": "test_09a_plan_owner_selects_and_sums_its_keys",
   "level": "L1",
   "mutant": "ignore --owner in plan: with fixture keys of the owners 15 and 09f the last line is 'TOTAL BYTES 47001600' (both) instead of 'TOTAL BYTES 24883200' (the key of owner 15 alone), and the --argv-json file holds the entry of the other owner"
  },
  {
   "id": "test_09a_key_module_may_import_a_sibling_tool",
   "level": "L1",
   "mutant": "remove the insertion of tools/ into sys.path: the child plan exits non-zero with a ModuleNotFoundError (of the runner's own import of run_checked, or, when the runner imports its siblings another way, of the fixture module's first line 'import f17_registry') and without its KEY line instead of exit 0 with it"
  },
  {
   "id": "test_09a_archive_miss_is_counted_and_does_not_fail_the_capture",
   "level": "L1",
   "mutant": "pass no allowed error line to run_checked: a fake run that prints one archive-miss line is capture-failed instead of green with archive_misses 1 (the same run with the line '[INFO] shader error: x' in its place must stay capture-failed)"
  },
  {
   "id": "test_09a_real_key_modules_are_well_formed",
   "level": "L1",
   "mutant": "ignore --keys-dir and load tools/f17_keys (or validate only the first module of the folder in sorted order): with the copies of tools/f17_keys/*.py and the fixture module zz.py in --keys-dir, plan exits 0 without the line 'key zz-no-gate: missing field gate' instead of exit 2 with it"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
`tools/f17_check.py` turns the registered runner keys into application command lines, runs them one at a time under the GPU
lock, evaluates each capture folder and writes one JSON result that says, for every key, whether its negative controls failed.

## Contracts

**The F16 runner this one follows (re-read in `tools/f16_check.py` and `tools/f16_keys/15a.py` on 2026-12-13; the 2026-12-17
additions to `tools/f16_check.py` — `non_discriminating_controls`, `binary_reports_order_shortfall` — touch nothing quoted
here).**
A key has the fields of the first anchor; the runner calls `evaluator(context, name, spec, folder)` (second anchor) with
`context` holding `out`, `binary` and `variant`, and the evaluator returns a dict with `"pass"` (bool), optionally `"reason"`
and `"controls"` (`{name: {"fails_gate": bool, ...}}`). The evaluator at the seventh anchor reads the captures of sibling key
folders and imports numpy inside the function. Exit codes (third anchor): 0 expected state, 1 unexpected result, 2 usage or
registry error, 3 a negative control does not fail its gate, 4 GPU busy, 5 internal error, 6 a capture failed; `tools/f17_check.py` defines them with the names and the line of the third anchor. All captures
run first, inside ONE `gpu_lock.hold(...)` (fourth anchor), which blocks only when `--wait-lock` is given ("non-blocking
attempts never won the lock against blocking gpu_lock.py waiters", the F16 help text); before EVERY process the runner also
reads the process list and refuses to start beside another GPU job (fifth anchor). Every process starts through
`run_checked` (eighth anchor), whose returned dict has `passed` and `failures` (ninth anchor). The evaluation of all keys
happens after the last capture. A key folder that is not empty is a usage error in F16.

**The lock rule (lesson of the F16 closure, 2026-12-06).** A correctness run takes `tools/gpu_lock.py` and nothing else.
`tools/heavy_lock.py run --weight 2` is reserved for the orchestrator's timing windows: weight 2 has strict priority over the
builds and starved them for more than an hour. So: `f17_check.py` is never wrapped in `heavy_lock.py`, and no ticket and no person wraps
it in `gpu_lock.py` either (it takes the lock itself; a wrapper would hold the lock file the runner then waits for). The
one caller that does hold the shared lock around it is the gate runner `tools/f16_gates.py` for a phase other than `f16`
(ticket 00b): it takes the shared file outside the time limit of the gate and hands this runner a private lock file through
`F16_GPU_LOCK_FILE`, which `gpu_lock.hold` honours, so the hold below succeeds at once and the wait is never charged to the
gate. Nothing in this runner changes for that: it always calls `gpu_lock.hold`.

**What changes for F17.** The registry of ticket 02 loads only `KEYS` (`f17_registry.load(folder) -> dict`, the spec objects
unchanged), so the evaluator is a field of the key and there is no `KINDS` or `ACTIVATES` table. The folder is the option
`--keys-dir DIR` of every mode (default `tools/f17_keys` under the repository root, the F16 form of the twentieth anchor);
`validate_spec` runs on every module of that folder exactly as on the default one (review 09a-r3, M1). At import time, before
its own imports of `run_checked`, `gpu_lock` and `f17_registry` (so before any `load`, in every mode), the runner inserts
the absolute path of `tools/` at the front of `sys.path` (the F16 runner does the same at module level, sixteenth anchor): under `python3 -I` the folder of the script is not on the path, and key modules import sibling tools
at import time (`import f17_presets` in the keys of ticket 50, `import f17_chain_check` in the keys of ticket 09f,
`import f17_check` for the readers). This is a contract of the runner that tickets 02, 03c and 09f rely on. Run as a
script, the runner also registers itself under its module name before loading keys,
`sys.modules.setdefault("f17_check", sys.modules[__name__])` (the F16 alias line after the sixteenth anchor), so that a
key module's `import f17_check` gets the same module object and the same exception classes. Any exception
that `f17_registry.load` raises (its two `ValueError`s of ticket 02, or the error of a module that fails to import) is a
registry error: exit 2 and the one line `registry: <exception type name>: <message>`. A key is registered only by
a ticket whose effect exists, so there is no pending state: every loaded key must pass. A key carries no threshold
(conventions, "Ticket ids, thresholds, device argv": a threshold lives in the gate object of its ticket).

**Key format** (`tools/f17_keys/<ticket id>.py`, `KEYS = {"<name>": spec}`). `validate_spec(name, spec)` raises
`RegistryError("key <name>: <reason>")` (`class RegistryError(Exception)`, neither a `ValueError` nor a `RuntimeError`), which every mode turns into exit 2 and that one line:

| field | type | rule (reason when broken) |
|---|---|---|
| `gate` | str | the id of the ticket gate this key serves (`missing field gate`) |
| `owner` | str | the ticket id of the module (`missing field owner`) |
| `argv` | list of str | the application arguments after the binary. None of `--capture-linear`, `--capture-linear-sequence`, `--capture`, `--report` (`argv holds <option>: the runner adds it`). With output `linear` or `sequence` it must hold `--resolution` (`argv lacks --resolution`); with output `linear` also `--capture-linear-frame` (`argv lacks --capture-linear-frame`) |
| `outputs` | list | a subset of `"linear"`, `"png"`, `"report"`, `"sequence"`; may be empty (the log is always kept); `linear` and `sequence` together are refused (`outputs: linear and sequence exclude each other`, fifteenth anchor) |
| `sequence_frames` | int ≥ 1 | required with output `sequence` (`missing field sequence_frames`), refused without it: the number of files the run writes |
| `controls` | dict, optional, default `{}` | `{control name: C}`. `C` is a list of extra arguments (a capture control: one more run, judged by the evaluator) or a dict `{"argv": [...], "expect_exit": n, "expect_regex": "..."}` with `n` ≠ 0 (a process control: one more run, judged by its exit status; `expect_regex` optional, searched in the log with `re.M`) |
| `cpu_controls` | bool, optional, default false | true states that the evaluator returns controls it computes from the captured data |
| `needs` | list of key names, optional | keys whose folders the evaluator reads; unknown name: `needs unknown key <n>`; a cycle: `needs cycle` |
| `numpy` | bool, optional, default false | true states that the evaluator imports numpy |
| `timeout` | int seconds, optional | per process; default 300 |
| `evaluate` | callable | `evaluate(context, name, spec, folder) -> dict`, the F16 signature (`missing field evaluate`) |

A *device control* is every entry of `controls`, capture or process: each starts one process, and `runs`, the `CONTROL`
lines, the run order and the evaluator-control name check count both kinds.
Any other field is refused (`unknown field <f>`); so is `threshold` (`threshold belongs to the gate object of the ticket`).
A field whose type cell does not say `optional` is required: a missing one is refused with `missing field <f>` (`gate`,
`owner`, `argv`, `outputs`, `evaluate`, and `sequence_frames` with output `sequence`). A value that breaks the type or the
rule of its row and has no reason of its own in the table is refused with `bad field <f>` (for example `sequence_frames`
without output `sequence` or below 1, an unknown `outputs` entry, a process control without `argv` or whose `expect_exit`
is missing or 0, a `timeout` that is not an int above 0). A control whose tokens (`C`, or `C["argv"]`) do not start with an
element that starts with `--` (an empty list included) is refused with `control <c>: value before any option` (where F16's `option_groups` raises).
The two `needs` reasons come from `validate_registry(keys)`, which every mode calls after `validate_spec` passed on every
loaded key: it looks each needed name up among ALL loaded keys, whatever their variant, and raises
`RegistryError("key <name>: needs unknown key <n>")`, or `RegistryError("key <name>: needs cycle")` for the first key in
name order that lies on a cycle.
A key whose name ends in `@apple9` must hold the two consecutive elements `--force-family`, `apple9` in `argv` (reason
`argv lacks --force-family apple9`). A key with an empty `controls` dict and `cpu_controls` false is refused with the reason
`no negative control`. A control name matches `[a-z0-9-]+` (`control name <c>`). An option that occurs twice in `argv`
is refused with `argv holds <option> twice`, and twice in the tokens of a control with `control <c> holds <option> twice`;
control tokens that name one of the four options the runner adds are refused with `control <c> holds <option>: the runner adds it`
(the launcher has no option that accumulates when repeated; this is what makes the guarantee of G14 below true).
`validate_spec` raises the first broken rule in this order: `unknown field`, `threshold`, `missing field` (table order),
the rules of each row in table order (`bad field`, the `argv` and `outputs` reasons, the two `holds … twice` reasons,
`control <c> holds <option>: the runner adds it`, `value before any option`, `control name`), `@apple9`,
`no negative control`. Every mode checks the loaded keys in name order and reports the first key that fails; of several
unknown fields the first in the spec's own order is named.

**Commands the runner builds.** For key `K` and output root `OUT`, the main run is `[binary, *argv, *outputs(OUT/K)]` and
the run of control `C` is `[binary, *apply_control(argv, tokens of C), *outputs(OUT/K/control-C)]`, where "tokens of C" is
`C` itself for a capture control (a list) and `C["argv"]` for a process control (a dict); in both cases the tokens go
through `apply_control` on the key's own `argv`, so a process control keeps every option of the key (its `--frames`, its
`--resolution`, the base options) and only adds or replaces the options it names. The dict's `argv` is never the whole
command: ticket 09f's process control `exposure-corrupt` = `{"argv": ["--debug-exposure-corrupt"], …}` on the key
`chain-exposure-plain` must still run 8 frames at 640×360, and read as a whole command it would lose `--frames` and time out
(review 09a-r2, m1). `outputs(F)` appends, for
each entry of `outputs`: `linear` → `--capture-linear`, `F/engine.pfm`; `sequence` → `--capture-linear-sequence`,
`F/sequence`; `png` → `--capture`, `F/engine.png`; `report` → `--report`, `F/report.json`. Each run writes its log to
`F/log.txt`. `apply_control(argv, tokens)` splits `tokens` into groups (an element that starts with `--`, followed by the
elements up to the next one that starts with `--`); a group whose option already occurs in `argv` REPLACES the values of its
first occurrence, any other group is appended (the rule of the sixth anchor). No command of the runner ever holds an option
twice, so no key depends on what the parser does with a repeated option (open item G14). A negative number such as `-0.25`
does not start with `--` and stays a value. In every element of a built command the text `{FOLDER}` is replaced by the
folder of that run (`OUT/K` or `OUT/K/control-C`): a key that needs one more output file, for example `--dump-graph`,
writes `"--dump-graph", "{FOLDER}/graph.dot"` in its `argv`. `plan` prints the replaced commands.

**Which frame a capture holds.** `png`: the last frame of the run, index `warmup + frames − 1` (thirteenth anchor);
`--warmup` defaults to 120, so every key states it. `linear`: the frame of `--capture-linear-frame`, counted from 0 over
warm-up and measured frames together (the parser refuses a frame ≥ `warmup + frames` with `Capture/export frame is outside
the requested run`); with `--capture-linear-accumulate n` it is the mean of the n frames ending there, summed in double by
the engine. A reference key is ONE such accumulated capture (conventions rule R4, decision D20) and never a sequence.
`sequence`: one file `frame-<index, six digits>.pfm` per frame whose index is a multiple of `--capture-every` (default 1),
warm-up frames included (fourteenth anchor): a sequence key states `--warmup 0` and `sequence_frames` = the number of such
indices below `frames`. After the main run and after every capture control (never after a process control, which may
stop early) the runner counts the files `F/sequence/frame-*.pfm`; another count makes the run `capture-failed` with the
reason `sequence wrote <m> files, key declares <n>`.

**Bytes (open item M11).** `planned_bytes(spec) -> int` = `runs · frames · width · height · 12`, with `width`, `height` from
`--resolution WxH`, `frames` = 1 for `linear`, `sequence_frames` for `sequence`, 0 for a key with neither (such a key returns 0 without reading `--resolution`, which
it need not hold), and `runs` = 1 +
the number of device controls. It is an upper bound of the payload (a render-size signal under `--render-scale` below 1 is
smaller; PNG and report files are not counted). The rule, the file names and the sequence count do not depend on
`--capture-linear-signal`: a `linear` or `sequence` output of any signal (`hdr`, `post-dof`, `post-coc`, ...) is one
three-channel float32 image per frame. Literals of the tests: one 1920×1080 capture is `24883200`; a 16-frame
1280×720 sequence key with one control is `353894400` (and `22118400` when one frame is counted)
(`python3 -c "print(1920*1080*12, 2*16*1280*720*12, 2*1280*720*12)"`). The owner test uses two fixture keys: owner `15`,
one 1920×1080 `linear` capture with `cpu_controls` true and no device control (`24883200`), and owner `09f`, one 1280×720
`linear` capture with one device control (`22118400`); together `47001600`
(`python3 -c "print(1920*1080*12 + 2*1280*720*12)"`). It runs `plan --keys-dir <tmp>/keys --owner 15 --argv-json
<tmp>/args/owner/argv.json`, where `<tmp>/args` does not exist, and asserts the last line `TOTAL BYTES 24883200` and a
file whose `entries` hold the owner-15 key alone (a `plan` that does not create the parent folder raises instead).

**Evaluator contract.** `context` is `{"out": Path(OUT), "binary": Path, "repo": Path, "variant": str or None,
"thresholds": dict}` (`out` the absolute `--out`, `repo` = `REPO`, the repository root). `thresholds` maps a gate id to
the machine value of its threshold, read from `REPO / "tools/f17_thresholds.json"` (generated from the tickets by ticket 00b: `{"gates": {"<gate id>": {"value": <JSON>}}}`); an
absent file gives `{}` (only `run` and `evaluate` read it; `plan` and `control` never open it), a file that is not JSON or whose `gates` is not an object is exit 2 with
`bad thresholds file <path>`, and an entry without `value` is left out of the dict. The value is handed over unchanged, whatever JSON it is: a number, an object with one entry per
row of a gate that has rows (each a number or an object such as `{"expected": 0.5, "band": 0.1}`; conventions rule R7),
or `null` for a gate without a fixed number; the runner never interprets it. An evaluator that needs a number and finds none returns `{"pass": False, "reason": "gate <id>: no
threshold value"}`. `folder` is `OUT/K` for the main run and `OUT/K/control-C` for a capture control. The evaluator starts
no process, takes no lock, writes only inside `folder`, and imports numpy inside the function when it needs it. It may read
the folders `context["out"] / <name>` of the keys its spec lists in `needs`, and nothing else outside `folder`. It returns
`{"pass": bool}` with optional `"reason"`, `"metrics"` (JSON values) and `"controls"` (`{name: {"fails_gate": bool}}`,
controls it computed on the CPU). The runner calls it once on the main folder and once on every capture-control folder. A
capture control `C` is recorded as `{"fails_gate": not result["pass"], "source": "device"}`; a process control as
`{"fails_gate": <run_checked passed with expected = expect_exit and required = [expect_regex] (empty without
`expect_regex`)>, "source": "process"}`, so a process control whose exit differs from `expect_exit` is recorded with
`fails_gate` false (the key is then `non-discriminating`, never `capture-failed`); an
evaluator control as `{"fails_gate": ..., "source": "evaluator"}`. The runner records every control the evaluator returns
for the main folder, whatever `cpu_controls` says, keeps the fields it returns and sets `source`; `cpu_controls` serves only the rule
`no negative control`. An evaluator control named like a device control of the key makes the key `error` (reason
`evaluator returned device control <c>`).

**Archive-miss lines do not fail a capture (found with review 09b-r1, B1).** A pipeline the archive of the
build does not hold is compiled at run time and logged as `[INFO] [<time>] <file>:<line>: Pipeline archive miss: <label>
(Failed with error: <Metal's text>)` (nineteenth anchor). For an expected exit 0 `run_checked` fails a log that holds `error:`
at a word boundary, so that INFO line alone makes a run fail; the F16 runner allows one such line and lets every other
miss fail the capture (seventeenth anchor), because F16 judged its captures after the targeted harvest. An F17 gate may
run on a build whose archive was made before the targeted update of the script that follows the smoke of the same ticket
(tickets 09b and 92b), and a miss says nothing about the image. Every process of this runner
therefore gets `allowed_error_lines=(MISS_LINE,)` with this one line of code (one space after `\d+:`, no line break in
the expression):

```
MISS_LINE = r"\[INFO\] \[[^\]]+\] \S+/pipeline_cache\.cpp:\d+: Pipeline archive miss: .+ \(Failed with error: .*"
```

It is a full-line expression that `run_checked` removes from its error scan only (eighteenth anchor); any other line
with `error:` still fails the run. The number of
lines of the main run's log that match `MISS_LINE` is recorded per key as `archive_misses` (0 when that log does not exist). The runner has no option
that turns a miss into a failure: whether the archive serves a row is judged by the archive keys of ticket 92b, whose
evaluators read the hit and miss counts of the report.

**State of a key, in this order:** `capture-failed` (the main run or a capture control did not pass `run_checked` with
expected exit 0, or a sequence count is wrong, or a key it needs is `capture-failed`), `error` (the evaluator raised on the main folder or on any capture-control folder, or
returned a device control's name), `non-discriminating` (no control recorded at all, or a control with `fails_gate`
false), `red` (`pass` false), `green`. A failed process never stops `run`: every planned process runs once, and only
`GpuBusy` (exit 4) ends it early. A `capture-failed` key is not evaluated: its `result` is `{"pass": false, "reason":
<from the first failed run in run order (main run, then its capture controls in `controls` order): its run_checked
failures joined by "; " (in `evaluate`, the `failures` of its status file; `status passed false` when that list is
empty or absent), or its sequence reason; else "needed key <n> capture-failed" (first in name order); or in `evaluate`
"missing folder <path>" / "missing status <path>">}` and its `controls` is `{}`. An `error` key has `result` =
`{"pass": false, "reason": "evaluator raised <exception type name>: <message>"}` (no traceback), or the reason
`"evaluator returned device control <c>"`, or `"evaluator returned no pass"` when the value is not a dict whose `pass` is a bool.

**Modes.**
- `plan [--keys-dir DIR] [--only KEY]... [--owner TICKET]... [--variant NAME] [--binary PATH] [--out DIR] [--argv-json FILE]`: prints, for
  each selected key in run order, `KEY <name> gate <gate>`, `RUN <JSON list>`, one `CONTROL <control> <JSON list>` per
  device control and `BYTES <name> <planned_bytes>`, then a last line `TOTAL BYTES <sum>` — the sum over the printed keys.
  `--owner TICKET` (repeatable) keeps, among the keys that the variant rule and `--only` selected, those whose field
  `owner` is one of the given ticket ids, and with it the keys
  that `needs` adds are NOT printed and not summed (they belong to another module); an owner with no key in that selection
  is exit 2 with `no key of owner <id>`. A key ticket that quotes the byte sum or the argv file of its own keys uses this form
  (`plan --owner <its id> --argv-json <file>`): without it the mode covers every registered key, and the sum changes
  whenever another ticket registers a key (review 09a-r1, M1: tickets 15 and 37 quote their sum from the unrestricted
  form). `--owner` exists in `plan` only; `run` and `evaluate` select by `--only`. Starts no process, takes no lock, and creates no folder except the missing parent folders of the `--argv-json` file
  (`Path(FILE).parent.mkdir(parents=True, exist_ok=True)`: key tickets write `build/f17-args/<id>.json`, a folder that no
  earlier step creates, as ticket 09b's `--argv-json` does);
  `PATH` need not exist (default the literal `{APP}`, printed as is); the default of `--out` is `REPO / "build/f17-check"`, and in every mode `main` makes the path options absolute
(the rule of `run` below) before the mode runs. A `<JSON list>` is `json.dumps(list)` with its default arguments; a
test compares `json.loads` of the text after the prefix. With `--argv-json
  FILE` it writes the input of the launch-argument checker of ticket 09c: `{"entries": [{"id": "<key>" or
  "<key>#<control>", "argv": [...]}]}`, `argv` being the command without the binary, one entry per printed `RUN` and
  `CONTROL` line in the printed order (so with `--owner` the keys that `needs` adds are absent from the file too).
- `run [--keys-dir DIR] --binary PATH --out DIR [--only KEY]... [--variant NAME] [--timeout SECONDS] [--wait-lock]`:
  after the registry load and checks, the selection (`unknown key`) and the thresholds file (an exit 2 of any of them
  moves nothing), in this order: a `--binary` that is not a file is exit 2 with `binary <path> is not a file` (nothing moved, nothing run);
  when `DIR` exists and is
  not empty it is renamed to `DIR.stale-<k>` (the smallest `k` ≥ 1 not in use) and the line `STALE moved to <path>` is
  printed; nothing is ever deleted. Before any process: a selected key with `numpy` true while `import numpy` fails is exit 2
  with `key <name>: needs numpy: start the runner with {NPY}` (the text `{NPY}` literally: the runner does not know the
  resolved interpreter line; the stale move above has already happened). Then `gpu_lock.hold(blocking=<--wait-lock>)` once around all
  captures; `GpuBusy` → exit 4 before any process, with the line `GPU busy: <message>` and no `results.json`; before each process `gpu_lock.running_gpu_processes()` not empty →
  exit 4 with `refusing to start <run>: other GPU jobs are running: ...`, `<run>` being the id of the run in the
  `--argv-json` form (`<key>` or `<key>#<control>`; no `results.json` either). Each process runs through `run_checked(command,
  log, expected=..., required=..., timeout=..., env=..., allowed_error_lines=...)` with the working directory at the repository root (`run_checked`
  runs `git rev-parse HEAD` there and has no working-directory parameter: `main` first makes `--out`, `--keys-dir`,
  `--argv-json` and `--binary` absolute against the caller's working directory with `os.path.abspath` (never
  `Path.resolve`: symbolic links are not followed, so a test's `<tmp>` from `tempfile.mkdtemp()`, which is already
  absolute, stays exactly as the test wrote it in every printed and recorded path), except the literal `{APP}`, and `run`
  then calls `os.chdir(REPO)` before the first process), with `timeout` = `--timeout SECONDS` when given (it replaces the
  timeout of every process of every key), else the key's field `timeout`, else 300, and with `env` = the caller's environment plus `SDL_MAC_BACKGROUND_APP=1` and
  `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` (owner rule of 2026-12-10: a test window never takes the front). The capture function
  turns an `OSError` raised while starting the process into a failed run, with the status
  `{"passed": false, "failures": ["cannot start <binary>: <error>"]}`, so the run is `capture-failed` (exit 6), never a crash. After the lock is
  released every key is evaluated, `DIR/results.json` is written, one line `<state> <name>` is printed per key of `results.json`, in
  its name order (the selection with its needs), and a last line `GREEN` or `RED (exit <n>)`.
- `evaluate [--keys-dir DIR] --out DIR [--only KEY]... [--variant NAME]`: the evaluation part of `run` on the folders an earlier `run` left
  (no process, no lock); it rewrites `results.json` with the evaluated keys only (the selection with its needs, as a `run`
  with the same selection), prints the same `<state> <name>` lines and last line as `run`, and returns the exit code of
  `run`'s rule below. A missing key folder is `capture-failed`. Each run is judged from the status file that
  `run_checked` wrote beside its log, `F/log.txt.status.json` (key `passed`; `run` reads the same dict as the return value):
  a main run or capture control whose file is missing or holds `passed` false makes the key `capture-failed`, and a process
  control's `fails_gate` is its `passed` (false when its status file is missing); the sequence count and `archive_misses` are taken again from the folder. `binary`
  and `binary_sha256` are copied from the `results.json` it replaces (null when there is none, when it is not JSON or when it lacks the field), and
  `context["binary"]` is `Path(binary)`, or None.
- `control [--keys-dir DIR] --out DIR --key KEY --control NAME`: after the registry load and checks that every mode
  does (a registry error is exit 2 with its line before the file is read; `--keys-dir` names that folder as in the other
  modes), reads `DIR/results.json` and exits 1 when that control is recorded with
  `fails_gate` true (printing `CONTROL FAILS <key> <name>`), 0 when it is recorded with `fails_gate` false (printing
  `CONTROL PASSES <key> <name>`), 2 with `no results file <path>` when the file is absent or not JSON, and 2 with
  `no record of control <name> of key <key>` when the key or the control is not in the file. After a `run` that ended with exit 4 or 6 the file is absent or holds no record of the
  control, so the control row of the gate shows exit 2 against its expected 1: that second failure is the expected echo of
  the first and adds no information (the reader of the gate result looks at the gate command). It gives a gate object a
  uniform control command:
  `"control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", DIR, "--key", KEY, "--control", NAME]`,
  `"control_expect_exit": 1`.
- Selection: without `--variant`, the keys whose name holds no `@`; with `--variant NAME`, the keys whose name ends in
  `@NAME`; `--only` restricts either set, and a name outside that set (for example `--only k@apple9` without
  `--variant apple9`) is exit 2 with `unknown key <name>`. The keys named by `needs` of a selected key are
  added whatever their variant (as `validate_registry` looks them up). Run order: built by taking again and again, among the selected keys whose needs are all placed, the smallest name
  (keys `a` that needs `c`, and `b`: `b`, `c`, `a`); the device controls of a key run right after its
  main run, in the order of its `controls` (the order `plan` prints: `RUN`, then each `CONTROL`; ticket 53 relies on it).
- Exit code of `run` and `evaluate`: 2 usage or registry error; 4 GPU busy; otherwise the first that applies of 6 (any key
  `capture-failed`), 5 (any key `error`), 3 (any key `non-discriminating`), 1 (any key `red`), 0.
- Streams. The lines of `plan` (`KEY`, `RUN`, `CONTROL`, `BYTES`, `TOTAL BYTES`), `STALE moved to <path>`, the
  `<state> <name>` lines, `GREEN`, `RED (exit <n>)`, `CONTROL FAILS …` and `CONTROL PASSES …` go to stdout. Every line
  that comes with exit 2 or 4 (`key <name>: <reason>`, `registry: …`, `no key of owner <id>`, `unknown key <name>`,
  `bad thresholds file <path>`, `no results file <path>`, `no record of control …`, `GPU busy: …`, `refusing to start …`)
  goes to stderr, exactly as written, with no prefix. `main(argv)` always returns the exit code: an argument error of
  `argparse` (its `SystemExit`) is returned as its code, 2, and an exception outside an evaluator prints
  `internal: <exception type name>: <message>` on stderr and returns 5. A test captures both streams (`contextlib.redirect_stdout` and
  `contextlib.redirect_stderr`).

**Result file** `results.json`: `{"schema": "phos.f17-check.v1", "binary", "binary_sha256", "keys": [{"key", "gate", "owner",
"state", "threshold", "argv", "result", "controls", "planned_bytes", "written_bytes", "archive_misses"}], "exit"}`, keys
in name order;
`result` is the evaluator's dict of the main run, `threshold` is `context["thresholds"].get(gate)`, `argv` is the
main-run command without the binary, `{FOLDER}` replaced and outputs appended (the list `--argv-json` writes for the key),
`written_bytes` the sum of the sizes of every file under the key folder, recursively (0 when the folder does not exist;
control folders, logs, status files
and the evaluator's files included). `binary` is the absolute path of `--binary` as a string and `binary_sha256` the hex
SHA-256 of its bytes (`hashlib.sha256`; null when it is not a file); `evaluate` copies both (mode `evaluate` above).

**Readers** (standard library only, used by evaluators): `read_pfm(path) -> (width, height, array.array('f'))` for the format
the twelfth anchor writes: the text header `PF`, a line `<width> <height>`, a line `-1.0`, then `width * height * 3`
little-endian float32 values, the bottom row first; the returned array has the top row first, three values per pixel. The
check is byte-exact: the file starts with the bytes `PF\n`, then `<width> <height>\n` (two decimal integers ≥ 1 written
`[1-9][0-9]*`, no sign, no leading zero, and one space), then `-1.0\n`, then exactly `width * height * 12` bytes; anything else (`PF\r\n`, a scale `-1`, a missing or extra
byte) raises `ValueError`. `differing_pixels(a, b) -> int` takes two triples as `read_pfm` returns them, counts the pixels
with at least one float32 of different bits and raises `ValueError` when the widths or the heights differ. `read_report(path) ->
dict` loads the report JSON and raises `ValueError` when it is not an object. `sequence_files(folder) -> list` returns the
`pathlib.Path` objects `folder/sequence/frame-*.pfm` sorted by name. The fixture of the reader test is the 36-byte file made of the 12-byte
header `PF\n1 2\n-1.0\n` and the two pixels (1, 2, 3) then (4, 5, 6); sizes from
`python3 -c "h=b'PF\n1 2\n-1.0\n'; print(len(h), len(h)+1*2*12)"`, which prints `12 36`.

**`tools/f17_keys/09a.py`** holds `KEYS = {}` and a docstring that restates the key format table above for the writers of
later key modules. This ticket registers no key: a key needs a gate, and the runner has none of its own.

**Unit tests never touch the device.** They set `F16_GPU_LOCK_FILE` to a file in a temporary folder and
`F16_GPU_LOCK_PS_FILE` (eleventh anchor) to a file they write: empty for a free GPU, one line `999999 1 phosphor` for a busy
one. The "application" is an executable Python script the test writes into the temporary folder (`<tmp>/fakeapp`, first
line `#!` followed by `sys.executable`, mode `0o755`): it first appends one line, `json.dumps(sys.argv[1:])`, to its
marker file `fakeapp.marker` beside itself (`os.path.join(os.path.dirname(os.path.abspath(__file__)), "fakeapp.marker")`,
that is `<tmp>/fakeapp.marker`, created by the first run), then
writes the 36-byte fixture to the path in the element right after the element equal to `--capture-linear` (an exact token
match, never a prefix: `--capture-linear-frame`, `--capture-linear-accumulate` and `--capture-linear-sequence` are other
options; its own options are matched exactly too), writes `frame-000000.pfm` … into the folder in the element right after
the element equal to `--capture-linear-sequence` (creating that folder; as many files as its own option `--fake-frames` says, default 0; every other
option, `--report` and `--capture` included, is ignored), prints `EXIT <n>` and exits `n`, where
`n` is the value after its own option `--fake-exit` (default 0). With its own option `--fake-miss` it first prints one
line in the real form, `[INFO] [2026-12-13 10:00:00] src/platform/metal/pipeline_cache.cpp:595: Pipeline archive miss:
post_x (Failed with error: Failed to find compute function post_x)`; with `--fake-error` it prints the line `[INFO] shader
error: x` instead. `tools/test_f17_check.py` calls `os.chdir(REPO)` (`REPO = Path(__file__).resolve().parents[1]`)
before its first test, because ctest starts it in the build folder (the helper of ticket 02 sets no working directory);
so the tests run with the repository root as the working directory. The test file inserts the absolute path of `tools/`
at the front of `sys.path`, imports `f17_check` and calls `main` in process, except
`test_09a_key_module_may_import_a_sibling_tool`, which runs the script as a child,
`subprocess.run([sys.executable, "-I", "tools/f17_check.py", "plan", "--keys-dir", <tmp>/keys], cwd=REPO, capture_output=True, text=True)`,
and asserts exit 0 and the `KEY` line of its fixture key in the child's stdout: in process the test's own `sys.path`
and `sys.modules` already hold `tools/` and `f17_registry`, so the mutant would pass. `tools/f17_check.py` (the stub
too) ends with `if __name__ == "__main__": sys.exit(main(sys.argv[1:]))`. `test_09a_gpu_busy_starts_nothing` writes the busy process list before it calls `main` and passes no
`--wait-lock`: `gpu_lock.hold(blocking=False)` raises `GpuBusy` from its own process check, so the test covers that first
guard (the guard before each process reads the same busy list; its refusal is not tested here, but its line tells the two
apart); with one fixture key `k` it asserts exit 4, a first stderr line that starts with `GPU busy: `, no stderr line that
starts with `refusing to start`, no `<tmp>/fakeapp.marker` and no `results.json` (the
stale move of an existing out folder comes before the lock and stays). `test_09a_plan_starts_no_process` runs
`plan --keys-dir <tmp>/keys --binary <tmp>/missing --out <tmp>/out` on one fixture key `k` (one capture control) and
asserts exit 0, the line `KEY k gate <its gate>`, a `RUN` line whose list starts with the absolute `<tmp>/missing`, and no
folder `<tmp>/out` (`run_checked` creates the parent of its log before it starts the process, `tools/run_checked.py` line
`log.parent.mkdir(parents=True, exist_ok=True)`, so any capture call leaves that folder).
`test_09a_process_control_is_judged_by_its_exit` registers the key `k` of `test_09a_process_control_keeps_the_key_argv`
(below) and runs `run --keys-dir <tmp>/keys --binary <tmp>/fakeapp --out <tmp>/out`: the main run exits 0, the control run
gets `--fake-exit 1` and exits 1 as declared; it asserts exit 0, the line `green k`, and in `results.json` the record
`{"fails_gate": true, "source": "process"}` of `bad-exit`. `test_09a_evaluate_judges_the_status_files` registers one key
`k` (owner `zz`, gate `ZZ-1`, `argv` `["--resolution", "64x32", "--frames", "1", "--warmup", "0",
"--capture-linear-frame", "0"]`, outputs `["linear"]`, one capture control `{"c": ["--fake-exit", "0"]}`, an `evaluate`
that returns `{"pass": not folder.name.startswith("control-")}`); it runs `run --keys-dir <tmp>/keys --binary
<tmp>/fakeapp --out <tmp>/out` (exit 0), asserts that `<tmp>/out/k/log.txt.status.json` exists, rewrites that file with
`passed` set to false (`json.loads`, then `json.dumps`), runs `evaluate --keys-dir <tmp>/keys --out <tmp>/out` and asserts
exit 6, state `capture-failed` for `k` in the new `results.json`, and its `binary` equal to the `binary` of the
`results.json` it replaced (its key is the standard fixture below).
**Standard fixture key.** A test that does not spell out its fixture registers keys of this form, in the module
`<tmp>/keys/zz.py`, named `k` unless the test names them: owner `zz`, gate `ZZ-1`, `argv` `["--resolution", "64x32",
"--frames", "1", "--warmup", "0", "--capture-linear-frame", "0"]`, outputs `["linear"]`, one capture control
`{"c": ["--fake-exit", "0"]}` and an `evaluate` that returns `{"pass": not folder.name.startswith("control-")}`. With
nothing changed, `run` makes such a key `green` (exit 0): its main folder passes and its control fails the gate.
`test_09a_sequence_with_a_missing_frame_is_capture_failed` changes it to outputs `["sequence"]`, `sequence_frames` 4 and
`argv` `["--resolution", "64x32", "--frames", "4", "--warmup", "0", "--fake-frames", "3"]` (four indices below 4 at
`--capture-every` 1); it asserts exit 6, `capture-failed k` and the reason `sequence wrote 3 files, key declares 4`.
`test_09a_archive_miss_is_counted_and_does_not_fail_the_capture` appends `--fake-miss` to the `argv` and asserts exit 0,
`green k` and `archive_misses` 1; it then runs a second keys folder `<tmp>/keys2` whose key has `--fake-error` in place of
`--fake-miss`, with `--out <tmp>/out2`, and asserts exit 6 and `capture-failed k`. `test_09a_evaluator_named_device_control_is_error`
gives the key an `evaluate` that returns `{"pass": True, "controls": {"c": {"fails_gate": True}}}` on the main folder and
`{"pass": True}` on the control folder; it asserts exit 5, `error k` and the result reason `evaluator returned device
control c`. `test_09a_needs_cycle_is_refused` registers two such keys, `a` with `needs` `["b"]` and `b` with `needs`
`["a"]`, runs `plan --keys-dir <tmp>/keys` and asserts exit 2 and the stderr line `key a: needs cycle`.
Every test that calls `main` with fixture keys passes `--keys-dir <tmp>/keys`, a folder it writes; no test
writes into `tools/f17_keys/` (a test stopped half-way would leave a module there that makes every later `plan` exit 2). `test_09a_process_control_keeps_the_key_argv` needs no process: it registers one fixture key `k` (owner `zz`,
gate `ZZ-1`) with `argv` `["--resolution", "64x32", "--frames", "3", "--warmup", "0", "--capture-linear-frame", "0"]`,
outputs `["linear"]`, an `evaluate` that returns `{"pass": True}` and the single control `{"bad-exit": {"argv": ["--fake-exit", "1"], "expect_exit": 1}}`, runs
`plan --keys-dir <tmp>/keys --out <tmp>/out`, and asserts that the line starting with `CONTROL bad-exit ` holds, parsed with `json.loads`, exactly the list
`["{APP}", "--resolution", "64x32", "--frames", "3", "--warmup", "0", "--capture-linear-frame", "0", "--fake-exit", "1",
"--capture-linear", "<tmp>/out/k/control-bad-exit/engine.pfm"]` (the key's options kept, the control's appended, the
outputs of the control folder last). Under the other reading the list would be `["{APP}", "--fake-exit", "1",
"--capture-linear", …]`, and a reading that hands the dict itself to `apply_control` raises: both fail the assertion.

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/f17_check.py` as a stub: every public name of Contracts exists (`RegistryError`, `validate_spec`, `validate_registry`,
  `apply_control`, `planned_bytes`, `read_pfm`, `differing_pixels`, `read_report`, `sequence_files`, `main(argv) -> int`);
  `validate_spec` and `validate_registry` accept everything, `apply_control` returns `argv` unchanged, `planned_bytes` returns 0, the readers
  return `(0, 0, array.array('f'))`, 0, `{}` and `[]`, and `main` prints nothing and returns 0. Write
  `tools/test_f17_check.py` with the twenty-four tests of the JSON block; every test asserts at least one printed line, file or
  non-zero exit that the stub cannot produce. Fixture key modules are written into a temporary folder `<tmp>/keys` that the
  test passes with `--keys-dir`. `test_09a_real_key_modules_are_well_formed` copies `tools/f17_keys/*.py` into its
  `<tmp>/keys` with one fixture module `zz.py` whose key `zz-no-gate` (a name no key ticket uses) lacks the field `gate` and is valid otherwise (one capture control), runs `main(["plan", "--keys-dir",
  <tmp>/keys])` (exit 2 and the line `key zz-no-gate: missing field gate`), loads `tools/f17_keys` with `f17_registry.load` (read only) and calls
  `validate_spec` on each of its keys (no error; loading `<tmp>/keys` would also return `zz-no-gate`) and asserts no count. The script runs every test inside `try`/`except Exception`, so a test that raises (for example on a mode not written
  yet) is reported as failing and the next test runs; it prints one line `FAIL <name>: <reason>` per failing
  test and a last line `OK` (exit 0) or `FAILED <n>` (exit 1). Write `tools/f17_keys/09a.py`. Register the test in
  `tests/f17/09a.cmake` with `f17_add_python(09a stdlib tools/test_f17_check.py)` (ctest `f17_09a_python`).
- **Red:** `{PY} tools/test_f17_check.py` ends with `FAILED 24`.
- **Green:** after steps 2 to 5 it prints `OK`.
- **Stop if:** `f17_registry.load` does not return the callables of a key dict unchanged (the registry of ticket 02 then
  cannot carry an evaluator); or a test passes against the stub (it asserts nothing the code must produce: rewrite the test,
  do not lower the count).

### Step 2 — Key format, selection, commands and plan mode
- **Do:** Write the `sys.path` rule and the registry load, `validate_spec`, `validate_registry`, the selection and order rule (with `--owner`),
  `apply_control`, the command builder, `planned_bytes` and `plan`.
- **Green:** the tests `plan_starts_no_process`, `outputs_go_to_one_folder_per_run`, `control_tokens_replace_an_option`,
  `process_control_keeps_the_key_argv`, `folder_placeholder_follows_the_run`, `key_without_control_is_refused`,
  `apple9_key_needs_force_family`,
  `sequence_bytes_are_declared`, `plan_owner_selects_and_sums_its_keys`, `key_module_may_import_a_sibling_tool` and
  `real_key_modules_are_well_formed` and `needs_cycle_is_refused` pass (`FAILED 12`); `{PY} tools/f17_check.py plan` exits 0 and ends with
  `TOTAL BYTES 0` while no key is registered.
- **Stop if:** a key module already in `tools/f17_keys/` is refused by `validate_spec` or `validate_registry` (report the key
  and the reason; do not loosen the rule).

### Step 3 — Readers
- **Do:** Write `read_pfm`, `differing_pixels`, `read_report` and `sequence_files`.
- **Green:** `test_09a_pfm_reader_puts_the_top_row_first` passes (`FAILED 11`).
- **Stop if:** the header written at the twelfth anchor differs from the one in Contracts.

### Step 4 — Run mode and the result file
- **Do:** Write `run` as in Contracts: the stale-folder rule, the numpy check, the lock, the process guard, the captures
  with the allowed miss line and its count, the sequence count, then the evaluation and `results.json`.
- **Green:** the tests `sequence_with_a_missing_frame_is_capture_failed`, `needed_key_is_captured_first`,
  `control_that_passes_is_exit_3`, `process_control_is_judged_by_its_exit`, `evaluator_named_device_control_is_error`,
  `evaluator_exception_is_exit_5`,
  `gpu_busy_starts_nothing`, `stale_out_folder_is_moved_aside` and
  `archive_miss_is_counted_and_does_not_fail_the_capture` pass (`FAILED 2`).
- **Stop if:** `run_checked` fails every run of the fake application for a reason that is not in the test (print the
  `failures` list of its status: the fake must then print what `run_checked` requires, the runner is not changed to hide it).

### Step 5 — Evaluate and control modes
- **Do:** Write `evaluate` and `control`.
- **Green:** `control_mode_reads_the_result` and `evaluate_judges_the_status_files` pass: `{PY} tools/test_f17_check.py` prints `OK`.
- **Stop if:** `evaluate` needs a field that `run` did not store in the key folders (store nothing new: report it).

## Done when
ctest `f17_09a_python` passes (`ctest --test-dir build/f16-writer -R "^f17_09a_python$"` after `tools/f16_build.sh f16-writer`, whose configure step picks up `tests/f17/09a.cmake` through the `CONFIGURE_DEPENDS` glob of ticket 02; conventions, "Commands in tickets"; `{PY} tools/test_f17_check.py` → `OK`, 24 tests); `{PY} tools/f17_check.py plan` → exit 0
(writer, L1). No device run belongs to this ticket. The smoke of ticket 09b never starts this runner (its L2 commands are
`{APP}` argv only); the first `run` on the device is the first gate whose command is `tools/f17_check.py run … --wait-lock`:
the keys of ticket 09f, run by the device steps of ticket 07b (CHN-2, CHN-3) and ticket 08b (CHN-10).

## Out of scope
Any key and any evaluator (chain keys: ticket 09f; effect keys: the runner ticket of each effect). The launch-argument
checker (ticket 09c). The smoke at merge (ticket 09b). The generated threshold file (ticket 00b). Runs under the validation
layers (the regression rows of ticket 94 own them).
Untested by design: these rules are written as in Contracts but no test of this ticket covers them, because a wrong
implementation fails loudly or is exercised elsewhere: the numpy check (without it a numpy evaluator raises under `{PY}`:
`error`, exit 5; the numpy keys of tickets 15, 27, 37 and 48 start the runner with `{NPY}`); `binary <path> is not a
file` (without it every run is `capture-failed`, exit 6, `cannot start <binary>`); `bad thresholds file` and the entry
without `value` (the file is ticket 00b's; a broken file otherwise raises, exit 5); the `STALE moved to` line (the move
itself is tested); `--timeout`, the window environment and the working directory of the processes; `needs unknown key`
(the same `validate_registry` path as the tested cycle); an empty control token list (if accepted it repeats the main run
and the key is `non-discriminating`, exit 3); the `sys.modules` alias; the `<key>#<control>` ids of `--argv-json`, read
by the checker of ticket 09c.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: all twenty-four fail by value against the stub (`FAILED 24`); the first in file order is
  `test_09a_plan_starts_no_process`, which finds no `KEY` line in the output of the stub.
- Command that proves the ticket is written: `{PY} tools/test_f17_check.py` printing `OK`; ctest `f17_09a_python` (`ctest --test-dir build/f16-writer -R "^f17_09a_python$"`). Step counts: `FAILED 24`, `12`, `11`, `2`, then `OK`.
- Lock: `gpu_lock.hold` once around the captures, blocking only with `--wait-lock`; never `heavy_lock.py`.
- `tools/` is put on `sys.path` before the key modules load; `plan --owner <id>` prints and sums the keys of one ticket.
- An archive-miss line does not fail a capture; it is counted in `archive_misses`. Any other line with `error:` does.
- A process control whose exit differs from `expect_exit` is recorded with `fails_gate` false: the key is
  `non-discriminating` (exit 3), never `capture-failed`. The busy-GPU test tells the lock's refusal (`GPU busy: `) from the
  per-process guard's (`refusing to start`). The fake application's marker is `<tmp>/fakeapp.marker`; `--fake-frames`
  defaults to 0. Paths are made absolute with `os.path.abspath`; `control` loads the registry like every mode.
- Unspecified fixtures are the standard fixture key (one capture control that fails its gate), so the sequence and archive
  mutants give `green`; the fake matches `--capture-linear` exactly, never as a prefix.
- Stops: a registry that drops callables; a test green against the stub; an existing key module refused; a capture header
  that differs; `run_checked` refusing the fake application; `evaluate` needing unsaved data.
