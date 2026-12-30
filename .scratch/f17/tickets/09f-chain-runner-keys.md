```json plan-ticket
{
 "id": "09f",
 "title": "Runner: tools/f17_chain_check.py and the keys of the chain gates CHN-1, CHN-2, CHN-3 and CHN-10",
 "epic": "F17.0",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "09a",
   "why": "the keys are registered in the format of tools/f17_check.py and its evaluators use read_pfm, read_report and the {FOLDER} element"
  },
  {
   "id": "08d",
   "why": "the evaluator of CHN-10 compares a capture with fixture(name, width, height) of tools/f17_fixtures.py and implements no fixture"
  },
  {
   "id": "01",
   "why": "the identity command of CHN-1 compares with the folders ticket 01 freezes (build/f17-baseline/exact, build/f17-baseline/exact-apple9, build/reference-f17-base, build/f17-base/image_diff); it computes its own sha256 with hashlib and imports nothing from tools/f17_baseline.py"
  },
  {
   "id": "03b",
   "why": "evaluate_absent reads schema_version 14, post.passes and post.pre_exposed of the report 03b defines (its table C); 03b depends on 04, 02 and 03a only, so the edge adds no cycle"
  },
  {
   "id": "03a",
   "why": "the key argv lists hold --post-fixture, --debug-post-corrupt and --bloom, which parse only once 03a has added them ({ARGS} of step 2)"
  },
  {
   "id": "09c",
   "why": "step 2 parses the argv of the ten keys with {ARGS}, the launch_args_check of ticket 09c (ticket 09a is blocked by 02 only, so the edge is not inherited)"
  },
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_09f_python through the helper f17_add_python(... numpy ...) that 02 adds"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "foundation",
 "owns": [
  "tools/f17_chain_check.py",
  "tools/f17_keys/09f.py",
  "tools/test_f17_chain_check.py",
  "tests/f17/09f.cmake"
 ],
 "anchors": [
  {
   "file": "tools/f16_exact.sh",
   "find": "env -u MTL_SHADER_VALIDATION MTL_DEBUG_LAYER=1 $APP ${=CASE[$k]} $COMMON ${=EXTRA:-} --report $O/$k.json --capture $O/$k.png --capture-linear $O/$k.pfm > $O/$k.log 2>&1 || rc=$?",
   "why": "the one command line of an exactness case: API validation on, EXTRA appended, the three files written per case"
  },
  {
   "file": "tools/f16_exact.sh",
   "find": "# Exit: 0 all cases ok, 1 a case failed, 2 usage, 3 another phosphor is running.",
   "why": "the exit codes the identity command reports"
  },
  {
   "file": "tools/visual_check.sh",
   "find": "echo \"visual check: all benches pass\"",
   "why": "the line that proves a run against frozen references differs in 0 pixels"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "def hold(blocking=True, poll=None):",
   "why": "the GPU lock the identity command and the baseline dump take themselves, once around their children, and no other lock"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "options_.captureLinearSignal==11?atmosphere_->readResources().cloudTransmittance:options_.captureLinearSignal==12?visibility_->reactiveMask():f16CaptureSource());",
   "why": "the linear capture of the default signal is attached to the scene colour BEFORE the next statement adds the post processor to the graph: the .pfm of an exactness case cannot see the post chain"
  },
  {
   "file": "tools/f16_exact.sh",
   "find": "  echo \"$k ok $(grep -c -iE 'validation|error' $O/$k.log || true) validation-or-error lines; $(tail -1 $O/$k.log)\"",
   "why": "the line the script prints for a case that ended with status 0: the control reads it for sponza-d2"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "} else if (arg == \"--dump-graph\") {",
   "why": "the existing option that writes the Graphviz dump gate CHN-2 reads"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "error = \"Guide/motion/exposure corruption requires --debug-visibility\";",
   "why": "the existing control of CHN-3, --debug-exposure-corrupt, is accepted only with --debug-visibility"
  }
 ],
 "tests": [
  {
   "id": "test_09f_keys_are_registered_and_valid",
   "level": "L1",
   "mutant": "drop --capture-linear-frame from the fixture keys: f17_check.validate_spec refuses chain-fixture-edge with 'argv lacks --capture-linear-frame'"
  },
  {
   "id": "test_09f_fixture_shift_is_detected",
   "level": "L1",
   "mutant": "pass when fewer than 1 % of the pixels differ: the 1280x720 edge capture shifted by one column (720 pixels, 0.078125 %) passes instead of failing with 720"
  },
  {
   "id": "test_09f_half_rounding_admits_two_values_only",
   "level": "L1",
   "mutant": "admit any value within one half step of the nearest: a patch stored as 0.18017578125 passes instead of failing (admitted: 0.1800537109375 and 0.179931640625)"
  },
  {
   "id": "test_09f_absent_chain_needs_no_post_label",
   "level": "L1",
   "mutant": "search the dump for 'Post pre-exposure' only: a dump that holds the label 'Post bloom down 0' passes instead of failing with 1 occurrence"
  },
  {
   "id": "test_09f_absent_chain_reads_the_report",
   "level": "L1",
   "mutant": "do not read post.passes: a report with post.passes 1 and a clean dump passes instead of failing with 'post.passes 1'"
  },
  {
   "id": "test_09f_dump_must_equal_the_baseline_dump",
   "level": "L1",
   "mutant": "skip the byte comparison when the baseline dump is absent: the evaluator returns pass instead of raising RuntimeError('baseline dump missing')"
  },
  {
   "id": "test_09f_baseline_dump_refuses_two_different_dumps",
   "level": "L1",
   "mutant": "copy the first dump without comparing the two runs: a fake binary that writes its run number into the dump exits 0 and leaves graph.dot instead of exiting 1 without it"
  },
  {
   "id": "test_09f_every_exposure_line_must_pass",
   "level": "L1",
   "mutant": "judge the last EXPOSURE line only: a log whose third of eight lines ends with FAIL passes instead of failing"
  },
  {
   "id": "test_09f_exposure_lines_are_compared_as_text",
   "level": "L1",
   "mutant": "compare the number of lines: a log whose adapted value differs in the sixth decimal on one line passes instead of failing with 'line 5 differs'"
  },
  {
   "id": "test_09f_identity_needs_pfm_and_png",
   "level": "L1",
   "mutant": "compare the .pfm files only: a case whose image_diff exits 1 is printed IDENTICAL and the command exits 0 instead of 1"
  },
  {
   "id": "test_09f_identity_control_is_judged_by_the_png",
   "level": "L1",
   "mutant": "require the .pfm of sponza-d2 to differ as well: with an equal .pfm and image_diff exit 1 the command prints 'control not detected' and exits 0 instead of 'CONTROL FAILS sponza-d2' and exit 1"
  },
  {
   "id": "test_09f_identity_control_reads_the_case_line_not_the_status",
   "level": "L1",
   "mutant": "require status 0 of tools/f16_exact.sh under --control: with status 1, the line 'sponza-d2 ok' and the line 'grid-sky FAILED (exit 1)' the command exits 6 instead of judging sponza-d2"
  },
  {
   "id": "test_09f_identity_holds_the_lock_and_wraps_no_child",
   "level": "L1",
   "mutant": "start each script through tools/gpu_lock.py: the argv the fake runner receives starts with python3 -I tools/gpu_lock.py instead of env SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0, and with the process-list fixture naming a running phosphor the command starts a script instead of exiting 4"
  },
  {
   "id": "test_09f_identity_control_counts_sponza_d2_only",
   "level": "L1",
   "mutant": "call the control detected when any case differs: with only cornell-restir different the command prints CONTROL FAILS and exits 1 instead of 'control not detected' and 0"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The four chain gates that tickets 07b and 08b declare (CHN-1, CHN-2, CHN-3, CHN-10) each become one command with an exit
status: three through keys of `tools/f17_check.py`, the identity gate through `tools/f17_chain_check.py identity`.

## Contracts

**Who owns what (conventions rule R4; open item E1).** The gate objects — metric, threshold, control — stay in tickets 07b
(CHN-1, CHN-2, CHN-3) and 08b (CHN-10): this ticket declares no gate. It owns the keys, the evaluators and the commands the
`argv` and `control_argv` of those gate objects call. Every evaluator follows the contract of ticket 09a
(`evaluate(context, name, spec, folder) -> {"pass", "reason", "metrics", "controls"}`, no process, no lock).

**Base argv** (the `argv` of smoke CHN-S1 of ticket 07b without the binary, copied here; step 2 stops if it changed):
`BASE = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off",
"--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise",
"off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep",
"--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync"]`.
`EXPOSURE = ["--scene", "procedural", "--bench", "2", "--post", "--upscaler", "native", "--auto-exposure",
"--debug-visibility", "--resolution", "640x360", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui",
"--no-vsync", "--offscreen", "--pipeline-sync"]` (the `argv` of gate CHN-3 of ticket 07b without `--bloom on`).

**Keys of `tools/f17_keys/09f.py`** (`owner` `"09f"`):

| key | gate | argv | outputs | controls | evaluator | other fields |
|---|---|---|---|---|---|---|
| `chain-absent` | CHN-2 | `BASE + ["--dump-graph", "{FOLDER}/graph.dot"]` | `report` | `identity-offset`: `["--debug-post-corrupt", "identity-offset"]` | `evaluate_absent` | — |
| `chain-exposure-plain` | CHN-3 | `EXPOSURE` | none | `exposure-corrupt`: `{"argv": ["--debug-exposure-corrupt"], "expect_exit": 1, "expect_regex": "\\| FAIL$"}` | `evaluate_exposure` | `cpu_controls` true |
| `chain-exposure-repeat` | CHN-3 | `EXPOSURE` | none | the same | `evaluate_exposure` | `needs` `chain-exposure-plain`, `cpu_controls` true |
| `chain-exposure-bloom` | CHN-3 | `EXPOSURE + ["--bloom", "on"]` | none | the same | `evaluate_exposure` | `needs` `chain-exposure-plain`, `cpu_controls` true |
| `chain-fixture-<f>` for `<f>` in `impulse`, `edge`, `focus-chart`, `motion-bars`, `gamut-chart`, `impulse-sweep` | CHN-10 | `BASE + ["--post-fixture", "<f>", "--capture-linear-frame", "0", "--capture-linear-signal", "post-input"]` | `linear` | `fixture-shift`: `["--debug-post-corrupt", "fixture-shift"]` | `evaluate_fixture` | `numpy` true |

Ten keys. The `expect_regex` of the process control is the expression backslash, bar, space, `FAIL`, end of line (a
Python raw string `r"\| FAIL$"`). The two corruption names are the ones rule R3 freezes (`identity-offset`, `fixture-shift`); this ticket adds no
name to the closed list. Every option above exists in the parser today or is added by ticket 03a (`--post-fixture`,
`--debug-post-corrupt`, `--bloom`, the signal `post-input`).

**`evaluate_absent` (CHN-2).** Reads `folder/graph.dot` and `folder/report.json`. `n` = the number of occurrences of the
five characters `Post ` (capital P, a trailing space) in the dump. Passes only when `n == 0`, the report has
`schema_version == 14`, `post.passes == 0` and `post.pre_exposed == false` (the schema number and the two field names are
those of ticket 03b, table C: `post.passes` counts the declared passes named `Post …`, `post.pre_exposed` is true when the
chain is active in the last compiled graph (ticket 07b: `report.post.preExposed = postChain_ && postChain_->plan().active;`,
so it is true in fixture mode too, where the fixture pass replaces `Post pre-exposure`); step 1 stops when 03b names them
otherwise), and the dump is byte-identical to the baseline
dump `<repo>/build/f17-chain-baseline/graph.dot`. A missing baseline dump raises `RuntimeError("baseline dump missing: run
tools/f17_chain_check.py baseline-dump")` (state `error` of the runner: the gate was not judged). `reason` names the first
check that failed (`<n> occurrences of 'Post '`, `post.passes <v>`, `post.pre_exposed true`, `schema_version <v>`, `dump
differs from the baseline dump`); `metrics` = `{"post_labels": n, "passes": v, "dump_sha256": hex}`. On the control folder
the same function runs and must return `pass` false: the control adds the pass `Post pre-exposure`.

**`evaluate_exposure` (CHN-3).** Reads `folder/log.txt`; `lines(folder)` = the lines that start with `EXPOSURE view 0 |`,
in order. Passes only when there is at least one such line, every one ends with `| PASS`, and — when the key has `needs` —
`lines(folder)` equals `lines(context["out"] / "chain-exposure-plain")` as a list of strings; the first difference is
reported as `line <k> differs` (1-based) or `line count <a> != <b>`. It returns one evaluator control,
`"one-character"`: the same comparison is repeated with the last digit of the first line of its own list replaced by
another digit (9 → 8, any other → 9), against the unmodified list; `fails_gate` is true when that comparison reports a
difference. So the comparison is shown to see one character, on the data of the run. `chain-exposure-repeat` is the A/A
row: the same argv as `chain-exposure-plain` must print the same lines, otherwise the comparison of `chain-exposure-bloom`
means nothing (ticket 07b: "the two A runs are compared first").

**`evaluate_fixture` (CHN-10).** The fixture name is the element after `--post-fixture` in `spec["argv"]`, the size the
element after `--resolution`. `M = f17_fixtures.fixture(name, width, height)["color"]` (float32). The capture
`folder/engine.pfm` is read with `f17_check.read_pfm` and viewed as a float32 array `C` of shape (H, W, 3); another size
fails with `capture is <w>x<h>`. The signal is stored in RGBA16Float, so a captured component is a half value. A component
is admitted when it equals `float32(nearest(m))` or `float32(toward_zero(m))`, the two half values a conversion of `m` may
produce (round to nearest even, or truncation toward zero; when `m` is itself a half value the two coincide):
`nearest = M.astype(numpy.float16)`; `toward_zero` = `nearest` where `abs(nearest) <= abs(M)`, else
`numpy.nextafter(nearest, numpy.float16(0))`. A pixel differs when one of its three components is not admitted. `pass` =
0 differing pixels; `metrics` = `{"differing_pixels": n, "inexact_components": k}` with `k` the number of components of `M`
that are not half values (0 for every fixture except `gamut-chart`); `reason` = `<n> pixels differ` when `n > 0`. This
closes the open threshold of CHN-10 for `gamut-chart` without a measured tolerance: the bound is the set of two admitted
values per component. Literals of the tests (`python3 -c "import struct; b=struct.unpack('<H', struct.pack('<e', 0.18000000715255737))[0]; g=lambda k: struct.unpack('<e', struct.pack('<H', k))[0]; print(b, g(b), g(b-1), g(b+1), 720/(1280*720)*100)"`
→ `12739 0.1800537109375 0.179931640625 0.18017578125 0.078125`): for the patch value 0.18000000715255737 the nearest half
is 0.1800537109375 and the one toward zero 0.179931640625; 0.18017578125 is the next half above and is not admitted. The
`edge` image at 1280 × 720 shifted by one column differs from the mirror in one column, 720 pixels.

**Command `baseline-dump`** — `{PY} tools/f17_chain_check.py baseline-dump --binary build/f17-base/phosphor [--out
build/f17-chain-baseline]`: the baseline dump of CHN-2. Under ONE `gpu_lock.hold(blocking=True)` it runs the baseline
binary of ticket 01 twice with `BASE + ["--dump-graph", <out>/run-<k>.dot]` through `run_checked` (expected exit 0), with
`env` = the caller's environment plus `SDL_MAC_BACKGROUND_APP=1` and `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` (owner rule of
2026-12-10: a test window never takes the front; the rule of tickets 01, 09a and 09b). When
the two files have the same bytes it copies one to `<out>/graph.dot` and prints `baseline dump: <n> bytes sha256 <hex>`
(exit 0); otherwise it prints `baseline dump differs between two runs of one binary`, leaves no `graph.dot` and exits 1
(the dump then holds something that changes from run to run, and CHN-2 cannot compare bytes: reported, not worked around).
The folder is outside `build/f17-baseline/` on purpose: gate CHN-0 of ticket 01 reports every file that appears inside a
listed folder as `EXTRA`. `<out>` that holds a `graph.dot` already is exit 2.

**Command `identity`** (CHN-1) — `{PY} tools/f17_chain_check.py identity --binary PATH --out DIR [--baseline build]
[--family native|apple9]... [--control] [--wait-lock]`. The captures of CHN-1 were frozen by two shell scripts with the
validation layer on, and captures are comparable only in the same mode; the command therefore starts the same two scripts
and never rebuilds their command lines. `<B>` is the folder of `PATH`.

*Lock and environment.* The command takes ONE `with gpu_lock.hold(blocking=<--wait-lock given>):` (fourth anchor) around
all its children and no other lock; `GpuBusy` → exit 4 before any child. The two scripts take no lock themselves (read in
their source for ticket 01), so they are started directly, never through `tools/gpu_lock.py` (a child wrapped in it would
wait for the file this command holds) and never under `tools/heavy_lock.py` (a correctness run; lesson of the F16
closure). `--wait-lock` is also the mark by which the gate runner of ticket 00b keeps the lock wait outside the time limit
of the gate. Every child argv starts with `"env", "SDL_MAC_BACKGROUND_APP=1", "SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0"` (owner
rule of 2026-12-10; `tools/visual_check.sh` opens windows), followed by the variables below.

For each family (default: `native`, then `apple9`):
1. `[<env head>, "BENCH8_ARGS=--instances 100000", "EXTRA_ARGS=<e>", "bash", "tools/visual_check.sh", "<B>",
   "<baseline>/reference-f17-base<suffix>"]` must exit 0 and print the line of the third anchor; otherwise
   `VISUAL <family> FAILED`.
2. `[<env head>, "EXTRA=<e>", "zsh", "tools/f16_exact.sh", "<B>", "<DIR>/exact<suffix>"]` must exit 0 (second anchor);
   otherwise `EXACT <family> exit <n>` and exit 6.
3. for each of the five cases `cornell-clustered-ssr`, `cornell-restir`, `grid-sky`, `manylights-restir`, `sponza-d2`: the
   sha256 of `<DIR>/exact<suffix>/<case>.pfm` (computed by this command with `hashlib.sha256` over the file bytes; nothing is
   imported from `tools/f17_baseline.py`, whose `write`, `verify` and `diff` are commands, not a library) equals that of
   `<baseline>/f17-baseline/exact<suffix>/<case>.pfm`, and
   `["<baseline>/f17-base/image_diff", <baseline png>, <new png>]` exits 0. One line per case: `IDENTICAL <family> <case>`
   or `DIFFERENT <family> <case> <pfm|png|pfm png>`.
`<suffix>` is empty for `native` and `-apple9` for `apple9`; `<e>` is empty for `native` and `--force-family apple9
--pipeline-sync` for `apple9`. Last line `identity: <n> cases identical, <d> different, visual check <pass|FAIL>`; exit 0
only when `d == 0` and both visual checks passed, else 1; exit 2 for a usage error or a missing baseline folder; exit 4 for a busy GPU. A `DIR` that exists and is not empty is
renamed to `DIR.stale-<k>` first (the smallest `k` ≥ 1 not in use, the rule of the runner of ticket 09a; nothing is
deleted; conventions rule R10).

*The control (review 09f-r1, B1 and m3).* With `--control` only the family `native` runs, step 1 is skipped, `<e>` is
`--debug-post-corrupt identity-offset`, and only `sponza-d2` is judged — the one case with `--post` in the baseline.
What can show the corruption is the `.png` alone. The `.pfm` of an exactness case is the default linear signal, the scene
radiance: the engine attaches that capture before it adds the post processor to the graph (fifth anchor), and
`identity-offset` acts inside the chain, so the `.pfm` of `sponza-d2` is bit-identical with and without it. The `.png` is
the presented image, after the chain. The control is therefore judged in this order:
- the script may end with status 0 or 1 (the option implies `--post` for the four cases that never ran with it; if one of
  them ends non-zero the script exits 1, which says nothing about `sponza-d2`). Its output must hold a line that starts
  with `sponza-d2 ok ` (sixth anchor); otherwise `EXACT control: sponza-d2 did not end with status 0` and exit 6. Any
  other status of the script (2, 3) is exit 6;
- the sha256 of `sponza-d2.pfm` must EQUAL the baseline's; a different `.pfm` is `control invalid: sponza-d2.pfm differs
  (the capture before the chain changed)` and exit 6: the run did not show what the control is for;
- `image_diff` on the two `.png` files: exit 1 → `CONTROL FAILS sponza-d2` and exit 1; exit 0 → `control not detected` and
  exit 0; any other status → exit 6.
That an offset of 1/255 added by the pre-exposure pass changes at least one 8-bit pixel of the presented `sponza-d2` image
is `open:the status of image_diff in the first device run of the control (ticket 07b, gate CHN-1)`; if it prints `control
not detected`, the corruption of ticket 06 is too small for this capture and the control of CHN-1 must use another
(reported, not worked around here).

Every child is started through one injectable function `runner(argv, cwd) -> (exit, output)`; the unit tests replace it,
and they use the lock variables of ticket 09a (`F16_GPU_LOCK_FILE`, `F16_GPU_LOCK_PS_FILE`).

**What the gate objects call** (taken literally by tickets 07b and 08b; `build/f17-check/...` may be replaced by `{OUT}`):

| gate | `argv` | `control_argv`, `control_expect_exit` 1 |
|---|---|---|
| CHN-1 | `["{PY}", "tools/f17_chain_check.py", "identity", "--binary", "{APP}", "--out", "build/f17-check/CHN-1", "--wait-lock"]` | the same with `"build/f17-check/CHN-1-control"` as the folder and `"--control"` before `"--wait-lock"` |
| CHN-2 | `["{PY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/CHN-2", "--only", "chain-absent", "--wait-lock"]` | `["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/CHN-2", "--key", "chain-absent", "--control", "identity-offset"]` |
| CHN-3 | the same form with `--only chain-exposure-plain --only chain-exposure-repeat --only chain-exposure-bloom` and `build/f17-check/CHN-3` | `control` with `--key chain-exposure-bloom --control exposure-corrupt` |
| CHN-10 | `["{NPY}", "tools/f17_check.py", "run", ...]` with the six `--only chain-fixture-<f>` and `build/f17-check/CHN-10` | `control` with `--key chain-fixture-edge --control fixture-shift` |

The runner already exits 3 when any control of a selected key does not fail, so the `control_argv` row repeats, as a
separate command, a check the gate command made. The control text of gate CHN-1 in ticket 07b says it for the reason above: the `.png` of `sponza-d2` must differ
(`image_diff` exit 1) and its `.pfm` must stay equal.

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `tools/f17_chain_check.py` as a stub: `evaluate_absent`, `evaluate_exposure` and `evaluate_fixture` return
  `{"pass": True}`, and `main(argv)` accepts `identity` and `baseline-dump` with their options, starts nothing, prints
  nothing and returns 0. Write `tools/f17_keys/09f.py` with `KEYS = {}`. Write `tools/test_f17_chain_check.py` with the
  fourteen tests of the JSON block: captures, dumps, reports and logs are files the test writes into a temporary folder
  (captures as PFM, byte by byte with `struct`); the `runner` of `identity` and the binary of `baseline-dump` are fakes
  written by the test; every test asserts at least one failing input. The script runs every test, prints one line
  `FAIL <name>: <reason>` per failing test and a last line `OK` (exit 0) or `FAILED <n>` (exit 1). Register it in
  `tests/f17/09f.cmake` with `f17_add_python(09f numpy tools/test_f17_chain_check.py)` (ctest `f17_09f_python`).
- **Red:** `{NPY} tools/test_f17_chain_check.py` ends with `FAILED 14`: the key set is empty, the three evaluators pass
  the inputs they must fail and raise nothing, and the two commands exit 0 without a line.
- **Green:** after steps 2 to 5.
- **Stop if:** a test passes against the stub.

### Step 2 — The keys
- **Do:** Write the ten keys of Contracts in `tools/f17_keys/09f.py` (the evaluators imported from `f17_chain_check`).
- **Green:** `test_09f_keys_are_registered_and_valid` passes (`FAILED 13`); `{PY} tools/f17_check.py plan --only
  chain-absent --argv-json build/f17-args/09f.json` exits 0, and the same with every other key name; `{ARGS}` on each
  written file prints `ACCEPT` for the run and for every control and no `NOTE` line.
- **Stop if:** `{ARGS}` refuses an entry (print its line: an option name or a closed-list name differs from ticket 03a);
  or the `argv` of CHN-S1 or of CHN-3 in the text of ticket 07b on the phase branch
  (`git show phase/f17:.scratch/f17/tickets/<file of ticket 07b>`; the ticket itself is merged after this one, it is
  blocked by it) differs from `BASE` or `EXPOSURE` (report both lists).

### Step 3 — The fixture evaluator
- **Do:** Write `evaluate_fixture` as in Contracts.
- **Green:** `fixture_shift_is_detected` and `half_rounding_admits_two_values_only` pass (`FAILED 11`).
- **Stop if:** `numpy.nextafter` on float16 is not available in the interpreter of `{NPY}` (report the numpy version).

### Step 4 — The dump and exposure evaluators and the baseline dump
- **Do:** Write `evaluate_absent`, `evaluate_exposure` and the command `baseline-dump`.
- **Green:** the six tests `absent_chain_needs_no_post_label`, `absent_chain_reads_the_report`,
  `dump_must_equal_the_baseline_dump`, `baseline_dump_refuses_two_different_dumps`, `every_exposure_line_must_pass` and
  `exposure_lines_are_compared_as_text` pass (`FAILED 5`).
- **Stop if:** `rg -n "\"Post " src` lists, at the base of this ticket, a string that is a pass or texture label (when
  this ticket was written it listed three exception messages of `src/platform/metal/post_processor.cpp` and no label; a
  label of the existing code that starts with `Post ` would keep the count of CHN-2 above 0: report it); or
  `rg -n -F "BENCH_REPORT_SCHEMA_VERSION = 14" src/diagnostics/bench_report.h` finds nothing, or `rg -c -F "pre_exposed"
  src/diagnostics/bench_report.cpp` finds nothing (ticket 03b, merged before this one, writes both; its doctest
  `tests/f17/test_f17_report.cpp` asserts `passes` 0 and `pre_exposed` false inside the `post` object of a default report —
  read it for the exact key names). Report what 03b wrote; do not rename the fields in the evaluator.

### Step 5 — The identity command
- **Do:** Write the command `identity` as in Contracts.
- **Green:** `{NPY} tools/test_f17_chain_check.py` prints `OK`.
- **Stop if:** the case list of `tools/f16_exact.sh` is not the five names of Contracts
  (`rg -c "^CASE\[" tools/f16_exact.sh` must print 5).

## Done when
ctest `f17_09f_python` passes (`{NPY} tools/test_f17_chain_check.py` → `OK`, 14 tests); `{ARGS}` accepts the planned argv
of the ten keys (step 2). Writer, L1. No device run belongs to this ticket: the four gates run in the device steps of
tickets 07b and 08b, after the orchestrator has run `baseline-dump` once.

## Out of scope
The gate objects, their thresholds and their device steps (tickets 07b, 08b). The fixtures (tickets 08a, 08d). The smokes
CHN-S1 … CHN-S5 (`tools/f17_smoke.py`, ticket 09b). The identity of the whole phase at the final tip (ticket 90, which may
call `identity` again; the grading lane relies on that run, on a tip that contains ticket 46, for "identity with grain 0"
in place of its dropped gate LNS-R0 — the case `sponza-d2` is the one with `--post`). Any key of an effect.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `test_09f_keys_are_registered_and_valid`, failing by value against the stub (no key named
  `chain-absent`); the script ends with `FAILED 14`.
- Command that proves the ticket is written: `{NPY} tools/test_f17_chain_check.py` printing `OK` (ctest `f17_09f_python`).
- Which gate runs how: CHN-2, CHN-3 and CHN-10 are keys of `tools/f17_check.py`; CHN-1 is the command `identity`, which
  holds `gpu_lock.hold` once (waiting with `--wait-lock`) and starts `tools/visual_check.sh` and `tools/f16_exact.sh`
  directly.
- Control of CHN-1: the `.png` of `sponza-d2` must differ and its `.pfm` must stay equal (it is taken before the chain);
  the script may exit 1, the line `sponza-d2 ok` decides.
- Half values: a captured component must be the nearest half of the mirror value or the half toward zero, nothing else.
- Stops: a test green against the stub; an argv `{ARGS}` refuses; a changed smoke argv in ticket 07b; no `nextafter` for
  float16; a pass label with `Post ` outside F17; report fields of ticket 03b named otherwise; another case list in
  `tools/f16_exact.sh`.
