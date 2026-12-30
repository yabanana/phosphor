```json plan-ticket
{
 "id": "94",
 "title": "Regression rows at the tip with every F17 effect on: suites, syntax check, validation and graph debug modes, resize, leaks, hot reload, archive scenarios, the F16 report on schema 14, allocations",
 "epic": "F17.9",
 "kind": "gate",
 "roadmap": [
  "F17.1",
  "F17.2",
  "F17.3",
  "F17.4",
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "92",
   "why": "the reference build is the tip build with the committed pipeline script; its test file holds the control case of the suite rows"
  },
  {
   "id": "90",
   "why": "the captures with every effect off are shown identical first: a difference in these rows is then a matter of the effects being on"
  },
  {
   "id": "90b",
   "why": "the keys tip-resize, tip-report-* and the commands leaks (with --wait-lock) and options --all (the eighteen option tokens of the visual rows)"
  },
  {
   "id": "93b",
   "why": "the keys budget-memory-off and budget-memory of gate CHN-8j"
  },
  {
   "id": "54b",
   "why": "the default chain mode is final: 'every effect on' means the mode the binary runs after the fused-pass verdict"
  },
  {
   "id": "49b",
   "why": "the lens gates are closed: a defect found there changes the display kernel the references of step 2 are taken with"
  },
  {
   "id": "01",
   "why": "build/reference-f17-base holds the Release reference of bench 1 the archive scenarios need"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "closure",
 "owns": [],
 "anchors": [
  {
   "file": "tools/visual_check.sh",
   "find": "visual check: all benches pass",
   "why": "the last line of a green visual check: the expected text of gates CHN-8d0 to CHN-8d3"
  },
  {
   "file": "tools/syntax_check_macos.sh",
   "find": "#   --strict  a failure of a KNOWN_FAIL file counts too (the record view: 48 of 49 files pass on the f16-base tree).",
   "why": "the control of the syntax row: with --strict the one known failing file makes the script exit 1"
  },
  {
   "file": "tools/hot_reload_check.sh",
   "find": "echo \"hot reload check: all pass\"",
   "why": "the last line of the hot-reload battery; its watcher part exists in a Debug build only"
  },
  {
   "file": "tools/archive_check.sh",
   "find": "#   a        foreign-OS archive from $CI_ARCHIVE (e.g. the pipeline-archive-",
   "why": "scenario a expects every lookup to be unavailable: given the build's own valid archive it fails, which is the control of gate CHN-8i"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "command_step(\"23.3\", \"leaks of an OIT rig\", leaks, expect_regex=r\": 0 leaks for 0 total leaked bytes\")",
   "why": "the F16 row judged the total of the process; nothing attributes a leak to symbols of one phase"
  }
 ],
 "tests": [],
 "gates": [
  {
   "id": "CHN-8a",
   "level": "L1",
   "metric": "ctest over the Release writer build rebuilt at the tip: the doctest binary and every registered Python suite of the tools",
   "threshold": "0 tests failed (the line '100% tests passed, 0 tests failed out of <n>')",
   "threshold_value": 0,
   "control": "the same command with F17_CONTROL_FAIL=1 in the environment: the control case of ticket 92 fails and ctest must report failed tests",
   "argv": [
    "ctest",
    "--test-dir",
    "build/f16-writer",
    "--output-on-failure",
    "-j",
    "4"
   ],
   "expect_exit": 0,
   "expect_regex": "^100% tests passed, 0 tests failed out of [0-9]+$",
   "control_argv": [
    "env",
    "F17_CONTROL_FAIL=1",
    "ctest",
    "--test-dir",
    "build/f16-writer",
    "--output-on-failure",
    "-j",
    "4"
   ],
   "control_expect_regex": "[1-9][0-9]* tests failed out of [0-9]+",
   "timeout": 1800
  },
  {
   "id": "CHN-8b",
   "level": "L1",
   "metric": "the doctest binary of the sanitizer build (preset f16-writer-asan, folder build/f16-writer-asan) rebuilt at the tip, through ctest",
   "threshold": "0 tests failed and no sanitizer report (a report makes the binary exit non-zero)",
   "threshold_value": 0,
   "control": "the same command with F17_CONTROL_FAIL=1: ctest must report a failed test",
   "argv": [
    "ctest",
    "--test-dir",
    "build/f16-writer-asan",
    "-R",
    "^phosphor_tests$",
    "--output-on-failure"
   ],
   "expect_exit": 0,
   "expect_regex": "^100% tests passed, 0 tests failed out of [0-9]+$",
   "control_argv": [
    "env",
    "F17_CONTROL_FAIL=1",
    "ctest",
    "--test-dir",
    "build/f16-writer-asan",
    "-R",
    "^phosphor_tests$",
    "--output-on-failure"
   ],
   "control_expect_regex": "[1-9][0-9]* tests failed out of [0-9]+",
   "timeout": 3600
  },
  {
   "id": "CHN-8c",
   "level": "L1",
   "metric": "the Metal syntax check of the writer build at the tip: files that fail outside the one known file",
   "threshold": "0 (the script exits 0 and its last line reports 1 failed, 1 known)",
   "threshold_value": 0,
   "control": "the same check with --strict: the known failing file counts and the script must exit 1 (the check sees a file that does not compile)",
   "argv": [
    "{SYNTAX}"
   ],
   "expect_exit": 0,
   "expect_regex": "^syntax check: [0-9]+ files, 1 failed \\(1 known\\), [0-9]+ warnings$",
   "control_argv": [
    "{SYNTAX}",
    "--strict"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^syntax check: [0-9]+ files, 1 failed \\(1 known\\), [0-9]+ warnings$",
   "timeout": 1800
  },
  {
   "id": "CHN-8r",
   "level": "L3",
   "metric": "tools/visual_check.sh --update on the reference build under API and shader validation, the eight procedural benches with every F17 effect on (the eighteen tokens of options --all, ticket 90b) and no debug flag: the references of gates CHN-8d0 to CHN-8d3, written into build/f17-gates/94/CHN-8r/out/ref at the commit under test (review finding 94/M1: the references are a row of the battery, retaken whenever the battery reruns at a new commit); a run that fails or prints a log line outside the allowlist of the script keeps the old reference and counts as a failure",
   "threshold": "8 references written, 0 failed runs (the script prints 'visual check: all benches pass' and exits 0); the first run of this configuration (every F17 option implies --post, hence the visibility and mesh paths, under shader validation)",
   "threshold_value": 0,
   "control": "the same command with --bloom-dirt naming CMakeLists.txt, a file that opens and is no image (the decode refusal of ticket 14: every run exits 1): every bench must be a failure and the script must exit 1; the script copies a capture over a reference only after a clean run, so the control leaves the references of the gate untouched. It catches a reference row that reports green while its runs fail",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "{OUT}/ref",
    "--update"
   ],
   "expect_exit": 0,
   "expect_regex": "^visual check: all benches pass$",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt CMakeLists.txt --bloom-dirt-intensity 1",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "{OUT}/ref",
    "--update"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^visual check: [1-9][0-9]* failure\\(s\\)$",
   "timeout": 1800
  },
  {
   "id": "CHN-8d0",
   "level": "L3",
   "metric": "tools/visual_check.sh on the reference build under API and shader validation, the eight procedural benches with every F17 effect on, no debug flag (the reference run repeated): pixels that differ from the references gate CHN-8r took at the same commit with the effects on and no debug flag (build/f17-gates/94/CHN-8r/out/ref), and log lines outside the allowlist of the script",
   "threshold": "0 px in every bench and no unexpected line (the script prints 'visual check: all benches pass' and exits 0)",
   "threshold_value": 0,
   "control": "the same command with --debug-post-corrupt bloom-weights appended to EXTRA_ARGS (a name of the closed list of ticket 03a whose need, the bloom, is in the option set): at least one bench must differ and the script must exit 1",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "expect_exit": 0,
   "expect_regex": "^visual check: all benches pass$",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 --debug-post-corrupt bloom-weights",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "bench [1-8]: [1-9][0-9]* of [0-9]+ pixels differ",
   "timeout": 1800
  },
  {
   "id": "CHN-8d1",
   "level": "L3",
   "metric": "tools/visual_check.sh on the reference build under API and shader validation, the eight procedural benches with every F17 effect on and --debug-graph-transients: pixels that differ from the references gate CHN-8r took at the same commit with the effects on and no debug flag (build/f17-gates/94/CHN-8r/out/ref), and log lines outside the allowlist of the script",
   "threshold": "0 px in every bench and no unexpected line (the script prints 'visual check: all benches pass' and exits 0)",
   "threshold_value": 0,
   "control": "the same command with --debug-post-corrupt bloom-weights appended to EXTRA_ARGS (a name of the closed list of ticket 03a whose need, the bloom, is in the option set): at least one bench must differ and the script must exit 1",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 --debug-graph-transients",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "expect_exit": 0,
   "expect_regex": "^visual check: all benches pass$",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 --debug-graph-transients --debug-post-corrupt bloom-weights",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "bench [1-8]: [1-9][0-9]* of [0-9]+ pixels differ",
   "timeout": 1800
  },
  {
   "id": "CHN-8d2",
   "level": "L3",
   "metric": "tools/visual_check.sh on the reference build under API and shader validation, the eight procedural benches with every F17 effect on and --debug-split-encoding: pixels that differ from the references gate CHN-8r took at the same commit with the effects on and no debug flag (build/f17-gates/94/CHN-8r/out/ref), and log lines outside the allowlist of the script",
   "threshold": "0 px in every bench and no unexpected line (the script prints 'visual check: all benches pass' and exits 0)",
   "threshold_value": 0,
   "control": "the same command with --debug-post-corrupt bloom-weights appended to EXTRA_ARGS (a name of the closed list of ticket 03a whose need, the bloom, is in the option set): at least one bench must differ and the script must exit 1",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 --debug-split-encoding",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "expect_exit": 0,
   "expect_regex": "^visual check: all benches pass$",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 --debug-split-encoding --debug-post-corrupt bloom-weights",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "bench [1-8]: [1-9][0-9]* of [0-9]+ pixels differ",
   "timeout": 1800
  },
  {
   "id": "CHN-8d3",
   "level": "L3",
   "metric": "tools/visual_check.sh on the reference build under API and shader validation, the eight procedural benches with every F17 effect on and --debug-async-compute: pixels that differ from the references gate CHN-8r took at the same commit with the effects on and no debug flag (build/f17-gates/94/CHN-8r/out/ref), and log lines outside the allowlist of the script",
   "threshold": "0 px in every bench and no unexpected line (the script prints 'visual check: all benches pass' and exits 0)",
   "threshold_value": 0,
   "control": "the same command with --debug-post-corrupt bloom-weights appended to EXTRA_ARGS (a name of the closed list of ticket 03a whose need, the bloom, is in the option set): at least one bench must differ and the script must exit 1",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 --debug-async-compute",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "expect_exit": 0,
   "expect_regex": "^visual check: all benches pass$",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "BENCH8_ARGS=--instances 100000",
    "EXTRA_ARGS=--bloom on --dof on --motion-blur on --chromatic-aberration 0.5 --vignette 0.5 --grade-lut tools/testdata/f17_identity33.cube --grain 0.5 --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 --debug-async-compute --debug-post-corrupt bloom-weights",
    "bash",
    "tools/visual_check.sh",
    "build/f16-reference",
    "build/f17-gates/94/CHN-8r/out/ref"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "bench [1-8]: [1-9][0-9]* of [0-9]+ pixels differ",
   "timeout": 1800
  },
  {
   "id": "CHN-8e",
   "level": "L3",
   "metric": "leaks --atExit on a 300-frame run with every F17 effect on (command leaks of tools/f17_tip_check.py, ticket 90b, which takes the GPU lock itself with --wait-lock: review finding 94/m2; the lens dirt of ticket 14 is in the option set, so its texture is loaded and released): leaks and leaked bytes of the whole process",
   "threshold": "0 leaks for 0 total leaked bytes, and the run ends with EXIT 0",
   "threshold_value": 0,
   "control": "command leaks --control: the same detector on a probe program that drops sixteen allocated blocks must report leaks (exit 1); a detector that reports none is not trusted",
   "argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leaks",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}/leaks",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^LEAKS 0 leaks, 0 bytes$",
   "control_argv": [
    "{PY}",
    "tools/f17_tip_check.py",
    "leaks",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}/leaks-control",
    "--control"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS leaks [1-9][0-9]* leaks",
   "timeout": 900
  },
  {
   "id": "CHN-8f",
   "level": "L3",
   "metric": "a 120-frame run with every F17 effect on and --resize-every 50 (keys tip-resize-still and tip-resize of ticket 90b): the number of 'Render graph compiled:' lines against the run without resize, post.passes of both, exit status",
   "threshold": "at least two more compilations than the still run, the same post.passes, both runs exit 0",
   "control": "the runner control still of key tip-resize (--resize-every 0: the window never changes): the count equals the still run's and the evaluator must fail",
   "argv": [
    "{PY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "tip-resize",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "tip-resize",
    "--control",
    "still"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS tip-resize still",
   "timeout": 900
  },
  {
   "id": "CHN-8g",
   "level": "L3",
   "metric": "the conditions of the F16 gate 03-REPORT on reports of the tip (keys tip-report-visibility and tip-report-forward of ticket 90b): schema_version, the transparency, particles and decals fields, the memory categories, and the absence of the object post without any F17 option",
   "threshold": "every condition holds with schema_version 14 (ticket 03b) and no post object",
   "control": "the evaluator control schema-13 of key tip-report-visibility: the same check on a copy of the report with schema_version 13 must fail",
   "argv": [
    "{PY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "tip-report-visibility",
    "--only",
    "tip-report-forward",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "tip-report-visibility",
    "--control",
    "schema-13"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS tip-report-visibility schema-13",
   "timeout": 600
  },
  {
   "id": "CHN-8h",
   "level": "L3",
   "metric": "tools/hot_reload_check.sh on the Debug build of the tip (build/f17-debug): its self-test, its own negative control and its watcher run, with the F17 shader files in the tree the reloader rebuilds",
   "threshold": "0 failures (the last line 'hot reload check: all pass')",
   "threshold_value": 0,
   "control": "the same script on the Release reference build, where the shader watcher is not compiled: the watcher part must fail and the script must end with a failure count",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "bash",
    "tools/hot_reload_check.sh",
    "build/f17-debug"
   ],
   "expect_exit": 0,
   "expect_regex": "^hot reload check: all pass$",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "bash",
    "tools/hot_reload_check.sh",
    "build/f16-reference"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^hot reload check: [1-9][0-9]* failure",
   "timeout": 1200
  },
  {
   "id": "CHN-8i",
   "level": "L3",
   "metric": "tools/archive_check.sh on the reference build of the tip (bench 1, archives built from the committed script of ticket 92): the full archive hits everything, and the partial, stale, wrong-architecture and missing archives miss exactly as the script computes",
   "threshold": "0 failed scenarios (the last line 'archive check: all scenarios pass')",
   "threshold_value": 0,
   "control": "the same command with CI_ARCHIVE naming the build's own valid archive: scenario a expects every lookup unavailable, finds hits, and the script must end with a failure count",
   "argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "bash",
    "tools/archive_check.sh",
    "build/f16-reference",
    "build/reference-f17-base"
   ],
   "expect_exit": 0,
   "expect_regex": "^archive check: all scenarios pass$",
   "control_argv": [
    "python3",
    "-I",
    "tools/gpu_lock.py",
    "env",
    "CI_ARCHIVE=build/f16-reference/shaders/phosphor-archive.metallib",
    "bash",
    "tools/archive_check.sh",
    "build/f16-reference",
    "build/reference-f17-base"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^archive check: [1-9][0-9]* failure",
   "timeout": 1800
  },
  {
   "id": "CHN-8j",
   "level": "L3",
   "metric": "gpu_allocations during the measured frames with every F17 effect on at the native preset row, and graph.heap_bytes of that run against the same run without any effect (keys budget-memory-off and budget-memory of ticket 93b)",
   "threshold": "0 allocations in the measured frames (rule O7); the heap bytes with the effects on are above the run without them and the difference is recorded as a number, compared with nothing",
   "threshold_value": 0,
   "control": "the runner control cold of key budget-memory (--warmup 0: the first-use allocations fall inside the measured frames): the evaluator must fail with the allocation count",
   "argv": [
    "{PY}",
    "tools/f17_check.py",
    "run",
    "--binary",
    "{APP}",
    "--out",
    "{OUT}",
    "--only",
    "budget-memory",
    "--wait-lock"
   ],
   "expect_exit": 0,
   "expect_regex": "^GREEN$",
   "control_argv": [
    "{PY}",
    "tools/f17_check.py",
    "control",
    "--out",
    "{OUT}",
    "--key",
    "budget-memory",
    "--control",
    "cold"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "^CONTROL FAILS budget-memory cold",
   "timeout": 1200
  }
 ],
 "state": "reviewed"
}
```

## Objective
At the last commit of the phase the standing checks of the engine are run again, this time with every F17 effect on
where the check takes options: each as one row with its command, its expected text and a control that fails.

## What these rows prove, and what they do not
- **One row, one command, one control** (review findings 94/M3, 94/m1, 94/m2). Fourteen gates; the expected text of each
  is the last line its own program prints, never `EXIT 0` (only the application prints that). Round 2: the references
  of the visual rows are gate CHN-8r (review finding 94/M1), the allocation row is `CHN-8j` (review finding 94/m1: rule R4
  reserves `CST-n` for tickets 90 and 93; it was `CST-3`), and `leaks` takes the lock itself with `--wait-lock` (review
  finding 94/m2).
- **The narrower claim of the visual rows** (review finding 94/M7). References and captures both come from the tip, so
  0 px proves that a second run, and the three graph debug modes, do not change the image of the tip with the effects on
  — the F2 self-checks.
- **The references are a row** (review finding 94/M1). Gate CHN-8r runs `tools/visual_check.sh … --update` into its own
  `{OUT}/ref` (`build/f17-gates/94/CHN-8r/out/ref`), and CHN-8d0 to CHN-8d3 compare against that folder. CHN-8r comes
  before them in the gate list, hence in the manifest; the driver of ticket 95b runs the rows in manifest order and, after
  a fix commit, reruns every row not green at the new commit, CHN-8r included, so the four rows never compare with
  references of another commit. The script copies a capture over a reference only after a clean run (`reference
  preserved: failed execution` otherwise) and then exits 1: a red CHN-8r leaves old references behind, and the four rows
  are not read until CHN-8r is green at the same commit (a hand rerun of one visual row runs CHN-8r first). It says nothing about the image being right (the effect gates do) and nothing about the image
  being equal to the one before the phase (ticket 90 does, with the effects off).
- **A configuration no earlier row ran.** Any F17 option implies `--post`, hence the visibility render path and the mesh
  path for all eight procedural benches (bench 8 with 100000 instances included), under shader validation. Whether that
  runs clean is not known before step 2 runs it; the project has one recorded shader-validation defect class (constant
  arrays in fragment functions). A validation message in step 2 stops the ticket with the bench and the message.
- **The option set** is typed in the argv of the five visual gates (`EXTRA_ARGS` is split on spaces: no token may hold
  one) and equals the line `{PY} tools/f17_tip_check.py options --all` prints (ticket 90b; step 1 compares): the seven
  effects and the lens dirt of ticket 14 (`--bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1`, request
  2 of the bloom lane), eighteen tokens, a set ticket 03a accepts (refusal rows 7 and 8 need the path without the bloom or
  an intensity without the path).
- **Which build each row uses** (review finding 94/M3): suites and syntax check — the writer builds `build/f16-writer`
  and `build/f16-writer-asan`, rebuilt at the tip in step 1 (`{TESTS}` and `{SYNTAX}` resolve to the first); device rows
  — the reference build `build/f16-reference` of ticket 92 and the Debug build `build/f17-debug` (ticket 00a), rebuilt at
  the tip in step 1. `tools/visual_check.sh`, `tools/hot_reload_check.sh` and `tools/archive_check.sh` take a build
  folder, for which no placeholder exists: the folders are typed (a request for a folder placeholder is in the note of
  the closure lane).
- **Resize is its own row** (review finding 94/M2): the visual check presents 31 frames, so `--resize-every 50` never
  resized there. Gate CHN-8f runs 120 frames and counts graph compilations.
- **F16 gate `03-REPORT`** (review finding 94/M1; open item E8) is frozen in the F16 files with the schema number 13 and
  a shell line; it is superseded, not edited: gate CHN-8g asserts each of its conditions on a schema-14 report. The other
  F16 gates are not rerun by this phase; what F16 behaviour is rechecked is the corpora of ticket 90.
- **Leaks** (review finding 94/M4): the total of the process is judged. A non-zero total is triaged by hand from the
  stacks; it is a red row until explained. The run loads the lens dirt, so the release of its texture (ticket 14) is part
  of the total; the allocation row CHN-8j (key `budget-memory`, whose effect set holds the dirt too) checks rule O7.
- **Hot reload** (review finding 94/M5): the row is the F3.6 battery on the Debug build, with the F17 shader files among
  the sources the reloader rebuilds. It does not look inside `post_fs`; the reload of the display kernel with grain on is
  gate LNS-R2 of ticket 46, which the battery runs again.
- **Not here:** every timing statement (ticket 93, hitch row included); the archive counters of the F17 pipelines
  (gate CHN-7c, ticket 92; `tools/archive_check.sh` runs bench 1 only and is a regression row of the F3.5 scenarios on
  the new script, nothing more).

## Steps
### Step 1 — Builds at the tip and the CPU rows
- **Do:** Rebuild at the tip commit: `["bash", "tools/f16_build.sh", "f16-writer"]`, `["bash", "tools/f16_build.sh",
  "f16-writer-asan"]`, and the Debug build with the two commands of ticket 00a (`build/f17-debug`); the reference build
  is the one ticket 92 rebuilt (`["git", "log", "-1", "--format=%H"]` equals the commit recorded in
  `.scratch/f17/pipelines.md`, else rebuild it with the command of that ticket). Compare the option line:
  `{PY} tools/f17_tip_check.py options --all` against the `EXTRA_ARGS` value of gate CHN-8d0. Then the gates CHN-8a,
  CHN-8b, CHN-8c: `["python3", "-I", "tools/f16_gates.py", "--phase", "f17", "--ticket", "94", "--only", "CHN-8a"]` and
  so on.
- **Green:** the builds exit 0; the two option lines are equal; `100% tests passed` twice with the control runs
  reporting failed tests; the syntax line with `1 failed (1 known)` and its `--strict` control exiting 1.
- A sanitizer report is a red row with the report quoted. A second known failing file in the syntax check is a defect of
  the ticket that added the file.

### Step 2 — CHN-8r: references of the tip with the effects on
- **Do:** Gate CHN-8r (`["python3", "-I", "tools/f16_gates.py", "--phase", "f17", "--ticket", "94", "--only",
  "CHN-8r"]`), then `["du", "-sk", "build/f17-gates/94/CHN-8r/out/ref"]`.
- **Green:** `visual check: all benches pass` with eight `bench <n>: reference updated` lines and no line outside the
  allowlist; the control prints eight `bench <n>: FAIL exit=1, …` lines and `visual check: 8 failure(s)` and exits 1;
  the folder size is recorded (it is part of the disk need ticket 95 sums). The control is unverified until it runs (that
  every bench reaches the dirt decode and exits 1).
- A validation message, a crash or a refused option stops the ticket: it is the first run of this configuration (see
  above) and the finding goes to the ticket of the stage the message names.

### Step 3 — The four visual rows
- **Do:** Gates CHN-8d0, CHN-8d1, CHN-8d2, CHN-8d3, one at a time.
- **Green:** `visual check: all benches pass` four times; each control prints at least one `bench <n>: <k> of <m> pixels
  differ` line and exits 1.
- CHN-8d0 red means the image of the tip is not reproducible with the effects on: the benches and pixel counts are
  reported and the three debug rows are not read (their reference is not a reference). A row that fails once and then
  passes is not green: it is reproduced and explained first.

### Step 4 — Resize, the F16 report, allocations
- **Do:** Gates CHN-8f, CHN-8g, CHN-8j.
- **Green:** `GREEN` three times with the controls `CONTROL FAILS tip-resize still`, `CONTROL FAILS
  tip-report-visibility schema-13`, `CONTROL FAILS budget-memory cold`; the heap difference of CHN-8j is recorded with
  `graph.heap_bytes` of both runs.

### Step 5 — Leaks, hot reload, archive scenarios
- **Do:** Gates CHN-8e, CHN-8h, CHN-8i.
- **Green:** `LEAKS 0 leaks, 0 bytes` with `CONTROL FAILS leaks <n> leaks`; `hot reload check: all pass` with the
  control ending in a failure count; `archive check: all scenarios pass` with the control ending in a failure count.
- The three controls are unverified until they run (the probe under `leaks` on this OS; the watcher part failing on a
  Release build; scenario a failing on a valid archive). A control that does not fail makes its row non-discriminating:
  it is reported as such, never as green, with the output of the control.

### Step 6 — Record
- **Do:** Hand to ticket 96 one table: gate, command, result, control result, duration; the size of the reference
  folder; the heap numbers of CHN-8j; every finding of steps 2 to 5.
- **Green:** fourteen rows; nothing is summarised as "the battery passed".

## Done when
The fourteen gates are green with their controls failing as declared, or each red or non-discriminating row is reported
with its output. Nothing is ticked by this ticket.

## Out of scope
Timing and hitches (ticket 93). The tools and keys (tickets 90b, 93b). The pipeline-script test and the archive counters
(ticket 92). Editing an F16 gate or file. The image of an effect being right (the gates of each effect).
