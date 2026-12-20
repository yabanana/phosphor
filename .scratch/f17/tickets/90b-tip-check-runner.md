```json plan-ticket
{
 "id": "90b",
 "title": "Runner: tools/f17_tip_check.py, the corpus identity legs of CHN-4, the one-effect keys of CHN-5 and the regression keys of ticket 94",
 "epic": "F17.9",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_90b_python through the helper f17_add_python"
  },
  {
   "id": "09a",
   "why": "the key format, read_report, the {FOLDER} replacement and the control mode of tools/f17_check.py"
  },
  {
   "id": "01",
   "why": "the legs compare with the folders of build/f17-baseline through the command diff of tools/f17_baseline.py and start the baseline scripts the way that ticket records"
  },
  {
   "id": "03a",
   "why": "the pass names, the effect options and the report fields the evaluators read are frozen there (and in 03b)"
  },
  {
   "id": "03b",
   "why": "the report keys the evaluators read (post.passes, post.pre_exposed, post.display.grain, the present flags, the absence of post, schema_version 14) are the contract of that ticket (review finding 90b/M2)"
  },
  {
   "id": "15",
   "why": "it commits tools/testdata/f17_dirt128.png, the lens-dirt image that ALL_ON loads (request 2 of the bloom lane: the tip leaks and resize runs load and release the dirt texture of ticket 14)"
  },
  {
   "id": "09c",
   "why": "step 4 parses every key argv with {ARGS}"
  },
  {
   "id": "47b",
   "why": "it commits tools/testdata/f17_identity33.cube, the look table of ALONE['grade'] that the key chain-alone-grade loads (cold read 90b-r1, q4[8])"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "closure",
 "owns": [
  "tools/f17_tip_check.py",
  "tools/test_f17_tip_check.py",
  "tools/f17_keys/90b.py",
  "tools/testdata/f17_leak_probe.c",
  "tests/f17/90b.cmake"
 ],
 "anchors": [
  {
   "file": "src/rendergraph/graph_dump.cpp",
   "find": "[shape=box, label=\\\"",
   "why": "how a pass is written into the Graphviz dump: one box per pass whose label starts with the pass name"
  },
  {
   "file": "src/platform/metal/metal_graph_executor.cpp",
   "find": "LOG_INFO(\"Render graph compiled: %zu passes (%u culled), %zu encoders, %zu render passes, %zu barrier points, \"",
   "why": "the log line every graph compilation prints: the resize key counts these lines"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "if (presented && options_.resizeEvery > 0 && ++resizeFrames_ % options_.resizeEvery == 0) {",
   "why": "--resize-every N resizes the window every N presented frames: with 31 frames (tools/visual_check.sh) and N = 50 it never fires"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "SDL_SetWindowSize(window_, resizeToggle_ ? 1280 : 1600, resizeToggle_ ? 720 : 900);",
   "why": "the two window sizes the resize alternates, 1280 x 720 points first: why LONG uses --resolution 1920x1080 (cold read 90b-r2, q5[3])"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "std::lround(options_.resolutionWidth / density)",
   "why": "--resolution sizes the window in points as the pixel size divided by the pixel density: at density 1 a 1280x720 run already has the first toggle size"
  },
  {
   "file": "tools/f16_corpus_freeze.sh",
   "find": "# usage: f16_corpus_freeze.sh BINARY OUTDIR [--clips DIR] [--clips-ms DIR]",
   "why": "the script that captures the F13/F14 corpus: the leg f13 starts it unchanged, directly"
  },
  {
   "file": "tools/f16_corpus_freeze.sh",
   "find": "[[ ${F16_HEAVY_LOCK_WEIGHT:-} == 2 ]] && GPULOCK=(--gpu-lock $P/gpu.lock)",
   "why": "with F16_HEAVY_LOCK_WEIGHT=2 in its environment the script hands its checker a private lock file inside the new output folder: the leg sets the variable for its child because it holds the GPU lock itself"
  },
  {
   "file": "tools/f16_corpus_freeze.sh",
   "find": "find $P -name \"*.pfm\" ! -path \"*/probe-inputs/*\" -delete",
   "why": "the script deletes every linear capture at its end and keeps only the authored probe faces under probe-inputs/ (inputs written at freeze by tools/probe_pfm_author.py, not captures; PR #33): the f13 leg cannot compare pixels, compares the result.json metrics and the volume-oracle values the checker computed from them, and does not take probe-inputs/ for a case"
  },
  {
   "file": "tools/f13_f14_check.py",
   "find": "raise RuntimeError(\"source tree changed between corpus cases\")",
   "why": "the checker stops (exit 1, the reason in the log beside the output folder) when the worktree moves during the run: the leg reports the log line"
  },
  {
   "file": "tools/f16_apple9.sh",
   "find": "# usage: f16_apple9.sh BINARY OUTDIR [--corpus CORPUS]",
   "why": "the script of the forced-Apple9 corpus: it starts each process through tools/gpu_lock.py"
  },
  {
   "file": "tools/f16_apple9.sh",
   "find": "echo \"$(date +%H:%M:%S) done\" >> $L",
   "why": "the last line of steps.txt; the script exits 0 whatever its runs did, so the apple9 leg judges the runs from steps.txt"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "Exception: with F16_HEAVY_LOCK_WEIGHT=2 in the environment",
   "why": "a child that sees F16_HEAVY_LOCK_WEIGHT=2 takes no flock and still waits for GPU processes outside its own tree: the meaning the leg gives the variable for the children it starts while it holds the lock"
  },
  {
   "file": "tools/f15_check.py",
   "find": "parser.add_argument(\"--reference-cache\", type=pathlib.Path, default=None,",
   "why": "the option the f15 leg passes so that the references are not rendered again: it names the baseline of ticket 01, <F>/f15-check, whose references the checker copies when its tool revision matches (the F16 record build/f16-baseline was deleted on 2026-12-18; without a cache the 590 references are rendered again, 6 h 21 min, and the comparison would depend on Mitsuba being bit-reproducible)"
  },
  {
   "file": "tools/f15_check.py",
   "find": "parser.add_argument(\"--gpu-lock\", type=pathlib.Path, default=pathlib.Path(\"/tmp/phosphor-gpu-verification.lock\"))",
   "why": "the F15 runner reads neither F16 lock variable and takes a non-blocking flock on this path: the f15 leg passes a private file"
  },
  {
   "file": "tools/f16_check.py",
   "find": "parser.add_argument(\"--only\", action=\"append\", default=[], help=\"a key name (repeatable)\")",
   "why": "one key per --only: the F16 legs pass one pair per key"
  },
  {
   "file": "tools/f16_check.py",
   "find": "parser.add_argument(\"--family\", choices=[\"apple9\"], default=None)",
   "why": "how the F16 runner forces the family: an option of the runner, not an application argument"
  },
  {
   "file": "tools/f16_check.py",
   "find": "\"thresholds\": THRESHOLDS, \"keys\": names,",
   "why": "the manifest.json the F16 runner writes into its --out folder lists the selected key names: the F16 legs take their --only pairs from it"
  },
  {
   "file": "tools/f16_check.py",
   "find": "return base / (re.sub(r\"[/:=]\", \"_\", name) + suffix)",
   "why": "a key folder name replaces / : = by _ (and a forced-family folder carries the suffix @apple9 under family-apple9/): a folder name is not a key name"
  },
  {
   "file": "tools/f15_check.py",
   "find": "with pathlib.Path(path).open(\"a+\") as lock:",
   "why": "the f15 checker opens its --gpu-lock file before it creates any folder: a missing parent raises and the checker exits 5, so the leg creates DIR before it starts the child"
  }
 ],
 "tests": [
  {
   "id": "test_90b_every_f17_pass_name_belongs_to_one_effect_or_to_the_chain",
   "level": "L1",
   "mutant": "drop the prefix 'Post CoC' from the dof row: effect_of('Post CoC') is None instead of 'dof'"
  },
  {
   "id": "test_90b_one_effect_alone_adds_only_its_passes_and_pre_exposure",
   "level": "L1",
   "mutant": "accept any label that starts with 'Post ': a bloom dump that also holds 'Post vignette' passes instead of failing with 'foreign pass Post vignette'"
  },
  {
   "id": "test_90b_grain_alone_adds_no_pass",
   "level": "L1",
   "mutant": "require at least one own pass for every effect: the grain dump without any 'Post ' label fails instead of passing with post.passes 0 and grain 0.5"
  },
  {
   "id": "test_90b_report_must_agree_with_the_dump",
   "level": "L1",
   "mutant": "do not read post.passes: a dump with 3 'Post ' labels and a report with post.passes 2 passes instead of failing with 'post.passes 2, dump 3'"
  },
  {
   "id": "test_90b_leg_compares_only_after_the_capture_succeeded",
   "level": "L1",
   "mutant": "ignore the exit of the capture child: after a capture exit 1 the comparison runs and the leg prints IDENTICAL instead of 'capture failed' and exit 6"
  },
  {
   "id": "test_90b_f15_leg_expects_the_declared_red_exit",
   "level": "L1",
   "mutant": "expect exit 0 from every capture child: the f15 leg with child exit 1 and the line 'RED (exit 1)' reports 'capture failed' instead of going on to the diff; check only the exit code: a second call whose fake f15 child exits 1 with the output 'Traceback (most recent call last):' and no line 'RED (exit 1)' goes on to the diff instead of printing 'LEG f15: capture failed (exit 1)' and exiting 6 (the review cold-read-fix-check m8)"
  },
  {
   "id": "test_90b_leg_holds_the_lock_once_and_marks_its_children",
   "level": "L1",
   "mutant": "start the capture child with the caller's environment unchanged: the recorded environment of the f13 child has no F16_HEAVY_LOCK_WEIGHT=2 (tools/f16_corpus_freeze.sh would let its checker flock the file the leg holds) instead of the variable with the value 2"
  },
  {
   "id": "test_90b_f15_leg_passes_a_private_lock_file",
   "level": "L1",
   "mutant": "omit the lock option: the recorded f15 argv lacks the pair '--gpu-lock', '<DIR>/f15-check.gpu.lock' instead of holding it once; and, with DIR existing and not empty before the leg, rename DIR away without creating it again: when the fake runner is called the parent folder of '<DIR>/f15-check.gpu.lock' is missing instead of present (the test asserts it at the call); and create DIR only when it renamed one: a second call into <tmp>/aa/f15, whose parent does not exist either, reaches the fake runner without the parent of the lock path"
  },
  {
   "id": "test_90b_f16_leg_passes_one_only_pair_per_key",
   "level": "L1",
   "mutant": "write the selection as one option: the recorded argv holds '--only', 'k1', 'k2/n=2' instead of '--only', 'k1', '--only', 'k2/n=2'; take the key names from the folder names: the recorded argv holds '--only', 'k2_n_2' (the folder tools/f16_check.py writes for the key k2/n=2) instead of '--only', 'k2/n=2'"
  },
  {
   "id": "test_90b_f13_leg_compares_result_metrics_and_oracle_values",
   "level": "L1",
   "mutant": "compare only state, functional_passed and the error count (the fields of F16 row 9.2): a new result.json whose linear_rmse_max moved by one ulp gives 'LEG f13: IDENTICAL' instead of 'DIFFERENT ao-case/result.json independent_metrics.regions.primary-signal.metrics.linear_rmse_max'"
  },
  {
   "id": "test_90b_f13_leg_ignores_only_the_build_identity_fields",
   "level": "L1",
   "mutant": "compare every field: a baseline and a new case that differ only in lighting.volume_oracle and in the provenance object of one oracle frame give 2 different instead of IDENTICAL"
  },
  {
   "id": "test_90b_f13_control_moves_one_metric_by_one_ulp",
   "level": "L1",
   "mutant": "copy the result.json unchanged into the control folder: the comparison reports 0 different and the command prints 'control not detected' instead of 'CONTROL FAILS f13 ao-case/result.json'"
  },
  {
   "id": "test_90b_f13_leg_skips_the_probe_inputs_folder",
   "level": "L1",
   "mutant": "take every directory directly under the leg folder for a case: with the new folder also holding probe-inputs/analytic-gradient/px.pfm and probe-author.json (no result.json) the comparison prints 'ONLY-RIGHT probe-inputs/result.json' and 'f13: 2 compared, 0 different, 0 only left, 1 only right' instead of 'f13: 2 compared, 0 different, 0 only left, 0 only right'; take the cases from one folder or from the intersection: a second call whose baseline also holds zz-case/result.json, absent from the new folder, and whose new folder also holds yy-case/result.json, absent from the baseline, misses 'ONLY-LEFT zz-case/result.json' or 'ONLY-RIGHT yy-case/result.json' instead of printing both and 'f13: 2 compared, 0 different, 1 only left, 1 only right'"
  },
  {
   "id": "test_90b_apple9_leg_reads_steps_txt_not_the_exit",
   "level": "L1",
   "mutant": "trust the exit 0 of the script: a steps.txt holding a line '... apple9 (sv=1) exit 1 fallbackDraws 0 validation 0 ...' gives 'LEG apple9: IDENTICAL' instead of 'LEG apple9: capture failed (steps.txt: exit 1 in a run)' and exit 6"
  },
  {
   "id": "test_90b_leg_control_flips_one_bit_of_a_new_capture",
   "level": "L1",
   "mutant": "copy the capture unchanged into the control folder: the diff child reports 0 different and the command prints 'control not detected' instead of CONTROL FAILS"
  },
  {
   "id": "test_90b_resize_needs_two_more_compilations_than_the_still_run",
   "level": "L1",
   "mutant": "pass when the log holds any compilation line: a resize log with the same count as the still run passes instead of failing with 'graph compiled 1 times, still run 1'"
  },
  {
   "id": "test_90b_f16_report_conditions_hold_on_schema_14",
   "level": "L1",
   "mutant": "keep the literal 13: a schema 14 report fails with 'schema_version 14' instead of passing"
  },
  {
   "id": "test_90b_leaks_reads_the_summary_line_and_fails_on_a_nonzero_count",
   "level": "L1",
   "mutant": "search the output for the text '0 leaks': the summary '10 leaks for 40960 total leaked bytes' exits 0 instead of 1 with 'LEAKS 10 leaks, 40960 bytes'"
  },
  {
   "id": "test_90b_leaks_holds_the_lock_with_wait_lock",
   "level": "L1",
   "mutant": "start leaks without the lock: the injectable hold records no call instead of one call with blocking true"
  },
  {
   "id": "test_90b_family_check_reads_effective_capabilities_and_needs_a_forced_run",
   "level": "L1",
   "mutant": "read hardware.physical_family: a report with physical apple10 and effective apple10 passes --expect apple9 instead of printing FAMILY MISMATCH"
  },
  {
   "id": "test_90b_keys_validate_and_options_print_the_effect_set",
   "level": "L1",
   "mutant": "build ALL_ON without the dirt list: options --all prints a line of 14 tokens without --bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1 instead of 18"
  },
  {
   "id": "test_90b_still_run_needs_a_compilation_and_its_chain_control",
   "level": "L1",
   "mutant": "check only post.passes: a still folder whose log.txt holds no 'Render graph compiled:' line and whose report has post.passes 14 passes instead of failing with 'graph compiled 0 times'; return no evaluator control (a plausible slip, since the key has no device control): the result of the valid still folder lacks controls['no-chain'] with fails_gate true, and the runner would record tip-resize-still as non-discriminating"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The checks that tickets 90 and 94 run on the finished chain become commands with an exit status: the captures of earlier
phases compared with the frozen baselines (one command per corpus), one key per effect that proves the effect alone adds
only its own passes, and the two regression keys no existing script provides (a resize that really fires, the F16 report
conditions on schema 14).

## Contracts

**Why (review findings 90/B2, 90/M1, 90/M3, 94/M1, 94/M2).** Gate CHN-5 read a pass list the report does not hold; gate
CHN-4 named four corpora without a command; `--resize-every 50` never fires in `tools/visual_check.sh` (third anchor); the
F16 gate `03-REPORT` hard-codes schema 13 in a shell line. This ticket owns the keys, the evaluators and the commands; the
gate objects stay in tickets 90 and 94. Round 2 (findings 90b/B1, 90b/B2, 90b/M1, 90b/M2, 90b/m1, 90b/m2): the f13 leg
compares what its script keeps (the captures are deleted), the forced-Apple9 leg is `apple9` with the model corpus and its
`steps.txt`, every leg takes the lock once and marks its child, and the report keys come from ticket 03b.

**Module, entry point, children** (cold read 90b-r1). `tools/f17_tip_check.py` and `tools/test_f17_tip_check.py` insert the
absolute path of `tools/` (`pathlib.Path(__file__).resolve().parent`) at the front of `sys.path` before they import
`gpu_lock`, `f17_check` (its `read_report`) or `f17_tip_check`: under `python3 -I` the folder of the script is not on the
path (the rule of the runner of ticket 09a, which does the same for the key module). The entry point is
`main(argv, runner=None, hold=None) -> int`, which the script calls with `sys.argv[1:]`; `None` selects the defaults:
`run_child(argv, env)` (runs `argv` with `subprocess.run`, working directory `REPO = pathlib.Path(__file__).resolve().parent.parent`,
standard error merged into standard output, and returns `(returncode, output)`) and `gpu_lock.hold`. The tests call `main`
with a fake `runner` and a fake `hold`. Every child of every command goes through `runner(argv, env)`: the capture child of
a leg, the `diff` child, `leaks`, and the `xcrun clang` and `leaks` of `leaks --control`. `env` is the caller's environment
plus `SDL_MAC_BACKGROUND_APP=1` and `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` for every child (owner rule of 2026-12-10, as in the
runner of ticket 09a); the capture child of each of the five legs also gets `F16_HEAVY_LOCK_WEIGHT=2` ("Lock of a leg").
Every relative path of this ticket is relative to `REPO`: a relative `--binary`, `--out`, `--baseline` or `--runs` value is
joined to `REPO` (`REPO / p`; an absolute path stays as given) before any use, and that path is what every child argv and
every printed line holds (cold read 90b-r2, q5[5]). The relative literals typed in the tables and commands
(`tools/f16_corpus_freeze.sh`, `tools/f15_check.py`, `tools/f16_check.py`, `tools/f16_apple9.sh`, `build/khronos-corpus`,
`tools/f17_baseline.py`, `tools/testdata/f17_leak_probe.c`) stay as typed in the child argv: the child runs in `REPO`
(cold read 90b-r3, q5[1]). `run_child` sets no time limit of its own: the `timeout` of the gate
that runs the command bounds it (the keys of the table keep the default `timeout` of ticket 09a, 300 s per process). Every
line the tool prints goes to standard output; the output of a child is kept in memory and parsed, never written to a file by the tool except `DIR/leaks.txt` of
`leaks` (`DIR/f13-corpus.log` is written by `tools/f16_corpus_freeze.sh` itself, `> $P.log`; cold read 90b-r3, q5[0]),
and not echoed, except the lines this ticket says
are printed (the `DIFFERENT`, `ONLY-LEFT`, `ONLY-RIGHT` lines of the `diff` child, which is parsed for its last line
`diff: …` and does not reprint it, and the lines of `DIR/f13-corpus.log` quoted under "Run").

**Constants of `tools/f17_tip_check.py`** (standard library; imported by the key module):
- `BASE` = the argv of smoke CHN-S1 of ticket 07b without the binary: `["--scene","procedural","--bench","2",
  "--render-path","visibility","--geometry-path","mesh","--rt","off","--shadows","off","--lighting","legacy","--gi","off",
  "--reflections","off","--ao","off","--lighting-denoise","off","--post","--upscaler","native","--resolution","1280x720",
  "--frames","4","--warmup","0","--fixed-timestep","--no-ui","--no-vsync","--offscreen","--pipeline-sync"]`.
- `ALONE` (effect → options): `bloom` `["--bloom","on"]`; `dof` `["--dof","on"]`; `motion-blur`
  `["--motion-blur","on"]`; `chromatic` `["--chromatic-aberration","0.5"]`; `vignette` `["--vignette","0.5"]`; `grade`
  `["--grade-lut","tools/testdata/f17_identity33.cube"]` (ticket 47b); `grain` `["--grain","0.5"]`.
- `DIRT` = `["--bloom-dirt","tools/testdata/f17_dirt128.png","--bloom-dirt-intensity","1"]` (the uniform dirt image of
  ticket 15, the option names of ticket 03a: `--bloom-dirt` a non-empty path, `--bloom-dirt-intensity` 0 … 16).
- `ALL_ON` = the seven lists joined in that order, followed by `DIRT` (request 2 of the bloom lane, from review 14-r2 M1:
  the tip `leaks` run below and the resize keys then load and release the lens-dirt texture of ticket 14, the runs ticket
  14 names for its release and rule O7; `DIRT` is not part of `ALONE["bloom"]`, so the one-effect rows do not change).
  Eighteen tokens (`python3 -I -c "print(7*2+4)"` → `18`). Ticket 03a accepts the set: refusal row 7 (an intensity
  above 0 with no path) and row 8 (a path with the bloom off) do not hold because `--bloom on` and the path are both
  given, and no other row names these options. `options --all` prints `ALL_ON` as one line, tokens separated by one
  space: the text ticket 94 puts into `EXTRA_ARGS` and ticket 93 into the argv of CST-5 (`EXTRA_ARGS` is split on spaces,
  so no token may hold one).
- `PREFIXES` (effect → label prefixes, from the frozen names of ticket 03a): `bloom` `("Post bloom ",)`; `dof`
  `("Post CoC", "Post DoF ")`; `motion-blur` `("Post blur ", "Post motion blur")`; `chromatic`
  `("Post chromatic aberration",)`; `vignette` `("Post vignette",)`; `grade` `("Post grade",)`; `grain` `()`.
  `CHAIN = ("Post pre-exposure",)`; `OTHER = ("Post fixture", "Post fused display", "Post debug view")`.
  `effect_of(label)` returns the effect whose prefix the label starts with, `"chain"`, `"other"`, or `None`.
  The first test types the 33 names of ticket 03a (the list its count command prints) and asserts that none maps to
  `None` and that the sixteen bloom level names map to `bloom`.
- `SECOND` (effect → the option set of another effect, the device control): `bloom` → `["--vignette","0.5"]`; every
  other effect → `["--bloom","on"]`.

**Labels of a dump.** `pass_labels(text)`: for every line that holds `[shape=box, label="` (first anchor), the text
between that string and the first of `\n` (the two characters backslash and n, as the dump writes a line break inside a
label) or `"`; `post_labels` = those that start with `Post `.

**`evaluate_alone` (CHN-5)**, reading `folder/graph.dot` and `folder/report.json`; the effect is the part of the key
name after `chain-alone-`. With `P` = `post_labels`: fails with `foreign pass <label>` when a label of `P` maps to another
effect, to `other` or to `None` (the first such label of `P` in sorted order; cold read 90b-r3, q5[3]); `no pass of <effect>` when the effect has prefixes and no label of `P` matches one;
`pre-exposure missing` when the effect has prefixes and `Post pre-exposure` is not in `P`; `post.passes <v>, dump <n>`
when `post.passes` differs from `len(P)`; for `grain` (no prefix, so the first three checks do not apply), in this order: `grain run has
pass <label>` for the first label of `P` in sorted order (`P` must be empty; a `Post pre-exposure` label counts too),
`post.passes <v>, dump <n>` as above, `post.pre_exposed true` when it is true, `grain <v>` when `post.display.grain` is not
within 1e-4 of 0.5. Then, for all seven effects (cold read 90b-r3, q5[2]): `stage <s> present` when a `present` flag of another
stage is true, `<s>` being the key under `post` (`bloom`, `dof`, `motion_blur` or `display`: for example `stage dof
present`) of the flags `post.bloom.present`, `post.dof.present`, `post.motion_blur.present`; `post.display.present` is the
flag of the three display effects, is checked (it must be false) for bloom, dof and motion-blur only, and is never
required to be true. The six effects with prefixes do not read `post.pre_exposed` (the label `Post pre-exposure` is
their check). `metrics`: `labels` (`P` sorted), `passes` (`len(P)`, the count of the dump; `post.passes` is
compared with it above). The threshold is the rule, not a typed list: the level count of the bloom depends on the size, so the bloom key
accepts every `Post bloom ` label.

**Reasons of every evaluator of this ticket** (cold read 90b-r2, q4[0] and q5[2]): each returns the first failing check
in the order its text lists them; a report that lacks an object or a field the check reads (`post`, `post.passes`,
`post.pre_exposed`, a `present` flag, `post.display.grain`, a field of `evaluate_f16_report`) fails with `report lacks
<dotted path>` at that check (the path ends at the first missing step: no `post` → `report lacks post`; cold read
90b-r3, q5[4]), never with an exception (ticket 03b fixes the keys, so a missing one is a finding).

**Keys of `tools/f17_keys/90b.py`** (`owner` `"90b"`):

| key | gate | argv | outputs | control | evaluator |
|---|---|---|---|---|---|
| `chain-alone-<effect>` (7) | CHN-5 | `BASE + ALONE[effect] + ["--dump-graph","{FOLDER}/graph.dot"]` | report | `second-effect`: `SECOND[effect]` | `evaluate_alone` |
| `tip-resize-still` | CHN-8f | `LONG + ALL_ON` | report | none (`cpu_controls` true) | `evaluate_still` |
| `tip-resize` | CHN-8f | `LONG + ALL_ON + ["--resize-every","50"]` | report | `still`: `["--resize-every","0"]` | `evaluate_resize`, `needs` `tip-resize-still` |
| `tip-report-visibility` | CHN-8g | `["--bench","2","--render-path","visibility","--frames","8","--offscreen","--no-ui"]` | report | none (`cpu_controls` true) | `evaluate_f16_report` |
| `tip-report-forward` | CHN-8g | `["--bench","2","--frames","8","--offscreen","--no-ui"]` | report | none (`cpu_controls` true) | `evaluate_f16_report` |

`LONG` = `BASE` with `--frames 120` in place of `--frames 4` and `--resolution 1920x1080` in place of `--resolution
1280x720` (a constant of `tools/f17_tip_check.py`, beside `BASE`; the key module imports it; cold read 90b-r3, q4[0]). Eleven keys. Why the size (cold read 90b-r2, q5[3]): `--resize-every` alternates the window between 1280 × 720
and 1600 × 900 points, starting with 1280 × 720 (anchor `SDL_SetWindowSize(window_, resizeToggle_ ? 1280 : 1600`;
`resizeToggle_` starts false), and `--resolution WxH` sizes the window to `W / d` × `H / d` points at pixel density `d`
(anchor `std::lround(options_.resolutionWidth / density)`), so with 1280x720 the first resize
changes nothing on a display of density 1 (no event, no compilation, `n = m + 1`). With 1920x1080 neither toggle size
equals the starting window at density 1 or 2 (`python3 -I -c "print([(1920//d, 1080//d) for d in (1, 2)], [(1280//d,
720//d) for d in (1, 2)])"` → `[(1920, 1080), (960, 540)] [(1280, 720), (640, 360)]`, toggles `(1280, 720)` and `(1600,
900)`), so both resizes recompile the graph.
- `compilations(folder)` = the number of lines of `folder/log.txt` that hold `Render graph compiled:` (second anchor).
  `evaluate_still`: at least one compilation (else `graph compiled 0 times`), `post.passes` above 0 (else `post.passes
  <v>`); evaluator control `no-chain`: the same check on a copy
  of the report with `post.passes` 0 must fail. `evaluate_resize`: `graph compiled <n> times, still run <m>` unless
  `n >= m + 2` (120 frames, a resize every 50: two resizes; `python3 -I -c "print(120 // 50)"` → `2`); `post.passes`
  equal to the still run's, else `post.passes <a>, still run <b>` (the chain is rebuilt with the same passes after a
  resize). On the control folder (`--resize-every 0`: never) the count equals the still run's and the evaluator fails.
- `evaluate_f16_report`: the conditions of the F16 gate `03-REPORT` with the schema number of this phase. For both keys
  `schema_version == 14`, the object `post` absent (no F17 option and no `--post`: the report equals the F16 one but for
  the number), the sum of `memory.categories.*.bytes_max` above 0. `tip-report-visibility`: `transparency.effective`
  true, `transparency.reason` empty, `particles.present` true, `decals.present` true, and the sorted keys of
  `memory.categories` equal to `["Geometry","Other","RayTracing","RenderTargets","Scene","Textures","Transient","Upload"]`.
  `tip-report-forward`: `transparency.effective` false, `transparency.reason`, `particles.reason` and
  `decals.inactive_reason` equal to `forward path`. The first failing condition, in the order the conditions are written above (the three of both keys, then those of
  the key in their order, so the key list of `tip-report-visibility` comes last; cold read 90b-r3, q5[5]), is the reason
  (`schema_version <v>`, `post object present`, `memory bytes_max sum <s>` for the sum, `memory.categories keys <JSON list
  of the sorted keys>` for the key list, and `<field> <value>` for the others: `<field>` the dotted path, `<value>` its
  `json.dumps` text, for example `transparency.effective false` or `particles.reason "x"`). Evaluator control `schema-13`: the same check on a copy of the report with
  `schema_version` 13 must fail.

**Command `leg`** — `{PY} tools/f17_tip_check.py leg NAME --binary PATH --out DIR [--baseline build] [--wait-lock]
[--control]`. Every child starts through one injectable function `runner(argv, env) -> (exit, output)`, and the lock is
taken through one injectable context manager `hold(blocking)` (default `gpu_lock.hold` of `tools/gpu_lock.py`); both are the
parameters of `main` ("Module, entry point, children"). `<I>` = the
twelve elements of the numpy interpreter line of ticket 00a (`uv run --offline --no-project --python 3.13 --with
mitsuba==3.9.1 --with numpy python -I`). `<F>` = `<baseline>/f17-baseline`.

| NAME | capture command (expected exit) | compared | how |
|---|---|---|---|
| `f13` | `["zsh","tools/f16_corpus_freeze.sh",PATH,DIR/f13-corpus]` (0; the command ticket 01 ran for the baseline, step 3.3) | `DIR/f13-corpus` against `<F>/f13-corpus` | `compare_f13` (below) |
| `apple9` | `["zsh","tools/f16_apple9.sh",PATH,DIR/apple9,"--corpus","build/khronos-corpus"]` (0, and `steps.txt` green, below) | `DIR/apple9` against `<F>/apple9` | `diff … --suffix .png` |
| `f15` | `[<I>,"tools/f15_check.py","--run","--expect","green","--binary",PATH,"--out",DIR/f15-check,"--reference-cache",<F>/f15-check,"--gpu-lock",DIR/f15-check.gpu.lock]` (1, with the line `RED (exit 1)`: the declared state of the baseline, ticket 01) | `DIR/f15-check` against `<F>/f15-check` | `diff … --suffix .pfm` |
| `f16` | `[<I>,"tools/f16_check.py","--run","--expect","green","--wait-lock","--binary",PATH,"--out",DIR/f16-check]` followed by one `"--only",<k>` pair per key (0) | `DIR/f16-check` against `<F>/f16-check` | `diff … --suffix .pfm` |
| `f16-apple9` | the same with `"--family","apple9"` inserted directly after `"--wait-lock"` (the order of ticket 01 command 4.4) and the folder `f16-check-apple9` (0) | `DIR/f16-check-apple9` against `<F>/f16-check-apple9` | `diff … --suffix .pfm` |

The keys of the two F16 legs are the list `keys` of the baseline's `<F>/f16-check/manifest.json` (and of
`<F>/f16-check-apple9/manifest.json` for the Apple9 leg), in the order of that list, each as its own `"--only", <k>` pair
(the runner declares `--only` with `action="append"`, anchor `help="a key name (repeatable)"`; review finding 90b/m2): the leg runs exactly the keys
the baseline ran and needs no battery plan. `tools/f16_check.py` writes that file into its `--out` folder after a run
(`build_manifest`, `"keys": names`). The folder names are not key names (cold read 90b-r1, q5[9]): `key_dir` of
`tools/f16_check.py` replaces `/`, `:` and `=` by `_` (key `k2/n=2`, folder `k2_n_2`) and puts the forced-family folders
one level down, in `family-apple9/`, with the suffix `@apple9`. The `f15` child's expected state is exit 1 AND a line of
its output (as `runner` returns it) equal to `RED (exit 1)` (the last line `tools/f15_check.py` prints); exit 1 without that
line is `capture failed (exit 1)`. The `f15` leg requires the environment variable `TERRAIN_MATERIALS_DIR`
(exit 2 with `TERRAIN_MATERIALS_DIR is not set` otherwise, checked before the baseline check of "Run"; ticket 01 names
it; cold read 90b-r3, q5[6]) and has no forced-Apple9 form (the F15
runner has no family option). The `apple9` leg is the forced-Apple9 corpus of the F15 scenarios and the glTF models
(review finding 90b/B2: its `--corpus` is the model folder `build/khronos-corpus`, as in ticket 01 step 4.3, never the
output of the F13/F14 run); the F13/F14 corpus has no forced-Apple9 run in any baseline.

**Lock of a leg** (review findings 90b/B1, 90b/M1, 90/M1). The leg takes the GPU lock itself, once, around its capture
child: `hold(blocking=<--wait-lock given>)` (the rule of ticket 00a for an F17 tool that starts GPU processes from a gate).
Under the gate runner of ticket 00b the gate argv holds `--wait-lock`, so the runner waits for the shared file outside the
time limit and hands the leg a private `F16_GPU_LOCK_FILE`; run by hand (the A/A rerun of ticket 90) the leg takes the
shared file. Without `--wait-lock` a busy lock is `LEG <name>: GPU busy (<reason>)` and exit 4 (`<reason>` the text of the
`gpu_lock.GpuBusy` that `hold` raises, `str(exc)`; cold read 90b-r3, q5[14]). The capture child of every
leg (all five; `f15` reads the variable nowhere, and gets it all the same) gets the caller's environment plus the two SDL
variables ("Module, entry point, children") and `F16_HEAVY_LOCK_WEIGHT=2`, the variable `tools/heavy_lock.py run --weight 2` exports to a child
whose ancestor holds the GPU lock file — the same use as the `shared` hold of the F16 battery (`tools/f16_battery.py`,
"tools/gpu_lock.py sees F16_HEAVY_LOCK_WEIGHT=2 and takes no flock"). What each child does with it, read in its source:
`tools/f16_apple9.sh` starts each process through `tools/gpu_lock.py`, and `tools/f16_check.py` calls `gpu_lock.hold`;
both then take no flock and still wait for GPU processes outside their own process tree (anchor "Exception: with
F16_HEAVY_LOCK_WEIGHT=2"); `tools/f16_corpus_freeze.sh` hands its checker the private file `$P/gpu.lock` inside the new
output folder (anchor `GPULOCK=(--gpu-lock $P/gpu.lock)`); `tools/f15_check.py` reads neither variable, so the leg passes
it `--gpu-lock DIR/f15-check.gpu.lock` (a private file beside its output folder, which must start empty). No child then
tries a second flock on a file an ancestor holds. What remains: `tools/f15_check.py` refuses to start a capture while any
GPU process outside its own pid runs (exit 4 → `capture failed (exit 4)`); a cooperating tool cannot start one while the
leg holds the lock, a tool that ignores the lock can. Without the variable the wrapped corpus run fails at once — the
checker's non-blocking flock finds the held file and the run ends with status 1 and `F13/F14 run stopped: another
cooperating Phosphor GPU verification owns the lock` (the script's retry loop waits only on status 4, which the checker never
returns: ticket 01, "Locks") — and the per-process `tools/gpu_lock.py` of the Apple9 script would wait for ever on the
private file its ancestor holds.

**Run.** First (after the `TERRAIN_MATERIALS_DIR` check of `f15`) the baseline, before anything is renamed or created: a missing baseline folder (`<F>/<folder>` of the
table, for example `<F>/f13-corpus`) or a missing file the leg reads there (`manifest.json` of the two F16 legs,
`steps.txt` of `apple9`) is the line `LEG <name>: baseline <path> missing` and exit 2. Then the lock is taken ("Lock of a
leg"; a busy lock without `--wait-lock` therefore leaves `DIR` untouched, cold read 90b-r2, q5[6]), and inside it the rest
of this paragraph runs. A `DIR` that exists and is not empty is renamed to `DIR.stale-<k>` (the smallest `k` ≥ 1 not in use, the rule of the runner of ticket 09a, reimplemented
here because ticket 09a exports no function for it; the line `STALE moved to <path>` is printed; nothing is deleted), so a
gate row can be run again. Then, whether or not it renamed one, the leg creates `DIR` (`mkdir(parents=True, exist_ok=True)`) before it starts any child: `tools/f15_check.py` opens
its `--gpu-lock` file `DIR/f15-check.gpu.lock` before it creates any folder (last anchor), and a missing parent ends it
with exit 5 (review 90b-r3, M1; the other children create their folders themselves).
A capture child that does not end with its expected exit → `LEG <name>: capture failed (exit <n>)` and exit 6, and no
comparison is started; for `f13` the line is followed by the lines of `DIR/f13-corpus.log` that start with `F13/F14 run
stopped:` or `corpus exit` (the checker's reason, e.g. `source tree changed between corpus cases` when the worktree moved:
the corpus is void). For `apple9` the exit says nothing (the script exits 0 whatever its runs did): the leg reads
`DIR/apple9/steps.txt` as ticket 01 step 4 does and prints `LEG apple9: capture failed (steps.txt: <rule>)` and exits 6 at
the first rule broken, the rules taken in this order and each applied to the whole file (cold read 90b-r2, q5[7]) —
`no steps.txt` (the file does not exist), `no done line` (the last line does not end with ` done`), `exit <rc> in a run` (the first line
that matches ` exit ([1-9][0-9]*)`, `<rc>` the whole number: `exit 1 in a run`), `validation <v> in a run` (the first line
that matches ` validation ([1-9][0-9]*)`, `<v>` the whole number), `corpus count <n>, baseline
<m>` (the count of lines matching `^[0-9:]+ corpus .* apple9 exit 0 ` differs from the count of lines matching
`^[0-9:]+ corpus ` in `<F>/apple9/steps.txt`; 24 models in the F16 record, never typed).

**Comparison.** `f15`, `f16`, `f16-apple9`, `apple9`: `["python3","-I","tools/f17_baseline.py","diff",<baseline
folder>,<new folder>,"--suffix",<suffix of the table>]` (ticket 01); its lines `DIFFERENT`, `ONLY-LEFT`, `ONLY-RIGHT` are
printed. The `apple9` leg compares the PNG files byte for byte (6 scenarios × 2 families + 24 corpus captures = 36 files,
`python3 -I -c "print(6*2+24)"`). F16 row 11.1 compared the scenario captures this way; the 24 corpus captures (ray
tracing on) were never compared byte for byte by a battery, so whether they are stable from run to run is decided by the
A/A rule of ticket 90, not assumed. `f13`: `compare_f13(baseline, new, cases=None) -> (n, d, l, r)`,
in-process (review finding 90b/B1): it prints its own `DIFFERENT`, `ONLY-LEFT`, `ONLY-RIGHT` lines and its last line
(below) and returns the four counts in that order (files compared, different, only left, only right); `cases`, a list of
case names, restricts it to those cases (the control below), `None` takes every case. The script deletes every linear capture at its end (anchor `find $P -name "*.pfm" !
-path "*/probe-inputs/*" -delete`; the F16 record `build/f16-baseline/f13-f14` of the phase-f16 worktree held 0 `.pfm`
among its 16108 files before PR #33, and that record has since been removed to free disk), so pixels cannot be compared;
what the checker computed from the captures is compared instead. Since PR #33 the script keeps the twelve authored probe
faces (`probe-inputs/analytic-gradient/` and `probe-inputs/analytic-gradient-rows-flipped/`, six faces each, with their
`probe-author.json`): `tools/probe_pfm_author.py` writes them at freeze from fixed constants, they are inputs and not
captures, and the cooked cases reach the comparison through their `cross_check` in `result.json`. They are not compared:
- every case folder (a directory directly under the leg folder, `DIR/f13-corpus` or `<F>/f13-corpus`, that holds a
  `result.json` on at least one side; `probe-inputs/` holds none and is not a case): a case on one side only is
  `ONLY-LEFT <case>/result.json` or `ONLY-RIGHT <case>/result.json`; for a case on both sides both files are parsed, the
  closed list `F13_BUILD_FIELDS = ("lighting.volume_oracle", "cross_check.twin")` is removed from both (the only string
  fields of the 89 F16 result files that hold a path, absolute, so they differ between two output folders: computed with a
  stdlib walk over every string value containing `/`), and the rest compared with `==`: `DIFFERENT <case>/result.json <key
  path>` with the first differing key in sorted depth-first order (list items by index). `<key path>` joins the keys and
  list indices with `.` (`independent_metrics.regions.primary-signal.metrics.linear_rmse_max`, `errors.0.message`); the
  walk stops at the first place where the two sides part: a key present on one side only (the path ends at that key), two
  values of different JSON types (the classes null, boolean, number, string, list, object: `int` and `float` are both
  number and compare with `==`, a boolean is never a number; cold read 90b-r2, q5[9]), two lists of different length (the path ends at the first index present on one side
  only), or two unequal scalars. Two NaN values (the checker writes JSON with Python's default `allow_nan`) count as equal.
  The compared fields are the
  per-frame and per-region metrics against the frozen references (`independent_metrics`, `control_metrics`), `coverage`,
  `cross_check`, `repeatability`, `numerical`, `lighting`, the states and the errors;
- every `<case>/volume-oracle/frame-*-view-*.json` (15600 files in the F16 record): the same, with the top-level key
  `provenance` removed (it holds the binary, metallib and source hashes, which differ by construction between the base
  and the tip). `volume-oracle/provenance.json` holds only such hashes and is not compared. Inside a case present on both
  sides, a frame file on one side only is `ONLY-LEFT <case>/volume-oracle/<file>` or `ONLY-RIGHT <case>/volume-oracle/<file>`
  and counts in `l` or `r`; the frame files of a case present on one side only are neither listed nor counted (its
  `ONLY-…` line of `result.json` stands for the case);
- last line of the comparison `f13: <n> compared, <d> different, <l> only left, <r> only right`, `<n>` the files compared.
Then, for every leg, the last line `LEG <name>: IDENTICAL (<n> files)` and exit 0 when `n` > 0 and `d`, `l`, `r` are 0,
else `LEG <name>: <d> different, <l> missing, <r> extra` and exit 1. A `diff` child that exits with neither 0 nor 1, or
prints no `diff:` line, gives no counts: `LEG <name>: comparison failed (exit <n>)` and exit 5 (the internal-error code
of ticket 09a; cold read 90b-r2, q5[8]). A comparator of the states only (the F16 row 9.2
fields) or one that drops the float metrics is the wrong implementation the f13 tests catch.
Disk: the f13 capture writes up to 63037440000 bytes of `.pfm` before the script deletes them, while the baseline keeps
only the probe faces (589992 bytes: `python3 -I -c "print(12*(14+64*64*12))"`, a 14-byte header and 64×64 texels of
three floats per face, `SIDE = 64` in `tools/probe_pfm_author.py`): 76 cases of the frozen plan capture a linear sequence (`python3 -I -c "import json; m =
json.load(open('build/f16-baseline/f13-f14/frozen-manifest.json')); print(sum('--capture-linear-sequence' in c['command']
for c in m['cases']))"` → `76`, in the F16 record of the phase-f16 worktree, since removed; ticket 95b reads the same count at launch from
`<base>/f17-baseline/f13-corpus/frozen-manifest.json`; every case runs `--frames 300` at
`--resolution 640x360`), three float channels each (`python3 -I -c "print(76*300*640*360*12)"` → `63037440000`, 58.7 GiB).
The pre-flight of ticket 95b adds this number (its contracts).

**Control** (`--control`, after a run of the same leg, no GPU process, no lock; `DIR` is read, never renamed; no new folder, or for `f15`, `f16`, `f16-apple9` and `apple9` a new folder with no file of the leg's suffix,
→ `LEG <name>: no capture in <path>` and exit 2; cold read 90b-r3, q5[7]). The control reads the new capture of the leg (the folder of the table
under `DIR`, for example `DIR/f15-check`), never the baseline. A `DIR/control` that exists and is not empty is first
renamed to `DIR/control.stale-<k>` with the `STALE` line (the folder rule of `leg`, applied to that subfolder; nothing
is deleted). `f15`, `f16`, `f16-apple9`, `apple9`: the first file with
the leg's suffix in the order of its path relative to the new folder, sorted as POSIX strings (cold read 90b-r2, q5[10]),
is copied to `DIR/control/<its path relative to the new folder>` (`DIR/f15-check/a/b.pfm` →
`DIR/control/a/b.pfm`, so that it pairs with `<F>/f15-check/a/b.pfm`) with bit 0 of its last byte inverted, then
`["python3","-I","tools/f17_baseline.py","diff",DIR/control,<baseline folder>,"--suffix",<suffix>]` must print `DIFFERENT
<path>` (in the control the lines of the `diff` child are not printed, only the verdict line below; `compare_f13` prints
its own lines as everywhere; cold read 90b-r3, q5[8]). `f13`: the first case in sorted order of `DIR/f13-corpus` whose `independent_metrics.regions` holds a region with a
finite float `metrics.linear_rmse_max` (in the F16 record `ao-cavity-gtao`, region `primary-signal`) is copied to
`DIR/control/<case>/result.json` with that value of its first such region (sorted) replaced by `math.nextafter(v,
math.inf)`; `compare_f13(<F>/f13-corpus, DIR/control, cases=[<case>])` must print `DIFFERENT <case>/result.json …` (its
`ONLY-LEFT` lines of the case's frame files, which the control does not copy, are expected); no such case → `LEG f13: no
case with a finite linear_rmse_max` and exit 2.
Detected (a `DIFFERENT` line, `d` ≥ 1 for `f13`): `CONTROL FAILS <name> <path>` and exit 1; otherwise `control not
detected` and exit 0. This shows on the data of the leg that the comparison sees one bit (one ulp of one metric for f13);
it is a comparator control (rule R3 allows a control on the CPU), because `--debug-post-corrupt` implies `--post` and would
change captures the baseline took without it (review finding 90/B1).

**Command `leaks`** — `{PY} tools/f17_tip_check.py leaks --binary PATH --out DIR [--wait-lock] [--control]` (review
finding 94/M4: nothing attributes a leak to "F17 symbols"; the total of the process is judged). It holds `hold(blocking=<--wait-lock
given>)` (review finding 94/m2: the gate argv of ticket 94 then carries `--wait-lock` and no lock prefix) and starts
`["leaks", "--atExit", "--", PATH] + LEAK_RUN` with `LEAK_RUN` = `BASE` with `--frames 300` in place of `--frames 4`,
followed by `ALL_ON` (a constant of `tools/f17_tip_check.py`, like `LONG`); it applies the folder rule of `leg` to `DIR` first (both forms of `leaks`, without and with
`--control`: a non-empty `DIR` is renamed to `DIR.stale-<k>` with the `STALE` line, then `DIR` is created; the gate rows of
ticket 94 give the two forms two folders), writes the output to `DIR/leaks.txt`, reads the last line that matches
`([0-9]+) leaks? for ([0-9]+) total leaked bytes` and prints `LEAKS <n> leaks, <b> bytes` as soon as it reads that line, before the checks below. The checks, in this order
(cold read 90b-r2, q5[12]): no summary line → `capture failed: no summary line` and exit 6; `n` > 0 → exit 1, whatever
else the output holds (the stacks stay in `DIR/leaks.txt` for the triage by hand); no line equal to `EXIT 0` after stripping white space (cold read 90b-r3, q5[11]) → `capture failed: no
EXIT 0` and exit 6; else exit 0. A busy lock without `--wait-lock` is `LEAKS GPU busy` and exit 4. With `--control` no
application starts and no lock is taken: the tool compiles
`tools/testdata/f17_leak_probe.c` with `["xcrun", "clang", "-O0", "-o", "DIR/leak_probe",
"tools/testdata/f17_leak_probe.c"]` and runs `["leaks", "--atExit", "--", "DIR/leak_probe"]`, writing the output of both
children to `DIR/leaks.txt`; a summary with `n` > 0 → `CONTROL FAILS leaks <n> leaks` and exit 1; `n` equal to 0 →
`control not detected` and exit 0; no summary (a compile that exits non-zero starts no `leaks` child: `DIR/leaks.txt` holds the compile output, one runner
call; cold read 90b-r3, q5[12]) → `capture failed: no summary line` and
exit 6.
The probe is a C program of one function: sixteen times it allocates 4096 bytes with `malloc`, writes every byte, and
overwrites the only pointer with null; then it returns 0. The control shows that the detector of this OS reports a block
nobody references and that the parser reads a count above 0.

**Command `family`** — `{PY} tools/f17_tip_check.py family --expect apple9|native --runs DIR...` (no process). For
every folder directly under a `DIR` that holds a `report.json` (the key folders of a runner output; control folders are
one level deeper and are not read): the line `FAMILY <key>: effective <x>, physical <y>` with
`hardware.effective_capabilities` and `hardware.physical_family` (the report has no key `effective_family`). With
`--expect apple9`: `FAMILY MISMATCH <key>: effective <x>` when `<x>` is not `apple9`, and `NOT FORCED <key>: physical
apple9` when `<y>` is `apple9` (the run would be native on such a device, not a forced one). With `--expect native`:
`FAMILY MISMATCH <key>: effective <x>` when `<x>` differs from `<y>`. Last line `family: <n> reports, <m> mismatched`,
`<m>` the number of keys with at least one such line (a key that prints both counts once; cold read 90b-r2, q5[13]);
exit 1 when `m` > 0, exit 2 with `family: no report.json under <DIR …>` when no report is found (`<DIR …>` the `DIR`
arguments after the join to `REPO`, in argument order, separated by one space; the `FAMILY` lines come in the argument
order of the `DIR`s, the folders of one `DIR` sorted by name; cold read 90b-r3, q5[10]). It is the family check of gates CHN-6b (ticket 91) and CST-4
(ticket 93): the runner of ticket 09a only checks that an `@apple9` key holds the option, not what the run reports.

**Command `options`** — `{PY} tools/f17_tip_check.py options --all` (no process, no lock): prints `ALL_ON` as one line
(above) and exits 0. `--all` is its only form: any other argument, or none, is a usage error (exit 2). Test 21 runs it.

**Usage errors** (exit 2): a bad command line (unknown command or leg `NAME`, a missing required option, `options` without
`--all`) is reported by `argparse` with its own message on standard error, and `main` catches the `SystemExit` of `argparse` and
returns its code, 2 (the rule of the `main` of ticket 09a: a test calls `main(["options"])` and compares the returned
value; cold read 90b-r3, q5[13]); the other exit-2 lines are the ones named
above (`TERRAIN_MATERIALS_DIR is not set`, `LEG <name>: baseline <path> missing`, `LEG <name>: no capture in <path>`,
`LEG f13: no case with a finite linear_rmse_max`, `family: no report.json under <DIR …>`).

**Test 21** (`keys_validate_and_options_print_the_effect_set`; cold read 90b-r2, q4[9]): it loads `tools/f17_keys/90b.py`
(with `tools/` on `sys.path`), asserts that the names of `KEYS` are the eleven of the key table, calls
`f17_check.validate_spec(name, spec)` on each (no `RegistryError`), then runs `main(["options", "--all"])` and asserts exit
0 and one printed line equal to `" ".join(ALL_ON)`, 18 tokens. Against the stub `KEYS` is empty and nothing is printed.

**Limit stated for the caller.** Ticket 01 reran only the visual check and the exactness cases against themselves. A
corpus that is not bit-reproducible from run to run makes its leg red for a reason that is not F17: the A/A form is this
same command with `--binary build/f17-base/phosphor --out build/f17-aa/<name> --wait-lock` (the baseline binary against
its own captures), which ticket 90 runs before it reads a red leg. For `f13` the A/A rerun also shows whether the float
metrics of the checker are bit-stable between two runs of one binary (`repeatability` is checked inside one run only).

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/f17_tip_check.py` as a stub: the constants empty (`BASE = []`, `ALONE = {}`, `DIRT = []`, `ALL_ON = []`,
  `PREFIXES = {}`), `effect_of` returns `None`, `pass_labels` returns `[]`, the four evaluators (`evaluate_alone`,
  `evaluate_still`, `evaluate_resize`, `evaluate_f16_report`) return `{"pass": True}`, `compare_f13` returns `(0, 0, 0, 0)`,
  `main(argv, runner=None, hold=None)` exists and the commands `leg`, `leaks`, `family` and `options` accept their options,
  take no lock, start no child, print nothing and exit 0. Write `tools/f17_keys/90b.py` with `KEYS = {}`. Write
  `tools/test_f17_tip_check.py` with the twenty-two tests of the JSON block (the last, added by the cold-read fixer, types
  a still folder `tip-resize-still` with a `log.txt` of one line `[INFO] Render graph compiled: 12 passes (0 culled), 3
  encoders` and a `report.json` with `post.passes` 14, and asserts pass true and `controls["no-chain"]["fails_gate"]` true;
  then the same folder with a `log.txt` without that line, which must fail with `graph compiled 0 times`, and with
  `post.passes` 0, which must fail with `post.passes 0`):
  dumps are short texts the test types in the form of the first anchor (`p3 [shape=box, label="Post bloom down 0\nbarrier
  …"];`), reports are typed dicts, logs are typed lines, the child runner is a function that records every argv and
  environment, returns typed exits and creates typed files, except for a `diff` call, which (unless the test types its
  answer) it answers as the `diff` of ticket 01 does (cold read 90b-r3, q5[9]): it compares by bytes every file with the suffix under the two folders it is
  given, prints the `DIFFERENT`, `ONLY-LEFT`, `ONLY-RIGHT` lines and the `diff:` line, and returns exit 0 or 1, so the
  control test catches an unchanged copy through `control not detected` (it also asserts that bit 0 of the last byte of
  the copy differs from the source); the lock is a fake `hold` that records its calls; the f13
  fixtures are two small folders typed by the test (case `ao-case` with `result.json` holding
  `independent_metrics.regions.primary-signal.metrics.linear_rmse_max` 0.0524, a `lighting.volume_oracle` path and one
  `volume-oracle/frame-000000-view-0.json` with a `provenance` object; the probe-inputs test adds to the new folder only
  `probe-inputs/analytic-gradient/px.pfm`, a 1×1 PFM, and `probe-author.json`), the apple9 fixture a typed `steps.txt` in the
  format of ticket 01 step 4, the f16 fixture a baseline `f16-check/manifest.json` holding `"keys": ["k1", "k2/n=2"]`
  beside the key folders `k1` and `k2_n_2`, the f15 fixture (a baseline `f15-check` folder, `TERRAIN_MATERIALS_DIR` set in `os.environ`) two calls (a child exit 1 with the output line `RED (exit 1)`,
  then a child exit 1 whose output is `Traceback (most recent call last):` without that line: `LEG f15: capture failed
  (exit 1)` and exit 6, no `diff` call; review cold-read-fix-check m8). Last line `OK` or `FAILED <n>`. Register with `f17_add_python(90b stdlib
  tools/test_f17_tip_check.py)` in `tests/f17/90b.cmake` (ctest `f17_90b_python`).
- **Red:** `{PY} tools/test_f17_tip_check.py` ends with `FAILED 22`: `effect_of` maps nothing, the stub evaluators pass
  every typed dump and report, the commands record no argv, no environment and no lock call, print no line and exit 0
  where 1 or 6 is expected, the registry has no key.
- **Green:** after step 3.
- **Stop if:** a test passes against the stub.

### Step 2 — Names, labels, evaluators
- **Do:** Write the constants, `effect_of`, `pass_labels` and the four evaluators.
- **Green:** the tests of the names and of the evaluators pass: the first four of the JSON block and the three named
  `resize_needs_two_more_compilations`, `f16_report_conditions_hold_on_schema_14` and
  `still_run_needs_a_compilation_and_its_chain_control`; `{PY} tools/test_f17_tip_check.py` ends with `FAILED 15`
  (`python3 -I -c "print(22 - 7)"` → `15`).
- **Stop if:** a name of ticket 03a maps to `None` (a pass was added there: report the name, do not guess its effect).

### Step 3 — `leg`, `leaks`, `family`, `options`, keys
- **Do:** Write `compare_f13`, the four commands (`leg`, `leaks`, `family`, `options`), the probe file and the key module.
- **Green:** `{PY} tools/test_f17_tip_check.py` prints `OK` (22 tests).
- **Stop if:** `validate_spec` of ticket 09a refuses a key field; or `tools/f17_baseline.py diff` has another interface
  than the one ticket 01 states (quote its usage line).

### Step 4 — The parser accepts the keys
- **Do:** `{PY} tools/f17_check.py plan --only chain-alone-bloom --only chain-alone-dof --only chain-alone-motion-blur
  --only chain-alone-chromatic --only chain-alone-vignette --only chain-alone-grade --only chain-alone-grain --only
  tip-resize --only tip-report-visibility --only tip-report-forward --argv-json build/f17-args/90b.json`, then `{ARGS}
  build/f17-args/90b.json`.
- **Green:** the plan lists eleven keys; `{ARGS}` prints `ACCEPT` for every run and control and the last line `launch args:
  19 entries, 0 refused` (eleven runs, seven `second-effect` controls and the `still` control: `python3 -I -c "print(11 + 7 + 1)"`
  → `19`).
- **Stop if:** an entry is refused (quote the line; for example a rule of ticket 03a that excludes `--grain` without
  another effect is a finding for that ticket, not something to work around here).

## Done when
ctest `f17_90b_python` passes (`{PY} tools/test_f17_tip_check.py` → `OK`, 22 tests) and the plan of step 4 is accepted
with 0 refused (writer, L1). Nothing runs on the device in this ticket.

## Out of scope
Running the legs and the keys (tickets 90 and 94). The identity of the visual check and of the exactness cases (command
`identity` of ticket 09f, gate CHN-1). The baselines themselves and their A/A rerun (ticket 01). Rows that start an
existing script directly (ticket 94 writes their argv).

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `test_90b_every_f17_pass_name_belongs_to_one_effect_or_to_the_chain`, failing by value against the stub
  (`effect_of("Post CoC")` is `None`); the script ends with `FAILED 22`.
- Command that proves the ticket is written: `{PY} tools/test_f17_tip_check.py` printing `OK`, then the plan and `{ARGS}`.
- How CHN-5 knows the passes of a run: from the labels of the Graphviz dump, not from the report.
- Why the control of a leg is a flipped bit (one ulp of one metric for f13) and not a corruption option: the corruption
  implies `--post`, which changes captures taken without it.
- What the f13 leg compares: the `result.json` of every case without the two path fields and every volume-oracle frame
  file without `provenance`; the script deletes the linear `.pfm` captures, so no pixel is compared, and keeps only the
  authored probe faces under `probe-inputs/`, which is not a case.
- Which lock a leg takes: `gpu_lock.hold` once (blocking with `--wait-lock`); its child runs with
  `F16_HEAVY_LOCK_WEIGHT=2`, and the f15 child gets a private `--gpu-lock` file.
- Stops: a test green against the stub; a pass name without an effect; a refused key or argv; a changed `diff` interface.
