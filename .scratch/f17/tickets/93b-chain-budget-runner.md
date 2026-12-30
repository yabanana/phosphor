```json plan-ticket
{
 "id": "93b",
 "title": "Runner: tools/f17_budget.py, the keys and the commands that measure the whole post chain against the budget (gates CST-1, CST-2, CST-4, and the allocation row CHN-8j of ticket 94)",
 "epic": "F17.9",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_93b_python through the helper f17_add_python"
  },
  {
   "id": "09a",
   "why": "the key format, validate_spec, the run and control modes and read_report of tools/f17_check.py that the keys and the command measure use"
  },
  {
   "id": "03c",
   "why": "the three rows of decision D17 come from f17_presets.preset(name); this ticket types no preset option"
  },
  {
   "id": "50",
   "why": "it imports MEASURE, unit_sum, spread and measured_frames of tools/f17_chain_cost.py: one measurement window for FUS-0, FUS-2 and CST-1"
  },
  {
   "id": "00b",
   "why": "the command measure reads the machine value of gate CST-1 from tools/f17_thresholds.json, the file its command thresholds generates"
  },
  {
   "id": "09c",
   "why": "step 4 parses every key argv with {ARGS}"
  },
  {
   "id": "03b",
   "why": "the evaluators read the post object of report schema 14 that it defines: post.chain, post.<stage>.present, post.bloom.dirt, post.display.grain, post.display.grade_lut, post.passes (ticket 07b writes it in every --post run; cold read 93b-r3, q4[0])"
  },
  {
   "id": "15",
   "why": "it commits tools/testdata/f17_dirt128.png, the lens-dirt image of EFFECTS_ALL that every budget key loads (cold read 93b-r1, q4[1])"
  },
  {
   "id": "47b",
   "why": "it commits tools/testdata/f17_look33.cube, the look table of EFFECTS_ALL that every budget key loads (cold read 93b-r1, q4[1])"
  }
 ],
 "needs": [],
 "decisions": [
  "D16",
  "D17"
 ],
 "lane": "closure",
 "owns": [
  "tools/f17_budget.py",
  "tools/test_f17_budget.py",
  "tools/f17_keys/93b.py",
  "tests/f17/93b.cmake"
 ],
 "anchors": [
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "list(p.passes)",
   "why": "every timed unit of the report lists the graph passes it holds (member passes): the budget is decided per member pass, not per unit name"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "gpu_allocations",
   "why": "the report key of the allocation count of the measured frames (one number per run)"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "effective_capabilities",
   "why": "the report key that states the effective family of a run; hardware has no key effective_family"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "\"Temporal reconstruction\"",
   "why": "the graph pass of the native resample and of the MetalFX temporal scaler: the reconstruction unit of rows native and temporal"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "\"Display tone map\"",
   "why": "the graph pass of the display kernel (tone curve, grain): part of the budget"
  },
  {
   "file": "tools/f17_presets.py",
   "find": "\"denoised\": SCENE + LIT + (\"--lighting-denoise\", \"custom\"",
   "why": "D17 row b requests the production Float32 denoiser and native reconstruction since RF 53."
  },
  {
   "file": "tools/f16_band.py",
   "find": "SENTINEL_KNOWN_COST = \"Known cost\"",
   "why": "the name of the timed unit that --debug-gpu-cost adds"
  },
  {
   "file": "tools/f16_band.py",
   "find": "An arm declared with `--control` must be OUTSIDE the band: outside gives exit 1 (the tool reports the shift), inside gives exit 3.",
   "why": "the exit codes of the paired band tool that the command off-cost starts"
  },
  {
   "file": "tools/f16_band.py",
   "find": "\"--clouds on --post --upscaler native --temporal-script --fixed-timestep --offscreen --no-ui --no-vsync \"",
   "why": "the default scene of the band tool (Sponza D2) already holds --post and --offscreen: with every F17 option at its default it is the run CST-2 compares"
  },
  {
   "file": "docs/perf-log.md",
   "find": "p50, 2 run): 2,92 / 6,11 / 11,81 ms per 4000 / 8000 / 16000 iterazioni",
   "why": "the recorded cost of the known-cost pass: the source of the iteration counts of the two controls"
  },
  {
   "file": "tools/gpu_lock.py",
   "find": "if all(os.environ.get(name) != value for name, value in HELD.items()):",
   "why": "under tools/heavy_lock.py run --weight 2 the GPU lock is not taken again: why the commands of this ticket may start the runner with --wait-lock inside a quiet window"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "\"Histogram clear\", PassType::Compute,",
   "why": "the post processor adds Histogram clear, Luminance histogram, Exposure and Display tone map in every run with --post, unconditionally: a budget run in which one of them is not a summed member has lost a unit"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "denoise_effective",
   "why": "the report key of the lighting denoiser in effect (snake case), the source of the metric denoise"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "(r.lighting.present ? lightingToJson(r.lighting) : std::string())",
   "why": "the lighting object is written only when shadow passes exist: the UNLIT rows native and temporal have none, so denoise reads none there"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "report.lighting.denoise=lightingDenoiseName(options_.lightingDenoise);",
   "why": "Use the reported denoiser and upscaler for D17. The removed MetalFX roughness pass appears only in historical reports."
  }
 ],
 "tests": [
  {
   "id": "test_93b_budget_units_are_post_exposure_reconstruction_display",
   "level": "L1",
   "mutant": "sum only the units whose name starts with 'Post ': the typed report gives 1.5 ms instead of 3.0 ms (the three exposure passes 0.25, Temporal reconstruction 0.75 and Display tone map 0.5 left out)"
  },
  {
   "id": "test_93b_a_unit_that_mixes_post_and_scene_passes_is_refused",
   "level": "L1",
   "mutant": "decide by the unit name: a unit named 'Display tone map' whose passes list also holds 'Forward' is summed instead of failing with 'mixes'"
  },
  {
   "id": "test_93b_a_missing_stage_never_reads_as_a_cheaper_chain",
   "level": "L1",
   "mutant": "skip the present checks: the report with post.bloom.present false passes with a smaller sum instead of failing with 'bloom absent'"
  },
  {
   "id": "test_93b_every_unconditional_post_pass_must_be_summed",
   "level": "L1",
   "mutant": "check only the group sums: the typed report without the unit 'Exposure' passes with 2.9375 ms instead of failing with 'missing pass Exposure'"
  },
  {
   "id": "test_93b_dirt_is_a_path_string",
   "level": "L1",
   "mutant": "test post.bloom.dirt for true: a report whose post.bloom.dirt is 'tools/testdata/f17_dirt128.png' fails with 'dirt absent' instead of passing"
  },
  {
   "id": "test_93b_denoised_row_counts_metalfx_passes_and_not_the_lighting_denoiser",
   "level": "L1",
   "mutant": "count every pass whose name holds 'denoise': 'F13 denoise temporal' 1.0 ms is added and the sum is 3.5 instead of 2.5"
  },
  {
   "id": "test_93b_a_report_without_lighting_records_denoise_none",
   "level": "L1",
   "mutant": "read report['lighting']['denoise_effective'] directly: the typed UNLIT report without a lighting object ends the evaluator with KeyError instead of metrics denoise 'none'"
  },
  {
   "id": "test_93b_the_median_of_three_repetitions_is_judged_once",
   "level": "L1",
   "mutant": "judge each repetition: the sums 1.9, 1.95, 2.1 give RED instead of GREEN on the median 1.95 with the threshold 2.0; judge the minimum or the first repetition: the sums 1.9, 2.05, 2.1 give GREEN instead of RED on the median 2.05; judge the mean or the middle repetition without sorting: the sums 2.05, 1.0, 2.1 (in repetition order) give GREEN on 1.7166666666666666 or 1.0 instead of RED on the median 2.05"
  },
  {
   "id": "test_93b_only_rows_temporal_and_denoised_are_judged",
   "level": "L1",
   "mutant": "judge the native row too: native median 2.4 with temporal and denoised at 1.9 gives RED instead of GREEN with the native row printed as recorded; judge budget-temporal only: temporal 1.9 with denoised 2.1 gives GREEN instead of RED with the line BUDGET budget-denoised 2.1 ms ABOVE 2.0 ms; match the judged keys by substring: the fused keys at 2.4 give RED instead of GREEN with their RECORDED lines"
  },
  {
   "id": "test_93b_dof_off_must_be_cheaper_or_the_run_is_invalid",
   "level": "L1",
   "mutant": "do not read the control folders: with dof-off sums equal to the main sums measure exits 0 instead of 6 with 'dof-off is not cheaper'"
  },
  {
   "id": "test_93b_known_keys_count_the_known_cost_unit_in_budget_ms",
   "level": "L1",
   "mutant": "use the plain budget-pass rule in evaluate_known: budget_ms of the typed report with a unit 'Known cost' of 6.0 ms is 3.0 instead of 9.0"
  },
  {
   "id": "test_93b_known_cost_control_needs_scaling",
   "level": "L1",
   "mutant": "skip the ratio check: known cost 3.0 ms at n and 3.1 ms at 2n prints CONTROL FAILS instead of 'known cost does not scale' and exit 6"
  },
  {
   "id": "test_93b_known_cost_control_needs_the_sum_to_move_with_the_unit",
   "level": "L1",
   "mutant": "judge budget_ms + known_ms of the 2n run and skip the movement check (the round-1 rule): typed results with budget_ms 3.0 at n and at 2n and known_ms 6.0 and 12.0 print CONTROL FAILS instead of 'INVALID: the budget sum does not contain the known cost (moved 0.0 ms for 6.0 ms)' and exit 6"
  },
  {
   "id": "test_93b_apple9_variant_carries_the_native_report_control",
   "level": "L1",
   "mutant": "return no evaluator control for the variant keys: the result of budget-temporal@apple9-budget lacks controls['native-report'] with fails_gate true"
  },
  {
   "id": "test_93b_keys_validate_and_the_family_variant_forces_apple9",
   "level": "L1",
   "mutant": "build the variant keys from the unchanged argv: budget-temporal@apple9-budget lacks the two elements --force-family apple9"
  },
  {
   "id": "test_93b_off_cost_builds_the_band_command_with_the_baseline_as_arm_a",
   "level": "L1",
   "mutant": "pass the tip binary first: the first --arm of the command is a=<tip> instead of a=<base> (the file the test passes as --base, standing for build/f17-base/phosphor)"
  },
  {
   "id": "test_93b_memory_key_fails_on_allocations_and_reports_the_heap_delta",
   "level": "L1",
   "mutant": "read gpu_allocations of the needed off run: an on report with 3 allocations passes instead of failing with 'gpu allocations 3'"
  },
  {
   "id": "test_93b_measure_without_a_threshold_value_starts_no_child",
   "level": "L1",
   "mutant": "read the threshold value after the children: with the value null the fake runner records three calls before the line 'gate CST-1: no threshold value' instead of none; take a null or absent value for 0.0 (float(value or 0)): measure starts the three children and judges every median above 0.0 instead of exit 5 with no call"
  }
 ],
 "gates": [],
 "state": "cold-read"
}
```

## Objective
One tool measures "the whole post chain plus reconstruction" of decision D16 the same way every time: which timed units
count, in which window, with which effects on, how three repetitions become one number, and how the measurement is shown
to be able to fail. Tickets 93 and 94 call it; neither defines a unit list, a window or a control of its own.

## Contracts

**Why this ticket exists (review findings 93/B1, 93/B2, 93/M1, 93/M2, 90/M2).** Gate CST-1 had no tool, no key and no owner;
its control added a unit that the measured sum did not contain; its window differed from the one of ticket 50. This ticket
owns the keys (gate field `CST-1`, `CHN-8j`, `CST-4`), the evaluators and the commands; the gate objects stay in tickets 93
(CST-1, CST-2, CST-4: timing, quiet window) and 94 (CHN-8j, named `CST-3` until round 2: allocation count, no timing
judgement; rule R4 reserves `CST-n` for tickets 90 and 93). Round 2 (findings
93b/B1, 93b/B2, 93b/M1, 93b/M2): the known-cost control is judged on a sum the evaluator measures, the device control of
the budget keys is `dof-off` (a combination ticket 03a accepts), `dirt` is read as a path and `denoise` from
`lighting.denoise_effective`.

**The measurement, defined once.**
- *Rows:* `f17_presets.preset(row)` for `row` in `native`, `temporal`, `denoised` (ticket 03c: 2560 × 1440 rendered,
  3840 × 2160 output; decision D17 rows reference, (a), (b)).
- *Effects:* every effect of the phase on, with the chain mode the binary runs by default (no `--post-chain` in the argv):
  `EFFECTS_ALL = ["--dof","on","--motion-blur","on","--bloom","on","--bloom-dirt","tools/testdata/f17_dirt128.png",
  "--bloom-dirt-intensity","1","--chromatic-aberration","0.5","--vignette","0.5","--grain","0.5","--grade-lut",
  "tools/testdata/f17_look33.cube"]` (the dirt image of ticket 15 and the 33-per-axis look table of ticket 47b; grain runs
  inside `Display tone map`, ticket 46). The fused mode is measured beside it by the keys `…-fused`, which append
  `["--post-chain","fused"]`.
- *Window:* `cost.MEASURE` of `tools/f17_chain_cost.py` (ticket 50: 256 measured frames after 384 warm-up frames, fixed
  time step, offscreen, saturated clocks, serial GPU timing, synchronous pipelines), by import, never retyped.
- *Statistic:* per run, `budget_ms` = the sum of `gpu_ms.p50` (milliseconds) over the budget units; per key, the median
  of `budget_ms` over three repetitions (the default and the fused mode of one row are two keys and two medians, never
  pooled); the noise is `cost.spread` of the three values.
- *Budget units.* A timed unit is an entry of `report["passes"]`; its member passes are `unit["passes"]` (first anchor),
  or `[unit["name"]]` when that list is empty. A member pass is a **budget pass** when its name starts with `Post ` (every
  F17 pass, ticket 03a) or `MetalFX ` (the passes of the MetalFX denoised scaler: guide preparation, the scaler, the
  radiance restore; sixth anchor), or is one of `Histogram clear`, `Luminance histogram`, `Exposure`,
  `Temporal reconstruction`, `Display tone map`, `Denoised roughness channel`. A unit whose members are all budget passes
  is summed; a unit with none is not; a unit with both fails the run with `unit <name> mixes post and other passes:
  <members>` (`<members>` the member names joined by `, `; its time cannot be split). In the two control keys `budget-temporal-known-n` and `budget-temporal-known-2n`,
  and only there, `Known cost` (seventh anchor) is a budget pass as well: `evaluate_known` calls the same rule with that
  one extra name, so the `budget_ms` of a control run is a measured sum that holds the known unit. The rule and every
  check of `evaluate_budget` below are one function `check_report(report, name, spec, extra=(), skip_dof=False) -> dict`
  (it returns the evaluator's dict): `evaluate_budget` calls it with the defaults, `evaluate_known` with
  `extra=("Known cost",)`, and `measure` with `skip_dof=True` on a `dof-off` control report (the reason `dof absent` is then
  never returned).
  *Required members:* `Histogram clear`, `Luminance histogram`, `Exposure` and `Display tone map` are added by the post
  processor in every run with `--post` (anchor `"Histogram clear", PassType::Compute,` and the three passes after it),
  and `Post pre-exposure` is the first pass of the chain whenever an F17 effect is on (ticket 07); each must be a member
  of a summed unit, else the run fails with `missing pass <name>`. A renamed or lost pass then fails the run instead of
  lowering the sum (review finding 93/B1: an evaluator that undercounts). `Tone curve chart probe` and `EDR capture to SDR` are diagnostic passes: their
  presence fails the run with `diagnostic pass <name> in a budget run`.
  Why the exposure passes are inside: the roadmap line is "Post + MetalFX" and the existing post processor is exposure
  metering, reconstruction and the display kernel; leaving the metering out would lower the sum, so it is counted.
  Why the passes named `F13 denoise …` are outside: they are the lighting denoiser of the custom Float32 path, which runs
  with or without post; when row (b) resolves to that path (decision D17 as amended) its reconstruction unit is
  `Temporal reconstruction` and the row is reported under the name the report states.
- *Groups* (metrics only): `post` (members starting with `Post `), `exposure` (the two histogram passes and `Exposure`),
  `reconstruction` (`Temporal reconstruction`, `Denoised roughness channel`, every `MetalFX ` pass), `display`
  (`Display tone map`). A summed unit belongs to the group of its first member. `Known cost` (the two control keys only)
  is in none of the four: its unit has the group `known`, counts in `budget_ms` and `frame_ms` and in no group sum (the
  four group sums of the typed known-cost report are those of the valid report).
- *What is judged:* rows `temporal` and `denoised` in the default chain mode against the machine value of gate CST-1
  (2.0 ms, decision D16, owner). The native row, the `…-fused` keys and the forced-Apple9 keys are recorded with the same
  validity checks and never compared with the number (D16: forced Apple9 is reported separately and is not an M3
  measurement; D17: the native row is a reference).

**`evaluate_budget(context, name, spec, folder) -> dict`** (evaluator of every budget key; standard library; reads
`folder/report.json` with `f17_check.read_report`). It judges the validity of ONE run and never the threshold. First
failing reason, in this order: `<stage> absent` (`post.dof.present`, `post.motion_blur.present`, `post.bloom.present`,
`post.display.present` not true; words `dof`, `motion blur`, `bloom`, `display`); `dirt absent` (`post.bloom.dirt` absent or not a
non-empty string, a boolean included: ticket 03b writes the path of `--bloom-dirt` as given, empty = none; review finding 93b/M1); `grain off` (`post.display.grain` not above 0); `grade absent` (`post.display.grade_lut` empty);
`chain is <x>` for a `…-fused` key whose `post.chain` is not `fused`; the unit reasons above, in this order: `unit <name>
mixes post and other passes: <members>` (units in report order), `diagnostic pass <name> in a budget run`, `missing pass
<name>` (checked in the order `Histogram clear`, `Luminance histogram`, `Exposure`, `Display tone map`, `Post
pre-exposure`); `no post unit`,
`no display unit`, `no reconstruction unit` (no summed unit of that group); `<unit>: <n> of <m> frames` when a summed
unit has `frames` below `cost.measured_frames(report)`; `<unit>: zero time` when its `gpu_ms.p50` is not above 0;
`gpu allocations <n>` when `report["gpu_allocations"]` is not 0 (a window that allocates is not a timing window);
`render size <w>x<h>, expected <W>x<H>` when (`rendering.input_width_last`, `rendering.input_height_last`) differs from
`f17_presets.render_size(spec["argv"])`; for a key ending in `@apple9-budget`, `family <x>` when
`hardware.effective_capabilities` is not `apple9`. For such a key the result also carries the evaluator control
`native-report`: the family check repeated on a copy of the report whose `hardware.effective_capabilities` is replaced
by its `hardware.physical_family`; `fails_gate` is true when that check fails (on a device whose physical family is
`apple9` it is false and the runner reports the key non-discriminating: a forced run there is not a forced run).
`metrics`: `budget_ms`, the four group sums `post_ms`, `exposure_ms`, `reconstruction_ms`, `display_ms`, `frame_ms`
(`cost.unit_sum` of every entry), `units` = `{<unit name>: {"p50", "p95", "dram_bytes", "group"}}` for every summed unit
(`gpu_ms.p50`, `gpu_ms.p95`, `dram_bytes` of the unit, its group), `chain` (`post.chain`),
`reconstruction` (`rendering.upscaler_effective`), `denoise` (`lighting.denoise_effective`, the string `none` when the
report has no `lighting` object: it is written only when shadow passes exist, so the UNLIT rows native and temporal have
none; review finding 93b/M2), `effective`
(`hardware.effective_capabilities`), `physical` (`hardware.physical_family`).

**Keys of `tools/f17_keys/93b.py`** (`import f17_presets`, `import f17_chain_cost as cost`, `import f17_budget as b`;
`owner` `"93b"`; outputs `["report"]`; `timeout` 600):

| key | gate | argv | control | evaluator |
|---|---|---|---|---|
| `budget-<row>` (3) | CST-1 | `preset(row) + b.EFFECTS_ALL + cost.MEASURE` | `dof-off`: `["--dof","off"]` | `b.evaluate_budget` |
| `budget-<row>-fused` (3) | CST-1 | the same + `["--post-chain","fused"]` | `dof-off` | `b.evaluate_budget` |
| `budget-temporal-known-n`, `budget-temporal-known-2n` | CST-1 | `budget-temporal` + `["--debug-gpu-cost", str(b.KNOWN_N)]` or `str(2 * b.KNOWN_N)` | `cost-off`: `["--debug-gpu-cost","0"]` | `b.evaluate_known` |
| `budget-<row>@apple9-budget` (3) | CST-4 | `budget-<row>` + `["--force-family","apple9"]` | `dof-off`; `cpu_controls` true (`native-report`) | `b.evaluate_budget` |
| `budget-memory-off` | CHN-8j | `preset("native") + cost.MEASURE` | none (`cpu_controls` true) | `b.evaluate_memory_off` |
| `budget-memory` | CHN-8j | the argv of `budget-native` | `cold`: `["--warmup","0"]` | `b.evaluate_memory`, `needs` `budget-memory-off` |

Thirteen keys (`python3 -I -c "print(3+3+2+3+2)"` → `13`). The control `dof-off` replaces `--dof on` (rule
`apply_control` of ticket 09a: it replaces values of options already present and never removes one): the evaluator fails
with `dof absent`. Why not the bloom (review finding 93b/B2): `EFFECTS_ALL` holds `--bloom-dirt <path>`, which
`apply_control` cannot remove, and ticket 03a refuses a dirt path with the bloom off (refusal row 8) and an empty
`--bloom-dirt` value (option table), so a `bloom-off` control process would exit 1, the key would be `capture-failed`
and `measure` could never print `GREEN`. `--dof off` is in no refusal row together with the budget argv: the rows that
name `--dof` are 20 (`--post-reference`), 24 (`--debug-post-view`), 28 and 33 (`--capture-linear-signal`), and no budget
key holds those options; the same holds for `--debug-gpu-cost 0` (control `cost-off`, no row) and `--warmup 0`
(control `cold`; row 15 needs `--post-reference`). Step 4 shows it on the parser. The variant suffix is `@apple9-budget`, not `@apple9`, so that
the matrix run of ticket 91 (`--variant apple9`) does not start timing rows outside a quiet window.
`evaluate_known`: the checks of `evaluate_budget` with `Known cost` as one extra budget pass (so `budget_ms` holds it),
plus one unit named `Known cost` (seventh anchor), checked after every check of `evaluate_budget`: no unit of that name →
`no known-cost unit` (a `Known cost` unit with short frames or zero time is summed, so the general reasons
`<unit>: <n> of <m> frames` and `<unit>: zero time`, which come first, already name it);
`metrics` adds `known_ms`. On the control folder (`--debug-gpu-cost 0`: no such
unit) it fails. `KNOWN_N = 8000`: the record of the tenth anchor (`docs/perf-log.md`) gives 6.11 ms for 8000 iterations and 11.81 ms for 16000
on this device class, each above the 2.0 ms of D16 by itself (the pass has a fixed thread count, so the output size does
not change it); the command below measures the two values again and trusts neither.
`evaluate_memory_off`: first failing reason, in this order: `gpu allocations <n>` (`gpu_allocations` not 0), `post unit
<name>` (`<name>` the unit's name; a unit with a member starting with `Post `), `post.passes <v>` (not 0), or in
its place `post.passes absent` when the report has no `post` object or no `post.passes` (ticket 07b writes the object for every
`--post` run, and the preset holds `--post`); its one evaluator control `one-pass` repeats the check on a copy of the
report with `post.passes` set to 1 (the `post` object created when absent) and must fail.
`evaluate_memory` checks only its own two reasons, in this order (not the stage, dirt, grain or grade checks of
`evaluate_budget`): `gpu allocations <n>` when the count is not 0; `heap did not grow` when `graph.heap_bytes` is not above
the value of the `budget-memory-off` report; `metrics`: `gpu_allocations`, `heap_bytes`, `heap_bytes_off`, `heap_delta`,
`max_live_bytes`, and `dram_bytes`, the sum of `dram_bytes` of the units whose members are all budget passes. The control `cold` measures from the first frame:
first-use allocations fall inside the measured frames and the evaluator must fail with `gpu allocations <n>`.

**Commands of `tools/f17_budget.py`.** Every child process is started through one injectable function
`runner(argv) -> (exit, output)` (the unit tests replace it); the tool takes no lock itself. The tool and its test insert
the absolute path of `tools/` (`pathlib.Path(__file__).resolve().parent`) at the front of `sys.path` before they import
`f17_check`, `f17_presets`, `f17_chain_cost` or `f17_budget` (under `python3 -I` the folder of the script is not on the
path; the rule of the runner of ticket 09a, which does the same for the key module). The entry point is
`main(argv, runner=None) -> int`, called by the script with `sys.argv[1:]`; `None` selects `run_child(argv)` (runs `argv`
with `subprocess.run`, working directory the repository root `REPO = pathlib.Path(__file__).resolve().parent.parent`,
standard error merged into standard output, returns `(returncode, output)`); the tests call `main` with a fake runner. A
number in a printed line is `str(round(float(v), 6))` (`2.0`, `1.95`, `0.1` for `9.1 - 9.0`, `1.716667`), `dram_bytes`
included. Streams, as in ticket 09a: a line that comes with exit 2 goes to standard error, one line naming the broken
rule (for example `--binary <path> is not a file`, `--repeat below 1`, `--control with --variant`,
`--binary and --base are the same file`, `bad thresholds file <path>`, `no results.json in <DIR>`), and an `argparse`
error is returned as 2; every other line (tables, `STALE moved to …`, `BUDGET …`, `RECORDED …`, `INVALID …`,
`gate CST-1: no threshold value`, `KNOWN COST …`, `BUDGET SUM …`, `CONTROL FAILS …`, `control not detected`, `GREEN`,
`RED (exit 1)`, the band tool's output) goes to standard output, whose last line is "the last line" of a test. `main`
first makes `--binary`, `--base`, `--out`, `--thresholds` and each `--runs` folder absolute against the caller's
working directory (the children run at `REPO`, and `f17_check.py` resolves its own options the same way); the default
`FILE` is `REPO / "tools/f17_thresholds.json"`.
- `measure --binary PATH --out DIR [--repeat N] [--variant apple9-budget] [--control known-cost] [--wait-lock]
  [--thresholds FILE]` (default `N` 3, default `FILE` `tools/f17_thresholds.json`; the tests pass a typed file). Usage
  errors (exit 2): `--binary` or `--out` missing, `--binary` not an existing file, `N` below 1, a `--control` other than
  `known-cost`, `--control` together with `--variant`. Before any child: the threshold value is read (below; never with
  `--variant apple9-budget`), then a `DIR` that exists and is not empty is renamed to `DIR.stale-<k>` (rule R10, the
  smallest `k` ≥ 1 not in use, the line `STALE moved to <path>`) and `DIR` is created. For `k` = 1 … N it starts
  `[sys.executable, "-I", "tools/f17_check.py", "run", "--binary", PATH,
  "--out", DIR/r<k>, "--only", <key>, …, "--wait-lock"]` with the six keys `budget-<row>` and `budget-<row>-fused`
  as `--only` pairs in name order (with `--variant apple9-budget`: the three variant keys, then `"--variant",
  "apple9-budget"`); the child's `--wait-lock`, last, is there only when `measure` was given `--wait-lock`. The first child that does not exit 0 → the line
  `INVALID r<k>: <the child's last line>` and exit 6 (here and below the last non-empty line of its output with trailing
  white space removed, empty when there is none), and no further child starts (an invalid measurement is never a
  verdict). Then, from the three
  `results.json`: per key the median and `cost.spread` of `budget_ms` (`result.metrics.budget_ms` of the key), and the
  median of `budget_ms` of the `dof-off` control folders `DIR/r<k>/<key>/control-dof-off/report.json`, recomputed by
  `check_report(…, skip_dof=True)` with the spec `{"argv": <the key's "argv" in that results.json>}` (ticket 09a writes the
  main-run command there; `f17_presets.render_size` reads its `--resolution` and `--render-scale`; `measure` loads no
  registry) (a control report that fails another reason → `INVALID <key>:
  dof-off r<k>: <reason>` and exit 6); a key whose control median is not strictly below the median of its own three values →
  `INVALID <key>: dof-off is not cheaper` and exit 6 (medians are compared, never single repetitions). It writes
  `DIR/record.json` with the six fields of conventions rule R4 (`gate` = `CST-1`, or `CST-4` with `--variant
  apple9-budget`; `command` = the argv of the call as one string, `"python3 -I tools/f17_budget.py " + " ".join(argv)`, `argv` being
  the list `main` received, before its paths are made absolute;
  `value` = `{key: median}`, `control_value` = `{key: dof-off median}`, `noise` = `{key: spread}`, `threshold` = the machine
  value, or `null` with the variant), and prints, per key in name order, its Markdown table and then its line:
  `BUDGET <key> <median> ms <= <t> ms`,
  `BUDGET <key> <median> ms ABOVE <t> ms` (judged keys: `budget-temporal`, `budget-denoised`) or `RECORDED <key> <median>
  ms`. Last line `GREEN` (exit 0) or `RED (exit 1)` when a judged median is above the value. The value is
  `gates["CST-1"]["value"]` of `FILE`, read before the first child so that no GPU time is spent without it; absent or
  `null`, not a number (a `bool` included), or `FILE` absent → `gate CST-1: no threshold value` and exit 5; a `FILE` that is not JSON or whose `gates` is not
  an object → `bad thresholds file <path>` and exit 2 (the rule of ticket 09a).
  With `--variant apple9-budget` nothing is judged against the number: `GREEN` when the three repetitions are valid.
  *Table of a key:* the line `### <key>`, then the header `| unit | group | p50 ms | p95 ms | dram_bytes |`, the line
  `|---|---|---|---|---|` and one line per
  summed unit in the order of the report, then the lines `| post_ms | … |`, `| exposure_ms | … |`, `| reconstruction_ms |
  … |`, `| display_ms | … |`, `| frame_ms | … |` (value in the p50 column, other columns empty) and the line `chain <chain>,
  reconstruction <reconstruction>`; every number is the median over the repetition folders of the same field of
  `result.metrics` (`units`, the group sums, `frame_ms`), `chain` and `reconstruction` those of the first folder. Every row
  is `"| " + " | ".join(cells) + " |"` with an empty string for an empty cell (`| post_ms |  | 1.5 |  |  |`). The tables
  are those of the keys whose `result.metrics` holds `units` in the first folder, in name order (other keys skipped).
- `measure … --control known-cost`: after the threshold value and the folder rule above, starts one runner child with
  `--only budget-temporal-known-n --only
  budget-temporal-known-2n` into `DIR/known`, with `--wait-lock` last when `measure` was given it, as above (a child that does not exit 0 → `INVALID known: <its last line>` and exit 6)
  and reads `budget_ms` and `known_ms` of the two runs from its `results.json`; it writes no `record.json`. It prints `KNOWN COST n <a> ms, 2n <b> ms,
  ratio <b/a>` and `BUDGET SUM n <x> ms, 2n <y> ms, moved <y-x> ms for <b-a> ms`. Then, in this order:
  (the two bands below are closed: a value equal to a bound is inside)
  1. `ratio` outside 1.5 … 2.5 → `INVALID: known cost does not scale` and exit 6 (the timing is not trusted; the recorded
     pairs give `python3 -I -c "print(6.11/2.92, 11.81/6.11)"` → `2.0924657534246576 1.932896890343699`, a unit that
     ignores the count gives 1);
  2. `(y − x) / (b − a)` outside 0.5 … 1.5 → `INVALID: the budget sum does not contain the known cost (moved <y-x> ms for
     <b-a> ms)` and exit 6 (review finding 93b/B1: the measured sum must move with a GPU cost the budget rule attributes to
     it; the band is a declared design choice of this ticket, wide enough for the exclusive-contribution timing of
     `--gpu-timing-serial` and narrow enough that a sum that ignores the unit, which moves by 0, fails it);
  3. the judgement of the gate applied to `y`, by the same function that judges the medians of `budget-temporal` (the
     machine value of CST-1): above it → `CONTROL FAILS CST-1 known-cost` and exit 1; else `control not detected` and
     exit 0.
  No number is added by hand: the sum the control judges is the one the evaluator measured, so a sum that does not follow
  the GPU (a cached or constant `budget_ms`, a key whose `--debug-gpu-cost` never reaches the application, units chosen by
  unit name instead of member passes) makes the control invalid instead of red. What the control cannot show — a whole
  group the rule leaves out on another row — is caught by the required members above and by the unit tests.
- `off-cost --binary PATH --base PATH --out DIR [--control]`: applies the folder rule of `measure` (a non-empty `DIR` is
  moved to `DIR.stale-<k>`: the band tool refuses a non-empty `--out`), prints the child's output unchanged (`sys.stdout.write(output)`, then a newline when it does not end with one), and builds and
  starts
  `[sys.executable, "-I", "tools/f16_band.py", "run", "--out", DIR, "--arm", "a=<base>", "--arm", "aa=<base>", "--arm",
  "b=<binary>", "--aa", "aa", "--band-ms", "0.10", "--abs-ms", "1000"]` and exits with its exit code (0 band met,
  1 exceeded, 7 void, 75 no quiet window; eighth anchor). The scene is the tool's default (Sponza D2, which holds `--post`
  and no F17 option; ninth anchor); the band 0.10 ms on the median of the paired p95 deltas is F16 decision 13;
  `--abs-ms 1000` switches off the absolute 16.67 ms limit of that tool, which judges the F13/F14 frame budget and is not
  a statement of this phase. With `--control`: only the two arms `a=<base>` and `c=<binary>,--debug-gpu-cost,4000`, with
  `--control c` in place of `--aa aa` (no `aa` arm; `--band-ms 0.10` and `--abs-ms 1000` kept; the band tool needs two arms),
  that is `[sys.executable, "-I", "tools/f16_band.py", "run", "--out", DIR, "--arm", "a=<base>", "--arm",
  "c=<binary>,--debug-gpu-cost,4000", "--control", "c", "--band-ms", "0.10", "--abs-ms", "1000"]`:
  the band tool exits 1 when the known cost is outside the band (2.92 ms recorded for 4000 iterations, tenth anchor,
  `python3 -I -c "print(2.92/0.10)"` → `29.2` bands) and 3 when it is inside. `--binary` and `--base` must both be existing
  files and not the same file (`os.path.samefile` false; a copy at another path is a different file), else exit 2.
- `table --runs DIR…`: only the Markdown tables of `measure` (above; no `BUDGET`, `RECORDED`, `GREEN` or `RED` line, no
  threshold read), exit 0, for existing folders (no process); a `DIR` without `results.json` is exit 2 with
  `no results.json in <DIR>`; each `DIR` is one
  repetition folder `r<k>` holding the `results.json` of one runner invocation (ticket 93 passes `…/r1 …/r2 …/r3`), and the
  medians are taken over the folders given.
- Exit 2 for a usage error.

**Not measured here, stated so that no reader assumes it.** The preset scene of ticket 03c is the procedural bench 2; this
tool does not know whether anything moves in it, and a motion blur whose vectors are zero takes its cheap path. The cost of
motion blur on a moving image is gate MBL-9 (ticket 38b, scene `mb-camera`, native 3840 × 2160). Ticket 93 reports both
numbers side by side; a budget preset with camera motion is a request to ticket 03c (resolution note of the closure lane).

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/f17_budget.py` as a stub: the constants `EFFECTS_ALL = []`, `KNOWN_N = 0`; `evaluate_budget`,
  `evaluate_known`, `evaluate_memory_off` and `evaluate_memory` return `{"pass": True}`; every command accepts its options,
  starts no child, prints nothing and exits 0. Write `tools/f17_keys/93b.py` with `KEYS = {}`. Write
  `tools/test_f17_budget.py` with the eighteen tests of the JSON block. Test 18 (added by the cold-read fixer) calls
  `measure` three times with a fake runner that records every call and returns `(0, "GREEN")`: with `--thresholds` a typed
  file `{"gates": {"CST-1": {"value": null}}}`, with `{"gates": {}}`, and with the null file and `--control known-cost`;
  each call must end with the last line `gate CST-1: no threshold value` and exit 5, and the runner must record no call. Reports are dicts the test types and writes as
  `report.json` in a temporary folder; `results.json` files are written by the test in the format of ticket 09a; the child
  runner is replaced by a function that returns typed exits and writes typed folders; `--binary` and `--base` name files
  the test writes into its temporary folder, and `--thresholds` a typed file `{"gates": {"CST-1": {"value": 2.0}}}`. Typed values (binary fractions, so
  the sums are exact): units `Post grade` 0.5, `Post vignette` 0.75, `Post pre-exposure` 0.25, `Histogram clear` 0.0625,
  `Luminance histogram` 0.125, `Exposure` 0.0625, `Temporal reconstruction` 0.75, `Display tone map` 0.5 (sums
  `python3 -I -c "print(0.5+0.75+0.25, 0.5+0.75+0.25+0.0625+0.125+0.0625+0.75+0.5, 3.0-0.0625, 3.0+6.0)"` → `1.5 3.0
  2.9375 9.0`: the `Post ` units only, the whole set, the set without `Exposure`, the set with a `Known cost` of 6.0); the
  denoised report `Post grade` 0.25, `Post pre-exposure` 0.25, the three exposure units as above, `MetalFX temporal
  denoised HDR` 0.5, `Denoised roughness channel` 0.75, `Display tone map` 0.5, `F13 denoise temporal` 1.0 (`python3 -I
  -c "print(0.25+0.25+0.0625+0.125+0.0625+0.5+0.75+0.5, 2.5+1.0)"` → `2.5 3.5`), with `lighting.denoise_effective`
  `"metalfx"` (one of the three values `src/app/engine.cpp` writes: `metalfx`, `custom`, `off`); `post.bloom.dirt`
  `"tools/testdata/f17_dirt128.png"` in every valid report, and one UNLIT report without a `lighting` object; the three
  repetitions 1.9, 1.95, 2.1 (`python3 -I -c "import statistics; print(statistics.median([1.9,1.95,2.1]))"` → `1.95`)
  and, in the same test, 1.9, 2.05, 2.1 (`python3 -I -c "import statistics; print(statistics.median([1.9,2.05,2.1]))"` →
  `2.05`: `RED (exit 1)`), then 2.05, 1.0, 2.1 typed in repetition order r1, r2, r3 (`python3 -I -c "import statistics as
  s; v=[2.05,1.0,2.1]; print(s.median(v), s.mean(v), v[1])"` → `2.05 1.7166666666666666 1.0`: `RED (exit 1)`; the mean
  and the unsorted middle repetition give GREEN; round-4 finding 93b B1). In test 8 the triples are the repetitions of
  `budget-temporal`, with every repetition of `budget-denoised` at 1.9; in test 9 a second case with temporal 1.9 and
  denoised 2.1, which prints `BUDGET budget-denoised 2.1 ms ABOVE 2.0 ms` and `RED (exit 1)` (round-3 finding 93b B1);
  and in the GREEN case of test 9 `budget-temporal-fused` and `budget-denoised-fused` at 2.4, printed as `RECORDED
  budget-temporal-fused 2.4 ms` and `RECORDED budget-denoised-fused 2.4 ms` (a key match by substring would judge them;
  round-4 finding 93b m1);
  the known-cost results `budget_ms` 9.0 and 15.0 with `known_ms` 6.0 and 12.0 (moved 6.0 for 6.0: contained, then red),
  and 3.0 and 3.0 with 6.0 and 12.0 (moved 0.0: invalid), and for test 12 `budget_ms` 9.0 and 9.1 with `known_ms` 3.0 and
  3.1 (`python3 -I -c "a,b,x,y=3.0,3.1,9.0,9.1; print(b/a, (y-x)/(b-a))"` → `1.0333333333333334 0.9999999999999956`: the
  ratio fails, while the movement check and the judgement of `y` above 2.0 would pass, so the mutant prints `CONTROL
  FAILS`). In tests 8 to 10 the typed `results.json` of a repetition holds, for each key, `result.metrics` = the metrics
  `evaluate_budget` returns for the name `budget-temporal` on the valid report, with `budget_ms` replaced by the typed value,
  and `argv` = `f17_presets.preset("temporal") + EFFECTS_ALL + cost.MEASURE` (the three rows render 2560 × 1440, ticket
  03c, the size of the typed report); every key and repetition a
  case does not type has `budget_ms` 1.9; every `control-dof-off/report.json` is the valid report without the units `Post
  grade` and `Post vignette`, with `post.dof.present` false and `post.chain` `"fused"` (so that the fused keys pass their
  chain check): `python3 -I -c "print(0.25+0.0625+0.125+0.0625+0.75+0.5)"` → `1.75`, below every median of tests 8 and 9,
  above the r2 value 1.0 of the third triple (a comparison per repetition would print `INVALID` there); test 10 types
  every main repetition at 1.75, equal to its control. Test 14 builds its spec by hand (`{"argv":
  f17_presets.preset("temporal") + EFFECTS_ALL + cost.MEASURE + ["--force-family", "apple9"]}`, name
  `budget-temporal@apple9-budget`) and does not read `KEYS`, which step 3 writes. Test 15 loads only
  `tools/f17_keys/93b.py`, by path (`importlib.util.spec_from_file_location("f17_keys_93b", REPO / "tools/f17_keys/93b.py")`),
  calls `f17_check.validate_spec(name, spec)` on each of its keys, then `f17_check.validate_registry(KEYS)`. Fields the typed
  values above leave open are typed as: every unit `frames` 256, `gpu_ms.p95` equal to its p50, `dram_bytes` 1024;
  `post.display.grain` 0.5, `post.display.grade_lut` `"tools/testdata/f17_look33.cube"`, `post.chain` `"explicit"`;
  `rendering.upscaler_effective` `"temporal"` (`"native"` in the denoised report); `hardware.effective_capabilities` and
  `hardware.physical_family` `"apple10"` (test 14: effective `"apple9"`). The script prints one line
  `FAIL <name>: <reason>` per failing test (any `Exception` a test raises fails it, reason `<type name>: <message>`, so a
  crash is counted and never ends the script; the tests read results with `.get(...)` so that against the stub they fail
  on an assertion, by value) and a last line `OK` (exit 0) or `FAILED <n>` (exit 1). Register it in
  `tests/f17/93b.cmake` with `f17_add_python(93b stdlib tools/test_f17_budget.py)` (ctest `f17_93b_python`).
- **Red:** `{PY} tools/test_f17_budget.py` ends with `FAILED 18`: the stub evaluators pass every typed report (no reason
  is returned), the commands print no line and exit 0 where 1, 5 or 6 is expected, and the registry has no key.
- **Green:** after step 3.
- **Stop if:** a test passes against the stub; or `tools/f17_chain_cost.py` does not export `MEASURE`, `unit_sum`,
  `spread` and `measured_frames` under these names (ticket 50 changed: report, do not copy the constants).

### Step 2 — Evaluators
- **Do:** Write the budget-pass rule, the four evaluators and the constants of Contracts.
- **Green:** the tests of the evaluators pass: the first seven of the JSON block,
  `test_93b_known_keys_count_the_known_cost_unit_in_budget_ms`, `test_93b_apple9_variant_carries_the_native_report_control`
  and `test_93b_memory_key_fails_on_allocations_and_reports_the_heap_delta`; `{PY} tools/test_f17_budget.py` ends with
  `FAILED 8` (`python3 -I -c "print(18 - 10)"` → `8`: tests 8, 9, 10, 12, 13, 15, 16 and 18 wait for step 3).
- **Stop if:** a pass name of Contracts is no longer the one the anchors show (the list is then stale: report the name;
  `Post pre-exposure` is not in the tree before ticket 07: compare it with `kPreExposure` of ticket 03a and conventions.md).

### Step 3 — Commands and keys
- **Do:** Write `measure`, `off-cost`, `table` and `tools/f17_keys/93b.py`.
- **Green:** `{PY} tools/test_f17_budget.py` prints `OK` (18 tests).
- **Stop if:** `validate_spec` of ticket 09a refuses a field of a key (quote its reason).

### Step 4 — The parser and the registry accept the keys
- **Do:** `{PY} tools/f17_check.py plan --only budget-native --only budget-temporal --only budget-denoised --only
  budget-native-fused --only budget-temporal-fused --only budget-denoised-fused --only budget-temporal-known-n --only
  budget-temporal-known-2n --only budget-memory --argv-json build/f17-args/93b.json`, then `{PY} tools/f17_check.py plan
  --variant apple9-budget --only budget-native@apple9-budget --only budget-temporal@apple9-budget --only
  budget-denoised@apple9-budget --argv-json build/f17-args/93b-apple9.json` (with `--variant` the selected set holds only
  the names ending in `@apple9-budget`, ticket 09a), then `{ARGS}` on each file.
- **Green:** the first plan lists ten keys (`budget-memory-off` is added by `needs`), the second three; `{ARGS}` prints
  `ACCEPT` for every run and control and `0 refused` twice.
- **Stop if:** an entry is `REFUSED` (quote the line: an option of ticket 03a or a rule between options excludes the
  command as written; report it, change no option here).

## Done when
ctest `f17_93b_python` passes (`{PY} tools/test_f17_budget.py` → `OK`, 18 tests) and the two plans of step 4 are accepted
with 0 refused (writer, L1). Nothing runs on the device in this ticket.

## Out of scope
Running the keys and the verdicts (ticket 93 for CST-1, CST-2 and CST-4, ticket 94 for CHN-8j). The per-effect cost gates
(BLM-4, DOF-8, MBL-9, GRD-6) and the fusion gates (FUS-0, FUS-2). The presets (ticket 03c). Any optimisation.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `test_93b_budget_units_are_post_exposure_reconstruction_display`, failing by value against the stub (no
  `budget_ms` in the metrics); the script ends with `FAILED 18`.
- Command that proves the ticket is written: `{PY} tools/test_f17_budget.py` printing `OK`, then the two plans and `{ARGS}`.
- Which units make the budget: every unit whose member passes all start with `Post ` or `MetalFX ` or are one of the six
  named passes (plus `Known cost` in the two control keys only); a mixed unit fails the run, and so does a run in which one
  of the five required passes is not summed.
- What is compared with 2.0 ms: the median over three repetitions of `budget_ms` of `budget-temporal` and
  `budget-denoised`; nothing else.
- How the gate is shown able to fail: `dof-off` (a missing stage is refused and must be cheaper; not `bloom-off`, which
  ticket 03a refuses beside the dirt path) and `known-cost` (the measured `budget_ms` of the control keys must move with
  the known unit, then turn red through the gate's own judgement).
- Stops: a test green against the stub; missing exports of ticket 50; a renamed pass; a refused key field or argv.
