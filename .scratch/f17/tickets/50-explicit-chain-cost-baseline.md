```json plan-ticket
{
 "id": "50",
 "title": "Cost of the explicit chain: the cost tool, the square look table and the baseline keys on the three budget presets",
 "epic": "F17.5",
 "kind": "runner",
 "roadmap": [
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "03c",
   "why": "tools/f17_presets.py holds the argv of the three budget rows of decision D17; the keys call f17_presets.preset(<name>) and this ticket defines no preset"
  },
  {
   "id": "09a",
   "why": "the key format, the evaluator contract, the reader read_report and the mode plan that the keys of this ticket are checked with"
  },
  {
   "id": "03a",
   "why": "the effect options of every key argv (--dof, --motion-blur, --bloom, --chromatic-aberration, --vignette, --grade-lut, --post-chain) exist in the parser only after it"
  },
  {
   "id": "03b",
   "why": "the report fields post.chain and post.<stage>.present the evaluator reads are written by it"
  },
  {
   "id": "41",
   "why": "the committed square table must be a .cube file its parser accepts (LUT_3D_SIZE 17, red index fastest, domain 0..1)"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} that step 4 runs on every key argv"
  },
  {
   "id": "02",
   "why": "its registry loads tools/f17_keys/50.py and its helper f17_add_python registers the ctest f17_50_python"
  }
 ],
 "needs": [],
 "decisions": [
  "D13",
  "D17"
 ],
 "lane": "fusion",
 "owns": [
  "tools/f17_chain_cost.py",
  "tools/test_f17_chain_cost.py",
  "tools/f17_keys/50.py",
  "tools/testdata/f17_fused_square17.cube",
  "tests/f17/50.cmake"
 ],
 "anchors": [
  {
   "file": "src/diagnostics/bench_report.h",
   "find": "u64                      dramBytes = 0; // estimated DRAM bytes per frame",
   "why": "the per-unit record of the report: name, GPU time statistics and the DRAM bytes estimate used for rule O1"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "} else if (arg == \"--gpu-timing-serial\") {",
   "why": "the option that serialises the timed units; with --no-vsync it is the saturated-clock mode per-pass times are compared in"
  },
  {
   "file": "tools/f16_costs.py",
   "find": "MEASURED_PASSES = (\"Transparency\", \"Transparency composite\", \"Opaque colour pyramid\", \"Opaque depth copy\", \"Particle step\",",
   "why": "the existing F16 cost tool: its measurement window (--frames 256 --warmup 384 with --fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync, three lines above) is the one MEASURE repeats"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "\"\\\", \\\"input_width_last\\\": \" + std::to_string(v.inputWidth) +",
   "why": "the report field rendering.input_width_last (with input_height_last and upscaler_effective next to it): the render size and the reconstruction a run really used"
  }
 ],
 "tests": [
  {
   "id": "test_50_sum_counts_only_post_units",
   "level": "L1",
   "mutant": "include Display tone map in the sum: the typed report gives 1.75 instead of 1.25"
  },
  {
   "id": "test_50_missing_stage_is_red",
   "level": "L1",
   "mutant": "skip the check of post.bloom.present: the report in which it is false passes instead of failing with the reason bloom absent"
  },
  {
   "id": "test_50_short_unit_is_red",
   "level": "L1",
   "mutant": "ignore the frames field: a Post grade unit with 255 frames in a report whose other units have 256 passes instead of failing"
  },
  {
   "id": "test_50_spread_is_range_over_median",
   "level": "L1",
   "mutant": "divide the range by the mean: the spread of (1.0, 1.0, 1.3) is 0.2727272727272728 instead of 0.30000000000000004"
  },
  {
   "id": "test_50_table_lists_bytes_per_unit",
   "level": "L1",
   "mutant": "print the GPU times only: the table row of Post grade lacks the value 66355200"
  },
  {
   "id": "test_50_square_table_is_a_cube_file_of_size_17",
   "level": "L1",
   "mutant": "loop the red index slowest instead of fastest: the second data line is 0.0 0.0 0.00390625 instead of 0.00390625 0.0 0.0"
  },
  {
   "id": "test_50_keys_take_their_rows_from_the_presets",
   "level": "L1",
   "mutant": "build fused-baseline-temporal from preset(\"native\"): the value after --upscaler in its argv is native instead of temporal"
  },
  {
   "id": "test_50_fused_unit_or_wrong_render_size_is_red",
   "level": "L1",
   "mutant": "drop the render-size check: a report with input size 3840x2160 for a preset that renders 2560x1440 passes instead of failing"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The tool that turns a report into the cost of the post chain (per pass: GPU time and bytes, rule O1), the look table the
fusion tickets need, and the three runner keys that measure the explicit chain on the budget presets. Nothing is measured here:
gate FUS-0 of ticket 50b runs these keys.

## Contracts
- Presets (conventions rule R4, open item B4): the scene, lighting, reconstruction and size options of a key come from
  `f17_presets.preset(name)` of ticket 03c, `name` in `native`, `temporal`, `denoised` (rows reference, (a) and (b) of
  decision D17 as amended on 2026-12-13: row (b) is the lit preset as the product runs it, named after the reconstruction
  the report states). This ticket types no preset option and depends on no cost ticket.
- Key format and evaluator contract: ticket 09a (fields `gate`, `owner`, `argv`, `outputs`, `controls`, `cpu_controls`,
  `needs`, `numpy`, `timeout`, `sequence_frames`, `evaluate`, and no other). The evaluators of this ticket use the standard
  library only (`"numpy"` absent), so `plan`, `run` and `evaluate` all work under `{PY}`.
- FUS-0 has no numeric bound, so `evaluate_baseline` reads no threshold.

**`tools/f17_chain_cost.py`** (standard library; imports `read_report` from `f17_check` and `f17_presets`):
- `post_units(report) -> list`: the entries of `report["passes"]` whose `name` starts with `Post ` (each compute pass is its
  own timed unit; the existing passes `Exposure`, `Temporal reconstruction`, `Display tone map` do not start with `Post `).
- `unit_sum(units) -> float`: the sum of `gpu_ms.p50` in milliseconds; `frame_sum(report)`: the same over every entry.
- `spread(values)` = `(max − min) / median`.
- `measured_frames(report)` = the largest `frames` over the entries of `report["passes"]` (a unit present in every measured
  frame has that count).
- `evaluate_baseline(context, name, spec, folder) -> dict`, reading `folder / "report.json"`. It fails with the first
  reason that applies, in this order: `chain is <x>` when `post.chain` is not `explicit`; `<stage> absent` when
  `post.dof.present`, `post.motion_blur.present`, `post.bloom.present` or `post.display.present` is not true (stage words
  `dof`, `motion blur`, `bloom`, `display`); `fused unit in the explicit chain` when a unit is named `FUSED_UNIT`;
  `<unit>: <n> of <m> frames` when a `Post ` unit has `frames` below `measured_frames`; `<unit>: zero time` when its
  `gpu_ms.p50` is not above 0; `gpu allocations <n>` when `report["gpu_allocations"]` is not 0;
  `render size <w>x<h>, expected <W>x<H>` when (`rendering.input_width_last`, `rendering.input_height_last`) differs from
  `f17_presets.render_size(spec["argv"])`. `metrics`: per unit `p50`, `p95`, `dram_bytes`; `post_ms` (`unit_sum` of the
  `Post ` units); `frame_ms` (`frame_sum`); `reconstruction` = `rendering.upscaler_effective` (recorded, not judged: it is
  the name row (b) is reported under, D17).
- `table(results) -> str`: one Markdown row per unit with p50, p95 and `dram_bytes`, then the two sums.
- `cube_text() -> str`: the line `LUT_3D_SIZE 17`, then 4913 lines `r² g² b²` for the grid point (r, g, b) = (i/16, j/16,
  k/16), the red index fastest (the layout ticket 41 parses), each value printed with `repr` of a Python float, lines ended
  by `\n` (`python3 -I -c "print(17**3, repr((1/16)**2), repr(0.0), max(((i+1)**2-i**2)/16 for i in range(16)))"` →
  `4913 0.00390625 0.0 1.9375`: the second data line is `0.00390625 0.0 0.0`, and the largest slope of the table, 1.9375,
  is the gain G of ticket 51). A table that is not the identity is needed because the order of vignette and grade is
  invisible through an identity table.
- Commands: `write-lut OUT.cube` (writes `cube_text()`); `record --gate ID --runs DIR DIR DIR --out FILE` (reads the three
  `results.json` of the runner, writes the record of ticket 50b and prints `table` for each run; used by tickets 50b and 54b).
  The record keeps the six fields of conventions rule R4 with one entry per key where a number is per row:
  `{"gate": ID, "command": <the argv of this call as one string>, "value": {<key>: median of post_ms}, "control_value":
  {<key>: <state of the key's device control in results.json>}, "noise": {<key>: spread of the three post_ms}, "threshold":
  null}`.

- Module constants of `tools/f17_chain_cost.py`, which the key modules of tickets 50 and 53 import (a key module is loaded
  by path under the name `f17_keys_<stem>`, ticket 02, so one key module cannot import another): `EFFECTS_ON` =
  `["--dof","on","--motion-blur","on","--bloom","on","--chromatic-aberration","0.5","--vignette","0.5","--grade-lut",
  "tools/testdata/f17_fused_square17.cube","--post-chain","explicit"]`, `MEASURE` = `["--frames","256","--warmup","384",
  "--fixed-timestep","--offscreen","--no-ui","--no-vsync","--gpu-timing-serial","--pipeline-sync"]` (the window of the
  third anchor), `OPERATOR_UNITS = ("Post chromatic aberration", "Post vignette", "Post grade")` and
  `FUSED_UNIT = "Post fused display"` (the pass names of ticket 03a).

**`tools/f17_keys/50.py`** (`import f17_presets`, `import f17_chain_cost as cost`; ticket 09a puts `tools/` on the import
path before it loads the key modules). Three keys, `owner` `"50"`, gate `FUS-0`, outputs `["report"]`, evaluator
`cost.evaluate_baseline`, `timeout` 600:

| Key | `argv` | Control |
|---|---|---|
| `fused-baseline-native` | `f17_presets.preset("native") + cost.EFFECTS_ON + cost.MEASURE` | `bloom-off`: `["--bloom","off"]` |
| `fused-baseline-temporal` | `f17_presets.preset("temporal") + cost.EFFECTS_ON + cost.MEASURE` | `bloom-off` |
| `fused-baseline-denoised` | `f17_presets.preset("denoised") + cost.EFFECTS_ON + cost.MEASURE` | `bloom-off` |

The control replaces `--bloom on` by `--bloom off` (the rule `apply_control` of ticket 09a): the bloom units are missing and
the evaluator fails with `bloom absent`. A chain with a missing stage never reads as a cheaper chain.

Typed test values: units `Post grade` 0.5 ms, `Post vignette` 0.75 ms, `Display tone map` 0.5 ms; `dram_bytes` of
`Post grade` 66355200
(`python3 -I -c "print(3840*2160*8, (1.3-1.0)/1.0, (1.3-1.0)/((1.0+1.0+1.3)/3), 0.5+0.75, 0.5+0.75+0.5)"` →
`66355200 0.30000000000000004 0.2727272727272728 1.25 1.75`).

**Unverified until the first device run of ticket 50b** (open item B14; each is a stop there, none can be read in the
source): that `--offscreen --resolution 3840x2160 --render-scale 0.6666666` runs with the temporal scaler and with the lit
preset; that every `Post ` unit reports the same `frames` as the other units of the report; which reconstruction row (b)
really runs. What the source does state: `--render-scale` accepts 0.5 … 1 (`src/core/launch_options.cpp`, the message
`--render-scale: expected 0.5..1`), and the parser refuses the temporal scaler with physical lighting (anchors of
ticket 03c). `{ARGS}` in step 4 proves that the parser accepts every argv.

## Steps
### Step 1 — Stubs and the eight tests (red)
- **Do:** Write `tools/f17_chain_cost.py` with every function of Contracts as a stub: `post_units` returns `[]`,
  `unit_sum`, `frame_sum` and `spread` return 0.0, `measured_frames` returns 0, `evaluate_baseline` returns
  `{"pass": False}`, `table` and `cube_text` return `""`; the four module constants are written in full (they are data,
  not behaviour). Write `tools/f17_keys/50.py` with `KEYS = {}`. Write `tools/test_f17_chain_cost.py` with the eight tests of the JSON block (reports are dicts
  typed in the test; the key test loads `tools/f17_keys/50.py` by path and asserts first that the key name is in `KEYS`),
  in the format of ticket 02 (`FAIL <name>: <reason>` per `AssertionError`, last line `OK` or `FAILED <n>`). Every test
  asserts an exact number or reason string. Write `tests/f17/50.cmake` with
  `f17_add_python(50 stdlib tools/test_f17_chain_cost.py)`.
- **Red:** `{PY} tools/test_f17_chain_cost.py` prints eight `FAIL` lines and ends with `FAILED 8`.
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `tools/f17_presets.py` has no `preset` or no `render_size`, or `tools/f17_check.py` no `read_report`.

### Step 2 — Sums, table, look table
- **Do:** Replace `post_units`, `unit_sum`, `frame_sum`, `spread`, `measured_frames`, `table`, `cube_text`; add the command
  `write-lut`; run `{PY} tools/f17_chain_cost.py write-lut tools/testdata/f17_fused_square17.cube` and commit the file.
- **Green:** the run ends with `FAILED 4`: the sum, spread, table and square-table tests no longer fail (the last one also
  compares the committed file with `cube_text()`).
- **Stop if:** section "format" of ticket 41 orders the data lines otherwise than red fastest, or refuses a file without a
  `DOMAIN_MIN` line (the committed table must parse: report the rule, do not change the parser).

### Step 3 — The evaluator and the record command
- **Do:** Replace `evaluate_baseline` and add the command `record`.
- **Green:** the run ends with `FAILED 1` (only `test_50_keys_take_their_rows_from_the_presets` remains).
- **Stop if:** the report object of ticket 03b names the chain mode or a stage flag otherwise than `post.chain`,
  `post.<stage>.present`.

### Step 4 — The keys
- **Do:** Write `tools/f17_keys/50.py` as in Contracts; run
  `{PY} tools/f17_check.py plan --only fused-baseline-native --only fused-baseline-temporal --only fused-baseline-denoised
  --argv-json build/f17-args/50.json` and `{ARGS} build/f17-args/50.json`.
- **Green:** `{PY} tools/test_f17_chain_cost.py` prints `OK` (8 tests); `{ARGS}` prints `ACCEPT` for the three runs and
  their three controls and exits 0.
- **Stop if:** an entry is `REFUSED` (quote the message: a rule between a preset row and an effect option; the row belongs
  to ticket 03c and the option to ticket 03a, so report it and change neither); or an option occurs twice in an argv.

## Done when
ctest `f17_50_python` passes (`{PY} tools/test_f17_chain_cost.py` → `OK`, 8 tests); the plan lists the three keys; `{ARGS}`
accepts every argv (writer, L1). No key is run on the device in this ticket.

## Out of scope
Measuring (gate FUS-0, ticket 50b). The budget verdict of D16 (ticket 93). Any fused kernel (tickets 51, 52). The preset
rows (ticket 03c).

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: all eight at once in step 1; the first printed is `test_50_sum_counts_only_post_units`, which fails
  because the stub `unit_sum` returns 0.0 (not 1.25).
- Command that proves the ticket is written: `{PY} tools/test_f17_chain_cost.py` printing `OK`, then the plan and `{ARGS}`.
- Where the preset argv come from: `f17_presets.preset(name)` of ticket 03c; this ticket types none.
- Stops: a missing function of ticket 03c or 09a; a table layout ticket 41 refuses; a report field named otherwise; a
  refused or repeated option.
