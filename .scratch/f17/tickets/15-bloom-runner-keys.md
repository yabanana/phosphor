```json plan-ticket
{
 "id": "15",
 "title": "Bloom runner: f17_bloom_check.py (energy, border, flicker, peak, model, cost and dirt evaluators) and the keys of tools/f17_keys/15.py",
 "epic": "F17.1",
 "kind": "runner",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "09a",
   "why": "it defines the key format (needs, numpy, controls), the evaluator contract with context[\"thresholds\"], the reader read_report and the modes plan, run and control these keys are run with"
  },
  {
   "id": "10",
   "why": "the evaluators import its model (chain, impulse_windows, pixel_deviation, energy, peak, variation, level_count, load_capture) instead of restating it"
  },
  {
   "id": "03a",
   "why": "the options, the fixture impulse-sweep, the capture-signal words post-before-bloom and post-bloom and the three corruption names of every key argv exist in the parser only after it"
  },
  {
   "id": "03b",
   "why": "the report fields post.bloom.present and the per-pass units the evaluators read are written by it"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} that step 4 runs on every key argv"
  },
  {
   "id": "02",
   "why": "its registry loads tools/f17_keys/15.py and its helper f17_add_python registers the ctest f17_15_python"
  }
 ],
 "needs": [],
 "decisions": [
  "D04",
  "D05"
 ],
 "lane": "bloom",
 "owns": [
  "tools/f17_bloom_check.py",
  "tools/test_f17_bloom_check.py",
  "tools/f17_keys/15.py",
  "tools/testdata/f17_dirt128.png",
  "tests/f17/15.cmake"
 ],
 "anchors": [
  {
   "file": "src/diagnostics/bench_report.h",
   "find": "u64                      dramBytes = 0; // estimated DRAM bytes per frame",
   "why": "the per-unit record of the report (name, GPU time, bytes) that the cost evaluator reads"
  },
  {
   "file": "tools/f16_pyramid_check.py",
   "find": "CAPTURE_FRAME = \"3\"",
   "why": "the existing F16 fixture run captures frame 3 of a 4-frame run with --pipeline-sync: the bloom keys use the same frame"
  },
  {
   "file": "src/options/launch_options.cpp",
   "find": "--capture-linear-accumulate requires --capture-linear and N <= --capture-linear-frame + 1",
   "why": "the parser rules of the linear capture the key argv must satisfy (read them before writing the keys)"
  }
 ],
 "tests": [
  {
   "id": "test_15_energy_ratio_uses_the_sibling_input",
   "level": "L1",
   "mutant": "divide the input energy by the output energy: the ratio metric of the case scaled by 1.005 is 0.9950248756218907 instead of 1.005"
  },
  {
   "id": "test_15_border_check_is_two_sided",
   "level": "L1",
   "mutant": "check only ratio <= 1 + threshold: the capture scaled by 0.95 passes instead of failing"
  },
  {
   "id": "test_15_flicker_is_range_over_mean_of_64_windows",
   "level": "L1",
   "mutant": "divide the range by the maximum instead of the mean: the variation of the case is 0.18181818181818182 instead of 0.2"
  },
  {
   "id": "test_15_model_check_compares_with_the_model",
   "level": "L1",
   "mutant": "compare the capture with itself: the capture made with the phase mutant returns pass true instead of false"
  },
  {
   "id": "test_15_open_threshold_is_never_green",
   "level": "L1",
   "mutant": "treat a missing threshold as infinite: the evaluator returns pass true instead of pass false with the reason gate BLM-1: no threshold value"
  },
  {
   "id": "test_15_cost_needs_every_bloom_unit",
   "level": "L1",
   "mutant": "sum the units that exist and ignore the missing ones: a report without any Post bloom unit gives cost 0 and pass true instead of pass false"
  },
  {
   "id": "test_15_absent_bloom_is_never_green",
   "level": "L1",
   "mutant": "skip the check of post.bloom.present: the energy case whose report says present false passes instead of failing"
  },
  {
   "id": "test_15_dirt_png_is_a_valid_grey_image",
   "level": "L1",
   "mutant": "write four bytes per pixel under colour type 2: the decompressed data of the 4x4 image has 68 bytes instead of 52"
  },
  {
   "id": "test_15_keys_carry_signal_control_and_gate",
   "level": "L1",
   "mutant": "remove the controls entry of bloom-border: the test reports that key without a control"
  },
  {
   "id": "test_15_input_check_rejects_a_zero_capture",
   "level": "L1",
   "mutant": "accept an energy of 0 (>= in place of >): the CPU control zeroed is returned with fails_gate false instead of true"
  },
  {
   "id": "test_15_parameters_come_from_the_key_argv",
   "level": "L1",
   "mutant": "return the default whatever the argv holds: the levels of an argv with --bloom-levels 3 are 6 instead of 3"
  },
  {
   "id": "test_15_cost_key_runs_without_numpy",
   "level": "L1",
   "mutant": "take the level count from the numpy reference (import f17_reference_bloom inside expected_units): with numpy blocked in sys.modules the test fails with the reason evaluate_cost imported numpy instead of reading cost_ms 1.5"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The bloom gates become runner keys: each key is one application run, its evaluator computes the metric from the capture and
the report with the model of ticket 10, compares it with the threshold of its gate, and names the corruption that must make it
fail. The flicker gate gets its device key through the fixture `impulse-sweep`, and a new evaluator compares the device image
with the numpy model pixel by pixel.

## Contracts
- Key format, evaluator contract, readers, modes and exit codes: ticket 09a (`tools/f17_check.py`). A key has only the fields
  09a lists (`gate`, `owner`, `argv`, `outputs`, `controls`, `cpu_controls`, `needs`, `numpy`, `timeout`, `sequence_frames`,
  `evaluate`; `sequence_frames` is not used here: no key has the output `sequence`): any other field is refused, so an evaluator takes its parameters from the key itself: the levels and the strength from the
  key's `argv` (`argv_value`), the input capture from the first name of `needs`, the gate id from `gate`.
- Thresholds (conventions "Ticket ids, thresholds, device argv"; open item H7): an evaluator reads
  `context["thresholds"].get(spec["gate"])`. When that is not an `int` or `float` (missing, a string, a bool) it returns
  `{"pass": False, "reason": "gate <id>: no threshold value"}`: an open threshold is never green. Nothing in this ticket reads
  a rehearsal record or stores a number.
- Capture-signal words (ticket 03a): `post-bloom` (24) and `post-before-bloom`. "The image without bloom" is the signal
  before bloom by the rule of conventions R3 (23 with motion blur, else 22 with depth of field, else 21); the parser
  resolves the word `post-before-bloom` to that signal (`f17CaptureSignalBefore` of ticket 03a), so no key and no evaluator
  derives the rule (open item B11). No key of this module turns depth of field or motion blur on, so the captured image is
  the chain input `post-input`; the test `test_15_keys_carry_signal_control_and_gate` asserts that every `-input` key asks
  for `post-before-bloom`, every other linear key for `post-bloom`, and that no argv holds `--dof` or `--motion-blur`.
- Corruption names (ticket 11, closed list of ticket 03a): `bloom-weights`, `bloom-border-clamp`, `bloom-phase`. A device
  control named after a corruption is the capture control `["--debug-post-corrupt", "<name>"]`.
- numpy: `tools/f17_bloom_check.py` and `tools/f17_keys/15.py` import neither numpy nor `f17_reference_bloom` at module level
  (the registry loads the keys under `{PY}` for `plan`); every evaluator that reads a capture imports both inside the
  function, and its key states `"numpy": True`, so `run` and `evaluate` are started with `{NPY}`. `evaluate_cost` reads
  no capture and imports neither (it reads the report only, and the level count it needs is the integer function
  `bloom_level_count` of this module): its key `bloom-cost` does not state `numpy`, and gate BLM-4 (ticket 16b) is started
  with `{PY}`. The test `test_15_cost_key_runs_without_numpy` proves it (review 15-r1, M1).
- Decision D16 (owner): the bloom share of the budget is the threshold of BLM-4, frozen by ticket 16b, which carries
  `needs: owner`. This ticket implements no part of D16: the cost key carries no number.

**`tools/f17_bloom_check.py`** (imports `read_report` from `f17_check`):
- `argv_value(argv, option, default)`: the element after the first `option` in `argv`, converted to the type of `default`
  (`int` or `float`), or `default` when the option is absent. Defaults used: `--bloom-levels` 6, `--bloom-strength` 0.04
  (the defaults of ticket 04).
- `size_of(argv) -> (width, height)` from `--resolution WxH`.
- `footprint(levels)` = `6 * (2 ** levels - 1)` output pixels (closed form of ticket 10: 6, 18, 42, 90, 186, 378 for 1 … 6).
- `bloom_level_count(width, height, requested) -> int`: integer arithmetic only, an independent restatement of the size
  rule of ticket 10 (as the unit names restate ticket 12): `L = 0; w, h = width, height;` then `requested` times:
  `w, h = (w + 1) // 2, (h + 1) // 2`; stop when `min(w, h) < 2`, else `L += 1`. Literals:
  `python3 -I -c "f=lambda s,n: -(-s//2**(n+1)); c=lambda w,h,r: next((n for n in range(r) if min(f(w,n),f(h,n))<2), r); print(c(3840,2160,6), c(64,64,8), c(1280,720,3))"`
  → `6 5 3`.
- `expected_units(width, height, levels) -> list`: `Post bloom down 0 … L−1`, `Post bloom up L−2 … 0`, `Post bloom
  composite` (the rule of ticket 12, restated here as an independent list); `L` = `bloom_level_count(width, height,
  levels)`. Every evaluator calls it with `size_of(spec["argv"])` and the levels of the key argv. It imports nothing.
- `bloom_units(report) -> dict`: the entries of `report["passes"]` whose `name` starts with `Post bloom `, by name.
- `dirt_png_bytes() -> bytes`: a 4×4 8-bit RGB PNG whose 48 samples are 128 (`zlib` and `struct` only). Its decompressed
  data is 4 rows of 1 filter byte and 12 samples: `python3 -I -c "print(4*(1+4*3), 4*(1+4*4))"` → `52 68`.
- `SWEEP_IMPULSES = 64`.
- Evaluators, all with the signature `(context, name, spec, folder) -> dict` and all returning `metrics`. `L`, `s` = levels
  and strength of the key argv; `out` = `load_capture(folder / "engine.pfm")`; `inp` = the capture of the key
  `spec["needs"][0]` in `context["out"]`; `E(x)` = `energy(x)`; `T` = the threshold of the gate; `model` =
  `chain(inp, L, s, storage="half")`. Every evaluator except `evaluate_input` first requires, from `folder / "report.json"`:
  `report["post"]["bloom"]["present"]` true (else reason `bloom absent`) and every name of `expected_units` among the report
  units with `frames > 0` (else reason `missing unit <name>`).

| Evaluator | Gate | Metric | Passes when |
|---|---|---|---|
| `evaluate_input` | the key's | energy of its own capture | every value finite and ≥ 0 and the energy > 0. It returns the CPU control `zeroed` under `controls`: the same check on an all-zero array of the same shape must fail (`{"zeroed": {"fails_gate": True}}`) |
| `evaluate_energy` | BLM-1 | `ratio = E(out) / E(inp)`, `deviation = abs(ratio − 1)` | `impulse_windows(inp, footprint(L))` returns one window (the impulse is farther from the border than the footprint) and `deviation ≤ T` |
| `evaluate_border` | BLM-2 | `ratio`; `model_ratio = E(model["out"]) / E(inp)`; `deviation = abs(ratio − model_ratio)` | `ratio ≤ 1 + T` **and** `deviation ≤ T`. The second condition is the one a clamp-to-edge border violates on a flat fixture, where the first stays true |
| `evaluate_flicker` | BLM-3 | windows = `impulse_windows(inp, footprint(L))`; `e_i = E(out[window_i]) / E(inp[window_i])`; `v_total = variation(e)` | the window count is `SWEEP_IMPULSES` (else reason `sweep has <n> impulses, expected 64`) and `v_total ≤ T` |
| `evaluate_peak` | BLM-8 | the same windows; `p_i = peak(out[window_i]) / E(inp[window_i])`; `v_peak = variation(p)` | the count is 64 and `v_peak ≤ T` |
| `evaluate_model` | BLM-7, BLM-6 | `deviation = pixel_deviation(out, model["out"])` | `deviation ≤ T` |
| `evaluate_cost` | BLM-4 | `cost_ms` = the sum over `expected_units` of `gpu_ms.p50` | `cost_ms ≤ T` and `report["gpu_allocations"] == 0` |
| `evaluate_dirt` | BLM-5 | `deviation = abs(E(out) / E(inp) − (1 + g))` | `deviation ≤ T` |

  `g = ((128/255 + 0.055) / 1.055) ** 2.4` is the linear value of the sRGB byte 128, the uniform value of the dirt image,
  computed in the code from that formula: `python3 -I -c "c=128/255; print(((c+0.055)/1.055)**2.4, c)"` prints
  `0.21586050011389926 0.5019607843137255` (the second number is what a decode without the sRGB curve would give). With
  strength 1 and dirt intensity 1 the output is bloom + bloom·g, so the ratio is 1 + g for an interior impulse (ticket 14).
  The image is uniform, so the cover-fit mapping of the dirt (D04 as amended on 2026-12-17, ticket 14) does not change the
  value read: the metric checks the term and the sRGB decode, never the mapping, which cases 4 and 5 of ticket 14 prove on
  the CPU (review round 2, decision changes D04).
  A `ValueError` of `impulse_windows` is caught and returned as `{"pass": False, "reason": <its message>}`.
- Command line: `dirt-fixture OUT.png` writes `dirt_png_bytes()` to `OUT.png`. Showing that a control folder fails is the
  `control` mode of `tools/f17_check.py` (ticket 09a); this script has no `evaluate` command.

**`tools/f17_keys/15.py`**. `BASE` = `["--scene","procedural","--bench","2","--render-path","visibility","--geometry-path",
"mesh","--rt","off","--shadows","off","--lighting","legacy","--gi","off","--reflections","off","--ao","off",
"--lighting-denoise","off","--post","--fixed-timestep","--no-ui","--no-vsync","--offscreen","--pipeline-sync"]`
(the F16 fixture command line of `tools/f16_pyramid_check.py` without its scenario, size, warm-up and frame count).
`SHORT` = `["--warmup","0","--frames","4","--capture-linear-frame","3","--upscaler","native"]` (frame 3 of 4: the pipelines
are requested in the stage constructor and, with `--pipeline-sync`, final before the first graph; frame 3 is kept because
the F16 fixture run uses it, second anchor).
`owner` of every key is `"15"`; `outputs` as in the table (`linear` → the runner adds `--capture-linear`).

| Key | Gate | Arguments after `BASE` | Outputs | `needs` | Evaluator | Control |
|---|---|---|---|---|---|---|
| `bloom-impulse-input` | BLM-1 | `SHORT`, `--resolution 1920x1080 --post-fixture impulse --bloom on --bloom-strength 1 --capture-linear-signal post-before-bloom` | linear | — | `evaluate_input` | CPU `zeroed` |
| `bloom-impulse` | BLM-1 | the same with `--capture-linear-signal post-bloom` | linear, report | `bloom-impulse-input` | `evaluate_energy` | `bloom-weights` |
| `bloom-border-input` | BLM-2 | `SHORT`, `--resolution 1920x1080 --post-fixture edge --bloom on --bloom-strength 1 --capture-linear-signal post-before-bloom` | linear | — | `evaluate_input` | CPU `zeroed` |
| `bloom-border` | BLM-2 | the same with `post-bloom` | linear, report | `bloom-border-input` | `evaluate_border` | `bloom-border-clamp` |
| `bloom-flicker-input` | BLM-3 | `SHORT`, `--resolution 1280x720 --post-fixture impulse-sweep --bloom on --bloom-strength 1 --bloom-levels 3 --capture-linear-signal post-before-bloom` | linear | — | `evaluate_input` | CPU `zeroed` |
| `bloom-flicker` | BLM-3 | the same with `post-bloom` | linear, report | `bloom-flicker-input` | `evaluate_flicker` | `bloom-phase` |
| `bloom-peak` | BLM-8 | the arguments of `bloom-flicker` | linear, report | `bloom-flicker-input` | `evaluate_peak` | `bloom-phase` |
| `bloom-model-impulse` | BLM-7 | the arguments of `bloom-impulse` | linear, report | `bloom-impulse-input` | `evaluate_model` | `bloom-phase` |
| `bloom-model-edge` | BLM-7 | the arguments of `bloom-border` | linear, report | `bloom-border-input` | `evaluate_model` | `bloom-phase` |
| `bloom-model-mix-input` | BLM-7 | as `bloom-border-input` with `--bloom-strength 0.5` | linear | — | `evaluate_input` | CPU `zeroed` |
| `bloom-model-mix` | BLM-7 | the same with `post-bloom` | linear, report | `bloom-model-mix-input` | `evaluate_model` | `bloom-phase` |
| `bloom-cost` | BLM-4 | `--warmup 120 --frames 300 --upscaler native --resolution 3840x2160 --post-fixture impulse --bloom on --gpu-timing-serial` | report | — | `evaluate_cost` | `bloom-off`: `["--bloom","off"]` (no unit exists, so the evaluator fails with `bloom absent`) |
| `bloom-dirt-input` | BLM-5 | as `bloom-impulse-input` with `--bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1` | linear | — | `evaluate_input` | CPU `zeroed` |
| `bloom-dirt` | BLM-5 | the same with `post-bloom` | linear, report | `bloom-dirt-input` | `evaluate_dirt` | `dirt-off`: `["--bloom-dirt-intensity","0"]` |

Variants. For every key of the table except `bloom-cost` (thirteen keys: the first eleven and the two dirt keys) a key
`<name>@apple9` with `--force-family apple9` appended, the same gate and `needs` = the `@apple9` input key (run by ticket
91). `bloom-cost` has none: a time measured with forced Apple9 capabilities on this device is not an Apple9 measurement
(the rule tickets 27 and 37 state for their cost keys). The `@temporal` keys below have none either: they differ from the
native keys only in the reconstruction that runs before the chain, and the four bloom kernels have no family-dependent
path. For `bloom-model-impulse`, `bloom-model-edge` and their two input keys
a key `<name>@temporal` with gate BLM-6, in which `--upscaler native` is replaced by `--upscaler temporal --render-scale 0.5`
(the chain then runs at an output size that differs from the render size; the input keys keep their own gate id BLM-6 too).
Bytes written by one run of every non-variant key and its device controls (`plan --owner 15` of ticket 09a prints the
same sum): two 1920×1080 captures for each of the six two-run keys at that size, one for each of the four input keys at that
size, two 1280×720 captures for each of `bloom-flicker` and `bloom-peak`, one for `bloom-flicker-input`:
`python3 -I -c "a=1920*1080*12; b=1280*720*12; print(6*2*a + 4*a + 2*2*b + b)"` → `453427200`.

**What this ticket needs from the fixture `impulse-sweep` (tickets 08a, 08d; open item B1).** Only properties the evaluators
check on the capture, never a layout typed here: exactly 64 impulses at 1280×720; each a bilinear splat of the `impulse`
colour over at most 2×2 pixels; every lit pixel (x, y) with 42 ≤ x ≤ 1280 − 43 and 42 ≤ y ≤ 720 − 43, and the lit pixels
of two different impulses at least 85 apart in x or in y (so the windows of radius `footprint(3)` = 42 neither leave the
image nor overlap: `python3 -I -c "r=6*(2**3-1); print(r, 2*r+1)"` → `42 85`); the 64 sub-pixel offsets cover i/8 pixel for
i = 0 … 63 relative to positions that are equal modulo 8 pixels (the period of three levels), so that one frame holds the
whole sweep. A grid of 8×8 cells at a pitch of 88 pixels satisfies all of it at 1280×720
(`python3 -I -c "print(8*88, 720-8*88, 88-2)"` → `704 16 86`: 704 rows of cells in 720, and 86 pixels between the lit
pixels of neighbours).

## Steps
### Step 1 — Stubs and the twelve tests (red)
- **Do:** Write `tools/f17_bloom_check.py` with every name of Contracts as a stub: `argv_value` returns `default`,
  `size_of` returns `(0, 0)`, `footprint` and `bloom_level_count` return 0, `expected_units` returns `[]`, `bloom_units` returns `{}`,
  `dirt_png_bytes` returns `b""`, every evaluator returns `{"pass": False}`. Write `tools/f17_keys/15.py` with `KEYS = {}`.
  Write `tools/test_f17_bloom_check.py` with the twelve tests of the JSON block, in the format of ticket 02 (one line
  `FAIL <name>: <reason>` per `AssertionError`, a last line `OK` or `FAILED <n>`; other exceptions are not caught). Captures
  are PFM files the test writes with `write_pfm` of `tools/f12_reference.py` into a temporary folder; reports are dicts the
  test types and dumps as JSON; expected captures are made with `chain` of ticket 10 on small images (64×64 with two levels
  for the impulse and the edge, 128×128 with one level and an 8×8 grid of impulses at pitch 16 for the sweep). Every test
  asserts an exact metric or reason string, so no stub satisfies it. Literals: the 1.005 case and the two variations from
  `python3 -I -c "print(1/1.005, 0.2/1.1, (1.1+0.9+62)/64)"` → `0.9950248756218907 0.18181818181818182 1.0` (the sweep case
  scales the output inside window 0 by 1.1 and inside window 1 by 0.9: the mean of the 64 ratios stays 1 and the variation
  is 0.2, compared within 1e-3 because the expected capture has half storage). The test
  `test_15_cost_key_runs_without_numpy` first asserts `bloom_level_count(64, 64, 8) == 5`, then sets
  `sys.modules["numpy"] = None` and `sys.modules["f17_reference_bloom"] = None` (an `import` of either then raises
  `ImportError`; both entries are restored in a `finally`), writes a typed report for the argv of `bloom-cost` (the twelve
  units of six levels at 3840×2160, each with `frames` 300 and `gpu_ms.p50` 0.125, `post.bloom.present` true,
  `gpu_allocations` 0) and calls `evaluate_cost` with the threshold 2.0: the metric `cost_ms` is 1.5 and `pass` is true
  (`python3 -I -c "print(12*0.125)"` → `1.5`). An `ImportError` raised by the call is caught by the test and reported as
  the assertion `evaluate_cost imported numpy`, so the mutant fails with a `FAIL` line, never with a traceback. Write `tests/f17/15.cmake` with
  `f17_add_python(15 numpy tools/test_f17_bloom_check.py)`.
- **Red:** `{NPY} tools/test_f17_bloom_check.py` prints twelve `FAIL` lines and ends with `FAILED 12`.
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `tools/f17_check.py` does not export `read_report`, or `tools/f17_reference_bloom.py` lacks one of the eight
  functions named in the `blocked_by` reason of ticket 10.

### Step 2 — Helpers and the dirt image
- **Do:** Replace `argv_value`, `size_of`, `footprint`, `bloom_level_count`, `expected_units`, `bloom_units`, `dirt_png_bytes`, add the
  `dirt-fixture` command; run `{PY} tools/f17_bloom_check.py dirt-fixture tools/testdata/f17_dirt128.png` and commit the
  file.
- **Green:** the run ends with `FAILED 10`: `test_15_parameters_come_from_the_key_argv` and
  `test_15_dirt_png_is_a_valid_grey_image` no longer fail (the PNG test inflates the IDAT chunk with `zlib`, compares the
  bytes with the 52 expected ones, and compares the committed file with `dirt_png_bytes()`).
- **Stop if:** the committed file differs between two runs of the command (the writer is not deterministic: fix the zlib
  level and write no timestamp chunk).

### Step 3 — Evaluators
- **Do:** Replace the eight evaluator stubs as in the table.
- **Green:** the run ends with `FAILED 1` (only `test_15_keys_carry_signal_control_and_gate` remains).
- **Stop if:** the report object of ticket 03b has no `post.bloom.present`; or evaluating one 1920×1080 capture with the
  model takes more than 60 seconds (measure it once with `chain` on a random 1920×1080 array and report the time: the key
  `timeout` of 300 seconds must cover a run and its evaluation is outside it, but the battery budget of ticket 95 counts it).

### Step 4 — Keys
- **Do:** Write `tools/f17_keys/15.py` as in the key table, with the variants; then run
  `{PY} tools/f17_check.py plan --owner 15 --argv-json build/f17-args/15.json`, the same with `--variant temporal` into
  `build/f17-args/15-temporal.json` and with `--variant apple9` into `build/f17-args/15-apple9.json` (always with
  `--owner 15`: without it `plan` sums every registered key, ticket 09a), and `{ARGS}` on each file.
- **Green:** `{NPY} tools/test_f17_bloom_check.py` prints `OK` (12 tests); the plan prints every key of the table and
  `TOTAL BYTES 453427200` without a variant; `{ARGS}` prints `ACCEPT` for every entry and exits 0.
- **Stop if:** an entry is `REFUSED` (quote the message: `--post-fixture impulse-sweep`, a corruption name or a capture
  signal is not in the closed lists of ticket 03a, or the temporal scaler is refused with a fixture or at render scale 0.5);
  or the validator of ticket 09a refuses a field of a key.

## Done when
ctest `f17_15_python` passes (`{NPY} tools/test_f17_bloom_check.py` → `OK`, 12 tests); `{PY} tools/f17_check.py plan --owner 15` lists
the keys; `{ARGS}` accepts every argv (writer, L1). No key is run on the device in this ticket.

## Out of scope
Running the keys and freezing the thresholds (ticket 16; the cost key and BLM-4: ticket 16b). The reference and the records (ticket 10). The fixture images and
their generator (tickets 08a, 08b, 08d). The forced-Apple9 matrix as a whole (ticket 91).

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: all twelve at once in step 1; the first printed is `test_15_energy_ratio_uses_the_sibling_input`, which
  fails because the stub evaluator returns no `ratio` metric (the value is absent, not 1.005).
- Command that proves the ticket is written: `{NPY} tools/test_f17_bloom_check.py` printing `OK`, then the plan and `{ARGS}`.
- Which evaluator needs no numpy: `evaluate_cost` (report only, integer level count); gate BLM-4 starts with `{PY}`.
- Stops: `read_report` or a model function missing; a non-deterministic PNG; `post.bloom.present` missing or a slow model
  evaluation; a refused argv or key field.
