```json plan-ticket
{
 "id": "48",
 "title": "Grading runner: f17_grade_check.py (identity, look, range, SDR/EDR, chromatic aberration, vignette, grain, strength-zero and cost evaluators) and the keys of tools/f17_keys/48.py",
 "epic": "F17.4",
 "kind": "runner",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "09a",
   "why": "it defines the key format, the evaluator contract (thresholds in context), the control and replace rules and the readers read_pfm and read_report that these evaluators call"
  },
  {
   "id": "40",
   "why": "the evaluators predict the grade with its numpy model and measure with its functions rel, amp, codes and count"
  },
  {
   "id": "40b",
   "why": "the evaluators predict chromatic aberration, vignette and grain with its numpy model"
  },
  {
   "id": "47b",
   "why": "the evaluators call classes, chart_valid, outside, range_policy and coherence of its rig, and the keys pass its three committed tables to --grade-lut"
  },
  {
   "id": "08d",
   "why": "the unit tests build their captures from fixture(name, width, height) of tools/f17_fixtures.py"
  },
  {
   "id": "45",
   "why": "the key grade-identity-17 passes its committed table tests/f17/data/identity17.cube to --grade-lut"
  },
  {
   "id": "03a",
   "why": "the key argv hold its options (among them --fov-y and --debug-display-headroom, row 35), capture names, corruption names and the scene name grade-rig, which {ARGS} of step 4 parses"
  },
  {
   "id": "03b",
   "why": "the evaluators read post.display.present, ev_min, ev_max, grain, grade_lut (the path string; the report has no table size), post.passes and post.lens.fov_y_degrees of the report object it defines"
  },
  {
   "id": "09c",
   "why": "step 4 checks every key argv with the launch-argument checker {ARGS}"
  },
  {
   "id": "02",
   "why": "tests/f17/48.cmake calls the helper f17_add_python of ticket 02 and tools/f17_keys/48.py is loaded by its registry"
  }
 ],
 "needs": [],
 "decisions": [
  "D02",
  "D11",
  "D12",
  "D16",
  "D18"
 ],
 "lane": "grading",
 "owns": [
  "tools/f17_grade_check.py",
  "tools/test_f17_grade_check.py",
  "tools/f17_keys/48.py",
  "tests/f17/48.cmake"
 ],
 "anchors": [
  {
   "file": "tools/f16_corpus.py",
   "find": "def decode_png(path):",
   "why": "the existing standard-library PNG reader (8-bit RGB or RGBA) the evaluators import; none is written here"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "\", \\\"display_headroom_last\\\": \" + std::to_string(v.headroom) +",
   "why": "the rendering object of the report: the fields edr and display_headroom_last the EDR evaluators read"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "return \"    {\\\"name\\\": \\\"\" + jsonEscape(p.name) + \"\\\", \\\"queue\\\": \\\"\" + jsonEscape(p.queue) +",
   "why": "one entry of the passes array of the report (name, frames): where the evaluators find the three unit names"
  }
 ],
 "tests": [
  {
   "id": "test_48_missing_threshold_is_never_green",
   "level": "L1",
   "mutant": "treat a missing threshold as an infinite one: evaluate_identity returns pass true instead of pass false with the reason gate GRD-1: no threshold value"
  },
  {
   "id": "test_48_identity_passes_on_the_model_and_fails_on_the_shifted_table",
   "level": "L1",
   "mutant": "measure over every pixel in place of the inside class: the zero components, which the grade lifts to the floor, give 0.7197265625 through half storage (the negative components give more) and the model capture fails; the test asserts the verdict, not the number"
  },
  {
   "id": "test_48_look_uses_the_table_named_by_the_key",
   "level": "L1",
   "mutant": "predict with identity_lut(33) in place of load_cube of the path after --grade-lut: the model capture of the look table fails instead of passing"
  },
  {
   "id": "test_48_range_predicts_the_floor_for_negative_components",
   "level": "L1",
   "mutant": "predict with clip(S21, 0, hi) in place of range_policy: the negative components, which the model clamps to 0.01125, give 184.375 through half storage and the model capture fails; the test asserts the verdict, not the number"
  },
  {
   "id": "test_48_absent_stage_is_never_green",
   "level": "L1",
   "mutant": "skip the check of post.display.present: the model capture with a report that says present false passes instead of failing"
  },
  {
   "id": "test_48_units_are_exactly_the_requested_operators",
   "level": "L1",
   "mutant": "require only that Post grade is listed: a report that also lists Post vignette passes for grade-identity-33 instead of failing"
  },
  {
   "id": "test_48_edr_leg_without_edr_is_invalid",
   "level": "L1",
   "mutant": "ignore rendering.edr: an EDR leg whose report says edr false passes instead of failing with reason edr leg invalid"
  },
  {
   "id": "test_48_grain_model_finds_the_frame_and_fails_unseeded",
   "level": "L1",
   "mutant": "evaluate frame 0 only: the capture made with frame index 5 fails instead of passing with metric frame 5"
  },
  {
   "id": "test_48_same_png_counts_pixels_in_every_channel",
   "level": "L1",
   "mutant": "compare the red channel only: two captures that differ in one blue value count 0 pixels and pass instead of failing with count 1"
  },
  {
   "id": "test_48_coherence_bounds_both_measures_with_one_threshold",
   "level": "L1",
   "mutant": "judge c2_codes only: an EDR capture 3 codes darker on a component above 1 passes with threshold 1 instead of failing with codes 3"
  },
  {
   "id": "test_48_cost_needs_every_requested_unit",
   "level": "L1",
   "mutant": "sum the units that exist and ignore the missing ones: a report without the unit Post vignette passes instead of failing with the reason display operators absent"
  },
  {
   "id": "test_48_keys_carry_gate_control_signal_and_needs",
   "level": "L1",
   "mutant": "remove the controls entry of lens-vignette: the test reports that key without a control"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The grading and lens gates become runner keys: each key is one application run, its evaluator predicts the capture from the
captured chain input with the numpy references of tickets 40 and 40b, measures the distance with the metric that was
rehearsed, compares it with the threshold the runner hands it, and names the corruption that must make it fail.

## Contracts
- Key format, evaluator contract, control rules, readers and exit codes: ticket 09a (`tools/f17_check.py`) and conventions
  rule R7. A key has the fields `gate`, `owner`, `argv`, `outputs`, `controls`, `cpu_controls`, `needs`, `numpy`,
  `evaluate` and no other; it carries no threshold. An evaluator starts no process, takes no lock, writes nothing outside
  its folder, never raises for a missing file (it returns `{"pass": False, "reason": ...}`), and reads only its folder and
  the folders `context["out"] / <key>` of the keys its spec lists in `needs`. The runner captures every selected key
  (and the keys they need) before it evaluates.
- **Thresholds.** `T(gate) = context["thresholds"].get(gate)`: the machine value the runner read from
  `tools/f17_thresholds.json` (ticket 00b copies it from the rehearsal record of ticket 40 or 40b into the gate object of
  ticket 49, 49b or 49c when the ticket is frozen). When it is absent or not a number the evaluator returns
  `{"pass": False, "reason": "gate <id>: no threshold value"}`: an open threshold is never green. No evaluator reads a
  rehearsal record and no number of a gate is typed in this module.
- Module level of both Python files is standard library only (`plan` mode runs without numpy); numpy,
  `tools/f17_reference_grade.py`, `tools/f17_reference_lens.py`, `tools/f17_grade_rig.py` and `tools/f17_fixtures.py` are
  imported inside the evaluators. Every key that reads an image sets `"numpy": True`, and the gate commands of tickets 49
  and 49b therefore start with `{NPY}`.
- Capture-signal names (ticket 03a): `post-input` (21, the chain input) and `post-display` (28, after the display
  operators, before the tone curve). Ticket 03a refuses signal 28 unless the table, the chromatic aberration or the
  vignette is on, and signal 21 unless the chain is requested (a fixture requests it): every key below respects both.
- Corruption names (members of the closed list of ticket 03a): `lut-shift`, `grade-abs` (ticket 42), `ca-swap`,
  `vignette-cos2`, `grain-unseeded` (ticket 43). A device control named after one of them is the token list
  `["--debug-post-corrupt", "<name>"]`. A control that changes an option of the key (`seed-2`, `grain-on`, `vignette-on`,
  `chromatic-on`, `ops-off`) is a token list too: the runner REPLACES the value of an option the argv already holds
  (`apply_control` of ticket 09a), so no command holds an option twice.
- Units: `S21`, `S28` are linear captures (pre-exposed radiance, no unit, float32 read from RGBA16Float); `P` is a PNG
  (8-bit sRGB codes); `E0 = 2^-14` is the distance of ticket 40
  (`python3 -c "print(2.0**-14)"` → `6.103515625e-05`); GPU times are milliseconds.
- **Which frame a capture holds** (ticket 09a): a `linear` output is the frame of `--capture-linear-frame`, here the last
  one (3 of 4); a `png` output is the last frame of the run, index `warmup + frames − 1` with `--warmup 0`.

**`tools/f17_grade_check.py`**. Helpers: `threshold(context, gate)` → the number or `None`; `linear(folder)` = the capture
`engine.pfm` as a float64 array (H, W, 3) through `f17_check.read_pfm` (which returns `(width, height, array('f'))`, top
row first); `png(folder)` = `engine.png` as an integer array (H, W, 3) through `f16_corpus.decode_png` (first anchor; alpha
dropped); `report(folder)` = `f17_check.read_report(folder / "report.json")`; `option(spec, name)` = the element after
`name` in `spec["argv"]` (or `None`); `display_units(report)` = the names, in the order chromatic aberration, vignette,
grade, of the operators for which a timed unit of `report["passes"]` with `frames > 0` exists whose `name` is
`Post chromatic aberration`, `Post vignette` or `Post grade` or whose own `passes` list holds that name (third anchor);
`sibling(context, key, name)` = `context["out"] / <key>` where `<key>` is `key` with the variant suffix of `name` (the text
from `@` on) appended, so the variant `@apple9` of a key reads the `@apple9` folder of its sibling.
Every evaluator has the signature `(context, name, spec, folder) -> dict` and returns `metrics`. "present" below means
`post.display.present` is true in the report, otherwise the reason is `display operators absent`.

| Evaluator | Gate | Reads | Passes when |
|---|---|---|---|
| `evaluate_input` | the key's | own linear | for `--post-fixture gamut-chart`: `chart_valid(S21, −4, 4)`; for `edge`: `max(S21) − min(S21) ≥ 1` (the two greys 0.25 and 4 are present). Metric `differing` = `count(S21, half(fixture(<name>, W, H)["color"]))` (recorded, not judged: the exactness of a fixture is gate CHN-10 of ticket 08b). Evaluator control `zeroed`: the same check on an all-zero array must fail |
| `evaluate_identity` | GRD-1 | own linear and report, linear of the input key | present; `display_units == ["grade"]`; `rel(S28, S21, classes(S21, ev_min, ev_max)["inside"]) ≤ T` with `(ev_min, ev_max)` = `post.display.ev_min`, `ev_max` of the report |
| `evaluate_look` | GRD-2 | the same | present; units `["grade"]`; `rel(S28, grade(S21, load_cube(option(spec, "--grade-lut")), ev_min, ev_max, storage='half')) ≤ T` over every component |
| `evaluate_range` | GRD-3 | the same | present; units `["grade"]`; the report's `(ev_min, ev_max)` equal the values after `--grade-ev-min`, `--grade-ev-max` of the argv; `rel(S28, range_policy(S21, ev_min, ev_max), outside(S21, ev_min, ev_max)) ≤ T` |
| `evaluate_sdr_leg` | the key's | own linear or PNG, own report | the capture is 1280 × 720; `rendering.edr` is false; when the argv holds a display operator, present. Evaluator control `edr-flag`: the same check with `rendering.edr` forced to true must fail |
| `evaluate_edr_linear` | GRD-4 | own linear and report, linear of the SDR key | `rendering.edr` is true (otherwise reason `edr leg invalid`); `count(S28, S28 of the SDR key) ≤ T` (measure C1 of ticket 47b; T is 0 pixels) |
| `evaluate_coherence` | GRD-5 | own PNG and report (the EDR leg), PNG and linear of the two SDR keys | `rendering.edr` is true (otherwise `edr leg invalid`); with `c = coherence(S28_sdr, S28_sdr, P_sdr, P_edr)`: `c["valid"]` (otherwise reason `no components on both sides of 1`) and `c["codes"] ≤ T`. Metrics: the dict `c`, `headroom` = `rendering.display_headroom_last`, `extended_range` = `headroom > 1` |
| `evaluate_chromatic` | LNS-1 | own linear and report, linear of the input key | present; units `["chromatic aberration"]`; `amp(S28, half(chromatic_aberration(S21, <value after --chromatic-aberration>))) ≤ T` (the prediction goes through `half`, as the reference leg of the rehearsal of ticket 40b does) |
| `evaluate_vignette` | LNS-2 | own linear and report, linear of the input key | present; units `["vignette"]`; with `t = tan(radians(post.lens.fov_y_degrees) / 2)` and `R = half(vignette(S21, <value after --vignette>, t))` (through `half`, as in the rehearsal of ticket 40b): `rel(S28, R, abs(R) ≥ E0) ≤ T` |
| `evaluate_grain_model` | LNS-3 | own PNG and report, PNG of the grain-free key | `post.display.grain` equals the value after `--grain`; with `D = srgb_decode(P_off)`, `s` = the value after `--grain-seed`, `n` = the value after `--frames`: `m = min over f in 0 … n − 1 of codes(P, srgb8(grain(D, <grain>, s, f)))`; `m ≤ T`. Metrics `m` and the `frame` that gave it |
| `evaluate_same_png` | LNS-4 or LNS-5 | own PNG (and report), PNG of the sibling | `count(P, P of the sibling) ≤ T` (T is 0 pixels); when `spec["argv"]` holds no display operator above 0 and no fixture, also `post.passes == 0` and `post.display.present` false in the report |
| `evaluate_same_linear` | LNS-4 | own linear and report, linear of the sibling | `count(S28, S28 of the sibling) ≤ T` and `display_units == ["vignette"]` |
| `evaluate_cost` | GRD-6 | own report | every operator the argv requests has its unit (otherwise reason `display operators absent`); `gpu_allocations == 0`; `cost_ms` = the sum of `gpu_ms.p50` of those units (a unit that holds two operators counts once); `cost_ms ≤ T`. Metrics `cost_ms` and the per-unit values |

Which sibling a key reads is decided by its `needs` list, in the order stated in the key table (the first entry is the
input or SDR key). Why the grain model searches the frame: the PNG is the last frame of the run, but which index `post_fs`
hashed for it (`GPUPostParams::grainFrame` of ticket 46) is not stated by any report field; the search is over the frames
of the run, the frame found is recorded, and the rehearsal of ticket 40b computes value and control with the same search.
Why `evaluate_coherence` passes the SDR capture twice to `coherence`: the equality of the two linear captures (C1) is
gate GRD-4, judged by `evaluate_edr_linear`; GRD-5 only needs the masks, which come from the SDR leg as in the rehearsal.

**`tools/f17_keys/48.py`**. `BASE` = `["--scene","procedural","--bench","2","--render-path","visibility","--geometry-path",
"mesh","--rt","off","--shadows","off","--lighting","legacy","--gi","off","--reflections","off","--ao","off",
"--lighting-denoise","off","--post","--fixed-timestep","--no-ui","--no-vsync","--offscreen","--pipeline-sync","--warmup","0"]`.
`SHORT` = `["--frames","4","--upscaler","native","--resolution","1280x720"]`; `LONG` = the same with `"8"` frames. `CHART`
= `["--post-fixture","gamut-chart"]`; `EDGE` = `["--post-fixture","edge"]`; `RIG` = `["--post-scene","grade-rig","--fov-y","60"]` (ticket
47: rule R8, a scene does not fix the field of view, so every key that runs it states the 60° its layout assumes,
`GradeRigFovYDegrees`; no key of this ticket enables depth of field, so no `--lens-*` option is stated);
`EDR` = `["--output","edr","--debug-display-headroom","2"]` (below); `I33` = `["--grade-lut","tools/testdata/f17_identity33.cube"]`; `I17` =
`["--grade-lut","tests/f17/data/identity17.cube"]` (ticket 45); `L33` = `["--grade-lut","tools/testdata/f17_look33.cube"]`;
`L17` = `["--grade-lut","tools/testdata/f17_look17.cube"]`; `IN` =
`["--capture-linear-signal","post-input","--capture-linear-frame","3"]`; `OUT28` =
`["--capture-linear-signal","post-display","--capture-linear-frame","3"]`. Every key has `"owner": "48"`,
`"numpy": True` except `display-cost`, and is 1280×720, the size of the rehearsal, except `display-cost`.

| Key | Gate | Arguments after `BASE` | Outputs | `needs` | Evaluator | Control |
|---|---|---|---|---|---|---|
| `display-chart-input` | GRD-1 | `SHORT`, `CHART`, `IN` | linear | — | `evaluate_input` | evaluator `zeroed` |
| `grade-identity-33` | GRD-1 | `SHORT`, `CHART`, `I33`, `OUT28` | linear, report | `display-chart-input` | `evaluate_identity` | `lut-shift` |
| `grade-identity-17` | GRD-1 | `SHORT`, `CHART`, `I17`, `OUT28` | linear, report | `display-chart-input` | `evaluate_identity` | `lut-shift` |
| `grade-look` | GRD-2 | `SHORT`, `CHART`, `L33`, `OUT28` | linear, report | `display-chart-input` | `evaluate_look` | `lut-shift` |
| `grade-range` | GRD-3 | `SHORT`, `CHART`, `I33`, `--grade-ev-min -4 --grade-ev-max 4`, `OUT28` | linear, report | `display-chart-input` | `evaluate_range` | `grade-abs` |
| `grade-look17` | GRD-4 | `SHORT`, `CHART`, `L17`, `--output sdr`, `OUT28` | linear, report | — | `evaluate_sdr_leg` | evaluator `edr-flag` |
| `grade-look17-edr` | GRD-4 | `SHORT`, `CHART`, `L17`, `EDR`, `OUT28` | linear, report | `grade-look17` | `evaluate_edr_linear` | `lut-shift` |
| `grade-look17-png` | GRD-5 | `SHORT`, `CHART`, `L17`, `--output sdr` | png, report | — | `evaluate_sdr_leg` | evaluator `edr-flag` |
| `grade-look17-png-edr` | GRD-5 | `SHORT`, `CHART`, `L17`, `EDR` | png, report | `grade-look17-png`, `grade-look17` | `evaluate_coherence` | `lut-shift` |
| `grade-rig` | GRD-5 | `SHORT`, `RIG`, `L17`, `--output sdr`, `OUT28` | linear, report | — | `evaluate_sdr_leg` | evaluator `edr-flag` |
| `grade-rig-png` | GRD-5 | `SHORT`, `RIG`, `L17`, `--output sdr` | png, report | — | `evaluate_sdr_leg` | evaluator `edr-flag` |
| `grade-rig-png-edr` | GRD-5 | `SHORT`, `RIG`, `L17`, `EDR` | png, report | `grade-rig-png`, `grade-rig` | `evaluate_coherence` | `lut-shift` |
| `display-cost` | GRD-6 | `--warmup 120` in place of `--warmup 0`, `--frames 300 --upscaler native --resolution 3840x2160`, `RIG`, `L33`, `--chromatic-aberration 0.5 --vignette 0.5 --gpu-timing-serial` | report | — | `evaluate_cost` | `ops-off`: `["--chromatic-aberration","0","--vignette","0"]` (two units are missing, so the evaluator fails with `display operators absent`, never a smaller cost that passes) |
| `display-edge-input` | LNS-1 | `SHORT`, `EDGE`, `IN` | linear | — | `evaluate_input` | evaluator `zeroed` |
| `lens-chromatic` | LNS-1 | `SHORT`, `EDGE`, `--chromatic-aberration 0.5`, `OUT28` | linear, report | `display-edge-input` | `evaluate_chromatic` | `ca-swap` |
| `lens-vignette` | LNS-2 | `SHORT`, `CHART`, `--vignette 0.5`, `OUT28` | linear, report | `display-chart-input` | `evaluate_vignette` | `vignette-cos2` |
| `lens-grain-off` | LNS-3 | `LONG`, `CHART` | png, report | — | `evaluate_sdr_leg` | evaluator `edr-flag` |
| `lens-grain-seed1` | LNS-3 | `LONG`, `CHART`, `--grain 0.5 --grain-seed 1` | png, report | `lens-grain-off` | `evaluate_grain_model` | `grain-unseeded` |
| `lens-grain-seed2` | LNS-3 | `LONG`, `CHART`, `--grain 0.5 --grain-seed 2` | png, report | `lens-grain-off` | `evaluate_grain_model` | `grain-unseeded` |
| `lens-rig-grain-off` | LNS-3 | `LONG`, `RIG` | png, report | — | `evaluate_sdr_leg` | evaluator `edr-flag` |
| `lens-rig-grain` | LNS-3 | `LONG`, `RIG`, `--grain 0.5 --grain-seed 1` | png, report | `lens-rig-grain-off` | `evaluate_grain_model` | `grain-unseeded` |
| `lens-zero-base` | LNS-4 | `SHORT`, `RIG` (no F17 effect option) | png, report | — | `evaluate_sdr_leg` | evaluator `edr-flag` |
| `lens-zero` | LNS-4 | `SHORT`, `RIG`, `--chromatic-aberration 0 --vignette 0 --grain 0` | png, report | `lens-zero-base` | `evaluate_same_png` | `vignette-on`: `["--vignette","0.5"]` |
| `lens-zero-mixed` | LNS-4 | `SHORT`, `CHART`, `--vignette 0.5 --chromatic-aberration 0 --grain 0`, `OUT28` | linear, report | `lens-vignette` | `evaluate_same_linear` | `chromatic-on`: `["--chromatic-aberration","0.5"]` |
| `lens-grain-repeat` | LNS-5 | the arguments of `lens-grain-seed1` | png | `lens-grain-seed1` | `evaluate_same_png` | `seed-2`: `["--grain-seed","2"]` |
| `lens-grain-zero` | LNS-5 | `LONG`, `CHART`, `--grain 0 --grain-seed 1` | png, report | `lens-grain-off` | `evaluate_same_png` | `grain-on`: `["--grain","0.5"]` |

The EDR legs and the forced headroom (rule R8, ticket 03a row 35, applied by ticket 07b). `--debug-display-headroom 2`
replaces the headroom NUMBER the tone map receives, and only when the layer is really EDR; it never makes
`rendering.edr` true. 2 is one of the two headrooms the GRD-5 rehearsal of ticket 40 covers (2 and 8). So the three EDR
keys no longer depend on what the screen shows when the layer is EDR; when the layer is not EDR the option does nothing,
`evaluate_edr_linear` and `evaluate_coherence` fail with `edr leg invalid` as before, and open item G13 stays open (ticket
49 step 4 reports it). `evaluate_coherence` records two more metrics, never judged: `forced_headroom` = the value after
`--debug-display-headroom` in `spec["argv"]` (or `None`) and `headroom_applied` = (`headroom == forced_headroom`).
`open:the first run of grade-look17-png-edr shows whether rendering.display_headroom_last reports the forced number
(ticket 07b assigns displayHeadroom_; which field the report prints is read then)`. The option is accepted only with
`--output edr` and `--post` (row 35), which every `EDR` key has.

The look table in the report (rule R8, ticket 03b). The report has no table size: `post.display.grade_lut` is the PATH
given to `--grade-lut` (an empty string without a table). No evaluator reads a size from the report: `evaluate_look`
loads the table from the path in the key's own argv (`option(spec, "--grade-lut")`), and the size is what `load_cube`
finds in that file. The three grade evaluators record the report's `post.display.grade_lut` as the metric `grade_lut`
(recorded, not judged).

`lens-grain-repeat` has the argv of `lens-grain-seed1` on purpose: it is its own key with its own folder and its own
process (the `run` mode of ticket 09a starts one process per selected key and has no rule that merges keys with equal
argv), so LNS-5 compares two executions. `open:if the capture loop of ticket 09a ever reuses a folder for equal argv, this
key needs a distinguishing no-op argument; ticket 49b step 4 checks that the two logs differ byte for byte, each holds its
own EXIT 0 line, and the two runs did not overlap in time`.

Keys with an evaluator control set `"cpu_controls": True` and an empty `controls` dict. `display-cost` replaces the
`--warmup 0` of `BASE` (the list is built without it, the key states `--warmup 120`), so its argv holds each option once.
Its `--pipeline-sync` stays: the three pipelines are final before the first measured frame.

What is rehearsed and what is not. The thresholds of GRD-1 … GRD-5 and LNS-1 … LNS-5 are rehearsed by tickets 40 and 40b on
the synthetic fixtures. The three keys of the rendered scene that share a rehearsed threshold (`grade-rig-png-edr` under
GRD-5, `lens-rig-grain` under LNS-3) run a metric that was rehearsed on the chart: whether their control clears the
threshold on the scene is **not rehearsed** (`open:ticket 49 step 4 and ticket 49b step 4 report the control metric of
these keys; a key whose control does not fail is non-discriminating, exit 3, never green`). `display-cost` has no
rehearsal: its threshold is an owner budget (ticket 49c).

Variants: for each of `display-chart-input`, `grade-identity-33`, `grade-look`, `grade-range`, `display-edge-input`,
`lens-chromatic`, `lens-vignette`, `lens-grain-off`, `lens-grain-seed1` a key `<name>@apple9` with
`"--force-family","apple9"` appended and its `needs` entries given the same suffix (ticket 91 runs them).

**Fixtures of the unit tests** (no device). Captures are PFM files the test writes in the format `read_pfm` of ticket 09a
reads, PNG files it writes with `zlib` and `struct`, reports are dicts it types and writes as `report.json`; the context is
`{"out": <temporary folder>, "binary": None, "repo": <repository root>, "variant": None, "thresholds": {...}}` with the
typed threshold 0.01 for the `rel` and `amp` gates, 1 for the code gates and 0 for the count gates (inputs of the tests,
not expectations of a gate). The chain input is `half(fixture('gamut-chart', 160, 72)["color"])` — patches of 10 × 9 = 90
pixels, so every class keeps at least 64 members (`python3 -c "print(160//16, 72//8, (160//16)*(72//8), 160*72)"` →
`10 9 90 11520`); the "device" capture is the device model of ticket 40 (`precision='single'`, half output), the control
capture the same with the named mutant. The two numbers in the mutants of the JSON block are those of the model the tests run (half output), computed by
`python3 -I -c "import struct; f=lambda v: struct.unpack('<e',struct.pack('<e',v))[0]; print(f(0.18*2**-12)/2**-14, f(0.01125)/2**-14)"`
→ `0.7197265625 184.375` (the floor of the default range and the floor of the −4 … 4 range, each rounded to a half float
and divided by `E0`: what `rel` gives where the prediction is 0; in exact arithmetic they would be 0.72 and 184.32). In
the identity mutant the negative components of the chart are in the measure too and give more than the zero components
(a prediction of −x against the floor is a relative distance above 1), so `0.7197265625` is a lower bound of that metric:
both tests assert only the verdict (`pass` false for the mutant, both numbers being far above the typed threshold 0.01)
and never compare a metric with one of these two numbers. The cost test types a report whose
three units have `gpu_ms.p50` 0.25, 0.125 and 0.5 (sum 0.875, exact in binary) with the threshold 1.0, then removes the
unit `Post vignette`.

**Test script.** `tools/test_f17_grade_check.py` runs every function named `test_48_*`, prints `FAIL <name>: <reason>` for
each `AssertionError`, and ends with `OK` (exit 0) or `FAILED <n>` (exit 1), the convention of ticket 02. Any other
exception is not caught. Every test asserts first that the evaluator returned a dict with the key `pass`, then on the
expected verdict of the model capture or on the exact `reason`.

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `tools/f17_grade_check.py` with the helpers and the thirteen evaluators of Contracts as stubs that return
  `{"pass": False, "reason": "stub", "metrics": {}}`, and `tools/f17_keys/48.py` with `KEYS = {}`. Write
  `tools/test_f17_grade_check.py` with the twelve tests of the JSON block, as described under "Fixtures of the unit
  tests", and `tests/f17/48.cmake` with the one line `f17_add_python(48 numpy tools/test_f17_grade_check.py)`.
- **Red:** `{NPY} tools/test_f17_grade_check.py` prints twelve `FAIL` lines and ends with `FAILED 12` (the first:
  `FAIL test_48_missing_threshold_is_never_green:` with the reason `stub` where `gate GRD-1: no threshold value` is
  expected; the last: the key `display-chart-input` is not in `KEYS`).
- **Green:** after step 4.
- **Stop if:** the run ends with a traceback instead of `FAILED 12`; `tools/f17_check.py` does not export `read_pfm` and
  `read_report` with the signatures of ticket 09a; `tools/f17_reference_grade.py` does not export `rel`, `amp`, `codes`,
  `count`, `grade`, `load_cube`, `srgb8`, `srgb_decode`, `half`, or `tools/f17_reference_lens.py` does not export
  `chromatic_aberration`, `vignette`, `grain`.

### Step 2 — Helpers and the evaluators of linear captures
- **Do:** Write `threshold`, `linear`, `png`, `report`, `option`, `display_units`, `sibling`, and `evaluate_input`,
  `evaluate_identity`, `evaluate_look`, `evaluate_range`, `evaluate_sdr_leg`, `evaluate_edr_linear`, `evaluate_chromatic`,
  `evaluate_vignette`, `evaluate_same_linear`.
- **Green:** the run ends with `FAILED 5` (the first seven tests of the JSON block pass).
- **Stop if:** the report object of ticket 03b has no `post.display.present`, `post.display.ev_min`,
  `post.display.ev_max` or `post.lens.fov_y_degrees`, or the report has no `passes` array for a run without
  `--no-gpu-timing` (name the missing field; the unit check then has no source).

### Step 3 — The evaluators of PNG captures and of the cost
- **Do:** Write `evaluate_coherence`, `evaluate_grain_model`, `evaluate_same_png`, `evaluate_cost`.
- **Green:** the run ends with `FAILED 1` (only `test_48_keys_carry_gate_control_signal_and_needs` remains).
- **Stop if:** `f16_corpus.decode_png` refuses the PNG the test writes (8-bit RGB, no interlace: quote its message); or
  importing `f17_grade_check` at module level pulls numpy in (`{PY} tools/f17_check.py plan` then fails without numpy:
  move the import into the function).

### Step 4 — Keys
- **Do:** Write `tools/f17_keys/48.py` as in the key table, with the variants; then run
  `{PY} tools/f17_check.py plan --owner 48 --argv-json {OUT}/48.json`, the same with `--variant apple9` into
  `{OUT}/48-apple9.json`, and `{ARGS}` on both files.
- **Green:** `test_48_keys_carry_gate_control_signal_and_needs` passes (every key of the table exists with the gate id of
  its row; has a control or `cpu_controls`; holds `--capture-linear-signal` and `--capture-linear-frame` exactly once when
  it outputs `linear` and neither otherwise; holds `--warmup` once; holds `--force-family apple9` when its name ends in
  `@apple9`; every entry of `needs` exists in the module with the same variant suffix); `{NPY}
  tools/test_f17_grade_check.py` prints `OK` (12 tests); ctest `f17_48_python` passes; the plan prints every key of the
  table; `{ARGS}` prints `ACCEPT` for every entry, the control entries included, and exits 0.
- **Stop if:** `{ARGS}` refuses an entry — in particular `--grade-ev-min -4` (a value that starts with `-`), `--capture`
  together with a fixture, `--post-scene grade-rig` with `--grade-lut`, or `--output edr` with `--offscreen`: quote the
  message, register the other keys and report; or `f17_check.py plan` refuses a key (`RegistryError`: quote the line).

## Done when
1. `{NPY} tools/test_f17_grade_check.py` → `OK`, 12 tests; ctest `f17_48_python` passes (writer, L1).
2. `{PY} tools/f17_check.py plan --owner 48` lists the keys of this module; `{ARGS}` accepts every argv of both files (writer, L0).

No key is run on the device in this ticket.

## Out of scope
Running the keys and freezing the thresholds (tickets 49, 49b, 49c). The models, the metrics and the records (tickets 40,
40b). The rig formulas and the three tables (ticket 47b), the scene (ticket 47). The fixture images on the device
(tickets 08a, 08b). The forced-Apple9 matrix as a whole (ticket 91). The fused chain (tickets 53, 54). A 65-per-axis table
on the device (rehearsed on the CPU only by ticket 40: reported in the resolution note as not measured).

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `test_48_missing_threshold_is_never_green`; it runs and fails by value because the stub returns the
  reason `stub` (the red run ends with `FAILED 12`).
- Command that proves the ticket is written: `{NPY} tools/test_f17_grade_check.py` printing `OK`, then the plan and
  `{ARGS}`; the ctest is `f17_48_python`.
- Where does an expectation come from: the captured chain input of the same fixture, pushed through the numpy model of
  ticket 40 or 40b; never from the engine code.
- Where does a threshold come from: `context["thresholds"][<gate id>]`, filled by the runner from the file ticket 00b
  generates; never from this module.
- Stops: a traceback in the red run; readers or model functions missing; a report field missing; the PNG reader refuses
  the test file; numpy imported at module level; an argv or a key refused.
