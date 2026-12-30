```json plan-ticket
{
 "id": "27",
 "title": "Depth-of-field runner: the keys and evaluators of f17_dof_check.py, the layered mirrors of the two scenes and the rehearsal of DOF-2, DOF-3, DOF-6 and DOF-9",
 "epic": "F17.2",
 "kind": "runner",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "the key registry loads tools/f17_keys/27.py, and the helper f17_add_python registers the ctest f17_27_python with the interpreter {NPY} resolves to"
  },
  {
   "id": "09a",
   "why": "the key format (validate_spec, needs, numpy, sequence_frames, the output kind sequence), planned_bytes, sequence_files, read_report and the evaluator contract with context[\"thresholds\"] are defined there"
  },
  {
   "id": "20",
   "why": "every metric, the two models, the lens constants, record and margin_ok are imported from tools/f17_reference_dof.py"
  },
  {
   "id": "09d",
   "why": "read_pfm, write_pfm, predicted_coc_px and validate_disc of tools/f17_accumulate.py: the analytic check of every accumulated reference (decision D15)"
  },
  {
   "id": "08d",
   "why": "the chart evaluators build the focus chart with fixture('focus-chart', 1920, 1080) of tools/f17_fixtures.py (rule R4)"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D08",
  "D15",
  "D16",
  "D20"
 ],
 "lane": "dof",
 "owns": [
  "tools/f17_dof_check.py",
  "tools/test_f17_dof_check.py",
  "tools/f17_keys/27.py",
  "tests/f17/27.cmake",
  ".scratch/f17/rehearsal/DOF-2.json",
  ".scratch/f17/rehearsal/DOF-3.json",
  ".scratch/f17/rehearsal/DOF-6.json",
  ".scratch/f17/rehearsal/DOF-9.json"
 ],
 "tests": [
  {
   "id": "test_27_every_key_is_accepted_by_validate_spec",
   "level": "L1",
   "mutant": "empty the controls of dof-chart-energy: validate_spec refuses the key with the reason no negative control"
  },
  {
   "id": "test_27_controls_are_the_corruptions_of_the_table",
   "level": "L1",
   "mutant": "give dof-chart-energy the corruption coc-sign: its controls name coc-sign instead of dof-unnormalised"
  },
  {
   "id": "test_27_apple9_variant_adds_only_force_family",
   "level": "L1",
   "mutant": "omit --force-family apple9 from the variant: its argv equals the native argv"
  },
  {
   "id": "test_27_reference_keys_are_one_accumulated_capture",
   "level": "L1",
   "mutant": "give dof-pull-ref-3 the frame count of step 2: with 256 samples its --frames is 768 instead of 1024"
  },
  {
   "id": "test_27_sequence_keys_declare_their_frames",
   "level": "L1",
   "mutant": "declare sequence_frames 8 for dof-pull: its planned bytes are 398131200 instead of 447897600"
  },
  {
   "id": "test_27_evaluators_pass_on_the_model_and_fail_on_the_mutant",
   "level": "L1",
   "mutant": "judge with value >= threshold: evaluate_chart_energy on the model capture returns pass false instead of true"
  },
  {
   "id": "test_27_missing_threshold_is_red_and_missing_capture_raises",
   "level": "L1",
   "mutant": "return pass false for a missing capture: the key state would be red instead of error"
  },
  {
   "id": "test_27_cost_evaluator_fails_without_the_units",
   "level": "L1",
   "mutant": "count a missing unit as 0 ms: a report without any Post DoF unit passes instead of failing with dof absent"
  },
  {
   "id": "test_27_polygon_harmonic_literals",
   "level": "L1",
   "mutant": "use the fourth harmonic (exp(-4i theta)) for five blades: the amplitude of the pentagon image is 0.0026 instead of 0.0876"
  },
  {
   "id": "test_27_scene_mirror_radii",
   "level": "L1",
   "mutant": "type StripZ as -2.5 in SCENES: the radius of strip A is -5.077544 instead of -12.693859"
  },
  {
   "id": "test_27_mirror_names_the_constant_that_differs",
   "level": "L1",
   "mutant": "compare only the names of the constants: a header whose WallZ is -5 is accepted instead of reported as WallZ"
  },
  {
   "id": "test_27_reference_samples_match_the_records",
   "level": "L1",
   "mutant": "type another sample count in the key module than rehearse-scenes recorded: the test names the record that differs"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The common runner of ticket 09a can run and judge every depth-of-field gate: this ticket supplies the keys, one evaluator
per key built on the metrics of ticket 20, and the CPU rehearsal of the four gates that need a scene (DOF-2, DOF-3, DOF-6
and the polygonal aperture, DOF-9) on layered mirrors of those scenes.

## Contracts
Decisions: D15 and D20 (a tier-B reference is ONE accumulated capture of `--post-reference lens:<n>`, validated against an
analytic disc before it is trusted), D08 (status `owner`: blended surfaces are blurred with the opaque depth behind them;
DOF-6 measures that declared error), D01 as amended (DOF-7 is an accuracy gate; the flicker width is reported), D16
(status `owner`: the cost line of DOF-8).

**Runner contract (ticket 09a, conventions rule R7).** A key has the fields `gate`, `owner`, `argv`, `outputs`,
`controls`, `cpu_controls`, `needs`, `numpy`, `timeout`, `sequence_frames`, `evaluate` and no other; it carries **no
threshold**. `tools/f17_check.py` starts every process, appends the capture arguments of `outputs` (`linear` →
`<folder>/engine.pfm`; `sequence` → `<folder>/sequence/frame-<six digits>.pfm`; `report` → `<folder>/report.json`) and
calls `evaluate(context, name, spec, folder)`, once on the main folder and once on every capture-control folder. An
evaluator starts no process, imports numpy inside the function, reads `folder` and the folders `context["out"] / <key>`
of the keys in `spec["needs"]`, and returns `{"pass", "reason", "metrics"}` (and `"controls"` when `cpu_controls` is
true). A threshold is `context["thresholds"][<gate id>]`: a number, or an object of numbers per row. When the gate id is
absent the evaluator returns `{"pass": False, "reason": "gate <id>: no threshold value"}`. A missing or non-finite
capture makes it raise `ValueError` (key state `error`).

`tools/f17_keys/27.py` and `tools/f17_dof_check.py` import neither numpy nor `f17_reference_dof` at module level; every
key states `"numpy": True` and `"owner": "27"`.

**Argv fragments** (lists of words in `tools/f17_keys/27.py`; every option exists in the parser or is an option of ticket
03a, named as there):
- `COMMON` = `--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt off --shadows off --lighting
  legacy --gi off --reflections off --ao off --lighting-denoise off --post --fixed-timestep --no-ui --no-vsync --offscreen
  --pipeline-sync` (the lighting without temporal accumulation that ticket 09e asks of a reference run).
- `RES` = `--resolution 1920x1080`; `LENS` = `--fov-y 20 --lens-sensor-height 24 --lens-f-number 1.4` (`LENS_ARGV` of ticket
  20 without its last two words); `FOCUS` = `--lens-focus-distance 3`; `PULL` = `--lens-focus-script 2:4:9`;
  `BLADES` = `--lens-focus-distance 2 --lens-blades 5 --lens-blade-rotation 10` (ticket 03a: the rotation is in degrees;
  why 10 and not 0: see "Why DOF-9 runs at 10°" under `polygon_harmonic`).
- `CHART` = `COMMON --upscaler native RES LENS FOCUS --post-fixture focus-chart --dof on --warmup 0 --frames 2
  --capture-linear-frame 1`.
- `SCENE(s)` = `COMMON RES LENS --post-scene s --warmup 0` (ticket 03a: `--post-scene` needs `--bench 2`).
- `STILL` = `--upscaler native FOCUS --dof on --frames 2 --capture-linear-frame 1`.
- `REF(F)` = `--upscaler native --post-reference lens:N --frames (F+1)·N --capture-linear-frame (F+1)·N−1
  --capture-linear-accumulate N --capture-linear-signal post-input` — **the reference of ordinary frame F is ONE
  accumulated capture** (conventions rule R4; open items F4 and E11: `--frames` is a multiple of N and the capture is the
  last sub-frame of group F; ticket 09e centres group F on ordinary frame F). No `--dof on`: ticket 03a refuses it with a
  lens reference (row 20), and `--post-reference` with the temporal scaler (row 12) or a warm-up (row 15).
- `N` = the module constant `REFERENCE_SAMPLES`: **open:the line `REFERENCE_SAMPLES <n>` printed by
  `{NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal` (step 5)**. Until step 5 the constant is 256
  so that the module can be imported; `test_27_reference_samples_match_the_records` stays red until the records exist.
  With 256: a still reference is `--frames 512 --capture-linear-frame 511 --capture-linear-accumulate 256`, the reference
  of pull step 3 is `--frames 1024 --capture-linear-frame 1023`, the nine pull references render 11520 frames together and
  the longest 2304 (`python3 -I -c "print(2*256, 4*256, 45*256, 9*256)"` → `512 1024 11520 2304`).
- A corruption control is `{"<name>": ["--debug-post-corrupt", "<name>"]}` with a name of the table of ticket 22. An
  `@apple9` key is the same spec with `--force-family apple9` appended to `argv`.

**The focus pull (open item F3).** One run with `--lens-focus-script 2:4:9` (ticket 03a: the focus distance of presented
frame k is `2 + 0.25·k` metres for k = 0 … 8; with a reference it is the distance of group k) and nine captured frames.
`--lens-focus-distance` is absent (row 3 of ticket 03a refuses both together). The stage keeps no history, so one run is
a pull. Radii over the pull, by
`python3 -I -c "import math; h=0.024; f=h/(2*math.tan(math.radians(10))); A=f/1.4; R=lambda z,s: 0.5*(A*f/(s-f)*1080/h)*(1-s/z); F=[2+0.25*k for k in range(9)]; [print(z, [round(R(z,s),3) for s in F]) for z in (2.0,3.0,5.99,6.0)]"`:
strips (2 m) 0, −4.264, −7.652, −10.408, −12.694, −14.621, −16.267, −17.689, −18.931; panel (3 m) 12.843, 8.529, 5.101,
2.313, 0, −1.949, −3.615, −5.054, −6.31; highlight (5.99 m) 25.664, 21.3, 17.833, 15.012, 12.673, 10.701, 9.016, 7.56,
6.289; wall (6 m) 25.686, 21.321, 17.854, 15.034, 12.694, 10.722, 9.037, 7.581, 6.31. All are below the maximum radius
32, and the highlight stays a disc of 12.58 px or more in diameter, which the analytic check of each reference needs.

**Keys** (`E` = evaluator of `tools/f17_dof_check.py`; output `linear` unless stated; signal = the word after
`--capture-linear-signal`):

| Key | Gate | Argv | Needs | Evaluator and what it judges | Control |
|---|---|---|---|---|---|
| `dof-chart-input` | DOF-5 | `CHART`, signal `post-input` | — | `evaluate_chart_input`: `relative_l1(capture, chart colour)` ≤ 2^−10 | `fixture-shift` |
| `dof-chart-coc` | DOF-1 | `CHART`, signal `post-coc` | — | `evaluate_chart_coc`: largest `abs(decode_coc(capture, 32) − radius of the model)` ≤ 0.03125 px | `coc-sign` |
| `dof-chart` | DOF-1 | `CHART`, signal `post-dof` | — | `evaluate_chart_disc`: rows `radius` and `twin` of ticket 20; `disc_error` in `metrics` | `dof-radius-half` |
| `dof-chart-halo` | DOF-4 | as `dof-chart` | — | `evaluate_chart_halo`: rows `far` (`leak`) and `near` (`stripe_contrast`) | `dof-far-bleed`, `dof-near-bleed` |
| `dof-chart-energy` | DOF-5 | as `dof-chart` | `dof-chart-input` | `evaluate_chart_energy`: `abs(energy_ratio(capture, input capture, ROI_ENERGY) − 1)`, the top row of cells | `dof-unnormalised` |
| `dof-occluders-ref` | DOF-2 | `SCENE(dof-occluders) FOCUS REF(1)` | — | `evaluate_reference_disc`, row `disc_px` | evaluator control `half-diameter` |
| `dof-occluders` | DOF-2 | `SCENE(dof-occluders) STILL`, signal `post-dof` | `dof-occluders-ref` | `evaluate_regions`: the largest `relative_l1` over the five regions of `SCENES["dof-occluders"]` against the reference, row `regions` | `coc-sign` |
| `dof-pull-ref-<k>`, k = 0 … 8 | DOF-3 | `SCENE(dof-occluders) PULL REF(k)` | — | `evaluate_reference_disc` at the focus distance of step k, row `disc_px` | evaluator control `half-diameter` |
| `dof-pull` | DOF-3 | `SCENE(dof-occluders) PULL --upscaler native --dof on --frames 9 --capture-linear-signal post-dof`; output `sequence`, `sequence_frames` 9 | the nine `dof-pull-ref-<k>` | `evaluate_pull`: `step_mismatch` of the nine frames against the nine references over the five regions, row `step` | `dof-radius-quantise` |
| `dof-pane-ref` | DOF-6 | `SCENE(dof-pane) FOCUS REF(1)` | — | `evaluate_pane_reference`: the blue ratio below | evaluator control `wall-only` |
| `dof-pane` | DOF-6 | `SCENE(dof-pane) STILL`, signal `post-dof` | `dof-pane-ref` | `evaluate_pane`: `abs(relative_l1(capture, reference, pane) − expected) ≤ band` | `dof-radius-half` |
| `dof-coc-native` | DOF-7 | `SCENE(dof-occluders) STILL`, signal `post-coc` | — | `evaluate_coc_native`: decoded radius at pixel (480, 540) within 1 px of −12.693859 and at (1000, 540) within 1 px of 12.693859 | `coc-sign` |
| `dof-coc-temporal` | DOF-7 | `SCENE(dof-occluders) FOCUS --upscaler temporal --render-scale 0.75 --dof on --frames 16 --capture-linear-signal post-coc`; output `sequence`, `sequence_frames` 16 | `dof-coc-native` | `evaluate_coc_temporal`: `misclassified_width` | `dof-depth-jitter` |
| `dof-blades-ref` | DOF-9 | `SCENE(dof-occluders) BLADES REF(1)` | — | `evaluate_reference_polygon`, row `disc_px` and the two sanity bounds below | evaluator control `mirrored-phase` |
| `dof-blades` | DOF-9 | `SCENE(dof-occluders) BLADES --upscaler native --dof on --frames 2 --capture-linear-frame 1`, signal `post-dof` | `dof-blades-ref` | `evaluate_polygon`: rows `phase` and `amplitude` of the fifth angular harmonic of the highlight against the reference | `blades-mirrored`: `["--lens-blade-rotation", "-10"]`; `blades-rotated`: `["--lens-blade-rotation", "46"]`; `blades-off`: `["--lens-blades", "0"]` |
| `dof-cost-1080`, `dof-cost-2160` | DOF-8 | `COMMON --upscaler native LENS FOCUS --post-fixture focus-chart --dof on --gpu-timing-serial --warmup 120 --frames 300` and `--resolution 1920x1080` or `3840x2160`; output `report`; `timeout` 600 | — | `evaluate_cost`, row `1080` or `2160` | `dof-off`: `["--dof", "off"]` |

25 keys without a variant (`python3 -I -c "print(5+2+10+2+2+2+2)"` → `25`). Variants `@apple9` (six, so 31 keys in all):
`dof-chart-coc`, `dof-chart`, `dof-chart-halo`, `dof-chart-energy`, `dof-occluders`, `dof-pane`; each keeps the `gate` and
the `needs` of its key. Why the other keys have none (the coverage review asked for the reason per key):
- the reference keys and `dof-chart-input` capture `post-input`, before the stage: nothing of this lane runs in them;
- `dof-pull`, `dof-coc-native`, `dof-coc-temporal` and `dof-blades` run the same seven kernels and the same pipelines as
  `dof-occluders@apple9` on the same scene; the focus script, the view `coc`, the jitter and the blade count change
  parameters of those kernels (the blade count only the CPU-built sample table), no code path or pipeline, and each
  sequence key would write its bytes a second time (447897600 and 796262400 more);
- the cost keys: the stage has no path that depends on the family, and a forced Apple9 time on the available device is
  not an Apple9 measurement.
Reference keys and `dof-pull` have `timeout` 900.

**Controls that are options, not corruptions.** `dof-off` (cost keys), `blades-mirrored`, `blades-rotated` and
`blades-off` are list controls of ticket 09a that replace the value of an option of the key's own argv (09a
`apply_control`: a group whose option already occurs replaces its values; `-10` does not start with `--` and stays a
value; the parser takes the next element as the value, `needFloat` in `src/core/launch_options.cpp`, and ticket 03a
accepts any finite rotation); they are not names of `--debug-post-corrupt` and are not in the closed list of rule R3.
Rule R7 allows this for a cost gate and rule R11 ("Option controls") for an image gate whose effect under test is an
option value, naming DOF-9; no corruption of the closed list changes the aperture shape.

Bytes of the two sequence keys (conventions rule R4, `frames · width · height · 12`):
`python3 -I -c "print(9*1920*1080*12, 2*9*1920*1080*12, 16*1920*1080*12, 2*16*1920*1080*12, 2*8*1920*1080*12)"` →
`223948800 447897600 398131200 796262400 398131200`: `dof-pull` writes 223948800 bytes per run and 447897600 with its
control; `dof-coc-temporal` 398131200 per run and 796262400 with its control (the last number is the mutant of the test).

**Evaluators, in detail.** `T = context["thresholds"][spec["gate"]]`; `ref` = ticket 20's module; a capture is
`ref.load_capture(folder / "engine.pfm")`; the frames of a sequence are `sequence_files(folder)` of ticket 09a in name
order.
- Chart model (shared by the five chart evaluators): the function `chart_model()` of the module, decorated with
  `functools.lru_cache(maxsize=1)`, so that it is computed ONCE per process whatever the number of evaluator calls
  (one runner process evaluates up to nine chart folders; the test of step 3 evaluates ten):
  `fx = fixture("focus-chart", 1920, 1080)`;
  `radius = ref.radius_from_depth(fx["depth"], ref.coc_scale_px(height=1080, **ref.LENS), 3.0, ref.NEAR_PLANE,
  ref.MAX_RADIUS, 1920, 1080)`; `model = ref.algorithm(fx["color"], radius, storage="exact")`.
- `evaluate_chart_input`: 2^−10 is twice the relative rounding step of a half float
  (`python3 -c "print(2.0**-10, 2.0**-11)"` → `0.0009765625 0.00048828125`); with `fixture-shift` the chart is one pixel to
  the left and the stripes of period 2 and 8 fail it.
- `evaluate_chart_coc`: 0.03125 px is two steps of the encoding of signal 25 at the maximum radius 32 (ticket 22:
  `python3 -c "print(2*32*2.0**-11)"`). With `coc-sign` the far point differs by 25.39 px.
- `evaluate_chart_disc`: passes when `abs(rms_radius(capture, (240.5, 270.5), ROI_FAR_POINT) / sqrt(12.693859122611588
  ** 2 / 2 + ref.FAR_POINT_FILTER_M2) − 1) ≤ T["radius"]` and `relative_l1(capture, model["out"]) ≤ T["twin"]` (the row
  `radius` of DOF-1 as amended in ticket 20 on 2026-12-20, section "Amendment 2026-12-20 (DOF-1 radius)": the expected rms
  radius includes the second moment of the stage's own filters, the module constant `FAR_POINT_FILTER_M2`).
- `evaluate_chart_halo`: passes when `leak(capture, ROI_FAR_LEAK, 0, 2.0) ≤ T["far"]` and `stripe_contrast(capture,
  ROI_NEAR_STRIPES, 8) ≤ T["near"]`; `metrics` holds both rows, so each control is seen to break its own row.
- `evaluate_chart_energy`: passes when `abs(energy_ratio(capture, input, ref.ROI_ENERGY) − 1) ≤ T` (T a number), with
  `input` the capture of the folder of `dof-chart-input`. `ROI_ENERGY` of ticket 20, not the whole image: the near
  cells of the chart are composited over their neighbours (an occlusion that conserves no energy), so only the top row
  of cells, down to 64 px above the near row, is a region where a correct stage conserves energy (ticket 20, the
  paragraph under its table of gates).
- `evaluate_reference_disc` (D15: the accumulated image is checked against the disc that D06 predicts, by code that shares
  nothing with the engine): `N` and the group `F = frames / N − 1` are read from `spec["argv"]`; the focus distance `s` is 3
  with `FOCUS`, `2 + 0.25·F` with `PULL`; `predicted = predicted_coc_px(20, 0.024, 1.4, s, 5.99, 1080)` (ticket 09d; 25.345
  px at 3 m); the image is the region `highlight` of the capture, (1700, 260, 1780, 340); `background` = the MEDIAN
  luminance of the one-pixel border of that region; `point_variance_px2` = `6.135209714711645² / 12` (the highlight is a
  square of that side: `python3 -c "print(6.135209714711645**2/12)"` → `3.136733186957679`).
  **Why one scalar background is exact here (review finding 27 B1).** The validator of ticket 09d subtracts one number.
  The first version of the scene had the highlight over the checker wall, whose cells are 0.05 and 0.5: the border
  maximum was a bright cell, the disc lay mostly over a dark one, and the reviewer's model measured the diameter 0.44 to
  1.18 px short on all nine steps, so that DOF-3 `disc_px` failed its own margin (5.851 < 9 · 1.180). The scene now has
  a uniform backing behind the highlight (constants below; ticket 28 explains its size): the whole region, border
  included, sees the backing's 0.05 at every focus distance of the pull, the blurred disc (radius 25.66 px at most, plus
  the half side 3.07) stays 11.2 px inside the border, and the median of the border is that 0.05 times the exposure of
  the run. What the validator then measures, for the nine focus distances of the pull, with the square drawn either with
  area coverage or point-sampled per sub-frame (what the device does), n = 64 and 256 — the columns are the largest
  `|d − predicted|` of the nine steps, the smallest `|d − predicted / 2|` (the control), and the same two for the still
  reference at 3 m:
  ```
  python3 -I -c "
  import math as m
  h=0.024; f=h/(2*m.tan(m.radians(10))); A=f/1.4; a=0.012/5.99*1080/(2*m.tan(m.radians(10)))
  def D(s,n,pt):
      r=0.5*(A*f/(s-f)*1080/h)*(1-s/5.99); W={}
      for i in range(n):
          t=2*m.pi*((i*2654435769%2**32)>>8)/2**24; q=m.sqrt((i+.5)/n); x0=40+r*q*m.cos(t)-a/2; y0=40+r*q*m.sin(t)-a/2
          for X in range(int(x0)-1,int(x0+a)+2):
              for Y in range(int(y0)-1,int(y0+a)+2):
                  c=float(x0<=X+.5<x0+a and y0<=Y+.5<y0+a) if pt else max(0,min(X+1,x0+a)-max(X,x0))*max(0,min(Y+1,y0+a)-max(Y,y0))
                  W[X,Y]=W.get((X,Y),0)+c
      S=sum(W.values()); cx=sum(w*(X+.5) for (X,Y),w in W.items())/S; cy=sum(w*(Y+.5) for (X,Y),w in W.items())/S
      v=sum(w*((X+.5-cx)**2+(Y+.5-cy)**2) for (X,Y),w in W.items())/S/2
      return 4*m.sqrt(v-a*a/12), 2*r
  for n in (64,256):
      for pt in (0,1):
          L=[D(2+k/4,n,pt) for k in range(9)]
          print(n, 'point' if pt else 'area', round(max(abs(d-p) for d,p in L),4), round(min(abs(d-p/2) for d,p in L),4), round(abs(L[4][0]-L[4][1]),4), round(abs(L[4][0]-L[4][1]/2),4))
  "
  ```
  → `64 area 0.0458 6.335 0.0185 12.6912`, `64 point 0.175 6.3431 0.158 12.8307`, `256 area 0.0525 6.3417 0.0261
  12.6988`, `256 point 0.0805 6.2747 0.0051 12.6778` (run on 2026-12-13). The worst case is a value of 0.175 px against a
  control of 6.27 px: a factor 35, where the margin rule of a deviation asks for 9, even with the largest value and the
  smallest control taken from different steps. These numbers are the validator on a uniform background, not the record:
  `rehearse-scenes` writes the record from the layered model (step 5). Passes when `validate_disc(image, predicted,
  T["disc_px"], (2.0 − 4.0/3.0) / 2, background, point_variance)` passes (the flatness tolerance is half the distance
  between a disc and a Gaussian spot, as in ticket 09d). The evaluator control `half-diameter` is the same call with
  `predicted / 2`: `fails_gate` = it does not pass.
- `polygon_harmonic(image, background, blades)` → `(amplitude, phase)`: with `Y = luminance(image)` of ticket 09d,
  `w = max(Y − background, 0)`, the centroid `(cx, cy)` of `w` at the pixel centres, and
  `theta = atan2(py − cy, px − cx)` (image orientation, y down): `c = Σ w · exp(−i · blades · theta) / Σ w`;
  `amplitude = |c|`, `phase = arg c` in (−π, π]. A uniform regular polygon with a vertex at the angle `φ` has the phase
  `−blades · φ` (the mass per angle peaks at the vertices) and a pentagon the amplitude 0.0865; a disc has amplitude 0;
  turning a pentagon by 36° (which is also its point mirror) turns the phase by π. `phase_distance(a, b)` =
  `abs(atan2(sin(a − b), cos(a − b)))`.
  Literals of `test_27_polygon_harmonic_literals` (a 96 × 96 image that is 1 at the pixels whose centre is inside a
  regular pentagon of circumradius 30 centred at (48, 48) with a vertex at the angle `rot`, else 0; background 0):
  `python3 -I -c "
  import math as m, cmath as c
  def H(rot,k=5,poly=True):
      S=0; z=0
      for Y in range(96):
          for X in range(96):
              dx=X+.5-48; dy=Y+.5-48; r=m.hypot(dx,dy); t=m.atan2(dy,dx)
              lim=30*m.cos(m.pi/5)/m.cos((t-rot)%(2*m.pi/5)-m.pi/5) if poly else 30
              if r<=lim: S+=1; z+=c.exp(-1j*k*t)
      return round(abs(z)/S,4), round(c.phase(z),4)
  print(H(0.0), H(m.radians(36)), H(m.radians(10)), H(0.0,5,False), H(0.0,4))"`
  → `(0.0876, -0.0) (0.0876, -3.1416) (0.0859, -0.8596) (0.0, 2.065) (0.0026, 3.1416)`: rotation 0 → amplitude 0.0876,
  phase 0; 36° → `phase_distance` to π below 1e-3; 10° → phase −0.8596 (tolerance 0.005; the continuous value is −50° =
  −0.8727; a `theta` measured with y up would give +0.8596, so this literal pins the image orientation of the
  evaluator); a disc of radius 30 → amplitude below 0.005; the last pair is the mutant. Tolerance of the amplitudes 0.002.
  **Why DOF-9 runs at 10° (review findings 29-r2 B1, 27-r2 M1).** A mirror of the image in y maps `c` to its conjugate,
  so the phase `φ` becomes `−φ`; a pentagon with a vertex at the angle `rot` mirrored in y is the pentagon at `−rot`.
  At a rotation that is a multiple of 36° the pentagon is symmetric about the image x axis (`φ` is 0 or π): a gather
  whose y offsets have the wrong sign, or a table built with `theta + bladeRotation` instead of `theta − bladeRotation`
  (ticket 22, section C), draws the same image, and the first version of this gate (rotation 0) could not see either
  defect. At a rotation of 18° plus a multiple of 36° the pentagon is symmetric about the image y axis and an x mirror
  is invisible. 10° is 10° and 8° away from those two families: in the continuous limit the y mirror moves the phase by
  `10 · 10°` = 100° (1.745 rad), the x mirror by 80° (1.396 rad), and the half-step rotation of the control
  `blades-rotated` (46°, which is also the point mirror of the pentagon at 10°: 10° + 180° ≡ 46° modulo 72°) by 180°.
  (9° would balance the two mirrors at 90°; 10° keeps the literal −0.8596 above.) **The control `blades-mirrored` is
  the defect itself:** in ticket 22 the ring angles of every ring are symmetric under `theta → −theta`, and
  `dofApertureRadius(−theta, n, r) = dofApertureRadius(theta, n, −r)` (with `w = 2π/n`, the polygon radius
  `g(φ) = cos(π/n) / cos((φ mod w) − π/n)` of `φ = theta − r` is an even function of `φ`), so the table at rotation
  `r` with every y offset negated is, sample for sample up to a permutation, the table at `−r`; and a table built with
  `theta + r` is the table at `−r`. A gather with either defect
  at `--lens-blade-rotation 10` therefore draws exactly the image of a correct gather at `--lens-blade-rotation -10`,
  which is what `blades-mirrored` runs.
- `evaluate_reference_polygon` (DOF-9; the analytic check of decision D15 for a pentagonal aperture): the image, the
  background and the point variance are those of `evaluate_reference_disc`; the focus distance is 2 m, so
  `predicted = predicted_coc_px(20, 0.024, 1.4, 2, 5.99, 1080)` = 51.328767 px is the diameter of the circumscribed
  circle. A uniform regular pentagon has the per-axis variance 0.192418 · R², so `measure_disc`, which assumes `D² / 16`,
  reads `0.8773097123044465 · predicted` = 45.031225 px
  (`python3 -I -c "
  import math as m, cmath as c
  g=lambda t: m.cos(m.pi/5)/m.cos(t%(2*m.pi/5)-m.pi/5); N=200000; T=[2*m.pi*(j+.5)/N for j in range(N)]
  z=sum(g(t)**2*c.exp(-5j*t) for t in T)/sum(g(t)**2 for t in T); v=sum(g(t)**4/4 for t in T)/sum(g(t)**2/2 for t in T)/2
  h=0.024; f=h/(2*m.tan(m.radians(10))); R=0.5*((f/1.4)*f/(2-f)*1080/h)*(1-2/5.99)
  print(abs(z), round(c.phase(z),9), v, 2*m.sqrt(v), R, 2*R, 2*R*2*m.sqrt(v), 2*R*m.sqrt(v))"`
  → `0.08647707827177499 -0.0 0.19241808282592768 0.8773097123044465 25.664383314667656 51.32876662933531
  45.03122548452424 22.51561274226212`). It passes when `abs(measure_disc(image, background, point_variance)["diameter_px"]
  − 45.03122548452424) ≤ T["disc_px"]`, and `(A, φ) = polygon_harmonic(image, background, 5)` has `A ≥ 0.04` and
  `phase_distance(φ, PHASE_10) ≤ 0.5`, with the module constant `PHASE_10 = -5 * math.radians(10)` = −0.8726646259971648
  (`python3 -I -c "import math; print(-5*math.radians(10))"`; a vertex at 10° in image orientation, y down). The two
  bounds are sanity bounds read from the model of the reference pattern (the 6.135 px square drawn through the n
  pentagon samples of ticket 21 at the rotation 10°, with area coverage and point-sampled per sub-frame, for n = 64,
  256, 1024). Columns: sampling, n, amplitude, phase, measured diameter, the distance of the phase to `PHASE_10` (the
  sanity bound), to `−PHASE_10` (the evaluator control below), and the distance from the phase at 10° of the same
  pattern mirrored in y, turned to −10°, turned to 46°; the last column is the distance of the y mirror at rotation 0,
  the blind spot of the first version (run on 2026-12-18):
  ```
  python3 -I -c "
  import math as m, cmath as c
  h=0.024; f=h/(2*m.tan(m.radians(10))); R=0.5*((f/1.4)*f/(2-f)*1080/h)*(1-2/5.99); a=0.012/5.99*1080/(2*m.tan(m.radians(10)))
  def H(n,rot,pt,my=1):
      W={}
      for i in range(n):
          x=(((i*2654435769)%2**32)>>8)/2**24*5; k=int(x); t=x-k; q=m.sqrt((i+.5)/n); V=lambda j:(m.cos(rot+2*m.pi*j/5), m.sin(rot+2*m.pi*j/5))
          x0=40+R*q*((1-t)*V(k)[0]+t*V(k+1)[0])-a/2; y0=40+my*R*q*((1-t)*V(k)[1]+t*V(k+1)[1])-a/2
          for X in range(int(x0)-1,int(x0+a)+2):
              for Y in range(int(y0)-1,int(y0+a)+2):
                  W[X,Y]=W.get((X,Y),0)+(float(x0<=X+.5<x0+a and y0<=Y+.5<y0+a) if pt else max(0,min(X+1,x0+a)-max(X,x0))*max(0,min(Y+1,y0+a)-max(Y,y0)))
      S=sum(W.values()); cx=sum(w*(X+.5) for (X,Y),w in W.items())/S; cy=sum(w*(Y+.5) for (X,Y),w in W.items())/S
      z=sum(w*c.exp(-5j*m.atan2(Y+.5-cy,X+.5-cx)) for (X,Y),w in W.items())/S
      v=sum(w*((X+.5-cx)**2+(Y+.5-cy)**2) for (X,Y),w in W.items())/S/2
      return abs(z), c.phase(z), 4*m.sqrt(v-a*a/12)
  D=lambda p,q: round(abs(m.atan2(m.sin(p-q),m.cos(p-q))),4); r=m.radians(10)
  for pt in (0,1):
      for n in (64,256,1024):
          A,p,d=H(n,r,pt); print('point' if pt else 'area', n, round(A,4), round(p,4), round(d,4), D(p,-5*r), D(p,5*r), D(p,H(n,r,pt,-1)[1]), D(p,H(n,-r,pt)[1]), D(p,H(n,m.radians(46),pt)[1]), D(H(n,0.0,pt)[1],H(n,0.0,pt,-1)[1]))"
  ```
  → `area 64 0.0489 -0.8085 44.809 0.0641 1.6812 1.6171 1.7371 3.1225 0.0954`,
  `area 256 0.0811 -0.8002 45.0698 0.0725 1.6729 1.6004 1.7488 3.1354 0.154`,
  `area 1024 0.0813 -0.8794 45.06 0.0067 1.752 1.7588 1.7481 3.1389 0.0075`,
  `point 64 0.0571 -0.9066 44.6988 0.0339 1.7792 1.8131 1.8985 2.9802 0.1254`,
  `point 256 0.0853 -0.7622 44.9889 0.1105 1.6348 1.5243 1.7528 3.0706 0.0868`,
  `point 1024 0.08 -0.8507 45.0343 0.0219 1.7234 1.7015 1.7158 3.1232 0.0034`.
  With 256 samples the amplitude is 0.081 or 0.085 (bound 0.04; a circle gives 0.005), the phase within 0.111 of
  `PHASE_10` (bound 0.5), the diameter within 0.05 of the prediction; a reference whose lens camera mirrors the
  aperture in y or turns it the wrong way lies 1.52 to 1.90 from the correct phase, so the bound 0.5 rejects it, where
  at rotation 0 the mirror moved the phase by 0.154 at most (last column). Evaluator control `mirrored-phase`: the same
  test with the expected phase `−PHASE_10` = +0.872665 (the phase of a reference drawn by a lens camera mirrored in y or
  turned by −10°); the correct reference is 1.63 or more from it (sixth column), so `fails_gate` = it does not pass.
- `evaluate_polygon` (DOF-9): `(A, φ)` of the capture and `(A_r, φ_r)` of the reference capture of `dof-blades-ref`, both
  on the region `highlight` with their own median-border background; `ValueError` when `A_r < 0.04` (the reference
  shows no pentagon). It passes when `phase_distance(φ, φ_r) ≤ T["phase"]` and `1 − min(A / A_r, 1) ≤ T["amplitude"]`;
  `metrics` holds both rows and the four numbers. With `blades-mirrored` the gather table is the one of −10° while the
  reference is at 10°: the phase row reports about 1.5 to 1.9 (the y-mirror and −10° columns of the command at
  `evaluate_reference_polygon`, for the pattern of the reference; the record below computes the engine's value). With
  `blades-rotated` the table is turned by half a blade step: the phase row reports about π. With `blades-off` the
  gather is circular: the amplitude row reports about 1. Each control breaks its own row, and all three must fail the
  evaluator (ticket 09a). What the gate proves: on the device the gather shapes its far-field bokeh as the same
  pentagon, in the same orientation, as the lens camera of the reference — a gather mirrored in y or built with the
  inverted sign of `bladeRotation` draws exactly the image of `blades-mirrored` (see "Why DOF-9 runs at 10°"), a far
  gather that adds its offset (the point mirror) draws that of `blades-rotated`, and an x mirror (the pentagon at
  170° ≡ 26°) moves the phase by 80° in the continuous limit, more than any threshold the record can produce (a
  deviation row passes only when its threshold is below a third of its smallest control, 1.5 or more here). What it
  does not prove: the near-field mirror of the polygon (the highlight is behind the focus plane); for an odd blade count
  that mirror is the rotation by 36° that `blades-rotated` applies, and its implementation is tested on the CPU only
  (ticket 22: the triangle literals of the near gather and the case `gather offsets keep the signs of the image axes
  and of the rotation`). Nor the rotation angle to better than about ±4° (the phase threshold over 5, the order of the
  harmonic; for a threshold near 0.365 rad, `python3 -I -c "import math; print(math.degrees(0.365/5))"` →
  `4.182591904455009`; the threshold itself stays open until step 5). A wrong magnitude of the rotation (for example
  half the angle, the reading of [R125] slide 120 that ticket 22 rejects) is caught on the CPU by ticket 22's case
  `gather offsets keep the signs of the image axes and of the rotation` (near alpha 0.197387 instead of 0.214038 with
  the table at π/4: ticket 22's generator with `tab(3,3,math.pi/4)`) and by ticket 21's case `a pentagon turned by 10
  degrees turns towards image +y` (sample 0 (0.088052, 0.007704) instead of (0.087046, 0.015348) at 5°: ticket 21's
  rotated-pentagon one-liner with `math.radians(5)`), not by this gate (review 27-r3, m2).
- `evaluate_regions`: `M = max over the five regions of relative_l1(capture, reference, region)`; passes when
  `M ≤ T["regions"]`; `metrics` holds the five values.
- `evaluate_pull`: the pixels of the five regions of each image are concatenated into one array (N, 1, 3); passes when
  `step_mismatch(frames, references) ≤ T["step"]`; `ValueError` when two consecutive frames are identical (the script
  did not move the focus).
- `evaluate_pane_reference` (the reference must show the pane as `alpha · colour + (1 − alpha) · wall`; open item F10 was
  closed by reading `shaders/transparency_draw.metal` — `premul = a * colour`, transmittance `1 − a` — and
  `oitCompositeChannel(in, t, c) = max(in * t + c, 0)` of `src/renderer/oit_composite_math.h`; this key confirms it on the
  device): `q = mean blue of the columns 700 … 1219 × rows 330 … 749 (inside the pane) / mean blue of the columns
  143 … 551 × rows 330 … 749 (wall only)`; passes when `abs(q / 2.1363636363636362 − 1) ≤ 0.05`. A ratio, because the
  exposure of the run scales both means. The expected ratio and the wall-only ratio 1, from the checker of ticket 26 at
  the pixel centres:
  `python3 -I -c "import math; p=1080/(2*math.tan(math.radians(10))); w=lambda c,r: 0.05 if (math.floor((c+.5-960)/p*6/0.1)+math.floor((540-r-.5)/p*6/0.1))%2==0 else 0.5; m=lambda a,b: sum(w(c,r) for r in range(330,750) for c in range(a,b))/((b-a)*420); a=m(700,1220); b=m(143,552); print(a, b, (0.45+0.5*a)/b, a/b)"`
  → `0.275 0.275 2.1363636363636362 1.0`. The tolerance 0.05 is a sanity bound, a tenth of the distance to the control
  (the ratio without the pane is 1, at −0.53). Evaluator control `wall-only`: the same test with the second region in both
  places; `fails_gate` = it does not pass.
- `evaluate_pane`: `E = relative_l1(capture, reference, pane)`; passes when `abs(E − T["expected"]) ≤ T["band"]`
  (two-sided: the declared error of D08 must be the one the owner approved, neither larger nor absent).
- `evaluate_coc_native`: the two pixels are the centre of strip A (2 m) and a wall pixel (6 m) of the scene (geometry sentences below); 1 px is the
  `threshold_px` of `misclassified_width`.
- `evaluate_coc_temporal`: `native = decode_coc` of the capture of `dof-coc-native`, the 16 frames decoded likewise, all
  cropped to the region `near-over-far` (strip B, whose slope of 1 : 16 crosses every sub-pixel phase, the case the
  rehearsal of ticket 20 models); passes when `misclassified_width(frames, native) ≤ T` (T a number); `metrics` holds
  `flicker_width` (declared limit A2 of ticket 25, no threshold). `ValueError` when the 16 frames are identical (the run
  had no jitter: the gate would measure nothing).
- `evaluate_cost`: `report = read_report(folder / "report.json")`; the five units are the entries of `report["passes"]`
  whose `name` is `Post CoC`, `Post DoF prefilter`, `Post DoF near tiles`, `Post DoF gather`, `Post DoF composite`; when
  one is missing: `{"pass": False, "reason": "dof absent"}` (this is what the control `dof-off` must produce: a cost of 0
  ms never passes); otherwise `ms = Σ gpu_ms["p50"]`, and it passes when `ms ≤ T[row]` and `report["gpu_allocations"] == 0`;
  `row` is `"1080"` or `"2160"` from `--resolution`; `metrics` holds the five times and the sum.

**Scene mirrors.** `SCENES` in `tools/f17_dof_check.py` holds, for `dof-occluders` and `dof-pane`, a dict `constants`
and a dict `regions`. Both are typed here in full, because the tickets that write the C++ description headers (28 and
26) come after this one and their text is not available to the writer of this ticket (review finding 27 M2); the
subcommand `mirror` ties the two copies together when the headers exist. Metres, linear colours; a colour is a tuple.
```
SCENES = {
 "dof-occluders": {
  "constants": {
   "WallZ": -6.0, "WallHalfWidth": 3.0, "WallHalfHeight": 2.0, "WallCell": 0.1,
   "WallDark": (0.05, 0.05, 0.05), "WallBright": (0.5, 0.5, 0.5),
   "PanelZ": -3.0, "PanelXMin": -1.2, "PanelXMax": -0.188082, "PanelHalfHeight": 0.7, "PanelCell": 0.02,
   "PanelRed": (0.8, 0.1, 0.1), "PanelDark": (0.1, 0.1, 0.1),
   "StripZ": -2.0, "StripWidth": 0.004,
   "StripAX": -0.313470, "StripAHalfHeight": 0.4, "StripAColour": (1.0, 0.5, 0.0),
   "StripBX": 0.156735, "StripBHalfHeight": 0.5, "StripBRollTan": 0.0625, "StripBColour": (0.0, 1.0, 0.5),
   "StripCZ": -3.0, "StripCX": 0.587757, "StripCWidth": 0.006, "StripCHalfHeight": 0.6, "StripCColour": (0.2, 0.4, 1.0),
   "BackingZ": -5.995, "BackingX": 1.526893, "BackingY": 0.469813, "BackingSide": 0.2975,
   "BackingColour": (0.05, 0.05, 0.05),
   "HighlightZ": -5.99, "HighlightX": 1.525620, "HighlightY": 0.469422, "HighlightSide": 0.012, "HighlightRadiance": 50.0,
   "FovYDegrees": 20.0, "SensorHeightMm": 24.0, "FNumber": 1.4, "FocusDistance": 3.0},
  "regions": {
   "near-over-focus": (440, 140, 520, 940), "near-over-far": (1140, 140, 1260, 940),
   "focus-over-far": (1520, 140, 1600, 940), "panel-edge": (728, 140, 808, 940), "highlight": (1700, 260, 1780, 340)}},
 "dof-pane": {
  "constants": {
   "PaneZ": -3.0, "PaneHalfWidth": 0.313470, "PaneHalfHeight": 0.264490, "PaneCell": 0.08,
   "PaneBlue": (0.2, 0.5, 0.9), "PaneWhite": (0.9, 0.9, 0.9), "PaneAlpha": 0.5},
  "regions": {"pane": (600, 230, 1320, 850)}},
}
```
The geometry these constants describe (the same sentences as tickets 28 and 26; the camera is at the origin and looks
along −z, x right, y up; every surface is a rectangle facing the camera, unlit, its radiance is its colour):
- wall: `x ∈ [−WallHalfWidth, WallHalfWidth]`, `y ∈ [−WallHalfHeight, WallHalfHeight]` at distance 6 m, a checker of
  cell `WallCell` (`WallDark` on the even cells); it fills the image. The wall of `dof-pane` is this wall.
- panel: `x ∈ [PanelXMin, PanelXMax]`, `y ∈ [−PanelHalfHeight, PanelHalfHeight]` at 3 m, a checker of cell `PanelCell`
  (`PanelRed` on the even cells); on screen the columns 0 … 768.
- strips A and B at 2 m (`StripZ`), `StripWidth` wide, centred on (`StripAX`, 0) and (`StripBX`, 0) with the half
  heights given; strip B is rolled about its centre by `atan(StripBRollTan)`, its top towards −x, so that on screen
  `column = 1200 + (row − 540) / 16`; strip A is at column 480. Strip C at 3 m, `StripCWidth` wide, centred on
  (`StripCX`, 0), at column 1560. Each strip is 6.125 px wide.
- backing: a square of side `BackingSide` centred on (`BackingX`, `BackingY`) at 5.995 m, uniform `BackingColour`; on
  screen the columns 1664.01 … 1815.99 and the rows 224.01 … 375.99.
- highlight: a square of side `HighlightSide` centred on (`HighlightX`, `HighlightY`) at 5.99 m, radiance
  `HighlightRadiance` in the three channels; on screen a square of 6.135 px centred on (1740, 300).
- pane (`dof-pane`): `x ∈ [−PaneHalfWidth, PaneHalfWidth]`, `y ∈ [−PaneHalfHeight, PaneHalfHeight]` at 3 m, a checker of
  cell `PaneCell` (`PaneBlue` on the even cells), blended with alpha `PaneAlpha` over the wall; on screen the columns
  640 … 1280 and the rows 270 … 810.
- checker rule: cells are anchored at the world origin; cell `(i, j) = (floor(x / cell), floor(y / cell))` has the first
  ("even") colour when `i + j` is even.
- order near to far: strips A and B (2 m), panel, strip C and pane (3 m; they do not overlap on screen), highlight
  (5.99 m), backing (5.995 m), wall (6 m).
The projected numbers above, by
`python3 -I -c "import math; p=1080/(2*math.tan(math.radians(10))); X=lambda x,z: round(960+x/z*p,2); Y=lambda y,z: round(540-y/z*p,2); print(X(-0.313470,2), X(0.156735,2), X(0.587757,3), X(-0.188082,3), round(0.004/2*p,3), X(1.526893-0.14875,5.995), X(1.526893+0.14875,5.995), Y(0.469813+0.14875,5.995), Y(0.469813-0.14875,5.995), X(1.525620,5.99), Y(0.469422,5.99), round(0.012/5.99*p,3), X(-0.313470,3), X(0.313470,3), Y(0.264490,3), Y(-0.264490,3))"`
→ `480.0 1200.0 1560.0 768.0 6.125 1664.01 1815.99 224.01 375.99 1740.0 300.0 6.135 640.0 1280.0 270.0 810.0`.

`scene_layers(name, focus, sampling)` builds the layer list of ticket 20 from the constants with the projection
`column = 960 + x / z · p`, `row = 540 − y / z · p`, `p = 1080 / (2 tan 10°)`: `sampling="point"` gives the coverage 1
where the pixel centre is inside the quad (what the rasteriser draws in one frame or one sub-frame, without
antialiasing), `sampling="area"` the covered fraction of the pixel (8 × 8 sub-samples); a checker is evaluated at the
pixel centre; the pane has `blended=True` and its coverage times 0.5. Subcommands (they start no renderer):
- `rehearse-scenes --out DIR`. **Which sampling models what (review finding 27 M1).** Every sub-frame of the device
  reference is an ordinary frame: point-sampled, without antialiasing. The lens camera of ticket 21 leaves a surface at
  the focus distance where it is in every sub-frame, so in the accumulated reference an in-focus edge (the pane, the
  panel, strip C) stays point-sampled exactly as in the engine frame, while a defocused surface is averaged over n
  sub-pixel positions. `ref.ideal` translates each layer by `radius · p` with a bilinear lookup; with POINT layers that
  approximates the device's per-sub-frame raster (exactly at radius 0; elsewhere `ideal` averages bilinearly shifted
  copies of one point raster, where the device re-rasterises the shifted surface in every sub-frame; review 27-r3, m1). So, for a sample
  count n: `ideal_n` = `ref.ideal(point layers, …, n)`, and `ideal_area_n` = the same with the area layers, kept only to
  measure how much the choice matters. The engine model is `ref.algorithm(ref.pinhole(point layers), radius of
  ref.depth_of(point layers), …)` with exact storage (`v`), half storage (`h`) and the control mutant with half storage
  (`m`). To bound the time every image is computed on crops: each region enlarged by 64 px on every side. Records
  (fields and rules of ticket 20; `command` = `{NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal`):
  - DOF-2, row `regions` (a bound): `M(c)` = the largest `relative_l1(c, ideal_n, region)`; `value = M(h)`,
    `control_value = M(m)` with `coc-sign`, `noise = max(|M(h) − M(v)|, the largest relative_l1(ideal_n, ideal_1024,
    region), the largest relative_l1(ideal_n, ideal_area_n, region), 2^−24)`. Row `disc_px` (a deviation): `d(i)` = the
    diameter `measure_disc` gives for the region `highlight` of image `i` with the background and point variance of
    `evaluate_reference_disc`; `value = |d(ideal_n) − predicted|`, `control_value = |d(ideal_n) − predicted / 2|`,
    `noise = max(|d(ideal_n) − d(ideal_1024)|, |d(ideal_n) − d(ideal_area_n)|, 2^−24)`.
  - DOF-3, row `step` (a bound): `step_mismatch` over the nine focus distances, mutant `dof-radius-quantise`; the sampling
    noise is taken at the steps 0, 4 and 8. Row `disc_px`: the largest `value` and the largest `noise` of the nine steps
    with the smallest `control_value` of the nine steps — the strictest pairing (a row that passes this way passes for
    every step taken alone). Expected size, from the command quoted at `evaluate_reference_disc`: a value of at most
    0.18 px against a control of at least 6.27 px.
  - DOF-6 (the pane keeps its own radius in `ideal`; `depth_of` skips it, so `algorithm` blurs it with the wall's radius:
    decision D08): `E(c, r) = relative_l1(c, r, pane)`; `value = E(h, ideal_n)`, `control_value = E(m, ideal_n)` with
    `dof-radius-half`, `noise = max(|E(h, ideal_n) − E(v, ideal_n)|, relative_l1(ideal_n, ideal_1024, pane),
    |E(h, ideal_n) − E(h, ideal_area_n)|, 2^−24)`. The third term is the one the first version lacked: it is the size of
    the difference between a point-sampled and an area-sampled in-focus pane in the reference (the reviewer computed
    0.00145 for it from the pane geometry: 1574 edge pixels, contrast 0.55 through alpha 0.5, over a region sum of
    597240), and it now widens the band instead of sitting outside it. `threshold` is the object
    `{"expected": E(h, ideal_n), "band": sqrt(noise · |control_value − value|)}` and the row is accepted when
    `|control_value − value| ≥ 9 · noise`. `value` is the declared error the owner approves (ticket P08).
  - DOF-9 (the polygonal aperture; focus 2 m, five blades, rotation 10°; `ideal_n` and the engine model are built with
    `blades=5, rotation=math.radians(10)`; the functions are those of `evaluate_polygon` on the region `highlight`).
    With `(A_c, φ_c) = polygon_harmonic` of image `c` and `(A_r, φ_r)` of `ideal_n`: row `phase` (a deviation):
    `value = phase_distance(φ_h, φ_r)`; `control_value` = the SMALLER of the same distance for the half-storage engine
    model built with `rotation = math.radians(-10)` (the control `blades-mirrored`, the nearest wrong orientation) and
    with `rotation = math.radians(46)` (the control `blades-rotated`), so that the threshold separates the right
    orientation from the nearest wrong one; `noise = max(phase_distance(φ_h, φ_v), phase_distance(φ_r, φ of
    ideal_1024), 2^−24)`. Row `amplitude` (a bound): `value = 1 − min(A_h / A_r, 1)`, `control_value` = the same for
    the model built with `blades=0` (the control `blades-off`), `noise = max(|value(h) − value(v)|, |1 − A_r / A of
    ideal_1024|, 2^−24)`. Row `disc_px` (a deviation, the reference check): `value = |d(ideal_n) −
    45.03122548452424|`, `control_value = |d(ideal_n) − 22.51561274226212|`, `noise` as in DOF-2. The model of the
    reference pattern quoted at `evaluate_reference_polygon` says what to expect: with 64 samples the amplitude of the
    reference is 0.0489 (area) against 0.0813 with 1024, a noise of 0.40 that no bound row can absorb, so the
    `amplitude` row is not accepted at n = 64 and this gate is the one that asks for 256; at 256 the phase noise of the
    pattern is 0.079 (area) or 0.089 (point), the distance between the phases at n and at 1024 in the same command
    (`python3 -I -c "print(1-0.0489/0.0813, abs(-0.8002+0.8794), abs(-0.7622+0.8507))"` → `0.39852398523985244
    0.07919999999999994 0.08850000000000002`). The `phase` and `amplitude` noise terms do not include the difference
    between `ideal` and the device's re-rasterised reference: about 0.04 rad and 5 % at n = 256 in the stdlib model of
    review 27-r3, m1 (phase −0.7622 re-rasterised against −0.7990 `ideal`, amplitude 0.0853 against 0.0814, point
    layers). The thresholds are geometric means (ticket 20) with controls near 1.6 (phase) and 1.0 (amplitude), so
    device values up to about twice the record's still pass: in the same model the thresholds are 5.45 and 2.3 times the
    record's values
    (`python3 -I -c "print(round(abs(-0.7622+0.7990),4), round(1-0.0814/0.0853,4), round(0.365/0.067,2), round(0.434/0.189,2))"`
    → `0.0368 0.0457 5.45 2.3`). Every number of the record stays open until step 5 runs.
  - Each of the four records carries one more field, `reference_samples` = n.
  The command tries n = 64, then 256, takes the first for which every row of the four records is accepted
  (`margin_ok`), prints one line per row as ticket 20 does and a last line `REFERENCE_SAMPLES <n>`; when neither is
  accepted it prints the `MARGIN <gate> <row>` lines of n = 256 and exits 1. `ideal_1024` stands for the exact image: its
  own error is not measured here.
- `mirror HEADER SCENE` reads, in the text of a description header (`src/testbench/post_dof_scenes.h` of ticket 28 for
  `dof-occluders`, `src/testbench/post_dof_pane_scene.h` of ticket 26 for `dof-pane`; they do not exist when this ticket
  is written, ticket 29 runs the comparison), every `static constexpr` constant whose name is a key of
  `SCENES[SCENE]["constants"]` (a number, or several for a colour), prints `OK`, or exits 1 with one line `<name>` per
  constant that is missing or differs by more than 1e-6. `mirror_check(text, scene) -> list of names` is the function the
  test calls.

Radii the mirror test checks: `python3 -c "S=50.77543649044635; r=lambda z: 0.5*S*(1-3/z); print(r(2), r(6), r(5.99), r(2.5))"`
→ −12.693859122611588, 12.693859122611588, 12.672667371154807, −5.077543649044634; at pull step 0 (focus 2 m) the strips
have radius 0 and the panel 12.843 (table above).

## Steps
### Step 1 — Stubs and the twelve tests (red)
- **Do:** Write `tools/f17_keys/27.py` with `REFERENCE_SAMPLES = 256` and `KEYS = {}`. Write `tools/f17_dof_check.py` with
  `SCENES = {}` and every function as a stub: each `evaluate_*` returns `{"pass": False, "reason": "stub"}`;
  `scene_layers` returns `[]`; `mirror_check` returns `["stub"]`; `polygon_harmonic` returns `(0.0, 0.0)` and
  `phase_distance` returns `0.0`. Write `tools/test_f17_dof_check.py` with the twelve
  tests of the JSON block (same script convention as ticket 20: `FAIL <name>: <reason>` per failing test, a last line
  `OK` or `FAILED <n>`; every test asserts a count first) and `tests/f17/27.cmake` with two lines:
  `f17_add_python(27 numpy tools/test_f17_dof_check.py)` and
  `set_tests_properties(f17_27_python PROPERTIES TIMEOUT 1200)` (the helper of ticket 02 sets 300 s; the evaluator test
  of step 3 runs the full-resolution model six times, see there).
- **Red:** `{NPY} tools/test_f17_dof_check.py` ends with `FAILED 12` (0 keys instead of 31; every stub evaluator fails the
  model capture; the pentagon has amplitude 0; no layer; the stub names a constant; no record).
- **Green:** the red run above, recorded before step 2.
- **Stop if:** the run ends with a traceback (a test raises on a stub: make it assert on the count first).

### Step 2 — The keys
- **Do:** Write the table of Contracts into `KEYS` (the argv lists built from the fragments by list concatenation, the
  nine pull references by a loop). The tests: all 31 keys pass `validate_spec` of ticket 09a; the control names of each
  key are those of the table; each variant equals its key plus `--force-family apple9`; every key whose argv holds
  `--post-reference` has `--frames` = (F + 1) · N, `--capture-linear-frame` = `--frames` − 1,
  `--capture-linear-accumulate` = N, the signal `post-input`, no `--dof` and the output `linear`; `planned_bytes` of
  `dof-pull` and `dof-coc-temporal` are 447897600 and 796262400.
- **Green:** the run ends with `FAILED 7` (tests 1 to 5 of the JSON block pass).
- **Stop if:** `validate_spec` refuses a key for a reason other than a typing error of this ticket (quote the reason; do
  not add a field); in particular if it refuses a sequence key together with `--capture-linear-signal`.

### Step 3 — Evaluators
- **Do:** Write the fifteen evaluators, `chart_model`, `polygon_harmonic` and `phase_distance`.
  `test_27_evaluators_pass_on_the_model_and_fail_on_the_mutant` builds the chart
  with `fixture` and writes, with `write_pfm` of ticket 09d, the capture folders of the five chart keys from
  `ref.algorithm(…, storage="half")` (and the encoded radius for `dof-chart-coc`), once without a mutant and once with
  the control mutant of each key; each threshold in its `context` is the geometric mean of the metric of the two images,
  computed by the test: every evaluator passes on the first folder and fails on the second. The same test also writes,
  for `dof-chart-energy`, a third folder whose capture is the unmutated image with every row from `ref.ROI_ENERGY[3]`
  down multiplied by 2: `evaluate_chart_energy` passes on it (the rows below the region are not summed; an evaluator
  that sums the whole image fails it).
  **Time budget (review finding 27 M3).** The test runs the full-resolution model exactly six times: the unmutated
  half-storage image (one run, shared by the folders of `dof-chart`, `dof-chart-halo` and `dof-chart-energy`), the four
  mutated images (`dof-radius-half`, `dof-far-bleed`, `dof-near-bleed`, `dof-unnormalised`), and the exact model of
  `chart_model()`, computed once because it is cached. `dof-chart-coc` and `dof-chart-input` need no gather (a radius
  image and the chart colour). The ctest of this ticket allows 1200 s (step 1), so one run may take up to 120 s with
  room to spare; the test prints the seconds of each run.
  `test_27_polygon_harmonic_literals` checks the five literals of Contracts. The missing-threshold test
  uses an empty `thresholds`; the missing-capture test an empty folder and a capture that holds one `nan`. The cost test
  builds two report dicts by hand: five units of 0.1 ms p50 each with `gpu_allocations` 0 and the threshold row 1.0 →
  pass with the sum 0.5; the same without `Post DoF gather` → `dof absent`; with `gpu_allocations` 1 → fail.
- **Green:** the run ends with `FAILED 3`.
- **Stop if:** an evaluator needs a number that neither a threshold of Contracts nor a quoted command supplies (name the
  key and the number); one `ref.algorithm` run on the chart takes more than 120 s (report the six times: the model of
  ticket 20 is then not vectorised enough for this test, which is a finding for ticket 20, not a reason to shrink the
  chart or to skip a key).

### Step 4 — Scene mirrors
- **Do:** Write `SCENES` exactly as typed in Contracts, `scene_layers` from the geometry sentences below it, `mirror_check` and the
  subcommand `mirror`. The mirror test writes a header text that holds every constant of `SCENES["dof-occluders"]` in the
  form `static constexpr float Name = <value>f;` → `[]`; the same with `WallZ = -5.0f` → `["WallZ"]`; without the line of
  `StripAX` → `["StripAX"]`.
- **Green:** the run ends with `FAILED 1` (only the reference-samples test remains).
- **Stop if:** a constant of `SCENES` cannot be expressed as numbers on one `static constexpr` line (name it); or a
  projected number of the command under the geometry sentences is not reproduced by `scene_layers` (the first and last
  covered column or row of the surface differs by more than one pixel: name the surface).

### Step 5 — Rehearse DOF-2, DOF-3, DOF-6, DOF-9
- **Do:** Write `rehearse-scenes`, run `{NPY} tools/f17_dof_check.py rehearse-scenes --out .scratch/f17/rehearsal`, commit
  the four records unchanged, set `REFERENCE_SAMPLES` to the printed value, and quote the printed lines in the completion
  note. Then run `{NPY} tools/f17_check.py plan --owner 27` (ticket 09a; without `--owner` it lists every registered key).
- **Green:** the command exits 0 with one line per row and `REFERENCE_SAMPLES <n>`; `{NPY} tools/test_f17_dof_check.py`
  prints `OK` (12 tests); `plan` lists the 25 keys without a variant and exits 0.
- **Stop if:** the command prints `MARGIN <gate> <row>` (report the record; change neither the rule nor the model). For
  DOF-2 `regions` this is open item F12: approximation A1 of ticket 22 (a near strip narrower than its blur keeps an
  opaque core) is then as large as the effect of the control, and the gate needs another region or the design another
  composite, which is the planner's decision. For DOF-3 or DOF-2 `disc_px`: the validator on a uniform background has a
  margin of a factor 35 (Contracts), so a `MARGIN` line there means the region `highlight` of the layered model is not
  uniform behind the disc — print the smallest and largest luminance of its border for the step that fails. Also stop if the command runs longer than 30 minutes (report the time per
  image), or if the registry of ticket 02 refuses `tools/f17_keys/27.py` (quote its message).

## Done when
ctest `f17_27_python` passes (`{NPY} tools/test_f17_dof_check.py` → `OK`, 12 tests); `rehearse-scenes` → exit 0, four
records, `REFERENCE_SAMPLES` equal to their `reference_samples`; the `plan` mode of the common runner lists the keys
(writer, L1). No renderer process is started by the writer.

## Out of scope
Running the keys on the device and copying the thresholds into the gates (tickets 29 and 29b, ticket P07). The scene fixtures
themselves (tickets 26, 28) and the comparison of their description headers with `SCENES` (`mirror`, run by ticket 29
when the headers exist). The accumulation mechanism (ticket 09e). The Apple9 matrix (ticket 91 runs the `@apple9` keys). The chain-level
budget and the trust of the timing itself (ticket 93).

## Cold-read answer key
- Files touched: the eight files of `owns`.
- First red: the whole script against the stubs, `FAILED 12`; the first test is
  `test_27_every_key_is_accepted_by_validate_spec` (0 keys instead of 31).
- Who starts the renderer: `tools/f17_check.py` of ticket 09a; this module only evaluates folders.
- Where a threshold comes from: `context["thresholds"][<gate id>]`, generated from the gate objects of tickets 29 and 29b; no key
  and no evaluator holds one.
- What a reference is: one capture accumulated by the engine over the last N sub-frames of a run of (F + 1) · N frames.
- Why the focus pull is one run: `--lens-focus-script` moves the focus per frame and the stage has no history; the nine
  references are nine accumulated captures.
- Command that proves the ticket is written: the test file printing `OK`, then `rehearse-scenes` exiting 0.
- Stops: a traceback in the red run; `validate_spec` refusing a key; a number without a source; a constant that is not one
  line; a `MARGIN` line; a rehearsal longer than 30 minutes; the registry refusing the module.
