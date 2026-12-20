```json plan-ticket
{
 "id": "37",
 "title": "Motion blur runner: metrics, evaluators, the runner keys of MBL-1 to MBL-9, the analytic check of the shutter reference and the CPU rehearsal of the scene gates",
 "epic": "F17.3",
 "kind": "runner",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "09a",
   "why": "tools/f17_check.py defines the key format (gate, owner, argv, outputs, controls, cpu_controls, needs, numpy, timeout, sequence_frames, evaluate), the evaluator contract with context['thresholds'], the readers read_pfm, differing_pixels and read_report, validate_spec, planned_bytes and the modes plan, run and control that these keys are run with"
  },
  {
   "id": "30",
   "why": "the evaluators and the rehearsal call the numpy model (box_filter, blur_vector, sky_motion, stage, render with the far layer, accumulate) of tools/f17_reference_motion_blur.py"
  },
  {
   "id": "08d",
   "why": "evaluate_bars takes the motion-bars image from fixture('motion-bars', width, height) of tools/f17_fixtures.py (rule R4: no second fixture implementation)"
  },
  {
   "id": "03a",
   "why": "the key argv lists hold --post-scene, --post-fixture, --post-reference, --motion-blur, --debug-post-corrupt and the signal words post-motion-blur, post-blur-vector, post-before-motion-blur and post-input, which parse only once 03a has added them ({ARGS} of step 3)"
  },
  {
   "id": "02",
   "why": "tests/f17/37.cmake calls the helper f17_add_python of ticket 02 (ctest f17_37_python); tools/f17_keys/37.py is loaded by its registry"
  },
  {
   "id": "09c",
   "why": "step 4 runs the launch-argument checker {ARGS} on the output of plan --argv-json, the input format ticket 09c defines"
  },
  {
   "id": "09d",
   "why": "evaluate_reference_segment calls predicted_blur_px and validate_segment of tools/f17_accumulate.py: the analytic check of the shutter reference that decision D15 asks for and ticket 09e delegates to this ticket"
  },
  {
   "id": "35",
   "why": "the pixel positions the evaluators use (the marker of mb-object, the periodic camera of mb-camera, the picket grid) are the scene descriptions of ticket 35, pinned there by C++ tests"
  },
  {
   "id": "36",
   "why": "evaluate_pane measures the band around the two pane edges whose columns ticket 36 fixes and tests (567.53 and 728.11 at capture frame 3, on the front faces of pickets 6 and 8)"
  }
 ],
 "needs": [],
 "decisions": [
  "D09",
  "D10",
  "D15",
  "D20"
 ],
 "lane": "motion-blur",
 "owns": [
  "tools/f17_motion_blur_check.py",
  "tools/test_f17_motion_blur_check.py",
  "tools/f17_keys/37.py",
  "tests/f17/37.cmake"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/linear_capture.cpp",
   "find": "LOG_INFO(\"Linear HDR capture accumulated %llu frames ending at frame %llu\", static_cast<unsigned long long>(accumulated_),",
   "why": "the log line evaluate_reference requires in the log of a reference key: it proves that the capture is the mean of the n sub-frames ending at the stated frame"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "--capture-linear-accumulate requires --capture-linear and N <= --capture-linear-frame + 1 (the averaged frames end at the capture frame)",
   "why": "the existing rule that makes a reference key one accumulated capture ending at frame (F+1)*n-1"
  },
  {
   "file": "src/diagnostics/bench_report.cpp",
   "find": "\"  \\\"gpu_allocations\\\": %llu,\\n  \\\"cpu_heap_blocks_delta\\\": %lld,\\n\"",
   "why": "the report field evaluate_cost requires to be 0; the timed units are the objects of the report's passes list, each with name, passes and gpu_ms.p50"
  }
 ],
 "tests": [
  {
   "id": "test_37_error_ratio_of_a_half_blurred_step",
   "level": "L1",
   "mutant": "divide by the sum of |blurred - unblurred| instead of |unblurred - reference|: the 16-pixel step case gives 1.0 instead of 0.5"
  },
  {
   "id": "test_37_masks_from_a_vector_capture",
   "level": "L1",
   "mutant": "count a pixel as moving when its vector is non-zero (the exact test of the first draft): in the 4x2 case the floor-raised vectors (0.9995, 0) and the length 1 become moving, moving has 5 pixels instead of 2 and the occluder is empty instead of 1 pixel"
  },
  {
   "id": "test_37_differing_compares_bits",
   "level": "L1",
   "mutant": "compare the pixels with == instead of their float32 bits: 0.0 against -0.0 counts 0 differing pixels instead of 1"
  },
  {
   "id": "test_37_band_dilates_by_reach",
   "level": "L1",
   "mutant": "dilate by reach - 1: the band around one static pixel with reach 2 has 8 pixels instead of 24"
  },
  {
   "id": "test_37_sky_vector_error",
   "level": "L1",
   "mutant": "build the previous matrix with the same yaw as the current one: the model capture of the 4 degree case has an error of 1.09 pixels at the centre instead of 0"
  },
  {
   "id": "test_37_zeroed_and_moving_evaluators",
   "level": "L1",
   "mutant": "skip the vector count in evaluate_zeroed: a folder whose colour captures are equal but whose vector capture holds one non-zero vector passes instead of failing, and the evaluator control vector-injected is recorded with fails_gate false"
  },
  {
   "id": "test_37_missing_sibling_is_a_reason",
   "level": "L1",
   "mutant": "open the sibling capture without checking that it exists: the evaluator raises FileNotFoundError instead of returning pass false with the reason 'missing capture of motion-blur-object-input'"
  },
  {
   "id": "test_37_threshold_comes_from_the_context",
   "level": "L1",
   "mutant": "read the threshold from .scratch/f17/rehearsal/MBL-2.json when the context has none: evaluate_ratio passes with context['thresholds'] == {} instead of returning the reason 'gate MBL-2: no threshold value'"
  },
  {
   "id": "test_37_cost_sums_the_four_units",
   "level": "L1",
   "mutant": "return a cost of 0 when no unit holds a motion blur pass: the report without motion blur passes the gate with 0 ms instead of failing with the reason 'motion blur absent'"
  },
  {
   "id": "test_37_scaled_bars_divide_by_render_over_output",
   "level": "L1",
   "mutant": "compute the expected vector with renderToOutput (1, 1) (or output over render): the 1280x720 capture filled with blur_vector(motion, (0.75, 0.75), 0.5, 32) in float16 fails evaluate_scaled_vector instead of passing, and the capture filled with the vector of (1, 1) passes instead of failing; check only pixel (0, 0) (or the mean): the capture whose pixel (1279, 719) is (0, 0) passes instead of failing"
  },
  {
   "id": "test_37_disocclusion_measures_the_occluder_not_every_static_pixel",
   "level": "L1",
   "mutant": "use masks['static'] instead of masks['occluder'] in evaluate_disocclusion: in the 12x1 case the far static pixel 8, changed to 0.6 over the hull [0.2, 0.5] of its neighbourhood, makes the evaluator fail with 1 pixel outside the hull instead of passing with 0; or test differing(own, input, occluder) == 0 (the exact test of the first draft): the occluder edge pixel 2, legitimately mixed with its moving neighbour by the pixel-footprint term of the spread comparison, fails the correct case"
  },
  {
   "id": "test_37_pane_ratio_is_two_sided",
   "level": "L1",
   "mutant": "test ratio <= PANE_RATIO + T instead of |ratio - PANE_RATIO| <= T in evaluate_pane: the case whose band ratio is 0.0 (the pane blurred with its own motion) passes instead of failing"
  },
  {
   "id": "test_37_reference_segment_is_measured_on_the_marker_window",
   "level": "L1",
   "mutant": "pass background 0.0 instead of the largest border luminance to validate_segment: the 80x48 window of the test capture measures 56.567 pixels instead of 15.600 and the unmutated reference fails"
  },
  {
   "id": "test_37_coverage_of_the_cost_scene",
   "level": "L1",
   "mutant": "count the pixels whose blue channel (the neighbour maximum) is non-zero instead of above 1 + 2^-10: the 4x4 case with 8 pixels of B = 2, 4 of B = 0.999 (floor-raised static noise) and 4 of B = 0 gives 0.75 instead of 0.5"
  },
  {
   "id": "test_37_keys_validate",
   "level": "L1",
   "mutant": "append --force-family apple9 only to the main key and not to its needed keys: validate_spec refuses motion-blur-object-input@apple9 with 'argv lacks --force-family apple9'"
  },
  {
   "id": "test_37_reference_keys_are_one_accumulated_capture",
   "level": "L1",
   "mutant": "write --capture-linear-frame 3 in the reference keys: the capture frame is 3 instead of frames - 1 = 255 and the mean would cover sub-frames of group 0"
  },
  {
   "id": "test_37_key_module_loads_without_numpy",
   "level": "L1",
   "mutant": "import numpy at the top of tools/f17_motion_blur_check.py: the subprocess that sets sys.modules['numpy'] = None and loads tools/f17_keys/37.py exits 1 with ImportError instead of printing KEYS OK"
  },
  {
   "id": "test_37_rehearsal_record_has_the_six_fields",
   "level": "L1",
   "mutant": "write the threshold as value + noise (no control term): the record of the tiny object scene has a threshold below value + sqrt(noise * (control_value - value)) and the field check fails"
  },
  {
   "id": "test_37_same_command_counts_differing_pixels",
   "level": "L1",
   "mutant": "exit 0 whatever the count: two captures that differ in one pixel give exit 0 instead of 1 with the line DIFFERING 1"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One module holds every metric of the motion blur gates as a pure function, the evaluators that apply them to device
captures, the runner keys of gates MBL-1 to MBL-8 with their controls and `@apple9` variants, and the CPU rehearsal that
computes the thresholds of the scene gates. It also holds the three keys of the cost gate MBL-9 (ticket 38b) and the
analytic check of the shutter reference (decision D15): the reference of `mb-object` is accepted only when its marker is
a segment of the predicted length.

## Contracts
Runner contract: ticket 09a (conventions rules R4 and R7). A key has the fields `gate`, `owner`, `argv`, `outputs`,
`controls`, `cpu_controls`, `needs`, `numpy`, `timeout`, `sequence_frames`, `evaluate`, and **no threshold**; no key of this
module uses the output kind `sequence` (no gate here needs consecutive frames: a reference is one accumulated capture); `evaluate(context, name, spec, folder) -> {"pass", "reason",
"metrics", "controls"}`; a capture control is one more run with extra arguments (`apply_control`) whose evaluation must not
pass; `folder` is `OUT/<key>` or `OUT/<key>/control-<name>`; the captures of the keys listed in `needs` are read from
`context["out"] / <needed key> / "engine.pfm"`; the threshold of gate `G` is `context["thresholds"].get(G)`, the machine
value `threshold_value` of the gate object in ticket 38 (generated into `tools/f17_thresholds.json` by ticket 00b). An
evaluator that needs a threshold and finds none returns `{"pass": False, "reason": "gate <G>: no threshold value"}`; it
never reads a rehearsal record. Every key has `numpy: True`, so the runner is started with `{NPY}`; but the key module is
also loaded by `{PY} tools/f17_check.py plan`, an interpreter without numpy, and `tools/f17_keys/37.py` imports
`tools/f17_motion_blur_check.py` to name its evaluators. So **nothing that needs numpy is imported at module level**:
`numpy`, `f17_reference_motion_blur` (ticket 30), `f17_fixtures` (ticket 08d: "numpy is imported at module level") and
`f17_accumulate` (ticket 09d) are imported inside the functions that use them
(`test_37_key_module_loads_without_numpy`). Under `python -I` the script's folder is not on `sys.path`: both
`tools/f17_motion_blur_check.py` and `tools/test_f17_motion_blur_check.py` start with
`sys.path.insert(0, str(Path(__file__).resolve().parent))` (the pattern of `tools/test_f16_band.py`), so `f17_check`,
`f17_reference_motion_blur`, `f17_fixtures` and `f17_accumulate` import from `tools/`; the tests write their PFM captures
with `f17_accumulate.write_pfm` (ticket 09d). The constants `NEAR_PLANE`, `MOVING_MIN_PX`, `OCCLUDER_GAP_M`, `PANE_RATIO`,
`COVERAGE_MIN`, `FRAME` and `SUBFRAMES` are defined in `tools/f17_motion_blur_check.py` (with their values already in the
stub of step 1); `tools/f17_keys/37.py` imports `FRAME` and `SUBFRAMES` from it.

**Capture layouts** (RGB float32, top row first after `read_pfm`; every capture is 1280 × 720): the signals
`post-motion-blur` (23), `post-before-motion-blur` and `post-input` (21 while depth of field is off) hold pre-exposed
colour. The signal `post-blur-vector` (26) is the view `blur-vector` written by `motionBlurViewValue` of ticket 32:
(vector x, vector y, depth) per output pixel, the vector in output pixels, the depth reverse-Z with 0 for the sky. The
signal `post-blur-tiles` (27) is the view `blur-tiles` of the same function: (tile maximum x, tile maximum y, length of
the neighbour maximum); only the coverage key of the cost gate captures it, at 3840 × 2160.

**Metric functions** (`tools/f17_motion_blur_check.py`; arrays are float64 of shape (H, W, 3)):
1. `image(capture)`: `capture` is the (width, height, values) tuple that `f17_check.read_pfm(path)` returns (callers read
   the file first); the result is that capture as a float64 array (H, W, 3).
2. `masks(vector, near=NEAR_PLANE)` → with `L = hypot(R, G)` (the whole blur vector, output pixels) and the view distance
   `z = near / B` (metres; `NEAR_PLANE = 0.05`, the engine's): `{"sky": B == 0, "nonzero": (R != 0) | (G != 0),
   "moving": L > MOVING_MIN_PX, "static": (B > 0) & (L <= MOVING_MIN_PX), "occluder": static & (z <= min(z over moving
   & (B > 0)) − OCCLUDER_GAP_M)}`; `occluder` is all false when no pixel with B > 0 moves. Constants: `MOVING_MIN_PX =
   1 + 2^−10` and `OCCLUDER_GAP_M = 0.55`. Why: the stage raises every half-spread `l` below 0.5 px to `0.5 · l / (l + ε)`
   px, between 0 and 0.5 px (decision D09 as amended 2026-12-17, ticket 32 item 3), so geometry that does not move has a
   whole vector between 0 and 1 px long on the device (the float noise of `Motion pixels`, about 10^−4 px, is raised by
   the floor: 0.714 px for 10^−4 render px at shutter 0.5 and render size = output size, 0.961 px for 2^−10, 0 for exactly zero motion,
   `python3 -I -c "w=lambda m: (lambda q: q/(q+1e-5))(m*0.5*0.5); print([round(w(m),3) for m in (1e-4, 2**-10, 0.0)])"`
   → `[0.714, 0.961, 0.0]`; review 37-r3, m3), not exactly 0 unless the motion is; a
   length above 1 + 2^−10 (one unit in the last place of a half float above 1, the storage of signal 26) is motion. The
   exact `nonzero` mask serves only where the gate is 0 (MBL-5, MBL-6: then every vector is exactly 0). With
   `MOTION_BLUR_DEPTH_SCALE` = 1 per metre the depth weights of a sample 0.5 m or more behind the centre are exactly
   (1, 0) ([R122] slide 62, ticket 32 item 6); `OCCLUDER_GAP_M` adds 0.05 m for the half-float depth of the vector
   texture and the float32 division. So an occluder pixel takes a mover's sample only through its own half-spread, below
   0.5 px: with the pixel-footprint term `+ 1` of the spread comparison, from samples less than 1.5 px away, never from
   farther. A static pixel BEHIND the motion is not in the mask: a moving foreground spreads over it, which is the correct
   result (review finding 37-r1 B1: on `mb-disocclusion` about 35 picket pixels per row change beside the movers).
3. `differing(a, b, mask=None)` → the number of pixels (inside the mask) with at least one channel whose float32 bits differ.
   `outside_hull(out, input, mask)` → the number of pixels of the mask with at least one channel of `out` below the
   minimum or above the maximum of that channel of `input` over the pixel's 5 × 5 neighbourhood (clipped at the image
   border). For an occluder pixel the correct gather returns a convex combination of its own colour and of samples less
   than 1.5 + 2^−10 px away (previous item), all inside that neighbourhood; the RGBA16Float output of a convex
   combination of RGBA16Float values rounds into [minimum, maximum], so the count is exactly 0. Under the control
   `blur-depth` (the two depth weights swapped) a mover behind the pole is weighted by its own half-spread (about 5 px on
   `mb-disocclusion`) and its colour reaches pole pixels whose neighbourhood holds only pole colour. What part (a) does
   not catch (review 37-r3, m1): the neighbourhood reaches 2 px while a correct gather of an occluder pixel fetches only
   pixels at Chebyshev distance 1 (distance 2 only with a weight of at most 2^−11, from a half-spread of at most
   0.5 + 2^−11 px), so a gather whose reach into the occluder is one pixel too long (a leak of two columns) passes (a).
   Part (a) catches depth-ordering errors (`blur-depth`, reverse-Z units, `nearPlane` 0, a centre half-spread taken from
   the neighbour maximum: leaks of three columns or more), not a one-pixel footprint error; the fetch position
   `floor(p + 0.5 + o)` and the spread weight of the shared gather are held by the literals of ticket 32.
4. `nonzero_vectors(vector)` → the number of pixels of `masks(vector)["nonzero"]`; `moving_vectors(vector)` → the number
   of pixels of `masks(vector)["moving"]`.
5. `error_ratio(blurred, unblurred, reference, mask=None)` → `Σ|blurred − reference| / Σ|unblurred − reference|` over the
   mask and the three channels: the fraction of the unblurred error that remains (0 = the blur equals the ground truth, 1 =
   the blur removed nothing). `ValueError('no error to remove')` when the denominator is 0.
6. `band(mask, reach)` → the pixels outside `mask` whose Chebyshev distance to a pixel of `mask` is at most `reach`.
7. `box_error(out, box)` → the mean of `|out − box|` over pixels and channels (the metric of ticket 30's rehearsal).
8. `projection(fov_y_deg, aspect, near)` and `yaw_view(deg)` → 16 numbers, column-major: the reverse-Z infinite projection
   of ticket 30's export scene, and the view matrix of a camera at the origin with +Y up that looks along
   (sin ψ, 0, −cos ψ), the yaw convention of the scene `mb-cut` (ticket 35); `mat_mul(a, b)` → the 16 numbers of the
   column-major product `a · b`, `M[c·4 + r] = Σ_k a[k·4 + r] · b[c·4 + k]`;
   `sky_field(size, yaw_previous_deg, yaw_current_deg, fov_y_deg, shutter, max_radius, gate=1.0)` → the array
   (H, W, 3) whose (R, G) is `gate ·
   blur_vector(sky_motion((x + 0.5, y + 0.5), (W, H), current, previous), (1, 1), shutter, max_radius)` with
   `P = projection(fov_y_deg, W / H, NEAR_PLANE)` (the sky direction does not depend on `near`),
   `previous = mat_mul(P, yaw_view(yaw_previous_deg))`, `current = mat_mul(P, yaw_view(yaw_current_deg))`, and B = 0
   (what signal 26 holds where only sky is in view);
   `sky_vector_error(vector, yaw_step_deg, fov_y_deg, shutter, max_radius)` → the largest distance in pixels,
   over the pixels of `masks(vector)["sky"]`, between the captured (R, G) and `sky_field((W, H), 0, yaw_step_deg, …)`.
   Valid when the render size equals the output size and the camera only yaws at a constant rate (then the field is the
   same on every frame).
9. `pane_band(width, height)` → the mask of the pixels with `250·height/720 <= y < 470·height/720` whose centre
   `x + 0.5` is within `12·height/720` of one of the two pane-edge columns `width/2 + F·(−1.0625 ∓ 0.385 + 1.1) / 2.99`,
   `F = (height/2) / tan(30°)`: 567.53 and 728.11 at 1280 × 720 (columns 556 … 579 and 716 … 739), the columns ticket 36
   fixes and tests (pane centre −1.0625 m, half width 0.385 m, front face 2.99 m from a camera at x = −1.1 m on capture
   frame 3). There, behind each edge, is the lit front face of a bright picket (pickets 6 and 8, 7.75 m away), uniform
   over the band during the whole shutter interval with at least 5.6 px to its edges, so the declared remaining error is
   one number: `PANE_RATIO = 1 − 2.99/7.75` = 0.6141935483870967 (`transparentEdgeRatio(2.99, 7.75)` of ticket 36).
   `pane_deviation(blurred, unblurred, reference, mask=None)` → `|error_ratio(blurred, unblurred, reference, m) − PANE_RATIO|`
   with `m = mask` when given, else `pane_band(W, H)` of the arrays' size (the device evaluator passes no mask; the
   rehearsal passes the band of its 64-row strip).
10. `marker_window(width, height)` → `(x0, y0, w, h)` with `s = height/720`, `F = (height/2)/tan(30°)`,
   `x0 = int(width/2 + F·(−2.2)/4) − round(40·s)`, `y0 = int(height/2 − F·1.35/4) − round(23·s)`, `w = round(80·s)`,
   `h = round(48·s)`: the window around the marker of
   `mb-object` (ticket 35) on capture frame 3, (257, 126, 80, 48) at 1280 × 720, the size of the one capture it is applied to
   (`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(0.5*F*0.2/4, 640+F*(-2.2)/4, 360-F*1.35/4, int(640+F*(-2.2)/4)-40, int(360-F*1.35/4)-23)"`
   → `15.5884572681199 297.0539401013622 149.55582688038135 257 126`). The window holds the marker's whole segment
   (columns 286 … 308) and otherwise only sky: the pickets start at row 243 and the object at row 282.
   `SEGMENT_PX` = `predicted_blur_px((F·0.2/4, 0), (W, H), (W, H), 0.5)[2]` of ticket 09d = 15.588 pixels at 720 rows;
   `SEGMENT_TOLERANCE_PX = 0.5 · height/720`. Neither is a module constant: `evaluate_reference_segment` computes both
   from the capture's width and height, importing `f17_accumulate` inside the function.
11. `coverage(tiles)` → the fraction of the pixels of a signal-27 capture whose B channel (the length of the neighbour
   maximum) is above `MOVING_MIN_PX` = 1 + 2^−10: the part of the image where the gather certainly runs its loop instead of
   returning at the half-spread test `|v_N| / 2 <= 0.5 + 10^−5` of ticket 32 item 10 (static geometry has a neighbour
   maximum between 0 and 1 px on the device, item 2, so a count of non-zero B would be nearly the whole image).
   `COVERAGE_MIN = 0.42`.

**Evaluators** (each returns `metrics` with every number it computed, under the keys of the list after the table; a
missing needed capture gives
`{"pass": False, "reason": "missing capture of <needed key>"}`; `S(name, suffix)` is the needed key: `name` with `suffix`
inserted before an `@variant` ending; `T(gate)` = `context["thresholds"].get(gate)`, a number, with `gate =
spec["gate"]` (one evaluator serves several gates); an evaluator checks in this order and returns at the first failure:
the needed captures exist, the threshold exists (when it needs one), the size and finiteness (only in the evaluators
whose row below states them: `evaluate_scaled_vector`, `evaluate_vector_zero`, `evaluate_capture`, `evaluate_coverage`
and, through the test of `evaluate_capture`, the two reference evaluators; the others test neither, so the small test
captures of steps 2 and 3 reach their metric), then its metric. Reasons not named in this section: a missing own file
`missing <file name>` (`engine.pfm`, `report.json`, `log.txt`), a wrong size `size <w>x<h> against <W>x<H>`, non-finite
values `<n> non-finite values`, an empty sky mask `no sky in view`, a metric above its threshold `<metric> <value> above
<threshold>`, a missing accumulation line `no accumulation line`; the `ValueError('no error
to remove')` of `error_ratio` is caught by `evaluate_ratio`, `evaluate_pane` and `evaluate_disocclusion`, which then return
`{"pass": False, "reason": "no error to remove"}`; an evaluator control that changes one value changes pixel (0, 0)):

| evaluator | gate | captures | passes when |
|---|---|---|---|
| `evaluate_bars` | MBL-1 | own (signal 23) | `box_error(own, box_filter(color, v)) <= T("MBL-1")`, with `color` = `f17_fixtures.fixture("motion-bars", W, H)["color"]` at the capture size, unscaled (under `--post-fixture` the chain input is the fixture colour with exposure 1, ticket 08b) and `v` = `blur_vector(motion[0, 0], (1, 1), 0.5, 32)` = (11.99998, 3.99999) (the metric and the inputs of ticket 30's rehearsal) |
| `evaluate_scaled_vector` | MBL-1 | own (signal 26) | the capture has the size 1280 × 720 and at every pixel channels x and y are each within one float16 step (`numpy.spacing(numpy.float16(c))`) of the component `c` of `v = blur_vector(motion[0, 0], (0.75, 0.75), 0.5, 32)`, `motion` = `f17_fixtures.fixture("motion-bars", 960, 540)["motion"]` at the render size (1280 × 0.75, 720 × 0.75), the ratio being render size / output size (ticket 32, item 3). A kernel that passes `(1, 1)` writes the vector of `motion-blur-bars`, 3/4 of `v`; one that passes output / render writes 9/16 of `v`; both are red (review 34-r3, M1) |
| `evaluate_ratio` | MBL-2, MBL-3 | own (23), `S(-input)`, `S(-reference)` | `error_ratio(own, input, reference) <= T(gate)` over the whole image |
| `evaluate_pane` | MBL-8 | own (23), `S(-input)`, `S(-reference)` | `pane_deviation(own, input, reference) <= T("MBL-8")`: two-sided around `PANE_RATIO` = 0.6142, so a pane that is not blurred (ratio 1), blurred with half the vector (1 − 0.5·2.99/7.75 = 0.8071, the control `blur-scale`) or blurred with its own motion (ratio near 0: then the declared approximation would be false and the support sentence of ticket 36 wrong) is red |
| `evaluate_disocclusion` | MBL-4 | own, `S(-input)`, `S(-vector)` (26), `S(-reference)` | with `occluder = masks(vector)["occluder"]`: the mask is not empty (else reason `no occluder in view`), `outside_hull(own, input, occluder) == 0` (exact, item 3; recorded as `occluder_outside_hull` in `metrics`) and `error_ratio(own, input, reference, band(occluder, 16)) <= T("MBL-4")` |
| `evaluate_zeroed` | MBL-5 (key `motion-blur-cut`), MBL-6 | own, `S(-input)`, `S(-vector)` | `differing(own, input) == 0` and `nonzero_vectors(vector) == 0` (no threshold: both counts are exact). Evaluator controls, each recorded after checking that the same test fails on the changed data: `pixel-changed` (a copy of `own` with the first channel of one pixel replaced by `numpy.nextafter(numpy.float32(value), numpy.float32(numpy.inf))`, the next float32: `differing` compares float32 bits) and `vector-injected` (a copy of the vector capture with one vector set to (1, 0)) |
| `evaluate_vector_zero` | MBL-5 (key `motion-blur-cut-vector`) | own (26) | `nonzero_vectors(own) == 0`, the size is 1280 × 720 and every value is finite. Its capture control is `blur-stale`: on the control folder the same test runs on the control's own capture and must fail |
| `evaluate_moving` | MBL-5 (the keys `motion-blur-cut-before`, `-after`) | own (26) | `moving_vectors(own) > 0` (a vector longer than 1 + 2^−10 px: the floor-raised noise of static geometry does not count); it returns the evaluator control `{"all-zero": {"fails_gate": True}}` after checking that an all-zero array of the same shape fails the same test |
| `evaluate_sky` | MBL-7 | own (26) | the sky mask is not empty and `sky_vector_error(own, 2.0, 60.0, 0.5, 32.0) <= T("MBL-7")` |
| `evaluate_capture` | `-input` keys and the `-vector` keys of `disocclusion` and `paused` | own | the capture has the size 1280 × 720 and every value is finite; it returns the evaluator control `{"nan-injected": {"fails_gate": True}}` after checking that a copy with one NaN fails the same test |
| `evaluate_coverage` | MBL-9 (key `motion-blur-cost-coverage`) | own (27) | the capture has the size 3840 × 2160 and `coverage(own) >= COVERAGE_MIN`; evaluator control `all-zero` (an all-zero array of the same shape fails) |
| `evaluate_cost` | MBL-9 (key `motion-blur-cost`) | `folder / "report.json"` through `read_report` | with `units` = the objects of the report's `passes` list whose own `passes` list holds at least one of the four names `Post blur vector`, `Post blur tile max`, `Post blur neighbour max`, `Post motion blur`: `units` is not empty (else reason `motion blur absent`), no unit holds another pass name (else `unit <name> mixes motion blur with <pass>`: the time cannot be attributed), the four names are all covered (else `missing <pass>`), `cost_ms = Σ gpu_ms.p50 <= T("MBL-9")` and `report["gpu_allocations"] == 0` (third anchor) |
| `evaluate_cost_rises` | MBL-9 (key `motion-blur-cost-samples`) | own report and the report of `motion-blur-cost` | `gather_ms` = the `gpu_ms.p50` of the unit that holds `Post motion blur`, in each report: the 32-sample value is larger than the default one (12 samples, ticket 04). It proves that the per-pass timing resolves the gather; evaluator control `{"equal-reports": {"fails_gate": True}}` after checking that the report against itself fails |
| `evaluate_reference` | the `-reference` keys of `camera`, `spin`, `disocclusion`, `transparent` | own, `folder / "log.txt"` | the test of `evaluate_capture`, and a line of the log contains the text `Linear HDR capture accumulated 64 frames ending at frame 255` (first anchor; a substring test, since the engine prefixes every log line; 64 and 255 come from `SUBFRAMES` and `FRAME`); evaluator controls `nan-injected` and `no-accumulation-line` (the same test on an empty log text fails) |
| `evaluate_reference_segment` | `motion-blur-object-reference` | own, `folder / "log.txt"` | the two tests of `evaluate_reference`, and, with `window` = the pixels of `marker_window` and `background` = the largest `f17_accumulate.luminance` on the window's one-pixel border (the outermost ring of the window's own pixels): `f17_accumulate.validate_segment(window, SEGMENT_PX, SEGMENT_TOLERANCE_PX, background, subframes=64)["pass"]` and `abs(angle_deg) <= 2` (a `ValueError` of `moments`, no pixel brighter than the border, is the reason `no marker in the window`). Evaluator controls: the two of `evaluate_reference` and `double-length` (the same call with `2 · SEGMENT_PX` fails) |

Keys of `metrics` (numbers; `width`, `height` and `non_finite` (the count of non-finite values) wherever the size or
finiteness is tested): `evaluate_bars` `box_error`; `evaluate_scaled_vector` `expected_x`, `expected_y`, `pixels_off`
(pixels outside one float16 step); `evaluate_ratio` `error_ratio`; `evaluate_pane` `band_ratio` (the `error_ratio` over
the band) and `pane_deviation`; `evaluate_disocclusion` `occluder_pixels`, `occluder_outside_hull` and `band_ratio`;
`evaluate_zeroed` `differing` and `nonzero_vectors`; `evaluate_vector_zero` `nonzero_vectors`; `evaluate_moving`
`moving_vectors`; `evaluate_sky` `sky_pixels` and `sky_vector_error`; `evaluate_coverage` `coverage`; `evaluate_cost`
`cost_ms`, `gpu_allocations` and `units_ms` (a dict from the name of each summed unit to its `gpu_ms.p50`: the four unit
times ticket 38b copies); `evaluate_cost_rises` `gather_ms` (32
samples) and `gather_ms_default` (12 samples); `evaluate_reference` only the common three; `evaluate_reference_segment`
the common three, `background`, and the numbers of `validate_segment` under its own names: `length_px`, `angle_deg`,
`predicted_px`, `expected_px`, `error_px` (the four that ticket 38 reads are `length_px`, `expected_px`, `error_px`,
`angle_deg`).

On a control folder of a key the evaluator reads the control's own capture and the same needed captures of the main run
(which is why a control must change the capture the evaluator's failing term reads: review finding 37-r1 B2).

**What the segment check proves, and what it does not** (decision D15: tier B "validated itself against an analytic
case … a point in constant motion is a segment of the length D10 predicts"; ticket 09e, Contracts 4, names this ticket
as the caller). The marker moves 31.18 pixels per frame; with the shutter 0.5 its accumulated image is a segment of
15.588 pixels, measured from second moments with the sub-frame bias `segment_bias(64)` of ticket 09d. The check fails for
a reference whose shutter interval has another length (a full-frame shutter measures 31.2 pixels), whose group mixes
sub-frames of two groups, or whose sub-frames stand still (length 0). The marker is 6.24 pixels wide, not a point; an
isotropic footprint cancels in `measure_segment`, the raster of a square does not quite: along the motion the footprint
is averaged over 64 positions (variance `w²/12 + 1/12`), across it the square covers 6 or 7 whole rows, and the length
is off by −0.398 … +0.208 pixels over the sub-pixel phases of the marker (review finding 37-r2 m1: the first draft's
estimate −0.26 … +0.16 took the across-motion term as 6 or 7 whole rows and missed the coupling of the two raster
directions). Simulated with the standard library: the 64 sub-frame positions of a 6.235-pixel square moving 15.588 pixels,
pixel-centre coverage, the moments and the length formula of `measure_segment` of ticket 09d against the expected length
`15.588·sqrt(1 − 1/64²)`, at 40 × 40 sub-pixel phases and at the marker's own position on capture frame 3
(`python3 -I -c "import math,collections;F=360/math.tan(math.radians(30));w=F*0.04/4;L=0.5*F*0.2/4;n=64;E=L*math.sqrt(1-1/n**2);A=lambda cx,cy:[(p,c/n) for p,c in collections.Counter((x,y) for i in range(n) for x in range(int(cx-L-w),int(cx+L+w)+2) for y in range(int(cy-w)-2,int(cy+w)+2) if -w/2<=x+.5-cx-L*((i+.5)/n-.5)<w/2 and -w/2<=y+.5-cy<w/2).items()];M=lambda P,S,X,Y:math.sqrt(24*math.hypot((sum(v*((p[0]+.5-X)**2-(p[1]+.5-Y)**2) for p,v in P)/S)/2,sum(v*(p[0]+.5-X)*(p[1]+.5-Y) for p,v in P)/S));G=lambda P:M(P,sum(v for p,v in P),sum(v*(p[0]+.5) for p,v in P)/sum(v for p,v in P),sum(v*(p[1]+.5) for p,v in P)/sum(v for p,v in P))-E;e=[G(A(300+a/40,150+b/40)) for a in range(40) for b in range(40)];print(G(A(640-F*2.2/4,360-F*1.35/4)),min(e),max(e))"`
→ `-0.27772227298543584 -0.39766126752227926 0.20809039792401052`). The tolerance 0.5 pixel (3.2 % of the length,
fixed by tickets 09d and 09e) leaves 0.10 pixel above that bound; it is a constant of the check, not a gate threshold.
The wrong references it exists for are 15 pixels or more off (a full-frame shutter: 31.2; sub-frames standing still: 0). Not detected: a shift of the whole interval (the length does not change), and a lighting
term that lags behind the geometry (ticket 09e's declared open limit) unless it changes the marker's luminance
profile. MBL-2 to MBL-4 and MBL-8 are measured against references taken by the same mechanism in the same run of the
runner, so ticket 38 reads this key first.
A reference is the file `engine.pfm` of its key folder, **one accumulated capture written by the engine** (conventions
rule R4, decision D20): this module averages nothing and reads no sequence.

**Keys** (`tools/f17_keys/37.py`). `BASE` = `["--scene", "procedural", "--bench", "2", "--render-path", "visibility",
"--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections",
"off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720",
"--frames", "20", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync"]` (the argv
of gate MBL-S5 of ticket 35b with 20 frames). `SCENE(name)` = `["--fov-y", "60", "--post-scene", name]` (rules R5 and
R8: the field of view the scenes are authored for is stated by the key, like the resolution). `ON = ["--motion-blur",
"on"]`. `FRAME = 3`, `SUBFRAMES = 64`. Every key has `owner` "37", `numpy` true, `outputs` `["linear"]` unless its row says `["report"]`, and no `timeout`
field unless its row gives one (then the runner's default 300 s applies, ticket 09a; `motion-blur-cost-coverage` keeps it,
as ticket 38b counts). A control `C` is
the capture control `["--debug-post-corrupt", C]`.

| key | gate | argv after `BASE` | controls | `needs` | evaluator |
|---|---|---|---|---|---|
| `motion-blur-bars` | MBL-1 | `--post-fixture motion-bars` + `ON` + `--capture-linear-frame 8 --capture-linear-signal post-motion-blur` | `blur-scale` | — | `evaluate_bars` |
| `motion-blur-bars-scaled` | MBL-1 | `BASE` with `--upscaler temporal` in place of `--upscaler native`, then `--render-scale 0.75 --post-fixture motion-bars` + `ON` + `--capture-linear-frame 8 --capture-linear-signal post-blur-vector` (render 960 × 540 below output 1280 × 720: the only key whose vectors are converted from render to output pixels) | `blur-scale` | — | `evaluate_scaled_vector` |
| `motion-blur-F` for F = `object`, `camera` | MBL-2 | `SCENE(mb-F)` + `ON` + `--capture-linear-frame 3 --capture-linear-signal post-motion-blur` | `blur-scale` | `-input`, `-reference` | `evaluate_ratio` |
| `motion-blur-spin` | MBL-3 | as above with `mb-spin` | `blur-scale`, `blur-sign` | `-input`, `-reference` | `evaluate_ratio` |
| `motion-blur-disocclusion` | MBL-4 | as above with `mb-disocclusion` | `blur-depth` | `-input`, `-vector`, `-reference` | `evaluate_disocclusion` |
| `motion-blur-transparent` | MBL-8 | as above with `mb-transparent` | `blur-scale` | `-input`, `-reference` | `evaluate_pane` |
| `motion-blur-cut` | MBL-5 | `SCENE(mb-cut)` + `ON` + `--capture-linear-frame 12 --capture-linear-signal post-motion-blur` | none (`cpu_controls` true) | `-input`, `-vector` | `evaluate_zeroed` |
| `motion-blur-cut-vector` | MBL-5 | the argv of `motion-blur-cut` with the signal `post-blur-vector` | `blur-stale` | — | `evaluate_vector_zero` |
| `motion-blur-cut-before`, `motion-blur-cut-after` | MBL-5 | `SCENE(mb-cut)` + `ON` + `--capture-linear-frame 11` (before) or `13` (after) + `--capture-linear-signal post-blur-vector` | none (`cpu_controls` true) | — | `evaluate_moving` |
| `motion-blur-paused` | MBL-6 | `BASE` with `--upscaler temporal` in place of `--upscaler native` (the parser refuses `--settled-reference` without temporal upscaling): `SCENE(mb-paused)` + `ON` + `--settled-reference 16 --capture-linear-frame 2 --capture-linear-signal post-motion-blur` | `blur-stale` (`cpu_controls` true as well) | `-input`, `-vector` | `evaluate_zeroed` |
| `motion-blur-sky` | MBL-7 | `SCENE(mb-cut)` + `ON` + `--capture-linear-frame 8 --capture-linear-signal post-blur-vector` | `blur-sky` | — | `evaluate_sky` |
| `motion-blur-cost` | MBL-9 | `BASE` with `--frames 300`, `--warmup 120` and `--resolution 3840x2160` in place of the three values, then `SCENE(mb-camera)` + `ON` + `--gpu-timing-serial`; `outputs` `["report"]`; `timeout` 900 | `motion-blur-off`: `["--motion-blur", "off"]` (no unit exists: the evaluator fails with `motion blur absent`, never with a cost of 0 ms that passes) | — | `evaluate_cost` |
| `motion-blur-cost-samples` | MBL-9 | the argv of `motion-blur-cost` + `--motion-blur-samples 32`; `outputs` `["report"]`; `timeout` 900 | none (`cpu_controls` true) | `motion-blur-cost` | `evaluate_cost_rises` |
| `motion-blur-cost-coverage` | MBL-9 | `BASE` with `--frames 201` and `--resolution 3840x2160` in place of the two values, then `SCENE(mb-camera)` + `ON` + `--capture-linear-frame 200 --capture-linear-signal post-blur-tiles` | none (`cpu_controls` true) | — | `evaluate_coverage` |
| `<key>-input` for `object`, `camera`, `spin`, `disocclusion`, `transparent`, `cut`, `paused` | the gate of `<key>` | the argv of `<key>` with the signal `post-before-motion-blur` (ticket 03a resolves it to the signal before the stage; no runner derives that rule) | none (`cpu_controls` true) | — | `evaluate_capture` |
| `<key>-vector` for `disocclusion`, `paused` | the gate of `<key>` | the argv of `<key>` with the signal `post-blur-vector` | none (`cpu_controls` true) | — | `evaluate_capture` |
| `<key>-reference` for `object`, `camera`, `spin`, `disocclusion`, `transparent` | the gate of `<key>` | `BASE` with `--frames 256` in place of `--frames 20`, then `SCENE(...)` + `--motion-blur-shutter 0.5 --post-reference shutter:64 --capture-linear-frame 255 --capture-linear-accumulate 64 --capture-linear-signal post-input`; `timeout` 900 | none (`cpu_controls` true) | — | `evaluate_reference_segment` for `object`, `evaluate_reference` for the other four |

**Why `blur-stale` is a control of the vector key on the cut frame, and of the colour key on the paused frame** (review
finding 37-r1 B2, verified in the sources). On the cut frame the history is reset, so the resolve writes zero motion for
all geometry (`shaders/visibility_resolve.metal`: the velocity is computed only `if (temporal.historyValid)`); forcing
the gate changes no geometry vector. Only the sky vector, recomputed from the two matrices, becomes non-zero: the
previous matrix is still the one before the cut (`PostProcessor::prepareFrame` copies `state.previousViewProjection`
also on a reset; `HistoryRegistry::begin` only invalidates), a turn of 92° from yaw 24° to 116°, so the sky pixels less
than 90° from the previous view axis get a vector clamped to the length `2R` = 64 pixels (decision D09 as amended: `R` is
the half-spread). But the sky of every key of this lane is one
constant colour (`BASE` has `--reflections off`; atmosphere, fog and clouds are off by default), and a gather over equal
colours returns the same bits: under the control the colour capture (signal 23) does not change. So the control is
read where it shows, in signal 26 (`motion-blur-cut-vector`, `nonzero_vectors(own) == 0`), and the colour key keeps
its two exact counts with evaluator controls. On the held frame 2 of `mb-paused` the history is valid and the camera
has moved 0.02 m: the resolve writes non-zero motion, the forced gate blurs the near row by 2.19 pixels and the
pickets by about 1 pixel (front faces at 2.85 and 7.75 m: `python3 -c "import math;F=360/math.tan(math.radians(30));print(0.5*F*0.02/2.85, 0.5*F*0.02/7.75)"` →
`2.1878536516659506 0.8045655364190916`, the pickets' half-spread 0.40 raised to 0.5 by the floor), and the colour capture changes: there `blur-stale` is a capture control of the colour key.

Frame arithmetic of the reference keys (open items M3 and E11; ticket 09e, restated in ticket 35b): presented frame `P` of
a reference run is sub-frame `P mod n` of group `P div n`, and group `k` is centred on the scene time of ordinary frame
`k`. The reference of ordinary frame `FRAME` with `n = SUBFRAMES` is therefore the mean of the presented frames
`FRAME·n … (FRAME+1)·n − 1`: `--frames (FRAME+1)·n`, `--capture-linear-frame (FRAME+1)·n − 1`,
`--capture-linear-accumulate n`. The module computes the three numbers from the two constants
(`python3 -c "F,n=3,64;print((F+1)*n, (F+1)*n-1, n)"` → `256 255 64`) and types none of them; the log line of
`evaluate_reference` and of `evaluate_reference_segment` is built from the same constants.

The frames 3, 12, 11, 13, 8, 2 and 200 are 0-based capture frames (the linear capture compares its frame argument with the
frame index, which starts at 0: `MetalContext::frameIndex_`): frame 12 is the cut frame of ticket 35, frames 11 and 13 are
its neighbours, on which the pan must give non-zero vectors (together the three keys show on the device that the vector
is zeroed on the cut frame and only there); frame 2 of the paused key is a held frame (2 is not a multiple of 16), on
which the scene step is 0 and the history is valid; frame 8 is before the cut. At frame 3 every scene is in view
(`python3 -c "import math;F=360/math.tan(math.radians(30));t=4/60;print(-3+12*t, 640+F*(-3+12*t)/4, F*0.5/4, -1.5+6*t)"`
→ `-2.2 297.0539401013622 77.9422863405995 -1.1`: the object box is centred at pixel 297 with a half width of 78 pixels;
the camera of `mb-camera` is at x = −1.1 m). The timeout 900 s of a reference key is three times the runner's default for
a run of 256 frames; `open:the wall time of one reference key, read after the first run of ticket 38 step 4 from the field
elapsed_seconds of build/f17-check/MBL-2/motion-blur-object-reference/log.txt.status.json (written by run_checked beside
the key's log; results.json holds no wall time); a reference key that reaches the 900 s timeout fails its capture (exit 6)
and the bound comes back to this ticket`.

**`blur-sign` (open item M12).** It is the second control of `motion-blur-spin`: at capture frame 3 the bar of `mb-spin`
is at `4π · (4/60)` rad = 48° (`python3 -c "import math;print(math.degrees(4*math.pi*4/60))"` → `48.0`), so the blur vector
of its tip is diagonal, with components of magnitude 12.11 and 10.90 output pixels
(`python3 -c "import math;r=360/math.tan(math.radians(30))/4;c=2*r*math.sin(math.radians(6));a=math.radians(138);print(0.5*c*math.cos(a), 0.5*c*math.sin(a))"`
→ `-12.10908033893244 10.903064909902234`), and negating its y component turns it by 84°: the gather then runs across the
bar instead of along its path. That this makes `error_ratio` exceed the threshold is rehearsed on the CPU with the layered
scene `diagonal` below, and the device control must fail like any other. Where the motion is horizontal (`mb-object`,
`mb-camera`, `mb-disocclusion`, `mb-transparent`) `blur-sign` changes nothing and is no control.

**The cost keys** run `mb-camera` at 3840 × 2160 for 420 frames (120 of warm-up, 300 measured). The camera path of
`mb-camera` is periodic (ticket 35: −1.5 m to +1.5 m and back, once per second, 0.1 m per frame on every frame), so the
scene is in view on every measured frame (review finding 37-r1 M1: with the earlier unbounded path the near row left the
view at frame 67 and the pickets at frame 179). The scene is defined in metres and degrees, so its image speeds scale
with the height: the near row's front face (2.85 m, ticket 35) moves 65.64 pixels per frame, a blur vector of 32.82
pixels, a half-spread of 16.41 under the maximum radius `R` = 32 (the vector is clamped only above `2R` = 64; review
finding 37-r2 m2)
(`python3 -c "import math;f=1080/math.tan(math.radians(30));print(f*0.1/2.85, 0.5*f*0.1/2.85, 0.25*f*0.1/2.85)"` →
`65.63560954997853 32.81780477498926 16.40890238749463`), on every frame; at least four of the five boxes of the near row are in view on every frame (the half width of the view
at 3 m is 3.08 m: `python3 -c "import math;print(3*(16/9)*math.tan(math.radians(30)))"` → `3.0792014356780033`; at an end
of the path the box at the far end of the row is 3.5 m to the side, the other four at most 2.5 m). **Fraction of the image whose neighbour maximum is longer than 1 + 2^−10 pixels:** the ground alone covers every image row below row
1236 over the full width for every camera position of the path, and its blur vector there is at least 5.19 pixels
(`python3 -I -c "import math;t=math.tan(math.radians(30));F=1080/t;d=(20-1.5)/((16/9)*t);r=1080+F*1.5/d;print(d, r, (2160-r)/2160, 0.5*F*0.1/d)"`
→ `18.024153716263633 1235.6756756756756 0.42792792792792794 5.1891891891891895`: up to 18.02 m the ground, 20 m wide on
each side, fills the row; that distance is row 1235.7; 5.19 pixels is far above 1 + 2^−10): at least 42.79 % of the pixels, before the pickets, the near row
and the one-tile border that the neighbour maximum adds. `COVERAGE_MIN = 0.42` is that bound rounded down, and the key
`motion-blur-cost-coverage` measures the fraction on frame 200 of the same scene, options and resolution (scene time
201/60 s, camera x = 0.6 m: `python3 -c "print(-1.5+6*(201/60-3))"` → `0.6000000000000005`); the measured value is
recorded as `coverage` in the key's `result.metrics` of `results.json` and copied into the cost table of ticket 38b (`.scratch/f17/rehearsal/MBL-9.md`). The preset rows of the chain budget (temporal
reconstruction, decision D17) are measured by ticket 93 with the presets of ticket 03c, not here.

**Variants.** After the table the module adds, for every key `K` with spec `s` other than the three keys of gate MBL-9
(a time under forced Apple9 capabilities on this device is not an M3 measurement and no gate reads it), the key
`K@apple9` with
`argv = s["argv"] + ["--force-family", "apple9"]`, `needs` = the needed keys with `@apple9` appended, and the same other
fields (ticket 91 runs them, gate CHN-6).

**Bytes each key writes (open item M11).** A run at 1280 × 720 writes one linear capture of 11059200 bytes of payload
(`planned_bytes` of ticket 09a: `runs · 1 · width · height · 12` with `runs` = 1 + the number of capture controls); a
reference is one such file whatever its sub-frame count. Per key: 22118400 for a key with one capture control, 33177600
for `motion-blur-spin`, 11059200 for every key without one (`motion-blur-cut`, every `-input`, `-reference`, `-before`
and `-after` key, the `-vector` keys of `disocclusion` and `paused`); `motion-blur-cost-coverage` writes one
3840 × 2160 capture, 99532800 bytes; the two report keys write no capture. The 27 capture keys at 1280 × 720 make 38
runs, 420249600 bytes
(`python3 -c "r=(8*2+3+1)+7+4+2+5;print(r, r*1280*720*12, 3840*2160*12, r*1280*720*12+3840*2160*12)"` →
`38 420249600 99532800 519782400`: 8 keys with one control, `spin` with two, `cut` with none; 7 `-input` keys; the
three `-vector` keys, 4 runs with the control of `cut`; `-before` and `-after`; 5 references). What `{PY} tools/f17_check.py
plan --owner 37` prints as `TOTAL BYTES` depends on the selection (ticket 09a: without `--variant`, the keys whose name
holds no `@`): **519782400** for the keys of this module without `--variant` (the 38 runs and the coverage capture), **420249600**
with `--variant apple9` (the variants of the 27 keys; gate MBL-9 has none). No command prints the sum of the two
selections (940032000 bytes, 0.88 GiB: `python3 -c "print(519782400+420249600, (519782400+420249600)/2**30)"` →
`940032000 0.8754730224609375`), which is what ticket 95 adds to the battery's disk need. The test asserts the per-key
values, not a total.

**Gate commands** (written in ticket 38, restated so that the keys and the gates agree): a gate runs
`["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/<gate>", "--only", <key>, …,
"--wait-lock"]` (`{NPY}`: every key has `numpy` true; the runner takes the GPU lock itself and the command is never wrapped
in a lock tool, rule R7) and its control is `["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/<gate>",
"--key", <key>, "--control", <name>]`, which exits 1 with `CONTROL FAILS <key> <name>`. This module adds no command of its
own for either.

**Command `same A.pfm B.pfm`** (`tools/f17_motion_blur_check.py same …`): prints `DIFFERING <n>` with `n = differing(A, B)`
and exits 0 when `n == 0`, else 1 (exit 2 with `SIZE <w>x<h> against <w>x<h>` when the sizes differ). Every line of
`same` and `rehearse` (`DIFFERING`, `SIZE`, the gate lines and the stop lines) goes to stdout, as ticket 30's command does;
`main` parses with `argparse` (subcommands `rehearse` with `--out` and `--gate` among MBL-2 … MBL-8 as `choices`, and
`same`), whose own usage errors are exit 2 on stderr. Ticket 38 uses it to
check that two runs of one key give the same bits before it trusts the gates that compare captures of different runs
(part (a) of MBL-4 and the first count of MBL-5 and MBL-6).

**Rehearsal of the scene gates** (`rehearse --out DIR [--gate ID]`, method rule M2; CPU only). Each gate is evaluated on a
layered scene of ticket 30 whose image speeds are those of ticket 35 (1280 × 64 strips, shutter 0.5, radius 32, 12 samples,
frames 0 to 15, `near = 1` so that a depth is `1 / distance` in metres; `F = 360 / tan(30°)` pixels): `object`: a 156 × 32 rectangle moving at `F·0.2/4` over a static striped
background; `camera`: the background at `F·0.1/8` and a 62 × 48 rectangle at `F·0.1/3`. Depths and colours of these
two scenes and of `diagonal` (review 37-r3, m4), from the device scenes of ticket 35 (default camera at z = 4, pickets at
z = −4): `background_depth` 1/8 (the pickets at 8 m); the `object` rectangle has depth 1/4 (the object at 4 m) and colour
(1, 0.3, 0.1), the `camera` rectangle depth 1/3 (the near row at 3 m) and colour (0.2, 0.5, 0.9), the `diagonal`
rectangle depth 1/4 (the spinning box at 4 m) and colour (1, 0.9, 0.2): the base colours of ticket 35's table, unlit,
as the stripes are the pickets' base colours; `disocclusion`, three layers
like the device scene: `object` = a static 42 × 64 rectangle (the pole: velocity (0, 0), depth 1/3), `background` = the
moving layer (the movers: velocity `F·(10/60)/5` = 20.78 pixels per frame, depth 1/5, colour 1.0) with
`background_mask` true on bars 62 pixels wide every 125 pixels, and `far` = the static layer seen between the bars (the
pickets and the sky behind the movers: colour 0.25, depth 1/8), the option ticket 30 adds for this scene
(`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(F*0.5/5, F*1/5, F*(10/60)/5, 0.5*F*(10/60)/5)"` →
`62.3538290724796 124.7076581449592 20.78460969082653 10.392304845413266`; depths are reverse-Z values `1/distance`
with `near = 1`: the pole is at 3 m and the movers at 5 m, so `3 <= 5 − OCCLUDER_GAP_M` and the rectangle is in the mask
`masks(vector, near=1)["occluder"]`); `transparent`, the device geometry of ticket 36 seen along one image row (review findings 36-r2 B1 and 37-r2 M1):
`background` = the front faces of the pickets, 7.75 m away (depth 1/7.75), moving at `F·0.1/7.75` = 8.0457 pixels per
frame, with `background_mask` true on the front faces only — face `i` (x = −8 + i m) spans the columns
`640 + F·(x − 0.25 + 1.1)/7.75 … 640 + F·(x + 0.25 + 1.1)/7.75` at `tau = 0`, 40.23 pixels wide every 80.46, colour 0.9
for even `i` and 0.1 for odd `i`; `far` = colour 0.5 at depth 0.001 (what is seen between the pickets, static under the
translation); `pane` = colour (0.2, 0.8, 0.9), alpha 0.5, velocity `F·0.1/2.99` = 20.854 pixels per frame, over the
columns 567.53 … 728.11 (the columns of the pane's two edges at `tau = 0`, ticket 36, on the front-face centres of
pickets 6 and 8) and all 64 rows. The band of the metric is the columns 556 … 579 and 716 … 739 of every row, the columns of
`pane_band` (`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(F*0.1/7.75, F*0.1/2.99, F/7.75, F*0.5/7.75, 640+F*(-1.0625-0.385+1.1)/2.99, 640+F*(-1.0625+0.385+1.1)/2.99)"`
→ `8.045655364190916 20.854123435611903 80.45655364190915 40.22827682095458 567.5319210612487 728.1086715154603`).
The side faces of the pickets are left out: on the device they are at least 5.6 pixels outside the band (ticket 36),
beyond the reach of the gather of a band pixel (half the neighbour maximum, at most 2.6 pixels, plus the pixel footprint);
sizes of the other scenes by
`python3 -c "import math;f=360/math.tan(math.radians(30));print(f*1.0/4, f*0.3/3, f*0.2/3, f*1.5/3)"`
→ `155.884572681199 62.35382907247959 41.56921938165306 311.769145362398`, rounded to whole pixels; `diagonal` (256 × 256):
a 64 × 64 rectangle moving at (−24.218, 21.806) pixels per frame, the tip velocity of `mb-spin` at frame 3 (twice the blur
vector above), over the static striped background. The striped background has a period of 78 pixels, bright (0.9)
stripes 39 pixels wide and dark (0.1) ones between them
(the pickets: `python3 -c "import math;print(360/math.tan(math.radians(30))/8)"` → `77.9422863405995`).
**Placement** (every scene has the margin `M` = 8, more than the largest shift of a background over the shutter interval,
`python3 -c "print(20.854123435611903*0.25)"` → `5.213530858902976`; a velocity is positive to the right, as in ticket 30;
a rect is `(x0, y0, x1, y1)`, half-open). Stripes: the background array column `c` shows the image column `x = c − M`,
colour (0.9, 0.9, 0.9) when `x % 78 < 39` (Python `%`: the margin continues the pattern), else (0.1, 0.1, 0.1).
`object`: rect (219, 16, 375, 48) (centred on column 297, the device object at frame 3), velocity (F·0.2/4, 0) (the
object moves right), background velocity (0, 0). `camera`: rect (609, 8, 671, 56), velocity (−F·0.1/3, 0), background
velocity (−F·0.1/8, 0) (the camera moves right, the image moves left). `diagonal`: rect (96, 96, 160, 160), velocity
(−24.21816067786488, 21.806129819804468) (twice the blur vector of the `blur-sign` paragraph), background velocity (0, 0).
`disocclusion`: pole rect (619, 0, 661, 64) (centred on column 640: the pole at x = 0 in front of the default camera),
pole colour (0.1, 0.6, 0.2) (ticket 35), movers' velocity (F·(10/60)/5, 0) (ticket 35: translation −6 + i + 10t, to the
right), background colour (1, 1, 1), `background_mask` true at array column `c` when `(c − M) % 125 < 62`.
`transparent`: background velocity (−F·0.1/7.75, 0), pane velocity (−F·0.1/2.99, 0) and pane rect
(567.5319210612487, 0, 728.1086715154603, 64) (the camera moves right); `background_mask` true at array column `c` when
the centre `c − M + 0.5` lies in `[a_i, b_i)`, the column span of face `i` = 0 … 16 above (the 17 pickets of ticket 35),
and the background colour of that column 0.9 for even `i` and 0.1 for odd `i` (0 elsewhere, where the far layer shows).
The metric of MBL-8 uses the strip band `numpy.repeat(pane_band(1280, 720)[250:251], 64, axis=0)`: row 250 of the device
band (columns 556 … 579 and 716 … 739) on each of the 64 rows. `rehearsal_scenes()` returns the five scenes as a dict
keyed by name. A colour given as one number `c` in this section is (c, c, c).

`rehearse(out_dir, gate=None, scenes=None)` → `(records, stops)`: it creates `out_dir` when missing and evaluates the
gates MBL-2 … MBL-8 in that order (only `gate` when given); for each gate it prints its lines and writes
`out_dir/<gate>.json` before the next gate; `records` maps each gate to its record and `stops` lists, in gate order, the
stop lines below that apply. `scenes` (a keyword of the tests) replaces `rehearsal_scenes()`: a gate then runs on the
scenes of its list that the dict holds (MBL-2 on `object` alone when only `object` is given), and a gate with a scene
list (all but MBL-5 and MBL-7) none of whose scenes the dict holds is skipped: it writes no record, prints nothing and
is absent from `records`. `main(["rehearse", "--out", DIR] + (["--gate",
ID] if any))` calls it, prints the lines of `stops` and returns 1 when `stops` is not empty, else 0: every record is
written and every line printed before the exit 1 (the rule of ticket 30; a record of a run that exits 1 is not committed,
ticket 38 step 1).

For each gate and frame k (frame `k` changes only the `frame` argument of `stage`, its jitter: the scene is rendered at
`tau = 0` for every `k`): `v_k` = the metric of the unmutated model with exact storage, `h_k` with half storage, `m_k`
with each control of the gate's key and half storage; in `h_k` and `m_k` the unblurred input of the metric is the stage's
colour rounded to float16 (ticket 30 item 7 rounds it on entry), elsewhere it is exact, and the reference is float64
everywhere; `s` = the mean over the frames of the metric with exact storage when every motion that is exactly (0, 0)
gets (2^−10, 0) render pixels before `stage` (what static geometry carries on the device: float noise that the floor of
decision D09 raises to a half-spread between 0 and 0.5 px, 0.48 px for 2^−10 (ticket 32 item 3), so the pixel-footprint term of the spread comparison mixes
neighbouring static pixels wherever the gather runs); the reference is `accumulate(scene, 256, 0.5)`, and `r` = (the mean
over the frames of the exact-storage metric against `accumulate(scene, 64, 0.5)`) − `value`, one number. MBL-5, MBL-6 and
MBL-7 compare no reference: `r` = 0. Each record `DIR/<gate>.json` has exactly the six keys of conventions
rule R4:

| key | content |
|---|---|
| `gate` | the gate id |
| `command` | the string `{NPY} tools/f17_motion_blur_check.py rehearse --out <DIR>` with `<DIR>` as given, followed by ` --gate <ID>` when a gate is given (the placeholder form of tickets 10, 20, 30 and 40), whoever calls `rehearse` |
| `value` | the mean of `v_k` |
| `control_value` | the smallest `m_k` over the frames and over the controls of the gate's key (the control nearest to passing) |
| `noise` | `max(max_k |h_k − value|, |r|, |s − value|, 2^−24)` |
| `threshold` | `value + sqrt(noise · (control_value − value))` |

and `rehearse` prints, per gate and scene, `<gate> <scene> <metric> value <v> noise <n> control <name> <c> margin <m>
threshold <t>` with `margin = (control_value − value) / noise`, each number `repr(float(x))` (counts too: the six
fields of a record are float64 in the JSON as well, `0.0` for a zero count), `<scene>` the
layered scene or `sky` (MBL-5, MBL-7), `<metric>` the name the gate's item below gives (`error_ratio`, `band_ratio` for
MBL-4, `nonzero_vectors`, `differing`, `sky_vector_error`, `pane_deviation`) and `<name>` the control that gave
`control_value`; then, for each scene of a gate with a reference (MBL-2, MBL-3, MBL-4, MBL-8),
`<gate> <scene> reference 64 against 256: |r| = <repr>`. Its stop lines are `<gate>: margin below 9`,
`<gate>: 64 sub-frames are not enough` (when `|r| > sqrt(noise · (control_value − value)) / 3`; the reference keys then
need a larger `SUBFRAMES`, a change of one constant), both tested on the recorded scene, and the gate lines below. Per
gate, the scene lines come first, then the reference lines, then the extra lines; `main` prints the lines of `stops`
after all gates, in gate order and, within a gate, margin before sub-frames before the gate's own lines. The two MBL-3
numbers are typed constants of the module (ticket 35 computes the first), printed as they are. The
extra lines of the gate items have these forms, with numbers as above: `MBL-3 arc error 1.0667084546134127 sample
spacing 1.357864569125047`; per frame `k` and variant (`plain`, or `noise` for the variant of `s`)
`MBL-4 frame <k> <variant> outside_hull <n> blur-depth <n> static changed <n>`; `MBL-8 band ratio <r> declared
0.6141935483870967`, `MBL-8 not blurred deviation <d>` and `MBL-8 own motion deviation <d>`. Per gate:
- MBL-2: `error_ratio` on `object` and on `camera`, control `blur-scale`; the record is that of the scene with the larger
  threshold, and the other scene is printed.
- MBL-3: `error_ratio` on `diagonal`, controls `blur-scale` and `blur-sign`. The command also prints the two numbers that
  bound what the layered scene cannot show, the arc of the real spin: the arc error 1.0667084546134127 pixels of ticket 35
  and the sample spacing of the spin scene (`python3 -c "print(16.294374829500565/12)"` → `1.357864569125047` pixels): the
  linear vector is wrong by less than one sample spacing.
- MBL-4: the band ratio `error_ratio(…, band(occluder, 16))` on `disocclusion`, control `blur-depth`, the masks taken from
  the model's own vector array, `numpy.dstack((v[..., 0], v[..., 1], d))` of the `vector` v and `depth` d returned by
  the same `stage` call (the layout of signal 26, from `render(scene, 0)`), as the device evaluator takes them from
  signal 26. The command also checks, on every frame and also on the variant of `s`, both with half storage (out and input
  rounded to float16 as on the device, where the RGBA16Float argument of item 3 makes the hull count exact), that `outside_hull(out, input,
  occluder)` is 0 without the control and above 0 with it, and that `differing(out, input, static)` is ABOVE 0 without the
  control (the moving bars spread over the far layer: the count the first draft of this gate wrongly required to be 0); it
  exits 1 with `MBL-4: occluder left its hull`, `MBL-4: blur-depth keeps the occluder in its hull` or
  `MBL-4: the far layer is unchanged, the scene has no static background behind the motion` otherwise. What MBL-4 does
  not see (review 37-r3, m2): a filter that over-blurs static pixels whose static neighbours have the same depth (for
  example a static pixel given the half-spread `|v_N| / 2`) changes nothing either part measures on `mb-disocclusion`:
  part (a) leaves out the static pixels behind the motion by construction, and the band of 16 px around the pole holds
  movers, sky and ground, uniform along the blur direction (picket 8 lies behind the pole; the rehearsal's far layer is
  one colour). The only gate that can see such a filter is MBL-2, the whole-image `error_ratio` on `mb-object` over its
  static striped background; no rehearsal control measures by how much (a candidate control, not part of this ticket).
- MBL-5: exactly what the device evaluates: `nonzero_vectors(sky_field((1280, 720), 24, 116, 60, 0.5, 32, gate))`, the
  sky vectors of the cut frame of `mb-cut`, with `gate = 0` (`value` 0, the key `motion-blur-cut-vector`) and with the
  gate forced to 1 (`blur-stale`: `control_value` = the number of pixels less than 90° from the previous view axis, above
  0; the command exits 1 with `MBL-5: blur-stale leaves the vectors at zero` otherwise). `noise` is the floor 2^−24 and
  the threshold is recorded for uniformity only (the evaluator compares the count with 0).
- MBL-6: the count `differing(out, input)` on `camera` with `gate = 0` (`value` 0: the stage returns its input bit for
  bit) and with `blur-stale` (`gate = 1`: `control_value` above 0, the colour capture changes, which is what the device
  control of `motion-blur-paused` relies on); same floor and the same remark about the threshold.
- MBL-7: `sky_vector_error(V, 2.0, 60.0, 0.5, 32.0)` of `V` = `sky_field((1280, 720), 0, 2, 60, 0.5, 32)` rounded to
  float16 (`value`, as written: the half rounding is the only error of a correct field; `h` = `value` and `s` = `value`, so
  `noise` is the floor 2^−24), and with `blur-sky` (sky motion (0, 0), an all-zero vector array: `control_value` = the
  largest vector length of the field).
- MBL-8: `pane_deviation(out, input, reference, mask)` on `transparent` with the strip band of "Placement" as `mask`, control `blur-scale`
  (closed form of the control: `|1 − 0.5·2.99/7.75 − PANE_RATIO|` = 0.5·2.99/7.75 = 0.19290322580645164). The command
  prints the measured band ratio (the mean over the frames of the exact-storage band ratio; the stop below tests that
  mean, and the two rows that follow are means over the frames as well) next to `PANE_RATIO` and two more rows that are not controls of the device key but show
  that the two-sided test separates them: the pane not blurred at all (band ratio 1, deviation 0.3858) and the pane
  blurred with its own motion (the model run with the pane's velocity written into the motion array inside the pane:
  deviation near 0.614). A standard-library model of the stage (ticket 32's items, 12 samples, the jitter of ticket 32,
  a 256 sub-frame reference) on this row geometry gave, over frames 0 to 15 and 64 rows, band ratios 0.6108 … 0.6204
  (deviation 0.0028 on average, 0.0062 at most) and for `blur-scale` 0.8060 … 0.8083 (deviation 0.1918 at least); on the
  device rows 250 … 469, with the faster ground below row 480.7 in the neighbour maximum of the lowest tile row, the same
  model gave 0.6101 … 0.6148 and 0.8039 … 0.8050 (deviations at most 0.0041 and at least 0.1897): the correct
  implementation passes and the control fails with the threshold this record freezes. It exits 1 with
  `MBL-8: the band ratio is not the declared approximation` when the unmutated band ratio is further than 0.05 from
  `PANE_RATIO` (a larger distance means the scene or the band is not the one of ticket 36, not a threshold to widen).

**Test script and stubs.** `tools/test_f17_motion_blur_check.py` runs every function named `test_37_*`, prints `FAIL
<name>: <reason>` per failing test and a last line `OK` (exit 0) or `FAILED <n>` (exit 1), as ticket 09a's test does. Step
1 creates the module with every public name as a stub so that each red run executes: `image` returns a zero array of the
capture's shape; `masks` the dict of its five keys, each an all-false mask; `differing`, `outside_hull`,
`nonzero_vectors` and `moving_vectors` return 0; `error_ratio`, `box_error` and
`sky_vector_error`, `pane_deviation` and `coverage` return `-1.0`; `band` returns its mask unchanged; `pane_band` an
all-false mask; `marker_window` returns `(0, 0, 1, 1)`; `projection`, `yaw_view` and `mat_mul` return 16 zeros; `sky_field` a zero
array; every evaluator returns `{"pass": True}` (the cost evaluators included); `rehearsal_scenes` returns `{}`;
`rehearse` writes nothing and returns `({}, [])`; `main(argv)` returns 0 and prints nothing; the constants have their
values; `tools/f17_keys/37.py` holds `KEYS = {}`. The stub module imports
nothing at module level but the standard library.

## Steps
### Step 1 — Stub module, registration and the metric tests (red by value)
- **Do:** Create the stub module and the empty key module of "Test script and stubs" and `tests/f17/37.cmake` with
  `f17_add_python(37 numpy tools/test_f17_motion_blur_check.py)` (ctest `f17_37_python`). Write
  `tools/test_f17_motion_blur_check.py` with the first five tests of the JSON block, on arrays the tests build:
  the 16 × 1 step (1 for x ≥ 8) as `unblurred`, its box filter of length 8 as `reference` and of length 4 as `blurred` gives
  `error_ratio` 0.5 (sums 1.0 and 2.0; computed with the box filter of ticket 30's formula while drafting); a 4 × 2 vector
  capture (4 columns, 2 rows; R, G, B) with the pixels (0, 0, 0), (0.9995, 0, 0), (3, 0, 0.01), (0, −2, 0.0125) in its first row and
  (0.9995, 0, 0.05/3), (0, 0, 0.05/3.75), (0, 1, 0.00625), (0, 0, 0.00625) in its second gives, with `near` 0.05, sky 2,
  moving 2 (5 m and 4 m), static 4 (3, 3.75, 8 and 8 m), `nonzero_vectors` 5, `moving_vectors` 2 and an occluder of 1
  pixel, the one at 3 m (`python3 -c "print(0.05/0.01, 0.05/0.0125, 0.05/(0.05/3), 0.05/(0.05/3.75), min(5,4)-0.55)"` →
  `5.0 4.0 3.0 3.75 3.45`: 3 is at most 3.45, 3.75 and 8 are not; the floor-raised vectors (0.9995, 0) and the length 1 are
  not motion); with the two moving pixels set to (0.9995, 0) the occluder is empty; `differing` of 0.0 against −0.0 is 1; one static pixel at (4, 4) of a 9 × 9 mask with reach 2 gives a
  band of 24 pixels (`python3 -c "print(5*5-1, 3*3-1)"` → `24 8`); a 64 × 36 vector array that the test builds itself,
  not through `sky_field` (which holds the mutant), with B = 0 and at every pixel (R, G) = ticket 30's
  `blur_vector(sky_motion((x + 0.5, y + 0.5), (64, 36), current, previous), (1, 1), 0.5, 32)`, `previous =
  mat_mul(P, yaw_view(0))`, `current = mat_mul(P, yaw_view(4))`, `P = projection(60, 64/36, 0.05)` (a yaw step of 4°),
  has `sky_vector_error(array, 4.0, 60.0, 0.5, 32.0)` below 1e-9 and at least 0; its pixel (48, 4) is within 1e-9 of the
  typed value (1.4489708254967624, −0.2765158569179924), computed without `projection`, `yaw_view` or `mat_mul`
  from the camera geometry (ray of the current camera at yaw 4°, right axis (cos ψ, 0, sin ψ), seen from the camera at
  yaw 0; `python3 -I -c "import math;W,H=64,36;t=math.tan(math.radians(30));A=W/H;s4,c4=math.sin(math.radians(4)),math.cos(math.radians(4));X,Y=48.5,4.5;nx=2*X/W-1;ny=1-2*Y/H;a=nx*t*A;b=ny*t;x=a*c4+s4;y=b;z=a*s4-c4;px=(x/-z)/(t*A);py=(y/-z)/t;m=((px-nx)*W/2,(py-ny)*(-H/2));q=(m[0]*0.25,m[1]*0.25);l=math.hypot(*q);h=max(min(l,32),0.5);print(q[0]*2*h/(l+1e-5),q[1]*2*h/(l+1e-5))"`
  → `1.4489708254967624 -0.2765158569179924`; R > 0: the camera turned right, so the sky was further right one frame
  ago), so a mirrored yaw or a transposed `mat_mul`, which the comparison with `sky_field` cannot see, fails; and an all-zero
  array has 1.0900311202442168 at least (`python3 -I -c "import math;c=0.5*18/math.tan(math.radians(30))*math.tan(math.radians(4));q=c/2;print(c*q/(q+1e-5))"`,
  the centre value: the whole vector `2q·q/(q + 10^−5)` of ticket 32 item 3 with the half-spread `q` = 0.545; the corners
  are larger). Run the red, then write functions 1 to 8 (`pane_band`, `pane_deviation`,
  `marker_window` and `coverage` come with step 3).
- **Red:** `{NPY} tools/test_f17_motion_blur_check.py` runs and ends with `FAILED 5`.
- **Green:** its last line is `OK` (5 functions `test_37_*`).
- **Stop if:** `tools/f17_reference_motion_blur.py` lacks `box_filter`, `blur_vector` or `sky_motion` (ticket 30 changed);
  `tests/CMakeLists.txt` has no `f17_add_python`.

### Step 2 — Evaluators
- **Do:** Add `test_37_zeroed_and_moving_evaluators`, `test_37_missing_sibling_is_a_reason`,
  `test_37_threshold_comes_from_the_context`, `test_37_cost_sums_the_four_units` and
  `test_37_scaled_bars_divide_by_render_over_output`: the tests write small captures and
  report files into a temporary `OUT` with the layouts of ticket 09a and call the evaluators directly with a context they
  build (`out`, `repo`, `variant`, `thresholds`), a key name, a hand-made `spec` (at least `gate` and `needs`: `KEYS` is
  empty until step 4) and `folder = OUT / name`. The cost test writes a report with four units of one pass each and
  `gpu_ms.p50` 0.25, 0.0625, 0.0625 and 0.5 and `gpu_allocations` 0: `cost_ms == 0.875` (exact binary fractions), pass
  with `thresholds = {"MBL-9": 1.0}`, fail with 0.5, fail with `gpu_allocations` 1, fail with the reason
  `motion blur absent` for a report without those units, and fail with a `mixes` reason when one unit lists
  `Post motion blur` and `Post bloom composite` together. The zeroed test also checks `evaluate_vector_zero` (an all-zero
  vector capture passes; one with a single vector (1, 0) fails) and that `evaluate_zeroed` returns the two evaluator
  controls `pixel-changed` and `vector-injected` with `fails_gate` true. The scaled test writes three 1280 × 720 vector
  captures, every pixel (vx, vy, 6): with (vx, vy) = `blur_vector(motion[0, 0], (0.75, 0.75), 0.5, 32)` rounded to float16
  `evaluate_scaled_vector` passes; with the vector of `(1, 1)` it fails; with the correct vector everywhere except pixel
  (1279, 719), set to (0, 0, 6), it fails (a kernel that reads the motion at the unscaled `gid` goes wrong at the right
  and bottom only). Run the red, then implement `evaluate_bars`, `evaluate_scaled_vector`,
  `evaluate_ratio`, `evaluate_zeroed`, `evaluate_vector_zero`, `evaluate_moving`, `evaluate_sky`, `evaluate_capture`,
  `evaluate_cost`, `evaluate_cost_rises` and `evaluate_reference`.
- **Red:** `FAILED 5` (the stub evaluators pass where a failure or a reason is expected).
- **Green:** last line `OK` (10 functions `test_37_*`).
- **Stop if:** `tools/f17_check.py` offers no `read_pfm` returning (width, height, values) top row first or no
  `read_report`, or the context of ticket 09a has no key `thresholds` (ticket 09a changed).

### Step 3 — The occluder, the pane band, the marker segment and the coverage
- **Do:** Add the four tests, each on captures it writes into a temporary `OUT`:
  `test_37_disocclusion_measures_the_occluder_not_every_static_pixel`: a 12 × 1 scene whose vector capture holds
  (4, 0, 0.01) at pixels 0 and 1 (moving, 5 m), (0.9995, 0, 0.05/3) at pixels 2 … 7 (static, 3 m: the occluder) and
  (0, 0, 0.00625) at pixels 8 … 11 (static, 8 m, behind the motion); the input colour is 1.0, 0.2 and 0.5 on the three
  groups (every channel); `own` is the input with pixel 1 = 0.8, pixel 2 = 0.4 (the occluder's edge pixel mixed with its
  moving neighbour, as the pixel-footprint term of the spread comparison does) and pixel 8 = 0.6; the reference is `own`
  with pixel 1 = 0.75 and pixel 8 = 0.55. With a threshold of 1.0 the evaluator passes (band ratio
  `python3 -c "print((0.05+0.05)/(0.25+0.05))"` → `0.33333333333333337`, `occluder_outside_hull` 0 in `metrics`: pixel 2
  lies in the hull [0.2, 1.0] of pixels 0 … 4), fails with 1 pixel outside the hull when pixel 5 is also set to 0.3 (its
  neighbourhood 3 … 7 holds only 0.2), and fails with the reason `no occluder in view` when pixels 0 and 1 get the vector
  (0.9995, 0, 0.01).
  `test_37_pane_ratio_is_two_sided`: 1280 × 720 arrays that are constant outside `pane_band`; inside it
  `input − reference` = 0.8 on every channel and `own − reference` = 0.8 · ρ: with `thresholds = {"MBL-8": 0.05}` the
  evaluator passes for ρ = 0.6142 and ρ = 0.64 and fails for ρ = 0.8071, 1.0 and 0.0; the band has
  `2 · 24 · 220` = 10560 pixels (`python3 -c "print(2*24*220)"`; the 24 columns whose centres are within 12 of 567.5319
  are 556 … 579, of 728.1087 they are 716 … 739) and a difference placed outside the band changes no result.
  `test_37_reference_segment_is_measured_on_the_marker_window`: a 1280 × 720 capture of value 0.03 with, in the window of
  `marker_window(1280, 720)`, the mean of 64 images of a 6 × 6 block of value 1.0 whose centre moves along x over
  15.5884572681199 pixels (positions `(i + 0.5)/64 − 0.5` of that span) about the window's centre (the pixel corner
  (297, 150)); image `i` covers pixel (X, Y) when its centre (X + 0.5, Y + 0.5) lies in the half-open square
  `[cx − 3, cx + 3) × [147, 153)`, `cx = 297 + 15.5884572681199 · ((i + 0.5)/64 − 0.5)` (pixel-centre coverage: always six
  whole columns, rows 147 … 152), so a pixel holds `0.03 + 0.97 · (covering images)/64`; and a log text with the
  accumulation line: the evaluator passes with `length_px` 15.600 (within 1e-3 of
  15.600480761822697; expected 15.58655426411255), fails when the block's span is doubled (30.990), fails with the reason
  `no marker in the window` on a capture of the constant 0.03, and returns the control `double-length` with
  `fails_gate` true (the numbers by the pure-python twin of `measure_segment` run while drafting: border background →
  15.600480761822697, background 0 → 56.56700309658, doubled span → 30.989917715282814; the same rule with the standard
  library, `python3 -I -c "import math;L=15.5884572681199;n=64;C=lambda s,b:[(X+.5,Y+.5,max(.03+.97*sum(1 for i in range(n) if 294+s*((i+.5)/n-.5)<=X+.5<300+s*((i+.5)/n-.5) and 147<=Y+.5<153)/n-b,0)) for X in range(257,337) for Y in range(126,174)];G=lambda P:(lambda S:(lambda cx,cy:math.sqrt(24*math.hypot((sum(w*((x-cx)**2-(y-cy)**2) for x,y,w in P)/S)/2,sum(w*(x-cx)*(y-cy) for x,y,w in P)/S)))(sum(w*x for x,y,w in P)/S,sum(w*y for x,y,w in P)/S))(sum(w for x,y,w in P));print(G(C(L,.03)),G(C(L,0)),G(C(2*L,.03)),L*math.sqrt(1-1/n**2))"`
  → `15.600480761822693 56.5670030965804 30.989917715282818 15.58655426411255`).
  `test_37_coverage_of_the_cost_scene`: a 4 × 4 tiles capture with 8 pixels of B = 2, 4 of B = 0.999 and 4 of B = 0
  gives `coverage` 0.5 and the evaluator fails on the size (not 3840 × 2160); a 3840 × 2160 array with B = 2 on the rows
  1236 … 2159 and B = 0.999 elsewhere passes (`python3 -c "print((2160-1236)/2160)"` → `0.42777777777777776`), with B = 2
  on the rows 1300 … 2159 fails (0.398), and the control `all-zero` is returned with `fails_gate` true.
  Run the red, then implement functions 9 to 11 and `evaluate_disocclusion`, `evaluate_pane`,
  `evaluate_reference_segment`, `evaluate_coverage`.
- **Red:** `FAILED 4` (the stub evaluators pass where a failure is expected, the stub `coverage` returns −1).
- **Green:** last line `OK` (14 functions `test_37_*`).
- **Stop if:** `tools/f17_accumulate.py` has no `validate_segment(image, predicted_px, tolerance_px, background,
  subframes)` or no `predicted_blur_px` (ticket 09d changed); the unmutated test capture, built by the coverage rule
  above, measures a length further than 1e-3 from 15.600480761822697 (the twin of the draft and ticket 09d's
  `measure_segment` disagree: report both numbers, do not widen the tolerance; a capture built by another rule is a fault
  of the test, not a stop).

### Step 4 — Keys
- **Do:** The three tests load `tools/f17_keys/37.py` alone with `importlib` by path (as the no-numpy subprocess does),
  never the whole registry, so other tickets' keys are neither validated nor counted. Add `test_37_keys_validate` (every key passes `f17_check.validate_spec`; every key ending in `@apple9` has a twin
  without the ending; every name in a `needs` list is a key; `f17_check.planned_bytes` is 22118400 for
  `motion-blur-object` and `motion-blur-cut-vector`, 33177600 for `motion-blur-spin`, 11059200 for `motion-blur-cut` and
  `motion-blur-object-reference`, 99532800 for `motion-blur-cost-coverage` and 0 for `motion-blur-cost`; no key of gate
  MBL-9 has an `@apple9` twin; every argv with `--post-scene` holds `--fov-y 60` and no argv with `--post-fixture` holds
  `--fov-y`; the test asserts no total and no key count) and `test_37_reference_keys_are_one_accumulated_capture` (for every key ending in
  `-reference` or `-reference@apple9`: `outputs == ["linear"]`, the argv holds `--post-reference shutter:64`,
  `--capture-linear-accumulate 64`, a `--capture-linear-frame` equal to `--frames` − 1, a `--frames` equal to
  `(FRAME + 1) · 64`, and neither `--motion-blur on` nor `--capture-linear-sequence`) and
  `test_37_key_module_loads_without_numpy` (a subprocess of `sys.executable -I -c` that sets
  `sys.modules["numpy"] = None`, puts `tools` on `sys.path`, loads `tools/f17_keys/37.py` with `importlib` and prints
  `KEYS OK <number of keys>`: exit 0 and a count above 0). Run the red, then write `tools/f17_keys/37.py` as in the
  table. Run `{PY} tools/f17_check.py plan --owner 37 --argv-json build/f17-args/37.json` and
  `{ARGS} build/f17-args/37.json` (ticket 09a: `--owner` prints and sums the keys of one ticket; `plan` creates the
  folder), then `{PY} tools/f17_check.py plan --owner 37 --variant apple9 --argv-json build/f17-args/37-apple9.json` and
  `{ARGS} build/f17-args/37-apple9.json`.
- **Red:** `FAILED 3` (`KEYS` is empty: the tests require the key `motion-blur-object`, at least one reference key and a
  key count above 0).
- **Green:** last line `OK` (17 functions `test_37_*`); `{ARGS}` prints one `ACCEPT` line per entry and ends with
  `launch args: 42 entries, 0 refused` on `37.json` (the 38 runs of "Bytes each key writes" and the four runs of gate
  MBL-9: `motion-blur-cost` with its control `motion-blur-off`, `-samples`, `-coverage`) and with
  `launch args: 38 entries, 0 refused` on `37-apple9.json` (`python3 -I -c "r=(8*2+3+1)+7+4+2+5;print(r, r+2+1+1)"` →
  `38 42`); the last line of `plan --owner 37` is
  `TOTAL BYTES 519782400` and that of `plan --owner 37 --variant apple9` is `TOTAL BYTES 420249600`.
- **Stop if:** `{ARGS}` refuses an entry (name the option and the message: an option, a scene name, a signal word or a
  refusal row of ticket 03a differs from the table; do not guess a replacement); `validate_spec` refuses the field
  `needs`, `numpy` or `timeout` (ticket 09a changed).

### Step 5 — Rehearsal and the `same` command
- **Do:** Add `test_37_rehearsal_record_has_the_six_fields`: `rehearse(tmp, gate="MBL-2", scenes={"object": s})` with a
  temporary folder and the 64 × 8 scene `s` = size (64, 8), margin 8, background colour (0.1, 0.1, 0.1) everywhere (no
  stripes: the test checks the record, not the margin), `background_depth` 1/8, background velocity (0, 0), object rect
  (16, 2, 32, 6), colour (1, 0.3, 0.1), depth 1/4, velocity (8, 0); the file `tmp/MBL-2.json` has exactly the six keys of
  Contracts, `gate` "MBL-2", `math.isclose(threshold, value + math.sqrt(noise * (control_value - value)), rel_tol=1e-12)`
  and `value < threshold < control_value` (a standard-library model of the stage of ticket 30 on this scene gave, while
  drafting, value 0.1667, control value 0.502, noise 0.0036, threshold 0.2016; the mutant's `value + noise` is 0.1703); and `test_37_same_command_counts_differing_pixels` (two 4 × 2 PFM files that differ
  in one pixel: `main(["same", a, b])` returns 1 and prints `DIFFERING 1`; a file against itself returns 0 and prints
  `DIFFERING 0`). Run the red, then implement `rehearse` and `same`. Do not run the full rehearsal here: ticket 38 runs it
  and owns the records.
- **Red:** `FAILED 2` (the stub `rehearse` writes no record and the stub `main` returns 0 for the differing pair).
- **Green:** last line `OK` (19 functions `test_37_*`); ctest `f17_37_python` passes.
- **Stop if:** the layered scene of ticket 30 has no `pane` option or no `far` / `background_mask` option (ticket 30
  changed).

## Done when
ctest `f17_37_python` passes (it runs `{NPY} tools/test_f17_motion_blur_check.py` → last line `OK`, 19 functions
`test_37_*`: 5 + 5 + 4 + 3 + 2); `{PY} tools/f17_check.py plan --owner 37 --argv-json build/f17-args/37.json` lists the keys
of this module and ends with `TOTAL BYTES 519782400`, the `--variant apple9` form ends with `TOTAL BYTES 420249600`, and
`{ARGS}` ends with `launch args: 42 entries, 0 refused` and `launch args: 38 entries, 0 refused` on the two files (writer, L1). Nothing in
this ticket runs on the device.

## Out of scope
The reference model (ticket 30). The fixtures and scenes (tickets 08a, 08d, 35, 35b, 36). Running the rehearsal and the
device gates MBL-1 to MBL-8 and freezing their thresholds (ticket 38); the cost gate MBL-9 (ticket 38b). The chain budget
and its presets (tickets 93 and 03c). The runner itself (ticket 09a), the generated threshold file (ticket 00b) and the
moment functions of the accumulation tool (ticket 09d: this module calls `predicted_blur_px` and `validate_segment`,
and averages nothing itself). An analytic check of the other four references: they are taken by the same mechanism,
options and sub-frame count as the one that is checked, and no other scene holds a point-like mover. The `@apple9` runs
(ticket 91).

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `test_37_error_ratio_of_a_half_blurred_step`; the first red run executes against the stub module and
  ends with `FAILED 5`.
- Command that proves the ticket is written: `{NPY} tools/test_f17_motion_blur_check.py` with the last line `OK` (19
  functions `test_37_*`; ctest `f17_37_python`), then `plan --owner 37 --argv-json build/f17-args/37.json` (and the
  `--variant apple9` form into `37-apple9.json`) checked by `{ARGS}`: `launch args: 42 entries, 0 refused` and
  `launch args: 38 entries, 0 refused`.
- The rehearsal: `rehearse(out_dir, gate=None, scenes=None)` → `(records, stops)`; the record's `command` is
  `{NPY} tools/f17_motion_blur_check.py rehearse --out <DIR>` [+ ` --gate <ID>`]; every record is written and every line
  printed before `main` exits 1 on a stop line; the scenes' placement is pinned in "Placement"; `r` is one number (mean
  against 64 sub-frames minus `value`); MBL-7's `value` is the error of the float16-rounded field.
- `metrics` keys: listed after the evaluator table; the segment check exposes `length_px`, `angle_deg`, `predicted_px`,
  `expected_px`, `error_px` of `validate_segment`.
- Wall time of a reference key: `elapsed_seconds` of the key folder's `log.txt.status.json` (`results.json` holds none).
- Marker test capture: pixel-centre coverage of the half-open 6 × 6 square, 1e-3 against 15.600480761822697.
- Streams and numbers: every line of `same` and `rehearse`, stop lines included, goes to stdout; record fields and
  printed numbers are float64 (`repr(float(x))`). Evaluators read the gate from `spec["gate"]` and check captures,
  threshold, size/finiteness, metric in that order.
- Argv of a reference key: `--frames 256 … --post-reference shutter:64 --capture-linear-frame 255
  --capture-linear-accumulate 64 --capture-linear-signal post-input`; one file of 11059200 bytes.
- Where a threshold comes from: `context["thresholds"][gate]` (the gate objects of tickets 38 and 38b), never a rehearsal
  record.
- Mask of part (a) of MBL-4: `occluder`, the static pixels (whole vector at most 1 + 2^−10 px) at least
  `OCCLUDER_GAP_M` = 0.55 m nearer than every moving pixel; not `static`. Part (a) counts the occluder pixels outside the
  5 × 5 hull of the input (`outside_hull`), which must be 0; not a bit comparison (the footprint term of [R122]'s spread
  comparison legitimately mixes an occluder's edge pixel with its neighbour).
- Why "moving" is a length above 1 + 2^−10 and not "non-zero": the floor of decision D09 raises the float noise of static
  geometry to a whole vector between 0 and 1 px; `nonzero` is used only where the gate is 0.
- Key that carries the control `blur-stale` of MBL-5: `motion-blur-cut-vector` (signal 26), because the colour capture
  cannot change on the cut frame.
- Metric of MBL-8: `|band ratio − PANE_RATIO|`, `PANE_RATIO = 1 − 2.99/7.75` = 0.6142, on the band around the pane's two
  vertical edges (columns 556 … 579 and 716 … 739, rows 250 … 469).
- Who validates the shutter reference (D15): `evaluate_reference_segment` on `motion-blur-object-reference`, with
  `validate_segment(…, subframes=64)` of ticket 09d, predicted 15.588 pixels, tolerance 0.5 pixel.
- `TOTAL BYTES` of this module: 519782400 without `--variant`, 420249600 with `--variant apple9`.
- The device key of which `blur-sign` is a control: `motion-blur-spin` (gate MBL-3).
- Stops: a missing model function; no `read_pfm` or no `thresholds` in the context; no `validate_segment` in ticket
  09d's tool or a test length that disagrees with it; an argv entry refused by `{ARGS}`; a key field refused by
  `validate_spec`; no `pane` or no `far` layer in the layered scene.
