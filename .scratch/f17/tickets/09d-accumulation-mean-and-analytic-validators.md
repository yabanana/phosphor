```json plan-ticket
{
 "id": "09d",
 "title": "Runner: tools/f17_accumulate.py, the analytic validators of the accumulation reference and the float64 mean of a capture sequence",
 "epic": "F17.0",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_09d_python through the helper f17_add_python(... numpy ...) that 02 adds"
  }
 ],
 "needs": [],
 "decisions": [
  "D15",
  "D06",
  "D10"
 ],
 "lane": "foundation",
 "owns": [
  "tools/f17_accumulate.py",
  "tools/test_f17_accumulate.py",
  "tests/f17/09d.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/offline_reference.cpp",
   "find": "out<<\"PF\\n\"<<w<<' '<<h<<\"\\n-1.0\\n\";",
   "why": "the header of a linear capture file; the rows that follow it are written bottom row first"
  },
  {
   "file": "src/platform/metal/linear_capture.cpp",
   "find": "name << \"frame-\" << std::setfill('0') << std::setw(6) << slot.index << \".pfm\";",
   "why": "the file names of a capture sequence (output kind sequence of ticket 09a), the input of the mean"
  },
  {
   "file": "src/core/launch_options.cpp",
   "find": "} else if (arg == \"--capture-linear-accumulate\") {",
   "why": "the engine's own accumulation: a reference key is ONE capture made with it (conventions rule R4, decision D20)"
  },
  {
   "file": "src/platform/metal/linear_capture.cpp",
   "find": "sum_[k] += double(slot.rgb[k])",
   "why": "the engine sums the frames of an accumulated capture in double, in frame order: the same arithmetic as mean_of"
  },
  {
   "file": "tools/f16_reference.py",
   "find": "def read_pfm(path):",
   "why": "an existing reader of the same file format (float32, numpy), for comparison"
  },
  {
   "file": "tests/f16/14a1.cmake",
   "find": "if(UV_EXECUTABLE AND F15_PYTHON_PROBE_RESULT EQUAL 0)",
   "why": "the guard of a Python test that needs numpy; the helper of ticket 02 wraps it"
  }
 ],
 "tests": [
  {
   "id": "test_09d_mean_is_accumulated_in_float64",
   "level": "L1",
   "mutant": "accumulate in float32: the mean of the three one-pixel frames 1e8, 1 and -1e8 is 0.0 instead of 0.3333333333333333"
  },
  {
   "id": "test_09d_mean_refuses_frames_of_different_size",
   "level": "L1",
   "mutant": "remove the size check: with the frames a.pfm (2x2) then b.pfm (2x1, width x height) the 2x1 frame broadcasts into the 2x2 sum, in place (acc += img) or not (acc = acc + img), and a 2x2 mean is returned instead of raising the ValueError whose str is exactly 'frame b.pfm is 2x1, expected 2x2'; a mean that stacks the frames with numpy and has no check raises numpy's own ValueError, whose text differs, and fails too"
  },
  {
   "id": "test_09d_pfm_top_row_first",
   "level": "L1",
   "mutant": "do not reverse the rows in read_pfm: pixel [0, 0] of the 36-byte fixture is (1, 2, 3) instead of (4, 5, 6)"
  },
  {
   "id": "test_09d_predicted_coc_matches_d06",
   "level": "L1",
   "mutant": "divide by z * s instead of z * (s - f): the value at 6 m is 1.157142857142858 px instead of 1.1652157083776074 px"
  },
  {
   "id": "test_09d_disc_diameter_and_flatness",
   "level": "L1",
   "mutant": "use the factor 2 instead of 4 in the diameter: the disc fixture measures 11.940327825123923 px instead of 23.880655650247846 px; or divide by the weight sum without checking it in moments: a 4x4 zero image returns NaN moments (numpy 0/0 warns, it does not raise) instead of raising ValueError"
  },
  {
   "id": "test_09d_point_footprint_variance_is_subtracted",
   "level": "L1",
   "mutant": "ignore point_variance_px2: the disc fixture measures 23.880655650247846 px instead of 12.0 px"
  },
  {
   "id": "test_09d_gaussian_is_not_a_disc",
   "level": "L1",
   "mutant": "drop the flatness condition from validate_disc: the Gaussian fixture, whose flatness is 1.9999999999976905, passes instead of failing"
  },
  {
   "id": "test_09d_segment_length_from_moments",
   "level": "L1",
   "mutant": "use abs(cxx - cyy) instead of the eigenvalue difference: the oblique fixture measures 27.65863337187866 px instead of 35.70714214271425 px"
  },
  {
   "id": "test_09d_predicted_blur_matches_d10",
   "level": "L1",
   "mutant": "omit the shutter fraction: the motion (48, 0) at 2560x1440 to 3840x2160 gives 72.0 px instead of 36.0 px"
  },
  {
   "id": "test_09d_subframe_bias_is_the_discrete_variance",
   "level": "L1",
   "mutant": "return 1.0 from segment_bias: validate_segment with subframes 4 compares the 4-point fixture with 12.0 px instead of 11.618950038622252 px and fails it at the tolerance 1e-6 (and segment_bias(1) is 1.0 instead of 0.0); or drop the check n >= 1: segment_bias(0) raises ZeroDivisionError instead of the ValueError whose str is exactly 'subframes must be >= 1, got 0'"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
`tools/f17_accumulate.py` decides, from image moments alone, whether one accumulated linear capture is the disc that D06
predicts or the segment that D10 predicts, and averages a capture sequence in double precision into one image.

## Contracts

**Decisions implemented.** D15 (tier B: the accumulation ground truth is validated against an analytic case before it is
trusted), D06 (lens model: the predicted diameter) and D10 (blur velocity: the predicted length), each at its default.

**Capture file format** (first anchor): the text `PF`, a line `<width> <height>`, a line `-1.0`, then
`width * height * 3` little-endian float32 values, the **bottom** row first, each row left to right, each pixel R, G, B. A
capture sequence is a folder of files `frame-<six digits>.pfm` (second anchor). The 36-byte test fixture is the 12-byte
header `PF\n1 2\n-1.0\n` followed by the pixels (1, 2, 3) and (4, 5, 6); sizes from
`python3 -c "h=b'PF\n1 2\n-1.0\n'; print(len(h), len(h)+1*2*12)"`, which prints `12 36`.

**What is accumulated where (conventions rule R4, decision D20).** A reference image is ONE linear capture that the engine
accumulates itself: `--capture-linear-accumulate n` (third anchor) averages the n frames that end at
`--capture-linear-frame`, summing in double in frame order (fourth anchor). No reference key writes its sub-frames to disk
(256 sub-frames of 1920×1080 would be 6.4 GB per key: `python3 -c "print(256*1920*1080*12)"` → `6370099200`). The
independence of the reference does not come from averaging outside the engine — a mean is a mean — but from the validators
below: they compare the accumulated image with a disc or a segment predicted from D06 and D10 by formulas that share no
code with the engine. `mean_of` remains for one use: a key with the output kind `sequence` of ticket 09a (consecutive
frames, not sub-frames). Round 1 also named a cross-check of the engine's accumulated capture against `mean_of` over the
same frames; it is withdrawn: the parser refuses a single linear capture together with a sequence (`Choose single linear
capture or linear sequence`) and `--capture-linear-accumulate` needs `--capture-linear`, so the two files cannot come
from "the same argv", and no ticket owns such a run.

**Who calls the validators (review 09d-r1, M1 — closed).** `validate_disc`, `predicted_coc_px`, `read_pfm` and `write_pfm`
are called by ticket 27 (which lists this ticket in `blocked_by`). `validate_segment` (with `measure_segment` and
`segment_bias` inside it) and `predicted_blur_px` are the analytic check of the shutter reference that decision D15 asks
for ("a point in constant motion is a segment of the length D10 predicts"); their caller is `evaluate_reference_segment`
of ticket 37 on the key `motion-blur-object-reference`: `validate_segment(window, SEGMENT_PX, SEGMENT_TOLERANCE_PX,
background, subframes=64)` with the tolerance 0.5 pixel at 720 rows (`0.5 · height/720`). Ticket 37 lists this ticket in
`blocked_by`, and ticket 09e, Contracts 4, names the same caller.

**Functions of the module** (numpy is imported inside the functions; images are `float64` arrays of shape (H, W, 3) with
row 0 at the top; pixel (column `x`, row `y`) has its centre at (`x + 0.5`, `y + 0.5`), +Y down, as in `conventions.md`):

- `read_pfm(path)` → image. `ValueError` for another magic, a scale other than `-1.0`, a payload whose size is not
  `width * height * 12`, or a value that is not finite. `write_pfm(path, image)` writes the same format as float32.
- `mean_of(paths)` → image: the frames are read in the given order, converted to float64, summed in float64 in that order
  and divided by their number (one division of the float64 sum by the count). `ValueError` for an empty list, and for a
  frame whose width or height differs from the first frame's: the check runs on each frame after it is read and before it
  is added, and the message is exactly `frame <base name> is <w>x<h>, expected <w0>x<h0>` (width × height, base name =
  `os.path.basename(path)`, `w0`/`h0` of the first frame). The check is explicit because numpy does not always raise: a
  2×1 frame (shape (1, 2, 3)) broadcasts into a 2×2 sum (shape (2, 2, 3)) in place or not.
- `luminance(image)` → (H, W): `Y = 0.2126 R + 0.7152 G + 0.0722 B`.
- `moments(image, background=0.0)` → dict. Weight of a pixel `w = max(Y − background, 0)`; `ValueError` when the sum of the
  weights is 0 (checked explicitly before any division: numpy's `0/0` returns NaN with a warning and raises nothing). Ticket
  37 maps that exception to its reason `no marker in the window`, so the test `disc_diameter_and_flatness` also asserts that
  `moments` of a 4×4 image of zeros (background 0.0) raises `ValueError` (round-2 finding 09d m1). With `S = Σ w`, `px = x + 0.5`, `py = y + 0.5`: `cx = Σ w·px / S`, `cy = Σ w·py / S`,
  `cxx = Σ w·(px − cx)² / S`, `cyy = Σ w·(py − cy)² / S`, `cxy = Σ w·(px − cx)·(py − cy) / S`,
  `m2 = Σ w·r² / S` and `m4 = Σ w·r⁴ / S` with `r² = (px − cx)² + (py − cy)²`, `flatness = m4 / m2²`. All in pixels,
  pixels² or pixels⁴; `flatness` has no unit. The dict has exactly the nine keys `"sum"` (= `S`), `"cx"`, `"cy"`, `"cxx"`,
  `"cyy"`, `"cxy"`, `"m2"`, `"m4"`, `"flatness"`, each a Python `float`; `measure_disc` and `measure_segment` read them.
- `predicted_coc_px(fov_y_deg, sensor_height_m, f_number, focus_distance_m, distance_m, target_height_px)` → signed diameter
  in pixels (D06): `f = h / (2 · tan(fovY / 2))`, `A = f / N`, `c = A · f · (z − s) / (z · (s − f))`, `c_px = c · H / h`, with
  `h` the sensor height (m), `fovY` the vertical field of view (converted from degrees), `N` the f-number, `s` the focus
  distance (m), `z` the view distance of the point (m), `H` the height of the image (px). Negative in front of the focus
  plane. The maximum radius of D06 is not applied: the accumulation reference is not clamped.
- `predicted_blur_px(motion_px, render_size_px, output_size_px, shutter_fraction)` → `(vx, vy, length)` (D10):
  `vx = mx · (outputWidth / renderWidth) · shutter`, `vy = my · (outputHeight / renderHeight) · shutter`,
  `length = sqrt(vx² + vy²)`; `motion_px = (mx, my)` is the displacement of one frame in render pixels, `shutter` the
  fraction of the frame time the shutter is open.
- `measure_disc(image, background=0.0, point_variance_px2=0.0)` → `{"diameter_px", "flatness", "centre"}` with
  `diameter_px = 4 · sqrt(max((cxx + cyy) / 2 − point_variance_px2, 0))`. Reason: a uniform disc of diameter `D` has the
  variance `D² / 16` along every axis; a point with a footprint of per-axis variance `v` adds `v`. `point_variance_px2` is
  `(cxx + cyy) / 2` of the capture of the same point in focus. `"centre"` is the list `[cx, cy]` of two Python floats
  (pixels, pixel-centre convention above); the same holds for `"centre"` of `measure_segment`. Every number in these dicts
  is a Python `float` (`float(...)` of the numpy value), so the dicts go to `json.dumps` unchanged.
- `measure_segment(image, background=0.0)` → `{"length_px", "angle_deg", "centre"}` with
  `length_px = sqrt(12 · 2 · sqrt(((cxx − cyy) / 2)² + cxy²))` and `angle_deg = degrees(0.5 · atan2(2 · cxy, cxx − cyy))`.
  Reason: a uniform segment of length `L` has the variance `L² / 12` along its axis and 0 across it; the difference of the
  two eigenvalues of the covariance is `2 · sqrt(((cxx − cyy) / 2)² + cxy²)` and an isotropic footprint cancels in it.
- `validate_disc(image, predicted_px, tolerance_px, flatness_tolerance, background=0.0, point_variance_px2=0.0)` → the dict
  of `measure_disc` plus `"predicted_px"`, `"error_px"` and `"pass"`: true only when
  `abs(diameter_px − abs(predicted_px)) <= tolerance_px` and `abs(flatness − 4/3) <= flatness_tolerance`. A uniform disc
  has `flatness` 4/3; a Gaussian spot has 2. The two tolerances have no default: the caller passes them.
- `segment_bias(subframes)` → `sqrt(1 − 1/n²)` for `n = subframes` ≥ 1; `ValueError` with the message exactly
  `subframes must be >= 1, got <n>` when `n < 1` (checked before the division). `n = 1` gives 0.0 (one sub-frame is a
  point: `expected_px` is 0), `n = 4` gives the factor of the bias fixture:
  `python3 -I -c "import math; print(math.sqrt(1-1/1**2), 4*math.sqrt(1-1/4**2))"` prints `0.0 3.872983346207417`.
- `validate_segment(image, predicted_px, tolerance_px, background=0.0, subframes=None)` → the dict of `measure_segment` plus
  `"predicted_px"`, `"expected_px"`, `"error_px"` and `"pass"`. `expected_px = predicted_px` when `subframes` is `None`,
  otherwise `predicted_px · segment_bias(subframes)`; `pass` is true only when `abs(length_px − expected_px) <= tolerance_px`.

**The sub-frame bias (open item H12), derived here so that nobody re-derives it.** `n` sub-frames whose positions along the
path are equally spaced by `L / n` (the midpoints of `n` equal parts, or any other offset inside each part: a common shift
does not change a variance) are `n` equal weights at `x_i = (i + 0.5) · L / n`. Their variance is that of the discrete
uniform distribution on `n` points with step `d = L / n`: `d² · (n² − 1) / 12 = (L² / 12) · (1 − 1/n²)`. The validator
measures `sqrt(12 · variance)`, hence `L · sqrt(1 − 1/n²)`; an isotropic footprint of each sub-frame cancels in the
eigenvalue difference. The identity is exact for that sampling and for no other: samples that include both ends of the
path (step `L / (n − 1)`) give `L · sqrt((n + 1) / (n − 1))` instead. The caller passes `subframes` only when the shutter
samples of ticket 09e are equally spaced by `1 / n` of the open interval; the tolerance then covers the pixel grid alone.
Three checks of the identity, each computed without the tool: the segment fixture below (`n = 16`, `L = 16 · sqrt(5)`:
`python3 -c "import math; print(16*math.sqrt(5)*math.sqrt(1-1/16**2))"` prints `35.707142142714254`), and the two rows of
`python3 -c "import math; f=lambda n,d: math.sqrt(12*sum((d*i-d*(n-1)/2)**2 for i in range(n))/n); print(f(4,3), 12*math.sqrt(1-1/16), f(64,1), 64*math.sqrt(1-1/4096))"`,
which prints `11.61895003862225 11.618950038622252 63.99218702310463 63.99218702310463` (the moment of 4 points 3 px apart
and of 64 points 1 px apart, each next to `L · sqrt(1 − 1/n²)`).

**Command line** (`{NPY}` is the numpy interpreter of `conventions.md`, resolved by ticket 00a to the line the configure
probe of `tests/CMakeLists.txt` proves: `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy
python -I`):
- `{NPY} tools/f17_accumulate.py mean --out OUT.pfm (--sequence DIR | FILE...)`: writes `OUT.pfm` and `OUT.json`
  (`{"schema": "phos.f17-accumulate.v1", "frames", "width", "height", "inputs"}`, `inputs` being the base names of the
  files in the order used; `--sequence DIR` reads every file of `DIR` whose name ends with `.pfm`, sorted by name, and
  ignores the other files) and prints `mean of <n> frames <width>x<height>`. `OUT.pfm` must not exist: if it does, the
  command writes nothing and exits 2.
- `{NPY} tools/f17_accumulate.py disc --image FILE --fov-y DEG --sensor-height M --f-number N --focus-distance M
  --distance M --tolerance-px T --flatness-tolerance F [--background B] [--point-variance V]`: the target height is the
  height of the image; prints the result dict as JSON.
- `{NPY} tools/f17_accumulate.py segment --image FILE --motion MX MY --render W H --output W H --shutter S --tolerance-px T
  [--background B] [--subframes N]`: prints the result dict as JSON.
- Exit 0 when `pass` is true (or the mean was written), 1 when `pass` is false, 2 for a usage error (argparse's own exit
  2), an existing `OUT.pfm`, or any `ValueError` raised by a function of the module (unreadable file, frames of different
  size, an empty sequence, `no marker`: the weight sum 0 in `moments`, `subframes < 1`); for those `main` prints
  `error: <str of the exception>` on stderr and prints no JSON. Only a measured image can fail a validation (exit 1).
  The callers of tickets 27 and 37 import the functions and do not use these exit codes.

**Reference values of the tests.** Never computed by the function under test: they are the literals below.
- Float64 mean (one line): the command
  `python3 -c "import struct; f=lambda x: struct.unpack('<f', struct.pack('<f', x))[0]; print((f(1e8)+f(1.0)+f(-1e8))/3, f(f(f(1e8)+f(1.0))+f(-1e8))/3)"`
  prints `0.3333333333333333 0.0` (the float64 sum, then the float32 sum of the mutant). The test compares the mean with
  `math.isclose(value, 0.3333333333333333, rel_tol=1e-9)`, like every float comparison of the ten tests, so dividing the
  sum by 3 or multiplying it by 1/3 both pass and the mutant's 0.0 fails:
  `python3 -I -c "import math; print(math.isclose(0.0, 0.3333333333333333, rel_tol=1e-9), (1e8+1.0-1e8)/3, (1e8+1.0-1e8)*(1/3))"`
  prints `False 0.3333333333333333 0.3333333333333333`.
- D06 (one line): the command
  `python3 -c "import math; h=0.024; f=h/(2*math.tan(math.radians(30))); A=f/2.8; s=3.0; c=lambda z: A*f*(z-s)/(z*(s-f))*1080/h; w=lambda z: A*f*(z-s)/(z*s)*1080/h; print(f, c(6.0), c(1.5), w(6.0))"`
  prints `0.020784609690826534 1.1652157083776074 -2.3304314167552147 1.157142857142858`: field of view 60°, sensor 0.024 m,
  f-number 2.8, focus 3 m, image height 1080 px; the focal length, the point at 6 m, the point at 1.5 m, and the mutant at 6 m.
- D10 (one line): the command
  `python3 -c "import math; print(math.hypot(48*3840/2560, 0*2160/1440)*0.5, math.hypot(30*3840/2560, 40*2160/1440)*0.5, math.hypot(48*3840/2560, 0)*1.0, math.hypot(48*2560/3840, 0)*0.5)"`
  prints `36.0 37.5 72.0 16.0`: the motions (48, 0) and (30, 40) at 2560×1440 → 3840×2160 with shutter 0.5, the mutant
  without the shutter fraction, and the mutant with the inverse scale.
- Moments: the program below, run with `python3` (standard library only), prints
  `disc 448.0 32.0 32.0 35.642857142857146 35.642857142857146 0.0 23.880655650247846 11.940327825123923 1.333009706788326`,
  `gauss 48.0 48.0 23.999999999999094 1.9999999999976905` and
  `segment 85.0 21.25 42.5 35.70714214271425 27.65863337187866 26.56505117707799`.
- Footprint: `python3 -c "import math; c=35.642857142857146; v=c-9.0; print(v, 4*math.sqrt(c-v))"` prints
  `26.642857142857146 12.0`. `test_09d_point_footprint_variance_is_subtracted` calls
  `measure_disc(disc, point_variance_px2=26.642857142857146)` with that literal (typed in the test, not computed from
  `moments`) and expects `diameter_px` 12.0; the mutant that ignores it gives the plain disc value:
  `python3 -I -c "import math; c=35.642857142857146; v=c-9.0; print(v, 4*math.sqrt(max(c-v,0)), 4*math.sqrt(c))"` prints
  `26.642857142857146 12.0 23.880655650247846`.

```python
import math

def moments(points):
    s = sum(w for _, _, w in points)
    cx = sum(x * w for x, _, w in points) / s
    cy = sum(y * w for _, y, w in points) / s
    cxx = sum((x - cx) ** 2 * w for x, _, w in points) / s
    cyy = sum((y - cy) ** 2 * w for _, y, w in points) / s
    cxy = sum((x - cx) * (y - cy) * w for x, y, w in points) / s
    m2 = sum(((x - cx) ** 2 + (y - cy) ** 2) * w for x, y, w in points) / s
    m4 = sum(((x - cx) ** 2 + (y - cy) ** 2) ** 2 * w for x, y, w in points) / s
    return s, cx, cy, cxx, cyy, cxy, m4 / m2 ** 2

disc = [(x + 0.5, y + 0.5, 1.0) for y in range(64) for x in range(64) if (x + 0.5 - 32) ** 2 + (y + 0.5 - 32) ** 2 <= 144]
s, cx, cy, cxx, cyy, cxy, flat = moments(disc)
print('disc', s, cx, cy, cxx, cyy, cxy, 4 * math.sqrt((cxx + cyy) / 2), 2 * math.sqrt((cxx + cyy) / 2), flat)

gauss = [(x + 0.5, y + 0.5, math.exp(-((x + 0.5 - 48) ** 2 + (y + 0.5 - 48) ** 2) / 72.0)) for y in range(96) for x in range(96)]
s, cx, cy, cxx, cyy, cxy, flat = moments(gauss)
print('gauss', cx, cy, 4 * math.sqrt((cxx + cyy) / 2), flat)

seg = [(10 + 2 * i + 0.5, 12 + i + 0.5, 1.0) for i in range(16)]
s, cx, cy, cxx, cyy, cxy, flat = moments(seg)
gap = 2 * math.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
print('segment', cxx, cyy, cxy, math.sqrt(12 * gap), math.sqrt(12 * abs(cxx - cyy)), math.degrees(0.5 * math.atan2(2 * cxy, cxx - cyy)))
```

**Fixtures of the tests** (grey images: R = G = B = the weight, so the luminance equals the weight):
- disc: 64×64, weight 1 where `(x + 0.5 − 32)² + (y + 0.5 − 32)² <= 144` (a disc of nominal diameter 24 px, 448 pixels),
  else 0. Expected `diameter_px` 23.880655650247846, `flatness` 1.333009706788326, centre (32, 32).
- Gaussian: 96×96, weight `exp(−((x + 0.5 − 48)² + (y + 0.5 − 48)²) / 72)` (σ = 6 px, the per-axis variance of a 24 px
  disc). Expected `diameter_px` 23.999999999999094, `flatness` 1.9999999999976905.
- segment: 64×32, weight 1 at the 16 pixels (column `10 + 2i`, row `12 + i`), `i = 0…15`, else 0. Expected `length_px`
  35.70714214271425, `angle_deg` 26.56505117707799.
- bias: 32×8, weight 1 at the 4 pixels (column `10 + 3i`, row 4), `i = 0…3`, else 0: `validate_segment(image, 12.0, 1e-6,
  subframes=4)` passes with `expected_px` 11.618950038622252 and `validate_segment(image, 12.0, 1e-6)` fails (error
  0.38104996137774805 px: `python3 -c "import math; print(12-3*math.sqrt(15))"`). And 96×8, weight 1 at the 64 pixels
  (column `10 + i`, row 4): `measure_segment` gives 63.99218702310463 and `segment_bias(64) * 64` the same within 1e-9.
  The same test then asserts `segment_bias(1) == 0.0` and that `segment_bias(0)` raises `ValueError` whose `str` is exactly
  `subframes must be >= 1, got 0` (values in Contracts, `segment_bias`).
- size (test `mean_refuses_frames_of_different_size`): `a.pfm` is 2×2 (60 bytes) and `b.pfm` is 2×1, width × height
  (36 bytes), every value 1.0: `python3 -I -c "print(len(b'PF\n2 2\n-1.0\n')+2*2*12, len(b'PF\n2 1\n-1.0\n')+2*1*12)"`
  prints `60 36`. The test calls `mean_of([a, b])` in that order and passes only when it raises `ValueError` whose `str`
  is exactly `frame b.pfm is 2x1, expected 2x2`; no exception, or another text, fails it.
- Values (and each of the two elements of `centre`) are compared with `math.isclose(value, expected, rel_tol=1e-9)`: far above the summation error of the largest
  fixture, bounded by `python3 -c "print(96*96*2**-53)"` = `1.0231815394945443e-12`.
- In `test_09d_gaussian_is_not_a_disc` the predicted diameter is 24.0, `tolerance_px` is `2 * (24.0 - 23.880655650247846)`
  (twice the discretisation error of the disc fixture) and `flatness_tolerance` is `(2.0 - 4.0 / 3.0) / 2` (half the
  distance between a disc and a Gaussian). With these the disc fixture passes and the Gaussian fixture fails.

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/f17_accumulate.py` as a stub with every function of Contracts: `read_pfm` and `mean_of` return a
  1×1 image of zeros, `write_pfm` writes nothing, `luminance` returns its input's first channel, `moments`, `measure_disc`
  and `measure_segment` return their dicts (the keys of Contracts) with every number 0.0 and `centre` `[0.0, 0.0]`, `predicted_coc_px` returns 0.0, `predicted_blur_px`
  returns `(0.0, 0.0, 0.0)`, `segment_bias` returns 1.0, the two validators return `{"pass": True}`, and `main` returns 0.
  Write `tools/test_f17_accumulate.py` with the ten tests of the JSON block, the fixtures and the literals of Contracts.
  Capture files are written into a temporary folder by the test, byte by byte with `struct`, not with `write_pfm`.
  `tools/test_f17_accumulate.py` is a plain script, no `unittest`: it inserts its own folder into `sys.path`
  (`sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))`) before `import f17_accumulate` (`python3 -I` does not
  add the script's folder: `python3 -I -c "import sys; print(sys.flags.safe_path)"` prints `True`), defines the ten
  functions named exactly as the ids of the JSON `tests`, and its `main()` calls them in the order of the JSON block, each
  inside `try/except Exception` (an `AssertionError`, a `KeyError` on a stub's dict, a `ValueError` all count as one
  failure), each in a fresh `tempfile.TemporaryDirectory()`. The script prints one line `FAIL <name>: <reason>` per
  failing test (the reason is the assertion message or `<ExceptionType>: <text>`), in call order, and a last line `OK`
  (exit 0) or `FAILED <n>` (exit 1). Register it in `tests/f17/09d.cmake` with
  `f17_add_python(09d numpy tools/test_f17_accumulate.py)` (ctest `f17_09d_python`; the helper of ticket 02 applies the guard
  of the last anchor and the interpreter line of `{NPY}`).
- **Red:** `{NPY} tools/test_f17_accumulate.py` ends with `FAILED 10`: seven tests compare a literal of Contracts with a
  zero of the stub, `mean_refuses_frames_of_different_size` sees no `ValueError`, and `gaussian_is_not_a_disc` and
  `subframe_bias` see a validator that passes the image it must fail (the stub's `{"pass": True}` has no `expected_px`:
  reading it is a `KeyError`, counted as a failure by the `try/except Exception`). The first `FAIL` line is
  `test_09d_mean_is_accumulated_in_float64`.
- **Green:** after steps 2 to 4 it prints `OK`.
- **Stop if:** `uv` cannot provide numpy offline on the machine (the probe of `tests/CMakeLists.txt` then skips the test:
  report it, do not rewrite the tool without numpy); or a test passes against the stub.

### Step 2 — Reader, writer and mean
- **Do:** Write `read_pfm`, `write_pfm`, `mean_of` and the command `mean`.
- **Green:** the first three tests pass (`FAILED 7`).
- **Stop if:** the header at the first anchor differs from the one in Contracts.

### Step 3 — Predictions and moments
- **Do:** Add `luminance`, `moments`, `predicted_coc_px`, `predicted_blur_px`, `measure_disc` and `measure_segment`.
- **Green:** the tests `predicted_coc`, `disc_diameter_and_flatness`, `point_footprint_variance`, `segment_length` and
  `predicted_blur` pass (`FAILED 2`).
- **Stop if:** a measured value of a fixture differs from its literal by more than the relative tolerance 1e-9 while the
  formula is the one of Contracts (report both values: the literal or the fixture is then wrong).

### Step 4 — Validators and their commands
- **Do:** Add `segment_bias`, `validate_disc`, `validate_segment` and the commands `disc` and `segment`.
- **Green:** `{NPY} tools/test_f17_accumulate.py` prints `OK`.
- **Stop if:** the Gaussian fixture passes `validate_disc` with the tolerances of Contracts; or the 4-point fixture
  measures a length that differs from 11.618950038622252 by more than 1e-9 (the derivation of the bias is then wrong for
  the fixture: report both values, do not adjust the literal).

## Done when
ctest `f17_09d_python` passes (`{NPY} tools/test_f17_accumulate.py` → `OK`, 10 tests; writer, L1). Nothing runs on the
device: the first accumulated captures are produced by the reference tickets of depth of field and of motion blur. The
disc validator is used by ticket 27; the bias of a real shutter accumulation is confirmed by the key of the motion-blur
lane whose evaluator calls `validate_segment`, `motion-blur-object-reference` of ticket 37 (Contracts, "Who calls the
validators").

## Out of scope
Rendering and accumulating the sub-frames (`--post-reference lens:<n>` and `shutter:<n>` with
`--capture-linear-accumulate`: ticket 09e and the reference tickets). The tolerances of a real capture and the number of
sub-frames (the reference tickets, from their rehearsal). A bias formula for a finite number of lens samples (it depends on
the sample pattern: the tolerance of the disc comes from the rehearsal). Comparing an effect with the
accumulated image (the gate tickets). The clamp of the maximum radius of D06.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `test_09d_mean_is_accumulated_in_float64`, which fails by value against the stub (0.0 instead of
  0.3333333333333333); the script calls the tests in the JSON order, counts every exception as a failure and ends with
  `FAILED 10`.
- Command that proves the ticket is written: `{NPY} tools/test_f17_accumulate.py` printing `OK` (ctest `f17_09d_python`).
- A reference is one engine-accumulated capture; this tool validates it and never replaces the engine's mean.
- Stops: no offline numpy; a capture header that differs; a fixture value that differs from its literal; a Gaussian that
  passes as a disc.
