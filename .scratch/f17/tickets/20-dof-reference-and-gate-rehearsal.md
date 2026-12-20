```json plan-ticket
{
 "id": "20",
 "title": "Depth-of-field reference: numpy thin-lens model of a layered scene, the model of the engine algorithm, the metrics, and the CPU rehearsal of DOF-1, DOF-4, DOF-5 and DOF-7",
 "epic": "F17.2",
 "kind": "reference",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "its helper f17_add_python(<id> numpy <script>) registers the ctest f17_20_python with the interpreter {NPY} resolves to, and its glob includes tests/f17/20.cmake"
  },
  {
   "id": "08d",
   "why": "it owns tools/f17_fixtures.py; the rehearsal builds the focus chart with fixture('focus-chart', 1920, 1080) and re-implements no fixture (rule R4, open item G9)"
  },
  {
   "id": "04",
   "why": "the lens formulas and their default values are frozen there; the first test compares this model with the literal 2.3304314167552147 of that ticket"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D06",
  "D07",
  "D15",
  "D18"
 ],
 "lane": "dof",
 "owns": [
  "tools/f17_reference_dof.py",
  "tools/test_f17_reference_dof.py",
  "tests/f17/20.cmake",
  ".scratch/f17/rehearsal/DOF-1.json",
  ".scratch/f17/rehearsal/DOF-4.json",
  ".scratch/f17/rehearsal/DOF-5.json",
  ".scratch/f17/rehearsal/DOF-7.json"
 ],
 "anchors": [
  {
   "file": "tools/f12_reference.py",
   "find": "def read_pfm(",
   "why": "the numpy PFM reader (float32 array of shape height x width x 3, top row first) that load_capture wraps; never re-implemented"
  },
  {
   "file": "src/renderer/history_registry.cpp",
   "find": "return {halton(i, 2) - 0.5f, halton(i, 3) - 0.5f};",
   "why": "the jitter sequence of the temporal scaler (sample index modulo 16, plus 1; bases 2 and 3; minus one half) that jitter_sequence() transcribes for the model of DOF-7"
  }
 ],
 "tests": [
  {
   "id": "test_20_coc_radius_at_the_fixture_depths",
   "level": "L1",
   "mutant": "use distance / focus in place of focus / distance: the radius at 6 m is -25.387718 instead of 12.693859"
  },
  {
   "id": "test_20_aperture_pattern_literals",
   "level": "L1",
   "mutant": "omit the square root of u1: sample 0 of 64 is (0.007812, 0) instead of (0.088388, 0)"
  },
  {
   "id": "test_20_layers_are_grouped_by_distance_near_to_far",
   "level": "L1",
   "mutant": "sort the distances far to near: the first layer of the 2 x 2 chart is at infinity instead of 1.5 m"
  },
  {
   "id": "test_20_ideal_point_is_a_uniform_disc",
   "level": "L1",
   "mutant": "shift each layer by its diameter times the sample: the measured rms radius is 17.95 instead of 8.98"
  },
  {
   "id": "test_20_near_edge_profile_is_the_disc_segment",
   "level": "L1",
   "mutant": "composite the layers back to front: the value 6.5 px outside the edge is 0 instead of 0.1892"
  },
  {
   "id": "test_20_algorithm_keeps_a_uniform_far_field",
   "level": "L1",
   "mutant": "divide the far sum by the sample count instead of the weight sum: the red value is 0.001389 instead of 0.2"
  },
  {
   "id": "test_20_algorithm_reproduces_the_kernel_literals",
   "level": "L1",
   "mutant": "mirror the near offsets: the triangle alpha is 0.183476 instead of 0.214038"
  },
  {
   "id": "test_20_mutants_change_only_their_target",
   "level": "L1",
   "mutant": "make mutant='dof-unnormalised' a no-op: the energy ratio of the uniform far field is 1 instead of 0.909091"
  },
  {
   "id": "test_20_depth_lookup_model_widths",
   "level": "L1",
   "mutant": "apply the jitter with the opposite sign: the width at scale 0.75 is 0.7266 instead of 0.3333"
  },
  {
   "id": "test_20_metrics_on_constructed_images",
   "level": "L1",
   "mutant": "return the second moment without the square root in rms_radius: 25 instead of 5"
  },
  {
   "id": "test_20_record_has_the_six_fields",
   "level": "L1",
   "mutant": "store max(value, noise) * control_value without the square root: the threshold of the first case is 0.01 instead of 0.1"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
One numpy module computes (a) the exact thin-lens image of a scene made of fronto-parallel layers, (b) the image the engine
algorithm of ticket 22 must produce for the same scene, and (c) every metric of the gates DOF-1 … DOF-7; the same script
rehearses DOF-1, DOF-4, DOF-5 and DOF-7 on the CPU (method rule M2) and writes one record per gate in
`.scratch/f17/rehearsal/` (conventions rule R4).

## Contracts
The module includes no file under `src/` or `shaders/`. Arithmetic is float64. An image is an array (height, width, 3);
`image[y, x]` is the pixel whose centre is (x + 0.5, y + 0.5), origin top-left, y down. A **radius** is signed, in output
pixels, negative in front of the focus plane. A region `roi` is a tuple `(x0, y0, x1, y1)`, `x1` and `y1` excluded.
numpy is imported at module level; `{NPY}` is the interpreter (ticket 00a). The module imports its siblings at module
level, `read_pfm` and `write_pfm` from `tools/f12_reference.py` (stdlib imports only at its top) and `fixture` from
`tools/f17_fixtures.py`; before those imports it inserts its own folder, `sys.path.insert(0,
str(Path(__file__).resolve().parent))`, because it is itself run as a script under `python -I`, which adds no script
folder to `sys.path` (conventions R13; the pattern of ticket 30).

Decisions: D06 (physical lens), D07 as amended on 2026-12-13 (the gather reads a prefilter mip chain), D15 (two tiers: this
ticket is tier A and the model the tier-B references are checked with), D18 (float storage), D01 as amended (the de-jittered
depth lookup is the baseline; DOF-7 measures accuracy only).

**Lens (decision D06).** `focal_length(fov_y_deg, sensor_h) = sensor_h / (2 tan(fov_y / 2))`;
`coc_scale_px(fov_y_deg, sensor_h, f_number, focus, height) = (f / f_number) · f / (focus − f) · height / sensor_h`;
`radius_px(scale, distance, focus, max_radius) = clamp(0.5 · scale · (1 − focus / distance), ±max_radius)` (`distance` may be
`inf`; a scalar or an array). The formula and its sign (negative in front of the focus plane) are those of [R125]
slide 13, `CoC(z) = (1 − P / z) · MaxBgdCoC` with `MaxBgdCoC = A · F / (P − F)`, which equals D06 term by term
(`research/depth-of-field.md`, keys D1 and D2); it is a diameter on the sensor (key D3), whence the factor 0.5 of the
radius. Fixture lens `LENS = dict(fov_y_deg=20, sensor_h=0.024, f_number=1.4, focus=3.0)` at
1920 × 1080; module constants `MAX_RADIUS = 32.0`, `RINGS = 3`, `NEAR_PLANE = 0.05` (the near plane the fixtures of ticket
08d state their depth for):
`python3 -c "import math; h=0.024; f=h/(2*math.tan(math.radians(10))); A=f/1.4; s=3.0; S=A*f/(s-f)*1080/h; print(repr(S), repr(S/2*(1-s/6)), repr(S/2*(1-s/2)), repr(S/2*(1-s/1.5)), repr(S/2))"`
→ scale 50.77543649044635; radius 12.693859122611588 at 6 m, −12.693859122611588 at 2 m, −25.387718245223176 at 1.5 m,
25.387718245223176 at infinity. Why not the default lens: its scale is 2.3304314167552147 (ticket 04), a blur of one pixel.
That default lens is `fov_y_deg=60, sensor_h=0.024, f_number=2.8, focus=3.0` at `height=1080` (ticket 04, its lens
literal; the 60° field of view is the `--fov-y` default), and test 1 also asserts
`coc_scale_px(fov_y_deg=60, sensor_h=0.024, f_number=2.8, focus=3.0, height=1080)` = 2.3304314167552147 within 1e-12
(`python3 -I -c "import math; h=0.024; f=h/(2*math.tan(math.radians(30))); print(repr((f/2.8)*f/(3.0-f)*1080/h))"`
→ `2.3304314167552147`).
The option words of this lens are `--fov-y 20 --lens-sensor-height 24 --lens-f-number 1.4 --lens-focus-distance 3`
(ticket 03a; the sensor height is given in millimetres); the module exports them as the list `LENS_ARGV`.

**Aperture pattern (the same definition as ticket 21, typed again here on purpose: the two are tied by the literals).**
`aperture(i, n, blades=0, rotation=0.0)`: `u1 = (i + 0.5) / n`, `u2 = ((i · 2654435769) mod 2^32 >> 8) / 2^24`; circle
`sqrt(u1) · (cos 2πu2, sin 2πu2)`; polygon with `x = u2 · blades`, `k = floor(x)`, `t = x − k`:
`sqrt(u1) · ((1 − t) V(k) + t V(k + 1))`, `V(k) = (cos(rotation + 2πk / blades), sin(…))`. Literals, n = 64, recomputed on
2026-12-13 with a standard-library transcription of these formulas (the same values as ticket 21): sample 0 →
(0.088388, 0); sample 1 → (−0.112886, −0.103413); sample 1 with six blades → (−0.098883, −0.093895); sample 0 and
sample 1 with five blades at `rotation = math.radians(10)` → (0.087046, 0.015348) and (−0.090277, −0.112384), and with
the rotation negated (the mutant that turns the polygon the wrong way, review finding 21-r2 m1) → (0.087046, −0.015348)
and (−0.123271, −0.074730) — the pentagon literals of ticket 21, by its quoted one-liner; gate DOF-9 runs at this
rotation and its reference model `ideal(…, blades=5, rotation=math.radians(10))` uses this function. The mutant value of
sample 0 is `0.5 / 64` = 0.007812. Tolerance 1e-6.

**Layered scene.** `layers`: a list ordered near to far of `dict(distance, coverage (H, W) in [0, 1], colour (H, W, 3))`;
the last layer has coverage 1. A layer may also carry `blended=True`: a surface that writes no depth (decision D08; the
pane of ticket 26, whose coverage is its alpha). `pinhole(layers)` composites front to back; `depth_of(layers,
near_plane=NEAR_PLANE)` is `near_plane / distance` of the first layer that is not `blended` and whose coverage is ≥ 0.5
(0 for `inf`).
`layers_from_fixture(fx)` builds the list from a dict of ticket 08d (`fx["color"]`, `fx["distance"]`, both converted to
float64; distance 0 means infinity): one layer per distinct positive distance, in increasing order, with
`coverage = (distance == d)` and `colour = color`; then one last layer at `inf` with coverage 1 everywhere and
`colour = color` where `distance == 0`, zero elsewhere. For the focus chart that is five layers at 1.5, 2, 3, 6 m and
infinity.

**Ideal image (decision D15, the model of the accumulation reference).**
`ideal(layers, lens, n, scale_height=1080, max_radius=MAX_RADIUS, blades=0, rotation=0.0)`. **The lens scale is not
the image size** (cold read 20-r2): the image size is the shape of the layers' arrays, and the radius of a layer at
distance `d` is `radius_px(coc_scale_px(**lens, height=scale_height), d, lens["focus"], max_radius)`. The default
`scale_height` is the height of the chart the fixture lens is stated for (1920 × 1080 above), so a small test image is a
crop of the 1080-line lens and its radii are those of the chart (12.693859122611588 at 6 m); the command line passes
`scale_height=H`, the output height, as `algorithm` does through `coc_scale_px(height=H, …)` (section B: `cocScalePx`
is for the output height). For each sample `p = aperture(i, n, …)`
every layer is translated by `radius · p` pixels (its coverage and its coverage × colour, bilinear; outside the image zero,
except the last layer, which repeats its edge), the translated layers are composited front to back, and the n images are
averaged. A point at radius r therefore moves by `r · p`, exactly as the camera of ticket 21 moves it. Closed forms the
tests use:
- a unit impulse on a far layer over black becomes the n points `r · p_i`; because `mean(u1) = 0.5` exactly, their rms
  distance is `r / sqrt(2)`; the bilinear translation adds at most 0.5 px² to the second moment
  (`python3 -c "import math; R=12.693859122611588; print(R/math.sqrt(2), math.sqrt(R*R/2+0.5)-R/math.sqrt(2), 2*R/math.sqrt(2))"`
  → 8.975913865025372, bound 0.027809237800187958, mutant 17.951827730050745);
- an opaque near half plane of radius R over a uniform background covers, at distance `u · R` outside its edge, the
  fraction `0.5 − (u·sqrt(1 − u²) + asin u) / π`. The test case: a 128 × 64 image, a white layer at 2 m covering the pixels
  `x < 64` over a black last layer, `ideal(layers, LENS, 1024)` (n = 1024, the default `scale_height` 1080, so
  R = 12.693859122611588 and not the radius of a 64-line lens), read at pixel (70, 32), whose centre is 6.5 px outside the edge. The value of
  the 1024-sample pattern there (the bilinear translation of a step is `clamp(shift − 6, 0, 1)`) and the closed form, by
  `python3 -I -c "import math; R=12.693859122611588; n=1024; c=sum(min(1.0,max(0.0,-R*math.sqrt((i+.5)/n)*math.cos(2*math.pi*((i*2654435769%2**32>>8)/2**24))-6.0)) for i in range(n))/n; u=6.5/R; print(c, 0.5-(u*math.sqrt(1-u*u)+math.asin(u))/math.pi)"`
  → `0.1892200087779462 0.1888798543348243`. The test compares the image value with 0.189220 within 1e-6 (the pattern is
  deterministic) and with the closed form within 0.002.
- **Open item F11 — how far the n-sample pattern is from the closed form is never typed.** The subcommand `noise` prints,
  for n = 64, 256 and 1024, the largest `|pattern − closed form|` of that edge profile over the pixels −14 … +13 from the
  edge (the test case above: R = 12.693859122611588, the pattern value computed as in the quoted one-liner):
  **open:`{NPY} tools/f17_reference_dof.py noise`**. Output: exactly three lines, n ascending, each
  `noise n <n> max_abs <e>` with `<n>` an integer and `<e>` printed with `repr` (for example the shape
  `noise n 64 max_abs <e>`); nothing else on stdout, exit 0. The table is information for the reader of a record (how far an
  n-sample reference can be from the exact image at an edge); it does not choose the sample count. Ticket 27 chooses n
  by its own rule: the first of 64 and 256 for which every row of its records passes `margin_ok`
  (`rehearse-scenes`). The drafting values that an earlier version of this ticket typed came
  from a scratch script that no longer exists; they are withdrawn.

**Algorithm model.** The model is written from the appendix at the end of Contracts (sections A to G: the formulas of
ticket 22 and the lookup of ticket 25, repeated there in full), never from the C++ source, and has the same
decomposition as the header so that the kernel literals can be replayed:
- `sample_table(rings, blades=0, rotation=0.0)` → array (M, 4) of `(x, y, t, area)` (section C of the appendix).
- `gather_far(layers, hx, hy, rings, mutant=None)` and `gather_near(layers, hx, hy, tile_radius, rings, mutant=None)`
  (section E of the appendix, kernels 5 and 6) take an accessor object with the methods `far_layer(x, y, lod)`, `near_layer(x, y, lod)`,
  `radii(x, y, lod)` and `sample(m)`; the tests pass analytic accessors (each region of colour `c` and radius `r` returns,
  at any `lod`, what the prefilter of section E, kernel 1, writes for a uniform block of that region: `far_layer` =
  `(f·c, f)`, `near_layer` = `(n·c, n)`, `radii` = `(f·max(r, 0), n·max(−r, 0), 0, 0)` with `f = dofFarWeight(r)`,
  `n = dofNearWeight(r)`; outside every region zero), `algorithm` passes texture accessors (trilinear,
  zero border, over the box mip chain on the padded size, defined below). Shapes: `hx` and `hy` are integer numpy
  arrays of one shape (Python ints are accepted as 0-d), `tile_radius` an array of that shape or a scalar, `rings` an
  int; the three layer methods receive float64 arrays `x`, `y`, `lod` of that shape and return float64 arrays of that
  shape + (4,); `sample(m)` returns row `m` of `sample_table(rings, blades, rotation)`, a float64 array of shape (4,)
  read as `s[0]` = `s.x`, `s[1]` = `s.y`, `s[2]` = `s.t`, `s[3]` = `s.area` of the appendix. Each gather loops over `m`
  in Python and is vectorised over the pixels (the early `return zero` of kernels 5 and 6 applies per element, with
  `numpy.where`); it returns a float64 array of shape `numpy.broadcast(hx, hy).shape + (4,)`, shape (4,) for scalars.
- Texture accessors of `algorithm` (the samplers of ticket 24, section A: `coord::normalized`, `address::clamp_to_zero`,
  `filter::linear`, the layer sampler also `mip_filter::linear`). With `L = dofMipLevels(max_radius, rings)` and, per
  axis, `P = dofPaddedSize(dofHalfSize(size), L)`, level `l` (0 … L − 1) of a layer texture is an array
  `(P_y >> l, P_x >> l, 4)`: level 0 is `dofPrefilter` at every texel of the padded size (a texel wholly outside the
  image is zero), level `l + 1` is `dofReduce` of level `l`. The bilinear read of level `l` at a continuous half-pixel
  coordinate (x, y) is `u = x / 2^l − 0.5`, `v = y / 2^l − 0.5`, `i = floor(u)`, `j = floor(v)`, `a = u − i`,
  `b = v − j`, weights `(1 − a)(1 − b)`, `a(1 − b)`, `(1 − a)b`, `ab` on the texels (i, j), (i + 1, j), (i, j + 1),
  (i + 1, j + 1); a texel outside `[0, P_x >> l) × [0, P_y >> l)` reads zero (the zero border is the edge of the padded
  texture, not of the image; the padding texels inside it hold the zeros the prefilter wrote). The trilinear read at
  `lod` is `λ = clamp(lod, 0, L − 1)`, `l0 = floor(λ)`, `l1 = min(l0 + 1, L − 1)`, `g = λ − l0`, result
  `(1 − g) · bilinear(l0) + g · bilinear(l1)`. The radii texture is stored with four channels, the last two zero (no
  kernel reads them). The gathers run at every half pixel `(hx, hy)` of `[0, dofHalfSize(W)) × [0, dofHalfSize(H))`
  (not the padded size); `far_blur` and `near_blur` are those results, arrays `(dofHalfSize(H), dofHalfSize(W), 4)`,
  read by the blur accessor of the composite bilinearly at level 0 with `u = x − 0.5`, `v = y − 0.5`, zero outside the
  half size. `tiles` is `(dofTileCount(dofHalfSize(H)), dofTileCount(dofHalfSize(W)))` of `dofTileMax`; the near radius
  of a half pixel is `dofNearRadius` with `reach = dofTileReach(max_radius)`. The composite runs at every output pixel
  with `sharp = scene[y, x]` and `r = radius[y, x]` as stored. The returned `far_layer`, `near_layer`, `radii` are level
  0 (padded size); `out` is (H, W, 3).
- `algorithm(scene, radius, max_radius=MAX_RADIUS, rings=RINGS, blades=0, rotation=0.0, storage='half',
  weights='exact', mutant=None)` returns `dict(out, far_blur, near_blur, far_layer, near_layer, radii, tiles)`:
  prefilter, mip chain, tile maximum and reach, the two gathers, the composite. `radius` is an (H, W) array.
  `storage='half'` rounds every stored texture with `astype(numpy.float16).astype(numpy.float64)` right after it is
  written: the radius (the R16Float `coc` transient of ticket 23) before the prefilter reads it, every level of the three
  layer textures (level `l + 1` is reduced from the rounded level `l`, then rounded), the tile maximum, the two blur
  textures and `out` — every transient of ticket 23 is a half-float format; the input `scene` is used as given.
  `'exact'` stores float64. `weights='q8'` rounds
  the two bilinear weights and the level fraction of every texture accessor (the three layer textures in the gathers,
  the two blur textures in the composite) to multiples of 1/256 (a weight `a` becomes `round(a · 256) / 256` and its partner `1 −` that, so the weights still
  sum to 1), the weight precision a hardware sampler may have (the lens lane models its chromatic-aberration resample
  the same way, ticket 40b); `'exact'` leaves them in float64. Decision D11 as amended on 2026-12-17 takes the look
  table of the grading lane off the hardware filter (tetrahedral, computed in the kernel, because [R126] tables are
  authored for it); it does not concern this model: the depth-of-field layers are not an authored table and the gathers
  keep the hardware trilinear filter of ticket 24, whose weight precision `'q8'` bounds and row `twin` of DOF-1 measures.
- `depth_texel(output_coord, render_to_output, jitter, extent, mutant=None)` is `dofDepthTexelCoord` (section G) on an
  integer array; `radius_from_depth(depth, scale, focus, near_plane, max_radius, width, height, jitter=(0.0, 0.0),
  mutant=None)` builds the (height, width) radius of the output pixels from a render-resolution `depth` array with that
  lookup and `dofCocRadius` of section B (`render_to_output` = render size / output size per axis).
- `jitter_sequence(count=16)` → the list of `(halton(i, 2) − 0.5, halton(i, 3) − 0.5)` for i = 1 … count (second anchor);
  the first, second and sixteenth are (0, −0.166667), (−0.25, 0.166667), (−0.46875, 0.092593)
  (`python3 -I -c "H=lambda i,b,f=1.0,v=0.0: v if i==0 else H(i//b,b,f/b,v+(f/b)*(i%b)); print([(H(i,2)-0.5, round(H(i,3)-0.5,6)) for i in (1,2,16)])"`).
- `lookup_widths(scale, direction, steps=3000)` → `(misclassified width, flicker width)` of the one-dimensional model
  quoted in section G (`direction` 1 = the lookup, 0 = without the jitter, −1 = the wrong sign), written with
  `depth_texel`.
- Mutants, named exactly as the corruptions of `--debug-post-corrupt` (the table of the appendix): `coc-sign`,
  `dof-radius-half`, `dof-near-bleed`, `dof-far-bleed`, `dof-unnormalised`, `dof-radius-quantise`, `dof-depth-jitter`.
  `MUTANTS` is that tuple; any other name raises `ValueError`.
- `decode_coc(image, max_radius)` = `(image[..., 0] − image[..., 1]) · max_radius`: the signed radius of a capture of
  signal 25 (`post-coc`, the view `coc`; encoding stated in section E, kernel 8).
- `load_capture(path)` = `read_pfm(path)` of the first anchor converted to float64.

**Metrics** (pure functions; the runner of ticket 27 imports them):
- `rms_radius(image, centre, roi)`: `sqrt(Σ I · |x − centre|² / Σ I)` over the roi, I = the mean of the channels, x the
  pixel centre.
- `disc_error(image, centre, radius, roi)`: `Σ |I − D| / Σ D` over the roi, I = the mean of the channels, with D the
  area-sampled uniform disc of the same energy: `A(x, y)` = the fraction of the 16 × 16 sub-sample points
  `(x + (i + 0.5) / 16, y + (j + 0.5) / 16)`, i, j = 0 … 15, of pixel (x, y) whose distance to `centre` is ≤ `|radius|`,
  and `D = A · Σ_roi I / Σ_roi A` (so `Σ D = Σ I`).
- `energy_ratio(a, b, roi=None)`: `Σ_roi a / Σ_roi b` over the three channels (the whole image when `roi` is None).
- `leak(image, roi, channel, level)`: `max over the roi of image[…, channel] / level`.
- `stripe_contrast(image, roi, period)`: with `c(x)` the mean over the rows of the roi of the luminance column profile
  (luminance = the mean of the channels), `(max c − min c) / (max c + min c)` over whole periods.
- `relative_l1(image, reference, roi=None)`: `Σ_roi |image − reference| / Σ_roi reference`.
- `step_mismatch(images, references, roi=None)`: with `D_k = mean_roi |I_{k+1} − I_k|` and `E_k` the same for the references:
  `max_k |D_k − E_k| / mean_roi(reference_k)`.
- `misclassified_width(radius_frames, radius_native, threshold_px=1.0)`: the mean over the frames of the number of pixels
  with `|radius − radius_native| > threshold_px`, divided by the edge length L = the number of horizontally or vertically
  adjacent pixel pairs of `radius_native` that differ by more than 8 px. Guard: `assert L > 0, "radius_native has no
  depth edge"` before the division (cold read 20-r2: a scene whose radii differ by 8 px or less has no edge to measure).
- `flicker_width(radius_frames, radius_native)`: the number of pixels whose radius differs by more than 8 px between at
  least two frames, divided by the same L (the same guard).

Literals of the metric test (built by the test, no fixture):
- `rms_radius`: a 33 × 33 zero image with 1 at the pixels (13, 12), (19, 12), (13, 20), (19, 20), centre (16.5, 16.5), the
  whole image as roi → 5 (each pixel centre is 3 and 4 away: `python3 -c "import math; print(math.hypot(3, 4), 3*3+4*4)"`
  → `5.0 25`).
- `disc_error`: a 33 × 33 image that is 1 where the pixel centre is at distance ≤ 5 from (16.5, 16.5) and 0 elsewhere,
  centre (16.5, 16.5), radius 5, the whole image as roi → 0.1475 within 1e-6 (the mutant that tests only the pixel
  centre, one sub-sample, gives 0), by
  `python3 -I -c "N=33; c=16.5; R=5.0; S=16; I=[[1.0 if (x+.5-c)**2+(y+.5-c)**2<=R*R else 0.0 for x in range(N)] for y in range(N)]; A=[[sum(1 for j in range(S) for i in range(S) if (x+(i+.5)/S-c)**2+(y+(j+.5)/S-c)**2<=R*R)/S/S for x in range(N)] for y in range(N)]; sI=sum(map(sum,I)); sA=sum(map(sum,A)); D=[[a*sI/sA for a in row] for row in A]; print(sI, sA, sum(abs(I[y][x]-D[y][x]) for y in range(N) for x in range(N))/sum(map(sum,D)))"`
  → `81.0 78.546875 0.14749979739038815` (no sub-sample point is at distance exactly 5: its offsets are odd
  multiples of 1/32).
- `energy_ratio(2·b, b)` → 2 for `b` = ones; with `a` a 4 × 4 image of ones that is 5 at pixel (3, 3) and `b` = ones,
  `energy_ratio(a, b, (0, 0, 2, 2))` → 1 and `energy_ratio(a, b)` → 1.25 (`python3 -c "print((15+5)/16)"` → `1.25`; the
  mutant that ignores the roi gives 1.25 for both). `leak`: an image that is 0.5 in channel 0 at one pixel of the roi and 0
  elsewhere, level 2 → 0.25. `relative_l1(b + 0.25, b)` with `b` = ones → 0.25.
- `stripe_contrast`: a 16 × 8 image (width 16) that is `grey(2)` where `(x // 4) & 1 == 0`, else `grey(0.125)`, period 8 →
  0.882353 (`python3 -c "print((2-0.125)/(2+0.125))"` → `0.8823529411764706`).
- `step_mismatch`: uniform 4 × 4 images of value 0, 1, 3 against uniform references 1, 2, 3 → 0.5 (D = 1, 2; E = 1, 1;
  the second step gives `|2 − 1| / 2`).
- `misclassified_width`: `radius_native` 8 × 8, −12 in the columns 0 … 3 and +12 in 4 … 7 (L = 8); two frames, the first
  equal to it, the second with column 4 set to −12 → (0 + 8) / 2 / 8 = 0.5; `flicker_width` of the same frames → 8 / 8 = 1.

**Records (conventions rule R4, literally).** `record(gate, command, value, control_value, noise, bound=False)` returns
`{"gate", "command", "value", "control_value", "noise", "threshold"}` with
`threshold = sqrt(max(value, noise) · control_value)` (a deviation: the correct result is near 0), or with `bound=True`
`threshold = sqrt(value · control_value)` (a metric whose correct value is not small: DOF-7 here, DOF-2 and DOF-3 in
ticket 27). `margin_ok(value, control_value, noise, threshold, bound=False)` is the acceptance rule of a row:
`control_value >= 9 · max(value, noise)` for a deviation; `threshold − value >= 3 · noise and control_value − threshold >=
3 · noise` for a bound. For a gate with rows, `value`, `control_value`, `noise` and
`threshold` are objects with one number per row name (the form `threshold_value` of ticket 00b accepts); `record` takes
dicts and applies the formula per row. Literals: `record("X", "cmd", 0.02, 0.5, 1e-4)["threshold"]` → 0.1, the mutant gives
0.01; `record("X", "cmd", 0.0, 0.01, 1e-6)["threshold"]` → 0.0001; `record("X", "cmd", 0.02, 0.5, 0.2, bound=True)
["threshold"]` → 0.1 (the noise does not enter)
(`python3 -I -c "import math; print(math.sqrt(0.02*0.5), 0.02*0.5, math.sqrt(1e-6*0.01))"` → `0.1 0.01 0.0001`);
`margin_ok(0.02, 0.5, 1e-4, 0.1)` is true and `margin_ok(0.02, 0.5, 0.2, 0.1, bound=True)` is false.
`command` in every record is the literal string `{NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal`,
with the placeholder `{NPY}` written as these five characters, braces included, never the resolved interpreter line (the
placeholder form of tickets 10, 30 and 40).

**Regions of the focus chart at 1920 × 1080** (ticket 08d: cells of 480 × 540; the far point is pixel (240, 270); cell
(1, 0) is in focus and red, cell (2, 0) is at 6 m and green; cell (0, 1) is at 1.5 m with vertical stripes of period 8 and
borders the in-focus grey cell (1, 1) at x = 480). Module constants; apart from the one border each region measures, every region is 64 px or more
away from the cell borders and from the image border, more than twice the largest radius of the chart, 25.39 px
(`ROI_ENERGY`, a sum and not a local measure, is the stated exception below):
- `ROI_FAR_POINT = (200, 230, 281, 311)`: 40 px on each side of the far point; its centre is (240.5, 270.5).
- `FAR_POINT_FILTER_M2 = 8.495838024352722` (px², amendment of 2026-12-20): the second moment that the stage adds to the
  disc of radius 12.693859122611588 at the far point, so the expected rms radius of row DOF-1 `radius` is
  `sqrt(12.693859122611588 ** 2 / 2 + FAR_POINT_FILTER_M2)` = 9.437312527235042 and not `12.693859122611588 / sqrt(2)`;
  derivation and command in section "Amendment 2026-12-20 (DOF-1 radius)".
- `ROI_FAR_LEAK = (962, 64, 1024, 476)`: the far green cell from 2 px to 64 px right of its border with the red cell.
- `ROI_NEAR_STRIPES = (456, 604, 480, 1016)`: the last three stripe periods of the near cell before its border.
- `ROI_ENERGY = (0, 0, 1920, 476)`: the whole top row of cells (the far cells (0, 0), (2, 0), (3, 0) and the in-focus red
  cell (1, 0)) down to 64 px above the near row (y = 540), the region of gate DOF-5. Why this region and not the whole
  image: the near cells (0, 1) at 1.5 m and (2, 1) at 2 m are composited OVER their neighbours by design (the near
  alpha of kernel 7 replaces the colour behind it, an occlusion), which conserves no energy, neither in the stage nor
  in the thin-lens image; a correct stage conserves energy only where the normalised far gather and the in-focus pass
  act. Inside the region every cell border (x = 480, 960, 1440) lies wholly within it, so energy that moves across one
  stays in the sum, and the image border is kept on three sides because the far gather is normalised (a correct stage
  loses nothing there); its edge y = 476 keeps the 64 px of the other regions from the near row and lies above the
  near reach: the tile of y = 540 starts at y = 512 and `dofNearRadius` with `dofTileReach(MAX_RADIUS)` = 1 adds the
  tile row above it, from y = 480 (section B, items 3 and 4).
  (`python3 -c "print(240-40, 270-40, 240+41, 270+41, 960+2, 960+64, 540-64, 480-24, 540+64, 1080-64)"` →
  `200 230 281 311 962 1024 476 456 604 1016`; `python3 -c "print(0, 0, 1920, 540-64, (540//32)*32, (540//32)*32-32)"` →
  `0 0 1920 476 512 480`.)

**Rehearsal (method rule M2).** `rehearse --out DIR` first creates `DIR` with its parents
(`Path(DIR).mkdir(parents=True, exist_ok=True)`; `.scratch/f17/rehearsal/` does not exist before the first run), then
builds `fx = fixture("focus-chart", 1920, 1080)` (ticket 08d),
`scene = fx["color"]`, `radius = radius_from_depth(fx["depth"], …)` with `LENS`, and three kinds of result: `v` = the model
with exact storage, `h` = with half storage (a correct RGBA16Float implementation), `m` = the named mutant with half
storage, and `hq` = half storage with `weights='q8'` (a correct implementation on a sampler with 8-bit weights). For a
metric `M`, the record row is `value = M(h)`, `control_value = M(m)`,
`noise = max(|M(h) − M(v)|, |M(hq) − M(v)|, 2^−24)`: the second term keeps a threshold from being tighter than the
filter precision of the device (review finding 20 m1; whether the device sampler has that precision is part of open
item F9 and is not assumed).

| Gate, row | Metric `M` of a result `c` | Mutant |
|---|---|---|
| DOF-1 `radius` | `abs(rms_radius(c.out, (240.5, 270.5), ROI_FAR_POINT) / sqrt(12.693859122611588 ** 2 / 2 + FAR_POINT_FILTER_M2) − 1)`: the far point against the disc plus the second moment of the stage's own filters (amended 2026-12-20, section "Amendment 2026-12-20 (DOF-1 radius)") | `dof-radius-half` |
| DOF-1 `twin` | `relative_l1(c.out, v.out)` over the whole chart (the row with which a device capture is compared with this model) | `dof-radius-half` |
| DOF-4 `far` | `leak(c.out, ROI_FAR_LEAK, 0, 2.0)`: the red of the in-focus cell inside the far cell | `dof-far-bleed` |
| DOF-4 `near` | `stripe_contrast(c.out, ROI_NEAR_STRIPES, 8)`: the sharp stripes showing through the blurred near cell | `dof-near-bleed` |
| DOF-5 | `abs(energy_ratio(c.out, scene, ROI_ENERGY) − 1)`: the energy of the top row of cells, where the stage must conserve it | `dof-unnormalised` |

`disc_error(h.out, (240.5, 270.5), 12.693859122611588, ROI_FAR_POINT)` of the far point is printed on its own line after
the two DOF-1 rows, without a threshold. Why DOF-5 sums `ROI_ENERGY` and not the image (cold read 20-r1, resolution
`dof5_resolution` of `.scratch/f17/cold-read/20-r1.json`): a reduced full-resolution numpy model of kernels 5 to 7 on the
chart (no half resolution, no mip chain; the script is the appendix "Reduced DOF-5 model" at the end of this ticket,
whose first argument is the folder that holds `f17_fixtures.py`; saved as `{OUT}/dof5_model.py` it runs as
`{NPY} {OUT}/dof5_model.py tools` from the worktree root) printed, over the whole image,
`value 0.004392994323611177 control 0.017281623554907033 control/value 3.9339052777789627 margin_ok False`, and over
`ROI_ENERGY` (its line `top-row y<476`) `value 0.00013455452623012398 control 0.0588376187720121 margin_ok True`, a
ratio of 437.2771427353112 (`python3 -I -c "print(0.0588376187720121/0.00013455452623012398)"`; rerun on 2026-12-20
with `uv run --offline --no-project --with numpy python -I`, the same four lines). That model is evidence for the region
only, not for the half-resolution mip-chain model `algorithm`: step 5's rehearsal replaces it, and the writer does not
need to rerun it. The whole-image error
is the near cells composited over their neighbours (an occlusion, not a loss of the far gather), which the mutant
`dof-unnormalised` does not touch. The same region is used by ticket 27 (`evaluate_chart_energy`) and ticket 29 (gate
DOF-5). For the `twin` row `M(v)` is 0, so its
`noise` is the larger of the storage noise `M(h)` (its `value`) and the storage-plus-sampler noise `M(hq)`.

DOF-7 is the one metric that is not a deviation (the two lookups differ by 23 % in one dimension, ticket 25). The
defect it measures is the one [R19] slide 40 names ("Any non-color values used after temporal AA will jitter and alias /
Depth!") and that [R134] removes with a temporal stabilisation of the radius (`research/depth-of-field.md`, row F10);
decision D01, as amended on 2026-12-13 and 2026-12-17, keeps the stage after reconstruction with the de-jittered lookup
as the baseline and the residual flicker as limit A2 (spike S5 measures the alternatives). It is
rehearsed on a synthetic scene built here: a 256 × 256 output image whose distance is 2 m where
`(x + 0.5 − 128) + (y + 0.5 − 128) / 16 + offset < 0` and 6 m elsewhere (a depth edge of slope 1 : 16, which crosses every
sub-pixel phase), render scale 0.75 (a 192 × 192 depth image), the 16 jitters of `jitter_sequence()`: the depth texel
(tx, ty) of a frame with jitter j holds the distance at the output position `((tx + 0.5 − j.x) / 0.75, (ty + 0.5 − j.y) /
0.75)`. **Lens of this scene (cold read 20-r2):** the 1080-line scale of the chart, not one of 256 lines: every radius
is `radius_from_depth(depth, coc_scale_px(**LENS, height=1080), LENS["focus"], NEAR_PLANE, MAX_RADIUS, 256, 256,
jitter=j, mutant=…)` with `depth = NEAR_PLANE / distance`, and the native radius of an output pixel is the same
`dofCocRadius` of the depth at its centre, so the two sides are −12.693859122611588 and +12.693859122611588 px, a
step of 25.387718245223176 px > 8 and L > 0; with the 256-line scale they would be ±3.0089147549894135 px, a step of
6.017829509978827 px, L = 0 and the guard of `misclassified_width` fails
(`python3 -I -c "S=50.77543649044635; f=lambda s,z: 0.5*s*(1-3.0/z); s256=S*256/1080; print(f(S,2), f(S,6), f(S,6)-f(S,2), f(s256,2), f(s256,6), f(s256,6)-f(s256,2))"`
→ `-12.693859122611588 12.693859122611588 25.387718245223176 -3.0089147549894135 3.0089147549894135 6.017829509978827`).
`W(offset, mutant)` = `misclassified_width` of the 16 radius images of `radius_from_depth` against that native radius. Record: `value = W(0, None)`, `control_value = W(0, "dof-depth-jitter")`,
`noise = max(|W(1/3, None) − W(0, None)|, |W(2/3, None) − W(0, None)|, 2^−24)`, written with `bound=True`. `flicker_width` of the same frames is printed without a threshold (declared
limit A2 of ticket 25).

`rehearse` prints eight lines, in this order: `DOF-1 radius …`, `DOF-1 twin …`, `DOF-1 disc_error <e>`, `DOF-4 far …`,
`DOF-4 near …`, `DOF-5 …`, `DOF-7 …`, `DOF-7 flicker_width <w>`. A row of a gate with rows (DOF-1, DOF-4) prints
`<gate> <row> value <v> control <m> noise <f> threshold <T>`; DOF-5 and DOF-7 have no rows and print the same line without
the row token, `<gate> value <v> control <m> noise <f> threshold <T>` (the form of tickets 10 and 40); numbers are
printed with `repr`. The command exits 1 with the line `MARGIN <gate> <row>` (`MARGIN <gate>` for DOF-5 and DOF-7) when
`margin_ok` is false for the row (a deviation: the correct result must be at most one third of T
and the mutant at least three times T; DOF-7: both gaps to the threshold at least three times the noise). Every number of the four records is `open:` until step 5 runs the command; no value
is typed in any ticket before.

**Mutant coverage (cold read 20-r2).** `test_20_mutants_change_only_their_target` checks six of the seven mutants
against the corruption literals of sections F and G (`dof-unnormalised`, `coc-sign`, `dof-radius-quantise`,
`dof-radius-half`, `dof-far-bleed`, `dof-depth-jitter`; step 4 lists the calls). `dof-near-bleed` has no literal
reachable through a public function (kernel 7 is not exported), so it is checked only by the margin line of row
DOF-4 `near` in step 5; the five mutants of the rehearsal table and of DOF-7 are checked a second time there: a mutant
that changes nothing gives `control_value` ≈ `value`, `margin_ok` false and a `MARGIN` line, a stop.

**Run time of `rehearse` (rule R10: a safety bound, not a measured threshold).** It makes seven full-chart `algorithm`
calls (`v`, `h`, `hq` and the mutants `dof-radius-half`, `dof-far-bleed`, `dof-near-bleed`, `dof-unnormalised`; DOF-7
calls only `radius_from_depth`). One call of the reduced model of the appendix, which does the same per-sample work
(49 taps of full-resolution bilinear reads instead of 49 taps of half-resolution trilinear reads of two textures),
took 25.75 s on 2026-12-20 on the M5 Max at a load average near 20 (`/usr/bin/time -p uv run --offline --no-project
--with numpy python -I <the appendix script> tools` → `real 25.75`); seven are 180.25 s and three times that is
540.75 s (`python3 -I -c "t=25.75; print(7*t, 3*7*t)"` → `180.25 540.75`). The bound of the step-5 command is
therefore 600 s (the R10 default, the next round value above): a run that has not finished by then is a stop.

Command line (`argparse`; a usage error exits 2; no other ticket starts `ideal` or `algorithm`, ticket 27 imports the
functions):
- `ideal --fixture NAME [--size WxH] --n N [--blades B] [--rotation-deg D] OUT.pfm`: `fx = fixture(NAME, W, H)` (default
  size 1920x1080), `ideal(layers_from_fixture(fx), LENS, N, scale_height=H, blades=B, rotation=math.radians(D))`
  (the lens scaled to the output height, as `algorithm` below), written with
  `write_pfm` of `tools/f12_reference.py`. It reads no PFM: a capture carries no distance, so the layers come from the
  fixture.
- `algorithm --fixture NAME [--size WxH] [--rings K] [--blades B] [--rotation-deg D] [--storage half|exact]
  [--weights exact|q8] [--mutant NAME] OUT.pfm`: `radius = radius_from_depth(fx["depth"], coc_scale_px(height=H,
  **LENS), LENS["focus"], NEAR_PLANE, MAX_RADIUS, W, H)` (the call of `chart_model` in ticket 27), then
  `algorithm(fx["color"], radius, …)["out"]` written with `write_pfm`. Defaults: `RINGS`, 0 blades, rotation 0,
  `half`, `exact`, no mutant.
- `literals` (prints as JSON the literals of sections F and G of the appendix evaluated by this model: ticket 22 compares
  its own literals with them). Output: one JSON object (`json.dumps(obj, indent=1)`), nothing else on stdout, exit 0;
  one key per bullet of section F and of the literal bullets of section G, in this order: `radius`, `weights`,
  `sizes`, `ring_radii`, `table`, `prefilter`, `tiles`, `far_gather`, `near_gather`, `offset_signs`, `composite`,
  `debug_view`, `corruptions`, `depth_texel`, `lookup_widths`; each value is a flat list of numbers, the values that
  bullet types in the order it types them (vectors flattened component by component, mutant values included where the
  bullet types them), computed by this model in float64 and not rounded.
- `noise` (output format under "Ideal image"), `rehearse --out DIR`.

**Test script (conventions R13 with its amendment of 2026-12-20, the stricter runner of the reference tickets, which wins
over the default of R13).** `tools/test_f17_reference_dof.py` is a plain script; before importing `f17_reference_dof` it
inserts its own folder, `sys.path.insert(0, str(Path(__file__).resolve().parent))`. It calls every function named
`test_20_*` in file order; an `AssertionError` prints `FAIL <name>: <message>`, any other exception prints
`BROKEN <name>: <ExceptionName>: <message>` (a broken test, not a red: a stop of the step). The last line is `OK` (exit 0)
or `FAILED <n>` (exit 1), `n` counting the FAIL and BROKEN lines. Every test asserts on a type, shape, key set or count
first, then on the numbers, so that it fails by assertion against the stubs of step 1; the tests build their own arrays
and import nothing from `tools/f17_fixtures.py`.

### Appendix — the algorithm, as tickets 22 and 25 specify it
The model of this ticket is written before the C++ header exists (ticket 22 is blocked by this ticket: its first step
compares its literals with `literals` of this module), and its writer has neither ticket 22 nor ticket 25. The text
below is therefore a word-for-word copy of the Contracts of ticket 22 (unit, constants, the paragraph "Sources of the
formulas and constants", corruption table, sections A to F) and of the lookup of ticket 25, made on 2026-12-13 and
brought up to date on 2026-12-18 (review findings 20 M1, 22-r2 m1: the sources paragraph and the case "gather offsets
keep the signs of the image axes and of the rotation"). A change of either ticket is a change of this appendix; ticket
22 says the same. How to read it in Python: `POST_FN` marks a function; `POST_MAX`, `POST_MIN`,
`POST_CLAMP`, `POST_FLOOR`, `POST_LOG2`, `POST_SQRT` are the ordinary operations; `post_f2/3/4` are vectors of 2, 3 and
4 numbers (`.xyz`, `.w` the usual parts); `u32` is an unsigned integer and `hx / 16` an integer division; "C++ only"
has no meaning here (the model implements those functions too); the model computes in float64 where the header uses
`float`, which is why the literals carry the tolerances written beside them.

- Unit: every radius is a **signed radius in output pixels** (negative in front of the focus plane). "Half pixel" = one
  texel of the half-resolution grid = 2 output pixels. Texel centres are at integer + 0.5.

Constants: `kDofSharpRadiusPx = 1.0f`; `kDofMinRings = 2`, `kDofMaxRings = 5`, `kDofDefaultRings = 3`
(**open:spike S3 of ticket P09 chooses the default among 2…5 from the measured cost**); `kDofMaxSamples = 121`;
`kDofTileSize = 16` (half pixels); `kDofMaxMipLevels = 5`; `kDofEpsilon = 1.0e-6f`; `kDofGroup = 16` (threadgroup edge);
`DOF_VIEW_NONE = 0`, `DOF_VIEW_COC = 1`, `DOF_VIEW_NEAR = 2`, `DOF_VIEW_FAR = 3` (what the pass `Post debug view` writes;
the values of `PostDebugView::None`, `Coc`, `DofNear`, `DofFar` of ticket 03a).

Sources of the formulas and constants (the rule decision D09 as amended on 2026-12-17 states for motion blur, applied to
this effect: every constant names its source or is a declared design choice). `[Rn]` are the keys of
`docs/RESEARCH_REFERENCES.md`; "note Dn" are the keys of `research/depth-of-field.md` (one digit or two, not decision
ids, which have two digits with a leading zero for the first nine, D01 … D20):
- the signed radius of section B: formula and sign (negative in front of the focus plane) are [R125] slide 13,
  `CoC(z) = (1 − P / z) · MaxBgdCoC`, `MaxBgdCoC = A · F / (P − F)`, "Foreground < 0 / Background > 0" (note D1; note
  D2: term by term decision D06); it is a diameter on the sensor (note D3), and the factor 0.5 makes it the radius in
  pixels that [R122] slide 98 works with (note D5); the clamp to the maximum radius is decision D06.
- separate near and far layers at half resolution, recombined at full resolution: [R125] slide 15, [R122] slide 92
  (notes D8, D13); the near field dilated by a tile maximum and its neighbours: [R122] slides 90 and 97, [R125] slides
  22–23 (notes D11, D12). `kDofTileSize` = 16 half pixels (32 output pixels: one tile spans the default maximum radius)
  is a declared design choice of decision D07; [R125] slide 22 and [R134] (`minMaxCoCTileSize = 8`) use 8 × 8 tiles
  (note D12).
- the weight `1 / max(ρ, 1)²` of kernels 5 and 6 has the form of `SampleAlpha` of [R122] slide 98: inversely
  proportional to the area of the sample's circle, capped near one pixel (notes D7, D9); the cap radius 1 px is a
  declared design choice of D07 (the source does not print `DOF_SINGLE_PIXEL_RADIUS`), and the factor π of that slide
  cancels in the normalised far gather. The factor `R²` of kernel 6 is the normalisation by `1 / SampleAlpha(tileMaxCoc)`
  of [R122] slide 99 (note D10).
- the cover term `ρ − R·t + 1` is the test "does the sample's circle overlap the pixel" of [R122] slide 91 (note D7)
  with a ramp of one pixel; that ramp, `kDofSharpRadiusPx = 1` and the layer ramps of section B are declared design
  choices of D07 (no source fixes them: [R122] slide 92 ramps over depth, [R125] slide 19 over the radius difference).
- the mip chain (`dofReduce`, `dofSampleLod`, `dofMipLevels`): [R125] slides 49 and 51, [R134] `dofMipCS` (notes D16,
  D17; verdict note D19). The box mean of `dofReduce` is a declared departure of D07 as amended: [R125] and [R122]
  weight HDR samples with the Karis average while reducing (notes D18, D19), which is not linear and loses impulse
  energy (gate DOF-5 measures the energy). `kDofMaxMipLevels = 5` is what the largest maximum radius, 64, needs with two
  or three rings (section F, sizes: 5 levels for 64 px), one more than "rare to need more than 4" of [R125] slide 51.
- ring count and ring radii: declared design choices of D07 (spike S3 chooses the count); the default three rings give
  the 49 taps at half resolution of [R122] slide 89 (note D6). The polygon of `dofApertureRadius` is analytic, as
  [R125] slide 126 recommends; `bladeRotation` turns the polygon image itself (not the blade rotation of [R125] slide
  120, which turns the bokeh by half its angle), and the blade curvature of [R125] slides 119–125 is not modelled:
  decision D06 has neither (note D21).
- the signs of the gather offsets (far subtracted, near added) follow from the thin-lens image of ticket 21, not from
  a source constant; `kDofEpsilon` and `kDofGroup` are numerical and dispatch constants with no effect on the image.

Corruptions (conventions, "Negative controls on the device" and rule R3). The ids are constants of this header; the names
are the words of `--debug-post-corrupt` that ticket 03a freezes in its closed list and ticket 23 maps to the ids
(`dofCorruptFromName`). No other name selects a depth-of-field corruption.

| id | constant | name of `--debug-post-corrupt` | deliberate error | honoured in |
|---|---|---|---|---|
| 0 | `DOF_CORRUPT_NONE` | (none) | — | — |
| 1 | `DOF_CORRUPT_COC_SIGN` | `coc-sign` | the radius changes sign | `dofCocRadius` |
| 2 | `DOF_CORRUPT_RADIUS_HALF` | `dof-radius-half` | both gathers use half the radius | `dofGatherFar`, `dofGatherNear` |
| 3 | `DOF_CORRUPT_NEAR_BLEED` | `dof-near-bleed` | the composite ignores the pixel's own near weight | `dofComposite` |
| 4 | `DOF_CORRUPT_FAR_BLEED` | `dof-far-bleed` | sharp pixels enter the far layer and every far sample covers | `dofPrefilter`, `dofGatherFar` |
| 5 | `DOF_CORRUPT_UNNORMALISED` | `dof-unnormalised` | the far gather divides by 1.1 times its weight sum | `dofGatherFar` |
| 6 | `DOF_CORRUPT_RADIUS_QUANTISE` | `dof-radius-quantise` | the radius snaps to multiples of 4 px | `dofCocRadius` |
| 7 | `DOF_CORRUPT_DEPTH_JITTER` | `dof-depth-jitter` | the depth lookup ignores the frame jitter | `dofDepthTexelCoord` (ticket 25) |

#### A. Sizes (all `POST_FN`)
- `u32 dofHalfSize(u32 size)` = `(size + 1) >> 1`.
- `u32 dofSampleCount(u32 rings)` = `1 + 4 * rings * (rings + 1)`: 25, 49, 81, 121 for 2, 3, 4, 5 rings.
- `float dofSampleLod(float radiusPx, u32 rings)` = `POST_LOG2(POST_MAX(radiusPx / (2 * rings + 1), 1.0f))`: the mip level
  whose texel equals the ring spacing in half pixels (`(radiusPx / 2) / (rings + 0.5)`).
- `u32 dofMipLevels(float maxRadiusPx, u32 rings)`: the smallest L in 1…5 with `2^(L-1) >= maxRadiusPx / (2 * rings + 1)`.
- `u32 dofPaddedSize(u32 halfSize, u32 mipLevels)`: `halfSize` rounded up to a multiple of `1 << (mipLevels - 1)`.
- `u32 dofTileCount(u32 halfSize)` = `(halfSize + 15) / 16`; `u32 dofTileReach(float maxRadiusPx)` = 2 when
  `maxRadiusPx > 32`, else 1 (a radius of 32 output pixels is 16 half pixels: one tile).

#### B. Radius and layers (all `POST_FN`)
- `float dofCocRadius(float depth, float cocScalePx, float focusDistance, float nearPlane, float maxRadiusPx, u32 corrupt)`:
  `r = 0.5f * cocScalePx * (1.0f - depth * focusDistance / nearPlane)`; `r = POST_CLAMP(r, -maxRadiusPx, maxRadiusPx)`;
  `COC_SIGN`: `r = -r`; `RADIUS_QUANTISE`: `r = POST_FLOOR(r / 4.0f + 0.5f) * 4.0f`. `depth` is the reverse-Z depth
  (`nearPlane / distance`, 0 at infinity); `cocScalePx` is the value of ticket 04 **for the output height**.
- `float dofFarWeight(float r)` = `POST_CLAMP(r - kDofSharpRadiusPx, 0, 1)`;
  `float dofNearWeight(float r)` = `POST_CLAMP(-r - kDofSharpRadiusPx, 0, 1)`. A pixel with |r| ≤ 1 is in neither layer.
- `post_f3 dofDebugCoc(float r, float maxRadiusPx)` = `(max(r, 0) / maxRadiusPx, max(-r, 0) / maxRadiusPx, 0)`.

#### C. Ring sample table
- `float dofRingRadius(u32 ring, u32 rings)` (`POST_FN`): 0 for ring 0, else `sqrt(ring² + 0.25) / (rings + 0.5)` — the
  root-mean-square radius of the annulus `[(ring − 0.5), (ring + 0.5)] / (rings + 0.5)`, which makes the second moment of the
  table `0.5 · (1 − 1/M²)` with M the sample count (a uniform disc has 0.5).
- **C++ only:** `float dofApertureRadius(float theta, u32 bladeCount, float bladeRotation)`: 1 for `bladeCount == 0`;
  otherwise with `w = 2π / bladeCount` and `p = (theta − bladeRotation) − w · floor((theta − bladeRotation) / w)`:
  `cos(π / bladeCount) / cos(p − π / bladeCount)` (regular polygon with its vertices on the unit circle, one vertex at
  `bladeRotation`).
- **C++ only:** `GPUDofSample dofSample(u32 index, u32 rings, u32 bladeCount, float bladeRotation)`: index 0 →
  `(0, 0, 0, κ)` with `κ = 1` for the circle and `(bladeCount / 2π) · sin(2π / bladeCount)` otherwise (polygon area / disc
  area). Index ≥ 1: ring `k` is the smallest k with `index < 1 + 4k(k + 1)`, `j = index − (1 + 4k(k − 1))` (0 … 8k − 1),
  `theta = 2π · (j + (k even ? 0.5 : 0)) / (8k)`, `q = dofApertureRadius(theta, …)`, `t = dofRingRadius(k, rings)`; result
  `(t·q·cos(theta), t·q·sin(theta), t, q²)`.
- **C++ only:** `void dofBuildSampleTable(GPUDofSample *out, u32 rings, u32 bladeCount, float bladeRotation)` writes
  `dofSampleCount(rings)` entries.

#### D. Abstract accessors (types the caller supplies, passed by value, all member functions `const`)
- `Scene`: `post_f3 colour(u32 x, u32 y)` (pre-exposed radiance at output pixel), `float coc(u32 x, u32 y)` (signed radius).
- `Layers`: `post_f4 farLayer(float x, float y, float lod)`, `post_f4 nearLayer(float x, float y, float lod)`,
  `post_f4 radii(float x, float y, float lod)` — the three prefilter textures at a continuous half-pixel coordinate, zero
  outside; `GPUDofSample sample(u32 index)`. (Metal: trilinear with a zero border, ticket 24. Twin: analytic fields.)
- `Tiles`: `float value(int tx, int ty)` — 0 outside the tile grid.
- `Blur`: `post_f4 farBlur(float x, float y)`, `post_f4 nearBlur(float x, float y)` — bilinear, zero outside.

#### E. Kernels (all `POST_FN` templates)
1. `struct DofPrefilterTexel { post_f4 farLayer; post_f4 nearLayer; post_f4 radii; }` and
   `dofPrefilter(Scene scene, u32 hx, u32 hy, u32 width, u32 height, u32 corrupt)`: over the up to four output pixels
   `(2hx + i, 2hy + j)`, i, j ∈ {0, 1}, that are inside `width × height`, with `r = scene.coc(…)`, `c = scene.colour(…)`,
   `f = dofFarWeight(r)` (`FAR_BLEED`: `f = 1 − dofNearWeight(r)`), `n = dofNearWeight(r)`:
   `farLayer = ¼ Σ (f·c, f)`, `nearLayer = ¼ Σ (n·c, n)`, `radii = (¼ Σ f·max(r, 0), ¼ Σ n·max(−r, 0), 0, 0)`.
   A texel wholly outside the image is zero. The divisor is always 4 (a missing pixel weighs zero).
2. `post_f4 dofReduce(Level level, u32 x, u32 y)` with `Level::texel(u32 x, u32 y)`: the mean of the four texels
   `(2x + i, 2y + j)` of the finer level (the padded size guarantees that the four exist).
3. `float dofTileMax(Scene scene, u32 tx, u32 ty, u32 width, u32 height)`: the maximum over the output pixels
   `x ∈ [32tx, 32tx + 32) ∩ [0, width)`, `y` likewise, of `−r` where `−r > kDofSharpRadiusPx`, else 0 (loop bound 32 × 32).
4. `float dofNearRadius(Tiles tiles, u32 hx, u32 hy, u32 reach)`: the maximum of `tiles.value(hx / 16 + i, hy / 16 + j)` for
   i, j ∈ [−reach, reach] (loop bound 5 × 5, entries beyond `reach` skipped).
5. `post_f4 dofGatherFar(Layers layers, u32 hx, u32 hy, u32 rings, u32 corrupt)`, with `cx = hx + 0.5`, `cy = hy + 0.5`:
   `c0 = layers.farLayer(cx, cy, 0)`; when `c0.w <= kDofEpsilon` return zero. `R = layers.radii(cx, cy, 0).x / c0.w`
   (`RADIUS_HALF`: `R *= 0.5`); `lod = dofSampleLod(R, rings)`. For m = 0 … `dofSampleCount(rings)` − 1 (literal bound 121):
   `s = layers.sample(m)`; `C = layers.farLayer(cx − 0.5·R·s.x, cy − 0.5·R·s.y, lod)`; `q = layers.radii(same, lod)`;
   `ρ = C.w > kDofEpsilon ? q.x / C.w : 0`; `cover = POST_CLAMP(ρ − R·s.t + 1, 0, 1)` (`FAR_BLEED`: 1);
   `w = s.area · cover / POST_MAX(ρ, 1)²`; `sum += C · w`. Result `(sum.xyz / sum.w, 1)`; `UNNORMALISED`: divide by
   `1.1 · sum.w`. (The centre sample always has cover 1, so `sum.w > 0`.) The offset is **subtracted**: the image of a far
   point is the aperture itself.
6. `post_f4 dofGatherNear(Layers layers, u32 hx, u32 hy, float tileRadius, u32 rings, u32 corrupt)`: `R = tileRadius`
   (`RADIUS_HALF`: `R *= 0.5`); when `R <= kDofSharpRadiusPx` return zero. `cx = hx + 0.5`, `cy = hy + 0.5` as in 5;
   `lod = dofSampleLod(R, rings)`, computed after the `RADIUS_HALF` halving. For m = 0 … `dofSampleCount(rings)` − 1
   (literal bound 121), with `s = layers.sample(m)`:
   `C = layers.nearLayer(cx + 0.5·R·s.x, cy + 0.5·R·s.y, lod)`, `q = layers.radii(cx + 0.5·R·s.x, cy + 0.5·R·s.y, lod)`,
   `ρ = C.w > kDofEpsilon ? q.y / C.w : 0`, `cover = POST_CLAMP(ρ − R·s.t + 1, 0, 1)` (the formula of 5; `FAR_BLEED`
   does not apply here),
   `w = s.area · cover · R² / POST_MAX(ρ, 1)²`; `sum += C · w`; `area += s.area`. `alphaRaw = sum.w / area`;
   result `(sum.xyz / (area · POST_MAX(alphaRaw, 1)), POST_MIN(alphaRaw, 1))` (premultiplied). The offset is **added**: the
   image of a near point is the point mirror of the aperture.
7. `post_f3 dofComposite(Blur blur, post_f3 sharp, float r, u32 x, u32 y, u32 corrupt)`: `cx = (x + 0.5) · 0.5`,
   `cy = (y + 0.5) · 0.5`; `fb = blur.farBlur(cx, cy)`; `nb = blur.nearBlur(cx, cy)`;
   `F = fb.w > kDofEpsilon ? dofFarWeight(r) : 0`; `base = sharp · (1 − F) + (fb.xyz / fb.w) · F`;
   `α = nb.w > kDofEpsilon ? POST_MAX(nb.w, dofNearWeight(r)) : 0` (`NEAR_BLEED`: `α = nb.w`);
   result `base · (1 − α) + (nb.xyz / nb.w) · α` (no division when the factor is 0). No value is clamped.
8. `post_f4 dofView(Blur blur, float r, float maxRadiusPx, u32 x, u32 y, u32 mode)` — the texel of the pass
   `Post debug view` (conventions rule R3; an output-sized RGBA16Float texture, alpha always 1), with `cx`, `cy` as in 7:
   `DOF_VIEW_COC` → `dofDebugCoc(r, maxRadiusPx)`; `DOF_VIEW_NEAR` → `blur.nearBlur(cx, cy).xyz` (premultiplied);
   `DOF_VIEW_FAR` → `blur.farBlur(cx, cy).xyz`; any other mode → `(0, 0, 0)`.
   **Encoding of the view `coc`, which is also capture signal 25 (`post-coc`; ticket 03a leaves the encoding to this
   lane):** red = `max(r, 0) / maxRadiusPx`, green = `max(−r, 0) / maxRadiusPx`, blue = 0, alpha = 1, so a reader recovers
   the signed radius in output pixels as `r = (red − green) · maxRadiusPx`. Both channels are in [0, 1]; a half float in
   [0.5, 1) has a step of 2^−11, so the recovered radius has a step of at most `maxRadiusPx · 2^−11`: 0.015625 px at the
   default maximum 32 and 0.03125 px at the largest maximum 64
   (`python3 -c "print(32*2.0**-11, 64*2.0**-11)"` → `0.015625 0.03125`).

Declared approximation A1 (measured by gates DOF-2 and DOF-4 of ticket 29): nothing reconstructs the scene behind a near
occluder, so a near object narrower than its own blur keeps an opaque core of its own colour.

#### F. Literals of the twin (each computed by the command quoted; the generator below is run with `python3 -`)
```python
import math
def g(th,N,rot=0.0):
    if N==0: return 1.0
    w=2*math.pi/N; return math.cos(math.pi/N)/math.cos((th-rot)%w-math.pi/N)
def tab(K,N=0,rot=0.0):
    T=[(0.0,0.0,0.0,1.0 if N==0 else N/(2*math.pi)*math.sin(2*math.pi/N))]
    for k in range(1,K+1):
        t=math.sqrt(k*k+.25)/(K+.5)
        for j in range(8*k):
            th=2*math.pi*(j+(0.5 if k%2==0 else 0.0))/(8*k); q=g(th,N,rot); T.append((t*q*math.cos(th),t*q*math.sin(th),t,q*q))
    return T
T=tab(3); H=tab(3,6); V=tab(3,3); S=sum(s[3] for s in V)
print([[round(v,6) for v in T[i]] for i in (1,9,48)], [[round(v,6) for v in H[i]] for i in (0,3,9)], [round(v,6) for v in V[2]])
nB=sum(1 for s in T if s[0]>1/3); print(nB, [round(((49-nB)/144*a+nB/4)/((49-nB)/144+nB/4),6) for a in (0.2,0.4,0.8)], nB/49)
print(round(sum(s[3] for s in V if s[0]<-1/3)/S,6), round(sum(s[3] for s in V if s[0]>1/3)/S,6), round(sum(s[3] for s in H),6))
Q=tab(3,3,math.pi/2); M=tab(3,3,-math.pi/2); f=lambda T,c: sum(s[3] for s in T if c(s))/sum(s[3] for s in T); mix=lambda a: [round(a+(1-a)*b,6) for b in (0.2,0.4,0.8)]
print(round(f(Q,lambda s:s[1]<-1/3),6), round(f(Q,lambda s:s[1]>1/3),6), round(f(M,lambda s:s[1]<-1/3),6), mix(f(Q,lambda s:s[1]>1/3)), mix(f(Q,lambda s:s[1]<-1/3)), mix(f(M,lambda s:s[1]>1/3)), mix(f(V,lambda s:s[0]>1/3)), mix(f(V,lambda s:s[0]<-1/3)), round(min(abs(abs(s[1])-1/3) for s in Q),6))
```
(the last number of the third line, 40.895406, is the sum of the area weights of the hexagon table; step 3 uses it. The
fourth line prints `0.214038 0.183476 0.183476 [0.34678, 0.510085, 0.836695] [0.37123, 0.528423, 0.842808]
[0.37123, 0.528423, 0.842808] [0.34678, 0.510085, 0.836695] [0.37123, 0.528423, 0.842808] 0.013895`, run on 2026-12-18.)
- Radius, lens of ticket 21 (`cocScalePx` 50.77543649044635, `focusDistance` 3, `nearPlane` 0.05, maximum 32), by
  `python3 -c "S=50.77543649044635; r=lambda z,m=32.0: max(-m,min(m,0.5*S*(1-(0.05/z if z else 0.0)*3/0.05))); print(r(6), r(2), r(1.5), r(0), r(0,16.0), r(3))"`:
  depth 0.05/6 → 12.693859; 0.05/2 → −12.693859; 0.05/1.5 → −25.387718; 0 → 25.387718; 0 with maximum 16 → 16; 0.05/3 → 0
  (tolerance 2e-5).
- Weights: `dofFarWeight` of 0.5, 1.5, 3 → 0, 0.5, 1; `dofNearWeight` of −1.5, −3, 1.5 → 0.5, 1, 0.
- Sizes, by
  `python3 -c "import math; lev=lambda R,K: 1+max(0,math.ceil(math.log2(max(R/(2*K+1),1.0)))); pad=lambda e,L: ((e+(1<<(L-1))-1)>>(L-1))<<(L-1); print(lev(32,3), lev(64,3), lev(7,3), lev(64,2), pad(540,4), pad(960,4), (960+15)//16, (540+15)//16, math.log2(25.387718245223176/7), math.log2(12.693859122611588/7))"`
  → levels 4, 5, 1, 5; padded 544 and 960; tiles 60 and 34; `dofSampleLod` 1.858704 and 0.858704 (and 0 for radius 7 or
  less with three rings); `dofHalfSize(1920)` 960, `(1080)` 540, `(1081)` 541; reach 1 for 1 and 32, 2 for 33 and 64.
- Ring radii, by
  `python3 -c "import math; K=3; t=[math.sqrt(k*k+.25)/(K+.5) for k in (1,2,3)]; print(t, sum(8*k*t[k-1]**2 for k in (1,2,3))/49, sum(8*k*(k/3.5)**2 for k in (1,2,3))/49)"`
  → 0.319438, 0.589015, 0.868966; second moment 0.499792; the mutant 0.479800.
- Table (generator, first line), three rings: circle sample 1 (0.319438, 0, 0.319438, 1), 9 (0.577697, 0.114911, 0.589015,
  1), 48 (0.839357, −0.224905, 0.868966, 1); hexagon (rotation 0) sample 0 (0, 0, 0, 0.826993), 3 (0, 0.276642, 0.319438,
  0.75), 9 (0.528339, 0.105093, 0.589015, 0.836422); triangle sample 2 (0.116923, 0.116923, 0.319438, 0.267949). Tolerance
  2e-6.
- Prefilter block: pixels (0,0), (1,0), (0,1), (1,1) with radius 3, 3, 0, −3 and colour (1,0,0), (1,0,0), (0,1,0), (0,0,1)
  → `farLayer` (0.5, 0, 0, 0.5), `nearLayer` (0, 0, 0.25, 0.25), `radii` (1.5, 0.75, 0, 0). With `width = 1` (the right
  column outside): `farLayer` (0.25, 0, 0, 0.25), `nearLayer` zero.
- Tiles: a 64 × 64 radius field that is 0 except −20 at pixel (40, 5) and −0.5 at (3, 3): `dofTileMax` of tile (1, 0) is 20,
  of tile (0, 0) is 0; with those tile values, `dofNearRadius` at half pixel (15, 2) with reach 1 is 20, at (15, 40) is 0.
- Far gather, analytic `Layers`, circle, three rings: far colour (0.2, 0.4, 0.8) with radius 12 where `x >= 99.5`, far
  colour (1, 1, 1) with radius 2 where `x < 99.5`; at `hx = 101`, `hy = 50` (centre 101.5, 2 half pixels inside the first
  region; a sample lands in the second region when `s.x > 1/3`): result (0.2, 0.4, 0.8, 1) — the 13 samples that land there
  have cover 0 (generator, second line: 13, and the mutant value).
- Near gather, analytic `Layers`: near colour (0.2, 0.4, 0.8) with radius 12 where `x < 99.5`, nothing elsewhere; `hx = 101`
  (centre 2 half pixels outside; a sample lands on the near region when `s.x < -1/3`), `tileRadius` 12: circle → alpha
  13/49 = 0.265306 and colour alpha × (0.2, 0.4, 0.8); triangle (rotation 0) → alpha 0.214038 (mutant 0.183476)
  (generator, lines two and three). Tolerance 1e-5. The nearest sample is 0.006 away from the threshold 1/3, that is 0.036
  half pixels at this radius: far above single-precision error.
- Gather offsets keep the signs of the image axes and of the rotation (review finding 22-r2 m1: every literal above
  uses a vertical edge, and the circle, hexagon and triangle tables at rotation 0 are symmetric about the x axis, so a
  wrong y sign of either gather offset, or `theta + bladeRotation` in `dofApertureRadius`, passed every case). Table:
  three rings,
  `bladeCount` 3, `bladeRotation` = π/2 (vertex 0 towards image +y, down; its flat edge towards −y). The analytic
  `Layers` holds a ROW edge `y = 49.5` (the coordinate compared with the edge is y); the centre is `cy = 51.5`
  (`hy = 51`, any `hx`, here 50), 2 half pixels below the edge; `R` = 12, so a sample lands above the edge (`y < 49.5`)
  when `51.5 − 6·s.y < 49.5`, that is `s.y > 1/3`, for the far gather (offset subtracted) and when `s.y < −1/3` for the
  near gather (offset added). Generator, fourth line (the nearest `|s.y|` is 0.013895 from 1/3: 0.083 half pixels):
  - near: near colour (0.2, 0.4, 0.8) with radius 12 where `y < 49.5`, nothing elsewhere, `tileRadius` 12 → alpha
    0.214038 and colour alpha × (0.2, 0.4, 0.8) (the triangle's flat edge lies over the near region; the quarter turn of
    the rotation-0 case, same alpha). Mutants: the y offset negated, or the table built with `theta + bladeRotation`
    (the triangle at −π/2), → alpha 0.183476.
  - far: far colour (1, 1, 1) with radius 12 where `y < 49.5`, far colour (0.2, 0.4, 0.8) with radius 12 where
    `y >= 49.5`: every sample covers (`ρ` = 12 everywhere, `cover = 12 − 12·t + 1 ≥ 1`), so the result is the area
    fraction `a` of the samples with `s.y > 1/3` times (1, 1, 1) plus `1 − a` times (0.2, 0.4, 0.8): `a` = 0.183476 →
    (0.34678, 0.510085, 0.836695, 1). Mutants: the y offset negated (`cy + 0.5·R·s.y`), or `theta + bladeRotation` →
    (0.37123, 0.528423, 0.842808, 1).
  - far, the x sign (no earlier case pins it: in the two-radii case every rejected sample has cover 0, whichever side
    it reads): the triangle at rotation 0 and the COLUMN edge `x = 99.5`, far colour (1, 1, 1) with radius 12 where
    `x < 99.5` and (0.2, 0.4, 0.8) with radius 12 where `x >= 99.5`, at `hx = 101`, `hy = 50` → (0.34678, 0.510085,
    0.836695, 1); the x offset negated → (0.37123, 0.528423, 0.842808, 1).
  Tolerance 1e-5.
- Composite, `sharp` (1, 0, 0), `farBlur` (0, 1, 0, 1), `nearBlur` (0, 0, 0.25, 0.5): r = 1.5 → (0.25, 0.25, 0.25);
  r = −3 → (0, 0, 0.5); r = 0 with `nearBlur` zero → (1, 0, 0); `NEAR_BLEED`, r = −3 → (0.5, 0, 0.25).
- Debug view, the same `Blur`, maximum radius 32, r = −12.693859 (the 2 m plane), by
  `python3 -c "print(round(12.693859122611588/32, 6))"` → `0.396683`: `DOF_VIEW_COC` → (0, 0.396683, 0, 1);
  with r = +12.693859 (the 6 m plane) → (0.396683, 0, 0, 1); `DOF_VIEW_NEAR` → (0, 0, 0.25, 1); `DOF_VIEW_FAR` →
  (0, 1, 0, 1); mode 0 and mode 9 → (0, 0, 0, 1). Decoding `(red − green) · 32` of the two `coc` cases gives −12.693859
  and +12.693859. Tolerance 2e-5.
- Corruptions: `COC_SIGN` at 6 m → −12.693859; `RADIUS_QUANTISE` at 6 m → 12 and at 1.5 m → −24
  (`python3 -c "import math; print(math.floor(12.693859/4+0.5)*4, math.floor(-25.387718/4+0.5)*4)"`); `UNNORMALISED` on a
  uniform far field (0.2, 0.4, 0.8) → (0.181818, 0.363636, 0.727273); `RADIUS_HALF` on the two-radii case leaves
  (0.2, 0.4, 0.8) but `dofSampleLod` of the uniform radius-25.387718 field drops from 1.858704 to 0.858704 (observed
  through a `Layers` that records the last `lod`); `FAR_BLEED` on the prefilter block → `farLayer.w` 0.75 instead of 0.5.

#### G. The depth lookup (ticket 25)
The jitter of a frame is the displacement of its raster in render pixels, +right and +down: a surface whose unjittered
render coordinate is `u` is stored in the depth texel that contains `u + jitter`, and the centre of depth texel `p`
holds the scene of the unjittered position `p + 0.5 − jitter`.

`POST_FN u32 dofDepthTexelCoord(u32 outputCoord, float renderToOutput, float jitterPx, u32 renderExtent, u32 corrupt)`:
`q = (float(outputCoord) + 0.5f) * renderToOutput`; when `corrupt != DOF_CORRUPT_DEPTH_JITTER`: `q += jitterPx`;
`t = POST_FLOOR(q)`; `t = POST_CLAMP(t, 0.0f, float(renderExtent - 1))`; return `u32(t)`. One axis per call (x with the
x jitter and the render width, y with the y jitter and the render height).

Literals (each by the quoted command):
- `python3 -c "import math; X,Y,s,j=10,20,2/3,(-0.25,1/6); q=((X+.5)*s+j[0],(Y+.5)*s+j[1]); print(q, math.floor(q[0]), math.floor(q[1]), math.floor((X+.5)*s), math.floor((X+.5)*s-j[0]))"`
  → output pixel (10, 20), scale 2/3, jitter (−0.25, 1/6) (the second sample of the sequence): q = (6.75, 13.83), texel
  (6, 13); without the jitter the x texel is 7; with the opposite sign it is 7.
- `python3 -c "import math; print(math.floor(1.5*0.75), math.floor(1*0.75), math.floor(1919.5*0.5+0.4375), math.floor(0.5*0.5-0.46875))"`
  → `1 0 960 -1`: pixel 1 at scale 0.75 → texel 1 (0 without the half); pixel 1919 at scale 0.5 with jitter 0.4375 →
  960 before the clamp, 959 after (render extent 960); pixel 0 with jitter −0.46875 → −1 before the clamp, 0 after.
- Property (one dimension, a step edge between two depths, 16 jitters of the sequence, edge positions swept over three
  render pixels in 3000 steps; "misclassified width" = the mean over the 16 frames of the number of output pixels whose
  looked-up texel lies on the other side of the edge than the pixel centre; "flicker width" = the number of output pixels
  whose side changes within the 16 frames):
  ```
  python3 -c "
  import math
  h=lambda i:sum((i>>k&1)/2**(k+1) for k in range(5))-0.5
  J=[h(i) for i in range(1,17)]
  def w(s,d,N=3000):
      m=f=0
      for k in range(N):
          e=10+(k+.5)/N*3
          for X in range(int(30/s)):
              u=(X+.5)*s; c=[(math.floor(u+j*d)+.5-j>=e) for j in J]
              m+=sum(x!=(u>=e) for x in c)/16; f+=(any(c) and not all(c))
      return round(m/N,4),round(f/N,4)
  print(w(.75,1),w(.75,0),w(.75,-1),w(.5,1),w(.5,0),w(1,1),w(1,0))"
  ```
  → `(0.3333, 1.2493) (0.4349, 1.208) (0.7266, 2.5413) (0.5, 1.874) (0.6211, 1.812) (0.2481, 0.906) (0.2481, 0.906)`.
  The argument `d` is 1 for this lookup, 0 for the lookup without jitter, −1 for the wrong sign.

## Steps
### Step 1 — Stub module and the eleven tests (red)
- **Do:** Write `tools/f17_reference_dof.py` with the constants (`LENS`, `LENS_ARGV`, `MAX_RADIUS`, `RINGS`, `NEAR_PLANE`,
  `MUTANTS`, the four regions) and every function of Contracts as a stub that returns a value of the right type and
  shape: a scalar function returns `0.0`; `aperture` returns `(0.0, 0.0)`; `lookup_widths` returns `(0.0, 0.0)`;
  `jitter_sequence` and `layers_from_fixture` return `[]`; `sample_table` returns zeros of shape (1, 4); `gather_far` and
  `gather_near` return `numpy.zeros(numpy.broadcast(hx, hy).shape + (4,))`; `pinhole` and `ideal` return zeros of the
  image shape; `algorithm` returns the dict of Contracts with zero arrays of the scene's shape; `radius_from_depth` and
  `decode_coc` return zeros of the output shape; `record` returns the six keys, well-shaped (conventions R13 amendment):
  `{"gate": gate, "command": command, "value": 0.0, "control_value": 0.0, "noise": 0.0, "threshold": 0.0}`; `margin_ok`
  returns `False`. The module already has the `sys.path` line and the sibling imports of Contracts. Write
  `tools/test_f17_reference_dof.py` with the eleven tests of the JSON block and the literals of Contracts. Write
  `tests/f17/20.cmake` with the one line `f17_add_python(20 numpy tools/test_f17_reference_dof.py)`.
- **Red:** `{NPY} tools/test_f17_reference_dof.py` prints eleven `FAIL` lines, no `BROKEN` line, and ends with
  `FAILED 11`. The first failing assertion of each test against these stubs, in JSON order: 1 radius 0.0, not
  12.693859; 2 sample 0 is (0.0, 0.0), not (0.088388, 0); 3 `len([])` is not 4; 4 the total of the zero image is not 1
  (step 2); 5 the edge value 0.0, not 0.189220; 6 `out` 0.0, not 0.2; 7 `sample_table(3).shape` is (1, 4), not (49, 4);
  8 the energy ratio 0.0, not 0.909091; 9 `lookup_widths(0.75, 1)[0]` 0.0, not 0.3333; 10 `rms_radius` 0.0, not 5;
  11 the key set passes, the threshold 0.0 is not 0.1.
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `{NPY}` cannot import numpy; or the run prints a `BROKEN` line or a traceback instead of `FAILED 11` (a
  test raises on a stub: make it assert on the type, shape, key set or count first).

### Step 2 — Lens, aperture, layers, ideal image
- **Do:** Implement the lens functions, `aperture`, `layers_from_fixture`, `pinhole`, `depth_of`, `ideal`. The layer test
  builds a dict by hand: `distance = [[6, 3], [0, 1.5]]`, `color` = four distinct greys → four layers at 1.5, 3, 6, `inf`;
  each of the first three covers exactly one pixel; the last covers four and has the grey of pixel (0, 1) there and zero
  elsewhere. The point test: 64 × 64, a unit impulse at pixel (32, 32) on a layer at 6 m over a black last layer,
  `ideal(layers, LENS, 1024)` (n = 1024 and the default `scale_height` 1080 of Contracts: the 64-pixel image is a crop of
  the 1080-line lens, R = 12.693859122611588; `scale_height=64` would give 0.7522286887473534 px by
  `python3 -I -c "S=50.77543649044635; print(0.5*S*64/1080*(1-3.0/6))"`):
  `rms_radius` is not implemented yet, so the test computes the second moment about the impulse centre (32.5, 32.5)
  itself and asserts `R / sqrt(2) − 1e-9 ≤ rms ≤ R / sqrt(2) + 0.027809237800187958`, the closed form and its bilinear
  bound of Contracts (8.975913865025372 and 0.027809237800187958 by the command quoted there; the bilinear translation
  keeps each point's mean and only adds a non-negative second moment, so the lower end is exact). Before
  the moment it asserts the shape (64, 64, 3) and that the total of the channel mean is 1 within 1e-9 (the translated
  impulse stays inside the image and the last layer is black, so `ideal` keeps its energy; against the zero stub this
  fails by assertion, not by a division by zero).
- **Green:** the run ends with `FAILED 6` (tests 1 to 5 of the JSON block pass).
- **Stop if:** the rms radius is outside `[R / sqrt(2) − 1e-9, R / sqrt(2) + 0.027809237800187958]` (the test's own bound)
  with the pattern implemented as written, or the edge value
  differs from 0.189220 by more than 1e-6 (the closed form or the pattern of this ticket is wrong: report the value).

### Step 3 — Algorithm model
- **Do:** Implement `sample_table`, the two gathers, `algorithm`, `depth_texel`, `radius_from_depth`, `jitter_sequence`,
  `lookup_widths`, `decode_coc`. `test_20_algorithm_keeps_a_uniform_far_field`: a 128 × 128 scene of colour (0.2, 0.4,
  0.8) with radius 12 everywhere, exact storage: every pixel 32 or more from the border equals the input within 1e-12,
  with `weights='exact'` and with `weights='q8'`.
  `test_20_algorithm_reproduces_the_kernel_literals`: the far two-radii case, the two near half-plane cases, the three
  cases of "gather offsets keep the signs of the image axes and of the rotation" (a row edge and a column edge: the
  analytic accessor takes the axis its edge cuts) and the table literals of section F of the appendix, with analytic
  accessors. `test_20_depth_lookup_model_widths`:
  `lookup_widths(0.75, 1)[0]` and `lookup_widths(0.75, 0)[0]` are 0.3333 and 0.4349 within 2e-3 (the values the command of
  section G printed again on 2026-12-13: `(0.3333, 1.2493) (0.4349, 1.208) (0.7266, 2.5413)`), `jitter_sequence()` has
  16 entries, and its 1st, 2nd and 16th entries (`[0]`, `[1]`, `[15]`) are the three pairs of Contracts within 1e-6.
- **Green:** the run ends with `FAILED 3` (the mutant test, the metric test and the record test remain).
- **Stop if:** a literal of section F is not reproduced by a model written from the formulas of sections A to E (the
  specification contradicts itself: report both values, change neither; tickets 22 and 20 carry the same text).

### Step 4 — Mutants, metrics, records, command line
- **Do:** Implement the seven mutants, the metrics, `record`, `load_capture` and the subcommands `ideal`, `algorithm`,
  `literals`, `noise`. `test_20_mutants_change_only_their_target`: on the uniform far field, `energy_ratio` of
  `dof-unnormalised` over the interior is 0.909091 (1 / 1.1) within 1e-6 (the first numeric assertion, unchanged),
  `mutant=None` after a mutant call still returns the input, and an unknown mutant name raises `ValueError`. Then the
  corruption literals of sections F and G (cold read 20-r2; each also asserted without the mutant, with `S =
  coc_scale_px(**LENS, height=1080)` and `rd(z, m)` = `radius_from_depth(numpy.full((1, 1), NEAR_PLANE / z), S,
  LENS["focus"], NEAR_PLANE, MAX_RADIUS, 1, 1, mutant=m)[0, 0]`, a 1 × 1 depth read at texel 0):
  - `coc-sign`: `rd(6.0, "coc-sign")` = −12.693859 and `rd(6.0, None)` = 12.693859, within 2e-5;
  - `dof-radius-quantise`: `rd(6.0, …)` = 12 and `rd(1.5, …)` = −24, within 2e-5 (`rd(1.5, None)` = −25.387718);
  - `dof-radius-half`: `gather_far` at `hx = hy = 8` over the analytic uniform far field of colour (0.2, 0.4, 0.8) and
    radius 25.387718245223176, whose accessor records the last `lod` its `far_layer` receives: 1.858704 without the
    mutant, 0.858704 with it, within 1e-5;
  - `dof-far-bleed`: `algorithm(scene, radius, storage="exact", mutant=…)["far_layer"][0, 0, 3]` on the 2 × 2 prefilter
    block of section F (`radius = [[3, 3], [0, −3]]`, rows top first; `scene[0, 0] = scene[0, 1] = (1, 0, 0)`,
    `scene[1, 0] = (0, 1, 0)`, `scene[1, 1] = (0, 0, 1)`): 0.75 with the mutant, 0.5 without, within 1e-12;
  - `dof-depth-jitter`: `depth_texel(numpy.array([10]), 2 / 3, −0.25, 64, mutant=…)` = `[7]` with the mutant, `[6]`
    without (section G, first literal: `6 7` by
    `python3 -I -c "import math; print(math.floor((10+.5)*(2/3)+(-0.25)), math.floor((10+.5)*(2/3)))"`).
  `dof-near-bleed` is left to the margin line of DOF-4 `near` (Contracts, "Mutant coverage"). The test count stays
  eleven.
- **Green:** `{NPY} tools/test_f17_reference_dof.py` prints `OK` (11 tests); `{NPY} tools/f17_reference_dof.py literals`
  prints one JSON object with the fifteen keys of Contracts, in their order, and exits 0;
  `{NPY} tools/f17_reference_dof.py noise` prints three lines `noise n <n> max_abs <e>`, n = 64, 256, 1024;
  `{NPY} tools/f17_reference_dof.py ideal --fixture focus-chart --size 192x108 --n 4 {OUT}/ideal.pfm` and
  `{NPY} tools/f17_reference_dof.py algorithm --fixture focus-chart --size 192x108 {OUT}/algorithm.pfm` each exit 0
  and write a PFM that `load_capture` reads back with shape (108, 192, 3):
  `{NPY} -c "import sys; sys.path.insert(0, 'tools'); import f17_reference_dof as m; print(m.load_capture('{OUT}/ideal.pfm').shape, m.load_capture('{OUT}/algorithm.pfm').shape)"`
  from the worktree root prints `(108, 192, 3) (108, 192, 3)`.
- **Stop if:** a mutant changes a result when `mutant=None`.

### Step 5 — Rehearse DOF-1, DOF-4, DOF-5, DOF-7
- **Do:** Implement `rehearse` as in Contracts, run
  `{NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal` with a time limit of 600 s (Contracts, "Run
  time of `rehearse`"; the command creates the folder) and commit the four records unchanged, with the printed lines, the
  run time and the three lines of `noise` in the completion note.
- **Green:** exit 0; the eight lines of Contracts (six row lines: two of DOF-1, two of DOF-4, DOF-5, DOF-7; the two
  information lines `DOF-1 disc_error` and `DOF-7 flicker_width`); no `MARGIN` line.
- **Stop if:** the command prints `MARGIN <gate> <row>` or `MARGIN <gate>` (that row cannot separate its control from a
  correct result: report the record, change neither the rule nor the model — DOF-7 is the likely one, its two values
  differ by 23 % in one dimension; DOF-5 over `ROI_ENERGY` passed `margin_ok` in the reduced model quoted under the
  table of Contracts, so a `MARGIN DOF-5` means the half resolution or the mip chain loses energy there, a finding to
  report); or `tools/f17_fixtures.py` has no `focus-chart`, or its chart differs from the regions of Contracts (the far
  point is not the brightest pixel of `ROI_FAR_POINT`, cell (1, 0) is not (2, 0, 0), the stripes of cell (0, 1) do not have
  a period of 8: name the difference); or one `algorithm` call on the chart takes more than five minutes, or the whole
  `rehearse` run passes its 600 s limit (report the times: the model is then not vectorised).

### Amendment 2026-12-20 (DOF-1 radius)
**Finding.** The step-5 run on the written branch `f17/20` exited 1 with `MARGIN DOF-1 radius`: its record
`.scratch/f17/rehearsal/DOF-1.json` holds, row `radius`, value 0.051518772814751035, control 0.46128072455475166, noise
0.00011473802040118386, and control / value is below the 9 of `margin_ok`
(`python3 -I -c "print(0.46128072455475166/0.051518772814751035)"` → `8.953643484743024`). The model is correct (it
reproduces every literal of section F); the reference of the row was wrong: `12.693859122611588 / sqrt(2)` is the rms
radius of the ideal disc, and the algorithm of the appendix adds the second moment of its own filters to it, a systematic
excess that no implementation can remove (with exact storage the row reads value − noise of the record, 0.05140403479434985). Triage: key `dof1_resolution` of `.scratch/f17/cold-read/20-r2.json`.

**Derivation of `FAR_POINT_FILTER_M2` (S).** The far point is one pixel (240, 270) of value 256 in a black cell whose
radius is uniform, R = 12.693859122611588, so far weight 1, every tap's `cover` 1 and its weight `area / ρ²` the same:
kernel 5 is a linear filter there and second moments about the centre (240.5, 270.5) add. With
`g = dofSampleLod(R, 3) = log2(R / 7)` (section A; levels 0 and 1, fraction g), in output pixels²:
- (a) Sample table: the 49 rows of section C have mean `x² + y²` 0.4997917534360682, not the 1/2 of the disc:
  `A = R² · (mean − 1/2)` = −0.03355561420758034.
- (b) Texel displacement: the prefilter puts the point into the level-0 texel (120, 135), whose centre is the output point
  (241, 271), and `dofReduce` into the level-1 texel (60, 67), centre (242, 270); about (240.5, 270.5) the squared offsets
  are 0.5 and 2.5, so `B = (1 − g) · 0.5 + g · 2.5` = 2.217407819031103. For one point the 2 × 2 and 4 × 4 boxes are
  these offsets, not the phase-averaged variances `w² / 12`.
- (c) Bilinear taps: the read of level l is, as a function of the tap position, a tent of half-width `2^l` half pixels,
  sampled on the half-pixel grid of the gather; for each of the 49 offsets `0.5 · R · s` the sampled second moment of
  that tent about its centre, both axes, times 4 (half to output pixels), averaged over the taps and mixed by
  `(1 − g, g)`: C = 4.811985819529199 (the phase-averaged `2 · 2² / 6` and `2 · 4² / 6` give 4.768: the 49 phases are
  fixed, so the exact sum is used).
- (d) Upsample: the composite reads the half-resolution blur bilinearly at the output centres, weights 0.75 and 0.25 at
  offsets ±0.5 and ±1.5 px, 0.75 px² per axis: D = 1.5 exactly. The first moment is kept by every stage (the ring
  offsets sum to zero, a bilinear read reproduces linear functions), so no cross term enters.

`S = A + B + C + D`, computed by summing the stages directly:
`python3 -I -c "import math; R=12.693859122611588; g=math.log2(R/7); T=[(0.0,0.0)]+[(math.sqrt(k*k+.25)/3.5*math.cos(a), math.sqrt(k*k+.25)/3.5*math.sin(a)) for k in (1,2,3) for a in [2*math.pi*(j+(k%2==0)/2)/(8*k) for j in range(8*k)]]; m=lambda o,c,w,p: (lambda H: sum(max(0.0,1-abs(h+.5-o-c)/w)*(2*h+1-p)**2 for h in H)/sum(max(0.0,1-abs(h+.5-o-c)/w) for h in H))(range(int(c+o)-9,int(c+o)+10)); M=sum((1-g)*(m(R*x/2,120.5,1,240.5)+m(R*y/2,135.5,1,270.5))+g*(m(R*x/2,121,2,240.5)+m(R*y/2,135,2,270.5)) for x,y in T)/len(T)+1.5; A=R*R*(sum(x*x+y*y for x,y in T)/len(T)-0.5); B=(1-g)*0.5+g*2.5; S=M-R*R/2; print(repr(g), repr(A), repr(B), repr(S-A-B-1.5), repr(S), repr(math.sqrt(R*R/2+S)))"`
→ `0.8587039095155516 -0.03355561420758034 2.217407819031103 4.811985819529199 8.495838024352722 9.437312527235042`
(g, A, B, C, S, the expected rms radius). Check of the triage: the model of branch `f17/20` with exact storage gives an
excess `rms² − R² / 2` of 8.495829085692591 on the chart; the same sum at the chart's own radius 12.693858460575244
(the float32 depth of the fixture) gives 8.495829085692606. The derivation explains the excess to the difference of those two numbers
(the triage key also lists one ablation per stage, each matching its term).

**Change.** Module constant `FAR_POINT_FILTER_M2 = 8.495838024352722` (Contracts, regions of the chart); the metric of
row DOF-1 `radius` becomes `abs(rms_radius(c.out, (240.5, 270.5), ROI_FAR_POINT) / sqrt(12.693859122611588 ** 2 / 2 +
FAR_POINT_FILTER_M2) − 1)` (the table of Contracts). Nothing else changes: the mutant, the `twin` row, the
`disc_error` line (information, against the ideal radius) and `margin_ok`. S is a property of the algorithm at this
radius and rings = 3: a change of section A, C or E, of the far point or of `RINGS` makes it stale, and the step-5 rerun
then shows it as a value well above its noise.

**Expected record (from the first run's record and the triage's q8 value, not typed into any threshold).** With
`M(h)`, `M(v) = M(h) − noise` and `M(m)` of the record above and `M(hq)` = 0.05135852116200601 of the triage, the amended
row gives
`python3 -I -c "import math; R=12.693859122611588; S=8.495838024352722; E0=R/math.sqrt(2); E=math.sqrt(R*R/2+S); v0,c0,n0,q0=0.051518772814751035,0.46128072455475166,0.00011473802040118386,0.05135852116200601; M=lambda r: abs(r*E0/E-1); h,v,q,m=M(1+v0),M(1+v0-n0),M(1+q0),M(1-c0); n=max(abs(h-v),abs(q-v),2**-24); print(repr(h), repr(m), repr(n), repr(math.sqrt(max(h,n)*m)), repr(m/max(h,n)), repr(m/n))"`
→ `0.00010907819407024455 0.4876191924479861 0.0001090280123245968 0.007293052920843051 4470.363637795172 4472.421188384619`
(value, control, noise, threshold, control / max(value, noise), the R15 margin control / noise): `margin_ok` true
(4470.363637795172 ≥ 9). The writer applies the change on `f17/20` and reruns step 5; the record that
run writes is the record, and a `MARGIN DOF-1 radius` after this amendment is a stop.

## Done when
ctest `f17_20_python` passes (`{NPY} tools/test_f17_reference_dof.py` → `OK`, 11 tests);
`{NPY} tools/f17_reference_dof.py rehearse --out .scratch/f17/rehearsal` → exit 0, four records, no `MARGIN` line (writer,
L1). Nothing in this ticket runs on the device.

## Out of scope
The shared C++/MSL kernel (ticket 22). The Python mirror of the fixtures (ticket 08d). The runner, its keys and the
rehearsal of DOF-2, DOF-3, DOF-6 and DOF-9 on the layered mirrors of the scene fixtures (ticket 27): the size of approximation A1
of ticket 22 on thin near occluders (open item F12) is measured there, with `ideal` and `algorithm` of this module.
Copying the thresholds into the gates (ticket 29 when it is frozen, with ticket P07).

## Cold-read answer key
- Files touched: the seven files of `owns` (two scripts, one registration file, four records written by `rehearse`).
- First red: the whole script against the stub module, `FAILED 11`; the first test is
  `test_20_coc_radius_at_the_fixture_depths` (0 instead of 12.693859).
- Two models and why: `ideal` is the physics and stands in, on the CPU, for the accumulation reference of the scene
  gates (ticket 27 rehearses DOF-2, DOF-3, DOF-6 and DOF-9 with it); `algorithm` is what the engine must compute. On the
  device a chart capture is judged by analytic metrics (radius, leak, stripe contrast, energy) and, row `twin` only,
  against `algorithm`; no key compares a chart capture with `ideal` (a fixture has no lens reference, ticket 03a).
- Where the focus chart comes from: `fixture("focus-chart", 1920, 1080)` of `tools/f17_fixtures.py`; this module defines
  no fixture.
- Record fields: `gate`, `command`, `value`, `control_value`, `noise`, `threshold`; objects per row for DOF-1 and DOF-4.
- Command that proves the ticket is written: the test file printing `OK`, then `rehearse` exiting 0.
- Runner: the stricter runner of the R13 amendment (only `AssertionError` is FAIL, any other exception is a `BROKEN`
  line and a stop); the stub `record` returns the six keys.
- Stops: numpy missing; a `BROKEN` line or a traceback in the red run; the rms bound or the edge value; a literal of the appendix not
  reproduced; a mutant that leaks; a `MARGIN` line (DOF-7 the likely one; DOF-5 sums `ROI_ENERGY`, the top row of cells,
  because the near cells are composited over their neighbours); a chart that differs; a model that is not vectorised
  (one call over five minutes or `rehearse` over 600 s).
- Lens scale: `ideal` takes `scale_height` (default 1080), distinct from the image size; the small test images and the
  DOF-7 scene use the 1080-line scale (radii ±12.693859), the command line the output height.
- Mutants: six are tested by literals in `test_20_mutants_change_only_their_target`; `dof-near-bleed` only by the
  DOF-4 `near` margin line.

## Appendix — Reduced DOF-5 model
The script of cold read 20-r1 (key `dof5_model` of `.scratch/f17/cold-read/20-r1.json`), copied here verbatim so that
the evidence under the table of Contracts can be rerun without that file. It is evidence, not a deliverable: no file
of `owns` contains it, and step 5's rehearsal of the half-resolution mip-chain model replaces it. Saved as
`{OUT}/dof5_model.py`, it runs from the worktree root as `{NPY} {OUT}/dof5_model.py tools` (its one argument is the
folder that holds `f17_fixtures.py`); on 2026-12-20 it printed, in 25.75 s:
```
value 0.004392994323611177 control 0.017281623554907033 control/value 3.9339052777789627 margin_ok False
far-region energy share 0.2390124552492549
top-row y<476 value 0.00013455452623012398 control 0.0588376187720121 margin_ok True
far cells only value 2.220446049250313e-16 control 0.09090909090909094 margin_ok True
```
```python
# Reduced full-resolution model of kernels 5-7 (no half resolution, no mip chain) on the focus chart:
# estimates DOF-5 value (correct) and control (dof-unnormalised). Cold read 20-r1.
import sys, math
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
from f17_fixtures import fixture
W, H = 1920, 1080
fx = fixture("focus-chart", W, H)
c = fx["color"].astype(np.float64); d = fx["distance"].astype(np.float64)
h = 0.024; f = h/(2*math.tan(math.radians(10))); S = (f/1.4)*f/(3.0-f)*H/h
inv = np.where(d > 0, 1.0/np.where(d > 0, d, 1.0), 0.0)
r = np.clip(0.5*S*(1-3.0*inv), -32, 32)
K = 3
T = [(0.0, 0.0, 0.0, 1.0)]
for k in range(1, K+1):
    t = math.sqrt(k*k+.25)/(K+.5)
    for j in range(8*k):
        th = 2*math.pi*(j+(0.5 if k % 2 == 0 else 0.0))/(8*k); T.append((t*math.cos(th), t*math.sin(th), t, 1.0))
fw = np.clip(r-1, 0, 1); nw = np.clip(-r-1, 0, 1)
FAR = np.concatenate([c*fw[..., None], fw[..., None], (fw*np.maximum(r, 0))[..., None]], -1)
NEAR = np.concatenate([c*nw[..., None], nw[..., None], (nw*np.maximum(-r, 0))[..., None]], -1)
ys, xs = np.indices((H, W)).astype(np.float64)
def bil(A, x, y):
    u = x-0.5; v = y-0.5; i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int); a = u-i0; b = v-j0
    out = np.zeros(x.shape+(A.shape[-1],))
    for di, dj, wt in ((0, 0, (1-a)*(1-b)), (1, 0, a*(1-b)), (0, 1, (1-a)*b), (1, 1, a*b)):
        ii = i0+di; jj = j0+dj; ok = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
        out += np.where(ok[..., None], A[np.clip(jj, 0, H-1), np.clip(ii, 0, W-1)], 0.0)*wt[..., None]
    return out
cx = xs+0.5; cy = ys+0.5
R = np.where(fw > 1e-6, FAR[..., 4]/np.maximum(fw, 1e-30), 0.0)
fs = np.zeros((H, W, 4))
for sx, sy, st, sa in T:
    C = bil(FAR, cx-R*sx, cy-R*sy)
    rho = np.where(C[..., 3] > 1e-6, C[..., 4]/np.maximum(C[..., 3], 1e-30), 0.0)
    cov = np.clip(rho-R*st+1, 0, 1); w = sa*cov/np.maximum(rho, 1)**2
    fs += C[..., :4]*w[..., None]
valid = (fw > 1e-6) & (fs[..., 3] > 0)
far = np.where(valid[..., None], fs[..., :3]/np.where(fs[..., 3:4] > 0, fs[..., 3:4], 1), 0.0)
neg = np.where(-r > 1, -r, 0.0)
TS = 32; tw, th_ = (W+TS-1)//TS, (H+TS-1)//TS
tiles = np.zeros((th_, tw))
for ty in range(th_):
    for tx in range(tw):
        tiles[ty, tx] = neg[ty*TS:(ty+1)*TS, tx*TS:(tx+1)*TS].max()
pad = np.pad(tiles, 1)
dil = np.max([pad[1+j:1+j+th_, 1+i:1+i+tw] for j in (-1, 0, 1) for i in (-1, 0, 1)], axis=0)
RN = dil[(ys//TS).astype(int), (xs//TS).astype(int)]
ns = np.zeros((H, W, 4)); area = 0.0
for sx, sy, st, sa in T:
    C = bil(NEAR, cx+RN*sx, cy+RN*sy)
    rho = np.where(C[..., 3] > 1e-6, C[..., 4]/np.maximum(C[..., 3], 1e-30), 0.0)
    cov = np.clip(rho-RN*st+1, 0, 1); w = sa*cov*RN**2/np.maximum(rho, 1)**2
    ns += C[..., :4]*w[..., None]; area += sa
on = RN > 1
araw = ns[..., 3]/area
nb_a = np.where(on, np.minimum(araw, 1), 0.0)
nb_c = np.where(on[..., None], ns[..., :3]/(area*np.maximum(araw, 1))[..., None], 0.0)
def composite(farc):
    F = np.where(valid, fw, 0.0)
    base = c*(1-F[..., None]) + farc*F[..., None]
    al = np.where(nb_a > 1e-6, np.maximum(nb_a, nw), 0.0)
    nc = np.where(nb_a[..., None] > 1e-6, nb_c/np.where(nb_a > 1e-6, nb_a, 1)[..., None], 0.0)
    return base*(1-al[..., None]) + nc*al[..., None]
out = composite(far); mut = composite(far/1.1)
v = abs(out.sum()/c.sum()-1); m = abs(mut.sum()/c.sum()-1)
print("value", v, "control", m, "control/value", m/v, "margin_ok", m >= 9*v)
print("far-region energy share", (c*(fw[..., None] > 0)).sum()/c.sum())
for name, (x0, y0, x1, y1) in (("top-row y<476", (0, 0, 1920, 476)), ("far cells only", (0, 0, 480, 476))):
    sl = (slice(y0, y1), slice(x0, x1))
    v2 = abs(out[sl].sum()/c[sl].sum()-1); m2 = abs(mut[sl].sum()/c[sl].sum()-1)
    print(name, "value", v2, "control", m2, "margin_ok", m2 >= 9*v2)
```
