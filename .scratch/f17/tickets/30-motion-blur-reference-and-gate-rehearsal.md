```json plan-ticket
{
 "id": "30",
 "title": "Motion blur reference: numpy model of the stage, the exact box filter, layered scenes with accumulation, the literal export and the rehearsal of MBL-1",
 "epic": "F17.3",
 "kind": "reference",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "08d",
   "why": "tools/f17_fixtures.py is the one Python mirror of the fixtures (rule R4): the rehearsal of MBL-1 imports fixture('motion-bars', width, height) from it and this ticket re-implements no fixture"
  },
  {
   "id": "02",
   "why": "tests/f17/30.cmake calls the helper f17_add_python of ticket 02, which registers the ctest f17_30_python with the numpy interpreter line"
  }
 ],
 "needs": [],
 "decisions": [
  "D09",
  "D10",
  "D15"
 ],
 "lane": "motion-blur",
 "owns": [
  "tools/f17_reference_motion_blur.py",
  "tools/test_f17_reference_motion_blur.py",
  "tests/f17/30.cmake",
  "tests/f17/motion_blur_literals.h",
  ".scratch/f17/rehearsal/MBL-1.json"
 ],
 "anchors": [
  {
   "file": "shaders/temporal_motion.h",
   "find": "static float2 temporalMotion(",
   "why": "the convention of Motion pixels (current to previous, render pixels, +Y down) the model's motion arrays follow; read only"
  }
 ],
 "tests": [
  {
   "id": "test_30_hash_matches_the_integers",
   "level": "L1",
   "mutant": "shift by 16 instead of 15 in the second xor-shift: hash24(1, 0, 0) is no longer 7164471"
  },
  {
   "id": "test_30_blur_vector_scale_shutter_clamp",
   "level": "L1",
   "mutant": "multiply by render_to_output instead of dividing: motion (12, -5) at scale 0.5, shutter 0.5 and radius 32 gives (2.9999815, -1.2499923) instead of (11.9999815, -4.9999923); or zero a half-spread below 0.5 px: motion (0.6, 0) at scale 1 gives (0, 0) instead of (0.9999333, 0)"
  },
  {
   "id": "test_30_sky_motion_equals_the_projected_far_point",
   "level": "L1",
   "mutant": "use the y row of the matrix without the image flip: the pitch case gives (0, +16.3279) instead of (0, -16.3279)"
  },
  {
   "id": "test_30_tile_and_neighbour_maximum",
   "level": "L1",
   "mutant": "return the tile's own maximum from neighbour_max (no neighbours): tile 1 of the 8x2 case keeps (0, 0) instead of (-6, 0)"
  },
  {
   "id": "test_30_box_filter_closed_form",
   "level": "L1",
   "mutant": "integrate over [x, x + L] instead of [x + 0.5 - L/2, x + 0.5 + L/2]: pixel 6 of the step gives 0.75 instead of 0.3125"
  },
  {
   "id": "test_30_uniform_field_is_a_box_filter",
   "level": "L1",
   "mutant": "replace the jitter by the constant 0: every frame is the same image and the mean over 64 frames at pixel 34 is 0.5833 against the box filter value 0.65625, an error of 0.0729 above the bound 1/64"
  },
  {
   "id": "test_30_gather_table",
   "level": "L1",
   "mutant": "swap the two depth weights in sample_weight (each multiplies the other spread comparison): the static foreground pixel 7 of case B becomes 0.6 instead of 0.2"
  },
  {
   "id": "test_30_accumulation_of_a_moving_step_equals_the_box",
   "level": "L1",
   "mutant": "start the shutter interval at the frame time (offsets in [0, s] instead of [-s/2, s/2]): pixel 6 of the accumulated step is 0 instead of 0.3125"
  },
  {
   "id": "test_30_far_layer_shows_through_the_gaps",
   "level": "L1",
   "mutant": "ignore background_mask in render: pixel 9 of the 16x1 gap scene at tau = 0 has the colour 1.0 and the background depth instead of the far colour 0.25, depth 0.125 and motion (0, 0)"
  },
  {
   "id": "test_30_mutants_change_only_their_target",
   "level": "L1",
   "mutant": "make mutant='blur-scale' a no-op: the blur vector of the (12, -5) case stays (11.9999815, -4.9999923) instead of (5.9999815, -2.4999923)"
  },
  {
   "id": "test_30_exported_literals_are_current",
   "level": "L1",
   "mutant": "edit one float of tests/f17/motion_blur_literals.h by hand: the regenerated text differs from the committed file"
  },
  {
   "id": "test_30_rehearsal_inputs_come_from_the_shared_mirror",
   "level": "L1",
   "mutant": "take the blur vector from the fixture motion without the shutter fraction: rehearsal_inputs(64, 32) returns the vector (23.9999810, 7.9999937) instead of (11.9999810, 3.9999937); or move `import numpy` (or `import f17_fixtures`) to module level: the import under `sys.modules['numpy'] = None` exits 1 with ModuleNotFoundError"
  },
  {
   "id": "test_30_rehearsal_record_has_the_six_fields",
   "level": "L1",
   "mutant": "write the threshold as value + noise (no control term): the record of the 128x64 rehearsal has a threshold below value + sqrt(noise * (control_value - value)) and the field check fails"
  }
 ],
 "gates": [],
 "state": "cold-read"
}
```

## Objective
One numpy model computes the motion blur stage exactly as decisions D09 and D10 define it, proves on a constant velocity field
that the result is a box filter of the blur length, states which pixels may gather which on layered scenes, exports the
literals of the C++ twin and rehearses gate MBL-1 on the CPU.

## Contracts
The model is independent of the engine code: it includes no file under `src/` or `shaders/`. Arithmetic is float64: `stage`, `gather` and `box_filter` convert their array inputs with
`numpy.asarray(a, dtype=numpy.float64)` on entry (the float32 arrays of the mirror included; `rehearsal_inputs` returns
those arrays unchanged). `numpy`
and `f17_fixtures` are imported inside the functions that use them, never at module level: `import
f17_reference_motion_blur` succeeds in an interpreter without numpy (the key module of ticket 37 is loaded by
`{PY} tools/f17_check.py plan`, which has none; the last assertion of
`test_30_rehearsal_inputs_come_from_the_shared_mirror` checks it, "Fixture mirror" below). `python3 -I` puts no script folder on `sys.path`: both files insert
the absolute folder of the file, `pathlib.Path(__file__).resolve().parent` (that is `tools/`), at the front of `sys.path`
at module level before any import of a sibling module (the pattern of `tools/test_f16_band.py`), so the test can import
`f17_reference_motion_blur` and the module can import `f17_fixtures` when it runs as a script. The test finds the
committed header as `pathlib.Path(__file__).resolve().parents[1] / "tests" / "f17" / "motion_blur_literals.h"`,
independent of the working directory ctest uses. An image
is a numpy array of shape (height, width, channels); `image[y, x]` is the pixel whose centre is at (x + 0.5, y + 0.5), origin
top-left, +Y down. `motion[y, x]` is `Motion pixels`: the displacement from the current position to the previous-frame
position in render pixels (second anchor). Depth is reverse-Z: larger is nearer, 0 is the sky. A matrix is a sequence of 16
numbers, column-major: element (row r, column c) is `m[c * 4 + r]`.

**Constants** (the same values and sources as ticket 32, decision D09 as amended 2026-12-17): `MIN_HALF_SPREAD = 0.5`
(output pixels, [R123] p. 4, [R124] §5), `EPSILON = 1e-5` ([R124] §5), `DEPTH_SCALE = 1.0` (per metre, declared design
choice of D09; [R122] slide 62 fixes the form, research M17), `MAX_SAMPLES = 32`, `MAX_TILE = 64` (loop bounds).

**Functions** (each is the definition; ticket 32 writes the same formulas in C++ and MSL and is compared through the export):
1. `hash24(px, py, frame)`: with every product and xor reduced modulo 2^32:
   `h = (px * 0x9E3779B1) ^ (py * 0x85EBCA77) ^ (frame * 0xC2B2AE3D); h ^= h >> 16; h = h * 0x7FEB352D; h ^= h >> 15;
   h = h * 0x846CA68B; h ^= h >> 16; return h >> 8`. `jitter(px, py, frame) = hash24(px, py, frame) / 2**24`, in [0, 1).
2. `blur_vector(motion, render_to_output, shutter, max_radius, gate=1.0, mutant=None)` for one motion sample `(mx, my)` and
   `render_to_output = (rx, ry)` = render size / output size: `u = (mx / rx, my / ry)`; `v = u * shutter * gate`;
   `'blur-scale'`: `v = v * 0.5`; `'blur-sign'`: `v.y = -v.y`; `q = v / 2` (the half-spread vector); `l = hypot(q)`;
   `h = max(min(l, max_radius), MIN_HALF_SPREAD)`; result `q * (2h / (l + EPSILON))`, in output pixels. `max_radius` is the
   maximum half-spread `R`: the result is at most `2R` long; a half-spread below 0.5 px is raised to (just below) 0.5 px
   ([R123] p. 4, [R124] §5); a zero vector stays zero. `gate` is 0 when the history is invalid or the frame time is 0,
   else 1; `'blur-stale'` forces 1.
3. `sky_motion(render_position, render_size, current, previous, mutant=None)`: `'blur-sky'` → (0, 0). Otherwise with
   `(X, Y) = render_position`, `(W, H) = render_size`: `nx = 2X/W − 1`; `ny = 1 − 2Y/H`;
   `a = (c[0] − nx·c[3], c[4] − nx·c[7], c[8] − nx·c[11])`; `b = (c[1] − ny·c[3], c[5] − ny·c[7], c[9] − ny·c[11])` with
   `c = current`; `dir = cross(a, b)`, normalised, (0, 0) when its length is 0; `w = c[3]·dir.x + c[7]·dir.y + c[11]·dir.z`;
   if `w < 0` negate `dir` and `w`; `w ≤ 1e-6` → (0, 0); with `p = previous`: `pw = p[3]·dir.x + p[7]·dir.y + p[11]·dir.z`;
   `pw ≤ 1e-6` → (0, 0); `px = (p[0]·dir.x + p[4]·dir.y + p[8]·dir.z) / pw`; `py = (p[1]·dir.x + p[5]·dir.y + p[9]·dir.z) / pw`;
   result `((px − nx)·W/2, (py − ny)·(−H/2))`.
4. `tile_max(vector, tile)`: tile (tx, ty) holds the longest vector (largest squared length; on a tie the first in row-major
   order) among the pixels `(tx·tile + i, ty·tile + j)` inside the image; the tile grid is `ceil(W / tile) × ceil(H / tile)`.
   `neighbour_max(tiles)`: the longest among the tiles `(tx + i, ty + j)`, i, j ∈ {−1, 0, 1}, inside the grid, scanned j outer
   and i inner, the first on a tie.
5. `depth_weights(d_centre, d_sample, near, mutant=None)` → (background, foreground), [R122] slide 62: both depths 0 (sky)
   → (0.5, 0.5); `d_sample ≤ 0` → (1, 0); `d_centre ≤ 0` → (0, 1); otherwise `dz = near / d_sample − near / d_centre` (metres)
   and `(clamp(0.5 + DEPTH_SCALE·dz, 0, 1), clamp(0.5 − DEPTH_SCALE·dz, 0, 1))`; `'blur-depth'` swaps the two components.
   `spread(offset, half_spread) = clamp(half_spread − offset + 1, 0, 1)` ([R122] slide 62, scale 1).
   `sample_weight(d_centre, d_sample, h_centre, h_sample, offset, near, mutant=None)` = with `w = depth_weights(...)`:
   `w[0]·spread(offset, h_centre) + w[1]·spread(offset, h_sample)` ([R122] slide 63; no clamp: the result is in [0, 1]).
6. `gather(color, vector, depth, neighbour, tile, samples, frame, near, mutant=None, jitter_override=None)`: `neighbour`
   is the tile array (shape (ceil(H / tile), ceil(W / tile), 2)); for output pixel (px, py) with
   `vn = neighbour[py // tile, px // tile]`: if `hypot(vn) / 2 ≤ MIN_HALF_SPREAD + EPSILON` the result is `color[py, px]`
   unchanged ([R123] Listing 1); else with `n = min(max(samples, 1), MAX_SAMPLES)`, `j = jitter(px, py, frame)` (or
   `jitter_override` for every pixel when it is not `None`: a keyword of the tests only; the lower bound 1, not the 4 of
   `validatePostSettings` in `src/renderer/post/post_settings.h`, is the loop guard of the twin, ticket 32 item 10
   `n = samples < 1u ? 1u : …`, kept identical; the validator rejects 1 to 3 before any stage runs and no case here
   passes fewer than 4), for
   i = 0 … n − 1: `o = vn · ((((i + j) / n) · 2 − 1) / 2)`; `q = (floor(px + 0.5 + o.x), floor(py + 0.5 + o.y))`; a `q`
   outside the image has weight 0; `w = sample_weight(depth[p], depth[q], |vector[p]| / 2, |vector[q]| / 2, |o|, near)`;
   `out = color[p] + (1 / n) · Σ w · (color[q] − color[p])` ([R122] slide 64 written out).
7. `stage(color, motion, depth, shutter, max_radius, samples, frame, near, current=None, previous=None, gate=1.0,
   storage='exact', mutant=None)`: `near` (metres, required: the engine's is 0.05, `GPUPostChainParams::nearPlane`) turns a
   depth into the view distance `near / d`; output size from `color`, render size from `motion`; `render_to_output =
   render / output` per axis; `tile = min(max(ceil(max_radius), 1), MAX_TILE)` (the tile side is `R`, decision D09). For
   output pixel p: `rp = ((px + 0.5)·rx, (py + 0.5)·ry)`, render pixel `floor(rp)` clamped to [0, render size − 1] per axis; its depth
   `d`; its motion, or `sky_motion(rp, render size, current, previous)` when `d == 0` and both matrices are given;
   `vector[p] = blur_vector(...)`; `depth_out[p] = d`. Then `tile_max`, `neighbour_max`, `gather`. `storage='half'` rounds
   with `astype(numpy.float16).astype(numpy.float64)` (models the RGBA16Float textures of ticket 33) at the point each
   array is stored, and every later step reads the rounded array: `color` once on entry; `vector` and `depth_out` right
   after they are computed (`tile_max` and `gather` read the rounded ones: the engine keeps the depth in the vector
   texture); `tile_max` before `neighbour_max`; `neighbour_max` before `gather`; and the result. The returned dict holds
   the rounded arrays. `storage='exact'` rounds nothing (the export uses it). Returns a dict with keys `vector`, `depth`, `tile_max`, `neighbour_max`, `out`,
   `tile`.
8. `box_filter(color, vector)`: the exact result for one constant vector `v` of length L > 0: for pixel p with centre
   X, `(1 / L) ∫ color[floor(X + s·v/L)] ds` over s ∈ [−L/2, +L/2], samples outside the image contributing `color[p]`
   (the weight-0 rule of item 6). Computed exactly: the parameters where the segment crosses an integer x or y line are
   sorted and the integrand is constant between two consecutive crossings (take its value at the midpoint). `vector` is
   one pair `(vx, vy)`.
   Speed: `gather`, `stage` and `box_filter` work on whole numpy arrays, with Python loops only over the samples `i`, the
   frames and the crossings of one segment, never over the pixels (every pixel centre has the fractional part 0.5, so the
   crossings of a constant vector are the same for every pixel and `box_filter` is a weighted sum of shifted copies of
   `color`); `jitter` is then evaluated for all pixels at once in `numpy.uint64` arithmetic masked with `0xFFFFFFFF`
   after each product (a product of two 32-bit values fits in 64 bits), which gives the integers of item 1.
   Items 1, 2, 3 and 5 are each written once and serve both uses: with operators and numpy functions (`numpy.hypot`,
   `numpy.minimum`, `numpy.maximum`, `numpy.clip`, `numpy.where` inside `numpy.errstate(divide='ignore',
   invalid='ignore')`; numpy imported inside the function), one call takes single values (a number; a pair as a tuple) or
   whole arrays (a pair along the last axis) and gives the same result per element; a pair result is
   `numpy.stack((x, y), axis=-1)`, so `w[..., 0]` is its first component. `gather` and `stage` call these very functions on
   whole arrays (item 7's `vector[p] = blur_vector(...)` is one call on the array of all pixels): the module holds no
   second, array-only copy of a formula, so the literal tests of the single cases test the code the stage runs.
9. Layered scene (two-dimensional ground truth). `scene` is a dict: `size` (W, H); `background` (an array (H, W + 2M, 3) with
   margin `M`, pixel (x, y) of the image at time 0 being column x + M; `M` is no key of the dict: `render` derives it as
   `(background.shape[1] − W) // 2`, and a test's "margin `M`" only sizes the arrays it builds), `background_depth`,
   `background_velocity` (ux, uy) in
   pixels per frame; every colour of the dict (`object`, `pane`, `far`) is a triple `(r, g, b)`;
   optional `object` = `{rect: (x0, y0, x1, y1), color: (r, g, b), depth, velocity}` with
   `depth > background_depth`. `render(scene, tau)` at time offset `tau` in frames: pixel centre X is on the object when
   `X − velocity·tau` is inside `rect` (half-open); then colour, depth and velocity are the object's; otherwise the colour is
   the background array at `floor(X − background_velocity·tau)` (+ the margin), with the background depth and velocity.
   An index of `background` or `background_mask` outside the array raises `IndexError` (`render` checks it: numpy would
   wrap a negative index silently; the scenes here and in ticket 37 keep every index inside).
   Optional `pane` = `{rect, color, alpha, velocity}` (a transparent surface, decision D08): after the opaque result is
   known, a pixel centre X with `X − velocity·tau` inside `rect` gets `color = alpha·pane colour + (1 − alpha)·color`; depth
   and motion stay those of the opaque surface behind it.
   Optional static layer behind the moving one (the pickets behind the movers of `mb-disocclusion`; review finding 37-r1
   B1): `far` = `{color: (r, g, b), depth}` with `0 < depth < background_depth`, and `background_mask`, a boolean array
   (H, W + 2M) indexed like `background`. Where the mask is false at `floor(X − background_velocity·tau)` (+ the margin)
   and the pixel is not on the object, the pixel shows the far layer: its colour, its depth, velocity (0, 0). A scene
   without `far` ignores the mask.
   Returns `color`, `depth`, `motion` with `motion = −velocity` (a surface moving right was further left one frame ago).
   `accumulate(scene, n, shutter)` = the mean over i = 0 … n − 1 of `render(scene, shutter·((i + 0.5)/n − 0.5))['color']`
   (the stratum centres of a shutter interval centred on the frame time; the formula is typed here, never imported).

The keyword `mutant` is `None` or one of the five names `'blur-scale'`, `'blur-sign'`, `'blur-stale'`, `'blur-sky'`,
`'blur-depth'`; any other value raises `ValueError` in every function that takes it. `stage` passes it to `blur_vector`,
`sky_motion` and `gather`, `gather` to `sample_weight`, and `sample_weight` to `depth_weights`.

**Which pixels may gather which** (the table the tests prove; "half-spread" is half the blur vector length of a pixel; with
`DEPTH_SCALE` 1 per metre a sample "in front" or "behind" is at least 0.5 m nearer or farther, where the depth weights are
(0, 1) or (1, 0); a smaller difference mixes the two rows):

| centre pixel | sample pixel | weight |
|---|---|---|
| static background | moving object in front, within the object's half-spread | 1 (the object smears over the background) |
| moving object | background behind it, within the object's half-spread | 1 (the object becomes transparent at its edges) |
| static foreground (half-spread 0, or at most 0.5 px when raised by the floor) | moving background behind it, 1 + the foreground's half-spread or more away | 0 (a sharp foreground stays sharp) |
| moving background | static foreground in front, 1 + the foreground's half-spread or more away | 0 (the foreground's own blur does not reach the centre) |
| moving background | background at the same depth, within both half-spreads | 1 (each of the two equal depth weights 0.5 multiplies a spread comparison of 1) |
| static far layer | moving layer in front, within the mover's half-spread | 1 (the same rule as the first row: a correct filter CHANGES static pixels that lie behind a mover) |
| any pixel whose neighbour maximum has a half-spread of at most 0.5 px + `EPSILON` | — | the pixel is copied unchanged |

The one-dimensional scenes and the layered scenes of the tests below use depths 0.5, 0.25 and 0.125 with `near = 1`
(distances 2, 4 and 8 m: every pair differs by at least 2 m, beyond the 0.5 m of the clamp); the export uses the engine's `near = 0.05` with depths `0.05 / z` for distances `z` in
metres, and the rehearsals of ticket 37 use `near = 1` with depths `1 / z` (the same view distances `near / d`).

**Literal cases the tests compare with** (each computed by the command quoted):
- hash: `python3 -c "M=0xFFFFFFFF;j=lambda x,y,f:[h:=(x*0x9E3779B1^y*0x85EBCA77^f*0xC2B2AE3D)&M,h:=h^h>>16,h:=h*0x7FEB352D&M,h:=h^h>>15,h:=h*0x846CA68B&M,h:=h^h>>16][-1]>>8;print([j(*a) for a in ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(7,3,5),(1919,1079,4095))])"`
  → `[0, 7164471, 12886244, 11169684, 1085969, 11578495]`.
- vector (item 2 typed as a lambda `B(motion, render_to_output, shutter, R)` with gate 1):
  `python3 -I -c "import math;e=1e-5;B=lambda m,r,s,R:(lambda q:(lambda l:(q[0]*2*max(min(l,R),0.5)/(l+e),q[1]*2*max(min(l,R),0.5)/(l+e)))(math.hypot(*q)))((0.5*m[0]/r[0]*s,0.5*m[1]/r[1]*s));print(B((12,-5),(0.5,0.5),0.5,32),B((12,-5),(0.5,0.5),0.5,3.25),B((0.6,0),(1,1),0.5,32),B((6,-2.5),(1,1),0.5,32),B((24,8),(1,1),0.5,32),B((24,8),(1,1),1.0,32))"`
  → `(11.99998153848994, -4.999992307704142) (5.99999076924497, -2.499996153852071) (0.9999333377774814, 0.0)
  (2.999981538575147, -1.2499923077396446) (11.99998102636404, 3.99999367545468) (23.99998102634904, 7.99999367544968)`:
  unclamped at radius 32; clamped to the length 2R = 6.5 at radius 3.25; the half-spread 0.15 raised to 0.5; the mutant
  that multiplies by `render_to_output`; the `motion-bars` vector of the rehearsal and its no-shutter mutant.
- depth weights and spread (`near = 1`): `depth_weights(0.5, 0.45, 1)` = (0.7222222222222223, 0.2777777777777777),
  `depth_weights(0.5, 0.25, 1)` = (1, 0), `depth_weights(0, 0.5, 1)` = (0, 1), `spread(8, 8)` = 1, `spread(8.5, 8)` = 0.5
  (the commands of ticket 32, "Reference values").
- sky, render size 1280×720, vertical field of view 60°, position (640, 360):
  `python3 -c "import math;print(360/math.tan(math.radians(30))*math.tan(math.radians(1.5)))"` → `16.327924776304382`: a yaw
  of +1.5° towards +X since the previous frame gives (16.327924776304382, 0), a pitch up of 1.5° gives
  (0, −16.327924776304382) (the direction now at the image centre was to the right, or above, one frame ago).
  **The matrices of the sky test, typed (they carry the sign convention the test exists for).** Angles in degrees, `yaw`
  = −90 looks along −Z and a larger yaw turns towards +X; `pitch` > 0 looks up:
  `front = (cos p·cos y, sin p, cos p·sin y)`; `right = normalize(cross(front, (0, 1, 0)))`; `up = cross(right, front)`;
  view matrix (column-major, eye `e`): `V = [right.x, up.x, −front.x, 0, right.y, up.y, −front.y, 0, right.z, up.z,
  −front.z, 0, −right·e, −up·e, front·e, 1]`; projection `P`: all 0 except `P[0] = g / aspect`, `P[5] = g`, `P[11] = −1`,
  `P[14] = near`, with `g = 1 / tan(30°)`, `aspect = 1280 / 720`, `near = 0.05`; `M = P·V`, element
  `M[c·4 + r] = Σ_k P[k·4 + r] · V[c·4 + k]`. Previous: yaw −90, pitch 0, eye (0, 0, 0). Current of the yaw case: yaw
  −88.5; of the pitch case: yaw −90, pitch 1.5; of the translation case: yaw −90, pitch 0, eye (3, 1, 2); of the
  behind-the-camera case: yaw 30 (120° from the previous axis), which the same formulas give as (0.0, 0.0) at (640, 360)
  (the previous `w` of the current view axis is cos 120° < 0: the `pw ≤ 1e-6` branch).
  **The brute-force value of the test** for a position (X, Y), built from the camera basis and never from `sky_motion`:
  `nx = 2X/W − 1`, `ny = 1 − 2Y/H`; `dir = right·(nx·aspect / g) + up·(ny / g) + front` with the CURRENT basis; the point
  `(10^6 · dir, 1)` is multiplied by the current and by the previous matrix; each clip result gives the pixel
  `((x/w + 1)·W/2, (1 − y/w)·H/2)`; expected motion = previous pixel − current pixel. Recomputed by the planner with these
  formulas in the standard library: yaw case at (640, 360) → (16.327924776304343, −0.0), at (320.5, 180.5) →
  (20.341915284927303, 2.315858821259127); pitch case at (640, 360) → (0.0, −16.327924776304382), at (320.5, 180.5) →
  (−2.5371109125800473, −17.815332461652492); function and brute force agree to 5e-14 pixel in the four cases.
- one-dimensional scenes, 16 pixels wide and 1 high, 4 samples, jitter forced to 0.5 (the test passes `jitter_override=0.5`,
  a keyword of `gather` used by tests only), neighbour maximum (8, 0) everywhere, `near = 1` (the tests call `gather`
  directly, frame 0, with `tile = 1` and `neighbour` an array of shape (1, 16, 2), one entry per pixel; `color` has shape
  (1, 16, 3) with three equal channels, `vector` (1, 16, 2), `depth` (1, 16); the results are read on channel 0):
  U: colour 1 for x ≥ 8 else 0, vector (8, 0), depth 0.5 everywhere → pixel 6 = 0.25, pixel 8 = 0.5.
  A: object on 6 ≤ x < 10 (colour 1, vector (8, 0), depth 0.5) over a static background (colour 0, depth 0.25) → pixel 4 =
  0.25, pixel 7 = 0.5, pixel 0 = 0 exactly.
  B: static foreground on 6 ≤ x < 10 (colour 0.2, depth 0.5) over a moving background (colour 1, vector (8, 0), depth 0.25) →
  pixel 7 = 0.2 exactly, pixel 4 = 1; with `mutant='blur-depth'` pixel 7 = 0.6.
  B′: case B with background colour `x` → pixel 4 = 3.25; with `mutant='blur-depth'` 2.3.
  E (the early return, last row of the gather table): case U with every vector (1, 0), neighbour maximum (1.00001, 0) and
  `jitter_override=0` → every pixel equals its input exactly (half-spread 0.500005 ≤ `0.5 + EPSILON`); without the early
  return sample 0 (offset −0.500005, position 7.999995) falls on pixel 7 and pixel 8 becomes 0.75000125 instead of 1:
  `python3 -I -c "o=1.00001*((((0+0)/4)*2-1)/2);s=min(max(0.5-abs(o)+1,0.0),1.0);w=0.5*s+0.5*s;print(o, 8.5+o, 1.00001/2<=0.5+1e-5, 1+w*(0-1)/4)"`
  → `-0.500005 7.999995 True 0.75000125`.
  Commands: `python3 -c "print(0+1*(1-0)/4, 1+((0-1)+(0-1))/4, 0.2+2*(1-0.2)/4, 4+((1-4)+(3-4)+(5-4))/4, 4+((1-4)+(3-4)+(5-4)+(0.2-4))/4)"`
  → `0.25 0.5 0.6000000000000001 3.25 2.3` (the per-sample weights are derived in ticket 32, "Worked example"; a standard-
  library model of items 2 to 6 reproduced the seven values).
- box filter of the step (colour 1 for x ≥ 8 else 0, 16 wide) with vector (8, 0):
  `python3 -c "print((10.5-8)/8, (12.5-8)/8)"` → `0.3125 0.5625` at pixels 6 and 8.
- accumulation of the same step as a background moving at (16, 0) pixels per frame, shutter 0.5, 64 sub-frames (the scene:
  `size` (16, 1), margin `M` = 8 — the background moves at most 16 · 0.25 = 4 pixels from its place at time 0 within the
  shutter interval —, `background` of shape (1, 32, 3) with colour 1 in the columns `c` with `c − 8 ≥ 8` and 0 elsewhere,
  `background_depth` 0.5, `background_velocity` (16, 0), no object): 0.3125 and 0.5625 at pixels 6 and 8 (`python3 -c "n=64;s=0.5;u=16;a=lambda p:sum(1.0 for i in range(n) if (p+0.5-u*(s*((i+0.5)/n-0.5)))>=8)/n;print(a(6),a(8))"`
  → `0.3125 0.5625`).
- stratification bound: a model output differs from `box_filter` by at most `A·K / n` at a pixel whose segment crosses K edges
  of height A (one sample per stratum of length L / n); for the step and 12 samples, `python3 -c "print(1/12)"` →
  `0.08333333333333333`.

**The export** (`literals --out FILE`, writes the file itself). Scene `twin`: output 16 × 8, render 8 × 4, shutter 0.5,
maximum radius `R` = 1.7 (tile side 2, a grid of 8 × 4 tiles), 4 samples, frames 0 and 5, `near` 0.05; render pixel (x, y)
has the view distance `z(x) = 1 + 0.3·x + (0.5 if x ≥ 4 else 0)` metres and the depth `0.05 / z(x)`, except depth 0 (sky)
at (7, 0) and (7, 1), and motion `(3 − 0.75·y, 0.5·x − 1.25)`; output pixel (x, y) has colour `((3·x + 5·y) mod 7) / 2`
in every channel; matrices: projection with vertical field of view 60°, aspect 2, near plane 0.05, reverse-Z infinite
(`m[0] = g / aspect`, `m[5] = g`, `m[11] = −1`, `m[14] = 0.05`, `g = 1 / tan(30°)`), camera at the origin looking along −Z
(`previous`), yawed by +12° towards +X (`current`): the formulas typed under "The matrices of the sky test" with
`aspect = 2`, previous yaw −90 and current yaw −78, pitch 0, eye (0, 0, 0) (the module has its own private builder; the
test keeps its own copy). The export runs `stage` with `storage='exact'`. Why these values (a standard-library model of items 1 to 7, the
scratch script of the planner, recomputed while revising for decision D09 as amended): neighbouring distances differ by
0.3 m and by 0.8 m across x = 4, so the depth weights are both unclamped and clamped; the radius 1.7 clamps one render
pixel ((6, 0): half-spread 1.737) and two render pixels are raised by the floor ((2, 3) and (3, 3): half-spread 0.395); the
eight sky output pixels have blur vectors between 1.73 and 2.16 output pixels long; over the 1024 samples of the two frames
the model counts 666 at equal depth, 195 with unclamped depth weights, 33 clamped, 62 involving the sky, 68 outside the
image, and 436 spread comparisons strictly between 0 and 1; no tile or neighbour maximum is ambiguous and 121 of the 128
output pixels are stable. (The scene of the first draft, radius 4 with distances `0.05 / (0.25 + 0.03125·x)`, had equal
longest candidates in tile (1, 1) and would have stopped the command with `ambiguous maximum`.)

Two functions build the export: `twin_literals()` computes the scene for both frames and returns a dict from each
constant name below (`"kOutputWidth"` … `"kTolerance"`) to its value (an `int`, a `float`, a flat list, or for `kBlur` a
list of two lists); it raises `ValueError("ambiguous maximum at tile (x, y)")` (with the tile's coordinates) in the case
stated below. `literals_text()` formats that dict as the text of the file. `literals --out FILE` writes `literals_text()`
to FILE (UTF-8, `\n` line ends, created or replaced) and prints nothing; on the `ValueError` it prints the message on standard output,
writes nothing and exits 1. The file `tests/f17/motion_blur_literals.h` is, line by line:
`// Generated by tools/f17_reference_motion_blur.py literals (ticket 30); do not edit.`,
`#pragma once`,
`namespace phosphor::f17_motion_blur_literals {`,
one declaration per constant in the order of the list below,
`}  // namespace phosphor::f17_motion_blur_literals`,
and a final newline; no `#include`. Integer constants are `inline constexpr unsigned
int`, the others `inline constexpr float`; an array is written on one line as `= {a, b, …};` (`kBlur` as
`= {{…}, {…}};`). Indices: output pixel (x, y) is `y·16 + x`, render pixel (x, y) is `y·8 + x`, tile (tx, ty) is
`ty·8 + tx`; a pair (a vector or a motion) is stored x then y at `2·index` and `2·index + 1`. The constants, in order:
- unsigned int: `kOutputWidth` 16, `kOutputHeight` 8, `kRenderWidth` 8, `kRenderHeight` 4, `kTilesX` 8, `kTilesY` 4,
  `kTileSize` 2, `kSamples` 4, `kFrames[2]` = {0, 5};
- float: `kShutter` 0.5, `kMaxRadius` 1.7, `kNearPlane` 0.05;
- float `kCurrent[16]`, `kPrevious[16]`: the two matrices, column-major (`m[c·4 + r]`);
- float `kColor[128]`: the colour of each output pixel (the three channels are equal; the twin copies it into r, g and b
  and sets the fourth channel to 1);
- float `kMotion[64]`: the motion pair of each render pixel as given to `stage` (the formula of the scene at every render
  pixel, the sky pixels (7, 0) and (7, 1) included: there the stage, and the twin of ticket 32, use `sky_motion` instead);
  float `kDepth[32]`: its depth;
- float `kVector[256]`: the blur vector pair of each output pixel;
- float `kTileMax[64]`, `kNeighbourMax[64]`: the pair of each tile;
- float `kBlur[2][128]`: `kBlur[f][y·16 + x]` = the first channel of `out` of frame `kFrames[f]`;
- unsigned int `kStable[128]` (0 or 1) of each output pixel;
- float `kTolerance`.
A float is printed as `repr(float(numpy.float32(v))) + "f"`: the shortest decimal of the float64 equal to the nearest
float32, which a C++ compiler reads back as that float32:
`python3 -I -c "import struct;f=lambda v:repr(struct.unpack('f',struct.pack('f',v))[0])+'f';print(f(0.05), f(2**-13), f(1.7), f(3.0))"`
→ `0.05000000074505806f 0.0001220703125f 1.7000000476837158f 3.0f`; an integer is printed as `str(v)`. `kStable[p]` is 1 when, for both frames and every
sample of pixel p, each coordinate of the sample position is at least 1/1024 pixel from an integer, and every argument of
pixel p where a branch or a clamp switches is at least 1/1024 from the switch: the unclamped half-spread `l` of item 2
against 0.5 and `R`; the neighbour maximum's half-spread against `0.5 + EPSILON` (item 6); `0.5 ± dz` against 0 and 1
(item 5, when `dz ≠ 0`); `h − offset + 1` against 0 and 1 for both half-spreads of every sample. These are the
arguments computed for pixel p itself (its own `l`, its tile's neighbour maximum, and per sample the `dz`, the offset and
the two half-spreads); the own `l` of a sample pixel is not tested, it enters only through that pixel's half-spread,
which `min` and `max` change continuously. A pixel that takes the early return of item 6 forms no samples (only its own `l`
and the neighbour-maximum test apply), and a sample outside the image is tested for its position only (it has no `dz` and
no sample half-spread). Recomputed by the cold-read fixer (2026-12-18) with a standard-library model
of items 1 to 7: the counts 666, 195, 33, 62, 68 and 436 above, no ambiguous maximum and 121 stable pixels; testing the
sample pixels' own `l` as well, or the `dz` and spreads of the outside samples at the clamped pixel, leaves the same 121
pixels, and no pixel of the scene takes the early return. The twin compares `kVector`
and `kBlur` only where `kStable` is 1 (a float32 implementation may take the other branch elsewhere). The command exits 1
with the message `ambiguous maximum at tile (x, y)` when the longest candidate of a tile maximum or of a neighbour
maximum and another candidate that is not an equal vector differ in squared length by less than 1/1024 (equal vectors are
skipped, not taken as the second longest: (3, 0), (3, 0), (2.9999, 0) is ambiguous,
`python3 -I -c "print(9-2.9999**2, 1/1024, 9-2.9999**2 < 1/1024)"` → `0.000599990000001327 0.0009765625 True`) (the tile arrays are compared at every
element); `(x, y)` is `(tx, ty)` of the tile whose tile maximum or neighbour maximum is computed. `twin_literals` makes this
check on the candidates of the scene `twin`; `tile_max` and `neighbour_max` keep the first-on-a-tie rule of item 4 and
never raise (the tests and the rehearsals of ticket 37 call `stage` on other scenes). `kTolerance` = 2^−13 = 0.0001220703125, 26.9 times a float32 bound of the gather error: colour differences up to
3, a weight error of `2^−21 + 2^−20` (the two divisions of `dz` at distances up to 3.6 m and the spread at half-spreads up to
2), and one unit in the last place at 3 for the result
(`python3 -I -c "e=2**-21+2**-20;b=3*e+2**-22;print(b,2**-13,2**-13/b)"` → `4.5299530029296875e-06 0.0001220703125
26.94736842105263`).

**Rehearsal of MBL-1 (method rule M2; record format of conventions rule R4).** `rehearse --out DIR [--size WxH]` (default
size 1280x720) calls the function `rehearse(out_dir, width=1280, height=720)`, which creates `out_dir`
(`mkdir(parents=True, exist_ok=True)`), computes the record, prints the two lines below, writes `out_dir/MBL-1.json` and
returns the record as a dict. The function takes its inputs from `rehearsal_inputs(width, height)` → `(color, motion, depth, vector)`: the three arrays
of `f17_fixtures.fixture("motion-bars", width, height)` (ticket 08d: `color` (H, W, 3), `motion` (H, W, 2) in render pixels,
`depth` (H, W); render size equal to output size) and `vector` = `blur_vector(motion[0, 0], (1, 1), 0.5, 32)`. The model
runs with shutter 0.5, maximum radius 32, 12 samples and `near` 0.05 (the fixture has one distance, so every depth weight is
(0.5, 0.5) and the stage is the box filter up to the stratification of the samples). Metric: `box_error` = the mean over all pixels and channels of
`|out − box_filter(color, vector)|`: how far the stage output is from the exact box filter of the fixture's constant
vector. Evaluated for frames 0 … 15: `v_k` with exact storage, `h_k` with half storage, `m_k` with the mutant `blur-scale`
and half storage. The command writes `DIR/MBL-1.json` with exactly the six keys of rule R4:

| key | content |
|---|---|
| `gate` | `"MBL-1"` |
| `command` | the string `{NPY} tools/f17_reference_motion_blur.py rehearse --out <DIR>` with `<DIR>` as given, followed by ` --size <W>x<H>` when the size is not 1280x720 (the placeholder form of tickets 10, 20 and 40) |
| `value` | the mean of `v_k` (the box error the unmutated stage is expected to show) |
| `control_value` | `min_k m_k` (the smallest box error of the named control `blur-scale`) |
| `noise` | `max(max_k |h_k − value|, 2^−24)` (half-float storage and frame-to-frame jitter) |
| `threshold` | `value + math.sqrt(noise * (control_value - value))` in float64: the gate passes when `box_error <= threshold` |

and prints one line `MBL-1 box_error value … noise … control blur-scale … margin … threshold …` with
`margin = (control_value − value) / noise` (each `…` is `repr` of the float64 value), then one line
`MBL-1 mutant blur-sign box_error …` (the minimum over the
frames, with half storage like `m_k`; printed only, not a field: `blur-sign` is no control of MBL-1 — each half of the fixture varies along one axis and
the shutter is centred, so negating the y component changes the result only near the row `height / 2`; its device control
is the key `motion-blur-spin` of ticket 37). After the function has printed both lines and written the record, the
command prints the third line `MBL-1: margin below 9` and exits 1 when the margin is below 9 (the threshold then separates neither side by three noise widths: `sqrt(9) = 3`), else it exits 0; every line the module prints goes to standard output. The threshold is copied from this record
into the gate object of ticket 38 (`threshold_value`) when that ticket is frozen; no other file stores it.

**Fixture mirror (conventions rule R4, open items M8 and G9).** This module holds no fixture: `import f17_fixtures` (ticket
08d, the one Python mirror, tied to the C++ header of ticket 08a by that ticket's literal sample points). For `motion-bars`
ticket 08a states a constant motion of (24, 8) render pixels and a distance of 6 m; with shutter 0.5 and equal sizes the
blur vector is (11.99998102636404, 3.99999367545468), length 12.649090640705142 (the vector command of "Literal cases";
`python3 -c "import math; print(0.5*24, 0.5*8, math.hypot(12,4))"` → `12.0 4.0 12.649110640673518` before the factor
`l / (l + EPSILON)`), a half-spread of 6.32 between the floor 0.5 and `R` = 32: the fixture exercises the filter.
`test_30_rehearsal_inputs_come_from_the_shared_mirror` checks, on `rehearsal_inputs(64, 32)`, first that `vector` is
within 1e-9 of (11.99998102636404, 3.99999367545468), then the shapes (32, 64, 3), (32, 64, 2), (32, 64), then that
the three arrays are the very arrays `f17_fixtures.fixture("motion-bars", 64, 32)` returns (`numpy.array_equal`), and
last that the module imports without numpy: `subprocess.run([sys.executable, "-I", "-c", "import sys;
sys.modules['numpy'] = None; sys.path.insert(0, sys.argv[1]); import f17_reference_motion_blur", tools_dir],
capture_output=True, text=True)` with `tools_dir = str(pathlib.Path(__file__).resolve().parent)` has `returncode == 0`
(asserted, with `stderr` as the message). The `None` entry makes any `import numpy` raise `ModuleNotFoundError`
(checked: `uv run --offline --no-project --with numpy python -I -c "import sys; sys.modules['numpy'] = None; import numpy"`
exits 1 with `ModuleNotFoundError: import of numpy halted; None in sys.modules`); `tools/f17_fixtures.py` imports numpy
at module level, so a module-level `import f17_fixtures` fails the check too.

Command line: `stage` is a library function only; subcommands `literals --out FILE` and `rehearse --out DIR [--size WxH]`,
parsed with `argparse` in `main()` under `if __name__ == "__main__":`.

**Interpreter.** `{NPY}` stands for the command the helper `f17_add_python(<id> numpy <script>)` of
`tests/CMakeLists.txt` (ticket 02) registers, `${UV_EXECUTABLE}` being `uv`:
`uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I` (grep
`--with mitsuba` in `tests/CMakeLists.txt`); ctest `f17_30_python` always runs that line. Both scripts of this ticket
need numpy and no mitsuba, so a manual red or green run, and the manual `literals` and `rehearse` commands, may use
`uv run --offline --no-project --with numpy python -I` instead (conventions R13, last bullet); the `command` field of the
record keeps the five characters `{NPY}`, never the resolved line.

**Test script and stubs (conventions R13 with its amendment of 2026-12-20, the stricter runner of the reference tickets,
which wins over the default of R13, as in tickets 20 and 40).** `tools/test_f17_reference_motion_blur.py` is a plain
script that calls every function named `test_30_*` in file order; an `AssertionError` prints `FAIL <name>: <message>`,
any other exception prints `BROKEN <name>: <ExceptionName>: <message>` (a broken test, not a red: a stop of the step,
in every step). The last line is `OK` (exit 0) or `FAILED <n>` (exit 1), `n` counting the FAIL and BROKEN lines. Every
test asserts on a type, shape, key set, count or file existence first, then on the numbers, so that it fails by assertion
against the stubs (an array compared before its shape is asserted can raise `ValueError` from broadcasting, which is
BROKEN). Step 1 creates the module with every public name of this section as a stub, so that each later red run executes
and fails by assertion: `hash24` returns 1; `jitter` 2.0; `blur_vector` and `sky_motion` `(-1.0, -1.0)`; `tile_max` and
`neighbour_max` their first argument unchanged; `depth_weights` `(-1.0, -1.0)`; `spread` and `sample_weight` `-1.0`;
`gather` and `box_filter` a copy of `color`; `stage` a dict with `out` = a copy of `color`, `tile` 1 and float64 zero
arrays for the other keys, with (H, W) the output size of `color`: `vector` (H, W, 2), `depth` (H, W), `tile_max` and
`neighbour_max` (H, W, 2) (the grid `ceil(H / tile) × ceil(W / tile)` at `tile` 1); `render` a dict of float64 zero
arrays with `(W, H) = scene['size']`: `color` (H, W, 3), `depth` (H, W), `motion` (H, W, 2); `accumulate` a zero array
(H, W, 3) with `(W, H) = scene['size']`; `twin_literals` `{}`; `literals_text` the empty string; `rehearsal_inputs`
`(None, None, None, (0.0, 0.0))`; `rehearse` writes nothing and returns `{}` (the record test asserts the file exists
first, Step 5). A typed literal of a test compares with `==`
when the text marks it exact (`exactly`, `==`) and within an absolute 1e-12 otherwise, unless the test states its own
tolerance (1/12, 1e-6 pixel, …). Every image of the tests has three equal channels (shape (H, W, 3)); a test compares
channel 0 (`[y, x, 0]`), and a colour the text gives as one number `c` is `(c, c, c)`.

## Steps
### Step 1 — Stub module, registration, and the tests of vector, hash, sky and tiles (red by value)
- **Do:** Create `tools/f17_reference_motion_blur.py` with the stubs of "Test script and stubs" and `tests/f17/30.cmake` with
  the line `f17_add_python(30 numpy tools/test_f17_reference_motion_blur.py)` (ctest `f17_30_python`). Write
  `tools/test_f17_reference_motion_blur.py` with the first four tests of the JSON block (literals of
  Contracts; the vector test checks the first three values of the vector command within 1e-12 — unclamped, clamped to
  `2R`, raised by the floor — and that motion (0, 0) and gate 0 give (0, 0) exactly; the sky test also compares `sky_motion` with a brute-force projection written in the test: the point
  `10^6 · dir` projected by both matrices, as typed in "The brute-force value of the test", for the yaw case and the pitch
  case at the positions (640, 360) and (320.5, 180.5), tolerance 1e-6 pixel; the two literals ±16.327924776304382 at
  (640, 360) within 1e-9; the translation case at (640, 360) within 1e-9 pixel of (0, 0) — a translation gives exactly 0
  only at the image centre in float64, about 4e-14 elsewhere; the behind-the-camera case at (640, 360) exactly (0, 0), the `pw ≤ 1e-6`
  branch). The tile test uses the 8 × 2 image of vectors that
  are zero except (−6, 0) at pixel (0, 0) and (3, 4) at pixel (5, 1), tile 2: it asserts first that both results have the
  shape (1, 4, 2) (the stub returns its (2, 8, 2) input: an assertion, not a broadcasting `ValueError`), then tile maxima
  `(−6,0), (0,0), (3,4), (0,0)`, neighbour maxima `(−6,0), (−6,0), (3,4), (3,4)`. Run the red, then write functions 1 to 4 without their `mutant`
  branches (the keyword is accepted and ignored; step 2 adds the branches after their test).
- **Red:** `{NPY} tools/test_f17_reference_motion_blur.py` runs, prints four `FAIL` lines and no `BROKEN` line, and ends
  with `FAILED 4`.
- **Green:** it prints the last line `OK` (the file then holds the 4 functions `test_30_*`; the script prints no count).
- **Stop if:** `{NPY}` cannot import numpy (the offline numpy interpreter of the conventions is not available to the writer);
  a red run of any step prints a `BROKEN` line or a traceback (a test raised against a stub: fix the test's shape or
  existence assertion, never the count);
  `tests/CMakeLists.txt` has no `f17_add_python` (ticket 02 is not in the base); the yaw case returns (−16.33, 0) (the
  view matrix of the test was built with the other yaw sign, or a term of `sky_motion` is flipped: find which against the
  typed formulas and report; do not change `sky_motion` to make the test pass — `kCurrent` of the export and the twin of
  ticket 32 depend on this sign).

### Step 2 — Weights, gather and the box filter
- **Do:** Add `test_30_gather_table`, `test_30_box_filter_closed_form`, `test_30_uniform_field_is_a_box_filter` (64 × 1 step
  at x = 32, vector (16, 0), depth 0.5, 12 samples, `near = 1`, `gather` called directly with `tile = 1` and `neighbour`
  (16, 0) at every pixel, frame k — `stage` is still a stub in this step: first `box_filter(color, (16, 0))` at pixel 34 is 0.65625
  (`python3 -c "print((34.5+8-32)/16)"` → `0.65625`); then for frames 0 … 63 every pixel is within 1/12 of `box_filter`, and
  the mean over the 64 frames is within 1/64 of it at every pixel; while drafting, a standard-library prototype of the
  formulas of Contracts measured 0.0729 and 0.0078 for these two maxima) and `test_30_mutants_change_only_their_target`.
  `test_30_gather_table` checks the one-dimensional cases U, A, B, B′ and E of Contracts without a mutant (the exact ones,
  which Contracts marks `exactly` — case A pixel 0, case B pixel 7, every pixel of case E — with `==`, the others within
  1e-12) and the depth-weight and spread literals of Contracts.
  `test_30_mutants_change_only_their_target` works function by function: each mutant gives the stated value in its target,
  and every other function evaluated on the same case with that mutant equals its value with `mutant=None`; the
  cross-checks are exactly the ones listed last below (a function that reaches the target through the forwarding of
  Contracts, such as `gather` with `'blur-depth'`, is a target, not a cross-check). Cases:
  `blur_vector((12, -5), (0.5, 0.5), 0.5, 32)` with `'blur-scale'` → (5.999981538518343, −2.499992307715976), with
  `'blur-sign'` → (11.99998153848994, 4.999992307704142), with `gate=0.0` → (0, 0) exactly and with `gate=0.0` and
  `'blur-stale'` → (11.99998153848994, −4.999992307704142), all within 1e-12
  (`python3 -I -c "import math;e=1e-5;V=lambda v,R:(lambda q:(lambda l:(q[0]*2*max(min(l,R),0.5)/(l+e),q[1]*2*max(min(l,R),0.5)/(l+e)))(math.hypot(*q)))((v[0]/2,v[1]/2));u=(12/0.5*0.5,-5/0.5*0.5);print(V((u[0]*0.5,u[1]*0.5),32),V((u[0],-u[1]),32),V(u,32),V((0*u[0],0*u[1]),32))"`
  → `(5.999981538518343, -2.499992307715976) (11.99998153848994, 4.999992307704142) (11.99998153848994, -4.999992307704142)
  (0.0, -0.0)`); `sky_motion` of the yaw case at (640, 360) with `'blur-sky'` → (0, 0) exactly; `depth_weights(0.5, 0.25,
  1)` with `'blur-depth'` → (0, 1), and `gather` of case B at pixel 7 → 0.6 and of case B′ at pixel 4 → 2.3 with
  `'blur-depth'` (within 1e-12); `blur_vector` with `'blur-depth'` or `'blur-sky'`, `sky_motion` with any other of the
  five names and `depth_weights` with any other of the five names equal their unmutated values. Run the red, then implement
  functions 5, 6, 8 and the five mutants `blur-scale`, `blur-sign`, `blur-stale` (forces the gate to 1), `blur-depth`,
  `blur-sky`, with the `ValueError` for any other name.
- **Red:** before the functions are written the script prints four `FAIL` lines, no `BROKEN` line, and ends with
  `FAILED 4` (the four new tests; the stub `box_filter` returns 1.0 at pixel 34; the step-1 `blur_vector` ignores
  `'blur-scale'`).
- **Green:** the last line `OK` (8 functions `test_30_*`).
- **Stop if:** case A pixel 0 is not exactly 0 or case B pixel 7 is not exactly 0.2 (a weight is non-zero where the table
  says no pixel is gathered: report the four sample weights).

### Step 3 — The stage and the layered scenes
- **Do:** Add `test_30_accumulation_of_a_moving_step_equals_the_box` (the literal above, and
  for the object scene of size 64 × 8 with a black background (margin `M` = 0: the background does not move, so
  `background` is a zero array of shape (8, 64, 3)) of depth 0.25 and velocity (0, 0) and an object of colour
  (1, 1, 1), depth 0.5, rectangle (24, 2, 40, 6) and velocity (16, 0), at shutter 0.5, maximum radius 32, 12 samples,
  `near = 1` and frames 0 to 3: every pixel of `stage(...)['out']` computed from `render(scene, 0)` is within 2/12 of
  `accumulate(scene, 64, 0.5)`: two edges of height 1; a standard-library model of the amended items measured 0.0625) and
  `test_30_far_layer_shows_through_the_gaps` (a 16 × 1 scene with margin 8: `background` of colour 1 and depth 0.5 with
  velocity (4, 0), `background_mask` true only where the image column at time 0 is 4 … 7, `far` of colour 0.25 and depth
  0.125: `render(scene, 0)` has colour 1, depth 0.5 and motion (−4, 0) at pixel 5 and colour 0.25, depth 0.125 and motion
  (0, 0) at pixel 9; `render(scene, 1)` has colour 1 at pixel 9 and 0.25 at pixel 5; the same scene with
  `pane` = `{rect: (8, 0, 12, 1), color: (0, 0, 0), alpha: 0.25, velocity: (2, 0)}` added: `render(scene, 0)` has colour
  0.1875, depth 0.125 and motion (0, 0) at pixel 9 (the pane over the far layer), and `render(scene, 2)` has colour 0.75,
  depth 0.5 and motion (−4, 0) at pixel 13 (the pane, moved by 4, over the background) and colour 0.25 at pixel 9 (the pane
  has left it; a `render` that ignores `pane` gives 0.25 at pixel 9 of `tau = 0`, and one that swaps `alpha` and
  `1 − alpha` gives 0.0625 and 0.25):
  `python3 -I -c "a=0.25; print(a*0+(1-a)*0.25, a*0+(1-a)*1, (1-a)*0+a*0.25, (1-a)*0+a*1)"` → `0.1875 0.75 0.0625 0.25`; then a second scene, 32 × 1 with
  margin 16, the same colours and depths, mask true where the image column at time 0 is 12 … 19, velocity (8, 0): with
  the arrays of `render(scene, 0)`, `stage(...)['out']` at shutter 0.5, maximum radius 32, 4 samples, `near = 1` and frame 0 gives
  0.4375 or 0.625 at pixel 20, a static far pixel of colour 0.25 — the last row of the gather table: the sample offsets
  are `2 − j`, `1 − j`, `−j`, `−1 − j` for the jitter `j` of the pixel; the last falls on the mover (pixel 19 or 18) for
  every `j`, at distance `1 + j` inside the mover's half-spread 2 and 6 m in front (`near = 1`: depths 0.5 and 0.125 are
  2 and 8 m), weight 1; the third falls on pixel 19 only when `j > 0.5`:
  `python3 -c "print(0.25+(1-0.25)/4, 0.25+2*(1-0.25)/4)"` → `0.4375 0.625`, both exact binary fractions, and the test
  accepts either (a standard-library model of items 2 to 7 gave 0.625 for the jitter 0.5196574 of pixel 20 at frame 0);
  pixel 24, farther than the half-spread, keeps 0.25 exactly).
  Run the red, then implement functions 7 and 9.
- **Red:** two `FAIL` lines, no `BROKEN` line, `FAILED 2` (the stub `accumulate` returns 0 at pixel 6 where 0.3125 is
  expected; the stub `render` returns zero arrays of the right shapes where the colour 1 is expected).
- **Green:** the last line `OK` (10 functions `test_30_*`).
- **Stop if:** the object scene exceeds 2/12 at a pixel (the gather table and the ground truth disagree: report the pixel,
  both values and the weights; do not widen the bound).

### Step 4 — The export
- **Do:** Add `test_30_exported_literals_are_current` (it calls `literals_text()` and first asserts that the text contains
  `kTolerance`; then, from `twin_literals()`, that at least 64 of the 128 entries of `kStable` are 1 and that the eight
  output pixels of the two sky render pixels (x 14 and 15, y 0 to 3) have a non-zero `kVector` pair; then it compares the
  text with the committed file `tests/f17/motion_blur_literals.h` byte for byte, a missing file counting as different).
  Run the red, implement `literals --out FILE`, run `{NPY} tools/f17_reference_motion_blur.py literals --out
  tests/f17/motion_blur_literals.h` and commit the file.
- **Red:** one `FAIL` line, no `BROKEN` line, `FAILED 1` (the stub text is empty).
- **Green:** the last line `OK` (11 functions `test_30_*`); the command exits 0 and prints nothing.
- **Stop if:** fewer than half of the pixels are stable, a sky pixel has a zero vector, or the command exits with
  `ambiguous maximum` (the scene `twin` of Contracts does not exercise the twin: report the counts, do not tune the scene
  silently).

### Step 5 — Rehearse MBL-1
- **Do:** Add `test_30_rehearsal_inputs_come_from_the_shared_mirror` and `test_30_rehearsal_record_has_the_six_fields` (it
  calls the function `rehearse(folder, 128, 64)` with `folder` the path of a new `tempfile.TemporaryDirectory()`, asserts
  first that `folder/MBL-1.json` is a file (`pathlib.Path(...).is_file()`; the stub writes none, so the red fails by this
  assertion and never by `FileNotFoundError`), reads it and checks that the record has exactly the six keys of the table, that `threshold` equals
  `value + math.sqrt(noise * (control_value - value))` computed from the record's numbers within
  `math.isclose(…, rel_tol=1e-12)`, and that `value < threshold < control_value`; it does not require the margin 9 at this size). Run the
  red, implement `rehearsal_inputs` and `rehearse`, then run
  `{NPY} tools/f17_reference_motion_blur.py rehearse --out .scratch/f17/rehearsal`. Commit the record unchanged.
- **Red:** two `FAIL` lines, no `BROKEN` line, `FAILED 2` (the stub inputs hold the vector (0, 0); the stub `rehearse`
  writes no record, which the existence assertion reports).
- **Green:** the command exits 0 and prints `MBL-1 box_error value … noise … control blur-scale … margin … threshold …`
  with a margin of at least 9; the test file prints the last line `OK` (13 functions `test_30_*`: 4 + 4 + 2 + 1 + 2,
  `python3 -c "print(4+4+2+1+2)"` → `13`); after the writer build `tools/f16_build.sh f16-writer` (its configure step globs
  `tests/f17/*.cmake`: without it ctest does not know `f17_30_python`), ctest `f17_30_python` passes.
- **Stop if:** the margin is below 9 at 1280x720 (the command has written the record and printed both lines before it
  exits 1: report them and do not commit that record); the 1280x720 run takes longer than 600 s (a Python loop over the
  pixels: Contracts, "Speed"); `tools/f17_fixtures.py` has no `fixture(name, width, height)` returning
  the keys `color`, `depth`, `motion` (ticket 08d changed), or its `motion-bars` motion is not (24, 8) at every pixel (the
  fixture of ticket 08a changed: report, the rehearsal numbers above no longer describe it); `value < threshold <
  control_value` fails in the 128 × 64 test (report the three numbers of that record; do not change the size).

## Done when
After the writer build `tools/f16_build.sh f16-writer` (which registers `tests/f17/30.cmake`), ctest `f17_30_python`
passes (it runs `{NPY} tools/test_f17_reference_motion_blur.py` → last line `OK`, 13 functions
`test_30_*`; writer, L1).
`{NPY} tools/f17_reference_motion_blur.py rehearse --out .scratch/f17/rehearsal` → exit 0, record `MBL-1.json` with the six
keys and a printed margin ≥ 9 (writer, L1). Nothing in this ticket runs on the device.

## Out of scope
The shared C++/MSL kernel (ticket 32). The fixtures themselves (tickets 08a and 08d). The device metrics, the runner keys
and the rehearsal of MBL-2 to MBL-8 on the layered scenes (ticket 37, run by ticket 38). The three-dimensional scenes and
their accumulation references on the device (tickets 35, 35b and 36). The time offsets as C++ (ticket 31). The weights
and constants follow decision D09 as amended 2026-12-17 ([R122] slides 62–64, [R123], [R124]); a later change of one of
them is a revision of this model, of ticket 32 and of the exported literals together. The mirrored background
reconstruction and the velocity-direction weights of the sources (research MF1, MF3): not part of decision D09.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `test_30_hash_matches_the_integers`; the first red run executes against the stub module and ends with
  `FAILED 4`.
- Command that proves the ticket is written: `{NPY} tools/test_f17_reference_motion_blur.py` printing `OK` (ctest
  `f17_30_python`), then the `rehearse` command exiting 0.
- Where the `motion-bars` arrays come from: `f17_fixtures.fixture("motion-bars", w, h)` of ticket 08d; this module holds no
  fixture.
- Keys of the rehearsal record: `gate`, `command`, `value`, `control_value`, `noise`, `threshold` (rule R4).
- What `max_radius` means: the maximum half-spread `R`; the vector is clamped to `2R`; the tile side is `R`; half-spreads
  below 0.5 px are raised (D09 as amended 2026-12-17).
- Why `near` is a required argument: the depth weights compare view distances `near / d` in metres; the unit tests pass
  `near = 1`, as do the rehearsals of ticket 37; the export and the MBL-1 rehearsal of this ticket 0.05.
- Runner: the stricter runner of the R13 amendment (only `AssertionError` is FAIL, any other exception is `BROKEN` and a
  stop); every red count is a count of FAIL lines with no BROKEN line.
- `{NPY}`: the helper's line `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I`;
  manual runs may drop `--python 3.13 --with mitsuba==3.9.1`.
- Stops: numpy or the helper `f17_add_python` missing; a `BROKEN` line or a traceback in a red run; the yaw case of the sky test with the other sign; an exact gather
  case not exact; the object scene beyond 2/12; an
  unstable or sky-less export scene; a rehearsal margin below 9 (record written and printed, not committed); the
  1280x720 rehearsal slower than 600 s; a `fixture` function of another shape or another `motion-bars` motion.
- How the greens read: the test script prints only the last line `OK`; the counts 4, 8, 10, 11, 13 are the numbers of
  `test_30_*` functions in the file.
