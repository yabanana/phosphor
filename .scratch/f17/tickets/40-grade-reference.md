```json plan-ticket
{
 "id": "40",
 "title": "Grading reference: numpy model of the shaper and the look table, the display model, the gate metrics, and the CPU rehearsal of GRD-1 to GRD-5",
 "epic": "F17.4",
 "kind": "reference",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "08d",
   "why": "it owns tools/f17_fixtures.py; the rehearsal builds the gamut-chart with fixture(name, width, height) and re-implements no fixture (conventions rule R4)"
  },
  {
   "id": "02",
   "why": "tests/f17/40.cmake calls the helper f17_add_python of ticket 02, which registers the ctest f17_40_python with the interpreter {NPY} resolves to"
  }
 ],
 "needs": [],
 "decisions": [
  "D11",
  "D18"
 ],
 "lane": "grading",
 "owns": [
  "tools/f17_reference_grade.py",
  "tools/test_f17_reference_grade.py",
  "tests/f17/40.cmake",
  ".scratch/f17/rehearsal/GRD-1.json",
  ".scratch/f17/rehearsal/GRD-2.json",
  ".scratch/f17/rehearsal/GRD-3.json",
  ".scratch/f17/rehearsal/GRD-4.json",
  ".scratch/f17/rehearsal/GRD-5.json"
 ],
 "anchors": [
  {
   "file": "tools/f12_reference.py",
   "find": "def read_pfm(",
   "why": "the PFM reader the command line of the reference imports (never re-implemented)"
  },
  {
   "file": "tools/f12_reference.py",
   "find": "def write_pfm(",
   "why": "the PFM writer the command line of the reference imports"
  },
  {
   "file": "shaders/post.metal",
   "find": "static float3 acesFit(float3 v) {",
   "why": "the tone curve that the display model of the rehearsal re-implements in Python (read only; ticket 46 does not change this line)"
  }
 ],
 "tests": [
  {
   "id": "test_40_shape_and_unshape_literals",
   "level": "L1",
   "mutant": "use numpy.log10 in shape: the value for 0.36 becomes 0.5125429164859993 instead of 0.5416666666666666"
  },
  {
   "id": "test_40_identity_grade_follows_the_range_policy",
   "level": "L1",
   "mutant": "replace the clamp of the input to [lo, hi] in shape by abs(x) (negative inputs mirrored): the graded value of -1 is 0.9999999999999993 instead of 4.39453125e-05"
  },
  {
   "id": "test_40_exponent_clamp_bounds_the_half_range",
   "level": "L1",
   "mutant": "remove the clamp of the exponent in unshape: unshape(1.5, -12, 12) becomes 3019898.88 instead of 47185.92"
  },
  {
   "id": "test_40_lut_sample_reads_red_fastest_and_blends_tetrahedrally",
   "level": "L1",
   "mutant": "index the table as lut[r, g, b] in place of lut[b, g, r]: the sample at (0.25, 0.5, 0.75) becomes (0.275, 0.5, 0.0) instead of (0.425, 0.25, 0.5); blending the eight corners trilinearly gives (0.425, 0.125, 0.5625)"
  },
  {
   "id": "test_40_lut_shift_mutant_gives_the_stretched_values",
   "level": "L1",
   "mutant": "make mutant='lut-shift' a no-op: the identity sample at 0.25 for size 33 stays 0.25 instead of 0.2421875"
  },
  {
   "id": "test_40_cube_text_round_trip_and_refusals",
   "level": "L1",
   "mutant": "write the blue index fastest in write_cube: the second table line of the 2-per-axis identity is '0 0 1' instead of '1 0 0'"
  },
  {
   "id": "test_40_look_lut_literals",
   "level": "L1",
   "mutant": "omit LOOK_OFFSET: the entry (16, 16, 16) of look_lut(33) becomes (0.5, 0.5, 0.5) instead of (0.53, 0.5, 0.47)"
  },
  {
   "id": "test_40_half_storage_rounds_to_nearest",
   "level": "L1",
   "mutant": "truncate toward zero in half(): half(0.7) becomes 0.69970703125 instead of 0.7001953125"
  },
  {
   "id": "test_40_display_model_literals",
   "level": "L1",
   "mutant": "encode with a pure 1/2.2 power in srgb8: the code of 0.18 becomes 117 instead of 118"
  },
  {
   "id": "test_40_metrics_on_typed_arrays",
   "level": "L1",
   "mutant": "divide by max(|a|, E0) in place of max(|b|, E0) in rel: rel([1, 2, 0], [1, 4, 0]) becomes 1.0 instead of 0.5"
  },
  {
   "id": "test_40_record_fields_and_threshold_rule",
   "level": "L1",
   "mutant": "store noise * control_value without the square root: the threshold of record('X', 'cmd', 0.0, 0.09, 2**-10) is 8.7890625e-05 instead of 0.009375"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
One numpy model computes the look table exactly as decisions D11 and D18 define it (log2 shaper with its positive floor, 3D
table with tetrahedral interpolation between texel centres, inverse shaper, half-float storage), and the same script rehearses on the CPU the five grading gates whose
threshold comes from the model, writing one record per gate in `.scratch/f17/rehearsal/` in the format of conventions rule R4.

## Contracts
The model is independent of the engine code: it includes no file under `src/` or `shaders/`. It needs numpy, so every command
of this ticket starts with `{NPY}`, never `{PY}`. Reference arithmetic is float64. An image is a numpy array of shape
(height, width, 3); `image[y, x]` is the pixel whose centre is at (x + 0.5, y + 0.5), origin top-left, +Y down. Values are
pre-exposed radiance (D18, no unit, 0.18 = middle grey) unless a function says "display". The lens operators (chromatic
aberration, vignette, grain) and the rehearsal of the lens gates are ticket 40b (`tools/f17_reference_lens.py`), which imports
this module.

**Shaper (D11 as amended 2026-12-17).** `GREY = 0.18`, `EXP_MIN = -21.0`, `EXP_MAX = 18.0` (stops; the constants
`POST_GRADE_EXP_MIN`, `POST_GRADE_EXP_MAX` of ticket 42, which states why). `floor_of(ev_min) = GREY · 2^max(ev_min,
EXP_MIN)`, `ceil_of(ev_max) = GREY · 2^min(ev_max, EXP_MAX)` (radiance; `ev_min`, `ev_max` in stops about `GREY`).
`shape(x, ev_min=-12.0, ev_max=12.0, mutant=None)`: `xc = clip(x, floor_of(ev_min), ceil_of(ev_max))` — each component is
clamped to the positive floor before the logarithm, amendment (2), so `u = 0` exactly at the floor and below it when
`ev_min ≥ EXP_MIN` (for `ev_min < EXP_MIN` the floor shapes to `(EXP_MIN − ev_min)/(ev_max − ev_min) > 0`, e.g.
`shape(1e-12, -30, 12) = 0.21428571428571427`);
`u = clip((log2(xc / GREY) − ev_min) / (ev_max − ev_min), 0, 1)`. With `mutant='grade-abs'` a negative `x` is replaced by
`−x` first. `unshape(v, ev_min, ev_max) = GREY · 2^clip(ev_min + v · (ev_max − ev_min), EXP_MIN, EXP_MAX)`: `v` may lie
outside [0, 1] when a table holds values outside it (amendment (3)); the clamp keeps the result inside the half-float
range. `ev_min < ev_max`, both finite, is a precondition of `shape`, `unshape` and `grade`: they raise `ValueError`
otherwise (the stubs of step 1 do not check), as `post_settings.h` refuses the same settings.

**Imports.** `tools/f17_reference_grade.py` runs `sys.path.insert(0, str(Path(__file__).resolve().parent))` at module
level, before `import f12_reference` and `import f17_fixtures`: every command runs it under `python -I`, which does not put
the script's folder on the path (conventions R13). The two consumers need no change for it: ticket 40b inserts its own
folder before `import f17_reference_grade` (its step 1), and the evaluators of ticket 48 run under the runner of ticket 09a,
which puts `tools/` on the path.

**Look table (D11).** A table is an array of shape (N, N, N, 3) indexed `lut[b, g, r]`, so that `lut.reshape(-1, 3)` is in file
order (red index fastest). It stores shaped output values: the two tables of this module lie in [0, 1]; a file read by
`load_cube` may hold any finite value (D11 as amended 2026-12-17 (3)). `identity_lut(n)`: entry (r, g, b) = (r, g, b) / (n − 1).
`look_lut(n)`: for `u` = (r, g, b) / (n − 1): `y = 0.2126 u_r + 0.7152 u_g + 0.0722 u_b`; `t_c = clip(y + LOOK_SATURATION ·
(u_c − y), 0, 1)`; `c_c = t_c² · (3 − 2 t_c)`; entry = `clip(c + LOOK_OFFSET, 0, 1)`, with `LOOK_SATURATION = 0.8` and
`LOOK_OFFSET = (0.03, 0.0, −0.03)`. It is not separable and not affine, so a transposed table and a wrong interpolation both
change the result. These two constants define a test look; nothing in the engine reads them (decision D12 as amended leaves
the test look to this ticket; `open:P04 confirms the test look`).

**Table sampling.** `lut_position(u, n, mutant=None) = u · (n − 1)`; with `mutant='lut-shift'` `clip(u · n − 0.5, 0, n − 1)`.
`lut_coord(position, n) = (position + 0.5) / n` (the normalised coordinate of a texel centre). `lut_cell(position, n)`:
`i0 = min(floor(position), n − 2)`, `f = position − i0`; it returns the pair `(i0, f)` (`i0` an int64 array, `f` float64,
both of the shape of `position`). `tetra_weights(f)` for one fraction triple `f = (f_r, f_g, f_b)`
is function 8 of ticket 42: the comparisons `a = f_r ≥ f_g`, `b = f_g ≥ f_b`, `c = f_r ≥ f_b`, taken in the order
T1 `a and b` → offsets (1, 0, 0), (1, 1, 0), sorted fractions (f_r, f_g, f_b); T2 `a and c` → (1, 0, 0), (1, 0, 1),
(f_r, f_b, f_g); T3 `a` → (0, 0, 1), (1, 0, 1), (f_b, f_r, f_g); T4 `b and c` → (0, 1, 0), (1, 1, 0), (f_g, f_r, f_b);
T5 `b` → (0, 1, 0), (0, 1, 1), (f_g, f_b, f_r); T6 otherwise → (0, 0, 1), (0, 1, 1), (f_b, f_g, f_r) (offsets are
(red, green, blue)); it returns `(offset1, offset2, (1 − s0, s0 − s1, s1 − s2, s2))`. `lut_sample(lut, u, mutant=None)`
for `u` of shape (…, 3): per axis position and cell; `tetra_weights` of the fractions (vectorised: the six cases as boolean
masks in the same order, the first true case wins); the four corners `c0 = lut[bz, gy, rx]`, `c1` at the cell corner plus
`offset1`, `c2` plus `offset2`, `c3 = lut[bz + 1, gy + 1, rx + 1]`; result `c0 · w0 + c1 · w1 + c2 · w2 + c3 · w3`, summed
left to right. This is the tetrahedral interpolation of D11 as amended 2026-12-17 (1), [R126] §7.1 and §8 (research
`colour-pipeline.md` C9, C11, C17). With `mutant='axis-swap'` the table is read as `lut[r, g, b]`. With
`mutant='trilinear'` the eight corners `lut[bz + B, gy + G, rx + R]` are blended linearly along red with `f_r`, then green
with `f_g`, then blue with `f_b` (`a + (b − a) · f`): the hardware candidate of spike S1 with exact weights, kept only as a
mutant and for the informative line of the GRD-2 rehearsal below.
`grade(image, lut, ev_min=-12.0, ev_max=12.0, storage='half', mutant=None, precision='double')` =
`unshape(lut_sample(T, shape(image, …)), …)`. `storage` is `'half'` or `'exact'` (any other value raises `ValueError`):
with `'half'`, `T = half(clip(lut, −65504, 65504))` (the RGBA16Float texture; the clip is the saturation of `cubeLutHalf` of
ticket 41, which stores a value of magnitude 65520 or more as ±65504, never as inf) and the result is passed through
`half`; with `'exact'`, `T = lut` unchanged and the result is returned without `half`. This is the **computed tetrahedral** lookup, the form the engine uses
(D11 as amended 2026-12-17); the hardware filter has no exact model here (`open:spike S1 of ticket P09 measures its weight
precision if the switch of ticket 42 is ever set to 1`).

**Cube files.** `write_cube(path, lut, title)` writes the grammar of ticket 41: the lines `TITLE "<title>"`,
`LUT_3D_SIZE <N>`, `DOMAIN_MIN 0 0 0`, `DOMAIN_MAX 1 1 1`, then N³ lines of three numbers in file order, each number the
half-rounded value printed with `'%.9g'` (a half value printed with nine significant digits is read back exactly by a
single-precision parser), the three numbers separated by one space, every line (the last one too) ended by `\n` (LF); a
negative zero prints `-0`, which ticket 41 reads as a number. Before it opens the file `write_cube` raises `ValueError`
(and writes nothing) for a table that is not of shape (N, N, N, 3) with 2 ≤ N ≤ 65 and for a table holding a value whose
half rounding is not finite, with these two messages (one line each, copied as they are):

```text
cube: table shape must be (N, N, N, 3) with N in [2, 65]
cube: value not finite as a half float
```

The second covers a magnitude of 65520 or more, or nan, which `half` turns into ±inf or nan, tokens that ticket 41 refuses as not a
number (`uv run --offline --no-project --with numpy python -I -c "import numpy as np; print('%.9g %.9g %.9g' % (np.float16(65504.0), np.float16(65519.0), np.float16(65520.0)), bool(np.isfinite(np.float32(float('3.4e38')))), bool(np.isfinite(np.float32(float('1e39')))), '%.9g' % np.float16(-0.0))"`
→ `65504 65504 inf True False -0`, the overflow warning on stderr).
`load_cube(path)` is an independent Python transcription of the grammar of ticket 41 (`parseCubeLut`, its rules 0–6 in
their order of checks) and refuses exactly what ticket 41 refuses. It reads the file as bytes, removes a leading UTF-8
byte-order mark, decodes the rest as `latin-1` (one character per byte), splits at every `\n`, removes one trailing `\r`,
strips only spaces and tabs (`line.strip(' \t')`), skips empty lines and lines starting with `#`, and splits a line into
tokens at runs of spaces and tabs only (`re.split('[ \t]+', line)`, never `str.split()`). A number is a token made only of
the characters `0123456789+-.eE` for which `float(token)` does not raise and `numpy.float32(float(token))` is finite (the
"finite as a 32-bit float" rule of 41: `3.4e38` is a number, `1e39` is not); the stored value is that float32 as float64
(for the tokens `write_cube` prints, half values with nine significant digits, both roundings are exact). The size token is
one to three ASCII digits (`re.fullmatch('[0-9]{1,3}', token)`) with a value in 2…65; `cube: missing LUT_3D_SIZE` and the
inverted-domain check are made before the first table line, or at the end when there is none.
Line classes and keyword rules (the merged `parseCubeLut` of `src/renderer/post/cube_lut.h`, its `numeric` flag; never
`float()` of the token): a kept line is a **table line** when the first character of its first token is a digit `0`–`9`,
`+`, `-` or `.`, and a **keyword line** otherwise (so, in the header, `e5 1 2` is the unknown keyword `e5`, not a table
line). A keyword line is checked in this order: a table line was already met → keyword after
the table data; first token `LUT_1D_SIZE` → not supported; first token none of `TITLE`, `LUT_3D_SIZE`, `DOMAIN_MIN`,
`DOMAIN_MAX` (byte for byte, case-sensitive) → unknown keyword; the keyword seen before → duplicate; then its arguments.
`TITLE`: the rest of the line is not validated (any tokens, none included, are accepted and ignored). `LUT_3D_SIZE`: the
line has exactly two tokens, the second being the size token above; extra tokens, a missing token or a bad token all give
the `LUT_3D_SIZE` message. `DOMAIN_MIN`, `DOMAIN_MAX`: exactly three more tokens, each a number. A table line: exactly three
tokens, each a number. Table lines beyond N³ are counted, not stored, and make the final count message.
It raises `ValueError` with the message of ticket 41's table, same text, for each of its ten conditions; the messages, one
per line as `cube_lut.h` builds them (`<n>` is the 1-based physical line, `<token>` the first token, `<KEYWORD>` the
keyword, `<K>` N³, `<M>` the table lines found):

```text
cube: line <n>: unknown keyword <token>
cube: line <n>: LUT_1D_SIZE is not supported (3D tables only)
cube: line <n>: LUT_3D_SIZE expects one integer in [2, 65]
cube: line <n>: duplicate <KEYWORD>
cube: line <n>: <KEYWORD> expects three finite numbers
cube: DOMAIN_MIN must be below DOMAIN_MAX in every component
cube: missing LUT_3D_SIZE
cube: line <n>: a table line expects three finite numbers
cube: line <n>: keyword after the table data
cube: expected <K> table lines, found <M>
```

Table values are not bounded by the domain (D11 as amended 2026-12-17 (3)). After a successful
parse it also refuses a domain other than `0 0 0` … `1 1 1` with `cube: domain must be 0..1` (the policy of ticket 45; the
model has no domain mapping); it does not apply the engine-size check `cubeLutEngineSize` (sizes 2…65 load, so the
2-per-axis round trip works). It returns the float64 array of shape (N, N, N, 3) indexed `lut[b, g, r]`.

**Storage and device model.** `half(a) = a.astype(numpy.float16).astype(numpy.float64)`. `precision='single'` evaluates the
same formulas with `numpy.float32` arrays. The **device model** of the rehearsal ("dev") is `precision='single'` with
`storage='half'`; "ref" is `precision='double'` with `storage='half'`.

**Display model (rehearsal of GRD-5 and of the grain gates of ticket 40b only).** `aces(x) = clip(x (2.51 x + 0.03) / (x (2.43 x
+ 0.59) + 0.14), 0, 1)` on `max(x, 0)` (the formula of the last anchor). `tone_map(x, headroom)`: `m = aces(x)`; when
`headroom > 1`: `m += (headroom − 1) · h / (h + headroom)` with `h = max(x − 1, 0)`; `clip(m, 0, headroom)`. `srgb8(d)`:
`e = 12.92 d` when `d ≤ 0.0031308`, else `1.055 d^(1/2.4) − 0.055`, on `clip(d, 0, 1)`; code `floor(255 e + 0.5)` (an int64
array). `srgb_decode(code)`: `c = code / 255`; `c / 12.92` when `c ≤ 0.04045`, else `((c + 0.055) / 1.055)^2.4`.

**Metrics** (module-level functions; the evaluators of ticket 48 import them, so the device metric and the rehearsed metric are
one code). `E0 = 2^-14` (the smallest normal half-float) and `Q = 2^-10` (the largest relative step between adjacent
half-floats) (`python3 -c "print(2.0**-14, 2.0**-10)"` → `6.103515625e-05 0.0009765625`).
- `rel(a, b, mask=None)` = `max over the mask of |a − b| / max(|b|, E0)` (dimensionless);
- `amp(a, b)` = `max |a − b| / (max(b) − min(b))` (dimensionless; `ValueError` when `b` is constant);
- `codes(a, b, mask=None)` = `max over the mask of |a − b|` on integer arrays (8-bit codes);
- `count(a, b)` = the number of pixels in which any channel differs (pixels).
A mask is a boolean array over components (shape (H, W, 3)) or over pixels (shape (H, W)); an empty mask raises `ValueError`
(a metric over nothing must never read as 0); arrays of different shapes raise `ValueError`.

**Records (conventions rule R4).** `record(gate, command, value, control_value, floor, integer=False)` returns the dict
`{"gate", "command", "value", "control_value", "noise", "threshold"}` with `noise = max(value, floor)` and
`threshold = sqrt(noise · control_value)`, rounded down to an integer when `integer` is true. `value` is the metric a correct
implementation is expected to measure (the device model against the reference), `control_value` the metric of the gate's named
corruption, `floor` the resolution of the metric (`Q` for `rel`, 1 for `codes`). `count_record(gate, command, value,
control_value)` returns the same six fields with `noise` 0 and `threshold` 0 (a count gate is exact: its threshold is 0 pixels
by definition, not by rehearsal). `margin_ok(rec)` is true when `control_value ≥ 9 · noise` for a `record` (the noise is at
most one third of the threshold and the corruption at least three times the threshold) and when `value == 0 and control_value
> 0` for a `count_record`.

**Literals the tests compare with** (each computed by the command quoted; tolerance 1e-12 unless "exactly"). Which test
holds which bullet, in the order of the JSON block: `test_40_shape_and_unshape_literals` the shape, unshape, floor and ceil
values of the first bullet; `test_40_identity_grade_follows_the_range_policy` the identity grade;
`test_40_exponent_clamp_bounds_the_half_range` the exponent clamp; `test_40_lut_sample_reads_red_fastest_and_blends_tetrahedrally`
the 2-per-axis table (tetra, blend, table lookup, trilinear); `test_40_lut_shift_mutant_gives_the_stretched_values` the
positions, coordinates, shifted positions and the identity table of size 33; `test_40_cube_text_round_trip_and_refusals` the
cube file and its refusals; then the look table, `half`, the display model, the metrics and the records, one test each.
- shape of 0.18, 0.36, 0.045, 1, 4, 100, 0, −1, 1000 at (−12, 12) = `0.5, 0.5416666666666666, 0.4166666666666667,
  0.6030804661805171, 0.6864137995138505, 0.8799078074211307, 0.0, 0.0, 1.0`; unshape of 0, 0.25, 0.5, 0.75, 1 =
  `4.39453125e-05, 0.0028125, 0.18, 11.52, 737.28`; shape(0.36, −4, 4) = `0.625`, floor(−4) = `0.01125`, ceil(4) = `2.88`
  (`python3 -c "import math; G=0.18; s=lambda x,a=-12.0,b=12.0:(math.log2(min(max(x,G*2**a),G*2**b)/G)-a)/(b-a); print([s(x) for x in (0.18,0.36,0.045,1.0,4.0,100.0,0.0,-1.0,1000.0)]); print([G*2**(-12+v*24) for v in (0.0,0.25,0.5,0.75,1.0)]); print(s(0.36,-4.0,4.0), G*2**-4, G*2**4)"`);
  log10 mutant `0.5125429164859993` (`python3 -c "import math; print((math.log10(0.36/0.18)+12)/24)"`).
- exponent clamp: `floor_of(-30)` = `unshape(-0.5, -12, 12)` = `8.58306884765625e-08`; `ceil_of(30)` = `unshape(1.5, -12, 12)`
  = `47185.92`; `shape(1e-12, -30, 12)` = `0.21428571428571427`; without the clamp `1.6763806343078613e-10`, `3019898.88`
  and `0.0` (`python3 -c "print(0.18*2**-21, 0.18*2**18, (-21+30)/42, 0.18*2**-30, 0.18*2**24)"` →
  `8.58306884765625e-08 47185.92 0.21428571428571427 1.6763806343078613e-10 3019898.88`).
- identity grade, `grade(Y, identity_lut(33), ev_min, ev_max, storage='exact')` with `precision='double'`, where `Y` holds
  each input x as the grey pixel (x, x, x) in an array of shape (1, k, 3) (for a grey pixel the three fractions are equal,
  case T1 is taken and the sample is `(1 − f) · i0 / 32 + f · (i0 + 1) / 32`, the shaped input itself), of −1, 0, 0.18, 1000 at (−12, 12) = `4.39453125e-05, 4.39453125e-05, 0.18, 737.28` and of
  0.005, 0.18, 4 at (−4, 4) = `0.01125, 0.18, 2.88`
  (`python3 -c "import math; G=0.18; g=lambda x,a,b:G*2**(a+((math.log2(min(max(x,G*2**a),G*2**b)/G)-a)/(b-a))*(b-a)); print([g(x,-12.0,12.0) for x in (-1.0,0.0,0.18,1000.0)], [g(x,-4.0,4.0) for x in (0.005,0.18,4.0)])"`
  prints these values with float64 tails below 1e-12 relative). The mutant mirrors negatives instead of clamping them
  (`abs(x)` in place of the clamp, a deterministic value, never nan): the graded value of −1 becomes that of +1, and an
  implementation that ignores `ev_min`, `ev_max` and shapes at (−12, 12) gives 0.005 and 4 at (−4, 4) instead of 0.01125
  and 2.88 (`python3 -I -c "import math; G=0.18; g=lambda x,a,b:G*2**(a+((math.log2(min(max(x,G*2**a),G*2**b)/G)-a)/(b-a))*(b-a)); print(g(abs(-1.0),-12.0,12.0), g(0.005,-12.0,12.0), g(4.0,-12.0,12.0))"`
  → `0.9999999999999993 0.005000000000000001 3.9999999999999973`).
- positions for size 33 and u = 0, 0.25, 0.5, 1: `0.0, 8.0, 16.0, 32.0`; coordinates `0.015151515151515152,
  0.25757575757575757, 0.5, 0.9848484848484849`; with `lut-shift` `0.0, 7.75, 16.0, 32.0`
  (`python3 -c "print([(u*32, (u*32+0.5)/33, min(max(u*33-0.5,0.0),32.0)) for u in (0.0,0.25,0.5,1.0)])"`).
- a 2-per-axis table with entry (r, g, b) = `(0.1 r + 0.2 g + 0.4 b, r · g, b · (1 − r))` (position = u, cell 0,
  fraction = u): `tetra_weights` of the six orders (0.2, 0.5, 0.9), (0.2, 0.9, 0.5), (0.5, 0.2, 0.9), (0.5, 0.9, 0.2),
  (0.9, 0.2, 0.5), (0.9, 0.5, 0.2) gives the offsets `((0,0,1),(0,1,1))`, `((0,1,0),(0,1,1))`, `((0,0,1),(1,0,1))`,
  `((0,1,0),(1,1,0))`, `((1,0,0),(1,0,1))`, `((1,0,0),(1,1,0))` and for all six the weights
  `(0.09999999999999998, 0.4, 0.3, 0.2)`; `lut_sample` at the same six points (key `blend`) gives
  `(0.4800000000000001, 0.2, 0.7)`, `(0.4, 0.2, 0.3)`, `(0.45000000000000007, 0.2, 0.4)`, `(0.31000000000000005, 0.5, 0.0)`,
  `(0.33, 0.2, 0.0)`, `(0.27, 0.5, 0.0)`; at u = (0.25, 0.5, 0.75) (key `table_lookup`) `(0.42500000000000004, 0.25, 0.5)`,
  read as `lut[r, g, b]` `(0.275, 0.5, 0.0)`
  (`python3 -I -c "import itertools; c=lambda r,g,b:(0.1*r+0.2*g+0.4*b,float(r*g),b*(1.0-r)); W=lambda f:(lambda a,b,d:((1,0,0),(1,1,0),(f[0],f[1],f[2])) if a and b else ((1,0,0),(1,0,1),(f[0],f[2],f[1])) if a and d else ((0,0,1),(1,0,1),(f[2],f[0],f[1])) if a else ((0,1,0),(1,1,0),(f[1],f[0],f[2])) if b and d else ((0,1,0),(0,1,1),(f[1],f[2],f[0])) if b else ((0,0,1),(0,1,1),(f[2],f[1],f[0])))(f[0]>=f[1],f[1]>=f[2],f[0]>=f[2]); X=lambda f:(lambda o1,o2,s:(o1,o2,(1-s[0],s[0]-s[1],s[1]-s[2],s[2])))(*W(f)); B=lambda k,f:(lambda o1,o2,w:tuple(k(0,0,0)[i]*w[0]+k(*o1)[i]*w[1]+k(*o2)[i]*w[2]+k(1,1,1)[i]*w[3] for i in range(3)))(*X(f)); P=list(itertools.permutations((0.2,0.5,0.9))); print(P); print([X(p) for p in P]); print([B(c,p) for p in P]); print(B(c,(0.25,0.5,0.75)), B(lambda r,g,b:c(b,g,r),(0.25,0.5,0.75)))"`);
  with `mutant='trilinear'` at u = (0.25, 0.5, 0.75) `(0.42500000000000016, 0.125, 0.5625)`
  (`python3 -c "c=lambda r,g,b:(0.1*r+0.2*g+0.4*b,float(r*g),b*(1.0-r)); L=lambda a,b,t:tuple(a[i]+(b[i]-a[i])*t for i in range(3)); B=lambda f,k:L(L(L(k(0,0,0),k(1,0,0),f[0]),L(k(0,1,0),k(1,1,0),f[0]),f[1]),L(L(k(0,0,1),k(1,0,1),f[0]),L(k(0,1,1),k(1,1,1),f[0]),f[1]),f[2]); print(B((0.25,0.5,0.75),c))"`):
  only the first channel, affine in (r, g, b), agrees with the tetrahedral value.
- identity table of size 33 sampled at (0.6030804661805171, 0.25, 0.9), that is `lut_sample(identity_lut(33), u)` and
  `lut_sample(identity_lut(33), u, mutant='lut-shift')` in float64 without `half`: the same three values (the table is affine, so
  tetrahedral and trilinear interpolation both reproduce it); with `lut-shift`
  `(0.6063017307486583, 0.2421875, 0.9125)`
  (`python3 -c "import math; N=33; P=lambda u,s:min(max(u*N-0.5,0.0),N-1.0) if s else u*(N-1); V=lambda u,s:(lambda p:(lambda i:i/(N-1)+(p-i)/(N-1))(min(math.floor(p),N-2)))(P(u,s)); print([V(u,False) for u in (0.6030804661805171,0.25,0.9)], [V(u,True) for u in (0.6030804661805171,0.25,0.9)])"`).
- `look_lut(33)` at entries (32, 0, 0), (16, 16, 16), (0, 32, 16), (0, 0, 0), (32, 32, 32) =
  `(0.963411141177984, 0.005270103097984, 0.0)`, `(0.53, 0.5, 0.47)`,
  `(0.09094904192484796, 0.992823917444848, 0.545136079684848)`, `(0.03, 0.0, 0.0)`, `(1.0, 1.0, 0.97)`; without the offset
  the second is `(0.5, 0.5, 0.5)`
  (`python3 -c "look=lambda u,off:(lambda y:[min(max((lambda t:t*t*(3.0-2.0*t))(min(max(y+0.8*(x-y),0.0),1.0))+o,0.0),1.0) for x,o in zip(u,off)])(0.2126*u[0]+0.7152*u[1]+0.0722*u[2]); E=((32,0,0),(16,16,16),(0,32,16),(0,0,0),(32,32,32)); print([look([x/32 for x in e],(0.03,0.0,-0.03)) for e in E]); print(look([0.5,0.5,0.5],(0.0,0.0,0.0)))"`).
- the 2-per-axis identity written by `write_cube(path, identity_lut(2), 'identity 2')` is exactly the twelve lines (four
  header lines and `python3 -c "print(2**3)"` → `8` table lines), each ended by `\n`:
  `TITLE "identity 2"`, `LUT_3D_SIZE 2`, `DOMAIN_MIN 0 0 0`, `DOMAIN_MAX 1 1 1`, `0 0 0`, `1 0 0`, `0 1 0`, `1 1 0`, `0 0 1`,
  `1 0 1`, `0 1 1`, `1 1 1`; `load_cube` of that file equals `identity_lut(2)` exactly (shape (2, 2, 2, 3)), and so does
  `load_cube` of the same text with every space of the table lines replaced by a tab. Refusals, each a `ValueError` whose
  message contains the quoted text: that text without its last line → `cube: expected 8 table lines, found 7`; without its
  `LUT_3D_SIZE` line → `cube: missing LUT_3D_SIZE`; with line 6 `1 0 0` replaced by `1e39 0 0` → the message on the
  first line of the block below (a parser that checks finiteness in float64 accepts it); `write_cube` of `identity_lut(2)`
  with the red component of entry (1, 1, 1) set to 70000.0 → the message on its second line, and no file is written.

  ```text
  cube: line 6: a table line expects three finite numbers
  cube: value not finite as a half float
  ```
- `half` of 0.1, 0.7, 0.01125, 2.88, 737.28 = `0.0999755859375, 0.7001953125, 0.01125335693359375, 2.880859375, 737.5`;
  truncation mutant of 0.7 `0.69970703125`
  (`python3 -c "import struct; h=lambda v:struct.unpack('<e',struct.pack('<e',v))[0]; print(repr(h(0.1)), repr(h(0.7)), repr(h(0.01125)), repr(h(2.88)), repr(h(737.28)), struct.unpack('<e',struct.pack('<H',0x3999))[0])"`).
- display model: `aces` of 0, 0.18, 1, 4 = `0.0, 0.2668989203894968, 0.8037974683544302, 0.9734171097148379`;
  `tone_map(4, 2)` = `1.5734171097148377`, `tone_map(4, 8)` = `2.882508018805747`; `srgb8` of 0, 0.18, 0.5, 1 =
  `0, 118, 188, 255`; `srgb_decode` of 0, 128, 255 = `0.0, 0.21586050011389926, 1.0`; the pure-power mutant gives 117 for
  0.18
  (`python3 -c "import math; aces=lambda x:min(max((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0),1.0); tm=lambda x,H:min(max(aces(max(x,0.0))+((H-1.0)*max(x-1.0,0.0)/(max(x-1.0,0.0)+H) if H>1.0 else 0.0),0.0),H); s8=lambda d:int(math.floor(255.0*((lambda d:12.92*d if d<=0.0031308 else 1.055*d**(1/2.4)-0.055)(min(max(d,0.0),1.0)))+0.5)); dec=lambda c:(c/255/12.92) if c/255<=0.04045 else ((c/255+0.055)/1.055)**2.4; print([aces(x) for x in (0.0,0.18,1.0,4.0)], tm(4.0,2.0), tm(4.0,8.0), tm(0.18,2.0)); print([s8(x) for x in (0.0,0.18,0.5,1.0)], [dec(c) for c in (0,128,255)], int(255.0*(0.18**(1/2.2))+0.5))"`).
- metrics: `rel([1, 2, 0], [1, 4, 0])` = `0.5`; `rel([0], [0])` = `0.0`; `rel([2^-14], [0])` = `1.0`; `amp([1, 2], [1, 4])` =
  `0.6666666666666666`; the mutant of `rel` gives `1.0` for the first
  (`python3 -c "E0=2.0**-14; rel=lambda A,B:max(abs(a-b)/max(abs(b),E0) for a,b in zip(A,B)); print(rel([1.0,2.0,0.0],[1.0,4.0,0.0]), rel([0.0],[0.0]), rel([E0],[0.0]), max(abs(a-b) for a,b in zip([1.0,2.0],[1.0,4.0]))/(4.0-1.0), abs(1.0-0.5)/0.5)"`
  → `0.5 0.0 1.0 0.6666666666666666 1.0`); `codes([[[10, 20, 30]]], [[[10, 23, 29]]])` = 3 and `count` of the same pair = 1
  (one pixel, read off the arrays).
- records: `record('X', 'cmd', 0.0, 0.09, 2**-10)` has noise `0.0009765625` and threshold `0.009375`, and `margin_ok` is true
  (0.09 ≥ 9 · 2^-10 = 0.0087890625); with control value `8 * 2**-10` = `0.0078125` `margin_ok` is false;
  `record('Y', 'cmd', 1, 12, 1, integer=True)` has noise 1 and threshold 3; the mutant without the square root gives
  `8.7890625e-05` for the first
  (`python3 -c "import math; print(math.sqrt(2.0**-10*0.09), 2.0**-10*0.09, 9*2.0**-10, 8*2.0**-10, math.floor(math.sqrt(12)))"`
  → `0.009375 8.7890625e-05 0.0087890625 0.0078125 3`).

**Rehearsal (method rule M2).** `rehearse --out DIR` imports `fixture` from `tools/f17_fixtures.py` (ticket 08d) and builds
`X = half(fixture('gamut-chart', 1280, 720)["color"])` converted to float64: it stands for the capture `post-input` of the
device (an RGBA16Float image). This module defines no fixture. Tables: `I(N) = identity_lut(N)`; `L33` and `L17` =
`load_cube` of the files `write_cube` writes for `look_lut(33)` and `look_lut(17)` into a temporary folder (so the text
round trip is part of the rehearsal). Validity of the fixture, checked before any gate and always reported by name, one
line `CLASS <name> <count>` per class in this order (exit 1 after the four lines, with no gate line, when a class has fewer
than 64 members): `negative`, the components below −0.0225 (twice the floor of the −4 … 4 range); `below-floor`, the
components in [0, 0.01125); `above-ceiling`, the components above 2.88; `inside`, the pixels with three components inside
[0.01125, 2.88]
(`python3 -c "print(0.18*2**-4, 2*0.18*2**-4, 0.18*2**4, 8*8)"` → `0.01125 0.0225 2.88 64`); the four counts of the chart at
1280×720 are `136800 1245600 482400 100800` (the command is in ticket 47b, which pins them in a test).

| Gate | `value` (a correct device) | `control_value` | record |
|---|---|---|---|
| GRD-1 | the largest, over N = 17, 33, 65, of `rel(dev grade(X, I(N)), X, inside)`; `inside` = the pixels whose three components of X lie in [`floor_of(-12)`, `ceil_of(12)`] | the smallest, over the same N, of the same metric with `mutant='lut-shift'` | `record(…, Q)` |
| GRD-2 | `rel(dev grade(X, L33), ref grade(X, L33))`, every component | the smaller of the same metric with `mutant='lut-shift'` (the device control) and with `mutant='axis-swap'` | `record(…, Q)`; also the informative line below |
| GRD-3 | `rel(dev grade(X, I(33), −4, 4), clip(X, 0.01125, 2.88), outside)`; `outside` = the components of X below 0.01125 (negative ones included) or above 2.88 | the same metric with `mutant='grade-abs'` | `record(…, Q)` |
| GRD-4 | `count(S_a, S_b)` with `S = dev grade(X, L17)` computed twice (the SDR leg and the EDR leg: the grade runs before the tone curve, so the two are the same computation) | `count(S_a, dev grade(X, L17, mutant='lut-shift'))` | `count_record` |
| GRD-5 | with `S = dev grade(X, L17)`, `P_sdr = srgb8(tone_map(S, 1))`, `P_edr(H) = srgb8(clip(half(tone_map(S, H)), 0, 1))`: the largest over H = 2, 8 of `max(c2, c3)`, `c2 = codes(P_edr(H), P_sdr, S ≤ 1)`, `c3 = max over every component of (P_sdr − P_edr(H))`, signed, on the int64 codes of `srgb8` (positive only where EDR is darker than SDR; see the sign note below the table) | the smallest over H = 2, 8 of the same `max(c2, c3)` when the EDR leg is `dev grade(X, L17, mutant='lut-shift')` (the masks still come from the SDR leg) | `record(…, 1, integer=True)` |

The sign of `c3` (GRD-5, the C3 of ticket 47b: "EDR is never darker than SDR"). Above the knee the EDR curve lifts the
highlights, so `P_sdr − P_edr(H)` is very negative there for a correct device; the absolute value would read that lift as an
error. On 200001 half-rounded radiances in [0, 46.08] without a table,
`uv run --offline --no-project --with numpy python -I -c "import numpy as np; F=np.float32; S=np.linspace(0.0,46.08,200001).astype(np.float16).astype(F); A=lambda x:np.clip(x*(F(2.51)*x+F(0.03))/(x*(F(2.43)*x+F(0.59))+F(0.14)),0,1); h=np.maximum(S-1,0); T=lambda H:np.clip(A(S)+(F(H-1)*h/(h+F(H)) if H>1 else 0),0,H); C=lambda d:(lambda d:np.floor(255*np.where(d<=0.0031308,12.92*d,1.055*d**(1/2.4)-0.055)+0.5).astype(np.int64))(np.clip(d.astype(np.float64),0,1)); P=C(T(1)); D=[P-C(T(H).astype(np.float16)) for H in (2,8)]; print([(int(d.max()),int(d.min()),int(abs(d).max()),int(abs(d[S<=1]).max())) for d in D])"`
→ `[(1, -17, 17, 1), (1, -19, 19, 1)]` (for H = 2 and 8: the signed maximum, the signed minimum, the absolute maximum, the
absolute maximum where S ≤ 1): the signed `c3` of a correct device is at most the one-code half rounding, the absolute form
would be the whole highlight lift. `srgb8` returns int64 so that the difference never wraps.

Why the two SDR/EDR gates use the 17-per-axis look: `lut-shift` moves a table position by at most half a texel, that is
`0.5 / (N − 1)` of the 24-stop range, `python3 -c "print([0.5/(n-1)*24 for n in (17,33,65)])"` → `[0.75, 0.375, 0.1875]`
stops: the control is twice as far from a correct image at 17 as at 33, which an 8-bit metric needs. Whether it clears the
margin rule is decided by the command, not by this sentence.

GRD-2 and a trilinear device. `rehearse` also prints the line `GRD-2 trilinear <t> threshold <T> separated <yes|no>` with
`t = rel(dev grade(X, L33, mutant='trilinear'), ref grade(X, L33))`, the distance a device would show if it interpolated
trilinearly, and `separated yes` when `t > T`. It is not a control (no corruption name selects a trilinear device) and it
is not part of the record. Trilinear and tetrahedral reads of a smooth look differ by a second-order amount inside a cell,
and `lut-shift`, which sets the threshold, is a first-order error, so `separated no` is expected: GRD-2 then does not detect
a trilinear device, and what detects one is the site test of ticket 45 (four `lut.read(`, `postLutTetra(` once, switch 0)
and the literal tests of ticket 42. Ticket 49 step 1 copies the line into its handoff.

`rehearse` prints one line per gate, `<gate> value <value> control <control_value> noise <noise> threshold <threshold>
margin <control_value / noise>`, each number printed as `repr(float(x))` (for a count record `margin inf`), writes
`DIR/<gate>.json` (`json.dumps(rec, indent=1, sort_keys=True)` and a final newline) for every gate whose `margin_ok` is true,
and exits 1 with one line `MARGIN <gate>` per gate whose `margin_ok` is false (no record is written for it). Its standard
output, in order: the four `CLASS` lines, the five gate lines GRD-1 … GRD-5, the `GRD-2 trilinear` line, then the `MARGIN`
lines if any; a run that passes prints exactly `python3 -c "print(4+5+1)"` → `10` lines and exits 0. `command` in every record is the literal string `{NPY} tools/f17_reference_grade.py rehearse --out .scratch/f17/rehearsal`,
with the placeholder `{NPY}` written as these five characters, braces included, never the resolved interpreter line (the
placeholder form of tickets 20 and 30).

GRD-4 rehearses no device difference: its `value` is 0 by construction (intended; the grade runs before the tone curve, so
the SDR and EDR legs of the model are one computation). What the rehearsal establishes is that the count metric sees the
named corruption, `control_value > 0` (the `count_record` branch of `margin_ok`), and the threshold is 0 pixels by
definition. What the gate tests is the device: ticket 48 (`evaluate_edr_linear`) counts the pixels in which the graded
linear capture of the EDR run differs from that of the SDR run, which is non-zero only when the device makes the grade
depend on the output mode.
Every number of the five records is `open:` until step 5 runs that command; no value is typed in any ticket before.

**Command line.** `literals` prints one JSON object whose keys are `exponent_clamp`, `shape`, `unshape`, `lut_position`,
`lut_coord`, `lut_shift_position`, `tetra`, `blend`, `table_lookup`, `identity33`, each a list of `[inputs, value]` pairs for
exactly the inputs of the literal list above, printed with `json.dumps(obj, indent=1, sort_keys=True)`. `inputs` is a JSON
list of the call's arguments in signature order and `value` a number or a list (numpy values converted with `float`, `int`
or `.tolist()`, tuples as lists). Per key, in this order: `exponent_clamp`, five pairs whose `inputs` start with the
function name, `["floor_of", -30.0]`, `["unshape", -0.5, -12.0, 12.0]`, `["ceil_of", 30.0]`, `["unshape", 1.5, -12.0,
12.0]`, `["shape", 1e-12, -30.0, 12.0]` (never the three no-clamp mutant values); `shape`, ten pairs `[x, ev_min, ev_max]`,
the nine inputs at (−12, 12) then (0.36, −4, 4); `unshape`, five pairs `[v, -12.0, 12.0]`; `lut_position`, four pairs `[u,
33]`; `lut_coord`, four pairs `[position, 33]` at the four positions; `lut_shift_position`, four pairs `[u, 33,
"lut-shift"]`; `tetra`, six pairs `[f_r, f_g, f_b]` → `[offset1, offset2, [w0, w1, w2, w3]]`; `blend`, six pairs `[u_r,
u_g, u_b]` → the `lut_sample` of the 2-per-axis table; `table_lookup`, one pair at (0.25, 0.5, 0.75), the tetrahedral value
only; `identity33`, two pairs `[u_r, u_g, u_b, mutant]` with `mutant` `null` then `"lut-shift"`
(`python3 -c "print(5+10+5+4+4+4+6+6+1+2)"` → `47` pairs). Ticket 42 compares its own keyed literals with it. `write-cube --kind identity|look --size N --out FILE`
calls `write_cube` with `identity_lut(N)` or `look_lut(N)` and the title `identity <N>` or `look <N>` (tickets 45 and 47b
commit files it writes). `apply IN.pfm OUT.pfm --lut FILE [--ev-min A] [--ev-max B] [--mutant NAME] [--storage exact|half]`
grades one image (reads and writes with the two anchors of `tools/f12_reference.py`): the input is cast to float64, the
call is `grade(image, load_cube(FILE), A, B, storage, NAME)` with `precision='double'`, the defaults are the defaults of
`grade` (`-12.0`, `12.0`, `half`, no mutant), `NAME` is one of `lut-shift`, `axis-swap`, `trilinear`, `grade-abs`, and the
result is written with `write_pfm`. No step of this ticket tests `apply` (its consumers do). `rehearse --out DIR`.

**Test script.** `tools/test_f17_reference_grade.py` is a plain script (conventions R13) and states the stricter runner of
the R13 amendment, which wins here over the default of R13. Before `import f17_reference_grade` it runs
`sys.path.insert(0, str(Path(__file__).resolve().parent))`. It calls every function named `test_40_*` in file order, each
inside `try`: an `AssertionError` prints `FAIL <name>: <reason>`, any other exception prints `BROKEN <name>:
<ExceptionName>: <message>`; the last line is `OK` (exit 0) or `FAILED <n>` (exit 1), `n` counting the FAIL and the BROKEN
lines. A BROKEN line in any run stops the step (a test or a stub is wrong; it is never a red). Every test asserts on the
type or shape of what the module returned first, then on the numbers, and the stubs of step 1 are well-shaped, so a red run
fails by assertion only.

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `tools/f17_reference_grade.py` with the constants and every function of Contracts as a stub that returns a
  well-shaped value of the documented kind and never raises (R13 amendment). Every stub has the full signature of
  Contracts and ignores the arguments it does not need (a shorter signature makes a test that passes `ev_min`, `storage` or
  `mutant` raise `TypeError`, a BROKEN line): `floor_of(ev_min)`, `ceil_of(ev_max)`,
  `shape(x, ev_min=-12.0, ev_max=12.0, mutant=None)`, `unshape(v, ev_min, ev_max)`, `identity_lut(n)`, `look_lut(n)`,
  `lut_position(u, n, mutant=None)`, `lut_coord(position, n)`, `lut_cell(position, n)`, `tetra_weights(f)`,
  `lut_sample(lut, u, mutant=None)`,
  `grade(image, lut, ev_min=-12.0, ev_max=12.0, storage='half', mutant=None, precision='double')`, `half(a)`,
  `write_cube(path, lut, title)`, `load_cube(path)`, `aces(x)`, `tone_map(x, headroom)`, `srgb8(d)`, `srgb_decode(code)`,
  `rel(a, b, mask=None)`, `amp(a, b)`, `codes(a, b, mask=None)`, `count(a, b)`,
  `record(gate, command, value, control_value, floor, integer=False)`, `count_record(gate, command, value, control_value)`,
  `margin_ok(rec)`, `main(argv=None)` (`None` reads `sys.argv[1:]`). Stub values: `floor_of`, `ceil_of`, `rel` and `amp` return
  `0.0`, `codes` and `count` return `0`; the element-wise functions `shape`, `unshape`, `lut_position`, `lut_coord`, `half`,
  `aces`, `tone_map`, `srgb_decode` return `numpy.zeros(numpy.shape(x))` of their first argument `x` (float64; `srgb8` the
  same with `dtype=numpy.int64`); `lut_sample` returns `numpy.zeros(numpy.shape(u))` and `grade`
  `numpy.zeros(numpy.shape(image))`, whatever the other arguments; `lut_cell(position, n)` returns `(numpy.zeros(numpy.shape(position),
  dtype=numpy.int64), numpy.zeros(numpy.shape(position)))`; `tetra_weights(f)` returns `((0, 0, 0), (0, 0, 0), (0.0, 0.0,
  0.0, 0.0))`; `identity_lut(n)` and `look_lut(n)` return `numpy.zeros((n, n, n, 3))`; `load_cube` returns
  `numpy.zeros((2, 2, 2, 3))`; `write_cube` writes an empty file; `record` and `count_record` return a dict with the six keys
  set to `0`; `margin_ok` returns `False`; `main` returns 2.
  Write `tools/test_f17_reference_grade.py` with the eleven tests of the JSON block (expected values are the literals of
  Contracts) and `tests/f17/40.cmake` with the one line `f17_add_python(40 numpy tools/test_f17_reference_grade.py)`. The
  sampling test checks `tetra_weights` at the six orders, `lut_sample` at the six orders and at (0.25, 0.5, 0.75), and that
  `mutant='trilinear'` gives the trilinear value there (so the mutant is a different code path).
- **Red:** `{NPY} tools/test_f17_reference_grade.py` prints eleven `FAIL` lines, no `BROKEN` line, and ends with `FAILED 11` (the first:
  `FAIL test_40_shape_and_unshape_literals:` with 0.0 where 0.5 is expected). Each test calls the functions with the
  arguments of the literals it checks (`unshape(v, -12.0, 12.0)`, `grade(Y, identity_lut(33), ev_min, ev_max,
  storage='exact')`, `lut_sample(T, u, mutant='trilinear')`, `lut_position(u, 33, 'lut-shift')`), all accepted by the
  stub signatures above, and each of the eleven fails on a value its stub returns: a zero where a non-zero literal is
  expected (`shape`, `grade`, `floor_of`, offsets of `tetra_weights`, `lut_position`, `look_lut`, `half`, `aces`, `rel`,
  the `noise` of `record`), an empty cube file where twelve lines are expected, or no `ValueError` where a refusal is
  expected (each refusal is asserted with `try`/`except ValueError`, never a test framework).
- **Green:** after step 4.
- **Stop if:** `{NPY}` cannot import numpy; or the run prints a `BROKEN` line or ends with a traceback instead of `FAILED 11`
  (a test raises on a stub: make the stub well-shaped and the test assert on the type or shape first); or `f17_add_python` is unknown to CMake (ticket 02 is not merged).

### Step 2 — Shaper, table and cube files
- **Do:** Replace the stubs of `floor_of`, `ceil_of`, `shape`, `unshape`, `identity_lut`, `look_lut`, `lut_position`,
  `lut_coord`, `lut_cell`, `tetra_weights`, `lut_sample`, `half`, `grade` (with `precision` and `mutant`), `write_cube`,
  `load_cube`.
- **Green:** `{NPY} tools/test_f17_reference_grade.py` ends with `FAILED 3`, no `BROKEN` line (`test_40_display_model_literals`, `test_40_metrics_on_typed_arrays` and
  `test_40_record_fields_and_threshold_rule` remain).
- **Stop if:** a `BROKEN` line; or a named mutant is not wired: in a scratch run with
  `Y = numpy.array([[[-1.0, 0.0, 0.18], [1.0, 4.0, 1000.0]]])`, `grade(Y, look_lut(33), mutant=m)` equals
  `grade(Y, look_lut(33))` in every component for one of `m` = `'lut-shift'`, `'axis-swap'`, `'grade-abs'` (report `m`).
  Each must differ: `grade-abs` mirrors the −1, `axis-swap` reads the first pixel, shaped to (0, 0, 0.5), at entry
  (r, g, b) = (16, 0, 0) of the asymmetric look instead of (0, 0, 16), and `lut-shift` moves the positions of the shaped 1 and
  4. (`trilinear` is checked by the sampling test; a mutant leaking into the default path is caught by the literal tests,
  which call the default path.)

### Step 3 — Display model, metrics, records
- **Do:** Replace the stubs of `aces`, `tone_map`, `srgb8`, `srgb_decode`, `rel`, `amp`, `codes`, `count`, `record`,
  `count_record`, `margin_ok`.
- **Green:** `{NPY} tools/test_f17_reference_grade.py` prints `OK` (11 tests), no `BROKEN` line.
- **Stop if:** `srgb8` of the four literal inputs gives a code one off the list (the rounding is not `floor(255 e + 0.5)`:
  report the input and both codes).

### Step 4 — Command line
- **Do:** Implement `literals`, `write-cube` and `apply` as in Contracts.
- **Green:** `{NPY} tools/f17_reference_grade.py literals` prints one JSON object with the ten keys of Contracts (including `exponent_clamp` and `tetra`) and exits 0;
  `{NPY} tools/f17_reference_grade.py write-cube --kind identity --size 2 --out {OUT}/identity2.cube` writes the twelve lines
  of Contracts; ctest `f17_40_python` passes (`ctest --test-dir build/f16-writer -R "^f17_40_python$"`, the form of
  `conventions.md` "Commands in tickets"; the brief prints it resolved).
- **Stop if:** `tools/f12_reference.py` has no `read_pfm` or `write_pfm` (the anchors do not resolve).

### Step 5 — Rehearse the five gates
- **Do:** Implement `rehearse` as in Contracts and run
  `{NPY} tools/f17_reference_grade.py rehearse --out .scratch/f17/rehearsal`. Commit the five records unchanged.
- **Green:** the command exits 0 and prints the ten lines of Contracts: four `CLASS` lines (each count at least 64), the
  five gate lines GRD-1 … GRD-5 and the `GRD-2 trilinear` line; no `MARGIN` line.
- **Stop if:** a `MARGIN <gate>` line is printed (the named corruption is not far enough from a correct device for that
  metric: report the line; change neither the rule, the fixture nor the table — the gate needs another control, which is a
  planning decision); or a class of the gamut-chart has fewer than 64 members (the fixture of tickets 08a and 08d cannot
  serve GRD-3: report the four counts); or `tools/f17_fixtures.py` has no `fixture` function returning a dict with the key
  `color` of shape (720, 1280, 3) for `gamut-chart` (ticket 08d differs from conventions rule R6: report, re-implement nothing).

## Done when
1. `{NPY} tools/test_f17_reference_grade.py` → `OK`, 11 tests; ctest `f17_40_python` passes
   (`ctest --test-dir build/f16-writer -R "^f17_40_python$"`) (writer, L1).
2. `{NPY} tools/f17_reference_grade.py rehearse --out .scratch/f17/rehearsal` → exit 0, five records `GRD-1.json` …
   `GRD-5.json`, the ten lines of Contracts (four `CLASS`, five gate lines, the `GRD-2 trilinear` line), no `MARGIN` line
   (writer, L1).

Nothing in this ticket runs on the device.

## Out of scope
The lens operators, the operator chain and the rehearsal of LNS-1 … LNS-5 (ticket 40b). The shared C++/MSL kernels (tickets
42, 43). The C++ `.cube` parser (ticket 41). The committed tables and the rig (ticket 47b), the runner (ticket 48). Copying
the thresholds into the gate objects (ticket 49). The cost gate GRD-6 (a device timing: it has no CPU rehearsal). The
precision of the hardware filter (spike S1). Any tone curve other than the ACES fit of the display model.

## Cold-read answer key
- Files touched: the eight files of `owns` (three written by hand, five written by `rehearse`).
- First red test: `test_40_shape_and_unshape_literals`; it runs and fails by value because the stub of `shape` returns 0.0
  where 0.5 is expected (the red run prints eleven `FAIL` lines, no `BROKEN` line, and ends with `FAILED 11`; the runner is
  the stricter one of the R13 amendment and every stub is well-shaped and has the full signature of Contracts).
- GRD-4: `value` is 0 by construction (one computation in the model); the rehearsal shows the count sees `lut-shift`,
  the device gate of ticket 48 compares the SDR and EDR graded captures.
- Command that proves the ticket is written: `{NPY} tools/test_f17_reference_grade.py` printing `OK`, then the `rehearse`
  command exiting 0 with ten lines (four `CLASS`, five gate lines, the `GRD-2 trilinear` line) and no `MARGIN` line; the
  ctest is `f17_40_python`.
- Where a threshold comes from: `record(...)["threshold"]` = `sqrt(noise · control_value)` written by `rehearse`; nothing is
  typed.
- Which interpolation the model computes: tetrahedral (six tetrahedra chosen by the order of the fractions, four corners),
  as the engine; `mutant='trilinear'` is the hardware candidate with exact weights, used only as a mutant and for the
  informative GRD-2 line.
- Stops: numpy missing; a `BROKEN` line or a traceback in any run (a stub with a shorter signature than Contracts gives one);
  a named mutant (`lut-shift`, `axis-swap`, `grade-abs`) not wired; a code off by one; a `MARGIN`
  line; a fixture class too small; `tools/f17_fixtures.py` missing or different.
