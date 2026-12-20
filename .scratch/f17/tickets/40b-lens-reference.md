```json plan-ticket
{
 "id": "40b",
 "title": "Lens reference: numpy model of chromatic aberration, vignette and grain, the operator chain, and the CPU rehearsal of LNS-1 to LNS-5",
 "epic": "F17.4",
 "kind": "reference",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "40",
   "why": "it imports half, grade, the display model (tone_map, srgb8, srgb_decode), the metrics rel, amp, codes, count and the record helpers of tools/f17_reference_grade.py"
  },
  {
   "id": "08d",
   "why": "it owns tools/f17_fixtures.py; the rehearsal builds the edge and the gamut-chart with fixture(name, width, height) and re-implements no fixture (conventions rule R4)"
  },
  {
   "id": "02",
   "why": "tests/f17/40b.cmake calls the helper f17_add_python of ticket 02, which registers the ctest f17_40b_python"
  }
 ],
 "needs": [],
 "decisions": [
  "D02",
  "D12"
 ],
 "lane": "grading",
 "owns": [
  "tools/f17_reference_lens.py",
  "tools/test_f17_reference_lens.py",
  "tests/f17/40b.cmake",
  ".scratch/f17/rehearsal/LNS-1.json",
  ".scratch/f17/rehearsal/LNS-2.json",
  ".scratch/f17/rehearsal/LNS-3.json",
  ".scratch/f17/rehearsal/LNS-4.json",
  ".scratch/f17/rehearsal/LNS-5.json"
 ],
 "anchors": [
  {
   "file": "tools/f12_reference.py",
   "find": "def read_pfm(",
   "why": "the PFM reader the apply command imports (never re-implemented)"
  },
  {
   "file": "tools/f12_reference.py",
   "find": "def write_pfm(",
   "why": "the PFM writer the apply command imports"
  }
 ],
 "tests": [
  {
   "id": "test_40b_chromatic_aberration_on_a_ramp",
   "level": "L1",
   "mutant": "scale about the origin in place of the image centre: the red value at pixel (480, 270) of the ramp becomes 482.9025 instead of 478.1025"
  },
  {
   "id": "test_40b_bilinear_clamps_to_the_edge",
   "level": "L1",
   "mutant": "return zero for a texel outside the image: the sample of the ramp at x = -4.2975 becomes 0 instead of 0.5"
  },
  {
   "id": "test_40b_vignette_literals",
   "level": "L1",
   "mutant": "omit the aspect factor: cos4 at pixel centre (0.5, 0.5) becomes 0.36041686583405197 instead of 0.17578449371778426"
  },
  {
   "id": "test_40b_grain_hash_value_and_amplitude_literals",
   "level": "L1",
   "mutant": "use a right shift of 16 in the middle step of hash32: hash32(1) becomes 0xaac55747 instead of 0x688990c0"
  },
  {
   "id": "test_40b_grain_image_depends_on_frame_and_seed",
   "level": "L1",
   "mutant": "ignore the frame argument in grain(): the grain images of frame 6 and frame 7 are equal, 0 differing pixels instead of more than 0"
  },
  {
   "id": "test_40b_absent_operators_return_the_input_object",
   "level": "L1",
   "mutant": "return half(image) when no operator is present: display_ops(X) is a new array and the identity check `is` fails"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
One numpy model computes chromatic aberration, the vignette and the grain exactly as decision D12 defines them, chains the
display operators in the order of decision D02, and rehearses on the CPU the five lens gates, writing one record per gate in
`.scratch/f17/rehearsal/` in the format of conventions rule R4.

## Contracts
The model is independent of the engine code: it includes no file under `src/` or `shaders/`. It needs numpy (`{NPY}`). It
imports `tools/f17_reference_grade.py` (ticket 40) as a module for `half`, `grade`, `tone_map`, `srgb8`, `srgb_decode`,
`rel`, `amp`, `codes`, `count`, `record`, `count_record`, `margin_ok`, `E0`, `Q`; it re-implements none of them. Image and
coordinate conventions are those of ticket 40: `image[y, x]`, pixel centre at (x + 0.5, y + 0.5), origin top-left, +Y down,
float64 reference arithmetic.

**Chromatic aberration (D12).** `CA_MAX_SCALE = 0.01`, the constant `POST_CA_MAX_SCALE` of ticket 43: a declared look
parameter (decision D12 as amended 2026-12-17; research `colour-pipeline.md` C33 finds no source for a value). `ca_scale(channel, strength, mutant=None)`, `channel` an int, 0 red, 1 green, 2 blue (the index of the last image axis, as
`postChromaticScale` of ticket 43): `k = CA_MAX_SCALE · strength`, negated
with `mutant='ca-swap'`; red `1 + k`, green `1`, blue `1 − k`. `ca_coord(p, size, scale) = size / 2 + (p − size / 2) · scale`
(pixels), elementwise on one axis per call: `p` a pixel-centre coordinate and `size` the image extent on the same axis
(`ca_coord(x + 0.5, W, s)` and `ca_coord(y + 0.5, H, s)`). `bilinear(plane, x, y, weights='exact')`, `plane` a 2D array
`[y, x]`, at a continuous pixel coordinate: `fx = x − 0.5`, `x0 = floor(fx)`,
`a = fx − x0` (the same for y with `b`); texel indices clamped to the image (clamp-to-edge); value
`(1−a)(1−b) T00 + a(1−b) T10 + (1−a) b T01 + a b T11`. With `weights='q8'` `a` and `b` are rounded to multiples of 1/256
with `numpy.round(a · 256) / 256` (round half to even, the rule of ticket 20 for the same weight model) and the partners stay
`1 − a`, `1 − b`; a rounded `a = 1` is harmless because the neighbour index is clamped.
`chromatic_aberration(image, strength, mutant=None, weights='exact', precision='double')`: red and blue of output pixel
(x, y) are `bilinear` of the input's red and blue at (`ca_coord(x + 0.5, W, ca_scale(c, …))`, `ca_coord(y + 0.5, H,
ca_scale(c, …))`) with `c` 0 for red and 2 for blue; green is copied.

**Argument and result types.** `ca_scale`, `ca_coord`, `bilinear` (in `x`, `y`), `vignette_cos4` (in `p`), `hash32`,
`grain_hash`, `grain_value` and `grain_amplitude` are elementwise: called with Python scalars they return a Python scalar
(`float`; `int` for `hash32` and `grain_hash`, converted with `int(…)`, because `numpy.uint32` is not an `int`), called with
numpy arrays (`numpy.uint32` for the hashes, float arrays otherwise) they return an array of the broadcast shape (float64, or
float32 when the float inputs are float32; `numpy.uint32` for the hashes). The tests call them with Python scalars and assert
`isinstance(r, float)` (`isinstance(r, int)` for the two hashes) before the value. `chromatic_aberration`, `vignette`,
`grain` and `display_ops` return a float64 array of the input's shape.

**Vignette (D12).** `vignette_cos4(p, size, tan_half_fov_y, aspect, mutant=None)`, `p = (p_x, p_y)` a pixel-centre
coordinate pair (two floats or two float arrays) and `size = (W, H)` a pair, as the `post_f2` arguments of
`postVignetteCos4` (ticket 43): `nx = (2 p_x / W − 1) · aspect ·
tan_half_fov_y`, `ny = (2 p_y / H − 1) · tan_half_fov_y`, `c2 = 1 / (1 + nx² + ny²)`; `c2²`, or `c2` with
`mutant='vignette-cos2'`. `vignette(image, strength, tan_half_fov_y, mutant=None, precision='double')` multiplies every
channel by `1 − strength · (1 − cos4)` with `aspect = W / H`. `tan_half_fov_y` is `tan(fovY / 2)` of the vertical field of
view, dimensionless.

**Grain (D12), on a display-linear image** (1 = SDR reference white). `hash32(x)`: `x ^= x >> 16; x = x · 0x7feb352d mod 2³²;
x ^= x >> 15; x = x · 0x846ca68b mod 2³²; x ^= x >> 16`. `grain_hash(px, py, frame, seed, mutant=None)`: `s = 0` with
`mutant='grain-unseeded'`, else `seed`; `h = hash32((s + 0x9e3779b9) mod 2³²); h = hash32(h ^ frame); h = hash32(h ^ py);
h = hash32(h ^ px)`. `grain_value(h) = (h >> 8) / 8388608 − 1`. `GRAIN_RESPONSE = 0.8`, the constant `POST_GRAIN_RESPONSE`
of ticket 43 (decision D12 as amended 2026-12-17: the response default of [R134], research `colour-pipeline.md` C26, C27);
`grain_amplitude(y, strength) = strength · t · (1 − GRAIN_RESPONSE · sqrt(t))` with `t = clip(y, 0, 1)` (0 at black, peak
`25/108 · strength` at `t = 25/36`, `0.2 · strength` at reference white and above, values computed in ticket 43; ticket
43 item 8 states why the luminance is clamped).
`grain(display, strength, seed, frame, headroom=1.0, mutant=None)`: per pixel (px, py) = (x, y) integer indices,
`a = grain_amplitude(0.2126 R + 0.7152 G + 0.0722 B, strength)`, every channel `clip(c + grain_value(…) · a, 0, headroom)`
(vectorised with `numpy.uint32` arithmetic for the hash). `grain` computes in float64, has no `precision` argument and no
`half` storage, and is not an operator of `display_ops`: it acts on the display-linear image after the tone curve (D02:
"tone curve → … → grain → output encode"), so its callers apply `tone_map` first, as the rehearsal does.

**Device model.** "dev" = `precision='single'`, `weights='q8'`, output through `half`; "ref" = `precision='double'`,
`weights='exact'`, output through `half`. `precision='single'` follows `grade` of ticket 40 (`dt = numpy.float32`):
`chromatic_aberration` casts the image to float32 and computes the coordinates, the floors, the weights (with their q8
rounding) and the blend in float32; `vignette` casts the image to float32 and computes `nx`, `ny`, `c2`, the cos⁴, the factor
and the product in float32; both return the result cast to float64. `precision='double'` does all of it in float64. Neither
function applies `half`: the caller does, `display_ops` when `storage='half'`, and `rehearse` on both legs of LNS-1 and
LNS-2 (`half(chromatic_aberration(XE, 0.5, precision='single', weights='q8'))` against `half(chromatic_aberration(XE,
0.5))`; the same for `vignette` without `weights`). The 1/256 weight step is an assumption about the hardware bilinear filter of the
chromatic-aberration kernel, not a measured fact (`open:device gate LNS-1 of ticket 49b measures the distance to the reference;
no spike of ticket P09 covers the 2D filter`).

**Chain.** `display_ops(image, ca=0.0, vignette=0.0, lut=None, ev_min=-12.0, ev_max=12.0, tan_half_fov_y=tan(30°),
storage='half', mutant=None, precision='double', weights='exact')` applies, in the order of D02, chromatic aberration when
`ca > 0`, vignette when `vignette > 0`, the grade of ticket 40 when `lut` is given; each present operator stores its output
through `half` when `storage='half'`; an absent operator returns its input **object** unchanged (strength 0 is absence, D12).
Mutant names accepted: `lut-shift`, `grade-abs`, `axis-swap`, `ca-swap`, `vignette-cos2`; `grain-unseeded` is accepted by
`grain`. Ticket 53 may use `display_ops` as the model of the fused pass (same operators, same order).

**Literals the tests compare with** (each computed by the command quoted; tolerance 1e-12 unless "exactly"):
- ramp image of 1920×1080 whose three channels equal the pixel-centre x (`image[y, x] = x + 0.5`), chromatic aberration at
  strength 0.5: at pixel (480, 270) red `478.1025`, green `480.5`, blue `482.8975`; with `ca-swap` red `482.8975`; origin
  mutant `482.9025`; `bilinear` of the ramp at x = −4.2975 is `0.5` (clamp to edge); scales `1.005, 1, 0.995`
  (`python3 -c "c=960.0; f=lambda x,s:c+(x-c)*s; print(f(480.5,1.005), f(480.5,0.995), 480.5*1.005, f(0.5,1.005), 1+0.01*0.5, 1-0.01*0.5)"`
  → `478.1025000000001 482.8975 482.9025 -4.2974999999999 1.005 0.995`).
- vignette for 1920×1080, `tan_half_fov_y = 0.5773502691896256`: cos4 at pixel centres (960, 540), (0.5, 0.5),
  (1919.5, 539.5), (959.5, 0.5) = `1.0, 0.17578449371778426, 0.23739715714746773, 0.5630207123233506`; `vignette-cos2` at
  (0.5, 0.5) `0.41926661412254645`; without aspect `0.36041686583405197`; factor at (0.5, 0.5), strength 0.5
  `0.5878922468588921`
  (`python3 -c "import math; t=math.tan(math.radians(30)); a=1920/1080; f=lambda x,y,a=a:1/(1+((2*x/1920-1)*a*t)**2+((2*y/1080-1)*t)**2); print(t, a); print([f(x,y)**2 for x,y in ((960,540),(0.5,0.5),(1919.5,539.5),(959.5,0.5))]); print(f(0.5,0.5), f(0.5,0.5,1.0)**2, 1-0.5*(1-f(0.5,0.5)**2))"`).
- hash and grain, exactly: `hash32` of 0, 1, 2 = `0x0, 0x688990c0, 0xd1132181` (shift mutant of 1 `0xaac55747`);
  `grain_hash(px, py, frame, seed)` of (0,0,0,0), (1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1), (640,360,30,7), (640,360,30,0)
  = `0x41f39e5e, 0x2b4b55bb, 0xb0ef959b, 0x13f967eb, 0xd3ec364e, 0xc3fa47e1, 0xa78f17df`; `grain_value` of 0x41f39e5e,
  0xc3fa47e1, 0, 0x80000000, 0xffffffff = `-0.484752893447876, 0.5310753583908081, -1.0, 0.0, 0.9999998807907104`
  (`python3 -c "M=0xffffffff; h=lambda x,s=15:(lambda a:(lambda b:(lambda c:c^(c>>16))((b^(b>>s))*0x846ca68b&M))((a^(a>>16))*0x7feb352d&M))(x&M); g=lambda px,py,fr,seed:h(h(h(h((seed+0x9e3779b9)&M)^fr)^py)^px); v=lambda w:(w>>8)/8388608.0-1.0; print([hex(h(x)) for x in (0,1,2)], hex(h(1,16))); print([hex(g(*a)) for a in ((0,0,0,0),(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(640,360,30,7),(640,360,30,0))]); print([repr(v(w)) for w in (0x41f39e5e,0xc3fa47e1,0,0x80000000,0xffffffff)])"`).
- amplitude at strength 1 for luminance 0, 0.18, 0.25, 0.5, 0.75, 1, 2 = `0.0, 0.11890597410548229, 0.15,
  0.21715728752538094, 0.2303847577293368, 0.19999999999999996, 0.19999999999999996`; grain of display (0.18, 0.18, 0.18)
  with grain value 0.5 = `0.23945298705274115` per channel; of (1, 0, 0) with −1 = `(0.8658214516611367, 0, 0)`; of
  (1, 0.2, 0.2) with +1 and headroom 2 = `(1.189971831426535, 0.389971831426535, 0.389971831426535)`
  (`python3 -I -c "import math; R=0.8; amp=lambda Y,s:(lambda t:s*t*(1.0-R*math.sqrt(t)))(min(max(Y,0.0),1.0)); lum=lambda c:0.2126*c[0]+0.7152*c[1]+0.0722*c[2]; ap=lambda c,g,s,H:tuple(min(max(x+g*amp(lum(c),s),0.0),H) for x in c); print([amp(Y,1.0) for Y in (0.0,0.18,0.25,0.5,0.75,1.0,2.0)]); print(ap((0.18,0.18,0.18),0.5,1.0,1.0), ap((1.0,0.0,0.0),-1.0,1.0,1.0), ap((1.0,0.2,0.2),1.0,1.0,2.0))"`,
  run 2026-12-18; the same values as ticket 43).
- grain image: for `D` = a (4, 8, 3) array filled with 0.5, `grain(D, 0.5, 1, 7)` computed twice is equal bit for bit; it
  differs from `grain(D, 0.5, 1, 6)` and from `grain(D, 0.5, 2, 7)` in at least one pixel; with `mutant='grain-unseeded'` the
  images of seed 1 and seed 2 are equal; pixel (0, 0) of `grain(D, 1.0, 0, 0)` is
  `0.5 + (−0.484752893447876) · 0.21715728752538094` = `0.39473237653877924`
  (`python3 -I -c "print(0.5+(-0.484752893447876)*0.21715728752538094)"`; the hash word of (0, 0, frame 0, seed 0) is the
  first of the list above, and `0.21715728752538094` is the amplitude at luminance 0.5 and strength 1).
- chain: `display_ops(X)` with every strength 0 and no table `is X`; `display_ops(X, vignette=0.5)` is not `X`.

**Rehearsal (method rule M2).** `rehearse --out DIR` imports `fixture` from `tools/f17_fixtures.py` (ticket 08d):
`XE = half(fixture('edge', 1280, 720)["color"])`, `XC = half(fixture('gamut-chart', 1280, 720)["color"])`, both converted to
float64 (they stand for the capture `post-input`). `D = tone_map(XC, 1)` is the display-linear SDR image of the chart;
`G(seed, mutant=None) = srgb8(grain(D, 0.5, seed, 7, mutant=mutant))` is the PNG of an 8-frame run (the last frame has index
7); `M(seed, f) = srgb8(grain(srgb_decode(srgb8(D)), 0.5, seed, f))` is what the evaluator of ticket 48 predicts from the
8-bit capture of the grain-free run for frame index `f`; `d(G, seed) = min over f in 0 … 7 of codes(G, M(seed, f))` is its
metric (the evaluator searches the frame index, because no report field states which index `post_fs` hashed).

| Gate | `value` (a correct device) | `control_value` | record |
|---|---|---|---|
| LNS-1 | `amp(dev chromatic_aberration(XE, 0.5), ref chromatic_aberration(XE, 0.5))` | the same metric with `mutant='ca-swap'` on the device leg | `record(…, Q)` |
| LNS-2 | `rel(dev vignette(XC, 0.5, tan 30°), R, |R| ≥ E0)` with `R = ref vignette(XC, 0.5, tan 30°)` | the same metric with `mutant='vignette-cos2'` | `record(…, Q)` |
| LNS-3 | the larger of `d(G(1), 1)` and `d(G(2), 2)` | the smaller of `d(G(1, 'grain-unseeded'), 1)` and `d(G(2, 'grain-unseeded'), 2)` | `record(…, 1, integer=True)` |
| LNS-4 | `count(srgb8(tone_map(display_ops(XC, ca=0, vignette=0), 1)), srgb8(tone_map(XC, 1)))` | the same count with `vignette=0.5` | `count_record` |
| LNS-5 | the larger of `count(G(1), G(1) computed again)` and `count(srgb8(grain(D, 0, 1, 7)), srgb8(D))` | the smaller of `count(G(1), G(2))` and `count(G(1), srgb8(D))` | `count_record` |

`rehearse` prints one line per gate, `<gate> value <v> control <m> noise <f> threshold <T> margin <m / f>`, writes
`DIR/<gate>.json` for every gate whose `margin_ok` (ticket 40) is true, and exits 1 with one line `MARGIN <gate>` per gate
whose `margin_ok` is false. Conventions rule R15 fixes the format, as merged `tools/f17_reference_grade.py` `rehearse` does:
every number of the line is printed as `repr(float(x))` (its `_num`), the margin is `control / noise`, or `inf` when the
noise is 0 (LNS-4 and LNS-5: `count_record` sets noise 0, so never divide), and each record is written as
`json.dumps(record, indent=1, sort_keys=True) + "\n"` after `DIR` is created with `mkdir(parents=True, exist_ok=True)`.
`codes` in `d(G, seed)` runs over all pixels (no mask). `command` in every record is the literal string
`{NPY} tools/f17_reference_lens.py rehearse --out .scratch/f17/rehearsal`. This ticket quotes no number of the five records
(rule M1: the committed records written by step 4 are the source of those numbers); no other file carries an `open:` marker
for them.

**Command line.** `literals` prints one JSON object whose keys are `ca_scale`, `ca_coord`, `vignette_cos4`,
`vignette_factor`, `hash32`, `grain_hash`, `grain_value`, `grain_amplitude`, `grain_apply`, each a list of `[inputs, value]`
pairs for exactly the inputs of the literal list above (ticket 43 compares its own literals with it; `grain_apply` = `grain`
on one pixel with a typed grain value: the three cases of the amplitude bullet). `apply IN.pfm OUT.pfm [--ca S] [--vignette S]
[--fov-y DEG] [--lut FILE] [--ev-min A] [--ev-max B] [--mutant NAME] [--storage exact|half]` runs `display_ops` on one image,
read and written with `read_pfm` / `write_pfm` of `tools/f12_reference.py`: `DEG` is the full vertical field of view in
degrees and `tan_half_fov_y = tan(radians(DEG) / 2)`; `--lut` is read with `load_cube` of ticket 40; an omitted option takes
the `display_ops` default (`--fov-y` default 60, the `tan(30°)` of the signature; no table; storage `half`; no mutant).
`rehearse --out DIR`.

**Test script.** `tools/test_f17_reference_lens.py` is a plain script (conventions R13) with the stricter runner of the R13
amendment, as conventions rule R15 reads "any other exception is not caught" (it wins over the R13 default). Before
`import f17_reference_lens` it runs `sys.path.insert(0, str(Path(__file__).resolve().parent))` itself (R13, R15; the
module's own insert does not help the test under `python -I`). It calls every function named `test_40b_*` in file order,
each inside `try`: an `AssertionError` prints `FAIL <name>: <reason>`, any other exception prints `BROKEN <name>:
<ExceptionName>: <message>`; the last line is `OK` (exit 0) or `FAILED <n>` with `n` counting the FAIL and the BROKEN lines
(exit 1 when there are only FAIL lines, exit 2 when there is a BROKEN line, R15). A BROKEN line in any run stops the step:
a test or a stub is wrong, it is never a red. Every test asserts on the type or shape of what the module returned first,
then on the numbers.

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `tools/f17_reference_lens.py` with the two constants and every function of Contracts as a stub that never
  raises: a scalar function returns `0.0` (`hash32` and `grain_hash` return `0`); a function of an image returns
  `numpy.zeros_like(image, dtype=numpy.float64)`; `display_ops` returns `numpy.zeros_like(image, dtype=numpy.float64)` (a new
  object); `main` returns 2. These are well-shaped for the tests' calls (Python scalars in, so `bilinear` and `vignette_cos4`
  are scalar functions there; "Argument and result types"), so every red test fails by assertion. Every stub has the full
  signature of Contracts (a missing keyword such as `mutant` would raise `TypeError`, a BROKEN line). The
  module finds its sibling with `sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))` before
  `import f17_reference_grade`. Write `tools/test_f17_reference_lens.py` (with its own `sys.path` insert, "Test script") with
  the six tests of the JSON block and
  `tests/f17/40b.cmake` with the one line `f17_add_python(40b numpy tools/test_f17_reference_lens.py)`.
- **Red:** `{NPY} tools/test_f17_reference_lens.py` prints six `FAIL` lines, no `BROKEN` line, and ends with `FAILED 6`,
  exit 1 (the first: `FAIL test_40b_chromatic_aberration_on_a_ramp:` with 0.0 where 478.1025 is expected).
- **Green:** after step 3.
- **Stop if:** the run prints a `BROKEN` line, exits 2 or ends with a traceback instead of `FAILED 6`; or
  `tools/f17_reference_grade.py` does not export one of the names listed in Contracts (ticket 40 is not merged or differs:
  name the missing one).

### Step 2 — Chromatic aberration and vignette
- **Do:** Replace the stubs of `ca_scale`, `ca_coord`, `bilinear`, `chromatic_aberration`, `vignette_cos4`, `vignette`.
- **Green:** the run ends with `FAILED 3` (the two grain tests and the chain test remain).
- **Stop if:** the ramp literal at pixel (480, 270) is reproduced only with the texel-centre offset removed (`fx = x`): the
  coordinate convention of Contracts is misread; report, change no literal.

### Step 3 — Grain, chain, mutants, device model
- **Do:** Replace the stubs of `hash32`, `grain_hash`, `grain_value`, `grain_amplitude`, `grain`, `display_ops`; add
  `precision='single'` and `weights='q8'`.
- **Green:** the run prints `OK` (6 tests); ctest `f17_40b_python` passes.
- **Stop if:** a hash word differs from its literal (numpy promoted the 32-bit arithmetic: report the dtype and the word);
  or a mutant changes a result when `mutant=None`.

### Step 4 — Command line and the rehearsal of the five gates
- **Do:** Implement `literals`, `apply` and `rehearse`; run
  `{NPY} tools/f17_reference_lens.py rehearse --out .scratch/f17/rehearsal` and commit the five records unchanged.
- **Green:** `{NPY} tools/f17_reference_lens.py literals` prints one JSON object with the nine keys; the rehearsal exits 0
  and prints five lines and no `MARGIN` line.
- **Stop if:** a `MARGIN <gate>` line is printed: report the line and change neither the rule nor the fixture. Known
  sensitive case: `MARGIN LNS-1` when the device model with 1/256 weights is not close enough to the exact reference on the
  step of the `edge` fixture (the control `ca-swap` then has to clear nine times that distance); `MARGIN LNS-3` when the
  prediction from the 8-bit capture is more than one code from the model for a correct device.

## Done when
1. `{NPY} tools/test_f17_reference_lens.py` → `OK`, 6 tests; ctest `f17_40b_python` passes (writer, L1).
2. `{NPY} tools/f17_reference_lens.py rehearse --out .scratch/f17/rehearsal` → exit 0, five records `LNS-1.json` …
   `LNS-5.json`, no `MARGIN` line (writer, L1).

Nothing in this ticket runs on the device.

## Out of scope
The shaper, the table, the display model, the metrics and the rehearsal of GRD-1 … GRD-5 (ticket 40). The shared C++/MSL
kernels (ticket 43). The runner (ticket 48). Copying the thresholds into the gate objects (ticket 49b). Lens distortion,
coloured or temporally filtered grain, a vignette shape other than cos⁴: not in F17.

## Cold-read answer key
- Files touched: the eight files of `owns` (three written by hand, five written by `rehearse`).
- First red test: `test_40b_chromatic_aberration_on_a_ramp`; it runs and fails by value because the stub of
  `chromatic_aberration` returns zeros where 478.1025 is expected (the red run ends with `FAILED 6`).
- Command that proves the ticket is written: `{NPY} tools/test_f17_reference_lens.py` printing `OK`, then the `rehearse`
  command exiting 0 without a `MARGIN` line; the ctest is `f17_40b_python`.
- Which frame index the grain model uses: 7, the last frame of an 8-frame run with `--warmup 0` (ticket 48 states the source
  reading and records what the device hashed).
- Runner: the R13 amendment runner (conventions R15): `FAIL` per `AssertionError`, `BROKEN` per other exception (exit 2,
  a stop); the test script inserts its own folder in `sys.path`.
- Stops: a `BROKEN` line, an exit 2 or a traceback in any run (the red must be `FAILED 6` by assertion); a name missing from
  ticket 40's module; the texel-centre convention misread; a hash word differs; a mutant leaks; a `MARGIN` line.
