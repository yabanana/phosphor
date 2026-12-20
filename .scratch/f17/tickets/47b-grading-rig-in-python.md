```json plan-ticket
{
 "id": "47b",
 "title": "Grading rig in Python: the three committed look-up tables, the value classes of the gamut chart read from a capture, the range-policy prediction and the SDR/EDR coherence measures",
 "epic": "F17.4",
 "kind": "fixture",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "40",
   "why": "the three tables are written by its command write-cube, and the tests build their images with its half, tone_map and srgb8"
  },
  {
   "id": "08d",
   "why": "the tests build the gamut-chart with fixture(name, width, height) of tools/f17_fixtures.py; its last row and its sixteen exposure columns supply the four value classes"
  },
  {
   "id": "02",
   "why": "tests/f17/47b.cmake calls the helper f17_add_python of ticket 02, which registers the ctest f17_47b_python"
  }
 ],
 "needs": [],
 "decisions": [
  "D11",
  "D18"
 ],
 "lane": "grading",
 "owns": [
  "tools/f17_grade_rig.py",
  "tools/test_f17_grade_rig.py",
  "tools/testdata/f17_identity33.cube",
  "tools/testdata/f17_look33.cube",
  "tools/testdata/f17_look17.cube",
  "tests/f17/47b.cmake"
 ],
 "anchors": [
  {
   "file": "shaders/post.metal",
   "find": "const float3 highlight = max(color - 1.0f, 0.0f);",
   "why": "the EDR term of the tone curve acts only on components above 1: the reason measure C2 is restricted to components at most 1 (read only; ticket 46 does not change this line)"
  },
  {
   "file": "shaders/post.metal",
   "find": "fragment half4 post_capture_fs(PostVertex in [[stage_in]], texture2d<float> display [[texture(0)]]) {",
   "why": "the PNG of an EDR frame is the displayed image clipped to 0..1: the reason measure C3 compares codes (read only)"
  },
  {
   "file": "src/platform/metal/display_output.mm",
   "find": "info.edr = mode != 0 && info.potentialHeadroom > 1.0001f;",
   "why": "when the EDR leg of a run is really EDR, and where its headroom comes from (the display, at run time)"
  }
 ],
 "tests": [
  {
   "id": "test_47b_bounds_literals",
   "level": "L1",
   "mutant": "use 2 ** (ev_min - 1) for the floor: bounds(-4, 4)[0] is 0.005625 instead of 0.01125"
  },
  {
   "id": "test_47b_classes_of_a_typed_image",
   "level": "L1",
   "mutant": "make the bounds of the inside class exclusive: the pixel (0.01125, 2.88, 1.0) leaves it and the class counts 1 pixel instead of 2"
  },
  {
   "id": "test_47b_gamut_chart_is_valid_and_its_absolute_value_is_not",
   "level": "L1",
   "mutant": "require only the inside class in chart_valid: the absolute value of the chart, which has no negative component, is reported valid instead of invalid"
  },
  {
   "id": "test_47b_range_policy_clips_both_sides",
   "level": "L1",
   "mutant": "clip to [0, hi] in range_policy: the predicted value of -1 is 0 instead of 0.01125"
  },
  {
   "id": "test_47b_coherence_is_zero_on_the_display_model",
   "level": "L1",
   "mutant": "evaluate C2 over every component: the component 1.5 contributes 255 - 241 codes and c2_codes is 14 instead of 0"
  },
  {
   "id": "test_47b_coherence_counts_differing_scene_referred_pixels",
   "level": "L1",
   "mutant": "count the pixels in which the two PNG arrays differ in place of the two linear captures: with one changed float c1_count is 64 instead of 1 (rows 4, 5, 10 and 11 of S hold 1.5 or 4, whose SDR and EDR codes differ, 4 rows of 16 pixels)"
  },
  {
   "id": "test_47b_coherence_reports_edr_darker",
   "level": "L1",
   "mutant": "compute C3 as png_edr - png_sdr: c3_darker is 14 instead of 2"
  },
  {
   "id": "test_47b_coherence_needs_members_on_both_sides_of_one",
   "level": "L1",
   "mutant": "skip the two member counts in valid: an image whose every component is 0.5 is reported valid instead of invalid"
  },
  {
   "id": "test_47b_committed_tables_are_what_the_reference_writes",
   "level": "L1",
   "mutant": "commit f17_look17.cube written with --size 33: the file has 35941 lines instead of 4917"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
Everything the grading gates need besides the engine fixtures exists as data and as formulas: the identity and the two look
tables as committed `.cube` files, the four value classes of the gamut chart computed from a capture, the predicted result
of the range policy, and the three measures by which "SDR and EDR are coherent" is judged.

## Contracts
The synthetic fixture is `--post-fixture gamut-chart` of tickets 08a and 08b (mirrored in Python by ticket 08d): 16 columns
`v = 0.18 · 2^(c − 7)` (c = 0 … 15) by 8 rows of directions, the last one `(1, −0.25, −0.125)` outside the sRGB gamut. The
rendered scene is `--post-scene grade-rig` of ticket 47. This ticket adds no engine file.
All images are numpy arrays of shape (height, width, 3), `image[y, x]`, origin top-left. `S21` is the linear capture of
signal `post-input`, `S28` of signal `post-display`: pre-exposed scene-referred radiance, no unit, 0.18 = middle grey, read
as float32 from an RGBA16Float image (D18). `P` is a PNG capture: 8-bit sRGB codes 0 … 255.

**`tools/f17_grade_rig.py`** (numpy at module level; the evaluators of ticket 48 import the module inside their function).
It imports numpy only, no sibling module, so it has no `sys.path` line. `bounds` returns two Python floats; `classes`,
`outside`, `chart_valid` and `range_policy` first convert their image with `numpy.asarray(s21, dtype=numpy.float64)`, so the
bounds compare exactly and `range_policy` returns float64 of the input shape. A float32 comparison would move the
boundary pixels: `python3 -I -c "import struct; f=lambda v:struct.unpack('f',struct.pack('f',v))[0]; print(f(0.01125)==0.01125, f(2.88)>2.88, 0.18*2**-4==0.01125, 0.18*2**4==2.88)"`
→ `False True True True` (float32 2.88 is above `hi`; in float64 the literals equal `lo` and `hi`).
- `GREY = 0.18`. `bounds(ev_min, ev_max) -> (lo, hi)` with `lo = GREY · 2^ev_min`, `hi = GREY · 2^ev_max` (radiance;
  `ev_min`, `ev_max` in stops about `GREY`). Every gate of ticket 48 runs with stops inside [−21, 18], where the exponent
  clamp of ticket 42 (`POST_GRADE_EXP_MIN`, `POST_GRADE_EXP_MAX`, D11 as amended 2026-12-17) changes nothing, so `bounds`
  does not model it; a caller passing stops outside that range is outside this module's contract.
- `classes(s21, ev_min, ev_max) -> dict` of boolean arrays: `'negative'`: component `< −2 · lo`; `'below'`: `0 ≤ component
  < lo`; `'above'`: component `> hi` (the three of shape (H, W, 3)); `'inside'`: pixel whose three components are in
  `[lo, hi]`, bounds included (shape (H, W)). A component in `[−2 · lo, 0)` is in no class: the `grade-abs` corruption changes
  it by less than the floor.
- `outside(s21, ev_min, ev_max)`: boolean (H, W, 3), component `< lo` or `> hi` (negative components included).
- `chart_valid(s21, ev_min, ev_max, minimum=64) -> (bool, counts)`: `counts` is a dict with the number of true entries of
  the four classes; valid when each is at least `minimum` (an 8×8 block). A capture of anything but the gamut chart is
  refused here.
- `range_policy(s21, ev_min, ev_max) = clip(s21, lo, hi)`, per component: **the policy of D11 for values the shaper cannot
  represent** — a component below the floor, negative ones included, leaves the grade as the floor `lo`; a component above
  the ceiling leaves it as `hi`; through an identity table a component inside `[lo, hi]` is unchanged.
- `coherence(s28_sdr, s28_edr, png_sdr, png_edr) -> dict` (the PNG arrays as integers) with exactly the seven keys
  `c1_count`, `c2_members`, `c2_codes`, `c3_members`, `c3_darker`, `codes` (Python ints) and `valid` (bool); `low` below is
  a local mask, not a key:
  - `c1_count` = number of pixels in which any component of `s28_sdr` and `s28_edr` differs (pixels);
  - `low` = the components with `s28_sdr ≤ 1`, `c2_members` = their number, `c2_codes` = `max over low of |png_edr −
    png_sdr|` (0 when `low` is empty) (8-bit codes);
  - `c3_members` = number of components with `s28_sdr > 1`, `c3_darker` = `max over all components of (png_sdr −
    png_edr)` (8-bit codes; negative when EDR is brighter everywhere);
  - `codes` = `max(c2_codes, c3_darker, 0)`;
  - `valid` = `c2_members ≥ 64 and c3_members ≥ 64`.
  The function compares nothing with a threshold: the evaluators of ticket 48 do (gate GRD-4: `c1_count` against 0 pixels;
  gate GRD-5: `codes` against the threshold of the rehearsal record GRD-5 of ticket 40).

**"Coherent", as formulas.** For one argv run once with `--output sdr` and once with `--output edr`:
- **C1** `#{p : S28_sdr(p) ≠ S28_edr(p)} = 0` — the graded scene-referred image does not depend on the output mode (the
  operators act before the tone curve). Gate GRD-4.
- **C2** `max over (p, c) with S28(p, c) ≤ 1 of |P_edr(p, c) − P_sdr(p, c)|` [8-bit codes] — below the knee the EDR curve
  is the SDR curve (first anchor: the highlight term is `max(color − 1, 0)`).
- **C3** `max over (p, c) of (P_sdr(p, c) − P_edr(p, c))` [8-bit codes] — EDR is never darker than SDR; the PNG of an EDR
  frame is the displayed value clipped to [0, 1] (second anchor). Gate GRD-5 bounds `max(C2, C3)` by one threshold.
- **Validity** at least 64 components on each side of 1 in `S28`; and, for the EDR leg, `rendering.edr == true` in its
  report (checked by the evaluator of ticket 48; third anchor).

Counts of the gamut chart at 1280×720 after half rounding (components below −0.0225, components in [0, 0.01125), components
above 2.88, pixels inside [0.01125, 2.88], pixels inside the default range, components ≤ 1, components > 1):
`136800 1245600 482400 100800 230400 2181600 583200`, computed by
`python3 -c "import struct; f=lambda v:struct.unpack('f',struct.pack('f',v))[0]; h=lambda v:struct.unpack('<e',struct.pack('<e',v))[0]; v=lambda c:f(f(f(0.18)*float(1<<c))/128.0); D=[(1,1,1),(1,0,0),(0,1,0),(0,0,1),(0,1,1),(1,0,1),(1,0.5,0.25),(1,-0.25,-0.125)]; W,H=1280,720; lo,hi=0.18*2**-4,0.18*2**4; C={(c,r):[h(f(v(c)*k)) for k in D[r]] for c in range(16) for r in range(8)}; n=80*90; print(n*sum(q<-2*lo for p in C.values() for q in p), n*sum(0<=q<lo for p in C.values() for q in p), n*sum(q>hi for p in C.values() for q in p), n*sum(all(lo<=q<=hi for q in p) for p in C.values()), n*sum(all(4.39453125e-05<=q<=737.28 for q in p) for p in C.values()), n*sum(q<=1.0 for p in C.values() for q in p), n*sum(q>1.0 for p in C.values() for q in p))"`.
The tests assert "at least 64" and the first four counts on `half(fixture('gamut-chart', 1280, 720)["color"])`.

**The three tables.** `tools/testdata/f17_identity33.cube`, `tools/testdata/f17_look33.cube` and
`tools/testdata/f17_look17.cube` are the files written by
`{NPY} tools/f17_reference_grade.py write-cube --kind identity --size 33 --out tools/testdata/f17_identity33.cube`, the same
with `--kind look --size 33` and `f17_look33.cube`, and with `--kind look --size 17` and `f17_look17.cube` (ticket 40),
committed unchanged. Each has four header lines and N³ table lines
(`python3 -c "print(33**3, 33**3+4, 17**3, 17**3+4)"` → `35937 35941 4913 4917`). 33 per axis is the usual size of a look
(D11); the 17-per-axis look is the table of the two SDR/EDR gates, whose control `lut-shift` is twice as large at 17 as at
33 (ticket 40 states the command). The runner keys of ticket 48 pass these paths to `--grade-lut`. A 65-per-axis table is
not committed: `python3 -c "print(65**3)"` → `274625` lines of text; size 65 is covered by the rehearsal of ticket 40 and
by the parser tests of ticket 41, and on the device only if ticket 95 generates the file in its battery (reported in the
resolution note).

**Literals of the tests** (each computed by the command quoted):
- bounds: `python3 -c "print(0.18*2**-4, 0.18*2**4, 0.18*2**-12, 0.18*2**12, 0.18*2**-5, 2*0.18*2**-4)"` →
  `0.01125 2.88 4.39453125e-05 737.28 0.005625 0.0225`.
- the typed image of four pixels `(−0.05, 0.005, 3.0)`, `(0.5, 0.5, 0.5)`, `(−0.01, 0.0, 2.88)`, `(0.01125, 2.88, 1.0)` at
  (−4, 4): negative 1, below 2, above 1, inside 2 (1 with exclusive bounds), outside 5 —
  `python3 -c "P=[(-0.05,0.005,3.0),(0.5,0.5,0.5),(-0.01,0.0,2.88),(0.01125,2.88,1.0)]; lo,hi=0.18*2**-4,0.18*2**4; print(sum(q<-2*lo for p in P for q in p), sum(0<=q<lo for p in P for q in p), sum(q>hi for p in P for q in p), sum(all(lo<=q<=hi for q in p) for p in P), sum(all(lo<q<hi for q in p) for p in P), sum(q<lo or q>hi for p in P for q in p))"`
  → `1 2 1 2 1 5`.
- display model of ticket 40 for the values 0, 0.18, 0.5, 1, 1.5, 4: SDR codes `0, 141, 206, 232, 241, 252`, EDR codes at
  headroom 2 after the clip `0, 141, 206, 232, 255, 255` —
  `python3 -c "import math; aces=lambda x:min(max((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0),1.0); tm=lambda x,H:min(max(aces(max(x,0.0))+((H-1.0)*max(x-1.0,0.0)/(max(x-1.0,0.0)+H) if H>1.0 else 0.0),0.0),H); s8=lambda d:int(math.floor(255.0*((lambda d:12.92*d if d<=0.0031308 else 1.055*d**(1/2.4)-0.055)(min(max(d,0.0),1.0)))+0.5)); print([(x, s8(tm(x,1.0)), s8(min(tm(x,2.0),1.0))) for x in (0.0,0.18,0.5,1.0,1.5,4.0)])"`
  → `[(0.0, 0, 0), (0.18, 141, 141), (0.5, 206, 206), (1.0, 232, 232), (1.5, 241, 255), (4.0, 252, 255)]`.
  With the measure C2 taken over every component the value 1.5 contributes `255 − 241 = 14` codes; with C3 computed as
  `png_edr − png_sdr` the same component gives 14.

**Test script.** `tools/test_f17_grade_rig.py` uses the stricter runner of the R13 amendment (`conventions.md`, the
runner of merged tickets 20, 30 and 40, `tools/test_f17_reference_grade.py` `main`). Before its imports of
`f17_grade_rig`, `f17_fixtures` and `f17_reference_grade` it runs `sys.path.insert(0, str(Path(__file__).resolve().parent))`
(rule R13: `python3 -I` adds no script folder). It calls every function named `test_47b_*` in file order, each inside
`try`: an `AssertionError` prints `FAIL <name>: <reason>`, any other exception prints `BROKEN <name>: <ExceptionName>:
<message>`; the last line is `OK` (exit 0) or `FAILED <n>` (exit 1), `n` counting the FAIL and the BROKEN lines. A BROKEN
line in any run stops the step (a test or a stub is wrong; it is never a red). Every test asserts on the type or shape of
what the module returned first, then on the numbers. The table test resolves the committed files as
`Path(__file__).resolve().parent / "testdata" / <name>` (ctest runs the script from the build folder, not from the
repository root) and asserts `is_file()` on each before reading it, so a missing file is a FAIL, not a BROKEN.

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `tools/f17_grade_rig.py` with every function of Contracts as a stub that never raises: `bounds` returns
  `(0.0, 0.0)`; `classes` returns the four keys with all-false arrays of the documented shapes; `outside` an all-false
  array; `chart_valid` returns `(False, {four zero counts})`; `range_policy` returns `numpy.zeros_like(s21)`; `coherence`
  returns the seven keys of Contracts, the six counts `0` and `valid` `False` (every stub returns these well-shaped values,
  so each red test fails by assertion). Write `tools/test_f17_grade_rig.py` with the nine tests:
  `test_47b_bounds_literals`; `test_47b_classes_of_a_typed_image` (the four pixels of the literal as
  `numpy.array([[...]], dtype=numpy.float64)`, shape (1, 4, 3): the class counts of the literal and 5 true entries of
  `outside`);
  `test_47b_gamut_chart_is_valid_and_its_absolute_value_is_not` (image = `half(fixture('gamut-chart', 1280,
  720)["color"])` at (−4, 4): valid, the four counts of Contracts; `abs` of the same image: not valid,
  `counts['negative'] == 0`); `test_47b_range_policy_clips_both_sides` (input float64 of shape (1, 4, 3), pixel x holding
  the x-th of −1, 0.005, 0.18, 100 in its three components; at (−4, 4) the result has shape (1, 4, 3), dtype float64, and
  each channel equals 0.01125, 0.01125, 0.18, 2.88 exactly); the four coherence tests, whose image `S` is 16×16 pixels with the three
  components, by row, 0, 0.18, 0.5, 1, 1.5, 4 repeated (576 components at most 1 and 192 above:
  `python3 -c "r=[0,0.18,0.5,1,1.5,4]; v=[r[y%6] for y in range(16)]; print(sum(x<=1 for x in v)*48, sum(x>1 for x in v)*48)"`
  → `576 192`), `png_sdr = srgb8(tone_map(S, 1))` and `png_edr = srgb8(numpy.clip(tone_map(S, 2), 0, 1))` with the functions of
  ticket 40 (`S` float64): `is_zero_on_the_display_model` (`valid`, `c1_count == 0`, `c2_codes == 0`, `c3_darker ≤ 0`, `codes == 0`,
  `c2_members == 576`, `c3_members == 192`); `counts_differing_scene_referred_pixels` (one float of `s28_edr` changed →
  `c1_count == 1`; the mutant that compares the PNGs counts `64`:
  `python3 -I -c "r=[0,0.18,0.5,1,1.5,4]; sdr={0:0,0.18:141,0.5:206,1:232,1.5:241,4:252}; edr={0:0,0.18:141,0.5:206,1:232,1.5:255,4:255}; rows=[y for y in range(16) if sdr[r[y%6]]!=edr[r[y%6]]]; print(rows, len(rows)*16)"`
  → `[4, 5, 10, 11] 64`, with the codes of the display-model literal above); `reports_edr_darker` (one component of `png_edr` with `S = 1.5` lowered to 239 → `c3_darker == 2`,
  `codes == 2`); `needs_members_on_both_sides_of_one` (every component 0.5 → `c2_members == 768`, `c3_members == 0`,
  `valid` false); and `test_47b_committed_tables_are_what_the_reference_writes` (each of the three committed files
  exists, equals byte for byte the file `write_cube` of ticket 40 writes into a temporary folder for `identity_lut(33)`
  with title `identity 33`, `look_lut(33)` with title `look 33`, `look_lut(17)` with title `look 17`, and has 35941, 35941
  and 4917 lines). Write `tests/f17/47b.cmake` with the one line `f17_add_python(47b numpy tools/test_f17_grade_rig.py)`.
- **Red:** `{NPY} tools/test_f17_grade_rig.py` prints nine `FAIL` lines, no `BROKEN` line, and ends with `FAILED 9` (the first:
  `FAIL test_47b_bounds_literals:` with 0.0 where 0.01125 is expected; the last: the file
  `tools/testdata/f17_identity33.cube` does not exist).
- **Green:** after step 4.
- **Stop if:** the run prints a `BROKEN` line or ends with a traceback instead of `FAILED 9`; or `tools/f17_fixtures.py` or
  `tools/f17_reference_grade.py` cannot be imported (tickets 08d or 40 are not in the base).

### Step 2 — Classes and range policy
- **Do:** Replace the stubs of `bounds`, `classes`, `outside`, `chart_valid`, `range_policy`.
- **Green:** the run ends with `FAILED 5`, no `BROKEN` line (the four coherence tests and the table test remain).
- **Stop if:** a `BROKEN` line; or the four counts of the chart differ from Contracts (the fixture of ticket 08d or the chart of ticket 08a
  changed: report the counts, change neither).

### Step 3 — Coherence
- **Do:** Replace the stub of `coherence`.
- **Green:** the run ends with `FAILED 1`, no `BROKEN` line (the table test remains).
- **Stop if:** a `BROKEN` line; or the display model of ticket 40 gives other codes than the literal list of Contracts for the six values.

### Step 4 — The three tables
- **Do:** Run the three `write-cube` commands of Contracts and commit the files.
- **Green:** the run prints `OK` (9 tests), no `BROKEN` line; ctest `f17_47b_python` passes
  (`ctest --test-dir build/f16-writer -R "^f17_47b_python$"`, the form of `conventions.md` "Commands in tickets"; the glob
  of `tests/CMakeLists.txt` over `tests/f17/*.cmake` has `CONFIGURE_DEPENDS`, so build that folder first and the new file
  is registered).
- **Stop if:** a `BROKEN` line; or two runs of `write-cube --kind look` give different bytes (the writer is not deterministic: report the first
  differing line).

## Done when
`{NPY} tools/test_f17_grade_rig.py` → `OK`, 9 tests; ctest `f17_47b_python` passes
(`ctest --test-dir build/f16-writer -R "^f17_47b_python$"`); the three tables are committed (writer,
L1). Nothing in this ticket runs on the device.

## Out of scope
The engine fixture and its pass (tickets 08a, 08b). The scene `grade-rig` (ticket 47). The model of the operators and the
rehearsal records (tickets 40, 40b). The evaluators that read captures and reports, and the keys (ticket 48). The gates
(tickets 49, 49b). Whether an offscreen EDR run reports a headroom above 1 (measured by gate GRD-5, ticket 49). A
65-per-axis table on the device.

## Cold-read answer key
- Files touched: the six files of `owns`.
- First red test: `test_47b_bounds_literals`; it runs and fails by value because the stub of `bounds` returns (0.0, 0.0)
  (the red run prints nine `FAIL` lines, no `BROKEN` line, and ends with `FAILED 9`).
- Runner: the stricter runner of the R13 amendment (only `AssertionError` is FAIL, any other exception is `BROKEN` and a
  stop); `sys.path.insert(0, str(Path(__file__).resolve().parent))` in the test script, none in the module (numpy only).
- Command that proves the ticket is written: `{NPY} tools/test_f17_grade_rig.py` printing `OK` (9 tests); the ctest is
  `f17_47b_python`.
- What "coherent" measures: C1 the number of pixels in which the two `post-display` captures differ; C2 the largest code
  difference over components at most 1; C3 the largest amount by which the SDR code exceeds the EDR code; with at least 64
  components on each side of 1.
- What the range policy predicts: `clip(S21, lo, hi)` per component.
- Stops: a `BROKEN` line or a traceback in any run; a module of tickets 08d or 40 missing; the chart counts differ; the display-model
  codes differ; `write-cube` is not deterministic.
