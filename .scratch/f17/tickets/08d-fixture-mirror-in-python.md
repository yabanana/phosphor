```json plan-ticket
{
 "id": "08d",
 "title": "Reference: tools/f17_fixtures.py, the one numpy mirror of the --post-fixture generators",
 "epic": "F17.0",
 "kind": "reference",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its Python test becomes the ctest f17_08d_python through the helper f17_add_python(... numpy ...) that 02 adds"
  },
  {
   "id": "08a",
   "why": "it exports the literal sample points (tests/f17/08a_fixture_points.json) that tie this mirror to the C++/MSL header; its section A is the definition both implementations follow"
  }
 ],
 "needs": [],
 "decisions": [],
 "lane": "foundation",
 "owns": [
  "tools/f17_fixtures.py",
  "tools/test_f17_fixtures.py",
  "tests/f17/08d.cmake"
 ],
 "anchors": [
  {
   "file": "tests/CMakeLists.txt",
   "find": "        COMMAND ${UV_EXECUTABLE} run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I -c \"import mitsuba, numpy\"",
   "why": "the numpy interpreter the test runs with ({NPY}); the helper of ticket 02 uses this line"
  }
 ],
 "tests": [
  {
   "id": "test_08d_arrays_are_float32_top_row_first",
   "level": "L1",
   "mutant": "build the arrays with shape (width, height, 3): for edge at 8x4 the colour shape is (8, 4, 3) instead of (4, 8, 3)"
  },
  {
   "id": "test_08d_impulse_is_one_pixel_at_the_centre",
   "level": "L1",
   "mutant": "light the column and the row of the centre: 2999 pixels of the 1920x1080 image are not black instead of 1"
  },
  {
   "id": "test_08d_edge_splits_at_three_quarters",
   "level": "L1",
   "mutant": "split at width // 2: pixel (1000, 0) of the 1920x1080 image is 4.0 instead of 0.25"
  },
  {
   "id": "test_08d_focus_chart_cells_and_distances",
   "level": "L1",
   "mutant": "give cell (2, 1) the distance 3 of its neighbours: distance[810, 1200] of the 1920x1080 chart is 3.0 instead of 2.0"
  },
  {
   "id": "test_08d_motion_bars_colour_and_motion",
   "level": "L1",
   "mutant": "use vertical bars in both halves: pixel (500, 576) of the 1920x1080 image is 0.125 instead of 4.0"
  },
  {
   "id": "test_08d_gamut_chart_three_points_have_their_literals",
   "level": "L1",
   "mutant": "use (1, 0.25, 0.125) as the direction of the last row: pixel (0, 630) of the 1280x720 image is (0.0014062500558793545, 0.0003515625139698386, 0.0001757812569849193), positive where the test expects the two negative literals"
  },
  {
   "id": "test_08d_impulse_sweep_has_64_impulses_with_exact_energy",
   "level": "L1",
   "mutant": "put the whole impulse on the left pixel (no bilinear split): pixel (774, 140) of the 1280x720 image is 0 instead of (640, 320, 160)"
  },
  {
   "id": "test_08d_unknown_name_and_none_are_refused",
   "level": "L1",
   "mutant": "return a black image for an unknown name: fixture('impulse-swep', 64, 64) returns arrays instead of raising ValueError"
  },
  {
   "id": "test_08d_exported_points_of_08a_match",
   "level": "L1",
   "mutant": "evaluate the motion-bars colour at (x + 1, y): the exported point (15, 0) of 1920x1080 reads 0.125 instead of 4.0"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
`tools/f17_fixtures.py` builds, with numpy and without reading any C++ or MSL file, the colour, depth and motion images of
every `--post-fixture` name, and agrees with the engine's generators at the literal sample points ticket 08a exports.

## Contracts

**Why one mirror (conventions rules R4 and R6; open items M8, E2, G9).** The reference tickets 10, 20, 30 and 40 and the
chain gate CHN-10 (ticket 09f) need the fixture images on the CPU. Round 0 had each of them re-implement the fixtures. This
module is the only Python implementation: they import `fixture` and define none. It is independent of the header of ticket
08a (`src/renderer/post/post_fixtures.h`): it shares no code with it and does not parse it. The two implementations are tied
by data: the same literal points are asserted by the doctest of ticket 08a and by `test_08d_exported_points_of_08a_match`.

**Interface (rule R6, literally).** `fixture(name, width, height) -> dict` for every name of `FIXTURES =
("impulse", "edge", "focus-chart", "motion-bars", "gamut-chart", "impulse-sweep")`. The dict holds numpy `float32` arrays,
top row first (row index = y, column index = x): `color` (H, W, 3), `depth` (H, W), `motion` (H, W, 2), and additionally
`distance` (H, W), the camera distance in metres with 0 for infinity. `depth = NEAR_PLANE / distance` where `distance > 0`,
else 0, computed as a float32 division, `numpy.float32(NEAR_PLANE) / distance` with `distance` already a float32 array (the
order of the literal `f(f(0.05)/f(6.0))` below; for the table distances a float64 division cast to float32 gives the same
values: `uv run --offline --no-project --with numpy python -I -c "import numpy as np; print([bool(np.float32(0.05)/np.float32(d) == np.float32(0.05/d)) for d in (6.0, 3.0, 2.0, 1.5)])"`
→ `[True, True, True, True]`), with the module constant `NEAR_PLANE = 0.05` (metres; the near plane the fixtures of ticket
08a state their depth literals for). All arrays of one call have the size given. The engine evaluates the colour on the
OUTPUT size and distance, depth and motion on the RENDER size: a caller whose two sizes differ calls `fixture` twice and
takes `color` from the output-size call and the other arrays from the render-size call. `ValueError` for `"none"`, for an
unknown name (`unknown fixture <name>`) and for a width or height below 1. `motion` is current → previous in render pixels,
+Y down. numpy is imported at module level; integer arithmetic below is Python floor division on non-negative integers,
which equals the truncating `u32` division of the header.

**Definitions** (`grey(v)` = (v, v, v); `x`, `y` integer pixel indices, origin top-left; `W`, `H` = width, height):

| name | colour | distance (m) | motion |
|---|---|---|---|
| `impulse` | (1024, 512, 256) at `x == W // 2 and y == H // 2`, else 0 | 6 | (0, 0) |
| `edge` | `grey(0.25)` where `x < (3 * W) // 4`, else `grey(4)` | 6 | (0, 0) |
| `motion-bars` | rows `y < H // 2`: `grey(4)` where `((x // 16) & 3) == 0`, else `grey(0.125)`; other rows: `grey(4)` where `((y // 16) & 3) == 0`, else `grey(0.125)` | 6 | (24, 8) |
| `gamut-chart` | `c = (x * 16) // W`, `r = (y * 8) // H`, `v = float32(0.18) * float32(2 ** c) / float32(128)`; colour = `v` times the direction of row `r`: (1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 0.5, 0.25), (1, −0.25, −0.125), each product in float32 | 6 | (0, 0) |
| `focus-chart` | the cell table below | per cell | (0, 0) |
| `impulse-sweep` | the sweep below | 6 | (0, 0) |

`focus-chart`: cell `c = (x * 4) // W`, `r = (y * 2) // H`; cell origin `x0 = (c * W + 3) // 4`, `y0 = (r * H + 1) // 2`.

| cell (c, r) | distance | colour |
|---|---|---|
| (0, 0) | 6 | `grey(256)` at `x == x0 + W // 8 and y == y0 + H // 4`, else 0 |
| (1, 0) | 3 | (2, 0, 0) |
| (2, 0) | 6 | (0, 2, 0) |
| (3, 0) | 0 (infinity) | `grey(1)` where `((x // 16 + y // 16) & 1) == 0`, else `grey(0.125)` |
| (0, 1) | 1.5 | `grey(2)` where `((x // 4) & 1) == 0`, else `grey(0.125)` |
| (1, 1) | 3 | `grey(0.5)` |
| (2, 1) | 2 | `grey(2)` where `((x // 8 + y // 8) & 1) == 0`, else `grey(0.125)` |
| (3, 1) | 3 | `grey(1)` where `((x // 2 + y // 2) & 1) == 0`, else `grey(0.25)` |

`impulse-sweep` (rule R3: "64 impulses at sub-pixel offsets in one frame"; open item B1: "at i/8 px, 88 px apart"). **This
definition is identical to section A of ticket 08a (which owns it: conventions rule R7; compared row by row in review
08d-r1, with the literals `332 52 773 140 955 668 384 640 128 896 65536 120`). If section A of ticket 08a, as merged,
differs, 08a wins and this table is corrected before any code is written (step 1 stops).** Impulse `i` (0 … 63) has row `r = i // 8` and column `c = i % 8` of an 8 × 8 grid with a pitch of 88 pixels and
origin `ox = W // 2 − 308`, `oy = H // 2 − 308`. Its continuous centre is `(ox + 88 c + 0.5 + i / 8, oy + 88 r + 0.5)`:
the offset `i / 8` pixel is the whole shift `r` plus the fraction `c / 8`. It is written with bilinear weights along x:
pixel `(ox + 88 c + r, oy + 88 r)` gets (1024, 512, 256) · `(1 − c / 8)` and pixel `(ox + 88 c + r + 1, oy + 88 r)` gets
(1024, 512, 256) · `(c / 8)`; every other pixel is 0. A pixel outside the image is dropped. All weights are multiples of
1/8, so every value is exact in float32 and in half precision, and the red sum of an image that holds all impulses is
`64 · 1024`. The 64 positions cover the 8-pixel period of a three-level pyramid in steps of 1/8 pixel (88 is a multiple
of 8). The impulses of one row share the shift `r`, so their lit pixels are at least 87 columns apart, and two rows are 88
pixels apart: every impulse keeps a clear window of radius 42 around its one or two pixels (86 columns wide), which is what
ticket 10 asks of it (`python3 -c "print(88-1, 2*42+2)"` → `87 86`).

**Literals of the tests** (each printed by the command quoted; none is computed by the module under test):
- `python3 -c "W,H=1280,720; ox,oy=W//2-308,H//2-308; print(ox, oy, ox+88*5+1, oy+88, ox+88*7+7, oy+88*7, 1024*0.375, 1024*0.625, 1024*0.125, 1024*0.875, 64*1024, 8+56*2)"`
  → `332 52 773 140 955 668 384.0 640.0 128.0 896.0 65536 120`: at 1280 × 720 impulse 0 is the single pixel (332, 52) =
  (1024, 512, 256); impulse 13 (`r` 1, `c` 5) is (773, 140) = (384, 192, 96) and (774, 140) = (640, 320, 160); impulse 63
  is (955, 668) = (128, 64, 32) and (956, 668) = (896, 448, 224); the red sum is 65536; 120 pixels are not black (8 impulses
  with `c` = 0 light one pixel, 56 light two).
- `python3 -c "print(1920//2, 1080//2, (3*1920)//4, [(c*1920+3)//4 for c in range(4)], [(r*1080+1)//2 for r in range(2)], 1920//8, 1080//4)"`
  → `960 540 1440 [0, 480, 960, 1440] [0, 540] 240 270`: the impulse pixel, the edge column, the first columns and rows
  of the cells and the far point (240, 270) = `grey(256)` at 1920 × 1080. The cell test reads, at 1920 × 1080: colour
  (2, 0, 0) at (480, 0) and (959, 539); (0, 2, 0) at (960, 0); `grey(0.5)` at (480, 540); the distances 6, 3, 6, 0, 1.5,
  3, 2, 3 at the pixels (240, 270), (720, 270), (1200, 270), (1680, 270), (240, 810), (720, 810), (1200, 810),
  (1680, 810); and the depth 0 at (1680, 270) (infinity).
- `python3 -c "import struct; f=lambda v: struct.unpack('<f', struct.pack('<f', v))[0]; print(f(0.18), f(f(0.18)*2**-7), f(f(0.18)*2**8), f(f(0.18)*2**-7*-0.25), f(f(0.18)*2**-7*-0.125), f(f(0.05)/f(6.0)))"`
  → `0.18000000715255737 0.0014062500558793545 46.08000183105469 -0.0003515625139698386 -0.0001757812569849193 0.008333333767950535`:
  gamut-chart at 1280 × 720: pixel (560, 0) = `grey(0.18000000715255737)`; pixel (1279, 90) = (46.08000183105469, 0, 0);
  pixel (0, 630) = (0.0014062500558793545, −0.0003515625139698386, −0.0001757812569849193); and the depth of a point at
  6 m. They are compared with `==` after `float(...)` of the array element.
- motion-bars at 1920 × 1080 (from the table: 540 // 16 = 33, 33 & 3 = 1; 576 // 16 = 36, 36 & 3 = 0; 592 // 16 = 37):
  (0, 0) `grey(4)`, (16, 0) `grey(0.125)`, (64, 0) `grey(4)`, (0, 540) `grey(0.125)`, (500, 576) `grey(4)`, (500, 592)
  `grey(0.125)`; motion (24, 8) and depth 0.008333333767950535 at every pixel.
- impulse mutant count: `python3 -c "W,H=1920,1080; print(W+H-1)"` → `2999`.

**The tie to ticket 08a.** Ticket 08a exports `tests/f17/08a_fixture_points.json` (a path relative to the repository
root; the test resolves it from its own location, `pathlib.Path(__file__).resolve().parents[1] / "tests" / "f17" /
"08a_fixture_points.json"`, because ctest starts it with the build folder as the working directory):
`{"points": [{"fixture": "<name>", "width": W, "height": H, "x": X, "y": Y, "color": [r, g, b], "distance": d,
"motion": [mx, my]}, ...]}`, the points its own doctest asserts against the C++ header (values in their shortest exact decimal form, the three inexact
gamut values with 9 significant digits: ticket 08a, section C). `test_08d_exported_points_of_08a_match` reads that file and, for every point, calls
`fixture(name, W, H)` and compares `color[Y, X]`, `distance[Y, X]` and `motion[Y, X]`: a value whose literal is 0 must be
exactly 0, any other must satisfy `abs(value − literal) <= 1e-6 · abs(literal)`. It fails when the file has fewer than one
point per name of `FIXTURES`. It asserts no total count.

**Test script.** `tools/test_f17_fixtures.py` follows conventions rule R13 literally: a plain script that inserts its own
folder with `sys.path.insert(0, str(Path(__file__).resolve().parent))` before `import f17_fixtures` (`python -I` does not
add it), calls the nine `test_08d_*` functions in file order, each inside `try: … except Exception as e:` (an exception
counts as a failing test with the reason `<ExceptionName>: <message>`), prints one line `FAIL <name>: <reason>` per failing
test and a last line `OK` (exit 0) or `FAILED <n>` (exit 1). `{NPY}` is the interpreter line of conventions "Commands in
tickets"; this script needs numpy and no mitsuba, so rule R13 also allows `uv run --offline --no-project --with numpy python
-I tools/test_f17_fixtures.py` by hand, and its ctest uses `{NPY}` through `f17_add_python(08d numpy ...)`.

## Steps
### Step 1 — Stub and tests
- **Do:** Read section A of ticket 08a as merged and compare its fixture table with the tables above, row by row. Then
  write `tools/f17_fixtures.py` as a stub: `FIXTURES` as in Contracts, `NEAR_PLANE = 0.05`, and `fixture(name, width,
  height)` returning, for ANY name, zero arrays of the shapes `(width, height, 3)`, `(width, height)` and
  `(width, height, 2)` of dtype `float64` (wrong on purpose: the shape test then fails by value). Write
  `tools/test_f17_fixtures.py` with the nine tests of the JSON block and the literals of Contracts. Register it in
  `tests/f17/08d.cmake` with `f17_add_python(08d numpy tools/test_f17_fixtures.py)` (ctest `f17_08d_python`).
- **Red:** `{NPY} tools/test_f17_fixtures.py` ends with `FAILED 9` (rule R13: a test that raises counts as failing): the
  shapes are transposed, every colour and motion literal meets a zero, no `ValueError` is raised, and the exported-points
  test either differs at a point with a non-zero literal or raises `IndexError` at a point whose `x` is not below its
  height (the stub's arrays are (W, H, …)); the edge, focus-chart and gamut-chart tests may likewise raise `IndexError`
  before comparing a value. Each of the nine fails either way (`python3 -I -c "import json; p=json.load(open('tests/f17/08a_fixture_points.json'))['points']; print(len(p), sum(1 for q in p if q['x']>=q['height'] or q['y']>=q['width']))"`
  → `33 13`: points of the file, and those out of range for the stub).
- **Green:** after steps 2 and 3.
- **Stop if:** a row of section A of ticket 08a differs from the tables of Contracts, or ticket 08a defines `impulse-sweep`
  otherwise than above (report the two definitions; the ticket text is corrected first); or the file
  `tests/f17/08a_fixture_points.json` does not exist (ticket 08a then exports its points in another form: report it).

### Step 2 — The five fixtures of round 0
- **Do:** Write `impulse`, `edge`, `focus-chart`, `motion-bars` and `gamut-chart` with numpy index arrays
  (`numpy.arange` broadcast over rows and columns; no Python loop over pixels), the `distance`, `depth` and `motion`
  arrays, and the refusals. `impulse-sweep` keeps a black body in this step: float32 zero arrays of the Contracts shapes
  for `color`, `depth` and `motion`, `distance` filled with 6 (it is not refused: the refusals are `"none"`, unknown names
  and sizes below 1).
- **Green:** every test passes except the sweep test and the exported-points test (`FAILED 2`: the file of ticket 08a,
  section C, holds seven `impulse-sweep` points, and the first, (332, 52) of 1280 × 720 with literal (1024, 512, 256), fails
  while the sweep returns black; the stop of step 1 covers a file that differs from section C). The time of
  `fixture("gamut-chart", 1920, 1080)` is a manual check by the writer, not an assertion of the test file (a timer flakes on
  a loaded machine): from the worktree root, `{NPY} -c "import sys, time; sys.path.insert(0, 'tools'); import f17_fixtures; t = time.perf_counter(); f17_fixtures.fixture('gamut-chart', 1920, 1080); print(time.perf_counter() - t < 1.0)"`
  prints `True`.
- **Stop if:** a literal of Contracts disagrees with the value the table gives by hand for the same pixel (the ticket
  contradicts itself: report the pixel, do not pick one).

### Step 3 — The sweep
- **Do:** Write `impulse-sweep` as in Contracts.
- **Green:** `{NPY} tools/test_f17_fixtures.py` prints `OK`. The sweep test also asserts, at 1280 × 720, for every pair of lit
  pixels (computed from the coordinates of the non-zero pixels of the image, not from the formula), the wording of test
  13 of ticket 08a: either the two have the same `y` and their `x` differ by exactly 1 (the two pixels of one impulse),
  or their `x` differ by at least 87, or their `y` differ by at least 88. A pair of different rows may be one column
  apart (impulse 0 lights column 332, impulse 8 column 333): the three cases are alternatives, and 87 is the computed
  minimum of the column distance inside a row.
- **Stop if:** an exported sweep point of ticket 08a differs from the mirror (the two definitions differ: report both
  values and the point).

## Done when
ctest `f17_08d_python` passes (`{NPY} tools/test_f17_fixtures.py` → `OK`, 9 tests; writer, L1). Nothing runs on the device:
the device side of the same comparison is gate CHN-10 (tickets 08b and 09f).

## Out of scope
The C++/MSL generators and the exported points file (ticket 08a). The fixture pass and the option (tickets 08b, 03a). The
corruption `fixture-shift` (a device control: the mirror has no shifted variant; the evaluator of CHN-10 compares a shifted
capture with the unshifted mirror and must fail). Named scenes of `--post-scene` (rule R5, ticket 08c). Any metric on a
fixture (the reference tickets).

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `test_08d_arrays_are_float32_top_row_first`, failing by value against the stub (shape (8, 4, 3) and dtype
  float64 instead of (4, 8, 3) and float32); the script ends with `FAILED 9`, a test that raises `IndexError` against the
  stub counting as failing (rule R13).
- Command that proves the ticket is written: `{NPY} tools/test_f17_fixtures.py` printing `OK` (ctest `f17_08d_python`).
- Which size for which array: all arrays have the size passed; the caller passes the output size for `color` and the render
  size for `distance`, `depth`, `motion`.
- Stops: a table row that differs from ticket 08a; another sweep definition; no exported points file; a literal that
  contradicts the table; an exported sweep point that differs.
