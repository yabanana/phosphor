```json plan-ticket
{
 "id": "08a",
 "title": "Post fixtures: the six analytic chain inputs as functions shared by C++ and MSL, the kernel that writes them and the exported sample points",
 "epic": "F17.0",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "05",
   "why": "post_fixtures.h is written with the prelude (POST_FN, post_f2, post_f3) and its shader follows the include and namespace lines of shaders/post_common.metal"
  },
  {
   "id": "04",
   "why": "the kernel reads the sizes and the near plane from GPUPostChainParams of post_chain_layout.h"
  },
  {
   "id": "02",
   "why": "08a.cmake registers its test through the helper f17_add_doctest that ticket 02 adds"
  }
 ],
 "needs": [],
 "decisions": [
  "D15"
 ],
 "lane": "foundation",
 "owns": [
  "src/renderer/post/post_fixtures.h",
  "shaders/post_fixture.metal",
  "tests/f17/test_post_fixtures.cpp",
  "tests/f17/08a_fixture_points.json",
  "tests/f17/08a.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/gpu_types.h",
   "find": "#define PHOSPHOR_GPU_CONSTANT constant",
   "why": "the macro for a constant shared by C++ and MSL, used for the fixture ids and the flag"
  },
  {
   "file": "shaders/opaque_depth_copy.metal",
   "find": "kernel void opaque_depth_copy(",
   "why": "the shape of a compute kernel with a parameter block, write textures and a bounds guard"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::string readSource(const std::string& relative) {",
   "why": "how a doctest reads a shader file, and here also the points file, through PHOSPHOR_SOURCE_DIR"
  },
  {
   "file": "tests/test_f16_support_table.cpp",
   "find": "using Json = nlohmann::json;",
   "why": "the JSON parser the test target already links (#include <json.hpp>): the points file is parsed with it"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_pyramid",
   "why": "the existing ctest that compiles one shaders/*.metal file with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps, used for this ticket's MSL probe"
  }
 ],
 "tests": [
  {
   "id": "F17 08a: impulse is one pixel at the centre",
   "level": "L1",
   "mutant": "test x == width / 2 || y == height / 2: 2999 pixels of a 1920x1080 image are lit instead of 1"
  },
  {
   "id": "F17 08a: edge splits at three quarters of the width",
   "level": "L1",
   "mutant": "split at width / 2: pixel (960, 0) of a 1920-wide image is 4 instead of 0.25"
  },
  {
   "id": "F17 08a: focus-chart colours of the eight cells",
   "level": "L1",
   "mutant": "use stripes of period 16 (x / 8) in the near cell: pixel (4, 540) is 2 instead of 0.125"
  },
  {
   "id": "F17 08a: focus-chart distances and depths",
   "level": "L1",
   "mutant": "swap the distances of the cells (0, 1) and (2, 1): the depth at (0, 540) is 0.025 instead of 0.033333"
  },
  {
   "id": "F17 08a: motion-bars colour, constant motion and distance",
   "level": "L1",
   "mutant": "return (24, -8) from postFixtureMotion: the y component is -8 instead of 8"
  },
  {
   "id": "F17 08a: gamut-chart patches",
   "level": "L1",
   "mutant": "omit the division by 128: the neutral patch of column 7 is 23.04 instead of 0.18"
  },
  {
   "id": "F17 08a: gamut-chart holds the four value classes",
   "level": "L1",
   "mutant": "make the last row (1, 0.25, 0.125): the number of components below -0.0225 is 0 instead of at least 64"
  },
  {
   "id": "F17 08a: the shift flag moves the pattern one pixel to the left",
   "level": "L1",
   "mutant": "ignore POST_FIXTURE_FLAG_SHIFT: with the flag the lit pixel of impulse is (960, 540) instead of (959, 540)"
  },
  {
   "id": "F17 08a: an unknown fixture is black, at infinity and still",
   "level": "L1",
   "mutant": "let ids above 6 fall through to the gamut-chart: postFixtureColor(7, 0, 0, 1280, 720, 0) is (0.00140625, 0.00140625, 0.00140625) instead of 0"
  },
  {
   "id": "F17 08a: depth and motion are laid out on the size they are given",
   "level": "L1",
   "mutant": "lay the cells out on a fixed width of 1920: the distance at (320, 0) of a 1280-wide grid is 6 instead of 3"
  },
  {
   "id": "F17 08a: the kernel calls the three shared functions once each, on their sizes and bind indices",
   "level": "L1",
   "mutant": "write chain.nearPlane / 6.0f in the kernel instead of calling postFixtureDepth (nearPlane is a member of GPUPostChainParams, post_chain_layout.h; GPUPostFixtureParams has none): the count of 'postFixtureDepth(' is 0 instead of 1; or lay depth out on the output size (chain.outputWidth, chain.outputHeight in the postFixtureDepth call): the count of the render-size depth call is 0 instead of 1; or swap the bind indices of depth and motion: the count of 'texture2d<float, access::write> depth [[texture(1)]]' is 0 instead of 1"
  },
  {
   "id": "F17 08a: impulse-sweep holds 64 impulses with bilinear weights and exact energy",
   "level": "L1",
   "mutant": "put the whole impulse on the left pixel (no bilinear split): pixel (774, 140) of the 1280x720 image is 0 instead of (640, 320, 160)"
  },
  {
   "id": "F17 08a: the impulses of the sweep are at least 87 columns or 88 rows apart",
   "level": "L1",
   "mutant": "set POST_SWEEP_PITCH = 44 with POST_SWEEP_HALF unchanged: the REQUIRE 120 and the x and y ranges still pass, and the pair check fails: two lit pixels of different impulses in one row are 43 columns apart instead of at least 87"
  },
  {
   "id": "F17 08a: the exported sample points equal the functions",
   "level": "L1",
   "mutant": "evaluate the motion-bars colour at (x + 1, y): the exported point (15, 0) of 1920x1080 reads 0.125 instead of 4"
  },
  {
   "id": "f17_08a_msl_fixture",
   "level": "L0",
   "mutant": "declare the fixture ids outside namespace phosphor: the Metal compiler stops with an error that names u32"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
One header defines, for every pixel, the colour, the camera distance and the motion of six synthetic chain inputs; the same
functions run in the doctest and in the kernel that writes them, and a committed file of literal sample points ties the
Python mirror of ticket 08d to them, so that a reference and the engine agree on the input.

## Contracts
Decision D15 (two-tier references): the analytic fixtures are the inputs of the first tier. Rules R3, R4 and R7 of
`.scratch/f17/conventions.md` are applied literally: the sixth fixture `impulse-sweep` is defined here (open item B1), and
the literal sample points of every fixture are exported for ticket 08d. The fixture colour is the chain
input itself: **pre-exposed radiance with exposure 1** (it is not multiplied by the scene exposure, ticket 08b).

Conventions used (`conventions.md`): pixel `(x, y)` is the integer index, origin top-left, +Y down; depth `d = nearPlane /
distance`, 0 at infinity; motion is current → previous in **render** pixels, +Y down.

### A. `src/renderer/post/post_fixtures.h` (compiled as C++ and as MSL)
Includes `renderer/gpu_types.h` and `renderer/post/post_prelude.h`; everything below is inside `namespace phosphor { … }`
in BOTH languages (the namespace rule of ticket 05: the MSL `u32` exists only inside that namespace). Every
function is `POST_FN`. No program-scope array (shader validation corrupts constant-array reads): rows are selected with `if`.
All index arithmetic is on `u32` with truncating division, except the sweep, which uses `int` (its origin is negative on a
small grid).

```
PHOSPHOR_GPU_CONSTANT u32 POST_FIXTURE_NONE = 0, POST_FIXTURE_IMPULSE = 1, POST_FIXTURE_EDGE = 2,
                          POST_FIXTURE_FOCUS_CHART = 3, POST_FIXTURE_MOTION_BARS = 4, POST_FIXTURE_GAMUT_CHART = 5,
                          POST_FIXTURE_IMPULSE_SWEEP = 6;
PHOSPHOR_GPU_CONSTANT int POST_SWEEP_PITCH = 88, POST_SWEEP_HALF = 308;   // 8 x 8 impulses; 308 = 3.5 pitches
PHOSPHOR_GPU_CONSTANT u32 POST_FIXTURE_FLAG_SHIFT = 1u << 0;   // negative control "fixture-shift"
struct GPUPostFixtureParams { u32 fixture; u32 flags; u32 pad0; u32 pad1; };   // 16 bytes
PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostFixtureParams) == 16, "GPUPostFixtureParams layout");   // gpu_types.h: empty in MSL

post_f3 postFixtureRgb(float r, float g, float b);     // assigns the three members (valid in both languages)
post_f2 postFixtureXy(float x, float y);               // assigns the two members (valid in both languages)
float   postFixtureSweepWeight(u32 x, u32 y, u32 width, u32 height);   // 0 ... 1: the share of one impulse in this pixel
post_f3 postFixtureColor(u32 fixture, u32 x, u32 y, u32 width, u32 height, u32 flags);
float   postFixtureDistance(u32 fixture, u32 x, u32 y, u32 width, u32 height);     // metres; 0 means infinity
float   postFixtureDepth(u32 fixture, u32 x, u32 y, u32 width, u32 height, float nearPlane);
post_f2 postFixtureMotion(u32 fixture, u32 x, u32 y, u32 width, u32 height);
```
The ids equal the enumerators of `PostFixture` (ticket 03a); ticket 08b asserts it. `width`, `height` are the size of the grid
the caller writes: the **output** size for the colour, the **render** size for distance, depth and motion.

`postFixtureColor`: when `flags & POST_FIXTURE_FLAG_SHIFT` is not zero, `x` is first replaced by `x + 1`, and every formula
of the row uses the replaced value (the focus-chart cells and the gamut-chart columns move with the pattern). At the last
column the replaced value equals `width`, past the last cell: there the focus-chart cell column and the gamut-chart column
are clamped, `if (c > 3u) c = 3u;` and `if (c > 15u) c = 15u;` (without the flag `x < width` and neither clamp acts).
`grey(v)` means `postFixtureRgb(v, v, v)`.

| fixture | colour | distance (m) | motion (render px) |
|---|---|---|---|
| `IMPULSE` | `(1024, 512, 256)` when `x == width / 2 && y == height / 2`, else `grey(0)` | 6 | (0, 0) |
| `EDGE` | `grey(0.25)` when `x < (3 * width) / 4`, else `grey(4)` | 6 | (0, 0) |
| `FOCUS_CHART` | by cell, table below | by cell | (0, 0) |
| `MOTION_BARS` | `y < height / 2`: `grey(4)` when `((x / 16) & 3) == 0`, else `grey(0.125)`; otherwise: `grey(4)` when `((y / 16) & 3) == 0`, else `grey(0.125)` | 6 | (24, 8) |
| `GAMUT_CHART` | `c = (x * 16) / width`, `r = (y * 8) / height`, `v = 0.18f * float(1u << c) / 128.0f`; `v ×` the direction of row `r` | 6 | (0, 0) |
| `IMPULSE_SWEEP` | `w = postFixtureSweepWeight(x, y, width, height)`; `(1024 · w, 512 · w, 256 · w)` | 6 | (0, 0) |
| any other id | `grey(0)` | 0 | (0, 0) |

Directions of the gamut-chart rows 0 … 7: `(1, 1, 1)`, `(1, 0, 0)`, `(0, 1, 0)`, `(0, 0, 1)`, `(0, 1, 1)`, `(1, 0, 1)`,
`(1, 0.5, 0.25)`, `(1, −0.25, −0.125)`. The last row is outside the sRGB gamut (negative components) on purpose.

Cells of the focus-chart: `c = (x * 4) / width` (0 … 3; clamped to 3 under the shift flag, above), `r = (y * 2) / height`
(0 … 1). The first pixel of a cell is
`x0 = (c * width + 3) / 4`, `y0 = (r * height + 1) / 2`.

| cell (c, r) | distance (m) | colour |
|---|---|---|
| (0, 0) | 6 | `grey(256)` at the one pixel `x == x0 + width / 8 && y == y0 + height / 4`, else `grey(0)` (the isolated far point) |
| (1, 0) | 3 | `(2, 0, 0)` (in focus, one channel) |
| (2, 0) | 6 | `(0, 2, 0)` (far, another channel) |
| (3, 0) | 0 (infinity) | `grey(1)` when `((x / 16 + y / 16) & 1) == 0`, else `grey(0.125)` |
| (0, 1) | 1.5 | `grey(2)` when `((x / 4) & 1) == 0`, else `grey(0.125)` (near, vertical stripes of period 8 px) |
| (1, 1) | 3 | `grey(0.5)` (in focus) |
| (2, 1) | 2 | `grey(2)` when `((x / 8 + y / 8) & 1) == 0`, else `grey(0.125)` |
| (3, 1) | 3 | `grey(1)` when `((x / 2 + y / 2) & 1) == 0`, else `grey(0.25)` (in focus, fine detail) |

This is the content the depth-of-field reference (ticket 20) lists: planes at 1.5 m, 2 m, 3 m, 6 m and infinity; an isolated
bright point on the 6 m plane with more than 40 px of black around it; an in-focus single-channel region next to a far
region of another channel; a near region with 8 px stripes next to an in-focus region.

**`impulse-sweep`** (rule R7, literally: an 8 × 8 grid of impulses, pitch 88 px, origin `(W // 2 − 308, H // 2 − 308)`;
impulse `i`, row `i // 8`, column `i % 8`, is shifted right by `i / 8` px and written with bilinear weights on two pixels;
colour (1024, 512, 256), distance 6 m, motion 0). Impulse `i` with `r = i / 8`, `c = i % 8` has its continuous centre at
`(ox + 88·c + 0.5 + i/8, oy + 88·r + 0.5)`: the shift `i / 8` px is the whole shift `r` plus the fraction `c / 8`. It lights
pixel `(ox + 88·c + r, oy + 88·r)` with the weight `(8 − c) / 8` and pixel `(ox + 88·c + r + 1, oy + 88·r)` with the weight
`c / 8`. The same thing per pixel, which is what the function computes (no loop over the impulses):
```
POST_FN float postFixtureSweepWeight(u32 x, u32 y, u32 width, u32 height) {
    const int dx = int(x) - (int(width / 2u) - POST_SWEEP_HALF);
    const int dy = int(y) - (int(height / 2u) - POST_SWEEP_HALF);
    if (dy < 0 || dy % POST_SWEEP_PITCH != 0) return 0.0f;
    const int r = dy / POST_SWEEP_PITCH;          // row of the grid = whole pixels of the shift
    const int e = dx - r;
    if (r > 7 || e < 0) return 0.0f;
    const int c = e / POST_SWEEP_PITCH;           // column of the grid = eighths of a pixel of the shift
    const int rem = e % POST_SWEEP_PITCH;
    if (c > 7) return 0.0f;
    if (rem == 0) return float(8 - c) / 8.0f;     // the left pixel of the bilinear pair
    if (rem == 1) return float(c) / 8.0f;         // the right pixel; 0 for column 0
    return 0.0f;
}
```
A pixel outside the grid of the caller is simply never asked for, so an impulse that leaves a small image is dropped. All
weights are multiples of 1/8: every value is exact in single and in half precision, and the red sum of an image that holds
all impulses is `64 · 1024`. The 64 positions cover the 8-pixel period of a three-level bloom pyramid in steps of 1/8 px
(88 is a multiple of 8). Lit pixels of different impulses are at least 87 columns or 88 rows apart, so every impulse keeps a
clear window of radius 42 px around its one or two pixels, which is what tickets 10, 15 and 16 need (the footprint of three
levels); and the windows stay inside a 1280 × 720 image. Checked against the definition by impulses with
`python3 -I -c "W,H=1280,720; ox,oy=W//2-308,H//2-308; P={}; [P.__setitem__((ox+88*(i%8)+i//8+k, oy+88*(i//8)), ((8-i%8)/8, (i%8)/8)[k]) for i in range(64) for k in (0,1) if ((8-i%8)/8, (i%8)/8)[k] > 0]; print(ox, oy, len(P), sum(P.values())*1024, P[(773,140)]*1024, P[(774,140)]*1024, P[(955,668)]*1024, P[(956,668)]*1024, 88-1, 2*42+2, ox-42, ox+88*7+7+1+42, oy-42, oy+88*7+42)"`
→ `332 52 120 65536.0 384.0 640.0 128.0 896.0 87 86 290 998 10 710`: at 1280 × 720 the origin is (332, 52), 120 pixels are
lit (8 impulses of column 0 light one pixel, 56 light two), the red sum is 65536, impulse 13 is (773, 140) = (384, 192, 96)
and (774, 140) = (640, 320, 160), impulse 63 is (955, 668) = (128, 64, 32) and (956, 668) = (896, 448, 224), and the
windows of radius 42 span the columns 290 … 998 and the rows 10 … 710. At 1920 × 1080 the origin is (652, 232)
(`python3 -I -c "print(1920//2-308, 1080//2-308)"` → `652 232`). With `POST_FIXTURE_FLAG_SHIFT` the whole sweep moves one
pixel to the left like every other fixture (its colour: distance, depth and motion take no flags and do not move).

`postFixtureDepth` = `nearPlane / distance` when `postFixtureDistance(…) > 0`, else `0`.
`postFixtureMotion` = `postFixtureXy(24.0f, 8.0f)` for `MOTION_BARS` at every pixel, else `postFixtureXy(0.0f, 0.0f)`; with a shutter fraction of 0.5 the blur
vector is (12, 4) px, length 12.649 px (`python3 -c "import math; print(0.5*24, 0.5*8, math.hypot(12,4))"` →
`12.0 4.0 12.649110640673518`).

### B. `shaders/post_fixture.metal`
The first lines are the ones ticket 05 fixes for every F17 `.metal` file, with this file's two headers in the place it
names (includes first, using-directives after):
```
#include <metal_stdlib>
#include "renderer/post/post_prelude.h"
#include "renderer/post/post_common_math.h"
#include "renderer/post/post_chain_layout.h"
#include "renderer/post/post_fixtures.h"
using namespace metal;
using namespace phosphor;
```
One kernel:
```
kernel void post_fixture(constant GPUPostChainParams &chain [[buffer(0)]],
                         constant GPUPostFixtureParams &params [[buffer(1)]],
                         texture2d<float, access::write> color [[texture(0)]],          // RGBA16Float, output size
                         texture2d<float, access::write> depth [[texture(1)]],          // R32Float, render size
                         texture2d<float, access::write> motion [[texture(2)]],         // RG16Float, render size
                         texture2d<float, access::write> unitExposure [[texture(3)]],   // R16Float, 1 x 1
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < chain.outputWidth && gid.y < chain.outputHeight)
        color.write(float4(postFixtureColor(params.fixture, gid.x, gid.y, chain.outputWidth, chain.outputHeight, params.flags), 1.0f), gid);
    if (gid.x < chain.renderWidth && gid.y < chain.renderHeight) {
        depth.write(float4(postFixtureDepth(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight, chain.nearPlane)), gid);
        motion.write(float4(postFixtureMotion(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight), 0.0f, 0.0f), gid);
    }
    if (gid.x == 0 && gid.y == 0) unitExposure.write(float4(1.0f), uint2(0, 0));
}
```
The caller (ticket 08b) dispatches a grid that covers `max(outputWidth, renderWidth) × max(outputHeight, renderHeight)`.
The kernel holds no layout arithmetic of its own.

### C. The exported sample points (`tests/f17/08a_fixture_points.json`, committed data; rules R4 and R7)
The file is the tie between this header and the numpy mirror `tools/f17_fixtures.py` of ticket 08d: the doctest of this
ticket and the test of ticket 08d both read it, and neither computes its values. `width`, `height` are the grid of the call
(colour, distance and motion are all evaluated on it), `x`, `y` the pixel, `distance` in metres with 0 for infinity,
`motion` in pixels. A value is written in its shortest exact decimal form; the five inexact components of the three gamut points (the last
command of section D) have 9 significant digits. The whole file, 33 points, at least one per fixture (the values are the literals of section D and of the sweep
paragraph above; each was printed by a command quoted in this ticket or follows from the tables of section A by integer
arithmetic):
```
{"points": [
  {"fixture": "impulse", "width": 1920, "height": 1080, "x": 960, "y": 540, "color": [1024, 512, 256], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse", "width": 1920, "height": 1080, "x": 961, "y": 540, "color": [0, 0, 0], "distance": 6, "motion": [0, 0]},
  {"fixture": "edge", "width": 1920, "height": 1080, "x": 1439, "y": 0, "color": [0.25, 0.25, 0.25], "distance": 6, "motion": [0, 0]},
  {"fixture": "edge", "width": 1920, "height": 1080, "x": 1440, "y": 0, "color": [4, 4, 4], "distance": 6, "motion": [0, 0]},
  {"fixture": "edge", "width": 1280, "height": 720, "x": 959, "y": 0, "color": [0.25, 0.25, 0.25], "distance": 6, "motion": [0, 0]},
  {"fixture": "edge", "width": 1280, "height": 720, "x": 960, "y": 0, "color": [4, 4, 4], "distance": 6, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 240, "y": 270, "color": [256, 256, 256], "distance": 6, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 480, "y": 0, "color": [2, 0, 0], "distance": 3, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 960, "y": 0, "color": [0, 2, 0], "distance": 6, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 1440, "y": 0, "color": [1, 1, 1], "distance": 0, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 1456, "y": 0, "color": [0.125, 0.125, 0.125], "distance": 0, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 0, "y": 540, "color": [2, 2, 2], "distance": 1.5, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 4, "y": 540, "color": [0.125, 0.125, 0.125], "distance": 1.5, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 480, "y": 540, "color": [0.5, 0.5, 0.5], "distance": 3, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 960, "y": 540, "color": [0.125, 0.125, 0.125], "distance": 2, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 968, "y": 540, "color": [2, 2, 2], "distance": 2, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 1440, "y": 540, "color": [1, 1, 1], "distance": 3, "motion": [0, 0]},
  {"fixture": "focus-chart", "width": 1920, "height": 1080, "x": 1442, "y": 540, "color": [0.25, 0.25, 0.25], "distance": 3, "motion": [0, 0]},
  {"fixture": "motion-bars", "width": 1920, "height": 1080, "x": 0, "y": 0, "color": [4, 4, 4], "distance": 6, "motion": [24, 8]},
  {"fixture": "motion-bars", "width": 1920, "height": 1080, "x": 15, "y": 0, "color": [4, 4, 4], "distance": 6, "motion": [24, 8]},
  {"fixture": "motion-bars", "width": 1920, "height": 1080, "x": 16, "y": 0, "color": [0.125, 0.125, 0.125], "distance": 6, "motion": [24, 8]},
  {"fixture": "motion-bars", "width": 1920, "height": 1080, "x": 500, "y": 576, "color": [4, 4, 4], "distance": 6, "motion": [24, 8]},
  {"fixture": "motion-bars", "width": 1920, "height": 1080, "x": 500, "y": 592, "color": [0.125, 0.125, 0.125], "distance": 6, "motion": [24, 8]},
  {"fixture": "gamut-chart", "width": 1280, "height": 720, "x": 560, "y": 0, "color": [0.180000007, 0.180000007, 0.180000007], "distance": 6, "motion": [0, 0]},
  {"fixture": "gamut-chart", "width": 1280, "height": 720, "x": 1279, "y": 90, "color": [46.0800018, 0, 0], "distance": 6, "motion": [0, 0]},
  {"fixture": "gamut-chart", "width": 1280, "height": 720, "x": 0, "y": 630, "color": [0.00140625006, -0.000351562514, -0.000175781257], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse-sweep", "width": 1280, "height": 720, "x": 332, "y": 52, "color": [1024, 512, 256], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse-sweep", "width": 1280, "height": 720, "x": 333, "y": 52, "color": [0, 0, 0], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse-sweep", "width": 1280, "height": 720, "x": 773, "y": 140, "color": [384, 192, 96], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse-sweep", "width": 1280, "height": 720, "x": 774, "y": 140, "color": [640, 320, 160], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse-sweep", "width": 1280, "height": 720, "x": 955, "y": 668, "color": [128, 64, 32], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse-sweep", "width": 1280, "height": 720, "x": 956, "y": 668, "color": [896, 448, 224], "distance": 6, "motion": [0, 0]},
  {"fixture": "impulse-sweep", "width": 1920, "height": 1080, "x": 652, "y": 232, "color": [1024, 512, 256], "distance": 6, "motion": [0, 0]}
]}
```
A reader compares a value whose literal is 0 with exactly 0 and any other with a relative tolerance of 1e-6, relative to
the literal: `|value − literal| ≤ 1e-6 · |literal|` (the form ticket 08d uses).

### D. Literals of the tests (each computed by the command quoted)
- impulse, 1920×1080: one lit pixel, (960, 540); the mutant lights 2999 —
  `python3 -c "W,H=1920,1080; print(sum(1 for y in range(H) for x in range(W) if x==W//2 and y==H//2), sum(1 for y in range(H) for x in range(W) if x==W//2 or y==H//2))"`
  → `1 2999`.
- edge: `python3 -c "print((3*1920)//4, (3*1280)//4)"` → `1440 960`.
- focus-chart, 1920×1080: `python3 -c "W,H=1920,1080; print([(c*W+3)//4 for c in range(4)], [(r*H+1)//2 for r in range(2)], W//8, H//4)"`
  → `[0, 480, 960, 1440] [0, 540] 240 270`: the far point is pixel (240, 270). Depths for a near plane of 0.05 m:
  `python3 -c "print([0.05/z for z in (1.5, 2.0, 3.0, 6.0)])"` →
  `[0.03333333333333333, 0.025, 0.016666666666666666, 0.008333333333333333]`.
- gamut-chart: `python3 -c "print([0.18*2**(c-7) for c in (0, 7, 15)], 0.18*128, 1280//16, 720//8)"` →
  `[0.00140625, 0.18, 46.08] 23.04 80 90`. Class sizes at 1280×720 in single precision (components below −0.0225, components
  in [0, 0.01125), components above 2.88, pixels with all three components in [0.01125, 2.88]):
  `136800 1245600 482400 100800` — computed by
  `python3 -c "import struct; f=lambda v:struct.unpack('f',struct.pack('f',v))[0]; v=lambda c:f(f(f(0.18)*float(1<<c))/128.0); D=[(1,1,1),(1,0,0),(0,1,0),(0,0,1),(0,1,1),(1,0,1),(1,0.5,0.25),(1,-0.25,-0.125)]; W,H=1280,720; P=[[f(v((x*16)//W)*k) for k in D[(y*8)//H]] for y in range(H) for x in range(W)]; print(sum(q<-0.0225 for p in P for q in p), sum(0<=q<0.01125 for p in P for q in p), sum(q>2.88 for p in P for q in p), sum(all(0.01125<=q<=2.88 for q in p) for p in P))"`.
  The four bounds are the ones the grading reference (ticket 40) checks; the tests assert "at least 64", not the counts.
  With the mutant row `(1, 0.25, 0.125)` no direction has a negative component, so the first count is 0 by construction.
- gamut-chart, the three inexact points of the file in single precision:
  `python3 -I -c "import struct; f=lambda v: struct.unpack('<f', struct.pack('<f', v))[0]; print('%.9g %.9g %.9g %.9g %.9g' % (f(0.18), f(f(0.18)*2**8), f(f(0.18)*2**-7), f(f(0.18)*2**-7*-0.25), f(f(0.18)*2**-7*-0.125)))"`
  → `0.180000007 46.0800018 0.00140625006 -0.000351562514 -0.000175781257`.

## Steps
### Step 1 — Tests and stubs (red)
- **Do:** Write `tests/f17/08a.cmake` with its first line `f17_add_doctest(08a test_post_fixtures.cpp)` (the helper of
  ticket 02; it registers the ctest `f17_08a_doctest`); step 6 adds its second and last line, the MSL probe. Write `tests/f17/08a_fixture_points.json` exactly as in section C. Write
  `post_fixtures.h` with the constants, the struct, its `PHOSPHOR_STATIC_ASSERT` line exactly as in section A (the macro of
  `gpu_types.h`, empty in MSL; not a bare `static_assert`), `postFixtureRgb` and `postFixtureXy` (complete), and the five
  other functions as stubs returning zero (`0.0f`, `grey(0)`, `0.0f`, `0.0f`, `postFixtureXy(0.0f, 0.0f)`). Write the
  fourteen doctest cases of the JSON block, numbered below in the order of the block: case n is named by the n-th `id` of
  `tests` (the fifteenth entry, `f17_08a_msl_fixture`, is the L0 probe of step 6, not a doctest case). Exact values compare
  with `==`; gamut values with a relative tolerance of 1e-6, relative to the literal (`|value − literal| ≤ 1e-6 · |literal|`,
  as section C); depths with an absolute tolerance of 1e-7. The cases print no count with `MESSAGE`: conventions R12
  applies to a count a later ticket's green quotes, and no ticket quotes a count of this one. Their content:
  1. impulse 1920×1080 (flags 0): a loop over every pixel counts the pixels with a non-zero component → 1; pixel (960, 540) is
     (1024, 512, 256); the sums of the three channels over the image are 1024, 512, 256.
  2. edge 1920×1080: for `y` in 0, 540, 1079: pixel (1439, y) is `grey(0.25)`, pixel (1440, y) is `grey(4)`; pixel (960, 0) is
     `grey(0.25)`. Edge 1280×720: (959, 0) is `grey(0.25)`, (960, 0) is `grey(4)`.
  3. focus-chart 1920×1080 colours: (240, 270) `grey(256)`; (241, 270) `grey(0)`; (479, 0) `grey(0)`; (480, 0) (2, 0, 0);
     (960, 0) (0, 2, 0); (1440, 0) `grey(1)`; (1456, 0) `grey(0.125)`; (0, 540) `grey(2)`; (4, 540) `grey(0.125)`; (480, 540)
     `grey(0.5)`; (960, 540) `grey(0.125)`; (968, 540) `grey(2)`; (1440, 540) `grey(1)`; (1442, 540) `grey(0.25)`; and a loop
     over the cell (0, 0) (x < 480, y < 540) finds exactly one non-black pixel. With `POST_FIXTURE_FLAG_SHIFT`, (1919, 0) is
     `grey(1)`: the replaced x 1920 gives the cell column 4, clamped to 3, and `((1920 / 16 + 0 / 16) & 1) == 0` (without the
     flag the same pixel is `grey(0.125)`) —
     `python3 -I -c "W=1920; x=1919+1; c=min((x*4)//W, 3); print((x*4)//W, c, (x//16 + 0//16) & 1, (1919//16 + 0//16) & 1)"`
     → `4 3 0 1`. Also with the flag, (479, 0) is (2, 0, 0): the replaced x 480 is the first pixel of the cell column 1
     (without the flag the same pixel is `grey(0)`, cell column 0), so the cell, not only the checker, moves with the shift —
     `python3 -I -c "W=1920; print((479*4)//W, ((479+1)*4)//W)"` → `0 1`.
  4. focus-chart 1920×1080 distances at (0, 0), (480, 0), (960, 0), (1440, 0), (0, 540), (480, 540), (960, 540), (1440, 540):
     6, 3, 6, 0, 1.5, 3, 2, 3; depths with `nearPlane = 0.05f` at the same pixels: 0.0083333, 0.0166667, 0.0083333, 0,
     0.0333333, 0.0166667, 0.025, 0.0166667 (absolute tolerance 1e-7: `|depth − literal| ≤ 1e-7`; the float depths differ
     from these seven-digit literals by at most 3.5e-8, while relative to the value they are up to 4.1e-6 off, so a relative
     tolerance would fail correct code —
     `python3 -I -c "import struct; f=lambda v: struct.unpack('<f', struct.pack('<f', v))[0]; L=[0.0333333, 0.025, 0.0166667, 0.0083333]; V=[f(f(0.05)/z) for z in (1.5, 2.0, 3.0, 6.0)]; print(max(abs(v-l) for v,l in zip(V,L)), max(abs(v-l)/v for v,l in zip(V,L)))"`
     → `3.507180213607741e-08 4.052153852832297e-06`).
  5. motion-bars 1920×1080: colours (0, 0) `grey(4)`; (15, 0) `grey(4)`; (16, 0) `grey(0.125)`; (64, 0) `grey(4)`; (64, 539)
     `grey(4)`; (0, 540) `grey(0.125)`; (500, 576) `grey(4)`; (500, 591) `grey(4)`; (500, 592) `grey(0.125)`; motion at
     (0, 0), (959, 539) and (1919, 1079) is (24, 8); distance 6 at the same three pixels.
  6. gamut-chart 1280×720: (560, 0) `grey(0.18)`; (1279, 90) (46.08, 0, 0); (0, 630) (0.00140625006, −0.000351562514,
     −0.000175781257) — the nine-digit single-precision values of section D, because a six-digit literal of the two small
     components is outside the relative tolerance of 1e-6
     (`python3 -I -c "a=0.0003515625139698386; b=0.0001757812569849193; print(abs(a-0.000351563)/a, abs(b-0.000175781)/b)"`
     → `1.3824857374223e-06 1.461958594038868e-06`); (560, 630) (0.18, −0.045, −0.0225); (1200, 540) (46.08, 23.04, 11.52); (639, 360) (0, 0.18, 0.18).
     With `POST_FIXTURE_FLAG_SHIFT`, (1279, 0) is `grey(46.08)`: the replaced x 1280 gives the column 16, clamped to 15
     (without the clamp `1u << 16` gives 92.16) —
     `python3 -I -c "import struct; f=lambda v: struct.unpack('<f', struct.pack('<f', v))[0]; W=1280; x=1279+1; c=min((x*16)//W, 15); print((x*16)//W, c, '%.9g %.9g' % (f(f(f(0.18)*float(1<<c))/128.0), f(f(f(0.18)*float(1<<16))/128.0)))"`
     → `16 15 46.0800018 92.1600037`. Also with the flag, (79, 0) is `grey(0.00281250011)`: the replaced x 80 gives the
     column 1 (without the flag the same pixel is column 0, `grey(0.00140625006)`), so the column moves with the shift —
     `python3 -I -c "import struct; f=lambda v: struct.unpack('<f', struct.pack('<f', v))[0]; W=1280; g=lambda c: '%.9g' % f(f(f(0.18)*float(1<<c))/128.0); print((79*16)//W, ((79+1)*16)//W, g((79*16)//W), g(((79+1)*16)//W))"`
     → `0 1 0.00140625006 0.00281250011`.
  7. gamut-chart 1280×720, a loop over every pixel: components below −0.0225 → at least 64; components in [0, 0.01125) → at
     least 64; components above 2.88 → at least 64; pixels with the three components in [0.01125, 2.88] → at least 64. The
     four bounds are the double literals `-0.0225`, `0.01125`, `2.88` (no `f` suffix: the float component is promoted), as in
     the command of section D.
  8. shift flag: impulse 1920×1080 with `POST_FIXTURE_FLAG_SHIFT`: (959, 540) is (1024, 512, 256) and (960, 540) is
     `grey(0)`; edge: (1439, 0) is `grey(4)`.
  9. ids 0 and 7 at (0, 0) and (640, 360) of 1280×720: colour `grey(0)`, distance 0, depth 0 (near plane 0.05), motion (0, 0).
  10. focus-chart on a 1280×720 grid: distances at (319, 0), (320, 0), (959, 359), (640, 360), (960, 360) are 6, 3, 6, 2,
      3 (the cells (0, 0), (1, 0), (2, 0), (2, 1), (3, 1): the last pixel of a cell and the first of the next, in both
      directions); depth of impulse at (0, 0) with near plane 0.05 is 0.0083333 (absolute tolerance 1e-7, as case 4). Every literal of this
      case, recomputed from the cell rule and the table of section A:
      `python3 -I -c "W,H=1280,720; D={(0,0):6,(1,0):3,(2,0):6,(3,0):0,(0,1):1.5,(1,1):3,(2,1):2,(3,1):3}; import struct; f=lambda v: struct.unpack('<f',struct.pack('<f',v))[0]; print([D[((x*4)//W,(y*2)//H)] for x,y in ((319,0),(320,0),(959,359),(640,360),(960,360))], '%.9g' % f(f(0.05)/6))"`
      → `[6, 3, 6, 2, 3] 0.00833333377`.
  11. sites — in `shaders/post_fixture.metal`, read by a local helper that builds the path as at the third anchor but
      returns an empty text when the file cannot be opened (the anchor's `REQUIRE(in.good())` is not copied for this file:
      the shader is written only in step 6, so until then every count below is 0 instead of 1 and the case fails by value);
      counts are non-overlapping occurrences in the raw text, comments included and nothing stripped (the `#include` line
      is one of the counts), as `countOf` of the same anchor file: `kernel void post_fixture(` 1,
      `postFixtureColor(` 1, `postFixtureDepth(` 1, `postFixtureMotion(` 1, `#include "renderer/post/post_fixtures.h"` 1.
      The bind indices, which ticket 08b binds by the same numbers (its case 6 counts its four `setTexture` and two
      `setAddress` lines), each 1: `constant GPUPostChainParams &chain [[buffer(0)]]`,
      `constant GPUPostFixtureParams &params [[buffer(1)]]`, `texture2d<float, access::write> color [[texture(0)]]`,
      `texture2d<float, access::write> depth [[texture(1)]]`, `texture2d<float, access::write> motion [[texture(2)]]`,
      `texture2d<float, access::write> unitExposure [[texture(3)]]`. The sizes each function is laid out on, each 1:
      `postFixtureColor(params.fixture, gid.x, gid.y, chain.outputWidth, chain.outputHeight, params.flags)`,
      `postFixtureDepth(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight, chain.nearPlane)`,
      `postFixtureMotion(params.fixture, gid.x, gid.y, chain.renderWidth, chain.renderHeight)` and
      `if (gid.x < chain.renderWidth && gid.y < chain.renderHeight)`. Because the count is raw, the shader holds no comment
      other than the four trailing comments of the parameters in section B (`RGBA16Float, output size`, `R32Float, render
      size`, `RG16Float, render size`, `R16Float, 1 x 1`, none of which contains a counted string): no header comment, and no
      comment that names a counted string, is written (step 6). No other check of ticket 08a or 08b observes a
      swapped depth/motion binding or a depth laid out on the output size (CHN-10 judges the colour at render size = output
      size), so these counts are the only guard before the DoF and motion-blur gates (tickets 29 and 38) read the fixture
      depth and motion (round-2 finding 08b m1).
  12. impulse-sweep 1280×720 (flags 0): a loop over every pixel counts 120 pixels with a non-zero component; the sum of the
      red channel is 65536, of green 32768, of blue 16384; (332, 52) is (1024, 512, 256); (333, 52) is `grey(0)`; (773, 140)
      is (384, 192, 96); (774, 140) is (640, 320, 160); (955, 668) is (128, 64, 32); (956, 668) is (896, 448, 224). At
      1920×1080: (652, 232) is (1024, 512, 256). With `POST_FIXTURE_FLAG_SHIFT` at 1280×720: (331, 52) is (1024, 512, 256)
      and (332, 52) is `grey(0)`. Two small grids: on 64×64 the origin is (−276, −276) and no row of the sweep lies inside,
      so EVERY pixel is `grey(0)` — a check that the `int` arithmetic does not wrap for a negative origin, not a check of
      the weights; on 700×700 the origin is (42, 42) and the whole sweep fits: 120 lit pixels, red sum 65536, (42, 42) is
      (1024, 512, 256) and (666, 658) is (896, 448, 224). Both computed by
      `python3 -I -c "w=lambda x,y,W,H:(lambda dx,dy:0.0 if dy<0 or dy%88 or dy//88>7 or dx-dy//88<0 or (dx-dy//88)//88>7 else ((8-(dx-dy//88)//88)/8 if (dx-dy//88)%88==0 else ((dx-dy//88)//88/8 if (dx-dy//88)%88==1 else 0.0)))(x-(W//2-308),y-(H//2-308)); print([(W//2-308, sum(w(x,y,W,H)>0 for y in range(H) for x in range(W)), 1024*sum(w(x,y,W,H) for y in range(H) for x in range(W)), 1024*w(42,42,W,H), 1024*w(666,658,W,H)) for W,H in ((64,64),(700,700))])"`
      → `[(-276, 0, 0.0, 0.0, 0.0), (42, 120, 65536.0, 1024.0, 896.0)]`. Distance 6 and motion (0, 0) at (332, 52) of
      1280×720.
  13. impulse-sweep 1280×720: the test collects the lit pixels (a non-zero component, as case 12; `REQUIRE` 120) and checks every pair: either the two have
      the same `y` and their `x` differ by exactly 1 (the two pixels of one impulse), or their `x` differ by at least 87, or
      their `y` differ by at least 88. It also checks that every lit pixel has `x` in [332, 956] and `y` in [52, 668].
      The assertions run in this order: `REQUIRE` 120, the pairs, the ranges. Under the mutant (`POST_SWEEP_PITCH = 44`,
      `POST_SWEEP_HALF` unchanged) the count stays 120 and the ranges hold, so the pair check is the first assertion that
      fails; in row-major order its first failing pair is (332, 52) and (376, 52), 44 columns apart, and the closest pair of
      different impulses in one row is 43 columns apart —
      `python3 -I -c "W,H,P,HF=1280,720,44,308; w=lambda x,y:(lambda dx,dy:0.0 if dy<0 or dy%P or dy//P>7 or dx-dy//P<0 or (dx-dy//P)//P>7 else ((8-(dx-dy//P)//P)/8 if (dx-dy//P)%P==0 else ((dx-dy//P)//P/8 if (dx-dy//P)%P==1 else 0.0)))(x-(W//2-HF),y-(H//2-HF)); L=[(x,y) for y in range(H) for x in range(W) if w(x,y)>0]; B=[(a,b) for i,a in enumerate(L) for b in L[i+1:] if not ((a[1]==b[1] and abs(a[0]-b[0])==1) or abs(a[0]-b[0])>=87 or abs(a[1]-b[1])>=88)]; print(len(L), min(x for x,y in L), max(x for x,y in L), min(y for x,y in L), max(y for x,y in L), B[0], min(abs(a[0]-b[0]) for a,b in B if a[1]==b[1]))"`
      → `120 332 648 52 360 ((332, 52), (376, 52)) 43`.
  14. points — the file `tests/f17/08a_fixture_points.json` is read through `PHOSPHOR_SOURCE_DIR` and parsed with
      `nlohmann::json` (fourth anchor); `REQUIRE` 33 points and at least one for each of the six names. A local table of the
      test maps the name to the id (`impulse` 1 … `impulse-sweep` 6). For every point: the three components of
      `postFixtureColor(id, x, y, width, height, 0)`, `postFixtureDistance(id, x, y, width, height)` and the two components
      of `postFixtureMotion(id, x, y, width, height)` equal the literals — a literal 0 exactly, any other within a relative
      tolerance of 1e-6 of the literal (`|value − literal| ≤ 1e-6 · |literal|`, section C).
- **Red:** `{TESTS} -tc="F17 08a:*"` builds and reports `test cases: 14 | 1 passed | 13 failed` (red by value: only case 9
  passes on the stubs; case 11 counts 0 in the empty text of the missing shader, cases 12 and 13 find 0 lit pixels, case 14
  fails at its first non-zero literal).
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `post_f3` of the prelude has no assignable members `x`, `y`, `z`, or `post_f2` none `x`, `y` (ticket 05
  differs from its contract); or a
  second case passes against the stubs (a case that asserts nothing a stub fails: report it).

### Step 2 — Impulse, edge, the shift flag, unknown ids
- **Do:** Write `postFixtureColor` for `IMPULSE` and `EDGE` with the flag, `postFixtureDistance` and `postFixtureDepth` for
  these two ids.
- **Green:** cases 1, 2, 8 and 9 pass: `{TESTS} -tc="F17 08a:*"` reports `test cases: 14 | 4 passed | 10 failed`.
- **Stop if:** case 1 needs more than 2 s, as printed by `{TESTS} -tc="F17 08a: impulse is one pixel at the centre" -d`
  (doctest's `-d` prints the duration of each case) (the loop over 2073600 pixels is too slow in the writer build: report the time; do
  not shrink the image, the bloom gate uses this size).

### Step 3 — Focus-chart
- **Do:** Write the focus-chart branches of the colour and the distance.
- **Green:** cases 3, 4 and 10 pass: `{TESTS} -tc="F17 08a:*"` reports `test cases: 14 | 7 passed | 7 failed`.
- **Stop if:** a literal of case 3, 4 or 10 disagrees with the cell table of section A (the ticket contradicts itself:
  report the pixel; the quoted command of case 10 prints the five distances).

### Step 4 — Motion-bars and gamut-chart
- **Do:** Write the motion-bars and gamut-chart branches of the colour and the distance, and `postFixtureMotion`.
- **Green:** cases 5, 6 and 7 pass; `{TESTS} -tc="F17 08a:*"` reports `test cases: 14 | 10 passed | 4 failed` (the sites
  case 11, the sweep cases 12 and 13 and the points case 14).
- **Stop if:** case 7 passes only when a bound is moved.

### Step 5 — The sweep
- **Do:** Write `postFixtureSweepWeight` as in section A and the `IMPULSE_SWEEP` branches of the colour and the distance.
- **Green:** cases 12, 13 and 14 pass; `{TESTS} -tc="F17 08a:*"` reports `test cases: 14 | 13 passed | 1 failed` (the sites
  case 11).
- **Stop if:** case 14 fails on a point while the case of that fixture (1 … 13) passes: the file and section A disagree;
  report the point, do not edit the file to fit (ticket 08d reads the same file).

### Step 6 — The kernel
- **Do:** Write `shaders/post_fixture.metal` as in section B, copying the kernel signature and body literally (single spaces
  inside each parameter; the alignment before the `//` comments is free): case 11 counts its lines. Write no comment other
  than the four trailing parameter comments of section B (case 11 counts raw text: a header comment naming
  `postFixtureColor(` would make that count 2). Add the second line `f17_add_msl(08a fixture shaders/post_fixture.metal)` to
  `tests/f17/08a.cmake` (it registers the ctest `f17_08a_msl_fixture`).
- **Green:** the writer build `tools/f16_build.sh f16-writer` exits 0 (conventions.md, "Commands in tickets"); then
  `{TESTS} -tc="F17 08a:*"` reports `test cases: 14 | 14 passed`; `ctest --test-dir build/f16-writer -R
  "^f17_08a_msl_fixture$"` passes — the MSL
  probe of this ticket (rule R9), registered in `tests/f17/08a.cmake` in the form ticket 05 states, with the helper of ticket
  02: `f17_add_msl(08a fixture shaders/post_fixture.metal)`: the header and the kernel compiled with `-fsyntax-only -Wall -Werror`, no GPU.
  The writer build's exit 0 also proves the shader library: on macOS it compiles every `shaders/*.metal`, this file
  included (rule R9).
- **Stop if:** the Metal compiler rejects `post_fixtures.h` (print the line: a construct of the header is not valid MSL; fix
  the header for both languages and rerun the fourteen cases, never fork the code).

## Done when
After `tools/f16_build.sh f16-writer` exits 0: `ctest --test-dir build/f16-writer -R "^f17_08a_doctest$"` passes
(`{TESTS} -tc="F17 08a:*"` → 14 passed), the whole `{TESTS}` → 0 failed, `ctest --test-dir build/f16-writer -R
"^f17_08a_msl_fixture$"` passes (header and kernel compiled as MSL with warnings as errors) and the writer build succeeds (it
compiles every `shaders/*.metal` into the shader library, rule R9) (writer, L0 and L1). The kernel first runs on the device in ticket 08b (gate CHN-10, all six fixtures).

## Out of scope
The pass, its textures and its pipeline (ticket 08b). The option `--post-fixture` and its seven words (ticket 03a). The
Python mirror `tools/f17_fixtures.py` (ticket 08d), which reads the points file of this ticket and shares no code with the
header. The windows the bloom runner cuts around the impulses of the sweep (tickets 10 and 15).

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `F17 08a: impulse is one pixel at the centre` (by value: the stub lights 0 pixels).
- Where is the sweep at 1280×720: origin (332, 52), pitch 88, impulse `i` shifted right by `i / 8` px; 120 lit pixels.
- Who reads the points file: the doctest of this ticket and the test of ticket 08d.
- On which size is each function evaluated: colour on the output size; distance, depth and motion on the render size.
- Where is the far point of the focus-chart at 1920×1080: pixel (240, 270), on the 6 m cell.
- What is the motion of motion-bars: (24, 8) render pixels at every pixel, current → previous.
- Command that proves the ticket is written: ctest `f17_08a_doctest` (`{TESTS} -tc="F17 08a:*"` reporting 14 passed).
- Stops: prelude vector without members; a second case green on the stubs; a slow loop; a contradiction between the table
  and a literal; a bound that must move; a point of the file that disagrees with section A; MSL rejection of the header.
