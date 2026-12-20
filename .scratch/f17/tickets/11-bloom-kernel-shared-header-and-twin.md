```json plan-ticket
{
 "id": "11",
 "title": "Bloom kernel: bloom_math.h shared by C++ and MSL, written against an abstract sampler, with its doctest twin",
 "epic": "F17.1",
 "kind": "kernel",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "05",
   "why": "its prelude defines POST_FN, post_f3 and the scalar macros this header is written with, and its probe proves the two-compiler pattern"
  },
  {
   "id": "10",
   "why": "its `literals` command is what the typed expected values of the twin are compared with before they are committed"
  },
  {
   "id": "02",
   "why": "its helper f17_add_doctest registers the ctest f17_11_doctest and its glob includes tests/f17/11.cmake"
  }
 ],
 "needs": [],
 "decisions": [
  "D04",
  "D05",
  "D13"
 ],
 "lane": "bloom",
 "owns": [
  "src/renderer/post/bloom_math.h",
  "tests/f17/test_bloom_math.cpp",
  "tests/f17/msl/11_bloom_math.metal",
  "tests/f17/11.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/decal_apply.h",
   "find": "template <typename Fetch>",
   "why": "the existing pattern of a shared C++/MSL function that takes its texture access as a template parameter"
  },
  {
   "file": "src/renderer/opaque_pyramid_math.h",
   "find": "PHOSPHOR_PYR_FN float opaquePyramidWeight(u32 tap, u32 corrupt) {",
   "why": "the existing pattern of filter weights as a function with a corruption parameter (never a program-scope array)"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only (no GPU): the form that the helper f17_add_msl of ticket 02 wraps"
  }
 ],
 "tests": [
  {
   "id": "F17 11: thirteen taps sum to one",
   "level": "L1",
   "mutant": "return 0.25 for bloomDownWeight(6, BLOOM_CORRUPT_NONE): the sum becomes 1.125"
  },
  {
   "id": "F17 11: level sizes and level count",
   "level": "L1",
   "mutant": "halve with size >> 1 instead of (size + 1) >> 1: bloomLevelSize(1080, 3) is 67 instead of 68"
  },
  {
   "id": "F17 11: test sampler is bilinear with a zero border",
   "level": "L1",
   "mutant": "return the edge texel outside the image in TestBloomSource::tap: the value at (0, 0) of the 2x2 image is 1 instead of 0.25"
  },
  {
   "id": "F17 11: downsample of one pixel equals the reference table",
   "level": "L1",
   "mutant": "return +1 for bloomDownOffsetY(3): the value at destination (2, 2) of the 8x8 impulse case is 0.03125 instead of 0.0625"
  },
  {
   "id": "F17 11: upsample of one pixel equals the reference table",
   "level": "L1",
   "mutant": "divide the tent weight by 8 instead of 16: the value at destination (2, 2) of the 4x4 impulse case is 98/256 instead of 49/256"
  },
  {
   "id": "F17 11: mix weights give every level the same share",
   "level": "L1",
   "mutant": "return (levels - level) / (levels - level + 1): bloomMixWeight(0, 6) is 6/7 instead of 5/6"
  },
  {
   "id": "F17 11: combine and composite are linear mixes",
   "level": "L1",
   "mutant": "return scene + bloom * strength in bloomComposite: the result is (2, 3, 4) instead of (1.5, 2, 2.5)"
  },
  {
   "id": "F17 11: corruptions change exactly their target",
   "level": "L1",
   "mutant": "ignore the corrupt argument of bloomDownWeight: the weights case returns 0.0625 instead of 0.0875"
  },
  {
   "id": "F17 11: level parameter block is 32 bytes",
   "level": "L1",
   "mutant": "remove the pad field of GPUBloomLevelParams: its size becomes 28"
  },
  {
   "id": "F17 11: level view stretches the source",
   "level": "L1",
   "mutant": "drop the half pixel (x * srcWidth / dstWidth): the view of the 2x2 source at destination (1, 1) of 4x4 is 1 instead of 1.75"
  },
  {
   "id": "f17_11_msl_math",
   "level": "L0",
   "mutant": "call std::min in bloomLevelCount instead of a conditional expression: the Metal compiler stops at the undeclared identifier std"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One header holds all the arithmetic of the bloom (tap tables, the downsample and the upsample of one pixel, the level size
rule, the level mix, the composite, the three corruptions, the level view) and compiles both as C++ and as MSL; a doctest twin
proves it against the values of the reference of ticket 10.

## Contracts
- Decisions implemented: D04 as amended on 2026-12-13 and 2026-12-17 (no threshold, normalised 13-tap down filter,
  normalised 3×3 tent, the levels combined with equal weights 1/L, `mix` composite), D05 as amended on 2026-12-17 (a sample
  outside the image is zero), D13 (the maths lives in a header shared by C++ and MSL; the shader of ticket 13 adds none).
  Where each constant comes from (research `.scratch/f17/research/bloom.md`): the 13 down weights are sourced ([R122]
  slides 148–153 and 163, group weights 0.5 + 4 × 0.125; [R134] `Shaders/BloomPrefilter.compute` lines 100–104; B9–B11);
  the tent weights are sourced ([R122] slide 157, `1/16 · [1 2 1; 2 4 2; 1 2 1]`, and slide 166; B14); the equal level
  weights 1/L are a **declared design choice** of D04 as amended on 2026-12-17 (no source uses them; [R122] sums the levels,
  [R134] weights them geometrically; any weights summing to 1 keep the energy identity, B17–B21); the zero border is a
  **declared departure from [R134]**, which clamps to the edge (D05 as amended on 2026-12-17; B22, B25).
- Pattern: the anchor in `src/renderer/decal_apply.h` (a template parameter supplies the texture access; the MSL side passes a
  struct that wraps a texture, the C++ side a struct that wraps an array). The header includes `renderer/gpu_types.h` and
  `renderer/post/post_prelude.h` (ticket 05) and uses only `POST_FN`, `post_f3`, `u32`, `float`, `PHOSPHOR_GPU_CONSTANT` and
  `PHOSPHOR_STATIC_ASSERT`; everything is in `namespace phosphor` in BOTH languages (ticket 05: under MSL `u32` exists only inside it).
- No program-scope array (shader validation corrupts constant arrays): offsets and weights are functions, as at the anchor in
  `src/renderer/opaque_pyramid_math.h`. Every loop has a literal bound (13 or 9 or `kBloomMaxLevels`).
- No `post_f3` constructor is used: a sum starts from its first term (`post_f3 sum = source.tap(…) * w0;`).

Constants: `kBloomMaxLevels = 8` (the pass names of ticket 03a end at 7), `kBloomMinLevelSize = 2`, `kBloomGroup = 16`
(threadgroup edge), `BLOOM_CORRUPT_NONE = 0`, `BLOOM_CORRUPT_WEIGHTS = 1`, `BLOOM_CORRUPT_BORDER = 2`, `BLOOM_CORRUPT_PHASE = 3`.

**Corruption names of this ticket (conventions rule R3; ticket 03a holds them in its closed list, an unknown name is refused
by the parser):**

| name given to `--debug-post-corrupt` | constant | what it changes |
|---|---|---|
| `bloom-weights` | `BLOOM_CORRUPT_WEIGHTS` | the weight of down tap 6 is 0.225 in place of 0.125 (the 13 weights sum to 1.1) |
| `bloom-border-clamp` | `BLOOM_CORRUPT_BORDER` | a texel outside a level reads the nearest edge texel in place of zero, in both steps |
| `bloom-phase` | `BLOOM_CORRUPT_PHASE` | the down filter is centred at `2x + 0.5` in place of `2x + 1` (half a source texel off) |

The mapping from the string to the constant is `bloomCorruptFromName` of ticket 12 (a C++-only header).

`struct GPUBloomLevelParams { u32 srcWidth, srcHeight, dstWidth, dstHeight; float mixWeight; u32 level; u32 corrupt;
u32 pad; }`, 32 bytes (eight 4-byte scalars: `python3 -I -c "print(8*4)"`), with
`PHOSPHOR_STATIC_ASSERT(sizeof(GPUBloomLevelParams) == 32, …)`. It is the parameter word of one bloom pass. By conventions
rule R2 it lives here, in the maths header of the only effect that reads it, is filled by `bloomPassParams` of ticket 12, and
repeats no field of `GPUBloomParams` of ticket 04: the composite kernel reads the strength from `GPUBloomParams::strength`
(ticket 13 binds that block next to this word), and `mixWeight` is the weight of an up pass only (0 in the word of a down
pass, of the composite and of the level view). `pad` is 0. The pass `Post debug view` of a run with
`--debug-post-view bloom-level:<n>` has its own word: source = level n, destination = the output size (ticket 12).

The abstract sampler `Source` (a type the caller supplies, passed by value) has two const member functions:
- `post_f3 tap(float x, float y) const`: the bilinear interpolation of the source level at the continuous coordinate (x, y) in
  texel units of that level (texel centres at integer + 0.5): with `fx = x − 0.5`, `x0 = floor(fx)`, `a = fx − x0` (the same
  for y with `b`), `(1−a)(1−b)·T(x0, y0) + a(1−b)·T(x0+1, y0) + (1−a)b·T(x0, y0+1) + ab·T(x0+1, y0+1)`, where a texel outside
  the level is **zero**;
- `post_f3 tapClamped(float x, float y) const`: the same with a texel outside the level replaced by the nearest edge texel
  (used under `BLOOM_CORRUPT_BORDER` and by the level view).

Functions (all `POST_FN`; those that take a `Source` are `template <typename Source>`):
- `u32 bloomLevelSize(u32 size0, u32 level)`: `s = size0; repeat level + 1 times: s = (s + 1) >> 1` (at most 32 iterations).
  Level −1 is the input of the stage; level n is the output of the n-th down pass.
- `u32 bloomLevelCount(u32 width, u32 height, u32 requested)`: the largest L ≤ min(`requested`, `kBloomMaxLevels`) such that
  `min(bloomLevelSize(width, L − 1), bloomLevelSize(height, L − 1)) >= kBloomMinLevelSize`; 0 when L = 1 already fails.
- `float bloomDownOffsetX(u32 tap)`, `float bloomDownOffsetY(u32 tap)`, `float bloomDownWeight(u32 tap, u32 corrupt)` for
  tap 0 … 12: (−2,−2) 1/32 · (0,−2) 1/16 · (2,−2) 1/32 · (−1,−1) 1/8 · (1,−1) 1/8 · (−2,0) 1/16 · (0,0) 1/8 · (2,0) 1/16 ·
  (−1,1) 1/8 · (1,1) 1/8 · (−2,2) 1/32 · (0,2) 1/16 · (2,2) 1/32 (sum 1, command in ticket 10). Under
  `BLOOM_CORRUPT_WEIGHTS` the weight of tap 6 is 0.225 (sum 1.1).
- `float bloomUpWeight(u32 tap)` for tap = (j + 1)·3 + (i + 1), i, j ∈ {−1, 0, 1}: `(2 − |i|)(2 − |j|) / 16`.
- `float bloomMixWeight(u32 level, u32 levels)`: `k = (levels − 1 − level) / (levels − level)` as float; 0 for
  `level = levels − 1`. For 6 levels: 5/6, 4/5, 3/4, 2/3, 1/2, 0 at level 0 … 5 (every level gets the share 1/6: D04 as
  amended; the proof by unrolling is in ticket 10).
- `post_f3 bloomDownsample(Source source, u32 x, u32 y, u32 corrupt)`: with `c = 1` (0.5 under `BLOOM_CORRUPT_PHASE`),
  `cx = 2x + c`, `cy = 2y + c`: `Σ_{k=0…12} bloomDownWeight(k, corrupt) · source.tap(cx + bloomDownOffsetX(k), cy +
  bloomDownOffsetY(k))`; under `BLOOM_CORRUPT_BORDER` it calls `tapClamped` in place of `tap`.
- `post_f3 bloomUpsample(Source source, u32 x, u32 y, u32 corrupt)`: with `cx = (x + 0.5) · 0.5`, `cy = (y + 0.5) · 0.5`:
  `Σ_{j,i} bloomUpWeight((j + 1)·3 + (i + 1)) · source.tap(cx + i, cy + j)`; `tapClamped` under `BLOOM_CORRUPT_BORDER`.
- `post_f3 bloomCombine(post_f3 down, post_f3 up, float mixWeight)` = `down * (1 − mixWeight) + up * mixWeight`.
- `post_f3 bloomComposite(post_f3 scene, post_f3 bloom, float strength)` = `scene * (1 − strength) + bloom * strength`
  (exactly `scene` at strength 0 and exactly `bloom` at strength 1).
- `post_f3 bloomLevelView(Source source, u32 x, u32 y, u32 srcWidth, u32 srcHeight, u32 dstWidth, u32 dstHeight)` =
  `source.tapClamped((x + 0.5) · srcWidth / dstWidth, (y + 0.5) · srcHeight / dstHeight)`: one level stretched over the
  destination, the image of `--debug-post-view bloom-level:<n>` (open item B8).

Expected values of the twin (typed as literals in the test; each closed form is also printed by `{NPY}
tools/f17_reference_bloom.py literals` of ticket 10, and the commands that computed them are quoted in ticket 10):
- 8×8 source that is (1, 1, 1) at texel (4, 4): the 4×4 downsample times 128 is rows `[0,0,0,0] [0,5,6,1] [0,6,8,2] [0,1,2,1]`.
- 4×4 source that is (1, 1, 1) at texel (1, 1) upsampled onto 8×8: 49/256 at (2, 2) and (3, 3), 35/256 at (1, 2), 9/256 at
  (0, 0), 1/256 at (6, 6), 0 at (7, 7).
- Sizes: `bloomLevelSize(1920, n)` = 960, 480, 240, 120, 60, 30, 15, 8 and `bloomLevelSize(1080, n)` = 540, 270, 135, 68, 34,
  17, 9, 5 for n = 0 … 7; `bloomLevelCount(1920, 1080, 6)` = 6; `bloomLevelCount(64, 64, 8)` = 5; `bloomLevelCount(2, 2, 6)` = 0;
  `bloomLevelCount(1920, 1080, 12)` = 8.
- Corruptions on the 8×8 case, destination (2, 2): `WEIGHTS` 0.0875 (0.0625 + 0.1/4), `PHASE` 0.125 (tap 6 reads texel (4, 4)
  alone); `BORDER` on an 8×8 source that is 1 at texel (0, 0), destination (0, 0): 0.25 (the nine entries of the 6×6 table that
  fall on or before the edge, 32/128) instead of 0.0625
  (`python3 -I -c "print(0.0625+0.1/4, (1+1+2+1+5+6+2+6+8)/128, 8/128)"` → `0.0875 0.25 0.0625`).
- Test sampler on the 2×2 image with texels 1, 2 (top row) and 3, 4: `tap(1, 1)` = 2.5, `tap(0, 0)` = 0.25, `tapClamped(0, 0)`
  = 1.
- Level view of that 2×2 image onto 4×4: 1 at destination (0, 0), 1.75 at (1, 1), 4 at (3, 3)
  (`python3 -I -c "print(.75*.75*1+.25*.75*2+.75*.25*3+.25*.25*4)"` → `1.75`: destination (1, 1) reads coordinate (0.75, 0.75)).
- Combine and composite: `bloomCombine((1, 2, 3), (3, 2, 1), 0.25)` = (1.5, 2, 2.5); `bloomComposite((1, 2, 3), (2, 2, 2),
  0.5)` = (1.5, 2, 2.5), and the sum mutant gives (2, 3, 4).
- Comparison tolerance: relative 1e-6 through `doctest::Approx(v).epsilon(1e-6)` (a sum of 13 float products is within
  13·2^−24 = 7.7e-7, `python3 -I -c "print(13*2**-24)"`), absolute 1e-7 where the expected value is 0.

## Steps
### Step 1 — Header with stubs, twin test, MSL probe (red)
- **Do:** Write `src/renderer/post/bloom_math.h` with the constants and `GPUBloomLevelParams` complete (declarations are not
  stubs) and every function as a stub: the functions returning `u32` or `float` return 0; `bloomDownsample`, `bloomUpsample`
  and `bloomLevelView` return `source.tap(0.0f, 0.0f) * 0.0f`; `bloomCombine` returns `down`; `bloomComposite` returns
  `scene`. Write `tests/f17/test_bloom_math.cpp` with the ten doctest cases of the JSON block. The file defines
  `struct TestBloomSource { u32 width, height; const post_f3 *texels; post_f3 tap(float, float) const;
  post_f3 tapClamped(float, float) const; }` exactly as the abstract sampler of Contracts. Expected values are the literals of
  Contracts, never a call of the function under test. Write `tests/f17/11.cmake` with `f17_add_doctest(11
  test_bloom_math.cpp)`.
- **Red:** `{TESTS} -tc="F17 11:*"` builds and reports `test cases: 10 | 2 passed | 8 failed` (the two that pass test what is
  already complete: the test sampler and the size of the block).
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** a literal of Contracts differs from the output of `{NPY} tools/f17_reference_bloom.py literals` (one of the two
  tickets is wrong: report both values, change neither).

### Step 2 — Tables, sizes, mix weights
- **Do:** Replace the stubs of `bloomLevelSize`, `bloomLevelCount`, the three tap-table functions, `bloomUpWeight`,
  `bloomMixWeight`.
- **Green:** `{TESTS} -tc="F17 11:*"` reports `10 | 5 passed | 5 failed`: `thirteen taps sum to one`, `level sizes and level
  count` and `mix weights give every level the same share` now pass.
- **Stop if:** the block cannot reach 32 bytes with the listed fields.

### Step 3 — The two samplers, the mixes, the corruptions, the view
- **Do:** Replace the stubs of `bloomDownsample`, `bloomUpsample`, `bloomCombine`, `bloomComposite`, `bloomLevelView`.
- **Green:** `{TESTS} -tc="F17 11:*"` reports `test cases: 10 | 10 passed`.
- **Stop if:** the C++ `post_f3` of ticket 05 lacks an operator these functions need (only `+`, `-` and `*` with a scalar
  are used).

### Step 4 — The MSL side compiles the same source
- **Do:** Write `tests/f17/msl/11_bloom_math.metal`. It starts with the first lines of ticket 05, includes first, the header
  among them, then the two using-directives:
  `#include <metal_stdlib>`, `#include "renderer/post/post_prelude.h"`, `#include "renderer/post/post_common_math.h"`,
  `#include "renderer/post/bloom_math.h"`, `using namespace metal;`, `using namespace phosphor;`. After them it defines, at
  global scope, `struct ProbeSource` holding one `texture2d<float, access::read>` whose `tap` and `tapClamped` return
  `float3(0.0f)`, and one kernel `test_bloom_math` that calls every function of the header once and writes the sum to
  element 0 of a `device float*` at buffer 0. Why this order: the header is compiled before `using namespace metal;` (so it
  spells no bare Metal name, ticket 05), and the probe's own code, which sits outside `namespace phosphor`, reaches the
  header's templates and `u32` only through `using namespace phosphor;` (review 11-r2, m1). Register it in `tests/f17/11.cmake` as ctest `f17_11_msl_math` with the helper of ticket 02 (rule R7):
  `f17_add_msl(11 math tests/f17/msl/11_bloom_math.metal)`; the helper wraps the command, the flags and the guard of the
  anchor in `tests/f16/23.cmake`.
- **Green:** ctest `f17_11_msl_math` passes (a compiler run with `-fsyntax-only`: no GPU, no device).
- **Stop if:** the Metal compiler rejects a construct of the header that the C++ compiler needs (report the diagnostic; do not
  fork the function per language).

## Done when
ctest `f17_11_doctest` (`{TESTS} -tc="F17 11:*"` → `10 passed`) and ctest `f17_11_msl_math` pass (writer, L1 and L0). Nothing
in this ticket runs on the GPU.

## Out of scope
Passes, textures and sizes in the graph, and the mapping of the corruption names (ticket 12). The Metal sampler struct, the
kernels and the pipelines (ticket 13). The lens-dirt term and its cover-fit mapping (ticket 14, D04 as amended on 2026-12-17; the level view above is a debug
image, not the dirt). Any firefly weighting (ticket 17).

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 11: thirteen taps sum to one`, which builds and fails by value in step 1 because the stub
  `bloomDownWeight` returns 0 (the sum is 0, not 1); eight cases fail and two pass.
- Command that proves the ticket is written: `{TESTS} -tc="F17 11:*"` reporting 10 passed, then ctest `f17_11_msl_math`.
- Stops: a literal that differs from the reference; the block not 32 bytes; a missing `post_f3` operator; a construct the
  Metal compiler rejects.
