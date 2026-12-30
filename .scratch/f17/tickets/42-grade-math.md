```json plan-ticket
{
 "id": "42",
 "title": "Grade maths: the log2 shaper and its inverse, the texel-centre coordinate of the look LUT and a computed tetrahedral lookup",
 "epic": "F17.4",
 "kind": "kernel",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "05",
   "why": "the header is written with POST_FN, post_f2, post_f3 and the POST_ macros of post_prelude.h"
  },
  {
   "id": "40",
   "why": "step 1 compares the literals of this ticket with the output of the literals subcommand of tools/f17_reference_grade.py before any code is written"
  },
  {
   "id": "02",
   "why": "tests/f17/42.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_42_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D11",
  "D13"
 ],
 "lane": "grading",
 "owns": [
  "src/renderer/post/grade_math.h",
  "tests/f17/test_grade_math.cpp",
  "tests/f17/msl/42_grade_math.metal",
  "tests/f17/42.cmake"
 ],
 "anchors": [
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps for tests/f17/42.cmake"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + \"/\" + relative);",
   "why": "the existing way a doctest reads a source file: the case that checks the clamp in front of the logarithm reads grade_math.h this way"
  },
  {
   "file": "src/renderer/gpu_types.h",
   "find": "#define PHOSPHOR_GPU_CONSTANT inline constexpr",
   "why": "the macro that declares a constant visible to C++ and to MSL, used for the grey point and the corruption bits"
  }
 ],
 "tests": [
  {
   "id": "F17 42: shaper maps middle grey to one half and one stop to one twenty-fourth",
   "level": "L1",
   "mutant": "use a base-10 logarithm in postGradeShape: the value for 0.36 becomes 0.5125429164859993 instead of 0.5416666666666666"
  },
  {
   "id": "F17 42: inputs outside the range clamp to the ends",
   "level": "L1",
   "mutant": "remove both clamps (of the input to [lo, hi] and of the result to [0, 1]): the value for 1000 becomes 1.0183214780414376 instead of 1"
  },
  {
   "id": "F17 42: the shaper clamps its input before the one logarithm of the header",
   "level": "L1",
   "mutant": "remove only the clamp of the input (xc = x) and keep the clamp of the result: every value case except the exponent-clamp case still passes in C++ (std::fmax drops the NaN and the minus infinity of log2; postGradeShape(1e-12, -30, 12) becomes 0 instead of 0.21428571428571427), and this case counts 0 occurrences of 'float xc = POST_MIN(POST_MAX(x, lo), hi);' instead of 1"
  },
  {
   "id": "F17 42: negative components clamp unless grade-abs mirrors them",
   "level": "L1",
   "mutant": "mirror a negative component whatever the corruption mask is: the red result for (-0.18, 0.18, -1) with mask 0 becomes 0.5 instead of 0"
  },
  {
   "id": "F17 42: inverse shaper returns the declared radiance",
   "level": "L1",
   "mutant": "use evMax in place of evMin as the offset of the exponent: postGradeUnshape(0) becomes 737.28 instead of 4.39453125e-05"
  },
  {
   "id": "F17 42: floor, ceiling and inverse shaper clamp their exponent to the stops -21 and 18",
   "level": "L1",
   "mutant": "remove the clamp of the exponent in postGradeUnshape: postGradeUnshape(1.5, -12, 12) becomes 3019898.88 instead of 47185.92 (and removing it from postGradeFloor turns postGradeShape(1e-12, -30, 12) into 0 instead of 0.21428571428571427)"
  },
  {
   "id": "F17 42: LUT position and texel-centre coordinate for size 33",
   "level": "L1",
   "mutant": "return position / size without the half texel in postLutCoord: the coordinate of position 8 becomes 0.24242424242424243 instead of 0.25757575757575757"
  },
  {
   "id": "F17 42: lut-shift moves the position by a quarter texel at one quarter",
   "level": "L1",
   "mutant": "ignore the corruption mask in postLutPosition: the position for u = 0.25 with POST_CORRUPT_LUT_SHIFT stays 8 instead of 7.75"
  },
  {
   "id": "F17 42: cell and fraction fold the last texel into the last cell",
   "level": "L1",
   "mutant": "clamp the cell index to size - 1 in place of size - 2: postLutCell(32, 33) becomes (32, 0) instead of (31, 1)"
  },
  {
   "id": "F17 42: postLutTetra picks the tetrahedron by the order of the fractions",
   "level": "L1",
   "mutant": "exchange offset1 and offset2 in case T1 (f.x >= f.y >= f.z): for f = (0.9, 0.5, 0.2) offset1 becomes (1, 1, 0) instead of (1, 0, 0); and weighting the unsorted fractions (1 - f.x, f.x - f.y, f.y - f.z, f.z) gives (0.8, -0.7, 0.4, 0.5) for f = (0.2, 0.9, 0.5) instead of (0.1, 0.4, 0.3, 0.2); and comparing with > in place of >= in a = f.x >= f.y gives offset1 (0, 1, 0) for the tie f = (0.5, 0.5, 0.2) instead of (1, 0, 0); in b = f.y >= f.z it gives offset2 (1, 0, 1) for the tie f = (0.9, 0.5, 0.5) instead of (1, 1, 0); in c = f.x >= f.z it gives offset1 (0, 0, 1) for the tie f = (0.5, 0.2, 0.5) instead of (1, 0, 0) (minor-pass check m2; > in all three fails all three ties)"
  },
  {
   "id": "F17 42: postLutBlend4 weights the four corners of the tetrahedron",
   "level": "L1",
   "mutant": "drop the term c3 * w.w: the result for f = (0.2, 0.5, 0.9) becomes (0.34, 0.0, 0.7) instead of (0.48, 0.2, 0.7)"
  },
  {
   "id": "F17 42: table lookup reads the red index fastest",
   "level": "L1",
   "mutant": "index the table with b + size * (g + size * r): the lookup of (0.25, 0.5, 0.75) becomes (0.275, 0.5, 0.0) instead of (0.425, 0.25, 0.5); a trilinear blend in place of the tetrahedral one gives (0.425, 0.125, 0.5625)"
  },
  {
   "id": "F17 42: identity table of size 33 returns its input and lut-shift does not",
   "level": "L1",
   "mutant": "multiply by size in place of size - 1 in the correct branch of postLutPosition: the lookup of 0.25 becomes 0.2578125 instead of 0.25"
  },
  {
   "id": "F17 42: corruption names map to their bits",
   "level": "L1",
   "mutant": "return POST_CORRUPT_LUT_SHIFT for the name grade-abs: postGradeCorruptMask(\"grade-abs\") is 8 instead of 16"
  },
  {
   "id": "f17_42_msl_grade_math",
   "level": "L0",
   "mutant": "move postGradeCorruptMask out of the C++-only guard: the Metal compiler run exits nonzero and ctest reports the test failed, with an error that names grade_math.h (std::string_view is not MSL; the exact diagnostic text is not verified and is not part of the check)"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
One header, compiled as C++ and as MSL, holds every formula of the look LUT: the shaper that turns pre-exposed radiance into a
table coordinate, its inverse, the coordinate of a texel centre, a tetrahedral lookup computed in the kernel (four texel
reads), and the two deliberate errors that the device gates use as negative controls.

## Contracts
- Decision D11 (as amended 2026-12-13 and 2026-12-17): working space linear with sRGB primaries, applied to pre-exposed
  radiance (D18) before the tone curve; shaping `u = (log2(x / 0.18) − e_min) / (e_max − e_min)` clamped to [0, 1], each
  component first clamped to the floor `0.18 · 2^e_min` (amendment (2): no `log2(0)` under fast math), which also clamps
  negative components. The table stores **shaped** output values, normally in [0, 1] but unconstrained (amendment (3),
  [R126] §5.7: ticket 41 accepts any finite value); the kernel applies the inverse shaper to the looked-up value, with the
  same `e_min`, `e_max`. An identity table therefore stores `(r, g, b) / (N − 1)` at entry `(r, g, b)`.
- Decision D11 as amended 2026-12-17 (1) and decision D13: the default lookup is **tetrahedral, computed in the kernel**
  (four texel reads, `postLutTetra` and `postLutBlend4` below), because [R126] §7.1 and §8 state that tables are set so
  that tetrahedral interpolation gives correct values and that readers should use it (research `colour-pipeline.md` C9,
  C11, C17); the CPU reference of ticket 40 computes the same. Hardware trilinear filtering is only a candidate that spike
  S1 of ticket P09 measures against it. The maths lives in a header shared by C++ and MSL; the explicit pass (ticket 45) and
  the fused kernel (ticket 52) call the same functions. This header provides the computed form and the coordinate the
  hardware form needs, and the one switch that selects between them (below), so that the explicit kernel and the fused
  kernel can never disagree.
- File `src/renderer/post/grade_math.h`: header-only; includes `renderer/gpu_types.h` (for `u32` and
  `PHOSPHOR_GPU_CONSTANT`, see the anchor) and `renderer/post/post_prelude.h`; everything is inside `namespace phosphor`.
  Functions are `POST_FN`. It uses `POST_MAX(a, b)`, `POST_MIN(a, b)`, `POST_FLOOR(x)`, `POST_LOG2(x)`, `POST_EXP2(x)` and
  never `POST_CLAMP`: the merged prelude defines it as `POST_CLAMP(x, lo, hi)` in both languages (`grep -n "define POST_CLAMP" src/renderer/post/post_prelude.h` prints the MSL and the C++ definition), but this header spells its clamps with `POST_MIN` and `POST_MAX` because the text case of the test counts the spelling `POST_MIN(POST_MAX(x, lo), hi)`. A vector result is built by declaring a local and
  assigning its members (`post_f3 r; r.x = …; r.y = …; r.z = …; return r;`), because ticket 05 names no constructor spelling
  that both compilers accept. The part marked "C++ only" is inside `#ifndef __METAL_VERSION__` and may include
  `<string_view>`.
- The Metal library is built with fast math, under which `log2` of 0 or of a negative number is undefined ([R127] Table 8.2,
  research `tbdr-fusion.md` T22, T26): it must never be evaluated. The clamp of the input to `[lo, hi]` below guarantees it
  (D11 as amended 2026-12-17 (2)), and the exponent clamp of function 1 keeps `lo` a positive normal float for every finite
  `evMin` (ticket 03a accepts any finite pair with `evMin < evMax`). NaN and infinite inputs are outside the contract.
  **This clamp cannot be tested by value in C++ for zero and negative inputs**: without it `log2` returns −∞ or NaN, and
  the clamp of the result (`std::fmin(std::fmax(u, 0.0f), 1.0f)`) turns both into the same 0 the correct code returns (a
  positive input below the floor is caught by value: the exponent-clamp case gets `postGradeShape(1e-12, -30, 12)` = 0
  instead of `0.21428571428571427`, `python3 -I -c "import math; u=(math.log2(1e-12/0.18)+30)/42; print(u, min(max(u,0.0),1.0))"`
  → `-0.1759334750075222 0.0`). So the header spells two
  lines exactly, and one case of the test reads the header as text (the pattern of the anchor in
  `tests/test_decal_sites.cpp`, path `src/renderer/post/grade_math.h` under `PHOSPHOR_SOURCE_DIR`) and requires: the text
  `POST_LOG2(` occurs exactly once in the file; the text `POST_LOG2(xc / POST_GRADE_GREY)` occurs exactly once; the text
  `float xc = POST_MIN(POST_MAX(x, lo), hi);` occurs exactly once and before the `POST_LOG2(`. Comments of the header
  therefore never contain `POST_LOG2(`. Each count is a plain substring count over the whole file text, comments
  included (`std::string::find` in a loop), so no comment of the header repeats any of the three texts.
- Rule R9: this ticket is the first to compile the header as MSL. It owns the probe `tests/f17/msl/42_grade_math.metal`,
  registered as ctest `f17_42_msl_grade_math` by the helper `f17_add_msl` of ticket 02 (`tests/CMakeLists.txt`): `xcrun metal
  -std=metal4.0 -fsyntax-only -Wall -Werror`, the mechanism of the merged probes `tests/f17/msl/06_post_chain_math.metal`
  (`tests/f17/06.cmake`) and `tests/f17/msl/31_shutter_sampling.metal` (`tests/f17/31.cmake`). The helper registers the
  test only when `APPLE AND PHOSPHOR_XCRUN`; otherwise ctest prints `No tests were found`, which is a failure of this
  ticket, never a pass. `{SYNTAX}` (`tools/syntax_check_macos.sh`) is not a check of this ticket: it compiles only
  `src/platform/metal/*.cpp`, `src/app/*.cpp`, `src/imgui/*.cpp` and `src/main.cpp`, and none of them includes
  `grade_math.h`; the header's C++ compile is proven by the `phosphor_tests` build (its test file includes it) and its MSL
  compile by the probe. The probe includes the header BEFORE `using namespace metal;`, which is the
  position the shaders of tickets 45 and 52 use (ticket 05: a shared header is compiled before the `using` line, which
  is why the prelude macros are spelled `metal::…`).

Constants and the lookup switch:

```
#ifndef POST_GRADE_HARDWARE_TRILINEAR
#define POST_GRADE_HARDWARE_TRILINEAR 0                          // 0: computed tetrahedral lookup (D11). 1 only after spike S1
#endif
PHOSPHOR_GPU_CONSTANT float POST_GRADE_GREY        = 0.18f;     // scene-linear middle grey, the origin of the stop scale
PHOSPHOR_GPU_CONSTANT float POST_GRADE_EXP_MIN     = -21.0f;    // stops: 0.18 * 2^-21 is the smallest whole stop >= 2^-24
PHOSPHOR_GPU_CONSTANT float POST_GRADE_EXP_MAX     = 18.0f;     // stops: 0.18 * 2^18 = 47185.92 is below 65504
PHOSPHOR_GPU_CONSTANT u32   POST_CORRUPT_LUT_SHIFT = 1u << 3;   // --debug-post-corrupt lut-shift
PHOSPHOR_GPU_CONSTANT u32   POST_CORRUPT_GRADE_ABS = 1u << 4;   // --debug-post-corrupt grade-abs
```

Bits 0, 1 and 2 of the same mask belong to ticket 43. The two exponent bounds are a declared design choice of this ticket
(D11 leaves the output range open once table values are unconstrained): 18 is the largest whole stop whose radiance a half
float holds, −21 the smallest whole stop whose radiance is at least the smallest positive half float, computed by
`python3 -c "print(0.18*2**18, 0.18*2**19, 65504.0, 0.18*2**-21, 0.18*2**-22, 2.0**-24)"` →
`47185.92 94371.84 65504.0 8.58306884765625e-08 4.291534423828125e-08 5.960464477539063e-08`. With a stop range inside
[−21, 18] (the default −12 … 12, the range −4 … 4 of gate GRD-3) and a table inside [0, 1] the clamps change nothing. The two corruption names of this ticket, `lut-shift` and `grade-abs`,
are members of the closed list of `--debug-post-corrupt` that ticket 03a freezes (conventions rule R3).

`POST_GRADE_HARDWARE_TRILINEAR` is a preprocessor macro, not a constant, because it selects which texture call a kernel
compiles. Its value is 0 in this ticket. No kernel defines it elsewhere; the kernels of tickets 45 and 52 test it with `#if`.
Its test is the site test of ticket 45 (a header constant cannot fail against a stub, so it has no case here).

Symbols: `x` one colour component of pre-exposed radiance (dimensionless, 0.18 = middle grey); `evMin`, `evMax` in stops
relative to 0.18 (`GPUDisplayOpsParams::lutEvMin`, `lutEvMax`, defaults −12 and +12, `evMin < evMax`); `u` a shaped value in
[0, 1]; `v` a looked-up shaped value (in [0, 1] for a table inside [0, 1], any finite value otherwise); `size` = N, texels per axis: the size read from the `.cube` file (17, 33 or 65 in the engine; a kernel takes it
from the width of the 3D texture, `lut.get_width()`; no parameter block carries it, conventions rule R1); the functions accept
any `size >= 2`; `position` a continuous texel index in [0, N − 1] (texel i is at position i); `corrupt` the corruption mask.

Functions, exact formulas:

1. `float postGradeFloor(float evMin)` = `POST_GRADE_GREY * POST_EXP2(POST_MAX(evMin, POST_GRADE_EXP_MIN))`;
   `float postGradeCeil(float evMax)` = `POST_GRADE_GREY * POST_EXP2(POST_MIN(evMax, POST_GRADE_EXP_MAX))`. These are the
   smallest and largest radiance the table can address; the floor is a positive normal float for every finite `evMin`.
2. `float postGradeShape(float x, float evMin, float evMax)`:
   `lo = postGradeFloor(evMin)`, `hi = postGradeCeil(evMax)`, `xc = POST_MIN(POST_MAX(x, lo), hi)`,
   `u = (POST_LOG2(xc / POST_GRADE_GREY) - evMin) / (evMax - evMin)`, return `POST_MIN(POST_MAX(u, 0.0f), 1.0f)`.
   Because `lo > 0`, `POST_MAX(x, lo)` is the clamp of negatives to 0 followed by the clamp to the floor.
3. `post_f3 postGradeShape3(post_f3 rgb, float evMin, float evMax, u32 corrupt)`: per component `c`:
   `x = ((corrupt & POST_CORRUPT_GRADE_ABS) != 0u && c < 0.0f) ? -c : c`, then `postGradeShape(x, evMin, evMax)`.
4. `float postGradeUnshape(float v, float evMin, float evMax)` =
   `POST_GRADE_GREY * POST_EXP2(POST_MIN(POST_MAX(evMin + v * (evMax - evMin), POST_GRADE_EXP_MIN), POST_GRADE_EXP_MAX))`;
   `post_f3 postGradeUnshape3(post_f3 v, float evMin, float evMax)` applies it per component. `v` may lie outside [0, 1]
   (a table value is unconstrained, and the lookup is a weighted mean of table values); the exponent clamp keeps the result
   finite and inside the half-float range for any `v` (without it a table value of 1.5 at the default stops gives
   `0.18 · 2^24` = 3019898.88, beyond 65504).
5. `float postLutPosition(float u, u32 size, u32 corrupt)`: with `n = float(size)`: when
   `(corrupt & POST_CORRUPT_LUT_SHIFT) == 0u` return `u * (n - 1.0f)` (u = 0 is the centre of texel 0, u = 1 the centre of
   texel N − 1); otherwise return `POST_MIN(POST_MAX(u * n - 0.5f, 0.0f), n - 1.0f)` (the deliberate error: `u` used as a
   normalised texture coordinate, which stretches the table by N / (N − 1) about its middle).
6. `float postLutCoord(float position, u32 size)` = `(position + 0.5f) / float(size)`: the normalised 3D texture coordinate
   at which a linear sampler with clamp-to-edge addressing returns the interpolation at `position`.
7. `post_f2 postLutCell(float position, u32 size)`: `i0 = POST_MIN(POST_FLOOR(position), float(size) - 2.0f)`; result
   `x = i0` (index of the lower texel, an integer stored in a float), `y = position - i0` (fraction in [0, 1]).
8. The tetrahedron of a cell. The header declares, in both languages,
   `struct PostLutTetra { post_f3 offset1; post_f3 offset2; post_f4 weight; };` and
   `PostLutTetra postLutTetra(post_f3 f)`, where `f` is the fraction of the table position inside its cell on each axis
   (red `f.x`, green `f.y`, blue `f.z`, each in [0, 1]: the `y` members of the three `postLutCell` results). The cell is
   split into the six tetrahedra that all contain its corners (0, 0, 0) and (1, 1, 1); the one that contains `f` is
   chosen by the order of the three fractions, with exactly the three comparisons `a = f.x >= f.y`, `b = f.y >= f.z`,
   `c = f.x >= f.z` and the chain `if (a && b) … else if (a && c) … else if (a) … else if (b && c) … else if (b) … else …`,
   whose six branches are, in this order:

   | case | branch | order of the fractions | `offset1` | `offset2` | `(s0, s1, s2)` |
   |---|---|---|---|---|---|
   | T1 | `a && b` | r ≥ g ≥ b | (1, 0, 0) | (1, 1, 0) | (f.x, f.y, f.z) |
   | T2 | `a && c` | r ≥ b > g | (1, 0, 0) | (1, 0, 1) | (f.x, f.z, f.y) |
   | T3 | `a` | b > r ≥ g | (0, 0, 1) | (1, 0, 1) | (f.z, f.x, f.y) |
   | T4 | `b && c` | g > r ≥ b | (0, 1, 0) | (1, 1, 0) | (f.y, f.x, f.z) |
   | T5 | `b` | g ≥ b > r | (0, 1, 0) | (0, 1, 1) | (f.y, f.z, f.x) |
   | T6 | otherwise | b > g > r | (0, 0, 1) | (0, 1, 1) | (f.z, f.y, f.x) |

   then `weight.x = 1.0f - s0`, `weight.y = s0 - s1`, `weight.z = s1 - s2`, `weight.w = s2`: the barycentric weights of
   the corners (0, 0, 0), `offset1`, `offset2` and (1, 1, 1), each in [0, 1], summing to 1. Every offset component is
   `0.0f` or `1.0f`, assigned member by member. A tie (two equal fractions) takes the earlier branch; both tetrahedra that
   share the tie plane give the same value there, so the choice changes only the rounding.
   Source: [R126] §7.1 and §8 name tetrahedral interpolation (research `colour-pipeline.md` C9, C11, C17) and do not spell
   the subdivision; the six tetrahedra around the main diagonal, chosen by the order of the fractions, are the usual form
   and a declared design choice of D11 as amended 2026-12-17 (1) (the round-2 note of this lane asks P03 for a primary key).
   Checked with a standard-library model on 2026-12-18 (script in the round-2 note of this lane): it returns the eight
   corners exactly, reproduces an affine table to 2.2e-16, has no jump larger than the perturbation across a tie plane, and
   equals the trilinear blend on a table whose three channels each depend on their own axis only.
9. `post_f3 postLutBlend4(post_f3 c0, post_f3 c1, post_f3 c2, post_f3 c3, post_f4 w)` =
   `c0 * w.x + c1 * w.y + c2 * w.z + c3 * w.w`, evaluated left to right; `c0` is the texel at the lower corner of the cell,
   `c1` the texel at `offset1`, `c2` at `offset2`, `c3` at the corner (1, 1, 1).
10. C++ only: `inline post_f3 postLutLookupTable(const float *rgb, u32 size, post_f3 u, u32 corrupt)`: `rgb` holds
    `3 * size³` floats, entry (r, g, b) at `3 * (r + size * (g + size * b))` (the layout of `CubeLut::rgb`, ticket 41). For
    each axis `cell = postLutCell(postLutPosition(u.<axis>, size, corrupt), size)`; `i = (u32(cx.x), u32(cy.x),
    u32(cz.x))`; `t = postLutTetra(f)` with `f = (cx.y, cy.y, cz.y)`; the four corners are the entries `i`,
    `i + (u32(t.offset1.x), u32(t.offset1.y), u32(t.offset1.z))`, the same with `offset2`, and `i + (1, 1, 1)`; return
    `postLutBlend4(c0, c1, c2, c3, t.weight)`.
11. C++ only: `inline u32 postGradeCorruptMask(std::string_view name)`: `POST_CORRUPT_LUT_SHIFT` for `"lut-shift"`,
    `POST_CORRUPT_GRADE_ABS` for `"grade-abs"`, 0 for any other string.

How a kernel uses them (tickets 45 and 52; stated here so that the order is unambiguous): `size = lut.get_width()`;
`u = postGradeShape3(rgb, evMin, evMax, corrupt)`; under `#if POST_GRADE_HARDWARE_TRILINEAR == 0` (the computed tetrahedral
form, the default): three cells `cx`, `cy`, `cz`, `i0 = uint3(uint(cx.x), uint(cy.x), uint(cz.x))`,
`t = postLutTetra(float3(cx.y, cy.y, cz.y))`, four `read` calls on the 3D texture at `i0`, `i0 + uint3(t.offset1)`,
`i0 + uint3(t.offset2)` and `i0 + uint3(1, 1, 1)`, `v = postLutBlend4(…, t.weight)`; under `#else` (the hardware trilinear
candidate of spike S1): `v = lut.sample(linearClamp, float3(postLutCoord(postLutPosition(u.x, size, corrupt), size),
…)).rgb`; then `out = postGradeUnshape3(v, evMin, evMax)`.

Range policy that follows from the formulas (gate GRD-3 measures it): with an identity table a component below
`postGradeFloor(evMin)`, zero or negative, leaves the grade equal to the floor; a component above `postGradeCeil(evMax)`
leaves equal to the ceiling; a component inside is unchanged up to rounding. Outside the stops [−21, 18] the floor, the
ceiling and the inverse shaper are held at `0.18 · 2^−21` and `0.18 · 2^18`.

Reference values (float64; the tests compare the `float` results with `doctest::Approx(expected).epsilon(1e-5)`, and with
`==` where the expected value is 0, 1, 7.75, 8, 16 or 32):

- Exponent clamp, computed by
  `python3 -c "print(0.18*2**18, 0.18*2**-21, 0.18*2**24, 0.18*2**-30, (-21+30)/42)"` →
  `47185.92 8.58306884765625e-08 3019898.88 1.6763806343078613e-10 0.21428571428571427`: `postGradeUnshape(1.5, -12, 12)` =
  `postGradeCeil(30)` = `47185.92`; `postGradeUnshape(-0.5, -12, 12)` = `postGradeFloor(-30)` = `8.58306884765625e-08`;
  `postGradeShape(1e-12, -30, 12)` = `0.21428571428571427` (the floor is held at stop −21, so u = (−21 + 30) / 42); without
  the clamps the first is `3019898.88`, the floor `1.6763806343078613e-10` and the shaped value 0.
- Shaper and inverse, computed by
  `python3 -c "import math; G=0.18; s=lambda x,a=-12.0,b=12.0:(math.log2(min(max(x,G*2**a),G*2**b)/G)-a)/(b-a); print([s(x) for x in (0.18,0.36,0.045,1.0,4.0,100.0,0.0,-1.0,1000.0)]); print([G*2**(-12+v*24) for v in (0.0,0.25,0.5,0.75,1.0)]); print(s(0.36,-4.0,4.0), G*2**-4, G*2**4)"`:
  shape of 0.18, 0.36, 0.045, 1, 4, 100, 0, −1, 1000 at (−12, 12) = `0.5, 0.5416666666666666, 0.4166666666666667,
  0.6030804661805171, 0.6864137995138505, 0.8799078074211307, 0.0, 0.0, 1.0`; unshape of 0, 0.25, 0.5, 0.75, 1 =
  `4.39453125e-05, 0.0028125, 0.18, 11.52, 737.28` (the first is the floor, the last the ceiling); at (−4, 4) shape(0.36) =
  `0.625`, floor `0.01125`, ceiling `2.88` (so shape(0.005, −4, 4) is 0 and shape(3.0, −4, 4) is 1 by the clamp).
- Mutant values of the first two tests, computed by
  `python3 -c "import math; print((math.log10(0.36/0.18)+12)/24, (math.log2(1000/0.18)+12)/24)"` →
  `0.5125429164859993 1.0183214780414376`.
- Positions and coordinates for size 33, computed by
  `python3 -c "print([(u*32, (u*32+0.5)/33, min(max(u*33-0.5,0.0),32.0)) for u in (0.0,0.25,0.5,1.0)]); print(8/33)"`:
  for u = 0, 0.25, 0.5, 1: position `0.0, 8.0, 16.0, 32.0`; coordinate `0.015151515151515152, 0.25757575757575757, 0.5,
  0.9848484848484849`; position with `lut-shift` `0.0, 7.75, 16.0, 32.0`; coordinate mutant `0.24242424242424243`.
- Cells, computed by `python3 -c "print(0.6030804661805171*32, 0.6030804661805171*32-19, 7.75-7, 32.0-31)"` →
  `19.29857491777655 0.29857491777654843 0.75 1.0`: `postLutCell(19.29857491777655, 33)` = (19, 0.29857491777654843),
  `postLutCell(7.75, 33)` = (7, 0.75), `postLutCell(32.0, 33)` = (31, 1), `postLutCell(0.0, 33)` = (0, 0).
- Tetrahedron, blend and table lookup with the eight corners `c(r, g, b) = (0.1 r + 0.2 g + 0.4 b, r · g, b · (1 − r))`
  for r, g, b in {0, 1}, that is, in table order (red fastest), `(0, 0, 0), (0.1, 0, 0), (0.2, 0, 0), (0.3, 1, 0),
  (0.4, 0, 1), (0.5, 0, 0), (0.6, 0, 1), (0.7, 1, 0)`; for the six orders of the fractions (0.2, 0.5, 0.9), computed by
  `python3 -I -c "import itertools; c=lambda r,g,b:(0.1*r+0.2*g+0.4*b,float(r*g),b*(1.0-r)); W=lambda f:(lambda a,b,d:((1,0,0),(1,1,0),(f[0],f[1],f[2])) if a and b else ((1,0,0),(1,0,1),(f[0],f[2],f[1])) if a and d else ((0,0,1),(1,0,1),(f[2],f[0],f[1])) if a else ((0,1,0),(1,1,0),(f[1],f[0],f[2])) if b and d else ((0,1,0),(0,1,1),(f[1],f[2],f[0])) if b else ((0,0,1),(0,1,1),(f[2],f[1],f[0])))(f[0]>=f[1],f[1]>=f[2],f[0]>=f[2]); X=lambda f:(lambda o1,o2,s:(o1,o2,(1-s[0],s[0]-s[1],s[1]-s[2],s[2])))(*W(f)); B=lambda k,f:(lambda o1,o2,w:tuple(k(0,0,0)[i]*w[0]+k(*o1)[i]*w[1]+k(*o2)[i]*w[2]+k(1,1,1)[i]*w[3] for i in range(3)))(*X(f)); P=list(itertools.permutations((0.2,0.5,0.9))); print(P); print([X(p) for p in P]); print([B(c,p) for p in P]); print(B(c,(0.25,0.5,0.75)), B(lambda r,g,b:c(b,g,r),(0.25,0.5,0.75)))"`,
  which printed, for f = (0.2, 0.5, 0.9), (0.2, 0.9, 0.5), (0.5, 0.2, 0.9), (0.5, 0.9, 0.2), (0.9, 0.2, 0.5),
  (0.9, 0.5, 0.2) (cases T6, T5, T3, T4, T2, T1):
  - `postLutTetra` offsets `((0,0,1),(0,1,1))`, `((0,1,0),(0,1,1))`, `((0,0,1),(1,0,1))`, `((0,1,0),(1,1,0))`,
    `((1,0,0),(1,0,1))`, `((1,0,0),(1,1,0))`, and the same weights for all six,
    `(0.09999999999999998, 0.4, 0.3, 0.2)` (the sorted fractions are the same);
  - `postLutBlend4` of the four corners `(0.4800000000000001, 0.2, 0.7)`, `(0.4, 0.2, 0.3)`,
    `(0.45000000000000007, 0.2, 0.4)`, `(0.31000000000000005, 0.5, 0.0)`, `(0.33, 0.2, 0.0)`, `(0.27, 0.5, 0.0)`;
  - the lookup of u = (0.25, 0.5, 0.75) in the 2-per-axis table (position = u, cell 0, fraction u)
    `(0.42500000000000004, 0.25, 0.5)`, and with the table indexed blue-fastest `(0.275, 0.5, 0.0)`.
  - the tie f = (0.5, 0.5, 0.2) (red = green): `postLutTetra` takes T1, offsets `((1,0,0),(1,1,0))`, weights
    `(0.5, 0.0, 0.3, 0.2)`; with `>` in place of `>=` it takes T4, offsets `((0,1,0),(1,1,0))` and the same weights, computed by
    `python3 -I -c "W=lambda f,ge:(lambda a,b,d:((1,0,0),(1,1,0),(f[0],f[1],f[2])) if a and b else ((1,0,0),(1,0,1),(f[0],f[2],f[1])) if a and d else ((0,0,1),(1,0,1),(f[2],f[0],f[1])) if a else ((0,1,0),(1,1,0),(f[1],f[0],f[2])) if b and d else ((0,1,0),(0,1,1),(f[1],f[2],f[0])) if b else ((0,0,1),(0,1,1),(f[2],f[1],f[0])))(ge(f[0],f[1]),ge(f[1],f[2]),ge(f[0],f[2])); X=lambda f,ge:(lambda o1,o2,s:(o1,o2,(1-s[0],s[0]-s[1],s[1]-s[2],s[2])))(*W(f,ge)); f=(0.5,0.5,0.2); print(X(f,lambda p,q:p>=q)); print(X(f,lambda p,q:p>q))"`
    → `((1, 0, 0), (1, 1, 0), (0.5, 0.0, 0.3, 0.2))` and `((0, 1, 0), (1, 1, 0), (0.5, 0.0, 0.3, 0.2))`. That tie
    turns red only a strict `a`; a strict `b` or `c` still takes T1 there. Two more ties, one per remaining comparison
    (minor-pass check m2): f = (0.9, 0.5, 0.5) (green = blue) takes T1, offsets `((1,0,0),(1,1,0))`, weights
    `(0.09999999999999998, 0.4, 0.0, 0.5)`, and with a strict `b` takes T2, offset2 `(1,0,1)`; f = (0.5, 0.2, 0.5)
    (red = blue) takes T2, offsets `((1,0,0),(1,0,1))`, weights `(0.5, 0.0, 0.3, 0.2)`, and with a strict `c` takes T3,
    offset1 `(0,0,1)` (the weights are the same in both branches of each tie), computed by
    `python3 -I -c "W=lambda f,ga,gb,gc:(lambda a,b,d:((1,0,0),(1,1,0),(f[0],f[1],f[2])) if a and b else ((1,0,0),(1,0,1),(f[0],f[2],f[1])) if a and d else ((0,0,1),(1,0,1),(f[2],f[0],f[1])) if a else ((0,1,0),(1,1,0),(f[1],f[0],f[2])) if b and d else ((0,1,0),(0,1,1),(f[1],f[2],f[0])) if b else ((0,0,1),(0,1,1),(f[2],f[1],f[0])))(ga(f[0],f[1]),gb(f[1],f[2]),gc(f[0],f[2])); X=lambda f,*g:(lambda o1,o2,s:(o1,o2,(1-s[0],s[0]-s[1],s[1]-s[2],s[2])))(*W(f,*g)); ge=lambda p,q:p>=q; gt=lambda p,q:p>q; [print(X(f,ge,ge,ge), X(f,*m)[:2]) for f,m in (((0.9,0.5,0.5),(ge,gt,ge)),((0.5,0.2,0.5),(ge,ge,gt)))]"`
    → `((1, 0, 0), (1, 1, 0), (0.09999999999999998, 0.4, 0.0, 0.5)) ((1, 0, 0), (1, 0, 1))` and
    `((1, 0, 0), (1, 0, 1), (0.5, 0.0, 0.3, 0.2)) ((0, 0, 1), (1, 0, 1))`. The weights 0 of the three ties are exact in
    `float` (a difference of two equal fractions) and compared with `==`.
  Mutant values: `python3 -I -c "c=lambda r,g,b:(0.1*r+0.2*g+0.4*b,float(r*g),b*(1.0-r)); w=(1-0.9,0.9-0.5,0.5-0.2,0.2); print(tuple(c(0,0,0)[i]*w[0]+c(0,0,1)[i]*w[1]+c(0,1,1)[i]*w[2] for i in range(3)), (1-0.2,0.2-0.9,0.9-0.5,0.5))"`
  → `(0.3400000000000001, 0.0, 0.7) (0.8, -0.7, 0.4, 0.5)`: the blend without `c3 * w.w` for (0.2, 0.5, 0.9), and the
  weights of the unsorted fractions of (0.2, 0.9, 0.5). The trilinear blend of the previous draft gives
  `(0.42500000000000016, 0.125, 0.5625)` at u = (0.25, 0.5, 0.75) (command of ticket 40): only the first channel, which is
  affine in (r, g, b), agrees.
- Identity table of size 33 (entry (r, g, b) = (r / 32, g / 32, b / 32)), u = (0.6030804661805171, 0.25, 0.9); the table is
  affine in (r, g, b), so the tetrahedral lookup returns the same values as any exact interpolation; computed by
  `python3 -c "import math; N=33; P=lambda u,s:min(max(u*N-0.5,0.0),N-1.0) if s else u*(N-1); V=lambda u,s:(lambda p:(lambda i:i/(N-1)+(p-i)/(N-1))(min(math.floor(p),N-2)))(P(u,s)); print([V(u,False) for u in (0.6030804661805171,0.25,0.9)], [V(u,True) for u in (0.6030804661805171,0.25,0.9)])"`:
  the lookup returns `[0.6030804661805171, 0.25, 0.9]`; with `POST_CORRUPT_LUT_SHIFT`
  `[0.6063017307486583, 0.2421875, 0.9125]`; with the mutant of the identity case (size in place of size − 1) the second component is `0.2578125`
  (`python3 -c "print(8.25/32)"` → `0.2578125`).

The bound of the identity error of the whole grade on stored half-float values is **not** a number of this ticket:
`open:rehearsal record .scratch/f17/rehearsal/GRD-1.json of ticket 40 for the computed tetrahedral lookup; spike S1 of
ticket P09 for the hardware trilinear candidate`.

## Steps
### Step 1 — Literals against the reference, stubs and tests
- **Do:** Run `{NPY} tools/f17_reference_grade.py literals` and compare every reference value of Contracts that has a key in
  its JSON output with the value under that key: `exponent_clamp`, `shape`, `unshape`, `lut_position`, `lut_coord`,
  `lut_shift_position`, `tetra`, `blend`, `table_lookup`, `identity33` (ticket 40, "Command line"). The comparison is one
  command run from the worktree root: it imports the merged module, calls its `literals()` and compares, key by key, every
  number of the value part of each entry (offsets, weights and components flattened in order; `None` and strings skipped)
  with the Contracts literal, "12 significant digits" meaning a relative difference of at most 1e-12 (for an expected 0,
  an absolute value of at most 1e-12):
  `{NPY} -c "import math, sys; sys.path.insert(0, 'tools'); import f17_reference_grade as m; d = m.literals(); F = lambda v: [x for y in v for x in F(y)] if isinstance(v, (list, tuple)) else ([] if v is None or isinstance(v, str) else [float(v)]); W = (0.09999999999999998, 0.4, 0.3, 0.2); E = {'exponent_clamp': [8.58306884765625e-08, 8.58306884765625e-08, 47185.92, 47185.92, 0.21428571428571427], 'shape': [0.5, 0.5416666666666666, 0.4166666666666667, 0.6030804661805171, 0.6864137995138505, 0.8799078074211307, 0.0, 0.0, 1.0, 0.625], 'unshape': [4.39453125e-05, 0.0028125, 0.18, 11.52, 737.28], 'lut_position': [0.0, 8.0, 16.0, 32.0], 'lut_coord': [0.015151515151515152, 0.25757575757575757, 0.5, 0.9848484848484849], 'lut_shift_position': [0.0, 7.75, 16.0, 32.0], 'tetra': [x for o in ((0, 0, 1, 0, 1, 1), (0, 1, 0, 0, 1, 1), (0, 0, 1, 1, 0, 1), (0, 1, 0, 1, 1, 0), (1, 0, 0, 1, 0, 1), (1, 0, 0, 1, 1, 0)) for x in o + W], 'blend': [0.4800000000000001, 0.2, 0.7, 0.4, 0.2, 0.3, 0.45000000000000007, 0.2, 0.4, 0.31000000000000005, 0.5, 0.0, 0.33, 0.2, 0.0, 0.27, 0.5, 0.0], 'table_lookup': [0.42500000000000004, 0.25, 0.5], 'identity33': [0.6030804661805171, 0.25, 0.9, 0.6063017307486583, 0.2421875, 0.9125]}; R = {k: F([r[1] for r in d[k]]) for k in E}; bad = [(k, 'count', len(R[k]), len(E[k])) for k in E if len(R[k]) != len(E[k])] + [(k, i, a, e) for k in E for i, (a, e) in enumerate(zip(R[k], E[k])) if not (abs(a - e) <= 1e-12 * abs(e) if e else abs(a) <= 1e-12)]; [print('MISMATCH', *b) for b in bad]; print('literals:', sum(len(E[k]) for k in E), 'compared,', len(bad), 'mismatched'); sys.exit(1 if bad else 0)"`.
  It prints one line `MISMATCH <key> <index> <reference> <ticket>` per difference (or per key whose count differs), then
  `literals: <n> compared, <m> mismatched`, and exits 1 when `<m>` is not 0 (a missing key raises `KeyError`, also a
  nonzero exit). Run on 2026-12-20 against a standard-library stand-in that returns the Contracts literals in the structure
  of `literals()`, it printed `literals: 119 compared, 0 mismatched` with exit 0; with the first literal perturbed by a
  relative 1e-11 it printed `MISMATCH exponent_clamp 0 8.58306884774208e-08 8.58306884765625e-08` and exited 1. The values without a
  key are not compared: the cells of `postLutCell` (derived from `lut_position` by floor and fraction), the three tie points
  of `postLutTetra`, the coordinate mutant and the mutant values of the JSON block. Then write `src/renderer/post/grade_math.h` with the switch, the five
  constants, the struct `PostLutTetra` and every function of Contracts as a stub: a `float` function returns `0.0f`, a
  `post_f2` or `post_f3` function returns a local whose members are all assigned `0.0f`, `postLutTetra` returns a local
  whose ten members are all assigned `0.0f`, `postGradeCorruptMask` returns `0u`. Write `tests/f17/42.cmake` (in this
  step one line: `f17_add_doctest(42 test_grade_math.cpp)`) and `tests/f17/test_grade_math.cpp` with the fourteen doctest
  cases of the JSON block (every `id` that starts with `F17 42:`), named exactly as their `id`, each expected value typed as
  a literal from Contracts; the case "the shaper clamps its input before the one logarithm of the header" is the text check
  of Contracts. The case "inputs outside the range clamp to the ends" must contain the check of 1000 → 1 and the case "negative
  components clamp unless grade-abs mirrors them" the check of the green component 0.18 → 0.5, so that neither passes
  against a function that returns 0. The `postLutTetra` case checks the two offsets and the four weights for all six
  orders of (0.2, 0.5, 0.9) and for the three ties (Contracts): f = (0.5, 0.5, 0.2) (offsets (1, 0, 0), (1, 1, 0),
  weights (0.5, 0, 0.3, 0.2)), f = (0.9, 0.5, 0.5) (offsets (1, 0, 0), (1, 1, 0), weights (0.09999999999999998, 0.4, 0,
  0.5)) and f = (0.5, 0.2, 0.5) (offsets (1, 0, 0), (1, 0, 1), weights (0.5, 0, 0.3, 0.2)); the `postLutBlend4` case passes, for each of the six
  orders, the corners `c(0, 0, 0)`, `c(offset1)`, `c(offset2)`, `c(1, 1, 1)` of the eight-corner table of Contracts, with
  the offsets of that order and the weights typed as literals from the `postLutTetra` bullet of Contracts; it does not call
  `postLutTetra` (so it tests function 9 alone), and checks the six results.
- **Red:** after `tools/f16_build.sh f16-writer` exits 0 (the writer build of conventions "Commands in tickets"),
  `{TESTS} -tc="F17 42:*"` reports `test cases: 14 | 0 passed | 14 failed` (the first
  case reports `postGradeShape(0.18f, -12, 12)` == 0 where 0.5 is expected; the text case counts 0 occurrences of
  `POST_LOG2(` in the stub header where 1 is expected; the `postLutTetra` case gets offset1 (0, 0, 0) where (0, 0, 1) is
  expected).
- **Green:** the comparison command of Do prints `0 mismatched` and exits 0; the cases turn green in steps 2 and 3.
- **Stop if:** the comparison command prints a `MISMATCH` line or exits nonzero (a keyed literal of Contracts differs from
  the reference output beyond 12 significant digits, or a key is missing; one of the two is wrong: report the line, write
  no code); or the red run reports fewer than 14 failed cases (a case
  passes against the stubs: report its name).

### Step 2 — Shaper, inverse and positions
- **Do:** Replace the stubs of functions 1 to 7 of Contracts.
- **Green:** `{TESTS} -tc="F17 42:*"` reports `test cases: 14 | 9 passed | 5 failed` (the tetrahedron, the blend, the two
  table cases and the names case still fail against their stubs; the text case and the exponent-clamp case are green from
  this step on).
- **Stop if:** the prelude of ticket 05 lacks one of `POST_MAX`, `POST_MIN`, `POST_FLOOR`, `POST_LOG2`, `POST_EXP2`, or
  `post_f2` / `post_f3` members cannot be assigned one by one in C++.

### Step 3 — Tetrahedron, blend, table lookup and names
- **Do:** Replace the stubs of functions 8 to 11. In the identity case build the 33³ table in the test with a triple
  loop (blue outer, green middle, red inner) and compare the three components with the literals.
- **Green:** `{TESTS} -tc="F17 42:*"` reports `test cases: 14 | 14 passed | 0 failed`.
- **Stop if:** the identity lookup differs from its input by more than 1e-5 relative with the formulas of Contracts (the
  cell, tetrahedron or blend definition is wrong: report the three values); or a tie of two fractions selects a branch
  other than the earlier one of the chain (the `postLutTetra` case gets offset1 (0, 1, 0) where (1, 0, 0) is expected
  for the tie f = (0.5, 0.5, 0.2): comparison `a` is not `>=`; offset2 (1, 0, 1) where (1, 1, 0) is expected for
  f = (0.9, 0.5, 0.5): `b` is not `>=`; offset1 (0, 0, 1) where (1, 0, 0) is expected for f = (0.5, 0.2, 0.5): `c` is not
  `>=`; report the case).

### Step 4 — The same text as MSL
- **Do:** Check that the header uses no C++-only construct outside the `#ifndef __METAL_VERSION__` part: no `std::`, no
  references, no `auto`, no brace initialisation of vectors, casts only as `float(…)` and `u32(…)`. Write
  `tests/f17/msl/42_grade_math.metal` after the pattern of `tests/f16/msl/23_opaque_pyramid_math.metal`, starting with the
  first lines of ticket 05 in this order: `#include <metal_stdlib>`, `#include "renderer/post/post_prelude.h"`,
  `#include "renderer/post/post_common_math.h"`, `#include "renderer/post/grade_math.h"`, `using namespace metal;`,
  `using namespace phosphor;`, then one kernel
  `kernel void test_grade_math(device float *out [[buffer(0)]], constant float4 &in [[buffer(1)]], constant uint4 &bits [[buffer(2)]])`.
  With `float3 rgb = in.xyz;`, `u32 size = bits.x;`, `u32 corrupt = bits.y;` (inputs read from buffers, so that nothing
  folds away) it calls every MSL-visible function once and both corruption branches: `postGradeFloor(in.w)`,
  `postGradeCeil(in.w)`, `postGradeShape(in.x, in.z, in.w)`, `postGradeShape3(rgb, in.z, in.w, corrupt)`,
  `postGradeShape3(rgb, in.z, in.w, POST_CORRUPT_GRADE_ABS)`, `postGradeUnshape(in.x, in.z, in.w)`,
  `postGradeUnshape3(rgb, in.z, in.w)`, `postLutPosition(in.x, size, corrupt)`,
  `postLutPosition(in.x, size, POST_CORRUPT_LUT_SHIFT)`, `postLutCoord(in.x, size)`, `postLutCell(in.x, size)`,
  `PostLutTetra t = postLutTetra(rgb);`, `postLutBlend4(rgb, rgb + t.offset1, rgb + t.offset2, rgb, t.weight)`, and writes
  the sum of the first components of the results (the `.x` member of each `post_f2` or `post_f3` result, a scalar result as
  it is), in the order of the calls above, plus `POST_GRADE_GREY + POST_GRADE_EXP_MIN + POST_GRADE_EXP_MAX`, to
  `out[0]`; a second statement under `#if POST_GRADE_HARDWARE_TRILINEAR == 0` writes
  `out[1] = 0.0f;` and its `#else` writes `out[1] = 1.0f;` (the switch is a preprocessor value in MSL too). Append to
  `tests/f17/42.cmake` the registration of ctest `f17_42_msl_grade_math` with the helper of ticket 02 (rule R7):
  `f17_add_msl(42 grade_math tests/f17/msl/42_grade_math.metal)`; the helper wraps the `find_program`, the guard
  `if(APPLE AND PHOSPHOR_XCRUN)`, the command and the flags of the anchor in `tests/f16/23.cmake`.
- **Green:** after `tools/f16_build.sh f16-writer` exits 0, `ctest --test-dir build/f16-writer -R "^f17_42_msl_grade_math$"`
  passes (a Metal compiler run with `-fsyntax-only -Wall -Werror`: no GPU, no device; the writer runs it, since the macOS
  build already needs the Metal compiler for the shader library); "passes" means ctest prints `100% tests passed, 0 tests
  failed out of 1`. `{SYNTAX}` is not run for this ticket (Contracts, rule R9 paragraph).
- **Stop if:** ctest prints `No tests were found` for `f17_42_msl_grade_math` (the configure found no `xcrun`, so
  `f17_add_msl` registered nothing, as ticket 02 states: report it, the probe is not proven); or the Metal compiler rejects a construct of the header that
  the C++ compiler needs (rerun the ctest with `-V` and report the diagnostic with its line; do not fork a function per language, and do not move the
  include after `using namespace metal;` to make it pass: tickets 45 and 52 include it before); or a `POST_*` macro of
  ticket 05 does not compile in this position (the prelude is wrong: report it to the owner of ticket 05).

## Done when
After `tools/f16_build.sh f16-writer` exits 0:
1. `{TESTS} -tc="F17 42:*"` → exit 0, `test cases: 14 | 14 passed | 0 failed` (writer, L1; three numbers, rule R14).
2. `ctest --test-dir build/f16-writer -R "^f17_42_doctest$"` passes (writer, L1; the name the generated brief lists).
3. `ctest --test-dir build/f16-writer -R "^f17_42_msl_grade_math$"` passes (writer, L0: the header compiled as MSL with
   warnings as errors).

Each ctest "passes" when it prints `100% tests passed, 0 tests failed out of 1`; `No tests were found` is not a pass
(Step 4, Stop if). `{SYNTAX}` is not a check of this ticket (Contracts, rule R9 paragraph).

Nothing in this ticket runs on the device.

## Out of scope
Parsing the `.cube` file (ticket 41). The kernel `post_grade` and the 3D texture (ticket 45). Changing the lookup switch to
1 (only a decision after spike S1 of ticket P09 does that, by editing this header in a new ticket). A computed trilinear
blend (D11 as amended 2026-12-17 keeps trilinear only as the hardware candidate; ticket 40 models it as the mutant
`trilinear` of its reference). The numpy model and
the rehearsal of the grading gates (ticket 40). Any tone curve.

## Cold-read answer key
- Files touched: `src/renderer/post/grade_math.h`, `tests/f17/test_grade_math.cpp`, `tests/f17/msl/42_grade_math.metal`,
  `tests/f17/42.cmake`.
- First red test: `F17 42: shaper maps middle grey to one half and one stop to one twenty-fourth`; it builds and fails by
  value because the stub of `postGradeShape` returns 0 where 0.5 is expected (the red run reports 14 failed cases of 14).
- Command that proves the ticket is written: `{TESTS} -tc="F17 42:*"` reporting `test cases: 14 | 14 passed | 0 failed`,
  then `ctest --test-dir build/f16-writer -R "^f17_42_doctest$"` and `ctest --test-dir build/f16-writer -R
  "^f17_42_msl_grade_math$"`, each printing `100% tests passed, 0 tests failed out of 1` (`No tests were found` is a
  failure); `{SYNTAX}` is not a check of this ticket (it compiles no file that includes `grade_math.h`). The step-1
  literal comparison is the stated `{NPY} -c` command, which must print `0 mismatched` and exit 0.
- Which lookup the engine computes: tetrahedral, four texel reads (`postLutTetra`, `postLutBlend4`), D11 as amended
  2026-12-17; the hardware trilinear form compiles only when the switch is 1.
- Stops: the literal comparison prints a `MISMATCH` line or exits nonzero; a case passes against the stubs; a prelude macro
  is missing; the identity lookup is off by more than 1e-5; a tie selects the later branch; ctest prints `No tests were
  found` for the probe; the Metal compiler rejects the header.
