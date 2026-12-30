```json plan-ticket
{
 "id": "51",
 "title": "Fused display kernel: display_fused.h composes the shared operator functions in one function, proven against the rounded explicit sequence",
 "epic": "F17.5",
 "kind": "kernel",
 "roadmap": [
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "42",
   "why": "postGradeShape3, postGradeUnshape3 and postLutLookupTable are composed here and the test evaluates the explicit grade with them"
  },
  {
   "id": "43",
   "why": "postChromaticScale, postChromaticCoord, postVignetteCos4 and postVignetteFactor are composed here"
  },
  {
   "id": "44",
   "why": "the plan bits of displayOpsPlanBits (1 chromatic, 2 vignette, 4 grade) select the operators of the fused function"
  },
  {
   "id": "04",
   "why": "GPUDisplayOpsParams (32 bytes: lutEvMin, lutEvMax, lutEnabled, pad, chromaticStrength, vignetteStrength, tanHalfFovY, aspect) carries every parameter the composition reads"
  },
  {
   "id": "05",
   "why": "POST_FN and the vector types post_f2, post_f3, post_f4 of post_prelude.h"
  },
  {
   "id": "02",
   "why": "its helper f17_add_doctest registers the ctest f17_51_doctest from tests/f17/51.cmake"
  }
 ],
 "needs": [],
 "decisions": [
  "D02",
  "D11",
  "D12",
  "D13",
  "D18"
 ],
 "lane": "fusion",
 "owns": [
  "src/renderer/post/display_fused.h",
  "tests/f17/test_display_fused.cpp",
  "tests/f17/msl/51_display_fused.metal",
  "tests/f17/51.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/decal_apply.h",
   "find": "template <typename Fetch>",
   "why": "the existing pattern of a shared C++/MSL function that takes its texture access as a template parameter"
  },
  {
   "file": "src/renderer/gpu_types.h",
   "find": "#define PHOSPHOR_GPU_CONSTANT inline constexpr",
   "why": "the macro for the constants visible to C++ and to MSL (plan bits, the corruption value)"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only: the form that the helper f17_add_msl of ticket 02 wraps"
  },
  {
   "file": "tests/test_lobe_guide_pack.cpp",
   "find": "const _Float16 h = static_cast<_Float16>(v);",
   "why": "the existing half-float round trip in a doctest, which the test helper roundHalf copies"
  }
 ],
 "tests": [
  {
   "id": "F17 51: no operator returns the texel",
   "level": "L1",
   "mutant": "apply the vignette whatever the plan bits are: at pixel (0, 0) the red value 0.72 becomes 0.12656483547680467"
  },
  {
   "id": "F17 51: vignette alone multiplies by the factor",
   "level": "L1",
   "mutant": "pass strength 0.5 * vignetteStrength: the red value is 0.4232824177384023 instead of 0.12656483547680467"
  },
  {
   "id": "F17 51: grade alone goes through the table",
   "level": "L1",
   "mutant": "skip postGradeUnshape3: the red value is the shaped 0.34114583333333337 instead of 0.01281137214101278"
  },
  {
   "id": "F17 51: chromatic aberration replaces red and blue and keeps green and alpha",
   "level": "L1",
   "mutant": "take blue from the read texel: the result is (10, 2, 3, 4) instead of (10, 2, 30, 4)"
  },
  {
   "id": "F17 51: operators apply in the order chromatic, vignette, grade",
   "level": "L1",
   "mutant": "apply the vignette after the grade: the red value is 0.002252040565638057 instead of 0.0020215898589060473"
  },
  {
   "id": "F17 51: the order corruption swaps vignette and grade",
   "level": "L1",
   "mutant": "ignore fusedCorrupt: the red value stays 0.0020215898589060473 instead of 0.002252040565638057"
  },
  {
   "id": "F17 51: fused equals the rounded explicit sequence within the rounding bound",
   "level": "L1",
   "mutant": "apply the vignette after the grade: with the square table and all three operators at least one ratio is above the bound 5.8796141275953895 (233.46132515848282 for the grey of the literal cases)"
  },
  {
   "id": "F17 51: corruption name and block size",
   "level": "L1",
   "mutant": "return FUSED_CORRUPT_ORDER for every non-empty name: postFusedCorruptFromName(\"ca-swap\") is 1 instead of 0"
  },
  {
   "id": "F17 51: the header types no log2 or exp2 of its own",
   "level": "L1",
   "mutant": "type the shaper in the header (POST_LOG2(xc / 0.18f)) instead of calling postGradeShape3: the string POST_LOG2( is found once in display_fused.h instead of never and postGradeShape3( 0 times instead of once"
  },
  {
   "id": "f17_51_msl_display_fused",
   "level": "L0",
   "mutant": "move postFusedCorruptFromName out of the C++-only guard: the Metal compiler stops at the undeclared identifier std"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One shared function computes, for one output pixel, what the explicit display chain computes in up to three passes
(chromatic aberration → vignette → look table), by calling the same shared functions; a CPU test proves that the only
difference from the explicit sequence is the half-float rounding of the intermediates, within a bound computed beforehand.

## Contracts
- Decisions: D13 (the explicit chain stays the reference; the fused kernel calls the same shared functions), D02 (operator
  order), D12 (an operator at strength 0 is absent), D18 (the input and the output are RGBA16Float, pre-exposed), D11 as
  amended on 2026-12-17: (1) the table lookup is tetrahedral, computed in the kernel (`Lut::lookup` is whatever the
  lookup of `post_grade` computes, ticket 42 `postLutTetra`/`postLutBlend4`; the test's CPU lookup is
  `postLutLookupTable` of ticket 42, tetrahedral too), (2) `postGradeShape3` clamps each component to
  `[0.18 · 2^evMin, 0.18 · 2^evMax]` before `log2` (ticket 42), so `log2` never receives 0 or a negative value under fast
  math (research `tbdr-fusion.md` T26). This header adds no arithmetic of its own to either.
- The statements below mirror the three kernels of ticket 45 (`post_chromatic_aberration`, `post_vignette`, `post_grade`):
  same functions, same arguments, same order. Grain is not part of it (it acts after the tone curve, ticket 46).
- Header `src/renderer/post/display_fused.h`: shared C++/MSL, includes `renderer/post/post_chain_layout.h` (ticket 04),
  `renderer/post/grade_math.h` (ticket 42), `renderer/post/lens_effects_math.h` (ticket 43); functions `POST_FN`
  (ticket 05); everything is in `namespace phosphor` in BOTH languages (ticket 05: under MSL `u32` exists only inside it). Vectors are built by copying an existing value and assigning components (no
  constructor call, no brace initialisation).

```
PHOSPHOR_GPU_CONSTANT u32 FUSED_PLAN_CHROMATIC = 1u, FUSED_PLAN_VIGNETTE = 2u, FUSED_PLAN_GRADE = 4u;   // displayOpsPlanBits, ticket 44
PHOSPHOR_GPU_CONSTANT u32 FUSED_CORRUPT_NONE = 0u, FUSED_CORRUPT_ORDER = 1u;                           // --debug-post-corrupt fused-order
struct GPUFusedDisplayParams { u32 planBits; u32 opsCorrupt; u32 fusedCorrupt; u32 pad; };            // 16 bytes, static assert
template <typename Source, typename Lut>
POST_FN post_f4 postFusedDisplay(Source source, Lut lut, u32 px, u32 py, post_f2 size,
                                 GPUDisplayOpsParams p, GPUFusedDisplayParams f);
// C++ only (inside #ifndef __METAL_VERSION__):
inline u32 postFusedCorruptFromName(std::string_view name);   // "fused-order" -> FUSED_CORRUPT_ORDER, anything else -> 0
```

`GPUFusedDisplayParams` is the per-pass block of the fused pass and stays in this header (conventions rule R2: a per-pass
block lives in the maths header of its effect; ticket 04 owns only the per-frame blocks; open item B5). It carries no value
that a block of ticket 04 already carries: strengths, the stop range and the field of view are read from
`GPUDisplayOpsParams`. `opsCorrupt` is the mask `displayOpsCorruptMask(name)` of ticket 44, passed to the shared functions
unchanged. The corruption name `fused-order` is one of the closed list of ticket 03a (open item B6).

Abstract accesses, passed by value: `Source` has `post_f4 read(u32 x, u32 y) const` (the texel) and
`post_f4 sampleLinear(float u, float v) const` (normalised coordinates, linear filter, clamp to edge: the sampler of
`post_chromatic_aberration`); `Lut` has `post_f3 lookup(post_f3 u, u32 corrupt) const` (the table lookup of `post_grade`:
the lookup object knows the table and its size, so no size is passed here).

`postFusedDisplay`, with `centre = (px + 0.5, py + 0.5)`:
1. `c = source.read(px, py)`; `post_f3 rgb;` with `rgb.x = c.x`, `rgb.y = c.y`, `rgb.z = c.z` (the C++ types of ticket 05
   have no swizzle).
2. When `f.planBits & FUSED_PLAN_CHROMATIC`: `q = postChromaticCoord(centre, size, postChromaticScale(0u,
   p.chromaticStrength, f.opsCorrupt))`, `rgb.x = source.sampleLinear(q.x / size.x, q.y / size.y).x`; the same with channel
   `2u` for `rgb.z` (component `.z` of the sample). Green is the texel.
3. `k = 1`; when `f.planBits & FUSED_PLAN_VIGNETTE`: `k = postVignetteFactor(postVignetteCos4(centre, size, p.tanHalfFovY,
   p.aspect, f.opsCorrupt), p.vignetteStrength)`.
4. Grade G(rgb), applied only when `f.planBits & FUSED_PLAN_GRADE`: `u = postGradeShape3(rgb, p.lutEvMin, p.lutEvMax,
   f.opsCorrupt)`, `v = lut.lookup(u, f.opsCorrupt)`, result `postGradeUnshape3(v, p.lutEvMin, p.lutEvMax)`.
   Correct order: `rgb = rgb * k`, then `rgb = G(rgb)`. Under `FUSED_CORRUPT_ORDER`: `rgb = G(rgb)`, then `rgb = rgb * k`.
5. Return `c` after `c.x = rgb.x`, `c.y = rgb.y`, `c.z = rgb.z` (alpha is the texel's).

`p.lutEnabled` is not read: the plan bit decides (both come from `GradeSettings::lutPath` being non-empty, ticket 44).
The header types no `log2` or `exp2` of its own (request of the grading lane, round 2): the shaper floor
`0.18 · 2^max(evMin, −21)` is clamped before `POST_LOG2` inside `postGradeShape3`, and the exponent clamp to [−21, 18] is
inside `postGradeUnshape3` (ticket 42), so the fused grade is exactly the explicit one. The ninth case checks it on the
text of the header: `postGradeShape3(` once, `postGradeUnshape3(` once, none of `POST_LOG2(`, `POST_EXP2(`, `log2(`,
`exp2(`.

**The bound.** The explicit chain stores the result of every pass as half floats; the fused function rounds once. A half
float holds a value v with an error of at most `h(v) = max(2^−11 · |v|, 2^−25)` (round to nearest; 2^−25 is half the
subnormal spacing). With ε = 2^−11, n = (number of operators present) − 1 intermediates, and G the largest slope of the table
in the shaped domain (1 when the grade is absent or the table is the identity; for a table whose three channels are
independent, as the two tables of the test are), the relative error that reaches the last operator is `(1 + ε)^n − 1`, the
grade raises it to `((1 + ε)^n)^G − 1`, and both results are then rounded once more. So
`|fused − explicit| ≤ k(G, n) · h(explicit)` per channel with
`k(G, n) = (((1 + ε)^n)^G − 1 + ε · ((1 + ε)^n)^G + ε) / ε`. Computed by
`python3 -I -c "e=2**-11; k=lambda G,n:(((1+e)**n)**G-1+e*((1+e)**n)**G+e)/e; print([k(G,n) for G in (1.0,1.9375) for n in (0,1,2)])"`
→ `[2.0, 3.00048828125, 4.001465082168579, 2.0, 3.938889715498661, 5.8796141275953895]`; G = 1.9375 is the square table of
ticket 50 (`python3 -I -c "N=17; print(max(((i+1)**2-i**2)/(N-1) for i in range(N-1)))"` → `1.9375`). The relative model
needs every intermediate to be a normal half float (at least 2^−14): the data of the bound case are chosen so
(`python3 -I -c "import math; t=math.tan(math.radians(30)); n=(2*0.5/16-1)*t; f=1/(1+2*n*n)**2; print(t, f, 0.18*2**-7*f, 2**-14, 0.18*2**11)"`
→ `0.5773502691896256 0.3975830522458688 0.000559101167220753 6.103515625e-05 368.64`: the smallest source value times the
smallest vignette factor of the 16 × 16 image is above 2^−14, the largest value far below the half-float maximum). The
two sides evaluate the same float expressions on different inputs (the explicit side on half-rounded intermediates), so
the float32 rounding of the shaper, of the table lookup and of the inverse shaper does not cancel: it adds the term
`float32_term` of ticket 53, at most 0.2206849809025007 h with the three ulp numbers ticket 54 derives from the
specification (2, 27 and 208.24530492436804; G = 1.9375). The typed k does not hold that term; the case passes because
the data of this case leave about one h of margin or more, which the case prints instead of assuming (review 51-r1, m1).
The literals of the square table stand only because the table is separable: its entry at grid point (r, g, b) is
(r², g², b²), so output channel c depends on input axis c alone (the identity table too). On such a table the tetrahedral
lookup of `postLutLookupTable` (ticket 42) equals linear interpolation along each channel, which is what the literal
command computes (ticket 53 quotes the check: largest difference 1.1102230246251565e-16; the grading lane's model gives
2.220446049250313e-16, a rounding difference). A table without this property would need the command of ticket 42
(Contracts, "Tetrahedron, blend and table lookup"). The shaper floor `0.18 · 2^−12` = 4.39453125e-05 does not act on the data of the
bound case, whose smallest value is 0.000559101167220753 (above the floor; the command below prints it).

**Literals of the tests** (size 1920×1080, `tanHalfFovY` = tan 30° typed as `0.5773502691896256f`, `aspect` 16/9, pixel
(0, 0), `vignetteStrength` 1, `lutEvMin` −12, `lutEvMax` 12, a source that returns (0.72, 0.72, 0.72, 1) for `read` and for
`sampleLinear`, the square table of size 17 whose entry is (r², g², b²)):
`python3 -I -c "import math; t=math.tan(math.radians(30)); nx=(2.0*0.5/1920-1.0)*(16/9)*t; ny=(2.0*0.5/1080-1.0)*t; c2=1/(1+nx*nx+ny*ny); c=c2*c2; sh=lambda x:(math.log2(min(max(x,0.18*2**-12),0.18*2**12)/0.18)+12)/24; un=lambda v:0.18*2**(24*v-12); L=lambda u:(lambda p:(lambda i,f:((i/16)**2)+(((i+1)/16)**2-(i/16)**2)*f)(min(math.floor(p),15),p-min(math.floor(p),15)))(u*16); g=lambda x:un(L(sh(x))); y=g(0.72*c); m=g(0.72)*c; print(c, 0.72*c, g(0.72), y, m, L(sh(0.72)), 0.72*(1-0.5*(1-c)), (m-y)/(2**-11*y))"`
→ `0.17578449371778426 0.12656483547680467 0.01281137214101278 0.0020215898589060473 0.002252040565638057
0.34114583333333337 0.4232824177384023 233.46132515848282`: in this order the vignette factor (the value ticket 43 types
for the same pixel), vignette alone, grade alone, all three in the correct order, the order corruption, the value the
shaped 0.72 has after the table (what a grade without the inverse shaper returns), vignette alone at strength 0.5, and the
distance of the order corruption from the correct value in units of h, against the bound 5.8796141275953895 (the shaper
`sh` holds the clamp of D11 (2); 0.72 and 0.12656483547680467 lie inside the stops, so the values are those of the
unclamped shaper). Tolerance of
the literal cases: `doctest::Approx(v).epsilon(1e-5)`, the tolerance tickets 42 and 43 use for the same functions.
For the chromatic case the test source returns (1, 2, 3, 4) for `read` and (10, 20, 30, 40) for `sampleLinear` and records
the coordinates; the expected result is (10, 2, 30, 4), and the recorded red coordinate equals
`postChromaticCoord(centre, size, postChromaticScale(0u, 0.5f, 0u)) / size` evaluated in the test.

**Data of the bound case.** A 16 × 16 source whose channel `ch` at (x, y) is
`roundHalf(0.18f * exp2(float((7 * x + 13 * y + 5 * ch) % 19) - 7.0f))` (19 stops, from 0.18 · 2^−7 to 0.18 · 2^11); size
(16, 16); `aspect` 1; `tanHalfFovY` as above; chromatic strength 1; vignette strength 1; stop range −12 … 12. For each of
the seven non-empty plans and for the identity table of size 17 and the square table: over the 256 pixels and three
channels, `|roundHalf(fused) − explicit| ≤ k(G, n) · max(2^−11 · |explicit|, 2^−25)` with k typed from the list above
(G = 1 without the grade bit or with the identity table). `explicit` is the result of `explicitSequence`, a test helper
that applies the operators of the plan one after the other with the statements of the three kernels of ticket 45 (each
operator reads a whole 16 × 16 image and writes a whole image) and calls `roundHalf` on the three colour channels of every
pixel after each operator.

## Steps
### Step 1 — Stub and the nine cases (red)
- **Do:** Write `src/renderer/post/display_fused.h` with the constants, `GPUFusedDisplayParams` and its static assert, and
  two stubs: `postFusedDisplay` returns `source.read(px, py)` (the input unchanged), `postFusedCorruptFromName` returns
  `0u`. Write `tests/f17/test_display_fused.cpp` with the nine doctest cases of the JSON block and `tests/f17/51.cmake`
  with `f17_add_doctest(51 test_display_fused.cpp)`. Test-local helpers: `roundHalf(float)` =
  `static_cast<float>(static_cast<_Float16>(v))` (the last anchor), checked inside the bound case on 1.0002f → 1.0f and
  1.0006f → 1.0009765625f (`python3 -I -c "print(1+2**-10)"` → `1.0009765625`); a `TestSource` over a 16 × 16 array with
  bilinear clamp-to-edge sampling at normalised coordinates (texel centres at (i + 0.5) / 16); a `TestLut` that calls
  `postLutLookupTable` on a table of size 17; `explicitSequence` as in Contracts. The case
  `corruption name and block size` asserts `postFusedCorruptFromName("fused-order") == 1u`, `("ca-swap") == 0u`,
  `("") == 0u` and `sizeof(GPUFusedDisplayParams) == 16`. The header case reads
  `PHOSPHOR_SOURCE_DIR "/src/renderer/post/display_fused.h"` as text (the form of the sites tests of tickets 13 and 14).
- **Red:** `{TESTS} -tc="F17 51:*"` reports `test cases: 9 | 1 passed | 8 failed`: only
  `F17 51: no operator returns the texel` passes against the stub (it is what the stub returns; its mutant is in the JSON
  block); every other case fails by value (first: vignette alone, red 0.72 where 0.12656483547680467 is expected; the
  header case finds `postGradeShape3(` 0 times in the stub).
- **Green:** the red run above, recorded before the function body is written.
- **Stop if:** the compiler of the writer build rejects `_Float16` (it is already used at the anchor in
  `tests/test_lobe_guide_pack.cpp`; report, do not hand-write the conversion without a test of its own); or a function of
  ticket 42 or 43 named in Contracts has another signature (name both; do not wrap it); or `PHOSPHOR_SOURCE_DIR` is not
  defined for the F17 test sources.

### Step 2 — The composition
- **Do:** Replace the two stubs by the bodies of Contracts.
- **Green:** `{TESTS} -tc="F17 51:*"` reports `test cases: 9 | 9 passed | 0 failed`; the bound case prints the largest
  ratio `|roundHalf(fused) − explicit| / h(explicit)` and the margin `bound − largest ratio` per plan and table
  (fourteen lines, `plan <p> table <identity|square> ratio <r> bound <k> margin <k − r>`); the smallest margin is quoted
  in the hand-off (it is what the float32 rounding of the two sides may use without a red).
- **Stop if:** a ratio exceeds its bound with correct code (the model of the rounding is wrong: report plan, table, pixel
  and both values; do not enlarge k and do not change the data).

### Step 3 — The MSL side
- **Do:** Write `tests/f17/msl/51_display_fused.metal`: the first lines of ticket 05 (includes first, the header among
  them, then `using namespace metal;` and `using namespace phosphor;`), a
  probe `Source` and a probe `Lut` returning constants, one kernel calling `postFusedDisplay` once and writing the result
  into a one-element buffer. Register it in `tests/f17/51.cmake` as ctest `f17_51_msl_display_fused` with the helper of ticket 02
  (rule R7): `f17_add_msl(51 display_fused tests/f17/msl/51_display_fused.metal)`; the helper wraps the command of the
  anchor in `tests/f16/23.cmake` (the Metal compiler with `-fsyntax-only -Wall -Werror` and the include paths `src`,
  `shaders`).
- **Green:** ctest `f17_51_msl_display_fused` passes in the writer build (a compiler run with `-fsyntax-only`: no GPU, no
  device; on macOS the writer build has the Metal compiler, conventions rule R9).
- **Stop if:** the Metal compiler rejects passing `GPUDisplayOpsParams` by value to a template function, or a template
  with two type parameters (report the message; ticket 52 depends on the same form).

## Done when
ctest `f17_51_doctest` passes (`{TESTS} -tc="F17 51:*"` → `test cases: 9 | 9 passed | 0 failed`, writer, L1) and ctest
`f17_51_msl_display_fused` passes (L0). Nothing in this ticket runs on the GPU.

## Out of scope
The pass, the kernel file and the stage hook (ticket 52). The device tolerance with its float32 term and the keys (ticket
53). Fusing the tone curve or the grain into the same kernel (a later candidate; the measurement of ticket 54b decides first).

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 51: vignette alone multiplies by the factor`, failing by value against the stub (0.72 instead of
  0.12656483547680467); the red run reports 8 failed of 9.
- Command that proves the ticket is written: `{TESTS} -tc="F17 51:*"` reporting 9 passed, then ctest
  `f17_51_msl_display_fused`.
- Where `GPUFusedDisplayParams` lives: in this header (rule R2), not in ticket 04.
- Stops: no `_Float16`; a signature of ticket 42 or 43 that differs; a ratio above its bound with correct code; the template
  rejected by the Metal compiler.
