```json plan-ticket
{
 "id": "05",
 "title": "Shared-kernel convention: the prelude compiled as C++ and as MSL, a first kernel and its twin test",
 "epic": "F17.0",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its test file is registered through tests/f17 with the helper f17_add_doctest, its MSL probe with the helper f17_add_msl"
  }
 ],
 "needs": [],
 "decisions": [
  "D13",
  "D18"
 ],
 "lane": "foundation",
 "owns": [
  "src/renderer/post/post_prelude.h",
  "src/renderer/post/post_common_math.h",
  "shaders/post_common.metal",
  "tests/f17/test_post_common_math.cpp",
  "tests/f17/05.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/cull_math.h",
   "find": "#define PHOSPHOR_CULL_FN static __attribute__((unused))",
   "why": "the existing pattern of a header compiled as C++ and as MSL"
  },
  {
   "file": "src/renderer/fp_strict.h",
   "find": "#define PHOSPHOR_FP_STRICT _Pragma(\"clang fp contract(off)\")",
   "why": "the only place that defines the strict floating-point pragmas"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_pyramid",
   "why": "the existing ctest that compiles one shaders/*.metal file with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps, used for this ticket's MSL probe"
  }
 ],
 "tests": [
  {
   "id": "F17 05: luminance weighs each channel by its Rec. 709 weight",
   "level": "L1",
   "mutant": "change the green weight from 0.7152 to 0.7512: postLuminance of (0, 1, 0) becomes 0.7512 instead of 0.7152 and of (1, 1, 1) 1.036 instead of 1 (swapping the red and blue weights is also caught: (1, 0, 0) gives 0.0722 instead of 0.2126)"
  },
  {
   "id": "F17 05: pre-exposure scales every channel",
   "level": "L1",
   "mutant": "multiply only x and y in postPreExpose: for radiance (1e6, 2e6, 4e6) and exposure 1e-4 the z channel stays 4e6 instead of 400 (scaling x three times, post_f3{r.x * e, r.x * e, r.x * e}, is also caught: 100 instead of 200 and 400)"
  },
  {
   "id": "F17 05: output pixel centre maps into render coordinates",
   "level": "L1",
   "mutant": "omit the + 0.5 pixel-centre offset: output pixel (3, 1) at scale (0.5, 0.25) maps to (1.5, 0.25) instead of (1.75, 0.375) (adding 0.5 * scale instead gives (3.25, 1.125), swapping the two scale components (0.875, 0.75))"
  },
  {
   "id": "F17 05: a NaN is recognised by its bit pattern, an infinity is not",
   "level": "L1",
   "mutant": "compare the masked bits with >= 0x7f800000 instead of >: postIsNaN(+infinity) returns true instead of false (dropping the sign mask is also caught: the bits of -infinity, 0xff800000, exceed 0x7f800000, so postIsNaN(-infinity) returns true instead of false)"
  },
  {
   "id": "F17 05: the seven POST_ float macros compute their standard functions",
   "level": "L1",
   "mutant": "spell the C++ side of POST_MAX with std::fmin: POST_MAX(2.0f, 3.0f) returns 2 instead of 3 (POST_FLOOR spelled std::trunc is also caught: POST_FLOOR(-1.5f) returns -1 instead of -2)"
  },
  {
   "id": "f17_05_msl_post_common",
   "level": "L0",
   "mutant": "spell the MSL side of POST_MAX as metal::min((a), (b)): it still compiles, but the probe's static_assert labelled \"POST_MAX\" fails (Metal compiler: static_assert failed due to requirement 'postProbeSpelledAs(\"metal::min((a), (b))\", \"metal::max((a), (b))\")'); also caught: the two u32 constants of post_common_math.h written outside namespace phosphor, the Metal compiler stops with an error that names u32 (the host build of phosphor_tests stops too, because src/core/types.h also declares u32 only inside namespace phosphor); an MSL-only mutant it also catches: delete the MSL line typedef float3 post_f3; of the prelude, and the Metal compiler stops with an error that names post_f3 while the doctests stay green"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
One prelude header lets a post kernel be written once and compiled both by the C++ compiler (for doctest) and by the Metal
compiler (for the GPU), and four first functions prove it end to end with a twin test.

## Contracts
- Pattern to follow: the anchor in `src/renderer/cull_math.h` (`#ifdef __METAL_VERSION__` selects the MSL spellings, otherwise
  the C++ ones).
- `src/renderer/post/post_prelude.h` defines, for both languages:
  - `POST_FN`: `static inline __attribute__((unused))` in MSL, `inline` in C++;
  - the types `post_f2`, `post_f3`, `post_f4`: the MSL `float2`, `float3`, `float4`; in C++ (inside `#ifndef
    __METAL_VERSION__` and inside `namespace phosphor`) three plain aggregates with no user-declared constructor:
    `struct post_f2 { float x, y; };`, `struct post_f3 { float x, y, z; };`, `struct post_f4 { float x, y, z, w; };`. A C++
    value is built by brace initialisation in member order (`post_f3{1.0f, 0.0f, 0.0f}`) or by assigning the members of a
    declared local; `float3(1.0f)`-style constructors exist only in MSL. The C++ operators are free functions, closed list,
    for each `T` of the three types, every one `inline` and component-wise (`.x` with `.x`, `.y` with `.y`, …):
    `T operator+(T a, T b)`, `T operator-(T a, T b)`, `T operator*(T a, T b)`; `T operator+(T a, float s)`,
    `T operator-(T a, float s)`, `T operator*(T a, float s)`; and `T operator*(float s, T a)`. There is no unary minus, no
    division, no compound assignment (`+=`), no `operator==` and no scalar on the left of `+` or `-` (tickets 22 and 32 rely
    on this list; a test compares member by member);
  - seven macros for `float`, with exactly these spellings (MSL | C++, `<cmath>`): `POST_MAX(a, b)` =
    `metal::max((a), (b))` | `std::fmax((a), (b))`; `POST_MIN(a, b)` = `metal::min((a), (b))` | `std::fmin((a), (b))`;
    `POST_CLAMP(x, lo, hi)` = `metal::clamp((x), (lo), (hi))` | `std::fmin(std::fmax((x), (lo)), (hi))`; `POST_FLOOR(x)` =
    `metal::floor(x)` | `std::floor(x)`; `POST_LOG2(x)` = `metal::log2(x)` | `std::log2(x)`; `POST_EXP2(x)` =
    `metal::exp2(x)` | `std::exp2(x)`; `POST_SQRT(x)` = `metal::sqrt(x)` | `std::sqrt(x)`. The MSL side is qualified with
    `metal::` because a header is compiled BEFORE the `using namespace metal;` of its shader file (the pattern of the
    first anchor's file: `#define PHOSPHOR_MAX(a, b) metal::max((a), (b))`);
  - `POST_FLOAT_BITS(x)`: the 32 bits of a `float` as `u32` — `as_type<uint>(x)` in MSL (unqualified, as
    `src/renderer/emission_pack.h` writes it), `std::bit_cast<u32>(x)` (`<bit>`, C++20) in C++.
  Layout of the file, in this order: `#pragma once`; `#include "renderer/gpu_types.h"` (for `u32` and
  `PHOSPHOR_GPU_CONSTANT` on both sides; in MSL it also includes `<metal_stdlib>`) and `#include "renderer/fp_strict.h"`;
  one `#ifdef __METAL_VERSION__` block holding the nine MSL macro definitions (`POST_FN`, the seven float macros,
  `POST_FLOAT_BITS`), its `#else` branch holding `#include <bit>`, `#include <cmath>` and the nine C++ definitions, then
  `#endif`; then `namespace phosphor {`, inside it one `#ifdef __METAL_VERSION__` with the three typedefs and an `#else`
  with the three structs and the operators, `#endif`, and `} // namespace phosphor` as the last line. It defines nothing
  those two headers own. `fp_strict.h` is included although no function of this ticket uses it: a later F17 header that
  marks a function `PHOSPHOR_FP_STRICT` (the "0 ULP" rule below) gets the macro through the prelude and does not define it
  itself (`fp_strict.h` refuses a second definition with `#error`).
- **The namespace rule of every F17 shared header** (this ticket states it once; tickets 04, 06, 08a and every maths header
  of an effect follow it): after its includes and its macros the header opens `namespace phosphor {` and closes it at the
  end, **unconditionally, in both languages**, as every existing shared header does (`src/renderer/post_layout.h`:
  `#include "renderer/gpu_types.h"` then `namespace phosphor {`). Reason, read in `src/renderer/gpu_types.h`: under
  `__METAL_VERSION__` the type exists only as `namespace phosphor { using u32 = uint; }`, so a constant
  `PHOSPHOR_GPU_CONSTANT u32 X = …;` or a parameter `u32 flags` written outside the namespace has no type in MSL. The MSL
  vector types need no qualification inside the namespace (`gpu_types.h` writes `typedef const device float4*
  GPUVertexColorPtr;` there): the prelude declares `typedef float2 post_f2; typedef float3 post_f3; typedef float4 post_f4;`
  inside `namespace phosphor` in MSL. A standard-library FUNCTION is always reached through a `POST_*` macro or spelled
  `metal::<name>` in a shared header, never bare.
- **The first lines of an F17 `.metal` file** (this ticket states them once; tickets 06, 07a, 08a and every stage ticket
  and every MSL probe copy them): the order of `shaders/post.metal`, includes first, using-directives after —
  ```
  #include <metal_stdlib>
  #include "renderer/post/post_prelude.h"
  #include "renderer/post/post_common_math.h"
  // (the file's own F17 headers go here, before the two using-directives)
  using namespace metal;
  using namespace phosphor;
  ```
  No F17 header relies on a using-directive of the file that includes it.
- F17 tests compare C++ results with tolerances stated in each ticket, never by bit equality, unless a ticket says "0 ULP" and
  marks the function `PHOSPHOR_FP_STRICT`.
- `src/renderer/post/post_common_math.h`: `#pragma once`, then `#include "renderer/post/post_prelude.h"` (its only include;
  the prelude has closed its own namespace), then its own `namespace phosphor {` holding everything below, closed by
  `} // namespace phosphor` as the last line (both languages, by the rule above):
  - `PHOSPHOR_GPU_CONSTANT u32 POST_FLOAT_ABS_MASK = 0x7fffffffu;` and
    `PHOSPHOR_GPU_CONSTANT u32 POST_FLOAT_INF_BITS = 0x7f800000u;` — two `u32` constants at namespace scope, the form
    tickets 06 and 08a use for their own constants: the Metal compile of step 3 proves the namespace rule on them.
  - The four functions are declared `POST_FN` and written with `f`-suffixed literals, in both languages exactly as below
    (an unsuffixed literal is a `double` in C++). None is `PHOSPHOR_FP_STRICT`: the cases compare within a tolerance, not
    0 ULP. The host compiler may contract `postLuminance` into fused multiply-adds (clang's default contraction); the test
    inputs are 0 and 1, so every product `w * c` is exact and a fused multiply-add rounds the same sums: the float32 errors
    of Step 1 hold with or without contraction, far inside `kLumTol`.
  - `POST_FN float postLuminance(post_f3 c)` = `0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z`.
  - `POST_FN post_f3 postPreExpose(post_f3 radiance, float exposure)` = `radiance * exposure` (D18: applied once, before any
    filter).
  - `POST_FN post_f2 postOutputToRender(post_f2 outputPixel, post_f2 renderToOutput)` = `(outputPixel + 0.5f) *
    renderToOutput`: the continuous render coordinate of the centre of the output pixel with integer index `outputPixel`;
    `renderToOutput` is, per axis, render size / output size. For output pixel (0, 0) and scale (0.5, 0.5) it returns
    (0.25, 0.25); for output pixel (3, 1) and scale (0.5, 0.25) it returns (1.75, 0.375).
  - `POST_FN bool postIsNaN(float v)` = `(POST_FLOAT_BITS(v) & POST_FLOAT_ABS_MASK) > POST_FLOAT_INF_BITS`. It is written on the bit pattern because
    the Metal library is built with fast math (comment of the second anchor's file), under which a comparison `v != v` may
    be folded to false. The two constants, computed by
    `python3 -I -c "import struct; print(hex(struct.unpack('<I', struct.pack('<f', float('inf')))[0]), hex(2**31-1))"` →
    `0x7f800000 0x7fffffff` (the bits of +infinity; the mask that drops the sign). Ticket 06 uses it for the NaN rule of
    decision D18.
- `shaders/post_common.metal` starts with the five code lines of the block above, in that order, without the comment line
  (it includes no F17 header of its own), then the spelling check of the MSL column of the nine prelude macros, then one
  kernel, exactly:
  ```
  // Spelling check of the MSL column of the prelude macros (ticket 05): each expansion, as text, must equal the contract.
  #define POST_PROBE_STR_(...) #__VA_ARGS__
  #define POST_PROBE_STR(...) POST_PROBE_STR_(__VA_ARGS__)
  template <int N, int M>
  constexpr bool postProbeSpelledAs(const constant char (&got)[N], const constant char (&want)[M]) {
      if (N != M)
          return false;
      for (int i = 0; i < N; ++i)
          if (got[i] != want[i])
              return false;
      return true;
  }
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_FN), "static inline __attribute__((unused))"), "POST_FN");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_MAX(a, b)), "metal::max((a), (b))"), "POST_MAX");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_MIN(a, b)), "metal::min((a), (b))"), "POST_MIN");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_CLAMP(x, lo, hi)), "metal::clamp((x), (lo), (hi))"), "POST_CLAMP");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_FLOOR(x)), "metal::floor(x)"), "POST_FLOOR");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_LOG2(x)), "metal::log2(x)"), "POST_LOG2");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_EXP2(x)), "metal::exp2(x)"), "POST_EXP2");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_SQRT(x)), "metal::sqrt(x)"), "POST_SQRT");
  static_assert(postProbeSpelledAs(POST_PROBE_STR(POST_FLOAT_BITS(x)), "as_type<uint>(x)"), "POST_FLOAT_BITS");

  kernel void post_common_probe(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
      const u32 bits = POST_FLOAT_BITS(1.0f) & POST_FLOAT_ABS_MASK; // u32 and a u32 constant of a shared header, in MSL
      const float m = POST_CLAMP(POST_FLOOR(POST_SQRT(POST_EXP2(POST_LOG2(4.0f)))), POST_MIN(0.0f, 1.0f), POST_MAX(2.0f, 3.0f));
      if (tid == 0) {
          out[0] = (postIsNaN(1.0f) || bits == 0u) ? 0.0f : postLuminance(float3(1.0f));
          out[1] = m; // the MSL column of the seven POST_ float macros
      }
  }
  ```
  It exists only so that the Metal compiler builds the two headers of this ticket and the MSL column of every `POST_*`
  macro; it is in no pipeline and no pass and no other ticket edits it (tickets 04 and 06 compile their own headers with
  their own probes, rule R9). The `static_assert`s compare text, not values, because the Metal compiler does not evaluate
  `metal::max` and the other functions at compile time ("non-constexpr function 'max' cannot be used in a constant
  expression", `xcrun metal -std=metal4.0 -c` on a scratch file with `static_assert(metal::max(2.0f, 3.0f) == 3.0f, "max");`,
  2026-12-20). Stringizing turns the expansion into text with each run of white space reduced to one space, so the
  expected strings are the MSL column of Contracts with the parameter names as written there (`a`, `b`, `x`, `lo`, `hi`;
  they are only text, no such variable exists). Checked on a scratch copy of the two headers and this file with
  `xcrun metal -std=metal4.0 -fsyntax-only -Wall -Werror -I <scratch headers> -I src -I shaders`: exit 0 with the contract
  spellings; with `POST_MAX` spelled `metal::min((a), (b))` it stops with
  `error: static_assert failed due to requirement 'postProbeSpelledAs("metal::min((a), (b))", "metal::max((a), (b))")' "POST_MAX"`.
  Together they also prove the `metal::` qualification (an unqualified `max((a), (b))` fails its `static_assert`),
  which the kernel body alone could not (its macros expand after `using namespace metal;`).
- **Where a shared header or a kernel is first compiled as MSL** (rule R9; this ticket states the form once, tickets 04,
  06, 07a and 08a use it): the ticket that OWNS the header or the `.metal` file registers one MSL syntax probe in its
  `tests/f17/<id>.cmake`, a ctest named `f17_<id>_msl_<stem>` (rule R7), with the one line `f17_add_msl(<id> <stem> <file>)`
  of ticket 02 (`<file>` relative to the repository root). The helper wraps the command, the flags and the guard of the
  anchor in `tests/f16/23.cmake` (`metal -std=metal4.0 -fsyntax-only -Wall -Werror -I src -I shaders` inside
  `if(APPLE AND PHOSPHOR_XCRUN)`, labels `f17;<id>;msl`, time-out 300); no F17 ticket writes that `add_test` itself. It is a compiler run with warnings as errors: no GPU, no device, no link.
  `{SYNTAX}` type-checks host C++ only and proves nothing about MSL. The writer's own build also compiles every
  `shaders/*.metal` (the shader glob of `cmake/App.cmake`), without `-Werror`: a kernel that does not compile breaks that
  build, the probe is the check that also refuses a warning. This ticket's probe is `f17_05_msl_post_common`, which
  compiles `shaders/post_common.metal`: `f17_add_msl(05 post_common shaders/post_common.metal)`.

## Steps
### Step 1 — Prelude, stubs and twin test (red)
- **Do:** Write `post_prelude.h` as in Contracts, except that in this step each of the seven float macros expands, in both
  branches, to its first argument in parentheses (`POST_MAX(a, b)` → `(a)`, `POST_MIN(a, b)` → `(a)`,
  `POST_CLAMP(x, lo, hi)` → `(x)`, `POST_FLOOR(x)`, `POST_LOG2(x)`, `POST_EXP2(x)`, `POST_SQRT(x)` → `(x)`); `POST_FN`,
  `POST_FLOAT_BITS`, the types and the operators are final. Write `post_common_math.h` with the two constants and the four
  functions as stubs: `postLuminance` returns `0.0f`, `postPreExpose` returns `radiance`, `postOutputToRender` returns
  `outputPixel`, `postIsNaN` returns `false` (an unused parameter is not a warning in `phosphor_tests`: its options are
  `PHOSPHOR_WARNINGS`, `tests/CMakeLists.txt` line 112, which hold `-Wno-unused-parameter`, `CMakeLists.txt` line 48).
  Write `tests/f17/05.cmake` holding the one line `f17_add_doctest(05 test_post_common_math.cpp)` (helper of ticket 02; it
  registers ctest `f17_05_doctest`) and `tests/f17/test_post_common_math.cpp`, which starts with
  `#include <doctest/doctest.h>`, `#include "renderer/post/post_common_math.h"` (the test target has `src` on its include
  path, as `tests/test_aniso_table.cpp` shows with `#include "renderer/aniso_table.h"`), `#include <cmath>`,
  `#include <limits>`, then `using namespace phosphor;`, and holds the five cases below, in this order.
  **Comparison.** Every float result is compared member by member as `CHECK(std::fabs(double(got) - want) <= tol)`, with
  `want` the double literal of the table and `tol` the case's tolerance: 8 float32 ULPs of the largest expected magnitude of
  the case. Tolerances, float32 errors of the formulas of Contracts and the values the mutants give, computed by
  `python3 -I -c "import struct,math; f=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]; u=lambda x:2.0**(math.floor(math.log2(abs(x)))-23); w=[f(0.2126),f(0.7152),f(0.0722)]; L=lambda c,w=w:f(f(f(w[0]*c[0])+f(w[1]*c[1]))+f(w[2]*c[2])); cs=[((1,1,1),1.0),((1,0,0),0.2126),((0,1,0),0.7152),((0,0,1),0.0722)]; print('lum tol',8*u(1.0),'err',max(abs(L(c)-v) for c,v in cs)); print('lum mutant green',[L(c,[w[0],f(0.7512),w[2]]) for c,v in cs]); e=f(1e-4); P=[(1e6,100.0),(2e6,200.0),(4e6,400.0)]; print('pre tol',8*u(400),'err',max(abs(f(f(r)*e)-v) for r,v in P)); O=[((0,0),(0.5,0.5),(0.25,0.25)),((3,1),(0.5,0.25),(1.75,0.375))]; print('out tol',8*u(1.75),'err',max(abs(f(f(p[i]+0.5)*s[i])-v[i]) for p,s,v in O for i in (0,1))); print('mac tol',8*u(8))"`
  → `lum tol 9.5367431640625e-07 err 7.247924815878548e-09`,
  `lum mutant green [1.0360000133514404, 0.2125999927520752, 0.7512000203132629, 0.0722000002861023]`,
  `pre tol 0.000244140625 err 0.0`, `out tol 9.5367431640625e-07 err 0.0`, `mac tol 7.62939453125e-06`. The wrong
  pixel-centre formulas and the bit tests of case 4 (columns: correct `>` with mask, mutant `>=`, mutant without mask), by
  `python3 -I -c "import struct; O=[((0,0),(0.5,0.5)),((3,1),(0.5,0.25))]; print('no+0.5',[(p[0]*s[0],p[1]*s[1]) for p,s in O],'p+0.5s',[(p[0]+0.5*s[0],p[1]+0.5*s[1]) for p,s in O],'swap',[((p[0]+0.5)*s[1],(p[1]+0.5)*s[0]) for p,s in O]); b=lambda x:struct.unpack('<I',struct.pack('<f',x))[0]; print([(n,hex(b(x)),(b(x)&0x7fffffff)>0x7f800000,(b(x)&0x7fffffff)>=0x7f800000,b(x)>0x7f800000) for n,x in [('nan',float('nan')),('-nan',-float('nan')),('inf',float('inf')),('-inf',-float('inf')),('0',0.0),('1',1.0)]])"`
  → `no+0.5 [(0.0, 0.0), (1.5, 0.25)] p+0.5s [(0.25, 0.25), (3.25, 1.125)] swap [(0.25, 0.25), (0.875, 0.75)]` and
  `[('nan', '0x7fc00000', True, True, True), ('-nan', '0xffc00000', True, True, True), ('inf', '0x7f800000', False, True, False), ('-inf', '0xff800000', False, True, True), ('0', '0x0', False, False, False), ('1', '0x3f800000', False, False, False)]`:
  pixel (0, 0) alone does not catch `p + 0.5 * s` or swapped scale components, pixel (3, 1) with the anisotropic scale
  does. Every mutant of the JSON block misses its expected value by more than its case's tolerance. The test file declares them as
  `constexpr double kLumTol = 9.5367431640625e-07, kPreTol = 0.000244140625, kOutTol = 9.5367431640625e-07,
  kMacroTol = 7.62939453125e-06;`. Expected values are these literals, never a call of the function under test:
  1. `luminance weighs each channel by its Rec. 709 weight` (`kLumTol`): `postLuminance` of `post_f3{1, 1, 1}` → 1.0,
     of `{1, 0, 0}` → 0.2126, of `{0, 1, 0}` → 0.7152, of `{0, 0, 1}` → 0.0722 (the stub gives 0 for all four).
  2. `pre-exposure scales every channel` (`kPreTol`): `postPreExpose(post_f3{1e6f, 2e6f, 4e6f}, 1e-4f)` → x 100, y 200,
     z 400 (the stub gives 1e6, 2e6, 4e6).
  3. `output pixel centre maps into render coordinates` (`kOutTol`): `postOutputToRender(post_f2{0, 0}, post_f2{0.5f,
     0.5f})` → (0.25, 0.25) and `postOutputToRender(post_f2{3, 1}, post_f2{0.5f, 0.25f})` → (1.75, 0.375) (the stub gives
     (0, 0) and (3, 1)).
  4. `a NaN is recognised by its bit pattern, an infinity is not` (exact booleans, no tolerance): `postIsNaN` true for
     `std::numeric_limits<float>::quiet_NaN()` and for `-std::numeric_limits<float>::quiet_NaN()`, false for
     `std::numeric_limits<float>::infinity()`, its negation, `0.0f` and `1.0f` (the stub gives false for all six). The C++
     test build has no fast-math option (`PHOSPHOR_WARNINGS` is its only option list), so these NaN values survive.
  5. `the seven POST_ float macros compute their standard functions` (`kMacroTol`, `float` arguments): `POST_MAX(2.0f, 3.0f)`
     → 3, `POST_MIN(3.0f, 2.0f)` → 2, `POST_CLAMP(-1.0f, 0.0f, 1.0f)` → 0, `POST_CLAMP(5.0f, 0.0f, 1.0f)` → 1,
     `POST_FLOOR(-1.5f)` → -2, `POST_LOG2(8.0f)` → 3, `POST_EXP2(3.0f)` → 8, `POST_SQRT(16.0f)` → 4 (every stub macro returns
     its first argument, which differs from each expected value).
  Each case name is prefixed `F17 05: ` (the JSON `tests` hold the full names). Each compared member and each boolean is
  one `CHECK` (never `REQUIRE`): 4 + 3 + 4 + 6 + 8 = 25 `CHECK`s, 21 of which fail against the stubs (case 4: the two NaN
  checks fail, the four others pass).
- **Red:** build with `tools/f16_build.sh f16-writer` (the `CONFIGURE_DEPENDS` glob of `tests/CMakeLists.txt` picks up the
  new `tests/f17/05.cmake`), then `{TESTS} -tc="F17 05:*"`: the build succeeds and the line that starts
  `[doctest] test cases:` reports 5 cases, 0 passed, 5 failed. doctest v2.5.3 pads each number to the width of the
  assertions line below it and then appends ` <n> skipped` (the cases the filter excluded), so with 25 `CHECK`s the line
  begins exactly `[doctest] test cases:  5 | 0 passed |  5 failed |` (two spaces before each 5), as modelled from
  `ConsoleReporter::test_run_end` by
  `python3 -I -c "import math; w=lambda v:math.ceil(math.log10(v+1)); L=lambda c,fc,a,fa:'test cases: %*d | %*d passed | %*d failed |'%(w(max(c,a)),c,w(max(c-fc,a-fa)),c-fc,w(max(fc,fa)),fc); print(repr(L(5,5,25,21))); print(repr(L(5,0,25,0)))"`
  → `'test cases:  5 | 0 passed |  5 failed |'` and `'test cases:  5 |  5 passed | 0 failed |'`. A different `CHECK` count
  changes only the padding; the counts are what is judged (conventions.md, "Commands in tickets").
- **Green:** none of its own: this step ends at the red run above; quote its `[doctest] test cases:` line in the step's
  report (no file) before any stub is replaced.
- **Stop if:** the C++ vector structs need more than the listed operators to express the four functions; the red line
  reports other than 5 cases or other than 5 failed; or the build fails.

### Step 2 — Common maths
- **Do:** Replace the four function stubs by the formulas of Contracts and the seven macro stubs by the spellings of
  Contracts (both branches).
- **Green:** after `tools/f16_build.sh f16-writer`, `{TESTS} -tc="F17 05:*"` reports 5 cases, 5 passed, 0 failed: the line
  begins `[doctest] test cases:  5 |  5 passed | 0 failed |` (padding as modelled in Step 1).
- **Stop if:** a case can be made to pass only by comparing the function with itself, or only with a tolerance larger than
  the one stated for it.

### Step 3 — The Metal side compiles the same source
- **Do:** Write `shaders/post_common.metal` as in Contracts. Request no pipeline for it and add no pass. Add the probe
  `f17_05_msl_post_common` to `tests/f17/05.cmake` in the form of Contracts: `f17_add_msl(05 post_common shaders/post_common.metal)`.
- **Green:** `tools/f16_build.sh f16-writer` succeeds (it compiles every `shaders/*.metal` into the shader library, the new
  file included, and re-globs `tests/f17/05.cmake`); then ctest `f17_05_msl_post_common` passes (the Metal compiler builds
  this file with both headers included, every `POST_*` macro used and the nine spelling `static_assert`s holding,
  `-Wall -Werror`); `{SYNTAX}` exits 0 (the host code
  is unchanged); `{TESTS} -tc="F17 05:*"` still reports 5 cases, 5 passed, 0 failed. The probe has no red run
  of its own (there is no MSL stub): its mutant is in the JSON block.
- **Stop if:** the Metal compiler rejects `u32`, `post_f3`, a `POST_*` macro or `as_type<uint>` as spelled in Contracts,
  or a spelling `static_assert` fails (report the message and the line; never edit an expected string of the probe to
  match the header: the namespace rule or a spelling is wrong and tickets 04, 06, 07a, 08a depend on it;
  do not add a second copy of a function for one language and do not move a using-directive above an include).

## Done when
ctest `f17_05_doctest` passes (it runs `{TESTS} -tc="F17 05:*"`: 5 cases, 0 failed); ctest `f17_05_msl_post_common` passes;
`{SYNTAX}` exits 0. Writer, levels L0 and L1. Nothing in this ticket runs on the device: the probe
kernel is in no pipeline and no pass.

## Out of scope
Any effect maths (each effect has its own kernel ticket). Using the probe kernel in the frame.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `F17 05: luminance weighs each channel by its Rec. 709 weight`, which fails by value against the stub (0
  instead of 1, 0.2126, 0.7152, 0.0722); the red run reports `5 | 0 passed | 5 failed` (the macro case fails against the
  macro stubs, which return their first argument).
- Why `postIsNaN` reads the bits: the Metal library is built with fast math, which may fold `v != v`.
- Command that proves the ticket is written: ctest `f17_05_doctest` passing with 5 cases, then ctest
  `f17_05_msl_post_common` (the MSL probe), after `tools/f16_build.sh f16-writer`; `{SYNTAX}` exits 0.
- Where is the namespace of a shared header: `namespace phosphor {` in both languages; where are the using-directives of
  a `.metal` file: after its last include.
- C++ vector types: plain aggregates built with braces, the closed operator list of Contracts, no `operator==`.
- Tolerances: `kLumTol`, `kPreTol`, `kOutTol`, `kMacroTol` of Step 1 (8 float32 ULPs of each case's largest expected value).
- Stops: a test that only compares the function with itself or passes only with a larger tolerance; operators beyond the
  list; a red that does not report 5 failed or does not build; a spelling the Metal compiler rejects or a spelling
  `static_assert` of the probe that fails.
- How the MSL column of the macros is checked without a GPU: the probe's nine `static_assert`s compare each stringized
  expansion with the contract text (the Metal compiler does not evaluate `metal::max` at compile time).
- Header layout: `#pragma once`; the prelude includes `gpu_types.h` and `fp_strict.h` (kept for later strict headers),
  `<bit>` and `<cmath>` only in its C++ branch, defines its macros before and its types inside its own
  `namespace phosphor { … }`; `post_common_math.h` includes only the prelude and opens and closes its own namespace.
