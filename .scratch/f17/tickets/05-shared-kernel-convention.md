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
   "id": "F17 05: luminance weights sum to one",
   "level": "L1",
   "mutant": "change the green weight from 0.7152 to 0.7512: postLuminance of (1, 1, 1) becomes 1.036"
  },
  {
   "id": "F17 05: pre-exposure scales every channel",
   "level": "L1",
   "mutant": "multiply only x and y in postPreExpose: for radiance (1e6, 1e6, 1e6) and exposure 1e-4 the z channel stays 1e6 instead of 100"
  },
  {
   "id": "F17 05: output pixel centre maps into render coordinates",
   "level": "L1",
   "mutant": "omit the + 0.5 pixel-centre offset: output pixel 0 at scale 0.5 maps to 0 instead of 0.25"
  },
  {
   "id": "F17 05: a NaN is recognised by its bit pattern, an infinity is not",
   "level": "L1",
   "mutant": "compare the masked bits with >= 0x7f800000 instead of >: postIsNaN(+infinity) returns true instead of false"
  },
  {
   "id": "f17_05_msl_post_common",
   "level": "L0",
   "mutant": "write the two u32 constants of post_common_math.h outside namespace phosphor: the Metal compiler stops with an error that names u32"
  }
 ],
 "gates": [],
 "state": "reviewed"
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
  - the types `post_f2`, `post_f3`, `post_f4`: the MSL `float2`, `float3`, `float4`; in C++ small structs with public members
    `x, y, z, w` (as many as the type has) and the component-wise operators `+`, `-`, `*` between two values and with a scalar;
  - seven macros for `float`, with exactly these spellings (MSL | C++, `<cmath>`): `POST_MAX(a, b)` =
    `metal::max((a), (b))` | `std::fmax((a), (b))`; `POST_MIN(a, b)` = `metal::min((a), (b))` | `std::fmin((a), (b))`;
    `POST_CLAMP(x, lo, hi)` = `metal::clamp((x), (lo), (hi))` | `std::fmin(std::fmax((x), (lo)), (hi))`; `POST_FLOOR(x)` =
    `metal::floor(x)` | `std::floor(x)`; `POST_LOG2(x)` = `metal::log2(x)` | `std::log2(x)`; `POST_EXP2(x)` =
    `metal::exp2(x)` | `std::exp2(x)`; `POST_SQRT(x)` = `metal::sqrt(x)` | `std::sqrt(x)`. The MSL side is qualified with
    `metal::` because a header is compiled BEFORE the `using namespace metal;` of its shader file (the pattern of the
    first anchor's file: `#define PHOSPHOR_MAX(a, b) metal::max((a), (b))`);
  - `POST_FLOAT_BITS(x)`: the 32 bits of a `float` as `u32` — `as_type<uint>(x)` in MSL (unqualified, as
    `src/renderer/emission_pack.h` writes it), `std::bit_cast<u32>(x)` (`<bit>`, C++20) in C++.
  It includes `renderer/gpu_types.h` (for `u32` on both sides) and `renderer/fp_strict.h`, and defines nothing those headers
  own.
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
- `src/renderer/post/post_common_math.h` (in `namespace phosphor` in both languages, by the rule above):
  - `PHOSPHOR_GPU_CONSTANT u32 POST_FLOAT_ABS_MASK = 0x7fffffffu;` and
    `PHOSPHOR_GPU_CONSTANT u32 POST_FLOAT_INF_BITS = 0x7f800000u;` — two `u32` constants at namespace scope, the form
    tickets 06 and 08a use for their own constants: the Metal compile of step 3 proves the namespace rule on them.
  - `float postLuminance(post_f3 c)` = `0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z`.
  - `post_f3 postPreExpose(post_f3 radiance, float exposure)` = `radiance * exposure` (D18: applied once, before any filter).
  - `post_f2 postOutputToRender(post_f2 outputPixel, post_f2 renderToOutput)` = `(outputPixel + 0.5) * renderToOutput`: the
    continuous render coordinate of the centre of the output pixel with integer index `outputPixel`. For output pixel (0, 0)
    and scale (0.5, 0.5) it returns (0.25, 0.25).
  - `bool postIsNaN(float v)` = `(POST_FLOAT_BITS(v) & POST_FLOAT_ABS_MASK) > POST_FLOAT_INF_BITS`. It is written on the bit pattern because
    the Metal library is built with fast math (comment of the second anchor's file), under which a comparison `v != v` may
    be folded to false. The two constants, computed by
    `python3 -I -c "import struct; print(hex(struct.unpack('<I', struct.pack('<f', float('inf')))[0]), hex(2**31-1))"` →
    `0x7f800000 0x7fffffff` (the bits of +infinity; the mask that drops the sign). Ticket 06 uses it for the NaN rule of
    decision D18.
- `shaders/post_common.metal` starts with the five lines above (it has no header of its own) and defines one kernel:
  ```
  kernel void post_common_probe(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
      const u32 bits = POST_FLOAT_BITS(1.0f) & POST_FLOAT_ABS_MASK; // u32 and a u32 constant of a shared header, in MSL
      if (tid == 0)
          out[0] = (postIsNaN(1.0f) || bits == 0u) ? 0.0f : postLuminance(float3(1.0f));
  }
  ```
  It exists only so that the Metal compiler builds the two headers of this ticket; it is in no pipeline and no pass and
  no other ticket edits it (tickets 04 and 06 compile their own headers with their own probes, rule R9).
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
- **Do:** Write `post_prelude.h` as in Contracts. Write `post_common_math.h` with the four functions as stubs: `postLuminance`
  returns 0, `postPreExpose` returns its input unchanged, `postOutputToRender` returns its first argument unchanged,
  `postIsNaN` returns false. Write `tests/f17/test_post_common_math.cpp` with the four cases and `tests/f17/05.cmake` holding
  the one line `f17_add_doctest(05 test_post_common_math.cpp)` (helper of ticket 02; it registers ctest `f17_05_doctest`).
  Expected values are literals stated in the test comments (1.0 for the luminance of (1, 1, 1); (100, 100, 100) for radiance
  (1e6, 1e6, 1e6) and exposure 1e-4; (0.25, 0.25); `postIsNaN` true for `std::numeric_limits<float>::quiet_NaN()` and for
  its negation, false for `+infinity`, `-infinity`, 0 and 1), never a call of the function under test.
- **Red:** `{TESTS} -tc="F17 05:*"` builds and reports `test cases: 4 | 0 passed | 4 failed`.
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** the C++ vector structs need more than the listed operators to express the four functions.

### Step 2 — Common maths
- **Do:** Replace the four stubs by the formulas of Contracts.
- **Green:** `{TESTS} -tc="F17 05:*"` reports `test cases: 4 | 4 passed | 0 failed`.
- **Stop if:** a case can be made to pass only by comparing the function with itself.

### Step 3 — The Metal side compiles the same source
- **Do:** Write `shaders/post_common.metal` as in Contracts. Request no pipeline for it and add no pass. Add the probe
  `f17_05_msl_post_common` to `tests/f17/05.cmake` in the form of Contracts: `f17_add_msl(05 post_common shaders/post_common.metal)`.
- **Green:** ctest `f17_05_msl_post_common` passes (the Metal compiler builds this file with both headers included,
  `-Wall -Werror`); `{SYNTAX}` exits 0 (the host code is unchanged); the writer build still builds its shader library with
  the new file.
- **Stop if:** the Metal compiler rejects `u32`, `post_f3`, a `POST_*` macro or `as_type<uint>` as spelled in Contracts
  (report the message and the line: the namespace rule or a spelling is wrong and tickets 04, 06, 07a, 08a depend on it;
  do not add a second copy of a function for one language and do not move a using-directive above an include).

## Done when
ctest `f17_05_doctest` passes (it runs `{TESTS} -tc="F17 05:*"`: 4 cases, 0 failed); ctest `f17_05_msl_post_common` passes;
`{SYNTAX}` exits 0. Writer, levels L0 and L1. Nothing in this ticket runs on the device: the probe
kernel is in no pipeline and no pass.

## Out of scope
Any effect maths (each effect has its own kernel ticket). Using the probe kernel in the frame.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `F17 05: luminance weights sum to one`, which fails by value against the stub (0 instead of 1); the red
  run reports 4 failed of 4.
- Why `postIsNaN` reads the bits: the Metal library is built with fast math, which may fold `v != v`.
- Command that proves the ticket is written: ctest `f17_05_doctest` passing with 4 cases, then ctest
  `f17_05_msl_post_common` (the MSL probe).
- Where is the namespace of a shared header: `namespace phosphor {` in both languages; where are the using-directives of
  a `.metal` file: after its last include.
- Stops: a test that only compares the function with itself; operators beyond the list; a spelling that differs between compilers.
