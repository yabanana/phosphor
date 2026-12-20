```json plan-ticket
{
 "id": "31",
 "title": "Shutter sampling: the time offset of sub-frame i of n inside the shutter interval",
 "epic": "F17.3",
 "kind": "kernel",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "05",
   "why": "the header uses POST_FN of post_prelude.h and the u32 alias of gpu_types.h that the prelude includes; the first lines of an F17 .metal file and the form of an MSL probe are stated there"
  },
  {
   "id": "02",
   "why": "tests/f17/31.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_31_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D09",
  "D15"
 ],
 "lane": "motion-blur",
 "owns": [
  "src/renderer/post/shutter_sampling.h",
  "tests/f17/test_shutter_sampling.cpp",
  "tests/f17/msl/31_shutter_sampling.metal",
  "tests/f17/31.cmake"
 ],
 "tests": [
  {
   "id": "F17 31: offsets are symmetric about the frame time",
   "level": "L1",
   "mutant": "compute the offset at the left edge of the stratum (index / count - 0.5): for count 4 and shutter 0.5 the offsets become -0.25, -0.125, 0, 0.125 and offset(0) = -0.25 is no longer -offset(3) = -0.125"
  },
  {
   "id": "F17 31: offsets span exactly the shutter fraction",
   "level": "L1",
   "mutant": "drop the factor shutterFraction: for count 4 and shutter 0.5 the offsets become -0.375, -0.125, 0.125, 0.375 instead of -0.1875, -0.0625, 0.0625, 0.1875"
  },
  {
   "id": "F17 31: offsets are strictly increasing by one stratum width",
   "level": "L1",
   "mutant": "negate the numerator (count - 2 * index - 1): for count 64 and shutter 0.5 offset(1) - offset(0) becomes -0.0078125 instead of +0.0078125"
  },
  {
   "id": "F17 31: a single sub-frame sits on the frame time",
   "level": "L1",
   "mutant": "use (index + 1) / count - 0.5 (right edge): for count 1 and shutter 0.5 the offset is 0.25 instead of 0"
  },
  {
   "id": "f17_31_msl_shutter",
   "level": "L0",
   "mutant": "declare shutterSampleOffset outside namespace phosphor: the Metal compiler stops with an error that names u32 (the host build also stops: src/core/types.h declares u32 inside namespace phosphor)"
  }
 ],
 "gates": [],
 "state": "frozen",
 "anchors": [
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only (no GPU); the form that the helper f17_add_msl of ticket 02 wraps for the probe f17_31_msl_shutter"
  }
 ]
}
```

## Objective
One function gives, for sub-frame `index` of `count`, the time at which the accumulation reference renders it, as a fraction of
the frame time measured from the frame time itself, with the shutter interval centred on the frame time.

## Contracts
- Decision D09: the shutter interval is centred on the frame time. Decision D15: the tier-B reference averages frames rendered
  at sampled times inside the shutter interval. This ticket fixes the sampled times; ticket 09e calls the function (the scene time of sub-frame `i` of group `k`
  is `frameTime · ((k + 1) + shutterSampleOffset(i, n, shutter))` there), this ticket does not wire it.
- File `src/renderer/post/shutter_sampling.h`, header-only, includes `renderer/post/post_prelude.h` (ticket 05) and nothing
  else, declares its functions inside `namespace phosphor`, uses only `float`, `u32`, `int` and the casts `float(...)` and
  `int(...)`, so that the same text compiles as C++ and as MSL. No shader of the phase includes it (its one caller is the
  C++ function `postReferenceStep` of ticket 09e); the MSL half of the claim is therefore checked here, by the probe of
  step 3 (conventions rule R9: a header shared by C++ and MSL is first compiled as MSL in the ticket that owns it).
- Symbols and units:
  - `index`: 0-based number of the sub-frame, `0 <= index < count`.
  - `count`: number of sub-frames of one accumulated frame, `count >= 1`.
  - `shutterFraction`: the open time of the shutter divided by the frame time, dimensionless, in (0, 1]
    (`MotionBlurSettings::shutterFraction` of ticket 04, default 0.5).
  - return value: dimensionless fraction of the frame time. Sub-frame `index` is rendered at scene time
    `t0 + frameTime * shutterSampleOffset(index, count, shutterFraction)`, where `t0` is the scene time of the frame in seconds
    and `frameTime` its duration in seconds (1/60 s when the application runs with `--fixed-timestep`). A negative value is before the
    frame time, a positive one after it.
- Exact signatures and formulas:
  - `POST_FN float shutterSampleOffset(u32 index, u32 count, float shutterFraction)` returns
    `shutterFraction * float(int(2u * index + 1u) - int(count)) / float(2u * count)`; it returns `0.0f` when `count == 0`.
    This is the centre of stratum `index` when the interval `[-shutterFraction / 2, +shutterFraction / 2]` is cut into `count`
    equal strata. The numerator `2 * index + 1 - count` is an integer that changes sign exactly when `index` is replaced by
    `count - 1 - index`, so the symmetry holds bit for bit.
  - **The same rule as a fraction of the open interval (conventions rule R7).** Sub-frame `index` of `count` samples the
    time `(index + 0.5) / count` of the open interval, 0 being the instant the shutter opens and 1 the instant it closes:
    `shutterSampleOffset(index, count, s) = s · ((index + 0.5) / count − 0.5)`, the same number as the integer form above
    (`(index + 0.5) / count − 0.5 = (2·index + 1 − count) / (2·count)`). The samples are equally weighted and never fall on
    an end of the interval. Ticket 09e (the scene time of sub-frame `i` of group `k`) and the `segment` validator of ticket
    09d (its sub-frame bias `sqrt(1 − 1/n²)` is the variance of exactly these `n` positions) rely on this rule; a change of
    the sample positions here goes back to both tickets.
  - `POST_FN float shutterStratumWidth(u32 count, float shutterFraction)` returns `shutterFraction / float(count)`; it returns
    `0.0f` when `count == 0`.
- Reference values, computed by `python3 -I -c "print([0.5*((i+0.5)/4-0.5) for i in range(4)])"` →
  `[-0.1875, -0.0625, 0.0625, 0.1875]` (count 4, shutter 0.5), and by
  `python3 -I -c "print(0.5*(0.5/64-0.5), 0.5*(63.5/64-0.5), 0.5/64)"` → `-0.24609375 0.24609375 0.0078125` (count 64, shutter 0.5:
  first offset, last offset, stratum width). All of these are exact binary fractions, so the tests compare them with `==`.
  For count 5 and shutter 0.5 the middle offset (index 2) is exactly 0.

## Steps
### Step 1 — Stub header and tests (red by value)
- **Do:** Create `src/renderer/post/shutter_sampling.h` with the two signatures of Contracts and stub bodies: both functions
  `return 1.0f;` (a constant that no case accepts). Write `tests/f17/test_shutter_sampling.cpp` with the four doctest cases of
  the JSON block and `tests/f17/31.cmake` with the single line `f17_add_doctest(31 test_shutter_sampling.cpp)` (helper of
  ticket 02: it adds the source to `phosphor_tests` and registers ctest `f17_31_doctest`). Case contents:
  1. symmetric: for every (count, shutter) in {1, 4, 5, 64} × {0.5f, 1.0f} and every `index` in `0 … count - 1` (loop variables
     `u32`; count is never 0 here, so `count - 1 - index` does not wrap), check
     `shutterSampleOffset(index, count, s) == -shutterSampleOffset(count - 1 - index, count, s)`; check
     `shutterSampleOffset(2, 5, 0.5f) == 0.0f`.
  2. span: check the four literals of count 4 above with `==`; for count in {4, 64} and shutter 0.5 check
     `shutterSampleOffset(0, count, 0.5f) - shutterStratumWidth(count, 0.5f) / 2 == -0.25f` and
     `shutterSampleOffset(count - 1, count, 0.5f) + shutterStratumWidth(count, 0.5f) / 2 == 0.25f`.
  3. increasing: for count 64 and shutter 0.5, for every `index < 63` check
     `shutterSampleOffset(index + 1, 64, 0.5f) - shutterSampleOffset(index, 64, 0.5f) == 0.0078125f`.
  4. single: `shutterSampleOffset(0, 1, 0.5f) == 0.0f` and `shutterSampleOffset(0, 0, 0.5f) == 0.0f` and
     `shutterStratumWidth(0, 0.5f) == 0.0f`.
- **Red:** `{TESTS} -tc="F17 31:*"` builds and reports `test cases: 4 | 0 passed | 4 failed`: with the constant 1 the
  symmetric case sees `1 == -1`, the span case `1 == -0.1875`, the increasing case a difference of 0, the single case
  `1 == 0`.
- **Green:** after step 2, `{TESTS} -tc="F17 31:*"` reports `test cases: 4 | 4 passed`.
- **Stop if:** `tests/f17/05.cmake` does not exist or `tests/CMakeLists.txt` has no function `f17_add_doctest` (tickets 05 and
  02 are not merged in the base); the red run reports a case as passed (name the case: its checks do not constrain the stub).

### Step 2 — The formulas
- **Do:** Replace the two stub bodies in `src/renderer/post/shutter_sampling.h` by the formulas of Contracts.
- **Green:** `{TESTS} -tc="F17 31:*"` → `test cases: 4 | 4 passed`; ctest `f17_31_doctest` passes.
- **Stop if:** one of the `==` comparisons of step 1 fails although the formula is the one of Contracts (the values were
  computed as exact binary fractions: report the value the test printed, do not replace `==` by a tolerance).

### Step 3 — The MSL side compiles the same source
- **Do:** Write `tests/f17/msl/31_shutter_sampling.metal` with the first lines ticket 05 states for an F17 `.metal` file
  (`#include <metal_stdlib>`, `#include "renderer/post/post_prelude.h"`, then `#include "renderer/post/shutter_sampling.h"`,
  then `using namespace metal;` and `using namespace phosphor;`) and one kernel
  `kernel void shutter_sampling_probe(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]])` whose body
  is `out[tid] = shutterSampleOffset(tid, 64u, 0.5f) + shutterStratumWidth(64u, 0.5f);`. Register it in
  `tests/f17/31.cmake` as ctest `f17_31_msl_shutter`: the registration is the one line `f17_add_msl(31 shutter tests/f17/msl/31_shutter_sampling.metal)` of ticket 02 (rule R7, the form ticket 05
  states once for every F17 probe); the helper wraps the command, the flags and the guard of the anchor.
- **Green:** ctest `f17_31_msl_shutter` passes (a compiler run with warnings as errors, no GPU: the writer runs it — on macOS the writer's build already runs the Metal
  compiler on every `shaders/*.metal`, rule R9 — and the orchestrator runs it again at merge).
- **Stop if:** the Metal compiler rejects a construct of the header that the C++ compiler accepts (report the diagnostic;
  do not fork the function per language).

## Done when
ctest `f17_31_doctest` passes (it runs `{TESTS} -tc="F17 31:*"` → `test cases: 4 | 4 passed`; writer, L1); ctest
`f17_31_msl_shutter` passes (writer, and the orchestrator again at merge, L0). Nothing in this ticket runs on the
device.

## Out of scope
Rendering the sub-frames, averaging them and the option `--post-reference shutter:<n>` (tickets 09d and 09e). The choice of
`n` for each scene (tickets 35b and 37). Any jitter inside a stratum: the reference uses the stratum centres, so it is deterministic.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 31: offsets are symmetric about the frame time`; the red run builds and reports
  `test cases: 4 | 0 passed | 4 failed` (the stubs return 1).
- Command that proves the ticket is written: `{TESTS} -tc="F17 31:*"` reporting 4 passed; ctest names `f17_31_doctest`
  and `f17_31_msl_shutter` (the MSL probe of the header, rule R9).
- Stops: `tests/f17/05.cmake` or the helper `f17_add_doctest` missing; a case passing against the stubs; an exact comparison
  failing with the formula of Contracts.
