"""Drafting script of the exemplar foundation tickets 02, 04, 05 (run once from the repository root; the ticket files are the
source of truth afterwards and are edited directly)."""
import sys

sys.path.insert(0, '.scratch/f17/gen')
from mk import ticket  # noqa: E402

A_CULL = {'file': 'src/renderer/cull_math.h', 'find': '#define PHOSPHOR_CULL_FN static __attribute__((unused))',
          'why': 'the existing pattern of a header compiled as C++ and as MSL'}
A_GLOB = {'file': 'tests/CMakeLists.txt',
          'find': 'file(GLOB F16_TEST_REGISTRATIONS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/f16/*.cmake)',
          'why': 'the per-ticket test registration block to copy for F17'}

ticket('02', 'per-ticket-registration', {
    'title': 'Per-ticket registration: tests/f17, Metal sources by glob, runner key modules', 'epic': 'F17.0',
    'kind': 'harness', 'lane': 'foundation', 'needs': ['f16-merge'],
    'owns': ['tests/CMakeLists.txt', 'cmake/App.cmake', 'tests/f17/02.cmake', 'tests/f17/test_f17_registration.cpp',
             'tools/f17_registry.py', 'tools/test_f17_registry.py', 'tools/f17_keys/02.py'],
    'anchors': [A_GLOB, {'file': 'cmake/App.cmake', 'find': '    src/platform/metal/post_processor.cpp',
                         'why': 'the explicit source list of the application, next to which the F17 glob is added'}],
    'tests': [
        {'id': 'F17 02: registration file is compiled', 'level': 'L1',
         'mutant': 'rename tests/f17/02.cmake to 02.cmake.off: the case is not built and the doctest filter reports 0 test cases'},
        {'id': 'test_02_duplicate_key_is_refused', 'level': 'L1',
         'mutant': 'remove the uniqueness check of f17_registry.load: two modules defining the same key load without an error'},
        {'id': 'test_02_count_is_derived', 'level': 'L1',
         'mutant': 'return a literal count instead of len(keys): adding a third fixture module leaves the count at 2'}]}, '''
## Objective
A later F17 ticket adds its tests, its Metal sources and its runner keys by creating files of its own, without editing any file
that another ticket also edits.

## Contracts
- Rule M4 of `.scratch/f17/method.md`; file locations of `.scratch/f17/conventions.md`.
- The F16 block at the anchor in `tests/CMakeLists.txt` is the model: a `CONFIGURE_DEPENDS` glob of `f16/*.cmake`, sorted, each
  file `include`d. The F17 block is the same with `f17` and comes directly after it.
- `cmake/App.cmake` lists the application sources one by one (anchor). F17 Metal sources are named
  `src/platform/metal/post_f17_*.cpp`; one `file(GLOB … CONFIGURE_DEPENDS …)` of that pattern is appended to the same target.
  The syntax check already globs `src/platform/metal/*.cpp`, so it needs no change.
- `tools/f17_registry.py`: `load(folder) -> dict` imports every `tools/f17_keys/*.py` in name order; each module defines
  `KEYS: dict[str, dict]`; a key defined by two modules raises `ValueError` naming both modules; `count(folder)` is `len` of the
  merged dict. No test anywhere asserts the total number of keys.

## Steps
### Step 1 — Test registration by glob
- **Do:** Append the F17 glob block to `tests/CMakeLists.txt`. Create `tests/f17/02.cmake` that adds
  `tests/f17/test_f17_registration.cpp` to `phosphor_tests`, and that file with one case `F17 02: registration file is
  compiled` checking `1 == 1`.
- **Red:** before the block exists, `{TESTS} -tc="F17 02:*"` reports `test cases: 0`.
- **Green:** the same command reports `test cases: 1 | 1 passed`.
- **Stop if:** the F16 glob block is not found at the anchor (the base is not the one this ticket was written for).

### Step 2 — Metal sources by glob
- **Do:** Append to the application target in `cmake/App.cmake` a `CONFIGURE_DEPENDS` glob of
  `src/platform/metal/post_f17_*.cpp`. Add no source file in this ticket.
- **Green:** configuring the writer build succeeds with zero files matched, and `{SYNTAX}` still passes.
- **Stop if:** the application target is not defined in `cmake/App.cmake`, or an empty glob makes the configure step fail.

### Step 3 — Key registry
- **Do:** Write `tools/f17_registry.py` as in Contracts, `tools/f17_keys/02.py` with `KEYS = {}` and a docstring that states the
  module format, and `tools/test_f17_registry.py` with the two Python tests. The tests build their fixture modules in a
  temporary folder; they do not depend on the real `tools/f17_keys/`.
- **Red:** `{PY} tools/test_f17_registry.py` fails with `ModuleNotFoundError` for `f17_registry` before the module exists.
- **Green:** it prints `OK` and exits 0. Register it in `tests/f17/02.cmake` as ctest `f17_registry_python`.
- **Stop if:** the Python tests of F16 are registered in a way this ticket cannot copy without editing another ticket's file.

## Done when
`{TESTS} -tc="F17 02:*"` → 1 passed; `{PY} tools/test_f17_registry.py` → `OK`; `{SYNTAX}` → exit 0. All three are L0/L1 and are
run by the writer.

## Out of scope
The pass names, options and report fields (tickets 03a, 03b). The harness scripts themselves (ticket 00).

## Cold-read answer key
- Files touched: the seven files of `owns`, nothing else.
- First red test: `F17 02: registration file is compiled`, absent because the glob block does not exist.
- Command that proves the ticket is written: `{TESTS} -tc="F17 02:*"` and `{PY} tools/test_f17_registry.py`.
- Stops: F16 block missing at the anchor; application target not in `cmake/App.cmake`; empty glob fails the configure step.
''')

ticket('04', 'post-settings-and-gpu-layouts', {
    'title': 'Contract: post settings, lens model and the GPU parameter blocks of the chain', 'epic': 'F17.0',
    'kind': 'contract', 'lane': 'foundation', 'decisions': ['D06', 'D14', 'D18'],
    'blocked_by': [{'id': '02', 'why': 'its test file is registered through tests/f17'}],
    'owns': ['src/renderer/post/post_settings.h', 'src/renderer/post/post_chain_layout.h',
             'tests/f17/test_post_settings.cpp', 'tests/f17/04.cmake'],
    'anchors': [{'file': 'src/renderer/post_layout.h',
                 'find': 'PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostParams) == 64, "post parameters");',
                 'why': 'the existing parameter block and the static-assert macro to follow'}],
    'tests': [
        {'id': 'F17 04: focal length from the field of view', 'level': 'L1',
         'mutant': 'use tan(fovY) instead of tan(fovY / 2): the focal length for 60 degrees becomes 0.00693 m instead of 0.02078 m'},
        {'id': 'F17 04: circle of confusion is zero at the focus distance and signed around it', 'level': 'L1',
         'mutant': 'return cocScalePx without the factor (1 - depth * focusDistance / nearPlane): the value at the focus distance is 2.33 px instead of 0'},
        {'id': 'F17 04: validation refuses each out-of-range field', 'level': 'L1',
         'mutant': 'accept fNumber <= 0: the case with fNumber = 0 no longer returns false'},
        {'id': 'F17 04: defaults mean no effect', 'level': 'L1',
         'mutant': 'default bloom.enabled to true: anyEffect(PostSettings{}) returns true'},
        {'id': 'F17 04: parameter blocks have their documented sizes', 'level': 'L1',
         'mutant': 'remove the pad field of GPUBloomParams: its size becomes 12 and the case fails'}]}, '''
## Objective
One header defines every user-facing setting of the F17 chain with its unit, range and default, and one header defines the GPU
parameter blocks shared with MSL, so that every later ticket reads fields that already exist.

## Contracts
`src/renderer/post/post_settings.h` (C++ only, header-only, namespace `phosphor`):

| struct | field | unit | default | valid range |
|---|---|---|---|---|
| `LensSettings` | `sensorHeight` | m | 0.024 | (0, 0.1] |
| | `fNumber` | — | 2.8 | [0.5, 64] |
| | `focusDistance` | m | 3.0 | greater than the focal length |
| | `bladeCount` | — | 0 (circular) | 0 or 3…16 |
| | `bladeRotation` | rad | 0 | any finite |
| `BloomSettings` | `enabled` | — | false | — |
| | `strength` | — | 0.04 | [0, 1] |
| | `levels` | — | 6 | 1…8 |
| | `dirtIntensity` | — | 0 | [0, 16] |
| `DofSettings` | `enabled` | — | false | — |
| | `maxRadiusPx` | output px | 32 | [1, 64] |
| `MotionBlurSettings` | `enabled` | — | false | — |
| | `shutterFraction` | fraction of the frame time | 0.5 | (0, 1] |
| | `maxRadiusPx` | output px | 32 | [1, 64] |
| | `samples` | — | 12 | 4…32 |
| `GradeSettings` | `lutEnabled` | — | false | — |
| | `lutSize` | texels per axis | 33 | 17, 33 or 65 |
| | `evMin`, `evMax` | stops about 0.18 | −12, +12 | `evMin < evMax` |
| `LensEffectSettings` | `chromaticStrength`, `vignetteStrength`, `grainStrength` | — | 0 | [0, 1] |
| | `grainSeed` | — | 0 | any |
| `PostSettings` | one member of each struct above, and `fused` (bool, default false) | | | |

Functions, all `inline`:
- `float lensFocalLength(float fovYRadians, float sensorHeight)` = `sensorHeight / (2 * tan(fovYRadians / 2))`.
- `float lensCocScalePx(const LensSettings &lens, float fovYRadians, float targetHeightPx)` =
  `(A * f / (s - f)) * (targetHeightPx / lens.sensorHeight)` with `f` the focal length, `A = f / lens.fNumber`,
  `s = lens.focusDistance`.
- `float lensCocPx(float cocScalePx, float depth, float focusDistance, float nearPlane)` =
  `cocScalePx * (1 - depth * focusDistance / nearPlane)`: signed diameter in pixels, negative in front of the focus plane.
  `depth` is the reverse-Z depth value (0 at infinity).
- `bool validatePostSettings(const PostSettings &settings, float fovYRadians, std::string &error)`: returns false with a message
  that names the first field outside its range.
- `bool anyEffect(const PostSettings &settings)`: true when any `enabled`, `lutEnabled` or a lens-effect strength above 0 is set.

Reference values for the tests, in double precision, computed by
`python3 -c "import math; h=0.024; f=h/(2*math.tan(math.radians(30))); A=f/2.8; print(f, A*f/(3-f)*1080/h)"`:
focal length 0.020784609690826534 m; `cocScalePx` for a 1080 px target 2.3304314167552147. With `nearPlane` 0.05 the circle of
confusion is −2.3304314167552147 px at 1.5 m, 0 at 3 m and 1.1652157083776074 px at 6 m (depth = `nearPlane` / distance). The
tests compare in `float` with a relative tolerance of 1e-5 and an absolute tolerance of 1e-6 for the zero.

`src/renderer/post/post_chain_layout.h` (compiled as C++ and as MSL; scalars only, because an MSL `float3` is 16-byte aligned;
every block has a `PHOSPHOR_STATIC_ASSERT` on its size):

| block | bytes | fields in order |
|---|---|---|
| `GPUPostChainParams` | 48 | `u32 outputWidth, outputHeight, renderWidth, renderHeight; float renderToOutputX, renderToOutputY, exposure, deltaTime; u32 historyValid, frameIndex; float nearPlane; u32 flags` |
| `GPULensParams` | 32 | `float focalLength, fNumber, focusDistance, sensorHeight, cocScalePx, maxCocRadiusPx; u32 bladeCount; float bladeRotation` |
| `GPUBloomParams` | 16 | `float strength, dirtIntensity; u32 levels, pad` |
| `GPUMotionBlurParams` | 16 | `float shutterFraction, maxRadiusPx; u32 samples, tileSize` |
| `GPUDisplayOpsParams` | 48 | `float lutEvMin, lutEvMax; u32 lutSize, lutEnabled; float chromaticStrength, vignetteStrength, tanHalfFovY, aspect, grainStrength; u32 grainSeed, frameIndex, pad` |

Bit 0 of `GPUPostChainParams::flags`: the input is already pre-exposed (D18). `renderToOutputX/Y` = render size / output size.

## Steps
### Step 1 — Settings and lens functions, test first
- **Do:** Write `tests/f17/test_post_settings.cpp` with the first four cases of the JSON block and `tests/f17/04.cmake`
  registering it; then `post_settings.h` as in Contracts.
- **Red:** the test file does not compile before `post_settings.h` exists (`'renderer/post/post_settings.h' file not found`).
- **Green:** `{TESTS} -tc="F17 04:*"` reports `test cases: 4 | 4 passed`.
- **Stop if:** a default of the table is outside its own valid range, or `validatePostSettings` needs a parameter the Contracts
  do not list.

### Step 2 — GPU parameter blocks
- **Do:** Add the case `F17 04: parameter blocks have their documented sizes` (five `CHECK(sizeof(...) == N)`); then write
  `post_chain_layout.h` with the five blocks, the size asserts and the include of `renderer/gpu_types.h`, in the style of the
  anchor file.
- **Red:** the new case does not compile before the header exists.
- **Green:** `{TESTS} -tc="F17 04:*"` reports `test cases: 5 | 5 passed`; `{SYNTAX}` passes.
- **Stop if:** a block cannot reach its documented size with the listed fields (the table is wrong: report the computed size).

## Done when
`{TESTS} -tc="F17 04:*"` → `5 passed`, `{SYNTAX}` → exit 0 (writer, L0 and L1). Nothing in this ticket runs on the device.

## Out of scope
Parsing the settings from the command line (ticket 03a). Uploading the blocks (ticket 07). Any use of a field by a kernel.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 04: focal length from the field of view`, which does not compile because the header is missing.
- Command that proves the ticket is written: `{TESTS} -tc="F17 04:*"` reporting 5 passed.
- Stops: a default outside its range; a block that cannot reach its documented size.
''')

ticket('05', 'shared-kernel-convention', {
    'title': 'Shared-kernel convention: the prelude compiled as C++ and as MSL, a first kernel and its twin test',
    'epic': 'F17.0', 'kind': 'kernel', 'lane': 'foundation', 'decisions': ['D13', 'D18'],
    'blocked_by': [{'id': '02', 'why': 'its test file is registered through tests/f17'}],
    'owns': ['src/renderer/post/post_prelude.h', 'src/renderer/post/post_common_math.h', 'shaders/post_common.metal',
             'tests/f17/test_post_common_math.cpp', 'tests/f17/05.cmake'],
    'anchors': [A_CULL, {'file': 'src/renderer/fp_strict.h',
                         'find': '#define PHOSPHOR_FP_STRICT _Pragma("clang fp contract(off)")',
                         'why': 'the only place that defines the strict floating-point pragmas'}],
    'tests': [
        {'id': 'F17 05: luminance weights sum to one', 'level': 'L1',
         'mutant': 'change the green weight from 0.7152 to 0.7512: postLuminance of (1, 1, 1) becomes 1.036'},
        {'id': 'F17 05: pre-exposure scales every channel', 'level': 'L1',
         'mutant': 'multiply only x and y in postPreExpose: for radiance (1e6, 1e6, 1e6) and exposure 1e-4 the z channel stays 1e6 instead of 100'},
        {'id': 'F17 05: output pixel centre maps into render coordinates', 'level': 'L1',
         'mutant': 'omit the + 0.5 pixel-centre offset: output pixel 0 at scale 0.5 maps to 0 instead of 0.25'}]}, '''
## Objective
One prelude header lets a post kernel be written once and compiled both by the C++ compiler (for doctest) and by the Metal
compiler (for the GPU), and three first functions prove it end to end with a twin test.

## Contracts
- Pattern to follow: the anchor in `src/renderer/cull_math.h` (`#ifdef __METAL_VERSION__` selects the MSL spellings, otherwise
  the C++ ones).
- `src/renderer/post/post_prelude.h` defines, for both languages:
  - `POST_FN`: `static inline __attribute__((unused))` in MSL, `inline` in C++;
  - the types `post_f2`, `post_f3`, `post_f4`: the MSL `float2`, `float3`, `float4`; in C++ small structs with public members
    `x, y, z, w` (as many as the type has) and the component-wise operators `+`, `-`, `*` between two values and with a scalar;
  - `POST_MAX`, `POST_MIN`, `POST_CLAMP`, `POST_FLOOR`, `POST_LOG2`, `POST_EXP2`, `POST_SQRT` for `float`.
  It includes `renderer/fp_strict.h` and defines nothing that header owns.
- F17 tests compare C++ results with tolerances stated in each ticket, never by bit equality, unless a ticket says "0 ULP" and
  marks the function `PHOSPHOR_FP_STRICT`.
- `src/renderer/post/post_common_math.h` (in `namespace phosphor` when compiled as C++):
  - `float postLuminance(post_f3 c)` = `0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z`.
  - `post_f3 postPreExpose(post_f3 radiance, float exposure)` = `radiance * exposure` (D18: applied once, before any filter).
  - `post_f2 postOutputToRender(post_f2 outputPixel, post_f2 renderToOutput)` = `(outputPixel + 0.5) * renderToOutput`: the
    continuous render coordinate of the centre of the output pixel with integer index `outputPixel`. For output pixel (0, 0)
    and scale (0.5, 0.5) it returns (0.25, 0.25).
- `shaders/post_common.metal` includes both headers and defines one kernel `post_common_probe` that writes
  `postLuminance(float3(1))` into element 0 of a one-element `float` buffer bound at index 0. It exists only so that the Metal
  compiler builds the two headers.

## Steps
### Step 1 — Twin test first
- **Do:** Write `tests/f17/test_post_common_math.cpp` with the three cases and `tests/f17/05.cmake`. Expected values are
  written as literals computed by hand in the test comments (1.0; (100, 100, 100); (0.25, 0.25)), never by calling the function
  under test.
- **Red:** it does not compile: `'renderer/post/post_common_math.h' file not found`.
- **Green:** after step 2, `{TESTS} -tc="F17 05:*"` reports `test cases: 3 | 3 passed`.
- **Stop if:** a case can be made to pass only by comparing the function with itself.

### Step 2 — Prelude and common maths
- **Do:** Write `post_prelude.h` and `post_common_math.h` as in Contracts.
- **Green:** `{TESTS} -tc="F17 05:*"` → 3 passed.
- **Stop if:** the C++ vector structs need more than the listed operators to express the three functions.

### Step 3 — The Metal side compiles the same source
- **Do:** Write `shaders/post_common.metal` as in Contracts. Request no pipeline for it and add no pass.
- **Green:** `{SYNTAX}` passes. Orchestrator, L2: the shader library of the reference build builds with the new file.
- **Stop if:** the prelude needs a spelling that differs between the two compilers and is not in the Contracts list.

## Done when
`{TESTS} -tc="F17 05:*"` → 3 passed and `{SYNTAX}` → exit 0 (writer). Orchestrator, L2: the shader library builds.

## Out of scope
Any effect maths (each effect has its own kernel ticket). Using the probe kernel in the frame.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `F17 05: luminance weights sum to one`, which does not compile because the header is missing.
- Command that proves the ticket is written: `{TESTS} -tc="F17 05:*"` reporting 3 passed, then `{SYNTAX}`.
- Stops: a test that only compares the function with itself; operators beyond the list; a spelling that differs between compilers.
''')
print('written: 02, 04, 05')
