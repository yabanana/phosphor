```json plan-ticket
{
 "id": "04",
 "title": "Contract: post settings, lens model and the GPU parameter blocks of the chain",
 "epic": "F17.0",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "its test file is registered through tests/f17 with the helper f17_add_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D06",
  "D09",
  "D11",
  "D14",
  "D18"
 ],
 "lane": "foundation",
 "owns": [
  "src/renderer/post/post_settings.h",
  "src/renderer/post/post_chain_layout.h",
  "tests/f17/test_post_settings.cpp",
  "tests/f17/04.cmake",
  "tests/f17/msl/04_post_chain_layout.metal"
 ],
 "anchors": [
  {
   "file": "src/renderer/gpu_types.h",
   "find": "#define PHOSPHOR_STATIC_ASSERT(cond, msg) static_assert(cond, msg)",
   "why": "the size-assert macro every block of post_chain_layout.h uses (empty when compiled as MSL); this anchor does not move when ticket 46 changes GPUPostParams"
  },
  {
   "file": "src/renderer/post_layout.h",
   "find": "struct GPUPostParams {",
   "why": "the existing parameter block whose style (scalars only, one size assert, namespace phosphor) the five new blocks follow; ticket 46 changes its size from 64 to 80 bytes, which this ticket does not depend on"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared header as MSL with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps, used for this ticket's MSL probe"
  }
 ],
 "tests": [
  {
   "id": "F17 04: focal length from the field of view",
   "level": "L1",
   "mutant": "use tan(fovY) instead of tan(fovY / 2): the focal length for 60 degrees becomes 0.00692820 m instead of 0.02078461 m"
  },
  {
   "id": "F17 04: circle of confusion is zero at the focus distance and signed around it",
   "level": "L1",
   "mutant": "return cocScalePx without the factor (1 - depth * focusDistance / nearPlane): the value at the focus distance is 2.330431 px instead of 0"
  },
  {
   "id": "F17 04: validation refuses each out-of-range field",
   "level": "L1",
   "mutant": "accept fNumber <= 0: the case with fNumber = 0 returns true instead of false with a message holding 'lens.fNumber'"
  },
  {
   "id": "F17 04: defaults mean no effect",
   "level": "L1",
   "mutant": "default bloom.enabled to true: anyEffect(PostSettings{}) returns true instead of false"
  },
  {
   "id": "F17 04: a look-table path is the grade switch",
   "level": "L1",
   "mutant": "drop the lutPath term from anyEffect: settings with grade.lutPath = \"look.cube\" and nothing else give false instead of true"
  },
  {
   "id": "F17 04: parameter blocks have their documented sizes and offsets",
   "level": "L1",
   "mutant": "remove the pad field of GPUBloomParams: its size becomes 12 instead of 16 (the static assert and the case both fail)"
  },
  {
   "id": "f17_04_msl_layout",
   "level": "L0",
   "mutant": "declare the blocks outside namespace phosphor: the Metal compiler stops with an error that names u32"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One header defines every user-facing setting of the F17 chain with its unit, range and default, and one header defines the five
GPU parameter blocks the whole chain shares with MSL, so that every later ticket reads fields that already exist.

## Contracts
Rules R1 and R2 of `.scratch/f17/conventions.md` are applied here literally. Decisions: D06 (lens model), D09 (tile size),
D11 (the look-table size is read from the file), D14 (every effect off by default; status `owner`), D18 (pre-exposure).

### A. `src/renderer/post/post_settings.h` (C++ only, header-only, `namespace phosphor`)
Includes `core/types.h`, `<cmath>`, `<string>`. The member names of `PostSettings` are part of the contract: `lens`, `bloom`,
`dof`, `motionBlur`, `grade`, `lensEffects`, `fused`.

| struct (member of `PostSettings`) | field | type | unit | default | valid range |
|---|---|---|---|---|---|
| `LensSettings` (`lens`) | `sensorHeight` | `float` | m | 0.024 | (0, 0.1] |
| | `fNumber` | `float` | — | 2.8 | [0.5, 64] |
| | `focusDistance` | `float` | m, from the camera position along the view axis | 3.0 | greater than the focal length |
| | `bladeCount` | `u32` | — | 0 (circular) | 0 or 3…16 |
| | `bladeRotation` | `float` | rad | 0 | any finite |
| `BloomSettings` (`bloom`) | `enabled` | `bool` | — | false | — |
| | `strength` | `float` | — | 0.04 | [0, 1] |
| | `levels` | `u32` | — | 6 | 1…8 |
| | `dirtPath` | `std::string` | file path, empty = no lens dirt | empty | not checked here |
| | `dirtIntensity` | `float` | — | 0 | [0, 16] |
| `DofSettings` (`dof`) | `enabled` | `bool` | — | false | — |
| | `maxRadiusPx` | `float` | output px | 32 | [1, 64] |
| `MotionBlurSettings` (`motionBlur`) | `enabled` | `bool` | — | false | — |
| | `shutterFraction` | `float` | fraction of the frame time | 0.5 | (0, 1] |
| | `maxRadiusPx` | `float` | output px: the half-spread `R` of the blur (D09 amended 2026-12-17) | 32 | [1, 64] |
| | `samples` | `u32` | — | 12 | 4…32 |
| `GradeSettings` (`grade`) | `lutPath` | `std::string` | path of a `.cube` file, empty = no look table | empty | not checked here |
| | `evMin`, `evMax` | `float` | stops about 0.18 | −12, +12 | both finite, `evMin < evMax` |
| `LensEffectSettings` (`lensEffects`) | `chromaticStrength`, `vignetteStrength`, `grainStrength` | `float` | — | 0 | [0, 1] |
| | `grainSeed` | `u32` | — | 0 | any |
| `PostSettings` | `fused` | `bool` | — | false (`--post-chain explicit`) | — |

There is no `lutEnabled` and no `lutSize`: the look table is on exactly when `grade.lutPath` is not empty, and its size is read
from the file by the stage that loads it (rule R1, decision D11). A path is not opened or checked by this header: the stage
constructor does that (rule R1; ticket 07b proves the exit status for a missing file). `dirtIntensity > 0` with an empty
`dirtPath` is valid here and is refused by the option parser (ticket 03a).

Functions, all `inline`:
- `float lensFocalLength(float fovYRadians, float sensorHeight)` = `sensorHeight / (2 * tan(fovYRadians / 2))`, metres.
  `fovYRadians` is the vertical field of view.
- `float lensCocScalePx(const LensSettings &lens, float fovYRadians, float targetHeightPx)` =
  `(A * f / (s - f)) * (targetHeightPx / lens.sensorHeight)` with `f = lensFocalLength(fovYRadians, lens.sensorHeight)`,
  `A = f / lens.fNumber` (aperture diameter, metres), `s = lens.focusDistance`. It is the circle-of-confusion DIAMETER, in
  pixels of a target `targetHeightPx` rows high, of a point at infinity.
- `float lensCocPx(float cocScalePx, float depth, float focusDistance, float nearPlane)` =
  `cocScalePx * (1 - depth * focusDistance / nearPlane)`: signed diameter in pixels, negative in front of the focus plane,
  positive behind it. `depth` is the reverse-Z depth value (0 at infinity; view distance `z = nearPlane / depth` metres).
- `bool validatePostSettings(const PostSettings &settings, float fovYRadians, std::string &error)`: checks the fields in the
  order of the table and returns false at the first one outside its range, with `error` = `<member>.<field>` followed by
  ` out of range` (for example `lens.fNumber out of range`); `lens.focusDistance` is compared with
  `lensFocalLength(fovYRadians, lens.sensorHeight)`; a NaN in any `float` field is out of range. The row `evMin`, `evMax`
  is two checks in this order: `evMin` not finite, or `evMax` finite and `evMin >= evMax`, reports
  `grade.evMin out of range`; `evMax` not finite reports `grade.evMax out of range`. Returns true and leaves `error`
  untouched when every field is valid.
- `bool anyEffect(const PostSettings &settings)`: true when `bloom.enabled`, `dof.enabled` or `motionBlur.enabled` is set, or
  `!grade.lutPath.empty()`, or any of the three lens-effect strengths is above 0 (grain included: it acts inside the display
  kernel). It answers "does a run need `--post`"; whether an F17 pass exists is `postChainRequested` of ticket 06, where grain
  does not count.

Reference values for the tests, in double precision, computed by
`python3 -I -c "import math; h=0.024; f=h/(2*math.tan(math.radians(30))); A=f/2.8; k=A*f/(3-f)*1080/h; n=0.05; print(f, k, [k*(1-(n/z)*3/n) for z in (1.5,3,6)], h/(2*math.tan(math.radians(60))))"`
→ `0.020784609690826534 2.3304314167552147 [-2.3304314167552147, 0.0, 1.1652157083776074] 0.006928203230275511`:
focal length for 60 degrees 0.020784609690826534 m; `cocScalePx` for a 1080 px target with the default lens
2.3304314167552147; with `nearPlane` 0.05 the circle of confusion is −2.3304314167552147 px at 1.5 m, 0 at 3 m and
1.1652157083776074 px at 6 m (`depth = nearPlane / distance`); the last number is the first mutant's focal length. The tests
compare in `float` with a relative tolerance of 1e-5 and an absolute tolerance of 1e-6 for the zero.

### B. `src/renderer/post/post_chain_layout.h` (compiled as C++ and as MSL)
Includes `renderer/gpu_types.h`; `namespace phosphor { … }` in BOTH languages (the namespace rule of ticket 05, the form of
the second anchor's file: the MSL `u32` exists only inside that namespace); scalars only, because an MSL `float3` is 16-byte aligned; every block
has one `PHOSPHOR_STATIC_ASSERT(sizeof(<block>) == <bytes>, "<block>")` (first anchor). Ownership (rule R2): this header
holds ONLY the five blocks that `fillPostChainBlocks` of ticket 06 fills for the whole chain. A block one effect alone reads
(`GPUDofParams`, `GPUDofSample`, `GPUBloomLevelParams`, `GPUMotionBlurFrame`, `GPUFusedDisplayParams`) lives in that effect's
maths header with its own size assert and never repeats a field of a block below.

| block | bytes | fields in order |
|---|---|---|
| `GPUPostChainParams` | 56 | `u32 outputWidth, outputHeight, renderWidth, renderHeight; float renderToOutputX, renderToOutputY, exposure, deltaTime; u32 historyValid, frameIndex; float nearPlane; u32 flags; float jitterX, jitterY` |
| `GPULensParams` | 32 | `float focalLength, fNumber, focusDistance, sensorHeight, cocScalePx, maxCocRadiusPx; u32 bladeCount; float bladeRotation` |
| `GPUBloomParams` | 16 | `float strength, dirtIntensity; u32 levels, pad` |
| `GPUMotionBlurParams` | 16 | `float shutterFraction, maxRadiusPx; u32 samples, tileSize` |
| `GPUDisplayOpsParams` | 32 | `float lutEvMin, lutEvMax; u32 lutEnabled, pad; float chromaticStrength, vignetteStrength, tanHalfFovY, aspect` |

Sizes and the two offsets the test checks, computed by
`python3 -I -c "import struct; print(struct.calcsize('<4I4f2IfI2f'), struct.calcsize('<6fIf'), struct.calcsize('<2f2I'), struct.calcsize('<2f2I'), struct.calcsize('<2f2I4f'), struct.calcsize('<4I4f2IfI'), struct.calcsize('<2f2I'))"`
→ `56 32 16 16 32 48 16` (the five sizes in table order, then `offsetof(GPUPostChainParams, jitterX)` and
`offsetof(GPUDisplayOpsParams, chromaticStrength)`).

Meaning of every field (the value is written by `fillPostChainBlocks`, ticket 06, unless a ticket is named):

| field | meaning and unit |
|---|---|
| `chain.outputWidth`, `outputHeight` | size in pixels of the chain colour (the output size; every stage works at it, D01) |
| `chain.renderWidth`, `renderHeight` | size in pixels of the active region of depth and `Motion pixels` (the render size) |
| `chain.renderToOutputX`, `renderToOutputY` | render size / output size, per axis; multiply an output pixel coordinate by it to get the render pixel coordinate |
| `chain.exposure` | the multiplier the pre-exposure pass applied to the scene radiance this frame, when the CPU knows it: with auto-exposure off it is the manual exposure factor (the 1×1 `Exposure` texture then holds `1.0 × manualExposure`, kernel `exposure_reduce` of `shaders/post.metal`). With auto-exposure on, the multiplier of this frame is computed on the GPU in this frame and the field is 0, which means "not known on the CPU: read the exposure texture". No F17 kernel of this phase reads the field; it is never the multiplier still to apply (that is always 1: the input is pre-exposed) |
| `chain.deltaTime` | seconds between the previous frame and this one; 0 on a paused frame |
| `chain.historyValid` | 1 when the previous frame's motion and matrices describe this view, else 0 (first frame, camera cut, reset) |
| `chain.frameIndex` | the frame index of the run, starting at 0, truncated to 32 bits |
| `chain.nearPlane` | metres; view distance = `nearPlane / depth` |
| `chain.flags` | bit 0 `POST_CHAIN_FLAG_PRE_EXPOSED` (always set by ticket 06: the stage input is pre-exposed, D18); bit 8 `POST_CHAIN_FLAG_IDENTITY_OFFSET` (the control `identity-offset`). Both constants are defined by ticket 06 in `post_chain_math.h`; every other bit is 0 and reserved to ticket 06: a stage's own corruption bits travel in that stage's own block, never here |
| `chain.jitterX`, `jitterY` | the raster jitter of the frame: displacement in RENDER pixels, +right and +down, exactly `GPUTemporalParams::jitter` (`src/renderer/temporal_layout.h`); 0 when the frame has no jitter (rule R1). Which way a lookup applies it is stated once, in contract 4 of ticket 07 (the raster is displaced by +jitter: texel `p` holds the unjittered position `p + 0.5 − jitter`) |
| `lens.focalLength`, `sensorHeight`, `focusDistance` | metres (`focusDistance` is the value of the frame: a focus script of ticket 03a changes it per frame) |
| `lens.fNumber` | dimensionless |
| `lens.cocScalePx` | `lensCocScalePx` for the OUTPUT height: diameter in output pixels of a point at infinity |
| `lens.maxCocRadiusPx` | `DofSettings::maxRadiusPx`: the clamp of `|coc| / 2`, output pixels |
| `lens.bladeCount`, `bladeRotation` | 0 = circular aperture, else 3…16 blades; rotation in radians |
| `bloom.strength`, `dirtIntensity`, `levels` | the three `BloomSettings` values; `pad` is 0 |
| `motionBlur.shutterFraction` | fraction of the frame time the shutter is open, (0, 1] |
| `motionBlur.maxRadiusPx` | the half-spread `R` of the blur, output pixels: the whole blur vector is clamped to length `2R`, and the tile size is `R` (D09 amended 2026-12-17, [R123], [R124]; the option name `--motion-blur-max-radius` is unchanged). How a kernel uses it (the 0.5 px floor of the half-spread, the weights) is ticket 32's |
| `motionBlur.samples` | samples along the blur vector |
| `motionBlur.tileSize` | side of a tile of the tile-maximum pass, in OUTPUT pixels: `min(max(u32(ceil(maxRadiusPx)), 1), 64)` (D09 amended 2026-12-17: the tile size equals the half-spread `R`, [R122], [R123]) |
| `displayOps.lutEvMin`, `lutEvMax` | the shaping range of the look table in stops about 0.18 (`GradeSettings::evMin`, `evMax`) |
| `displayOps.lutEnabled` | 1 when `grade.lutPath` is not empty, else 0; `pad` is 0. The table size is NOT here: a kernel reads it from the texture width (D11) |
| `displayOps.chromaticStrength`, `vignetteStrength` | the two `LensEffectSettings` strengths, [0, 1] |
| `displayOps.tanHalfFovY` | `tan(fovY / 2)` of the vertical field of view, dimensionless |
| `displayOps.aspect` | output width / output height |

Grain has no field in any block of this ticket (rule R2): it is evaluated inside `post_fs` from `GPUPostParams`, which ticket 46
extends from 64 to 80 bytes. Ticket 46 is the only F17 ticket that edits `src/renderer/post_layout.h`; this ticket reads that
file only as a model (second anchor) and stays valid before and after ticket 46.

## Steps
### Step 1 — Stubs and tests (red)
- **Do:** Create `post_settings.h` with every struct, member name and default of section A and with the five functions
  defined as stubs: the three lens functions return 0, `validatePostSettings` returns false without touching `error`,
  `anyEffect` returns false. Write `tests/f17/test_post_settings.cpp` with the first five cases of the JSON block and
  `tests/f17/04.cmake` holding the one line `f17_add_doctest(04 test_post_settings.cpp)` (helper of ticket 02; it registers
  ctest `f17_04_doctest`). Each case holds at least one check the stubs fail:
  1. focal length for `fovYRadians = 1.0471976f`, sensor 0.024 → 0.02078461;
  2. `lensCocScalePx(LensSettings{}, 1.0471976f, 1080.0f)` → 2.330431; `lensCocPx` of that scale with `nearPlane` 0.05 and
     `focusDistance` 3 at depths `0.05f / 1.5f`, `0.05f / 3.0f`, `0.05f / 6.0f` → −2.330431, 0, 1.165216;
  3. `validatePostSettings(PostSettings{}, 1.0471976f, error)` is true; then one sub-case per row of the table with a range,
     each changing ONE field to a value outside it and expecting false and `error` equal to the `<member>.<field> out of range`
     text (`lens.sensorHeight = 0`, `lens.fNumber = 0`, `lens.focusDistance = 0.01f`, `lens.bladeCount = 2`,
     `lens.bladeRotation = NaN`, `bloom.strength = 1.5f`, `bloom.levels = 9`, `bloom.dirtIntensity = -1`,
     `dof.maxRadiusPx = 0.5f`, `motionBlur.shutterFraction = 0`, `motionBlur.maxRadiusPx = 65`, `motionBlur.samples = 3`,
     `grade.evMin = 12` with `evMax = 12` (message `grade.evMin out of range`), `grade.evMax = NaN` with the default
     `evMin` (message `grade.evMax out of range`), `grade.evMin = NaN` (message `grade.evMin out of range`),
     `lensEffects.chromaticStrength = 2`,
     `lensEffects.vignetteStrength = -0.1f`, `lensEffects.grainStrength = 1.5f`);
  4. `anyEffect(PostSettings{})` is false, and true after each of `bloom.enabled = true`, `dof.enabled = true`,
     `motionBlur.enabled = true`, `lensEffects.grainStrength = 0.5f` (one at a time);
  5. `PostSettings{}` has empty `bloom.dirtPath` and `grade.lutPath`; with `grade.lutPath = "look.cube"` alone `anyEffect` is
     true; with `bloom.dirtPath = "dirt.png"` alone it is false (dirt needs bloom).
- **Red:** `{TESTS} -tc="F17 04:*"` builds and reports `test cases: 5 | 0 passed | 5 failed`.
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** a default of the table is outside its own valid range.

### Step 2 — Settings and lens functions
- **Do:** Replace the five stubs by the formulas of section A.
- **Green:** `{TESTS} -tc="F17 04:*"` reports `test cases: 5 | 5 passed | 0 failed`.
- **Stop if:** `validatePostSettings` needs a parameter section A does not list.

### Step 3 — GPU parameter blocks
- **Do:** Write `post_chain_layout.h` with the five blocks of section B in table order, each followed by its size assert, and
  one comment per field carrying the unit of the meaning table. Add the sixth case of the JSON block: five
  `CHECK(sizeof(...) == N)` with 56, 32, 16, 16, 32, and `CHECK(offsetof(GPUPostChainParams, jitterX) == 48)`,
  `CHECK(offsetof(GPUDisplayOpsParams, chromaticStrength) == 16)`. A size is a compile-time fact, so this step has no red run
  of its own: the case is added together with the header.
  Write the MSL probe `tests/f17/msl/04_post_chain_layout.metal` (rule R9: a shared header is first compiled as MSL in the
  ticket that owns it): the lines `#include <metal_stdlib>`, `#include "renderer/post/post_chain_layout.h"`,
  `using namespace metal;`, `using namespace phosphor;` in this order, and one kernel
  ```
  kernel void test_post_chain_layout(constant GPUPostChainParams &chain [[buffer(0)]], constant GPULensParams &lens [[buffer(1)]],
                                     constant GPUBloomParams &bloom [[buffer(2)]], constant GPUMotionBlurParams &blur [[buffer(3)]],
                                     constant GPUDisplayOpsParams &ops [[buffer(4)]], device float *out [[buffer(5)]],
                                     uint tid [[thread_position_in_grid]]) {
      if (tid == 0)
          out[0] = chain.jitterX + float(chain.flags) + lens.cocScalePx + bloom.strength + float(blur.tileSize) + ops.aspect;
  }
  ```
  Register it in `tests/f17/04.cmake` as ctest `f17_04_msl_layout` with the helper of ticket 02 (rule R7):
  `f17_add_msl(04 layout tests/f17/msl/04_post_chain_layout.metal)`; the helper wraps the command, the flags and the guard
  of the last anchor. The file is never part of the shader library.
- **Green:** `{TESTS} -tc="F17 04:*"` reports `test cases: 6 | 6 passed | 0 failed`; ctest `f17_04_msl_layout` passes (a
  compiler run with warnings as errors: no GPU); `{SYNTAX}` exits 0 (it shows only that the host code still type-checks:
  it never compiles MSL).
- **Stop if:** a block cannot reach its documented size with the listed fields (the table is wrong: report the computed
  size); or the Metal compiler rejects the header (report the diagnostic; the form must stay the one of the second
  anchor's file: `namespace phosphor {` in both languages).

## Done when
ctest `f17_04_doctest` passes (it runs `{TESTS} -tc="F17 04:*"`, 6 cases, 0 failed), ctest `f17_04_msl_layout` passes (the
header compiled as MSL, one field of each block read) and `{SYNTAX}` exits 0. Writer, levels L0 and L1. Nothing in this
ticket runs on the device.

## Out of scope
Parsing the settings from the command line and refusing option combinations (ticket 03a). Filling the blocks (ticket 06) and
uploading them (ticket 07a). The flag constants of `chain.flags` (ticket 06). Opening the two files (the stage constructors of
tickets 14 and 45). Grain parameters and the size of `GPUPostParams` (ticket 46). Effect-only blocks (the maths header of each
effect).

## Cold-read answer key
- Files touched: the five files of `owns` (the fifth is the MSL probe of the layout header).
- First red test: `F17 04: focal length from the field of view`, which fails by value against the stub (0 instead of
  0.02078461); the red run reports 5 failed of 5.
- What switches the look table on: a non-empty `grade.lutPath`; there is no `lutEnabled` and no `lutSize`.
- Size of `GPUPostChainParams`: 56 bytes, with `jitterX` at offset 48.
- Command that proves the ticket is written: ctest `f17_04_doctest` passing with 6 cases, then ctest `f17_04_msl_layout`.
- Stops: a default outside its range; `validatePostSettings` needing another parameter; a block that cannot reach its size.
