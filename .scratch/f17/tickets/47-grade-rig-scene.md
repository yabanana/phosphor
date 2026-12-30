```json plan-ticket
{
 "id": "47",
 "title": "Scene grade-rig: a wall of emissive cells on both sides of reference white, replacing the stub of ticket 08c",
 "epic": "F17.4",
 "kind": "fixture",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "08c",
   "why": "it owns the host of --post-scene, the option wiring, PostSceneParams and the stub header src/testbench/post_scenes/grade-rig.h whose body this ticket replaces (conventions rules R5 and R8); step 2 reruns its ctest f17_08c_doctest on the replaced header"
  },
  {
   "id": "03a",
   "why": "it parses --post-scene and --fov-y and freezes the scene name grade-rig in f17::kPostScenes"
  },
  {
   "id": "09b",
   "why": "step 4 runs tools/f17_smoke.py, which judges gate GRD-S3"
  },
  {
   "id": "09a",
   "why": "step 4 reads the capture post-input.pfm with read_pfm of tools/f17_check.py to record the background value"
  },
  {
   "id": "09c",
   "why": "step 3 checks the argv of the gate with the launch-argument checker {ARGS}"
  },
  {
   "id": "02",
   "why": "tests/f17/47.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_47_doctest"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D18",
  "D20"
 ],
 "lane": "grading",
 "owns": [
  "src/testbench/post_grade_rig.h",
  "src/testbench/post_scenes/grade-rig.h",
  "tests/f17/test_post_grade_rig.cpp",
  "tests/f17/47.cmake"
 ],
 "shares": [
  "src/testbench/post_scenes/grade-rig.h"
 ],
 "anchors": [
  {
   "file": "src/testbench/testbench.h",
   "find": "virtual void setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) = 0;",
   "why": "the hook in which a bench creates its entities: the rig bench implements it"
  },
  {
   "file": "src/testbench/testbench.h",
   "find": "[[nodiscard]] virtual CameraSetup getDefaultCamera() const = 0;",
   "why": "how a bench fixes its camera"
  },
  {
   "file": "src/testbench/transparency_validation.cpp",
   "find": "auto instance = [&](glm::vec3 position, glm::quat rotation, glm::vec3 scale, u32 material) {",
   "why": "the existing way a validation bench creates one static quad entity (transform and mesh instance components)"
  },
  {
   "file": "src/testbench/transparency_validation.cpp",
   "find": "u32 addRasterChecker(GpuScene& scene, const std::string& name, float radiance) {",
   "why": "the existing emissive material of a rig cell (base colour black, emissive = radiance, opaque): the model of the rig material"
  },
  {
   "file": "src/testbench/transparency_validation.cpp",
   "find": "void TransparencyValidation::teardown(ECS& ecs, GpuScene&) {",
   "why": "the existing teardown of a rig: every created entity is destroyed"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + \"/\" + relative);",
   "why": "the existing way a doctest reads a source file to check call sites"
  }
 ],
 "tests": [
  {
   "id": "F17 47: the wall is 8 by 4 cells whose radiance doubles per column",
   "level": "L1",
   "mutant": "use the exponent column - 3 in gradeRigRadiance: the radiance of column 0 is 0.0225 instead of 0.045"
  },
  {
   "id": "F17 47: three columns are above reference white",
   "level": "L1",
   "mutant": "use GradeRigColumns - 1 doublings from 0.0225: 8 cells have an emissive component above 1 instead of 12"
  },
  {
   "id": "F17 47: the rows are the white, red, green and blue directions",
   "level": "L1",
   "mutant": "return the green direction for row 1: the emissive of cell (2, 1) is (0, 0.18, 0) instead of (0.18, 0, 0)"
  },
  {
   "id": "F17 47: every cell lies inside the view of the fixed camera",
   "level": "L1",
   "mutant": "use a cell pitch of 1.5 m: the right edge of column 7 is at x = 6, outside the half-width 5.132 of the view"
  },
  {
   "id": "F17 47: the scene header builds the rig bench",
   "level": "L1",
   "mutant": "leave the stub body in src/testbench/post_scenes/grade-rig.h: PostGradeRigBench occurs 0 times in that file instead of once"
  }
 ],
 "gates": [
  {
   "id": "GRD-S3",
   "level": "L2",
   "metric": "smoke run of the scene grade-rig with a linear capture of signal post-input at the last frame, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --post-scene grade-rigs, a name outside the closed list of ticket 03a: the parser refuses it with --post-scene: unknown scene 'grade-rigs' and the process exits 1",
   "argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "native",
    "--resolution",
    "1280x720",
    "--frames",
    "4",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--post-scene",
    "grade-rig",
    "--fov-y",
    "60",
    "--vignette",
    "0.5",
    "--capture-linear",
    "{OUT}/post-input.pfm",
    "--capture-linear-signal",
    "post-input",
    "--capture-linear-frame",
    "3"
   ],
   "expect_exit": 0,
   "control_argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "native",
    "--resolution",
    "1280x720",
    "--frames",
    "4",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--post-scene",
    "grade-rigs",
    "--fov-y",
    "60",
    "--vignette",
    "0.5",
    "--capture-linear",
    "{OUT}/post-input.pfm",
    "--capture-linear-signal",
    "post-input",
    "--capture-linear-frame",
    "3"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-scene: unknown scene 'grade-rigs'",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
`--post-scene grade-rig` renders a fixed, static wall of emissive cells: four colour directions by eight radiance levels, five
of them below and three above reference white. It is the rendered scene on which the grading and lens gates check what the
synthetic fixtures cannot: the display operators after a real reconstruction, the grain on a real frame, the SDR/EDR
coherence on rendered highlights and the cost of the operators.

## Contracts
Conventions rule R5 and decision D20: a named scene belongs to the one validation bench of ticket 08c, selected with
`--bench 2 --post-scene <name>` (ticket 03a refuses the option without `--bench 2` and with `--post-fixture`). Ticket 08c
owns the bench, the option wiring and one stub header per scene; this ticket replaces the stub
`src/testbench/post_scenes/grade-rig.h` (hence `owns` and `shares`) and touches no other bench file. Rule R8: a scene
fixes its geometry, materials, lights, camera pose, motion script and seed; the resolution, the field of view and the
lens are those of the run's options, which every runner key states explicitly. This scene has no light, no motion and no
random number; its layout is computed for a vertical field of view of 60° and for 16:9, so the smoke of this ticket and
every key of ticket 48 that runs it state `--fov-y 60` and their `--resolution`.

**`src/testbench/post_grade_rig.h`** (new; header-only, portable, no Metal header; `namespace phosphor::post_grade_rig`;
includes `testbench/testbench.h`, the scene and material headers the first three anchors' file includes for the same calls,
`<array>`, `<vector>`). Lengths are metres, radiance is scene-referred with no unit (0.18 = middle grey).

```
inline constexpr u32   GradeRigColumns = 8, GradeRigRows = 4;
inline constexpr float GradeRigPitch = 1.0f;                      // cell width and height, metres; the cells touch
inline constexpr float GradeRigCameraY = 1.0f, GradeRigCameraZ = 5.0f;
inline constexpr float GradeRigFovYDegrees = 60.0f;               // the field of view the layout assumes; the keys of ticket 48 must run with it (--fov-y 60)

struct GradeRigCell { glm::vec3 centre; glm::vec3 emissive; };

inline float gradeRigRadiance(u32 column);       // 0.18f * 2^(int(column) - 2), computed with std::ldexp(0.18f, int(column) - 2)
inline glm::vec3 gradeRigDirection(u32 row);     // row 0 (1, 1, 1), 1 (1, 0, 0), 2 (0, 1, 0), 3 (0, 0, 1); row 0 is the top row
inline GradeRigCell gradeRigCell(u32 column, u32 row);
inline CameraSetup gradeRigCamera();             // {{0, 1, 5}, {0, 1, 0}, 5, false}
class PostGradeRigBench final : public TestBench { ... };
```

- `gradeRigCell(c, r)`: `centre = ((c − 3.5) · GradeRigPitch, GradeRigCameraY + (1.5 − r) · GradeRigPitch, 0)`, that is
  `(−3.5 + c, 2.5 − r, 0)` at the pitch of 1 m; `emissive = gradeRigRadiance(c) · gradeRigDirection(r)`. The wall
  spans x from −4 to 4 and y from −1 to 3 at z = 0 and faces +Z, towards the camera.
- Radiances of the eight columns: `python3 -c "print([0.18*2**(c-2) for c in range(8)])"` →
  `[0.045, 0.09, 0.18, 0.36, 0.72, 1.44, 2.88, 5.76]`: columns 5, 6 and 7 are above 1, so 3 × 4 = 12 cells have an emissive
  component above 1 and 20 have none.
- View of the camera at the wall (distance 5 m, vertical field of view 60°, 1280 × 720):
  `python3 -c "import math; h=5*math.tan(math.radians(30)); print(h, h*1280/720, 720/(2*h))"` →
  `2.886751345948128 5.1320023927966725 124.7076581449592`: half-height 2.887 m, half-width 5.132 m, 124.7 pixels per
  metre. The wall (half-height 2 about y = 1, half-width 4) is inside the view and a cell covers more than 124 × 124
  pixels, so each cell holds a block of at least 64 pixels away from its edges.
- `PostGradeRigBench`: `setup(ecs, scene, textures)` calls `textures.createDefaultTextures()`, uploads one unit quad
  (positions (±0.5, ±0.5, 0), normal +Z, counter-clockwise indices `{0, 1, 2, 0, 2, 3}`, the `unitQuad` of the third
  anchor's file, typed again here because that function is not exported) with `scene.uploadMesh`, creates for each of the
  32 cells one material like the fourth anchor (`MaterialDescription`: `base.baseColor = {0, 0, 0, 1}`,
  `base.metallic = 0`, `base.roughness = 1`, `base.emissive = {emissive.x, emissive.y, emissive.z}`,
  `base.doubleSided = false`, `base.unlit = false`, `base.alphaMode = MaterialAlphaMode::Opaque`; a placeholder
  `GPUMaterial` with `extensionIndex = MATERIAL_EXTENSION_INVALID`, `scene.addMaterial(...)` then
  `scene.setMaterialDescription(index, d)`), named `grade-rig-<column>-<row>`, and one entity like the third anchor
  (transform position = `centre`, identity rotation, scale `(GradeRigPitch, GradeRigPitch, 1)`; mesh instance visible,
  casting shadows, static). It stores the 32 entity ids. `update(dt, ecs)` does nothing. `teardown(ecs, scene)` destroys
  the 32 entities (fifth anchor). `getName()` returns `"F17 grade rig"`. `getDefaultCamera()` returns `gradeRigCamera()`.
  No light entity is created: with `--lighting legacy --rt off --gi off` a black base colour reflects nothing and the
  cell shows its emission.

**What is not verified** (the ticket states it instead of assuming it). That the value of a cell at capture signal
`post-input` equals `emissive × exposure` exactly: it depends on the emission path, the reconstruction and the exposure of
the run. No gate relies on it: the evaluators of ticket 48 derive every mask from the captured image (components at most 1
and above 1 in the capture `post-display`) and require at least 64 components on each side, so a scene whose highlights
do not reach 1 makes the key invalid, not green. What is behind the wall: ticket 08c read in source that the environment radiance of such a run is 0 (`declaredEnvironment`
of `src/app/engine.cpp` gives a value other than 0 only to the atmosphere, the `specular-environment` fixture, a
material scene and the corpus rig); that the chain input is then exactly 0 outside the wall is not proved there. No gate
of this lane needs it (the gates compare whole images of two runs of the same scene, so the background cancels); step 4
records the value of the top-left pixel of `post-input.pfm`, which lies outside the wall, so that the fact is known.

**`src/testbench/post_scenes/grade-rig.h`**: the stub of ticket 08c, whose form is fixed by rule R8 and by ticket 08c
section B. The file keeps, unchanged: `#pragma once`, `#include "testbench/post_scene.h"`, the line
`namespace phosphor::post_scenes {` and the declaration
`inline std::unique_ptr<TestBench> makeGradeRig(const PostSceneParams &params) {` (ticket 08c's sites test counts both
texts once, in the stub and in the replaced file). This ticket adds one line `#include "testbench/post_grade_rig.h"`
after the existing include, replaces the two comment lines at the top (`// F17 ticket 08c: scene stub. …` and
`// headers it needs; the declaration stays as it is.`) by the one line
`// F17 ticket 47: scene grade-rig (the body replaces the stub of ticket 08c; the declaration is ticket 08c's).` and
replaces the stub body (`(void)params; return nullptr; // not implemented`) by exactly

```
    (void)params;   // the rig has no motion: it does not read runUpdates
    return std::make_unique<post_grade_rig::PostGradeRigBench>();
```

so that the text `not implemented` occurs nowhere in the file. The host returns the object to the engine unchanged
(ticket 08c, "The contract of a scene"): it adds no entity and no light, sets no environment, and leaves the size, the
field of view and the lens to the run. The test of ticket 08c is written for both states of a header and is not edited
here.

**Tests** (`tests/f17/test_post_grade_rig.cpp`; cases 1–4 include `testbench/post_grade_rig.h` and construct no bench; case
5 reads a file as at the last anchor, through a helper that returns an empty string and fails one `CHECK` when the file
cannot be opened):
1. `GradeRigColumns == 8`, `GradeRigRows == 4`; `gradeRigRadiance(c)` for c = 0 … 7 equals `0.045f, 0.09f, 0.18f, 0.36f,
   0.72f, 1.44f, 2.88f, 5.76f` (each `doctest::Approx` with epsilon 1e-6); `gradeRigRadiance(c + 1) == 2 *
   gradeRigRadiance(c)` exactly for c = 0 … 6.
2. over the 32 cells, the number whose largest emissive component is above 1 is 12 and the number with none above 1 is 20.
3. `gradeRigCell(2, 0).emissive` is (0.18, 0.18, 0.18), `gradeRigCell(2, 1).emissive` (0.18, 0, 0), `gradeRigCell(2,
   2).emissive` (0, 0.18, 0), `gradeRigCell(2, 3).emissive` (0, 0, 0.18) (Approx).
4. with `h = GradeRigCameraZ · tan(30°)` and `w = h · 1280 / 720`: for every cell, `|centre.x| + 0.5 · GradeRigPitch ≤ 4`,
   `|centre.y − GradeRigCameraY| + 0.5 · GradeRigPitch ≤ 2`, `4 < w` and `2 < h`; `gradeRigCell(0, 0).centre` is
   (−3.5, 2.5, 0) and `gradeRigCell(7, 3).centre` is (3.5, −0.5, 0); `gradeRigCamera().position` is (0, 1, 5) and `.target`
   (0, 1, 0).
5. `src/testbench/post_scenes/grade-rig.h` holds `PostGradeRigBench` exactly once, `post_grade_rig.h` exactly once,
   `inline std::unique_ptr<TestBench> makeGradeRig(const PostSceneParams &params)` exactly once,
   `namespace phosphor::post_scenes {` exactly once, `std::make_unique<post_grade_rig::PostGradeRigBench>()` exactly
   once, and `not implemented` and `return nullptr` never.

## Steps
### Step 1 — Stub header of the rig and the five tests
- **Do:** Read `src/testbench/post_scenes/grade-rig.h` and the host header it includes
  (`src/testbench/post_scene.h`: `PostSceneParams`). Write
  `src/testbench/post_grade_rig.h` with the constants and the declarations of Contracts as stubs: `gradeRigRadiance`
  returns `0.0f`, `gradeRigDirection` returns `glm::vec3(0.0f)`, `gradeRigCell` returns `GradeRigCell{}`,
  `gradeRigCamera` returns `CameraSetup{}`, and `PostGradeRigBench` with empty `setup`, `update` and `teardown`, `getName`
  returning `"F17 grade rig"` and `getDefaultCamera` returning `gradeRigCamera()`. Write `tests/f17/47.cmake` (one line:
  `f17_add_doctest(47 test_post_grade_rig.cpp)`) and `tests/f17/test_post_grade_rig.cpp` with the five cases.
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 47:*"` reports `test cases: 5 | 0 passed | 5 failed` (case 1:
  radiance 0 where 0.045 is expected; case 2: 0 cells above 1 where 12 are expected; case 3: emissive 0; case 4: centre
  (0, 0, 0) where (−3.5, 2.5, 0) is expected; case 5: `PostGradeRigBench` found 0 times in the stub of ticket 08c).
- **Green:** after step 2.
- **Stop if:** `src/testbench/post_scenes/grade-rig.h` does not exist (ticket 08c is not in the base); or the stub does
  not hold the declaration `inline std::unique_ptr<TestBench> makeGradeRig(const PostSceneParams &params)` in
  `namespace phosphor::post_scenes` (ticket 08c differs from rule R8: report the declaration found; do not edit the host
  and do not change the declaration).

### Step 2 — The rig and the scene header
- **Do:** Replace the stubs of `post_grade_rig.h` with the functions and the bench of Contracts; replace the body of
  `src/testbench/post_scenes/grade-rig.h` and add its include, keeping its declaration, as in Contracts.
- **Green:** `{TESTS} -tc="F17 47:*"` → `test cases: 5 | 5 passed | 0 failed`; ctest `f17_47_doctest` passes; `{SYNTAX}`
  passes; and `{TESTS} -tc="F17 08c:*"` still passes with every case green (ctest `f17_08c_doctest`: its sites case
  finds the declaration and the namespace line once in the replaced header; its refusal case, which calls
  `createPostScene(name, {})` for each of the ten names, now gets a non-null bench for `grade-rig` instead of the refusal;
  its factory case uses only `dof-pane` and is unchanged).
- **Stop if:** `MaterialDescription` has no `base.emissive` or `GpuScene` no `uploadMesh`, `addMaterial` or
  `setMaterialDescription` with the argument lists of the anchors' file (the F16 closure changed them: report the
  declarations found); or the host adds a light or an entity to every scene (the rig is then not what Contracts
  describes: report, do not edit the host); or a case of `F17 08c:*` turns red on the replaced header (quote the failing
  check: the test of ticket 08c is not edited here).

### Step 3 — Argument check
- **Do:** `{PY} tools/f17_smoke.py plan --ticket 47 --argv-json {OUT}/47.json`, then `{ARGS} {OUT}/47.json`.
- **Green:** the checker prints `ACCEPT GRD-S3` and exits 0.
- **Stop if:** the entry is `REFUSED` (quote the message; `--post-scene` with `--bench 2` and without `--post-fixture` is
  what ticket 03a accepts).

### Step 4 — Smoke on the device (orchestrator, L2)
- **Do:** At merge: `{PY} tools/f17_smoke.py run --ticket 47 --wait-lock`.
- **Green:** `pass GRD-S3`, `SMOKE PASS`; the file `post-input.pfm` of the run exists. Record (not judged) the three
  floats of its top-left pixel, a pixel outside the wall, printed by
  `{PY} -c "import sys; sys.path.insert(0, 'tools'); import f17_check; w, h, a = f17_check.read_pfm(sys.argv[1]); print(w, h, a[0], a[1], a[2])" {OUT}/post-input.pfm`
  (`read_pfm` of ticket 09a returns the top row first): `0.0 0.0 0.0` means the background of a scene run is exactly
  black in the chain input.
- **Stop if:** the log holds `scene not implemented` (the host still sees the stub); or the validation layer reports a
  message that names a material or a mesh of the rig (quote it in full).

## Done when
1. `{TESTS} -tc="F17 47:*"` → `test cases: 5 | 5 passed | 0 failed`; ctest `f17_47_doctest` passes, and ctest
   `f17_08c_doctest` still passes on the replaced scene header (writer, L1).
2. `{SYNTAX}` → exit 0, and `{ARGS}` accepts `GRD-S3` (writer, L0).
3. Orchestrator, L2: `SMOKE PASS` for ticket 47 (gate `GRD-S3`).

## Out of scope
The scene host, the option `--post-scene` and its refusals (tickets 08c, 03a). The Python rig formulas and the committed
tables (ticket 47b). The keys that run this scene and their evaluators (ticket 48). The gates (tickets 49, 49b). Lights,
motion, transparent surfaces, textures: the rig has none.

## Cold-read answer key
- Files touched: the four files of `owns`; the scene header is the stub of ticket 08c (also in `shares`).
- First red test: `F17 47: the wall is 8 by 4 cells whose radiance doubles per column`; it builds and fails by value because
  the stub of `gradeRigRadiance` returns 0 (the red run reports 5 failed cases of 5).
- Command that proves the ticket is written: `{TESTS} -tc="F17 47:*"` reporting 5 passed, then `{SYNTAX}` and `{ARGS}`; the
  ctest is `f17_47_doctest`.
- Why the cells are emissive and not lit: the scene has no light, so the image does not depend on the lighting path.
- Which gates use the scene: the keys of ticket 48 for GRD-5, GRD-6, LNS-3 and LNS-4 (the eight keys whose arguments
  hold `RIG`).
- What the scene header keeps of the stub: the include of `testbench/post_scene.h`, the namespace line and the
  declaration `makeGradeRig(const PostSceneParams &params)`; only the body changes (it returns
  `std::make_unique<post_grade_rig::PostGradeRigBench>()`).
- Who states the field of view: the run (`--fov-y 60` in the smoke and in every `RIG` key), not the scene.
- Stops: the stub missing or without the declaration of rule R8; a case of ticket 08c red on the replaced header; the material or mesh calls changed; the host adds
  content; the argv refused; `scene not implemented` in the smoke log.
