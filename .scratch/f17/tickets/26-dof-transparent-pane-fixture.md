```json plan-ticket
{
 "id": "26",
 "title": "Scene fixture dof-pane: a blended in-focus pane over a defocused wall, which measures the declared approximation of decision D08",
 "epic": "F17.2",
 "kind": "fixture",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/26.cmake calls the helper f17_add_doctest of ticket 02 (ctest f17_26_doctest)"
  },
  {
   "id": "08c",
   "why": "it owns the host of --post-scene, PostSceneParams and the stub header src/testbench/post_scenes/dof-pane.h, whose function makeDofPane this ticket fills in (rule R5)"
  },
  {
   "id": "28",
   "why": "src/testbench/post_dof_scenes.h supplies DofSceneQuad, dofQuadCorners, dofAppendChecker and the wall constants of DofOccludersScene that this scene reuses, and src/testbench/post_dof_bench.h the bench DofQuadBench that turns a quad list (opaque and blended) into entities"
  },
  {
   "id": "03a",
   "why": "--post-scene and its closed list, --fov-y, the lens options and the refusal rows the smoke controls rely on (row 20 and the unknown-scene message) are frozen there"
  },
  {
   "id": "07b",
   "why": "it applies --fov-y to the engine camera; the scene is authored for that camera"
  },
  {
   "id": "09e",
   "why": "it wires --post-reference lens:<n>: the accumulated capture that renders the pane with its own defocus (gate DOF-S8, and the reference of gate DOF-6)"
  },
  {
   "id": "24",
   "why": "gate DOF-S7 runs the scene with --dof on, which needs the stage"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs and judges the two L2 smoke gates"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} with which the writer parses every argv and control_argv of this ticket before the merge"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D08",
  "D15",
  "D20"
 ],
 "lane": "dof",
 "owns": [
  "src/testbench/post_dof_pane_scene.h",
  "src/testbench/post_scenes/dof-pane.h",
  "tests/f17/test_dof_pane_scene.cpp",
  "tests/f17/26.cmake"
 ],
 "shares": [
  "src/testbench/post_scenes/dof-pane.h"
 ],
 "anchors": [
  {
   "file": "src/testbench/transparency_validation.cpp",
   "find": "u32 addPaneMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool doubleSided) {",
   "why": "the existing unlit blended pane material of F16 (pane-room): base colour with its alpha, unlit true, alpha mode Blend; the two pane materials of this scene are built the same way"
  },
  {
   "file": "src/renderer/f16_names.h",
   "find": "inline constexpr std::string_view kTransparency = \"Transparency\";",
   "why": "the F16 pass that draws blended surfaces after the opaque depth is final: the reason their depth is not in the depth the stage reads"
  },
  {
   "file": "src/renderer/oit_composite_math.h",
   "find": "PHOSPHOR_OIT_FN float oitCompositeChannel(float in, float t, float c) {",
   "why": "the F16 composite of one blended layer, in * t + c with t = 1 - alpha and c = alpha * colour: the radiance this ticket states for the pane interior (open item F10)"
  },
  {
   "file": "tests/test_cull_classes.cpp",
   "find": "std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }",
   "why": "how a doctest reads a source file of the repository: the source-sites case reads the scene header the same way"
  }
 ],
 "tests": [
  {
   "id": "F17 26: the pane has 64 blended quads over the 2400 of the wall",
   "level": "L1",
   "mutant": "drop the clipped border cells of the pane checker: the pane has 36 quads instead of 64"
  },
  {
   "id": "F17 26: the pane projects to columns 640-1280 and rows 270-810",
   "level": "L1",
   "mutant": "put the pane on the 2 m plane with the same extent: it projects to columns 480-1440 instead of 640-1280"
  },
  {
   "id": "F17 26: the pane is blended with alpha one half and the wall is opaque",
   "level": "L1",
   "mutant": "author the pane as opaque: its quads report blended false and alpha 1"
  },
  {
   "id": "F17 26: own radius of the pane and radius of the depth behind it",
   "level": "L1",
   "mutant": "put the pane on the 2 m plane: its own radius is -12.693859 instead of 0"
  },
  {
   "id": "F17 26: the scene header builds the scene from the description",
   "level": "L1",
   "mutant": "leave the stub body of ticket 08c in place: the header still holds the text not implemented and never calls dofPaneQuads"
  }
 ],
 "gates": [
  {
   "id": "DOF-S7",
   "level": "L2",
   "metric": "smoke run of the scene dof-pane (64 blended quads over the wall) with --dof on at 1920x1080 and a linear capture of post-dof, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with the misspelt scene name dof-pain, which is not in the closed list of ticket 03a: the log names --post-scene and the run ends with EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "2", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-pane", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--dof", "on", "--capture-linear", "{OUT}/pane.pfm", "--capture-linear-frame", "1", "--capture-linear-signal", "post-dof"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "2", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-pain", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--dof", "on"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-scene",
   "timeout": 600
  },
  {
   "id": "DOF-S8",
   "level": "L2",
   "metric": "smoke run of the accumulation reference of the scene: --post-reference lens:8, 16 frames, one linear capture of post-input accumulated over the 8 sub-frames that end at frame 15, the F16 transparency passes running under the lens camera, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --dof on: ticket 03a refuses the effect under test in its own reference (row 20); the log names --post-reference and the run ends with EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-pane", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--post-reference", "lens:8", "--capture-linear", "{OUT}/reference.pfm", "--capture-linear-frame", "15", "--capture-linear-accumulate", "8", "--capture-linear-signal", "post-input"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-pane", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--dof", "on", "--post-reference", "lens:8", "--capture-linear", "{OUT}/reference.pfm", "--capture-linear-frame", "15", "--capture-linear-accumulate", "8", "--capture-linear-signal", "post-input"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-reference",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
The scene `dof-pane` of `--post-scene` exists: a blended surface on the focus plane in front of a defocused opaque wall,
so that the error of blurring transparent surfaces with the opaque depth behind them (decision D08) is a number measured
against an accumulation reference.

## Contracts
- Decision D08 (status `owner`; default implemented): transparent surfaces and particles are composited before the post
  chain and have no depth of their own in the depth the stage reads (second anchor: they are drawn by the `Transparency`
  pass after the opaque depth is final). Depth of field therefore blurs them with the radius of the opaque surface behind
  them. This is a **declared approximation**, recorded with its measured error in the support table of the specification
  (ticket P06) and approved by the owner (ticket P08); this ticket supplies the scene, gate DOF-6 of ticket 29 the number.
- Why this geometry: the pane is exactly in focus (its correct image is sharp) and the wall behind it has a radius of
  12.69 px, so the engine blurs the pane's edges and its checker by 12.69 px where the reference keeps them sharp. A pane
  with the same |radius| as the wall would hide most of the error.
- Conventions rule R5 (open item F2): the scene is the stub `src/testbench/post_scenes/dof-pane.h` of ticket 08c,
  replaced here; no other bench file is touched. Camera and lens are those of the run, as in ticket 28: origin, looking
  along −z, `--resolution 1920x1080 --fov-y 20 --lens-sensor-height 24 --lens-f-number 1.4 --lens-focus-distance 3`;
  `p = 1080 / (2 tan 10°)`, column `960 + x / z · p`, row `540 − y / z · p`.
- The radiance of the pane interior (open item F10, closed by reading the source on 2026-12-13): the transparent fragment
  shader stores `premul = a * colour` and the transmittance `1 − a` (`shaders/transparency_draw.metal`), and the resolve
  composites `in * t + c` (third anchor). One layer of alpha 0.5 over the wall is therefore
  `0.5 · colour + 0.5 · wall`. Key `dof-pane-ref` of ticket 27 confirms it on the device.

### A. `src/testbench/post_dof_pane_scene.h` (portable, header-only, `namespace phosphor`; includes `testbench/post_dof_scenes.h`)
`struct DofPaneScene` with the `static constexpr` constants below and
`inline std::vector<DofSceneQuad> dofPaneQuads()`: the wall checker of ticket 28 (the constants of `DofOccludersScene`,
opaque), then the pane checker appended with `dofAppendChecker(out, DofSurface::Pane, −PaneHalfWidth, PaneHalfWidth,
−PaneHalfHeight, PaneHalfHeight, PaneZ, PaneCell, PaneBlue, PaneWhite, PaneAlpha, true)`.

| Surface | Constants | Material | On screen |
|---|---|---|---|
| Wall | those of `DofOccludersScene` (z = −6, cells of 0.1 m, 0.05 and 0.5) | unlit, opaque | whole image |
| Pane | `PaneZ = -3`, `PaneHalfWidth = 0.313470`, `PaneHalfHeight = 0.264490`, `PaneCell = 0.08`, `PaneBlue[3] = {0.2, 0.5, 0.9}` (even cells), `PaneWhite[3] = {0.9, 0.9, 0.9}`, `PaneAlpha = 0.5` | unlit, **blended**, double-sided | columns 640 … 1280, rows 270 … 810, cells of 81.67 px |

Computed by
`python3 -I -c "import math; p=1080/(2*math.tan(math.radians(10))); hw=320/p*3; hh=270/p*3; c=math.ceil(hw/0.08-1e-4)-math.floor(-hw/0.08+1e-4); r=math.ceil(hh/0.08-1e-4)-math.floor(-hh/0.08+1e-4); print(hw, hh, c, r, c*r, (c-2)*(r-2), 2400+c*r, 960-0.313470/3*p, 960+0.313470/3*p, 540-0.264490/3*p, 540+0.264490/3*p, 960-0.313470/2*p, 960+0.313470/2*p, 0.08/3*p)"`
→ `0.31347018792616 0.26449047106269746 8 8 64 36 2464 640.0001918407986 1279.9998081592014 270.0004808752762
809.9995191247237 480.00028776119785 1439.9997122388022 81.66645820249502`: the half extents; 8 × 8 = 64 pane quads (the
border cells are clipped; 36 is the mutant's count); 2464 quads in all; the projected edges of the pane; the columns of
the mutant on the 2 m plane; the cell size on screen. The blue channel of both pane colours is 0.9 on purpose: the mean
blue of the pane interior does not depend on the checker phase.

Radii (scale 50.77543649044635, command in ticket 20): the pane's own radius 0; the wall's 12.693859, which is the radius
the engine uses at every pane pixel. Mean radiance of the pane interior in a correct image, by
`python3 -c "w=(0.05+0.5)/2; print(w, 0.5*(0.2+0.9)/2+0.5*w, 0.5*(0.5+0.9)/2+0.5*w, 0.5*(0.9+0.9)/2+0.5*w)"`
→ wall alone 0.275 per channel; through the pane (0.4125, 0.4875, 0.5875).

Region of gate DOF-6: `pane` = (600, 230, 1320, 850) (the pane and 40 px around it; `(x0, y0, x1, y1)`, the last column
and row excluded). Ticket 27 repeats the pane constants in its Python mirror; `tools/f17_dof_check.py mirror` compares
them (run by ticket 29).

### B. `src/testbench/post_scenes/dof-pane.h` (the stub of ticket 08c, body replaced)
Ticket 08c fixes the form: the stub declares, in `namespace phosphor::post_scenes`,
`inline std::unique_ptr<TestBench> makeDofPane(const PostSceneParams &params)`; this ticket keeps the declaration,
replaces the body and adds two includes. The bench is `DofQuadBench` of ticket 28 (`src/testbench/post_dof_bench.h`),
which creates one unit-quad instance per quad of a list and one unlit material per distinct
`(r, g, b, alpha, blended)`: alpha mode `Opaque` and single-sided for an opaque quad; for a blended quad the material
the first anchor builds — base colour `(r, g, b, alpha)`, metallic 0, roughness 1, `unlit = true`,
`alphaMode = MaterialAlphaMode::Blend`, double-sided. This scene has four materials (two wall colours, two pane
colours). The changed lines: `#include "testbench/post_dof_bench.h"` and `#include "testbench/post_dof_pane_scene.h"`
after the stub's own include; the body
`(void)params; return std::make_unique<DofQuadBench>("F17 dof-pane", dofPaneQuads());`; the stub's comment replaced by
one line naming this ticket. Camera, lens and size are those of the run, as in ticket 28 (the bench places the camera at
the origin looking along −z); the wall covers every pixel and every quad is unlit, so neither the background nor a light
of the run reaches the picture (ticket 28, section B1).

**Source-sites case** (reads the files as the fourth anchor does; a file that cannot be opened counts as empty text). In
the scene header: `#include "testbench/post_dof_pane_scene.h"` once, `dofPaneQuads(` once,
`std::make_unique<DofQuadBench>(` once,
`inline std::unique_ptr<TestBench> makeDofPane(const PostSceneParams &params)` once, and no `not implemented`. In
`src/testbench/post_dof_bench.h` (ticket 28): `MaterialAlphaMode::Blend` once and `d.base.doubleSided = blended;` once.
And, without a file: `DofQuadBench("x", dofPaneQuads()).quadCount() == 2464`.

### C. Smoke gates (L2, orchestrator, `tools/f17_smoke.py` of ticket 09b; argv in the JSON block)
- DOF-S7: the scene renders with `--dof on` (the stage reads the colour after the F16 transparency resolve) and signal
  `post-dof` is captured. Control: the misspelt scene name `dof-pain` is refused by the closed list of ticket 03a.
- DOF-S8: the reference route with a blended surface: `--post-reference lens:8`, 16 frames, one capture accumulated over
  the last 8 sub-frames; the F16 transparency passes run under the sheared camera of every sub-frame. The log holds
  `Linear HDR capture accumulated 8 frames ending at frame 15`. Control: the same with `--dof on`, refused by row 20 of
  ticket 03a.
The image check of the reference (the blue ratio of the pane interior) is the evaluator of key `dof-pane-ref` of ticket
27, not a smoke: a smoke judges only the exit marker and the log.

**What a correct treatment would need (out of scope, stated for the owner).** A "front depth" written by the F16
transparency resolve: for each render pixel the depth of the nearest blended or particle fragment whose coverage exceeds a
threshold, in a render-resolution single-channel target cleared to "none". It needs (1) a new output of the F16
`Transparency` pass and of the particle passes, in shaders and rules owned by F16 files; (2) a rule for several layers with
different depths in one pixel (a pixel has one radius); (3) a rule for the opaque background seen through the surface, which
has another radius than the surface (one colour buffer cannot hold both: the pane and the wall would need separate layers
through the whole stage); (4) the same data under the temporal scaler. None of this is decided; D08 keeps the approximation.

## Steps
### Step 1 — Tests and stubs (red)
- **Do:** Read `src/testbench/post_scenes/dof-pane.h` (the stub). Write `src/testbench/post_dof_pane_scene.h` with the
  constants and `dofPaneQuads` as a stub that returns an empty vector. Write `tests/f17/26.cmake` with the one line
  `f17_add_doctest(26 test_dof_pane_scene.cpp)` and `tests/f17/test_dof_pane_scene.cpp` with the five cases:
  1. 2464 quads: 2400 of surface `Wall`, 64 of surface `Pane`;
  2. over the pane quads (corners through `dofQuadCorners`, projection of Contracts, tolerance 0.02 px): the smallest and
     largest column are 640 and 1280, the smallest and largest row 270 and 810;
  3. every pane quad has `blended == true`, `alpha == 0.5` and `b == 0.9`; every wall quad has `blended == false` and
     `alpha == 1`; the pane quad that contains the world point (0.01, 0.01) is `PaneBlue` and the one that contains
     (0.09, 0.01) is `PaneWhite`;
  4. radii `0.5 · 50.77543649044635 · (1 − 3 / (−z))`: 0 for a pane quad, 12.693859 for a wall quad (tolerance 2e-5);
  5. the source-sites case of section B.
  Each case asserts the size of the list first.
- **Red:** `{TESTS} -tc="F17 26:*"` builds and reports `test cases: 5 | 0 passed | 5 failed`.
- **Green:** after step 2, `test cases: 5 | 5 passed`.
- **Stop if:** the stub header does not exist (ticket 08c is not in the base), or its declaration is not
  `inline std::unique_ptr<TestBench> makeDofPane(const PostSceneParams &params)` (report the declaration; do not edit
  the host); or `src/testbench/post_dof_bench.h` of ticket 28 is not in the base.

### Step 2 — The description and the scene header
- **Do:** Write `dofPaneQuads`; replace the body of the stub as section B says.
- **Green:** `{TESTS} -tc="F17 26:*"` → `test cases: 5 | 5 passed`; ctest `f17_26_doctest` passes; `{SYNTAX}` passes.
- **Stop if:** `DofQuadBench` of ticket 28 builds no blended material (the two counts of the source-sites case in
  `post_dof_bench.h` are 0: report it; that file is ticket 28's, do not edit it); or `{TESTS} -tc="F17 08c:*"` no longer
  reports 5 passed.

### Step 3 — Arguments
- **Do:** Run `{ARGS}` on the two `argv` and the two `control_argv` lists of the JSON block (without their first element).
- **Green:** the two `argv` lists are accepted; the two control lists are refused, each with a message that contains its
  `control_expect_regex`.
- **Stop if:** the reference list is refused because of an F16 transparency option (quote the message of the rule).

### Step 4 — Smoke on the device (orchestrator)
- **Do:** After the merge run `{PY} tools/f17_smoke.py run --ticket 26 --wait-lock`: it runs the two gate commands
  DOF-S7 and DOF-S8, one process at a time. The smoke of ticket 09b runs the gate command only: the two `control_argv`
  runs on the device belong to the manifest row of each gate (ticket 00b); step 3 already proved both refusals with
  `{ARGS}`, without a device.
- **Green:** each run ends with `EXIT 0`, no log line outside the allowlist, `PIPELINES … failures 0`; the log of DOF-S8
  holds the accumulation line.
- **Stop if:** a log reports a transparent list overflow or a deferred transparent draw for the 64 pane quads (quote the
  line: the pane then needs fewer cells, a change of this ticket's table to report, not to improvise).

### Step 5 — Hand the approximation to the owner
- **Do:** In the hand-off of this ticket quote decision D08, the two radii of this scene (0 and 12.693859), the `value`
  of record `.scratch/f17/rehearsal/DOF-6.json` (ticket 27: the declared error) and the paragraph "What a correct
  treatment would need".
- **Green:** the hand-off contains the four items; the owner batch (ticket P08) can decide on them without reading code.
- **Stop if:** record DOF-6 does not exist yet (ticket 27 is not merged: say so in the hand-off and leave the value
  `open:record DOF-6`).

## Done when
ctest `f17_26_doctest` passes (`{TESTS} -tc="F17 26:*"` → `test cases: 5 | 5 passed`), `{SYNTAX}` and `{ARGS}` → exit 0
(writer, L0 and L1). Orchestrator: the smoke gates DOF-S7 and DOF-S8 at the merge (L2; their controls are refused by
`{ARGS}` in step 3 and run on the device with the manifest rows of ticket 00b). The hand-off carries the
declared approximation for the owner.

## Out of scope
A front depth from the transparency resolve (see Contracts). Particles (the same approximation; one fixture measures it,
as D08 says). Refractive glass of F16 (a different path: it is opaque in depth). The image check of the reference and
gate DOF-6 (tickets 27, 29).

## Cold-read answer key
- Files touched: the four files of `owns`; `post_scenes/dof-pane.h` exists already as a stub and only its body, its
  includes and its comment change.
- First red: `{TESTS} -tc="F17 26:*"` → `5 | 0 passed | 5 failed`, by value (an empty quad list).
- What is approximate: the pane is blurred with the wall's radius 12.69 px although it is in focus.
- Who accepts it: the owner, through ticket P08, with the number of gate DOF-6.
- Where the quad type and the wall come from: `src/testbench/post_dof_scenes.h` of ticket 28.
- Commands: `{TESTS} -tc="F17 26:*"`, `{SYNTAX}`, `{ARGS}`, then the smoke by the orchestrator.
- Stops: no stub or another declaration in it; no blended material in the bench of ticket 28; a refused reference argv;
  a transparent
  list overflow.
