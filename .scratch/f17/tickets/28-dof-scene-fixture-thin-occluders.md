```json plan-ticket
{
 "id": "28",
 "title": "Scene fixture dof-occluders: thin near and in-focus occluders, an in-focus panel over a defocused wall, a highlight on a uniform backing; the scene of the focus pull",
 "epic": "F17.2",
 "kind": "fixture",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/28.cmake calls the helper f17_add_doctest of ticket 02 (ctest f17_28_doctest)"
  },
  {
   "id": "08c",
   "why": "it owns the host of --post-scene, PostSceneParams and the stub header src/testbench/post_scenes/dof-occluders.h, whose function makeDofOccluders this ticket fills in (rule R5)"
  },
  {
   "id": "03a",
   "why": "--post-scene and its closed list, --fov-y, the lens options, --lens-focus-script and the refusal rows the smoke controls rely on (row 3, row 20, the unknown-scene message) are frozen there"
  },
  {
   "id": "07b",
   "why": "it applies --fov-y to the engine camera and the focus distance of --lens-focus-script to every presented frame; the scene is authored for that camera"
  },
  {
   "id": "09e",
   "why": "it wires --post-reference lens:<n>: the sub-frame schedule whose accumulated capture gate DOF-S5 completes on this scene"
  },
  {
   "id": "24",
   "why": "gates DOF-S4 and DOF-S6 run the scene with --dof on, which needs the stage"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs and judges the three L2 smoke gates"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} with which the writer parses every argv and control_argv of this ticket before the merge"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D06",
  "D15",
  "D20"
 ],
 "lane": "dof",
 "owns": [
  "src/testbench/post_dof_scenes.h",
  "src/testbench/post_dof_bench.h",
  "src/testbench/post_scenes/dof-occluders.h",
  "tests/f17/test_dof_occluders_scene.cpp",
  "tests/f17/28.cmake"
 ],
 "shares": [
  "src/testbench/post_scenes/dof-occluders.h"
 ],
 "anchors": [
  {
   "file": "src/testbench/transparency_validation.cpp",
   "find": "u32 addPaneMaterial(GpuScene& scene, const std::string& name, glm::vec3 colour, float alpha, bool doubleSided) {",
   "why": "the existing form of an unlit material built from a description (base colour, unlit true, alpha mode); the scene header builds its eight materials the same way, with the alpha mode Opaque"
  },
  {
   "file": "src/testbench/transparency_validation.cpp",
   "find": "MeshData unitQuad() {",
   "why": "the unit quad of the F16 bench: 1 m x 1 m in the plane z = 0, centred, facing +z, counter-clockwise; a scene quad is that mesh scaled, rolled and translated"
  },
  {
   "file": "src/renderer/material_description.cpp",
   "find": "void lowerUnlit(MaterialDescription& d) {",
   "why": "an unlit base colour becomes the emission unchanged (no clamp): the radiance of a quad is its colour, 50 included"
  },
  {
   "file": "tests/test_cull_classes.cpp",
   "find": "std::string repoText(const char* relative) { return readFile(std::filesystem::path(PHOSPHOR_SOURCE_DIR) / relative); }",
   "why": "how a doctest reads a source file of the repository: the source-sites case reads the scene header the same way"
  },
  {
   "file": "src/testbench/transparency_validation.cpp",
   "find": "mesh_ = scene.uploadMesh(quad.positions, quad.normals, quad.tangents, quad.uvs, quad.indices);",
   "why": "how the F16 bench uploads its quad and, in the lambda on the next lines, creates one entity per instance (TransformComponent, MeshInstanceComponent with the visible, shadow and static roles); DofQuadBench::setup does the same"
  },
  {
   "file": "src/renderer/material_description.cpp",
   "find": "none.specularFactor = 0.0f;",
   "why": "an unlit material has base colour 0 and specular factor 0 after lowering: no light or environment term of the run reaches a quad of the scene"
  },
  {
   "file": "src/testbench/testbench.h",
   "find": "virtual void setup(ECS& ecs, GpuScene& gpuScene, TextureManager& textures) = 0;",
   "why": "the interface DofQuadBench implements; ticket 08c returns the bench to the engine unchanged"
  }
 ],
 "tests": [
  {
   "id": "F17 28: the quad list has the stated count per surface",
   "level": "L1",
   "mutant": "drop the clipped last column of the panel checker: the panel has 3500 quads instead of 3570"
  },
  {
   "id": "F17 28: every surface projects to its stated columns",
   "level": "L1",
   "mutant": "place strip A at the x computed for 3 m (-0.470205): its centre projects to column 240 instead of 480"
  },
  {
   "id": "F17 28: radii of the surfaces at the fixture lens",
   "level": "L1",
   "mutant": "put strip B on the 3 m plane: its radius is 0 instead of -12.693859"
  },
  {
   "id": "F17 28: thin strips are narrower than their blur",
   "level": "L1",
   "mutant": "make strip A 0.04 m wide: its projected width is 61.25 px, above its blur diameter 25.39 px"
  },
  {
   "id": "F17 28: strip B is slanted by one in sixteen",
   "level": "L1",
   "mutant": "omit the roll of strip B: the slope of its long edge is 0 instead of 0.0625"
  },
  {
   "id": "F17 28: every quad is opaque and the checkers alternate from a dark cell at the origin",
   "level": "L1",
   "mutant": "start the wall checker with the bright colour: the cell that holds the world point (0.05, 0.05) is 0.5 instead of 0.05"
  },
  {
   "id": "F17 28: the scene header builds the scene from the description",
   "level": "L1",
   "mutant": "leave the stub body of ticket 08c in place: the header still holds the text not implemented and never calls dofOccludersQuads"
  }
 ],
 "gates": [
  {
   "id": "DOF-S4",
   "level": "L2",
   "metric": "smoke run of the scene dof-occluders with --dof on at 1920x1080 and a linear capture of post-dof, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with the misspelt scene name dof-ocluders, which is not in the closed list of ticket 03a: the log names --post-scene and the run ends with EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "2", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-occluders", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--dof", "on", "--capture-linear", "{OUT}/occluders.pfm", "--capture-linear-frame", "1", "--capture-linear-signal", "post-dof"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "2", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-ocluders", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--dof", "on"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-scene",
   "timeout": 600
  },
  {
   "id": "DOF-S5",
   "level": "L2",
   "metric": "smoke run of the accumulation reference of the scene: --post-reference lens:8, 16 frames, one linear capture of post-input accumulated over the 8 sub-frames that end at frame 15, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --dof on: ticket 03a refuses the effect under test in its own reference (row 20); the log names --post-reference and the run ends with EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-occluders", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--post-reference", "lens:8", "--capture-linear", "{OUT}/reference.pfm", "--capture-linear-frame", "15", "--capture-linear-accumulate", "8", "--capture-linear-signal", "post-input"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-occluders", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3", "--dof", "on", "--post-reference", "lens:8", "--capture-linear", "{OUT}/reference.pfm", "--capture-linear-frame", "15", "--capture-linear-accumulate", "8", "--capture-linear-signal", "post-input"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-reference",
   "timeout": 600
  },
  {
   "id": "DOF-S6",
   "level": "L2",
   "metric": "smoke run of the scripted focus pull --lens-focus-script 2:4:9 on the scene with --dof on over nine frames, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --lens-focus-distance 3: ticket 03a refuses a script together with a fixed focus distance (row 3); the log names --lens-focus-script and the run ends with EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "9", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-occluders", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-script", "2:4:9", "--dof", "on"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "9", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "dof-occluders", "--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-script", "2:4:9", "--lens-focus-distance", "3", "--dof", "on"],
   "control_expect_exit": 1,
   "control_expect_regex": "--lens-focus-script",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
The scene `dof-occluders` of `--post-scene` exists: static unlit opaque quads whose radiance, distances and projected
positions are known exactly, so that depth of field can be compared with the accumulation reference at thin occluders, at
near/far borders, on a highlight and over a scripted focus pull.

## Contracts
- Conventions rule R5 and decision D20 (open item F2): tier-B scenes belong to one validation bench selected with
  `--post-scene <name>`; ticket 08c owns the bench, the option wiring and one stub header per scene,
  `src/testbench/post_scenes/<name>.h`, refused with "scene not implemented" until its fixture ticket replaces it. This
  ticket replaces the stub `dof-occluders.h` and touches no other bench file.
- Decision D15: tier B = this scene rendered once by the engine with `--dof on` and once as ONE accumulated capture of
  `--post-reference lens:<n>` (ticket 27 holds the two argv lists); decision D06 gives the radii. The scene is static; the
  focus pull is `--lens-focus-script 2:4:9` in one run (rule R5, open item F3).
- **The camera and the lens are those of the run** (the same reading as ticket 35b): the scene is authored for
  `--resolution 1920x1080 --fov-y 20 --lens-sensor-height 24 --lens-f-number 1.4` and a focus distance of 3 m; the host
  overrides none of them. The camera is at (0, 0, 0), looks along −z, up +y. Pixel scale `p = 1080 / (2 tan 10°)`; a
  point (x, y, −z) projects to column `960 + x / z · p` and row `540 − y / z · p`.
- Every quad: unlit, opaque, facing +z; its radiance is its colour (third anchor). The scene has no light and a black
  environment.

### A. `src/testbench/post_dof_scenes.h` (portable, header-only, `namespace phosphor`; includes `core/types.h`, `<cmath>`, `<vector>`)
```
enum class DofSurface : u8 { Wall, Panel, StripA, StripB, StripC, Highlight, Pane, Backing };
struct DofSceneQuad {
    DofSurface surface;
    float x, y, z;        // centre, metres, camera space of the scene (x right, y up, the camera looks along -z)
    float width, height;  // metres, before the roll
    float roll;           // radians about +z, counter-clockwise seen from the camera
    float r, g, b;        // linear radiance
    float alpha;          // 1 for an opaque quad
    bool  blended;        // false for an opaque quad
};
struct DofOccludersScene { /* the static constexpr constants of the table below */ };
inline void dofQuadCorners(const DofSceneQuad& q, float out[4][2]);
inline void dofAppendChecker(std::vector<DofSceneQuad>& out, DofSurface surface, float xMin, float xMax, float yMin,
                             float yMax, float z, float cell, const float even[3], const float odd[3], float alpha, bool blended);
inline std::vector<DofSceneQuad> dofOccludersQuads();
```
- `dofQuadCorners`: corner k of (−w/2, −h/2), (w/2, −h/2), (w/2, h/2), (−w/2, h/2) rotated by the roll,
  `(u, v) → (u cos a − v sin a, u sin a + v cos a)`, plus the centre. With a positive roll the top of a quad moves to −x,
  that is to the left on screen.
- `dofAppendChecker`: cells are anchored at the world origin. `i` runs from `floor(xMin / cell + 1e-4)` to
  `ceil(xMax / cell − 1e-4) − 1`, `j` likewise in y; cell (i, j) covers `[i·cell, (i + 1)·cell] × [j·cell, (j + 1)·cell]`
  clipped to the rectangle; one quad per cell, with the colour `even` when `i + j` is even, else `odd`. The two
  tolerances keep the counts independent of the rounding of the divisions. A checker is one quad per cell so that the
  radiance of a pixel is exact: no texture, no filtering.
- `dofOccludersQuads()`: the wall checker, the panel checker, then one quad each for strip A, strip B (roll
  `atan(StripBRollTan)`), strip C, the backing and the highlight, in this order.

Constants of `DofOccludersScene` (`static constexpr float`, a colour as `static constexpr float Name[3]`; metres; computed
by
`python3 -c "import math; ppt=1080/(2*math.tan(math.radians(10))); x=lambda col,z:(col-960)/ppt*z; print(repr(ppt), x(480,2), x(1200,2), x(1560,3), x(0,3), x(768,3), 0.004/2*ppt, 0.006/3*ppt, 0.1/6*ppt, 0.02/3*ppt)"`
→ `3062.492182593563 -0.31347018792615994 0.15673509396307997 0.5877566023615499 -0.9404105637784799
-0.18808211275569597 6.124984365187126 6.124984365187126 51.041536376559385 20.416614550623756`):

| Surface | Constants | On screen |
|---|---|---|
| Wall | `WallZ = -6`, `WallHalfWidth = 3`, `WallHalfHeight = 2`, `WallCell = 0.1`, `WallDark[3] = {0.05, 0.05, 0.05}` (even cells), `WallBright[3] = {0.5, 0.5, 0.5}` | whole image, cells of 51.04 px |
| Panel (in focus) | `PanelZ = -3`, `PanelXMin = -1.2`, `PanelXMax = -0.188082`, `PanelHalfHeight = 0.7`, `PanelCell = 0.02`, `PanelRed[3] = {0.8, 0.1, 0.1}` (even cells), `PanelDark[3] = {0.1, 0.1, 0.1}` | columns 0 … 768, cells of 20.42 px |
| Strip A (near, over the panel) | `StripZ = -2`, `StripWidth = 0.004`, `StripAX = -0.313470`, `StripAHalfHeight = 0.4`, `StripAColour[3] = {1.0, 0.5, 0.0}` | column 480, 6.125 px wide |
| Strip B (near, over the wall) | `StripBX = 0.156735`, `StripBHalfHeight = 0.5`, `StripBRollTan = 0.0625`, `StripBColour[3] = {0.0, 1.0, 0.5}` (z and width of strip A) | column 1200 at row 540, `column = 1200 + (row − 540) / 16` |
| Strip C (in focus, over the wall) | `StripCZ = -3`, `StripCX = 0.587757`, `StripCWidth = 0.006`, `StripCHalfHeight = 0.6`, `StripCColour[3] = {0.2, 0.4, 1.0}` | column 1560, 6.125 px wide |
| Backing (uniform, behind the highlight) | `BackingZ = -5.995`, `BackingX = 1.526893`, `BackingY = 0.469813`, `BackingSide = 0.2975`, `BackingColour[3] = {0.05, 0.05, 0.05}` (the dark wall colour) | columns 1664.01 … 1815.99, rows 224.01 … 375.99 (a square of half side 75.99 px centred on the highlight) |
| Highlight | `HighlightZ = -5.99`, `HighlightX = 1.525620`, `HighlightY = 0.469422`, `HighlightSide = 0.012`, `HighlightRadiance = 50` (all three channels) | column 1740, row 300, a square of 6.135 px |

Also `FovYDegrees = 20`, `SensorHeightMm = 24`, `FNumber = 1.4`, `FocusDistance = 3`, and `static constexpr u32 Width =
1920, Height = 1080`. Ticket 27 repeats every constant of this table in its Python mirror and compares the two with
`tools/f17_dof_check.py mirror` (run by ticket 29).

The highlight is 0.01 m in front of the wall, so its values are computed for 5.99 m:
`python3 -I -c "import math; ppt=1080/(2*math.tan(math.radians(10))); S=50.77543649044635; print((1740-960)/ppt*5.99, (540-300)/ppt*5.99, 0.012/5.99*ppt, 0.5*S*(1-3/5.99), (1740-960)/ppt*5.995, (540-300)/ppt*5.995, 152/ppt*5.995, 0.2975/5.995*ppt/2, 0.5*S*(1-3/5.995))"`
→ `1.5256202208631298 0.46942160641942454 6.135209714711645 12.672667371154807 1.5268936935015798 0.46981344415433224
0.29754851463107707 75.98760836710467 12.683272084144022`: the highlight's x, y, projected side and radius; the backing's
x, y, the side of 152 px (typed as 0.2975), its projected half side and its radius.

**Why the backing (review findings 27 B1 and 28 M1).** The references of this scene are trusted only after the disc
validator of ticket 09d has measured the highlight's disc (decision D15). That validator subtracts ONE scalar background.
Over the checker wall the background is 0.05 in one cell and 0.5 in the next (cells of 51 px against a region of 80 px),
and the reviewer's model measured the disc 0.44 to 1.18 px short on all nine focus steps for that reason. The backing is
an opaque quad of the dark wall colour, 5 mm in front of the wall and 5 mm behind the highlight, large enough that the
whole region `highlight` sees a uniform background at every focus distance of the pull: its blurred edge (radius 25.675
px at pull step 0, the largest) stays 50.31 px or more from the highlight's centre, while the region reaches 40 px; and
it stays clear of the other regions (its blur ends at column 1638.34, the region `focus-over-far` ends at column 1600),
by
`python3 -I -c "import math; p=1080/(2*math.tan(math.radians(10))); h=0.024; f=h/(2*math.tan(math.radians(10))); A=f/1.4; R=0.5*(A*f/(2-f)*1080/h)*(1-2/5.995); c=960+1.526893/5.995*p; H=0.2975/5.995*p/2; print(R, H-R, c-H-R, c+H+R, c-H, c+H, 540-0.469813/5.995*p-H, 540-0.469813/5.995*p+H)"`
→ `25.675112549478904 50.312495817625766 1638.3369248143313 1841.6623666474984 1664.0120373638101 1815.9872540980195
224.01261852516734 375.98783525937665`. The highlight moved from column 1700 to 1740 to make that room. With a uniform
background the validator's error is below 0.18 px on every step (command in ticket 27, `evaluate_reference_disc`).

Counts and the other literals of the tests, by
`python3 -I -c "import math; p=1080/(2*math.tan(math.radians(10))); c=math.floor(-0.188082/0.02)-math.floor(-1.2/0.02)+1; a=math.atan(1/16); X=0.156735-0.4*math.sin(a); Y=0.4*math.cos(a); print(60*40, c, c*70, (c-1)*70, 2400+c*70+5, 960+X/2*p, 540-Y/2*p, 960-0.470205/2*p, 0.04/2*p, 2*12.693859122611588)"`
→ `2400 51 3570 3500 5975 1161.7932533766361 -71.30564388423898 240.00043164179692 61.24984365187126
25.387718245223176`: the wall has 60 × 40 = 2400 quads; the panel 51 × 70 = 3570 (its last column is clipped at
`PanelXMax`); with the three strips, the backing and the highlight the list has 5975 quads; the upper end of the centre line of strip B
at 0.4 m from its centre projects to column 1161.79 and row −71.31 (25 px to the left for 400 rows and more above the
centre: slope 1 : 16); the last three numbers are mutant values and the blur diameter of the strips.

Radii at the fixture lens (focus 3 m; scale 50.77543649044635, command in ticket 20): wall 12.693859, backing 12.683272,
highlight 12.672667, panel and strip C 0, strips A and B −12.693859. Strips A and B are "thin": 6.125 px against a blur diameter of
25.39 px (approximation A1 of ticket 22 is measured on them). The slope of strip B gives gate DOF-7 an edge that crosses
every sub-pixel phase.

Regions the gates read (pixel rectangles `(x0, y0, x1, y1)`, the last column and row excluded; ticket 27 mirrors them):
`near-over-focus` (440, 140, 520, 940) (strip A); `near-over-far` (1140, 140, 1260, 940) (strip B); `focus-over-far`
(1520, 140, 1600, 940) (strip C); `panel-edge` (728, 140, 808, 940); `highlight` (1700, 260, 1780, 340) (40 px on each side of the highlight's centre, wholly
inside the backing). Strips A, B, C
and the panel extend beyond the top and the bottom of the image (their half heights project to 612 px or more from the
centre row).

### B. The bench and the scene header
Ticket 08c fixes the form (its sections A, B and "The contract of a scene"): the stub
`src/testbench/post_scenes/dof-occluders.h` declares, in `namespace phosphor::post_scenes`,
`inline std::unique_ptr<TestBench> makeDofOccluders(const PostSceneParams &params)`; a fixture ticket **keeps that
declaration, replaces the body and adds its own `#include` lines**. The host returns the bench to the engine unchanged:
it adds no entity and no light, sets no environment and overrides neither the camera intrinsics nor the resolution.

**B1. `src/testbench/post_dof_bench.h`** (new; C++ only, header-only, no Metal header; `namespace phosphor`). Includes
`testbench/post_dof_scenes.h`, `testbench/testbench.h`, `renderer/gpu_scene.h`, `renderer/gpu_types.h`,
`renderer/material_description.h`, `scene/components.h`, `scene/ecs.h`, `scene/procedural.h`,
`scene/texture_manager.h` (the includes of the F16 bench, fifth anchor's file), `<glm/gtc/quaternion.hpp>`, `<string>`,
`<vector>`. One class, used by this scene and by the scene of ticket 26:
```
class DofQuadBench final : public TestBench {
public:
    DofQuadBench(const char *name, std::vector<DofSceneQuad> quads);   // stores both; no GPU or ECS work
    void setup(ECS &ecs, GpuScene &scene, TextureManager &textures) override;
    void update(float dt, ECS &ecs) override;                          // nothing: the scene is static
    void teardown(ECS &ecs, GpuScene &scene) override;                 // destroys the entities setup created
    [[nodiscard]] const char *getName() const override;                // the constructor's name
    [[nodiscard]] CameraSetup getDefaultCamera() const override;       // position (0, 0, 0), target (0, 0, -1),
                                                                       // distance 1, orbit false
    [[nodiscard]] size_t quadCount() const;                            // quads.size()
};
```
`setup`, following the lines after the fifth anchor (the F16 bench does exactly this):
1. `textures.createDefaultTextures();`
2. the unit quad of the second anchor, typed here because that function is in an anonymous namespace: positions
   `(−0.5, −0.5, 0)`, `(0.5, −0.5, 0)`, `(0.5, 0.5, 0)`, `(−0.5, 0.5, 0)`; four normals `(0, 0, 1)`; four tangents
   `(1, 0, 0, 1)`; uvs `(0, 1)`, `(1, 1)`, `(1, 0)`, `(0, 0)`; indices `0, 1, 2, 0, 2, 3`; one
   `scene.uploadMesh(positions, normals, tangents, uvs, indices)`;
3. materials: one per distinct `(r, g, b, alpha, blended)` of the list, in order of first appearance (a linear search in
   a small vector), each built as the first anchor builds one: `MaterialDescription d;`
   `d.base.baseColor = {r, g, b, alpha};` `d.base.metallic = 0.0f;` `d.base.roughness = 1.0f;` `d.base.unlit = true;`
   `d.base.alphaMode = blended ? MaterialAlphaMode::Blend : MaterialAlphaMode::Opaque;`
   `d.base.doubleSided = blended;` then the placeholder record
   (`GPUMaterial placeholder{}; placeholder.extensionIndex = MATERIAL_EXTENSION_INVALID;`),
   `scene.addMaterial(placeholder, MaterialDescription{}, name, MaterialSupportReport{})` with the name
   `"f17-dof-" + std::to_string(k)` and `scene.setMaterialDescription(index, d)`. This scene has eight;
4. per quad one entity: `TransformComponent` with `position = (x, y, z)`,
   `rotation = glm::angleAxis(roll, glm::vec3(0, 0, 1))`, `scale = (width, height, 1)`, `updateMatrix()`;
   `MeshInstanceComponent` with the mesh handle, the material index, `setVisible(true)`, `setCastsShadows(true)` (the
   F16 bench notes that the snapshot reader requires the two roles to be equal) and `setStatic(true)`; the entity is
   remembered for `teardown`.
Why no light and no background matter: every quad is unlit, and the third and sixth anchors show what that means — the
base colour becomes the emission, the base colour becomes 0 and the specular factor 0, so no light, ambient or
environment term of the run reaches a quad; and the wall (6 m × 4 m at 6 m) covers every pixel of a 16 : 9 view of 20°
(`python3 -c "import math; h=6*math.tan(math.radians(10)); print(h, h*16/9)"` → `1.0579618842507898 1.8808211275569597`,
below the half extents 2 and 3), so nothing of the run's background is visible.

**B2. `src/testbench/post_scenes/dof-occluders.h`** (the stub of ticket 08c, body replaced). Two lines change: the
include `#include "testbench/post_dof_bench.h"` is added after the stub's own include, and the body becomes
`(void)params; return std::make_unique<DofQuadBench>("F17 dof-occluders", dofOccludersQuads());`. The comment lines of
the stub are replaced by one line naming this ticket. Nothing else: the declaration, the namespace and `#pragma once`
stay (case 5 of ticket 08c's test counts them).

**Source-sites case** (reads the two files as the fourth anchor does; a file that cannot be opened counts as empty
text). In the scene header: `#include "testbench/post_dof_bench.h"` once, `dofOccludersQuads(` once,
`std::make_unique<DofQuadBench>(` once,
`inline std::unique_ptr<TestBench> makeDofOccluders(const PostSceneParams &params)` once, and no `not implemented`. In
the bench header: `d.base.unlit = true;` once, `MaterialAlphaMode::Blend` once, `MaterialAlphaMode::Opaque` once,
`scene.uploadMesh(` once, `setCastsShadows(true)` once. And, without a file:
`DofQuadBench("x", dofOccludersQuads()).quadCount() == 5975` and its `getDefaultCamera()` has position (0, 0, 0) and
target (0, 0, −1).

### C. Smoke gates (L2, orchestrator, `tools/f17_smoke.py` of ticket 09b; argv in the JSON block)
A smoke judges the exit marker and the log, never an image (ticket 09b). What each proves:
- DOF-S4: the scene is created and renders with `--dof on` at 1920 × 1080 with the fixture lens, and signal `post-dof`
  is captured. Control: the misspelt scene name `dof-ocluders` is refused by the closed list of ticket 03a.
- DOF-S5: the reference route on this scene: `--post-reference lens:8`, 16 frames, one capture accumulated over the last
  8 sub-frames (`python3 -c "n=8; F=1; print((F+1)*n, (F+1)*n-1)"` → `16 15`); the log holds
  `Linear HDR capture accumulated 8 frames ending at frame 15`. Control: the same with `--dof on`, refused by row 20 of
  ticket 03a.
- DOF-S6: the focus pull: `--lens-focus-script 2:4:9` with `--dof on` over nine frames. Control: the same with
  `--lens-focus-distance 3`, refused by row 3 of ticket 03a.

## Steps
### Step 1 — Tests and stubs (red)
- **Do:** Read `src/testbench/post_scenes/dof-occluders.h` (the stub) and `src/testbench/post_scene.h`. Write
  `src/testbench/post_dof_bench.h` as a stub (the class of section B1 with `setup` and `teardown` empty, `quadCount`
  returning 0 and `getDefaultCamera` returning `CameraSetup{}`). Write
  `src/testbench/post_dof_scenes.h` with the enum, the struct, every constant of section A (complete: data has no stub),
  and the three functions as stubs: `dofQuadCorners` writes zeros, `dofAppendChecker` appends nothing,
  `dofOccludersQuads` returns an empty vector. Write `tests/f17/28.cmake` with the one line
  `f17_add_doctest(28 test_dof_occluders_scene.cpp)` and `tests/f17/test_dof_occluders_scene.cpp` with the seven cases:
  1. count per surface: `Wall` 2400, `Panel` 3570, `StripA`, `StripB`, `StripC`, `Backing` and `Highlight` 1 each, `Pane`
     0, and 5975 in all;
  2. projection of the corners (through `dofQuadCorners` and the formula of Contracts, tolerance 0.02 px): strip A spans
     the columns 476.94 … 483.06; strip C 1556.94 … 1563.06; the highlight is centred on (1740, 300) and 6.135 px wide; the backing spans the columns 1664.01 … 1815.99 and the rows
     224.01 … 375.99 and has the colour `WallDark`;
     the largest column of a panel quad is 768; the wall quads cover the columns below 0 and above 1920;
  3. radii `0.5 · 50.77543649044635 · (1 − 3 / (−z))` of the first quad of each surface: the literals above, tolerance 2e-5
     (the lens formula is typed in the test: this ticket does not depend on ticket 22);
  4. projected width of strips A and B below a quarter of 25.387718, of strip C 6.125 (tolerance 0.01);
  5. strip B: the two corners of one long edge give `(column1 − column0) / (row1 − row0)` = 0.0625 (tolerance 1e-5), and
     its centre projects to (1200, 540);
  6. every quad has `alpha == 1` and `blended == false`; the wall quad that contains the world point (0.05, 0.05) has the
     colour 0.05 and the one that contains (0.15, 0.05) has 0.5; the panel quad that contains (−0.21, 0.01) is
     `PanelDark` (cell (−11, 0), odd) and the one that contains (−0.23, 0.01) is `PanelRed`;
  7. the source-sites case of section B.
  Each case asserts the size of the list first.
- **Red:** `{TESTS} -tc="F17 28:*"` builds and reports `test cases: 7 | 0 passed | 7 failed` (an empty list; the stub
  header holds `not implemented`).
- **Green:** after step 3, `test cases: 7 | 7 passed`.
- **Stop if:** the stub header does not exist (ticket 08c is not in the base); or its declaration is not
  `inline std::unique_ptr<TestBench> makeDofOccluders(const PostSceneParams &params)` (report the declaration; do not
  edit the host).

### Step 2 — The description
- **Do:** Write `dofQuadCorners`, `dofAppendChecker` and `dofOccludersQuads`.
- **Green:** `{TESTS} -tc="F17 28:*"` → `test cases: 7 | 6 passed | 1 failed` (the source-sites case remains).
- **Stop if:** a count differs from the literals with the two tolerances of `dofAppendChecker` as written (report the
  count and the surface: the ticket's arithmetic is wrong, do not tune the tolerance).

### Step 3 — The scene header
- **Do:** Write `DofQuadBench` as section B1 and replace the body of the stub as section B2.
- **Green:** `{TESTS} -tc="F17 28:*"` → `test cases: 7 | 7 passed`; ctest `f17_28_doctest` passes; `{SYNTAX}` passes.
- **Stop if:** a call of section B1 does not exist under that name in `GpuScene`, `ECS` or the components (quote the
  declaration the fifth anchor's file uses today; do not invent another route); `{TESTS} -tc="F17 08c:*"` no longer
  reports 5 passed (the replaced header broke a count of ticket 08c's sites case: report which).

### Step 4 — Arguments
- **Do:** Run `{ARGS}` on the three `argv` and the three `control_argv` lists of the JSON block (without their first
  element), and on the output of `{NPY} tools/f17_check.py plan --only dof-occluders --only dof-pull --argv-json <file>`
  when ticket 27 is in the base.
- **Green:** the three `argv` lists are accepted; the three control lists are refused, each with a message that contains
  its `control_expect_regex`.
- **Stop if:** an `argv` list is refused (quote the message: a rule of ticket 03a contradicts this ticket; do not change
  the arguments to make it parse).

### Step 5 — Smoke on the device (orchestrator)
- **Do:** After the merge run `{PY} tools/f17_smoke.py run --ticket 28 --wait-lock`: it runs the three gate commands
  DOF-S4, DOF-S5 and DOF-S6, one process at a time. The smoke of ticket 09b runs the gate command only: the three
  `control_argv` runs on the device belong to the manifest row of each gate (ticket 00b); step 4 already proved the
  three refusals with `{ARGS}`, without a device.
- **Green:** each run ends with `EXIT 0`, no log line outside the allowlist, `PIPELINES … failures 0`; the log of DOF-S5
  holds the accumulation line of section C.
- **Stop if:** DOF-S5 ends with `EXIT 0` but without the accumulation line (the capture at the last frame of a run is
  not written: every reference key of ticket 27 then needs another frame arithmetic, which rule R4 does not allow —
  report to the planner); a log reports a transparent or meshlet list overflow for this scene (quote the line).

## Done when
ctest `f17_28_doctest` passes (`{TESTS} -tc="F17 28:*"` → `test cases: 7 | 7 passed`), `{SYNTAX}` and `{ARGS}` → exit 0
(writer, L0 and L1). Orchestrator: the smoke gates DOF-S4, DOF-S5, DOF-S6 at the merge (L2; their controls are refused
by `{ARGS}` in step 4 and run on the device with the manifest rows of ticket 00b). The image checks of
this scene are the keys of ticket 27, run by the gates of ticket 29.

## Out of scope
The scene host, the option `--post-scene` and its refusals (tickets 08c and 03a). The transparent pane (ticket 26, which
reuses the quad type and the wall of this header). The accumulation mechanism (ticket 09e). The runner keys, the mirror
and the thresholds (tickets 27, 29). A scene with lit materials (the reference would then also average lighting noise).

## Cold-read answer key
- Files touched: the five files of `owns`; `post_scenes/dof-occluders.h` exists already as a stub and only its body,
  its includes and its comment change.
- First red: `{TESTS} -tc="F17 28:*"` → `7 | 0 passed | 7 failed`, by value (an empty quad list), not by a compile error.
- Why unlit and one quad per checker cell: the radiance of every pixel is then a typed colour, with no lighting noise
  and no texture filter between the scene and its Python mirror.
- Why strip B is rolled: an edge of slope 1 : 16 crosses every sub-pixel phase, which gate DOF-7 needs.
- Who sets the camera and the lens: the run (`--fov-y 20`, the lens options, `--resolution 1920x1080`); the scene only
  places the camera at the origin looking along −z.
- Commands: `{TESTS} -tc="F17 28:*"`, `{SYNTAX}`, `{ARGS}`, then the smoke by the orchestrator.
- Stops: no stub or another declaration in it; a count that differs; a missing scene call; a refused argv;
  no accumulation line; a list overflow.
