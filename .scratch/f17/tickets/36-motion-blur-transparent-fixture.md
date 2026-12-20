```json plan-ticket
{
 "id": "36",
 "title": "Motion blur over a transparent surface: the scene mb-transparent that measures the declared approximation of decision D08",
 "epic": "F17.3",
 "kind": "fixture",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "35",
   "why": "the scene reuses the pickets, the ground, the light, the trucking camera and the Box type of post_motion_fixtures.h"
  },
  {
   "id": "08c",
   "why": "it owns the bench of --post-scene and the stub header src/testbench/post_scenes/mb-transparent.h that this ticket replaces (rule R5)"
  },
  {
   "id": "35b",
   "why": "it states and checks the form in which a scene header hands a TestBench to the host and the argv of a gate run and of a reference; this ticket follows both"
  },
  {
   "id": "34",
   "why": "gate MBL-S8 runs the scene with --motion-blur on, which needs the stage"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs and judges the L2 smoke gate"
  },
  {
   "id": "02",
   "why": "tests/f17/36.cmake calls the helper f17_add_doctest of ticket 02 (ctest f17_36_doctest)"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} that step 3 runs on the gate-run list, the reference list and the argv and control lists of gate MBL-S8"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D08",
  "D20"
 ],
 "lane": "motion-blur",
 "owns": [
  "src/testbench/post_motion_transparent_fixture.h",
  "src/testbench/post_scenes/mb-transparent.h",
  "tests/f17/test_post_motion_transparent_fixture.cpp",
  "tests/f17/36.cmake"
 ],
 "anchors": [
  {
   "file": "src/scene/components.h",
   "find": "bool  blend       = false;             // glTF alphaMode BLEND: composited by the Transparency pass (F16)",
   "why": "the material flag that makes a surface transparent: F16 composites it and it writes neither depth nor Motion pixels"
  },
  {
   "file": "shaders/visibility_resolve.metal",
   "find": "motion.write(float4(velocity, 0, 0), pixel);",
   "why": "Motion pixels is written by the resolve of opaque surfaces only: behind a blended surface it holds the motion of the opaque surface"
  }
 ],
 "tests": [
  {
   "id": "F17 36: pane is blended, static and nearer than the pickets",
   "level": "L1",
   "mutant": "leave blend false on the pane description: transparentPane().blend is false instead of true"
  },
  {
   "id": "F17 36: image speeds of the pane and of the surface behind it",
   "level": "L1",
   "mutant": "place the pane at z = -4 with the pickets: the pane's front face is 7.99 m away, its speed 7.804 pixels per frame and the ratio of the distances 1.031 instead of 0.3858"
  },
  {
   "id": "F17 36: declared edge error of the approximation",
   "level": "L1",
   "mutant": "return zBehind / zPane - 1 from transparentEdgeRatio: the value for 2.99 m and 7.75 m is 1.5920 instead of 0.6142"
  },
  {
   "id": "F17 36: the scene header builds the transparent bench",
   "level": "L1",
   "mutant": "leave the stub body in src/testbench/post_scenes/mb-transparent.h: PostMotionTransparentBench occurs 0 times in that file instead of once"
  },
  {
   "id": "F17 36: the scene holds the pickets, the ground and the pane only, and the pane's edge bands stay inside picket front faces",
   "level": "L1",
   "mutant": "build the static boxes from staticBoxes(Fixture::Camera): transparentStaticBoxes() has 23 boxes instead of 18 and five of them (the near row at z = 1) have centre.z + halfExtent.z above -3.75; or keep the pane of the first draft (centre 0.0625, half width 0.75) over pickets 8 and 12: the right band 1027 ... 1050 begins 3.2 pixels left of the front face of picket 12 (column 1030.21) instead of at least 5 pixels inside it"
  }
 ],
 "gates": [
  {
   "id": "MBL-S8",
   "level": "L2",
   "metric": "smoke run of the scene mb-transparent (a blended pane composited by the F16 transparency pass) with motion blur and a capture of signal 23 at frame 3, and a report, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same scene together with --post-fixture motion-bars, which row 10 of ticket 03a refuses (a scene and a fixture exclude each other): the log names --post-fixture and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-transparent", "--motion-blur", "on", "--capture-linear", "{OUT}/36-s8.pfm", "--capture-linear-frame", "3", "--capture-linear-signal", "post-motion-blur", "--report", "{OUT}/report.json"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--fov-y", "60", "--post-scene", "mb-transparent", "--post-fixture", "motion-bars", "--motion-blur", "on"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-fixture",
   "timeout": 600
  }
 ],
 "state": "reviewed",
 "shares": [
  "src/testbench/post_scenes/mb-transparent.h"
 ]
}
```

## Objective
One scene puts a transparent pane in front of opaque geometry under camera motion and states, as formulas, the error of
blurring the pane with the motion of the opaque surface behind it, so that gate MBL-8 measures a declared approximation.

## Contracts
Decision D08, status `owner`: the default implemented here is "transparent surfaces and particles are blurred with the depth
and motion of the opaque surface behind them, recorded as a declared approximation, with one fixture that measures the
error". The alternative (a front depth and a front motion exported by the transparency resolve) changes F16 contracts and is
not part of this ticket; if the owner chooses it, this scene stays and its expected values change. The ticket carries
`needs: owner` (conventions rule R6): it is not started before the owner has confirmed the default. Facts read in the
source on 2026-12-13 (the anchors): a material with `MaterialComponent::blend = true` is composited by the F16 transparency
pass; `Motion pixels` is written by the resolve of opaque surfaces only.

**File `src/testbench/post_motion_transparent_fixture.h`** (header-only, portable, `namespace phosphor::post_motion`,
includes `testbench/post_motion_fixtures.h`):
```
struct PaneBox { Box box; float alpha; bool blend; };
PaneBox transparentPane();                                  // half extent (0.385, 0.75, 0.01), centre (-1.0625, 1.5, 1), colour (0.2, 0.8, 0.9), alpha 0.5, blend true
std::vector<Box> transparentStaticBoxes();                  // exactly staticBoxes(Fixture::Object): the 17 pickets and the ground
double transparentEdgeRatio(double zPane, double zBehind);  // 1 - zPane / zBehind; 1 when zBehind is infinite (sky)
double transparentEdgeMaxError(double zPane, double zBehind);   // 0.5 * transparentEdgeRatio, per unit of edge contrast
class PostMotionTransparentBench;                           // a TestBench: transparentStaticBoxes(), the pane, the camera of mb-camera
```
Scene name `mb-transparent` (the ninth name of the closed list of rule R5). Scene: the static boxes
`transparentStaticBoxes()` = `staticBoxes(Fixture::Object)` of ticket 35 (its 18 entries are the pickets and the ground
and nothing else; NOT `staticBoxes(Fixture::Camera)`, whose near row stands at z = 1, in the plane of the pane: review
finding 36-r1 M1), the light `sceneLight()`, the camera path of `mb-camera` (`cameraPose(Fixture::Camera, t, 0)`: for
t < 0.5 position (−1.5 + 6t, 1.5, 4), target = position + (0, 0, −1)), and the pane: the unit cube with the model
matrix `boxModel(transparentPane().box)` of ticket 35 (scale = twice the half extent), whose material has
`baseColorFactor = (0.2, 0.8, 0.9, 0.5)` and `blend = true`. The runs state `--resolution 1280x720 --fov-y 60` (rule R8).
The pane is static; its front face is 2.99 m from the camera path, the front faces of the pickets behind it 7.75 m.

**Where the pane's edges are, and what is behind them** (capture frame 3: scene time 4/60, camera x = −1.1; review finding
36-r2 B1). Every distance below is that of the VISIBLE face (ticket 35: the table's speeds are centre planes): the pane's
front face is at z = 1.01, 2.99 m from the camera path; a picket's front face is at z = −3.75, 7.75 m away. The pane is
placed between pickets 6 and 8 (x = −2 and x = 0, both of colour 0.9, ticket 35), covering the dark picket 7 between
them: centre x −1.0625 m, half width 0.385 m, so that its two vertical edges are within 0.5 pixel of the centres of the
two pickets' front faces on that frame — columns 567.53 and 728.11 against 567.59 and 728.50 — and each front face
(40.23 pixels wide) holds the 24-pixel band of its edge with room to spare
(`python3 -I -c "import math;F=360/math.tan(math.radians(30));c=lambda x,z,k=-1.1:640+F*(x-k)/z;print(c(-1.4475,2.99),c(-0.6775,2.99),c(-2,7.75),c(0,7.75),c(-2.25,7.75),c(-1.75,7.75),c(-0.25,7.75),c(0.25,7.75),c(-1.75,8.25),c(-0.25,8.25))"`
→ `567.5319210612487 728.1086715154603 567.5891017222817 728.5022090061001 547.4749633118045 587.7032401327591
708.3880705956228 748.6163474165774 590.8727407307737 704.2433390443729`: picket 6's front face spans 547.47 … 587.70
and its +x side face, lit like the front face, 587.70 … 590.87; picket 8's front face spans 708.39 … 748.62 and its
unlit −x side face 704.24 … 708.39). The bands of gate MBL-8 are the columns whose centres are within 12 pixels of an edge,
556 … 579 and 716 … 739. Over the shutter interval of frame 3 the camera is between x = −1.125 and −1.075; there the
front faces keep at least 5.60 pixels on each side of each band
(`python3 -I -c "import math;F=360/math.tan(math.radians(30));c=lambda x,z,k:640+F*(x-k)/z;print([(round(556-c(-2.25,7.75,k),4),round(c(-1.75,7.75,k)-580,4),round(716-c(-0.25,7.75,k),4),round(c(0.25,7.75,k)-740,4)) for k in (-1.125,-1.075)])"`
→ `[(6.5136, 9.7147, 5.6005, 10.6278), (10.5365, 5.6918, 9.6233, 6.6049)]`), more than the reach of the gather of a
band pixel (half the neighbour maximum, at most 2.6 pixels, plus the one-pixel footprint of the spread comparison) and
than the picket's own sweep of ±2.01 pixels. The camera stays between the pane's two x edges (−1.4475 and −0.6775 m), so
neither side face of the pane is seen. Rows
(`python3 -c "import math;F=360/math.tan(math.radians(30));print(360-F*0.75/2.99, 360+F*0.75/2.99, 360-F*1.5/7.75, 360+F*1.5/7.75)"`
→ `203.5940742329107 516.4059257670892 239.31516953713626 480.6848304628637`):

| rows of the pane's vertical edges | behind the edge | `zBehind` (visible face) | fraction of the unblurred error that remains |
|---|---|---|---|
| 203.6 … 239.3 | sky | infinite | 1 (a translation moves no sky pixel: the stage does not blur there) |
| 239.3 … 480.7 | the front faces of picket 6 (left edge) and picket 8 (right edge), colour 0.9, lit by the direct light and the ambient, uniform over each band during the whole shutter interval (the pane's edge sweeps ±5.21 pixels, the picket ±2.01) | 7.75 m | `1 − 2.99/7.75` = 0.6141935483870967 |
| 480.7 … 516.4 | ground, 7.75 m at the top of the band to 5.98 m at the bottom | 7.75 … 5.98 m | 0.6142 … 0.5 |

Gate MBL-8 (ticket 37, evaluator `evaluate_pane`) measures the second band, rows 250 … 469, columns 556 … 579 and
716 … 739: there the declared value is the single number `1 − 2.99/7.75`. The horizontal edges of the pane are not
measured (the motion is along them).

**What a correct stage and the control give there** (both numbers from a standard-library model of the amended stage,
ticket 32's items with 12 samples and the jitter of ticket 32, against a 256 sub-frame accumulation of the same row
geometry — picket front and side faces, the pane composited at alpha 0.5, the sky between the pickets, the ground's
faster vectors in the neighbour maximum of the lowest tile row — over frames 0 to 15 and rows 250 … 469; planner's
scratch script `<session scratchpad>/mb/pane5.py`, reproduced by the layered scene
`transparent` of ticket 37's rehearsal, which freezes the threshold): the band ratio of the correct stage is
0.6101 … 0.6148, at most 0.0041 from the declared value; the control `blur-scale` gives 0.8039 … 0.8050, at least
0.1897 from it (closed form `1 − 0.5·2.99/7.75` = 0.8071). The first draft's pane (centre 0.0625 m, half width 0.75 m,
over pickets 8 and 12) had the unlit side face of picket 12 inside the right band, which a correct stage blurs at the
picket's speed: the right band's ratio fell to 0.47 … 0.57 in the same model (0.42 … 0.44 in the review's exact-box
model) while the control stayed near 0.73 (review finding 36-r2 B1).

**The declared approximation, as formulas.** With the camera moving sideways by `u` metres per frame, focal length `F`
pixels and shutter fraction `s`: the pane's true blur length is `Lt = s·F·u / zPane`; the blur the stage applies to the
pane's pixels is that of the opaque surface behind, `Lo = s·F·u / zBehind` (0 where the sky is behind, because a pure
translation moves no sky pixel). An edge of the pane of contrast A should be a ramp of width `Lt` and is rendered as a ramp
of width `Lo` around the same centre, so
- the largest error at the edge is `A · 0.5 · (1 − Lo / Lt)` = `A · transparentEdgeMaxError(zPane, zBehind)`;
- the error summed across the edge is `A · (Lt − Lo) / 4`, against `A · Lt / 4` without any blur: the blur removes only
  the fraction `Lo / Lt = zPane / zBehind` of the pane-edge error, and `transparentEdgeRatio = 1 − zPane / zBehind` of it
  remains.
For the fixture: `python3 -c "import math;f=360/math.tan(math.radians(30));print(0.5*f*0.1/2.99, 0.5*f*0.1/7.75, 1-2.99/7.75, 0.5*(1-2.99/7.75))"`
→ `10.427061717805952 4.022827682095458 0.6141935483870967 0.30709677419354836`: the pane's edges keep 61.4 % of their
unblurred error where the pickets are behind and 100 % where the sky is behind; the largest error is 0.307 of the edge
contrast over the pickets and 0.5 over the sky. The opaque surfaces seen through the pane are blurred correctly (the
pane's colour is uniform).

**Sentence for the support table** (copied by the closure ticket 96, not written into a document here): "Motion blur:
transparent surfaces and particles are blurred with the motion of the opaque surface behind them (decision D08); the edges
of a transparent surface at distance zPane in front of an opaque surface at zBehind keep the fraction 1 − zPane / zBehind of
their unblurred error under camera translation; measured by gate MBL-8 on the scene `mb-transparent` at the edges of a
transparent surface 2.99 m away over opaque surfaces 7.75 m away (declared 0.614, measured <band ratio of ticket 38>);
declared and not measured where the sky is behind the edge, and for particles."

**Measured and declared (open item M12).** Measured on the device: the blur of a transparent *surface* under camera
translation, by gate MBL-8 on this scene: the error ratio against the accumulation reference over the band around the
pane's two vertical edges, rows 250 … 469 (second row of the table above), compared on both sides with the declared
`1 − 2.99/7.75`. A ratio over the whole image would be decided by the 34 picket edges, of which the pane is about 4 % (review
finding 37-r1 M2), so the gate does not use it.
Declared only, measured by nothing: the edge rows with sky or ground
behind (first and third row of the table), and *particles*. The same rule applies to them (no transparency or particle shader of F16 writes `Motion pixels`:
`rg -l motion shaders` lists no file whose name contains `partic`, `transp` or `oit`, read on 2026-12-13), but no scene of
this phase holds an emitter and no gate reads a particle pixel; the sentence above says "and particles" on the strength of that source fact
alone, and the support table must mark the particle half as "declared, not measured".

**The scene header** `src/testbench/post_scenes/mb-transparent.h`: the stub of ticket 08c, replaced as ticket 35b does for
its six scenes: the declaration `inline std::unique_ptr<TestBench> makeMbTransparent(const PostSceneParams &params)` and
the namespace `phosphor::post_scenes` stay, the body becomes
`(void)params; return std::make_unique<post_motion::PostMotionTransparentBench>();`.
The fourth case of the JSON block reads the file as `tests/test_decal_sites.cpp` reads a source (`readSource`), a file
that cannot be opened counting as empty text: `PostMotionTransparentBench` occurs exactly once,
`#include "testbench/post_motion_transparent_fixture.h"` once, and `not implemented` never.

**Arguments** (the lists of ticket 35b with this name: `--fov-y 60` stands before `--post-scene`): the gate run `BASE` +
`--fov-y 60 --post-scene mb-transparent --motion-blur on --capture-linear-frame 3 --capture-linear-signal post-motion-blur`, and the
reference, ONE accumulated capture (rule R4): `BASE` with `--frames 256`, then `--fov-y 60 --post-scene mb-transparent
--post-reference shutter:64 --motion-blur-shutter 0.5 --capture-linear-frame 255 --capture-linear-accumulate 64
--capture-linear-signal post-input`. The transparency pass is on by default (the member `transparency` of
`LaunchOptions` in `src/core/launch_options.h` is initialised to `true`; option `--transparency on|off`), so no key
passes the option.

Stub values (step 1): `transparentPane()` returns a zero `PaneBox` (`blend` false); `transparentStaticBoxes()` returns an
empty vector; `transparentEdgeRatio` and
`transparentEdgeMaxError` return `-1.0`; the camera of the scene is read from `cameraPose(Fixture::Camera, t, 0)` of ticket
35, which already exists.

## Steps
### Step 1 — Stub header and tests (red by value)
- **Do:** Create `src/testbench/post_motion_transparent_fixture.h` with the three function declarations of Contracts and the
  stub bodies of "Stub values". Write `tests/f17/36.cmake` with
  `f17_add_doctest(36 test_post_motion_transparent_fixture.cpp)` (ctest `f17_36_doctest`) and
  `tests/f17/test_post_motion_transparent_fixture.cpp` with the five cases of the JSON block: the pane's fields (centre
  (−1.0625, 1.5, 1), half extent (0.385, 0.75, 0.01)) and `boxModel(transparentPane().box) · (0.5, 0.5, 0.5, 1)` =
  (−0.6775, 2.25, 1.01); the scene case: `transparentStaticBoxes().size() == 18`, no entry other than entry 17 (the
  ground) has `centre.z + halfExtent.z > −3.75`; with `zPane = 4 − (pane.centre.z + pane.halfExtent.z)` = 2.99 and
  `zFace = 4 − (picket.centre.z + picket.halfExtent.z)` = 7.75 (entries 6 and 8, the pickets at x = −2 and x = 0) and the
  camera of `cameraPose(Fixture::Camera, 4.0 / 60.0, 0)` (x = −1.1), the edge columns
  `640 + F·(pane.centre.x ∓ pane.halfExtent.x − x_cam) / zPane` (567.5319 and 728.1087) are within 0.5 pixel of the
  front-face centres `640 + F·(picket.centre.x − x_cam) / zFace` (567.5891 and 728.5022); and for the camera x of the two
  ends of the shutter interval, `x_cam ∓ 0.025` (the poses of `cameraPose` at `t ∓ 0.25/60`), the front face of picket 6
  spans the columns 556 … 580 and that of picket 8 the columns 716 … 740 with at least 5 pixels to spare on each side
  (the margins of Contracts, 5.60 … 10.63); the two image speeds 20.854123435611903 and 8.045655364190916 pixels per
  frame from the camera poses of two consecutive steps and the distances 2.99 and 7.75 m, within 1e-3
  (`python3 -c "import math;f=360/math.tan(math.radians(30));print(f*0.1/2.99, f*0.1/7.75, 2.99/7.75)"`
  → `20.854123435611903 8.045655364190916 0.3858064516129033`); `transparentEdgeRatio(2.99, 7.75)` within 1e-12 of
  0.6141935483870967, `transparentEdgeMaxError(2.99, 7.75)` within 1e-12 of 0.30709677419354836,
  `transparentEdgeRatio(2.99, infinity) == 1`; the scene-header counts.
- **Red:** `{TESTS} -tc="F17 36:*"` builds and reports `test cases: 5 | 0 passed | 5 failed` (the stub pane is not blended
  and sits at z = 0, the stub box list is empty, the stub ratios are −1, the scene header is still the stub of ticket
  08c).
- **Green:** after step 3, `{TESTS} -tc="F17 36:*"` reports `test cases: 5 | 5 passed`.
- **Stop if:** `testbench/post_motion_fixtures.h` or `src/testbench/post_scenes/mb-transparent.h` does not exist (tickets
  35 or 08c are not in the base); `tests/CMakeLists.txt` has no `f17_add_doctest`.

### Step 2 — The description and the bench
- **Do:** Replace the stubs as in Contracts and add `PostMotionTransparentBench`: it creates one entity per box of
  `transparentStaticBoxes()` with `boxModel`, and the light, as `PostMotionFixtureBench` does, the pane entity with
  `boxModel(transparentPane().box)` and the blended material, and scripts the camera with
  `cameraPose(Fixture::Camera, t, 0)`.
- **Green:** `{TESTS} -tc="F17 36:*"` → `test cases: 5 | 4 passed | 1 failed` (only the scene-header case is red);
  `{SYNTAX}` passes.
- **Stop if:** `MaterialComponent` has no member `blend` (the F16 closure changed the anchor: report).

### Step 3 — The scene header and the arguments
- **Do:** Replace the body of `src/testbench/post_scenes/mb-transparent.h` as in Contracts. Run `{ARGS}` on the two lists
  of "Arguments" and on the `argv` and `control_argv` lists of gate MBL-S8 (without their first element, `{OUT}` replaced
  by a temporary folder).
- **Green:** `{TESTS} -tc="F17 36:*"` → `test cases: 5 | 5 passed`; ctest `f17_36_doctest` passes; ctest
  `f17_08c_doctest` still passes (its line ending in `MESSAGE: stub scenes: <n>` shows a count one lower than before this
  step); `{SYNTAX}` passes; the two lists and the `argv` of MBL-S8 are accepted, its control is
  refused with a message that contains `--post-fixture` (the proof of the control at merge: ticket 09b's smoke runs the
  gate command only, the device run of the control belongs to the manifest row).
- **Stop if:** the stub's declaration is not `inline std::unique_ptr<TestBench> makeMbTransparent(const PostSceneParams
  &params)` (the stop of ticket 35b step 1); decision D08 was closed by the
  owner with the alternative (front motion export): then the expected values of this ticket are wrong and the ticket goes
  back to the planner.

### Step 4 — Smoke on the device
- **Do:** Orchestrator: run MBL-S8 with `{PY} tools/f17_smoke.py run --ticket 36 --wait-lock` as ticket 09b prescribes
  (the gate command only), then `rg -c "Transparency composite" <DIR>/MBL-S8/out/report.json`.
- **Green:** `EXIT 0`, no log line outside the allowlist, `PIPELINES … failures 0`, the capture
  `<DIR>/MBL-S8/out/36-s8.pfm` exists, and the `rg` count is at least 1: the report of the run lists the pass
  `Transparency composite` (`pass::kTransparencyComposite` of `src/renderer/f16_names.h`), so the F16 transparency
  passes were in the frame of this scene. That is a necessary condition, not the proof that the pane was composited:
  whether the pane is in the chain input (signal 21) with alpha 0.5 is what gate MBL-8 measures (its `-input` capture
  and the band at the pane's edges), not this smoke.
- **Stop if:** `rg` prints nothing and exits 1 (a count of 0: no timed unit holds the pass, the frame has no F16
  transparency composite and the scene measures nothing of decision D08; report the `passes` names of the report).

## Done when
ctest `f17_36_doctest` passes (`{TESTS} -tc="F17 36:*"` → `test cases: 5 | 5 passed`), ctest `f17_08c_doctest` still
passes, `{SYNTAX}` and `{ARGS}` → exit 0 (writer, L0 and L1). Orchestrator: the smoke gate MBL-S8 (L2); its control is
proven by `{ARGS}` in step 3 and runs on the device with the manifest row. The scene is measured by gate MBL-8 of
ticket 38 (L3).

## Out of scope
A front depth or a front motion for transparent surfaces (the alternative of D08). A particle scene: particles are
declared, not measured. Depth of field over transparent surfaces (epic F17.2). The scene host (ticket 08c). The metric, the
key and the threshold of MBL-8 (tickets 37 and 38).

## Cold-read answer key
- Files touched: the four files of `owns`; the scene header is the stub of ticket 08c (also in `shares`).
- First red test: `F17 36: pane is blended, static and nearer than the pickets`; the red run builds and reports
  `test cases: 5 | 0 passed | 5 failed` (stubs).
- Command that proves the ticket is written: `{TESTS} -tc="F17 36:*"` reporting 5 passed (ctest `f17_36_doctest`), then
  `{SYNTAX}` and `{ARGS}`; then the orchestrator's smoke gate MBL-S8.
- What is measured and what is declared: the pane's two vertical edges over the front faces of pickets 6 and 8 are
  measured by MBL-8 (declared value `1 − 2.99/7.75` = 0.6142, visible-face distances); particles are declared only.
- Why the pane sits between pickets 6 and 8: each edge's 24-pixel band must stay inside one lit front face over the
  shutter interval (5.60 pixels to spare at least); the first draft's right band held the unlit side face of picket 12.
- Which static boxes the scene has: `staticBoxes(Fixture::Object)` — pickets and ground, no near row.
- Why `needs: owner`: decision D08 has the status `owner`.
- Stops: the header of ticket 35 or the stub of ticket 08c missing; no `blend` member; a stub with another declaration;
  D08 closed with the alternative; a report of the smoke without the pass `Transparency composite`.
